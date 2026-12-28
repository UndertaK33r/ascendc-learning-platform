// ============================================================================
// 模板 06：决赛迷你版 — GroupedMatmulPerTokenQuant (A8W8 MoE 端到端软仿真)
// 教学目标：
//   1. 完整实现昇腾 910B 分离式 MoE A8W8 量化分组矩阵乘：
//      Y[e] = (X_int8[e] @ W_int8[e]) * wScale[e][None, :] * xScale[e][:, None] -> FP16
//   2. 端到端串联全部 910B 核心机制：
//      - 空专家跳过（groupList[1] == 0）
//      - 1 AIC : 2 AIV 跨核环形工作区（SLOTS=2）+ 尾部 Drain + 1-token 空子核防死锁
//      - Cube L1/L0A/L0B/L0C Mmad(INT8->INT32) + Fixpipe(NoQuant)
//      - Vector DataCopyPad 非对齐 Per-Token scale 加载 + MTE2_S 屏障 + Per-Channel 反量化 + CAST_RINT
// ============================================================================

#include "ascendc_sim.h"

#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <vector>

using namespace AscendC;

constexpr uint32_t NUM_EXPERTS = 5;
constexpr uint32_t AIC_BLOCKS  = 2;
constexpr int      RING_SLOTS  = 2;
constexpr uint32_t TILE_M      = 16;
constexpr uint32_t K_DIM       = 64;
constexpr uint32_t N_DIM       = 64;

struct GmmTask {
    uint32_t expertId;
    uint32_t globalRowStart;
    uint32_t rows; // <= TILE_M
};

// 根据 groupList 构建非空专家的 Tile 任务表（跳过 tokens==0 的空专家）
static std::vector<GmmTask> BuildGmmTasks(const std::vector<uint32_t>& groupList, uint32_t& outSkippedExperts) {
    std::vector<GmmTask> tasks;
    outSkippedExperts = 0;
    uint32_t rowCursor = 0;
    for (uint32_t e = 0; e < groupList.size(); ++e) {
        uint32_t tokens = groupList[e];
        if (tokens == 0u) {
            ++outSkippedExperts;
            continue; // 空专家直接跳过，不生成任务
        }
        uint32_t done = 0;
        while (done < tokens) {
            uint32_t curM = std::min<uint32_t>(TILE_M, tokens - done);
            tasks.push_back({e, rowCursor + done, curM});
            done += curM;
        }
        rowCursor += tokens;
    }
    return tasks;
}

int main() {
    AscendSim::Reset();

    // 专家 1 为空专家（0 tokens），专家 2 含非对齐尾块（41 tokens = 16+16+9），
    // 专家 4 仅有 1 token（导致 AIV1 成为空子核，考验防死锁！）
    const std::vector<uint32_t> groupList = {32u, 0u, 41u, 16u, 1u};
    uint32_t totalTokens = 0;
    for (uint32_t g : groupList) totalTokens += g; // 90 tokens

    uint32_t skippedExperts = 0;
    const std::vector<GmmTask> tasks = BuildGmmTasks(groupList, skippedExperts);

    // 分配并初始化 A8W8 输入张量
    std::vector<int8_t>  hX(totalTokens * K_DIM);
    std::vector<float>   hXScale(totalTokens);
    std::vector<int8_t>  hW(NUM_EXPERTS * K_DIM * N_DIM);
    std::vector<float>   hWScale(NUM_EXPERTS * N_DIM);
    std::vector<half>    hY(totalTokens * N_DIM, half(0.0f));

    const uint32_t slotElems = TILE_M * N_DIM;
    std::vector<int32_t> hWorkspace(AIC_BLOCKS * RING_SLOTS * slotElems, 0);

    for (uint32_t r = 0; r < totalTokens; ++r) {
        hXScale[r] = 0.015f + 0.002f * static_cast<float>(r % 13);
        for (uint32_t p = 0; p < K_DIM; ++p) {
            hX[r * K_DIM + p] = static_cast<int8_t>(((r * 7 + p * 11) % 29) - 14);
        }
    }
    for (uint32_t e = 0; e < NUM_EXPERTS; ++e) {
        for (uint32_t p = 0; p < K_DIM; ++p) {
            for (uint32_t j = 0; j < N_DIM; ++j) {
                hW[(e * K_DIM + p) * N_DIM + j] =
                    static_cast<int8_t>(((e * 17 + p * 5 + j * 3) % 23) - 11);
            }
        }
        for (uint32_t j = 0; j < N_DIM; ++j) {
            hWScale[e * N_DIM + j] = 0.004f * static_cast<float>(((e * 5 + j) % 9) + 1);
        }
    }

    // ------------------------------------------------------------------------
    // AIC Kernel：按专家加载权重 W[e] + 激活切片 X -> Mmad -> Fixpipe 写入环形 Workspace
    // ------------------------------------------------------------------------
    auto aicKernel = [&]() {
        uint32_t blkIdx = GetBlockIdx();
        uint32_t blkNum = GetBlockNum();

        TPipe pipe;
        TBuf<TPosition::A1>  bufA1("GMM_L1_A1");
        TBuf<TPosition::B1>  bufB1("GMM_L1_B1");
        TBuf<TPosition::A2>  bufA2("GMM_L0A_A2");
        TBuf<TPosition::B2>  bufB2("GMM_L0B_B2");
        TBuf<TPosition::CO1> bufC0("GMM_L0C_CO1");

        pipe.InitBuffer(bufA1, TILE_M * K_DIM * sizeof(int8_t));
        pipe.InitBuffer(bufB1, K_DIM * N_DIM * sizeof(int8_t));
        pipe.InitBuffer(bufA2, TILE_M * K_DIM * sizeof(int8_t));
        pipe.InitBuffer(bufB2, K_DIM * N_DIM * sizeof(int8_t));
        pipe.InitBuffer(bufC0, TILE_M * N_DIM * sizeof(int32_t));

        GlobalTensor<int8_t>  xGm, wGm;
        GlobalTensor<int32_t> wsGm;
        xGm.SetGlobalBuffer(hX.data(), hX.size());
        wGm.SetGlobalBuffer(hW.data(), hW.size());
        wsGm.SetGlobalBuffer(hWorkspace.data() + blkIdx * RING_SLOTS * slotElems,
                             RING_SLOTS * slotElems);

        LocalTensor<int8_t>  a1 = bufA1.Get<int8_t>();
        LocalTensor<int8_t>  b1 = bufB1.Get<int8_t>();
        LocalTensor<int8_t>  a2 = bufA2.Get<int8_t>();
        LocalTensor<int8_t>  b2 = bufB2.Get<int8_t>();
        LocalTensor<int32_t> c0 = bufC0.Get<int32_t>();

        uint32_t cachedExpert = UINT32_MAX;
        uint32_t localStep = 0;

        for (uint32_t ti = blkIdx; ti < tasks.size(); ti += blkNum, ++localStep) {
            const GmmTask& task = tasks[ti];
            int slot = static_cast<int>(localStep % RING_SLOTS);

            // 环形槽位复用等待
            if (localStep >= static_cast<uint32_t>(RING_SLOTS)) {
                CrossCoreWaitFlag<2>(slot + RING_SLOTS);
            }

            // 仅当切换专家时才重新搬运权重 W[e] 到 L1/L0B（显著节省带宽）
            if (task.expertId != cachedExpert) {
                if (cachedExpert != UINT32_MAX) {
                    SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
                    WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
                    SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
                    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
                }
                DataCopy(b1, wGm[task.expertId * K_DIM * N_DIM], K_DIM * N_DIM);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
                WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
                DataCopy(b2, b1, K_DIM * N_DIM);
                SetFlag<HardEvent::MTE1_M>(EVENT_ID1);
                WaitFlag<HardEvent::MTE1_M>(EVENT_ID1);
                cachedExpert = task.expertId;
            }

            // 搬运当前 Tile 的激活 X[rows, K]
            DataCopy(a1, xGm[task.globalRowStart * K_DIM], task.rows * K_DIM);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);

            DataCopy(a2, a1, task.rows * K_DIM);
            SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
            WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);

            // INT8 x INT8 -> INT32 矩阵乘（L0C）
            Mmad(c0, a2, b2, task.rows, N_DIM, K_DIM, true);

            // 写出 INT32 中间结果到环形 Workspace
            Fixpipe<int32_t>(wsGm[slot * slotElems], c0, task.rows, N_DIM, N_DIM, QuantMode_t::NoQuant);
            SetFlag<HardEvent::FIX_M>(EVENT_ID0);
            WaitFlag<HardEvent::FIX_M>(EVENT_ID0);

            // 唤醒配对的 AIV0 & AIV1
            CrossCoreSetFlag<2, PIPE_FIX>(slot);

            SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
        }

        // 排空所有未回收的环形槽位
        uint32_t inFlight = std::min<uint32_t>(localStep, static_cast<uint32_t>(RING_SLOTS));
        for (uint32_t d = localStep - inFlight; d < localStep; ++d) {
            int slot = static_cast<int>(d % RING_SLOTS);
            CrossCoreWaitFlag<2>(slot + RING_SLOTS);
        }
    };

    // ------------------------------------------------------------------------
    // AIV Kernel：Per-Channel wScale + Per-Token xScale 融合反量化 -> FP16
    // ------------------------------------------------------------------------
    auto aivKernel = [&]() {
        uint32_t blkIdx = GetBlockIdx();
        uint32_t blkNum = GetBlockNum();
        uint32_t subIdx = GetSubBlockIdx(); // 0 或 1

        TPipe pipe;
        constexpr uint32_t MAX_SUB_ROWS = (TILE_M + 1u) / 2u; // 8 rows
        TQue<QuePosition::VECIN, 1>  inQueueAcc("GMM_AIV_inAcc");
        TQue<QuePosition::VECOUT, 1> outQueueY("GMM_AIV_outY");
        TBuf<TPosition::VECCALC>     wScaleBuf("GMM_AIV_wScale");
        TBuf<TPosition::VECCALC>     xScaleBuf("GMM_AIV_xScale");
        TBuf<TPosition::VECCALC>     rowF32Buf("GMM_AIV_rowF32");

        pipe.InitBuffer(inQueueAcc, 1, MAX_SUB_ROWS * N_DIM * sizeof(int32_t));
        pipe.InitBuffer(outQueueY,  1, MAX_SUB_ROWS * N_DIM * sizeof(half));
        pipe.InitBuffer(wScaleBuf,     N_DIM * sizeof(float));
        pipe.InitBuffer(xScaleBuf,     MAX_SUB_ROWS * sizeof(float));
        pipe.InitBuffer(rowF32Buf,     N_DIM * sizeof(float));

        GlobalTensor<int32_t> wsGm;
        GlobalTensor<float>   xScaleGm, wScaleGm;
        GlobalTensor<half>    yGm;
        wsGm.SetGlobalBuffer(hWorkspace.data() + blkIdx * RING_SLOTS * slotElems,
                             RING_SLOTS * slotElems);
        xScaleGm.SetGlobalBuffer(hXScale.data(), hXScale.size());
        wScaleGm.SetGlobalBuffer(hWScale.data(), hWScale.size());
        yGm.SetGlobalBuffer(hY.data(), hY.size());

        LocalTensor<float> wScaleUb = wScaleBuf.Get<float>();
        LocalTensor<float> xScaleUb = xScaleBuf.Get<float>();
        LocalTensor<float> rowF32Ub = rowF32Buf.Get<float>();

        uint32_t cachedExpert = UINT32_MAX;
        uint32_t localStep = 0;

        for (uint32_t ti = blkIdx; ti < tasks.size(); ti += blkNum, ++localStep) {
            const GmmTask& task = tasks[ti];
            int slot = static_cast<int>(localStep % RING_SLOTS);

            // 将当前 Tile 的行均匀拆分给 AIV0 / AIV1（当 task.rows==1 时，AIV1 得到 0 行！）
            uint32_t rows0      = (task.rows + 1u) / 2u;
            uint32_t rows1      = task.rows - rows0;
            uint32_t myRowLocal = (subIdx == 0u) ? 0u : rows0;
            uint32_t myRows     = (subIdx == 0u) ? rows0 : rows1;

            // 等 AIC 写完当前槽位
            CrossCoreWaitFlag<2>(slot);

            if (myRows == 0u) {
                // 空子核（如专家 4 的单 token Tile 上的 AIV1）：必须归还槽位防死锁！
                CrossCoreSetFlag<2, PIPE_MTE2>(slot + RING_SLOTS);
                continue;
            }

            // 若切换了专家，更新该专家的 Per-Channel wScale[e]
            if (task.expertId != cachedExpert) {
                DataCopy(wScaleUb, wScaleGm[task.expertId * N_DIM], N_DIM);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                cachedExpert = task.expertId;
            }

            // 搬入本子核负责行的 INT32 累加结果，随后立刻归还 Workspace 槽位！
            LocalTensor<int32_t> accLocal = inQueueAcc.AllocTensor<int32_t>();
            DataCopy(accLocal, wsGm[slot * slotElems + myRowLocal * N_DIM], myRows * N_DIM);
            inQueueAcc.EnQue(accLocal);
            CrossCoreSetFlag<2, PIPE_MTE2>(slot + RING_SLOTS);

            // 使用 DataCopyPad 安全搬入非 32B 对齐的 Per-Token xScale（1~8 floats）
            uint32_t globalRowBase = task.globalRowStart + myRowLocal;
            DataCopyPad(xScaleUb, xScaleGm[globalRowBase], myRows);
            // Scalar 即将通过 GetValue 读取 xScaleUb，必须显式等 MTE2_S 屏障！
            SetFlag<HardEvent::MTE2_S>(EVENT_ID1);
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID1);

            accLocal = inQueueAcc.DeQue<int32_t>();
            LocalTensor<half> yLocal = outQueueY.AllocTensor<half>();

            // 逐 token 执行：INT32 -> FP32 -> *wScale[e] -> *xScale[token] -> FP16 (CAST_RINT)
            for (uint32_t r = 0; r < myRows; ++r) {
                float tokScale = xScaleUb.GetValue(r);
                LocalTensor<int32_t> srcRow = accLocal[r * N_DIM];
                LocalTensor<half>    dstRow = yLocal[r * N_DIM];

                Cast<float, int32_t>(rowF32Ub, srcRow, RoundMode::CAST_NONE, N_DIM);
                Mul(rowF32Ub, rowF32Ub, wScaleUb, N_DIM);
                Muls(rowF32Ub, rowF32Ub, tokScale, N_DIM);
                Cast<half, float>(dstRow, rowF32Ub, RoundMode::CAST_RINT, N_DIM);
            }

            outQueueY.EnQue(yLocal);
            inQueueAcc.FreeTensor(accLocal);

            yLocal = outQueueY.DeQue<half>();
            DataCopy(yGm[globalRowBase * N_DIM], yLocal, myRows * N_DIM);
            outQueueY.FreeTensor(yLocal);
        }
    };

    AscendSim::LaunchMixAicAiv(AIC_BLOCKS, aicKernel, aivKernel);

    // ------------------------------------------------------------------------
    // 独立 CPU 端到端参考值对拍（覆盖全部非空专家，校验空专家跳过与空子核边界）
    // ------------------------------------------------------------------------
    float maxAbsErr = 0.0f;
    uint32_t mismatch = 0;
    uint32_t rowCursor = 0;
    for (uint32_t e = 0; e < NUM_EXPERTS; ++e) {
        uint32_t tokens = groupList[e];
        if (tokens == 0u) continue; // 空专家跳过
        for (uint32_t r = 0; r < tokens; ++r) {
            uint32_t gr = rowCursor + r;
            for (uint32_t j = 0; j < N_DIM; ++j) {
                int32_t acc = 0;
                for (uint32_t p = 0; p < K_DIM; ++p) {
                    acc += static_cast<int32_t>(hX[gr * K_DIM + p]) *
                           static_cast<int32_t>(hW[(e * K_DIM + p) * N_DIM + j]);
                }
                float refF32 = static_cast<float>(acc) * hWScale[e * N_DIM + j] * hXScale[gr];
                half expected(refF32);
                half got = hY[gr * N_DIM + j];
                float err = std::fabs(static_cast<float>(got) - static_cast<float>(expected));
                if (err > maxAbsErr) maxAbsErr = err;
                if (got.bits != expected.bits) ++mismatch;
            }
        }
        rowCursor += tokens;
    }

    bool allPass = true;
    if (skippedExperts == 1u) {
        std::cout << "[PASS] MoE 空专家过滤验证 (成功跳过 groupList[1]==0 空专家，生成 "
                  << tasks.size() << " 个有效 Tile)\n";
    } else {
        std::cout << "[FAIL] MoE 空专家过滤验证 | skippedExperts=" << skippedExperts << "\n";
        allPass = false;
    }

    if (mismatch == 0) {
        std::cout << "[PASS] GroupedMatmulPerTokenQuant A8W8 端到端对拍 ("
                  << totalTokens << "x" << N_DIM << " FP16 逐位一致, max_err="
                  << std::fixed << std::setprecision(6) << maxAbsErr << ")\n";
    } else {
        std::cout << "[FAIL] GroupedMatmulPerTokenQuant A8W8 端到端对拍 | mismatch="
                  << mismatch << ", max_err=" << maxAbsErr << "\n";
        allPass = false;
    }

    if (AscendSim::AllChecksPassed()) {
        std::cout << "[PASS] 昇腾 910B 全链路硬件检查 (L1/L0/UB 容量 + 对齐 + MTE2_S + 跨核握手全绿)\n";
    } else {
        std::cout << "[FAIL] 昇腾 910B 全链路硬件检查 | 存在内存/对齐/同步/跨核告警\n";
        allPass = false;
    }

    AscendSim::EmitTraceJSON();
    return allPass ? 0 : 1;
}
