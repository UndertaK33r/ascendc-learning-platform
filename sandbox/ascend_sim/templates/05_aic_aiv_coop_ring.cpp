// ============================================================================
// 模板 05：1 AIC : 2 AIV 跨核环形槽位握手 + 空子核防死锁演示
// 教学目标：
//   1. 理解昇腾 910B 分离式架构中 1 个 Cube 核（AIC）协同 2 个 Vector 核（AIV0/AIV1）的协作模式
//   2. 掌握 Ring Buffer 环形工作区（SLOTS=2）的 CrossCoreSetFlag / CrossCoreWaitFlag 双向握手与尾部 Drain
//   3. 掌握「空子核必须照常参与 Wait + Set 握手」的防死锁黄金法则
// ============================================================================

#include "ascendc_sim.h"

#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <vector>

using namespace AscendC;

constexpr uint32_t AIC_BLOCKS = 2;  // 2 组 (1 AIC : 2 AIV) 协作对
constexpr int      RING_SLOTS = 2;  // 环形缓冲槽位数：flag 0..1 (AIC->AIV), flag 2..3 (AIV->AIC)
constexpr uint32_t MAX_TILE_M = 16;
constexpr uint32_t N_DIM      = 32;
constexpr uint32_t K_DIM      = 64;
constexpr float    POST_SCALE = 0.01f;

struct TileDesc {
    uint32_t rowOffset;
    uint32_t rows;      // Tile 8 刻意只有 8 行，演示 AIV1 成为空子核（myRows=0）
    uint32_t aiv0Rows;
    uint32_t aiv1Rows;
};

int main() {
    AscendSim::Reset();

    // 构造 9 个 Tile（> RING_SLOTS=2，验证环形槽位真正复用且无数据覆盖）
    // 其中 Tile 8 仅有 8 行并全部分配给 AIV0，AIV1 为空子核（aiv1Rows = 0）！
    std::vector<TileDesc> tiles;
    uint32_t curRow = 0;
    for (uint32_t t = 0; t < 8; ++t) {
        tiles.push_back({curRow, 16u, 8u, 8u});
        curRow += 16u;
    }
    // 第 9 个 Tile：仅 8 行，全部给 AIV0，AIV1 空转防死锁演示
    tiles.push_back({curRow, 8u, 8u, 0u});
    curRow += 8u;

    const uint32_t totalM = curRow; // 8*16 + 8 = 136 行
    const uint32_t slotElems = MAX_TILE_M * N_DIM;

    std::vector<int8_t>  hA(totalM * K_DIM);
    std::vector<int8_t>  hB(K_DIM * N_DIM);
    std::vector<int32_t> hWorkspace(AIC_BLOCKS * RING_SLOTS * slotElems, 0);
    std::vector<half>    hOut(totalM * N_DIM, half(0.0f));

    for (uint32_t i = 0; i < totalM; ++i) {
        for (uint32_t p = 0; p < K_DIM; ++p) {
            hA[i * K_DIM + p] = static_cast<int8_t>(((i * 3 + p * 5) % 21) - 10);
        }
    }
    for (uint32_t p = 0; p < K_DIM; ++p) {
        for (uint32_t j = 0; j < N_DIM; ++j) {
            hB[p * N_DIM + j] = static_cast<int8_t>(((p * 7 + j * 3) % 17) - 8);
        }
    }

    // ------------------------------------------------------------------------
    // AIC Kernel（Cube 核）：计算 INT8 Matmul -> 写 Ring Workspace -> 通知 2 个 AIV
    // ------------------------------------------------------------------------
    auto aicKernel = [&]() {
        uint32_t blkIdx = GetBlockIdx();
        uint32_t blkNum = GetBlockNum();

        TPipe pipe;
        TBuf<TPosition::A1>  bufA1("AIC_L1_A1");
        TBuf<TPosition::B1>  bufB1("AIC_L1_B1");
        TBuf<TPosition::A2>  bufA2("AIC_L0A_A2");
        TBuf<TPosition::B2>  bufB2("AIC_L0B_B2");
        TBuf<TPosition::CO1> bufC0("AIC_L0C_CO1");

        pipe.InitBuffer(bufA1, MAX_TILE_M * K_DIM * sizeof(int8_t));
        pipe.InitBuffer(bufB1, K_DIM * N_DIM * sizeof(int8_t));
        pipe.InitBuffer(bufA2, MAX_TILE_M * K_DIM * sizeof(int8_t));
        pipe.InitBuffer(bufB2, K_DIM * N_DIM * sizeof(int8_t));
        pipe.InitBuffer(bufC0, MAX_TILE_M * N_DIM * sizeof(int32_t));

        GlobalTensor<int8_t>  aGm, bGm;
        GlobalTensor<int32_t> wsGm;
        aGm.SetGlobalBuffer(hA.data(), hA.size());
        bGm.SetGlobalBuffer(hB.data(), hB.size());
        wsGm.SetGlobalBuffer(hWorkspace.data() + blkIdx * RING_SLOTS * slotElems,
                             RING_SLOTS * slotElems);

        LocalTensor<int8_t>  a1 = bufA1.Get<int8_t>();
        LocalTensor<int8_t>  b1 = bufB1.Get<int8_t>();
        LocalTensor<int8_t>  a2 = bufA2.Get<int8_t>();
        LocalTensor<int8_t>  b2 = bufB2.Get<int8_t>();
        LocalTensor<int32_t> c0 = bufC0.Get<int32_t>();

        // 权重 B 常驻 L1 -> L0B（一次加载，所有 Tile 复用）
        DataCopy(b1, bGm, K_DIM * N_DIM);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
        DataCopy(b2, b1, K_DIM * N_DIM);
        SetFlag<HardEvent::MTE1_M>(EVENT_ID1);
        WaitFlag<HardEvent::MTE1_M>(EVENT_ID1);

        uint32_t localStep = 0;
        for (uint32_t t = blkIdx; t < tiles.size(); t += blkNum, ++localStep) {
            int slot = static_cast<int>(localStep % RING_SLOTS);
            const TileDesc& td = tiles[t];

            // 槽位复用前：必须等待 2 个 AIV 都归还 slot + RING_SLOTS！
            if (localStep >= static_cast<uint32_t>(RING_SLOTS)) {
                CrossCoreWaitFlag<2>(slot + RING_SLOTS);
            }

            // GM -> L1 -> L0A -> Mmad(L0C) -> Fixpipe(GM Ring Workspace)
            DataCopy(a1, aGm[td.rowOffset * K_DIM], td.rows * K_DIM);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);

            DataCopy(a2, a1, td.rows * K_DIM);
            SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
            WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);

            Mmad(c0, a2, b2, td.rows, N_DIM, K_DIM, true);

            Fixpipe<int32_t>(wsGm[slot * slotElems], c0, td.rows, N_DIM, N_DIM, QuantMode_t::NoQuant);
            SetFlag<HardEvent::FIX_M>(EVENT_ID0);
            WaitFlag<HardEvent::FIX_M>(EVENT_ID0);

            // 通知配对的 AIV0 & AIV1：slot 已就绪！
            CrossCoreSetFlag<2, PIPE_FIX>(slot);

            SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
        }

        // 尾部 Drain：排空环形缓冲中剩余尚未回收的槽位，保证跨核计数严丝合缝
        uint32_t inFlight = std::min<uint32_t>(localStep, static_cast<uint32_t>(RING_SLOTS));
        for (uint32_t d = localStep - inFlight; d < localStep; ++d) {
            int slot = static_cast<int>(d % RING_SLOTS);
            CrossCoreWaitFlag<2>(slot + RING_SLOTS);
        }
    };

    // ------------------------------------------------------------------------
    // AIV Kernel（Vector 子核 0/1）：等槽位 -> 读 Workspace -> 归还槽位 -> 后处理写回
    // ------------------------------------------------------------------------
    auto aivKernel = [&]() {
        uint32_t blkIdx = GetBlockIdx();
        uint32_t blkNum = GetBlockNum();
        uint32_t subIdx = GetSubBlockIdx(); // 0 或 1

        TPipe pipe;
        TQue<QuePosition::VECIN, 1>  inQueueWs("AIV_inQueueWs");
        TQue<QuePosition::VECOUT, 1> outQueueY("AIV_outQueueY");
        TBuf<TPosition::VECCALC>     tmpF32("AIV_tmpF32");

        constexpr uint32_t MAX_SUB_ELEMS = (MAX_TILE_M / 2u) * N_DIM;
        pipe.InitBuffer(inQueueWs, 1, MAX_SUB_ELEMS * sizeof(int32_t));
        pipe.InitBuffer(outQueueY, 1, MAX_SUB_ELEMS * sizeof(half));
        pipe.InitBuffer(tmpF32,       MAX_SUB_ELEMS * sizeof(float));

        GlobalTensor<int32_t> wsGm;
        GlobalTensor<half>    outGm;
        wsGm.SetGlobalBuffer(hWorkspace.data() + blkIdx * RING_SLOTS * slotElems,
                             RING_SLOTS * slotElems);
        outGm.SetGlobalBuffer(hOut.data(), hOut.size());

        LocalTensor<float> f32Ub = tmpF32.Get<float>();

        uint32_t localStep = 0;
        for (uint32_t t = blkIdx; t < tiles.size(); t += blkNum, ++localStep) {
            int slot = static_cast<int>(localStep % RING_SLOTS);
            const TileDesc& td = tiles[t];

            uint32_t myRowStart = (subIdx == 0u) ? 0u : td.aiv0Rows;
            uint32_t myRows     = (subIdx == 0u) ? td.aiv0Rows : td.aiv1Rows;

            // [关键规则] 无论 myRows 是否为 0，两个 AIV 子核都必须等待 AIC 信号！
            CrossCoreWaitFlag<2>(slot);

            if (myRows == 0u) {
                // [空子核防死锁] 无数据可算，但必须立刻归还 slot + RING_SLOTS 给 AIC！
                CrossCoreSetFlag<2, PIPE_MTE2>(slot + RING_SLOTS);
                continue;
            }

            uint32_t elems = myRows * N_DIM;
            LocalTensor<int32_t> wsLocal = inQueueWs.AllocTensor<int32_t>();
            DataCopy(wsLocal, wsGm[slot * slotElems + myRowStart * N_DIM], elems);
            inQueueWs.EnQue(wsLocal);

            // 一旦 MTE2 把数据从 Workspace 搬入 UB，即可立刻归还槽位让 AIC 提前算下一块！
            CrossCoreSetFlag<2, PIPE_MTE2>(slot + RING_SLOTS);

            wsLocal = inQueueWs.DeQue<int32_t>();
            LocalTensor<half> yLocal = outQueueY.AllocTensor<half>();

            // 后处理：INT32 -> FP32 -> *POST_SCALE -> ReLU -> FP16
            Cast<float, int32_t>(f32Ub, wsLocal, RoundMode::CAST_NONE, elems);
            Muls(f32Ub, f32Ub, POST_SCALE, elems);
            Relu(f32Ub, f32Ub, elems);
            Cast<half, float>(yLocal, f32Ub, RoundMode::CAST_RINT, elems);

            outQueueY.EnQue(yLocal);
            inQueueWs.FreeTensor(wsLocal);

            yLocal = outQueueY.DeQue<half>();
            DataCopy(outGm[(td.rowOffset + myRowStart) * N_DIM], yLocal, elems);
            outQueueY.FreeTensor(yLocal);
        }
    };

    AscendSim::LaunchMixAicAiv(AIC_BLOCKS, aicKernel, aivKernel);

    // 数值对拍（含第 9 个空子核 Tile）
    float maxErr = 0.0f;
    uint32_t mismatch = 0;
    for (uint32_t i = 0; i < totalM; ++i) {
        for (uint32_t j = 0; j < N_DIM; ++j) {
            int32_t acc = 0;
            for (uint32_t p = 0; p < K_DIM; ++p) {
                acc += static_cast<int32_t>(hA[i * K_DIM + p]) *
                       static_cast<int32_t>(hB[p * N_DIM + j]);
            }
            float val = static_cast<float>(acc) * POST_SCALE;
            if (val < 0.0f) val = 0.0f;
            half expected(val);
            half got = hOut[i * N_DIM + j];
            float err = std::fabs(static_cast<float>(got) - static_cast<float>(expected));
            if (err > maxErr) maxErr = err;
            if (got.bits != expected.bits) ++mismatch;
        }
    }

    bool allPass = true;
    if (mismatch == 0) {
        std::cout << "[PASS] 1 AIC : 2 AIV 环形槽位协同对拍 (" << tiles.size()
                  << " tiles / " << totalM << "x" << N_DIM << ", 含空子核 Tile 逐位一致, max_err="
                  << std::fixed << std::setprecision(6) << maxErr << ")\n";
    } else {
        std::cout << "[FAIL] 1 AIC : 2 AIV 环形槽位协同对拍 | mismatch=" << mismatch
                  << ", max_err=" << maxErr << "\n";
        allPass = false;
    }

    if (AscendSim::AllChecksPassed()) {
        std::cout << "[PASS] 昇腾 910B 跨核同步与硬件检查 (零死锁 / 全部槽位归还并 Drain / 全绿)\n";
    } else {
        std::cout << "[FAIL] 昇腾 910B 跨核同步与硬件检查 | 存在跨核失配或硬件告警\n";
        allPass = false;
    }

    AscendSim::EmitTraceJSON();
    return allPass ? 0 : 1;
}
