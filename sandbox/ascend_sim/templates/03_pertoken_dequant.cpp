// ============================================================================
// 模板 03：Per-Token + Per-Channel 反量化（Brcb 行广播 + MTE2_S/MTE2_V + CAST_RINT）
// 教学目标：
//   1. 掌握 W8A8 大模型量化中 Per-Token 行尺度（rowScale）与 Per-Channel 列尺度（colScale）的融合反量化
//   2. 掌握 Brcb 指令将 8 个行尺度广播为 8 组 32B（每组 8 个 float）的向量数据块
//   3. 掌握 TBuf 显式同步（MTE2_V / MTE2_S）与 Cast(RoundMode::CAST_RINT) 就近偶数舍入
// ============================================================================

#include "ascendc_sim.h"

#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <vector>

using namespace AscendC;

constexpr uint32_t BLOCK_DIM = 2;
constexpr uint32_t ROWS_PER_BLK = 8; // 每核 8 个 token，恰好对应 Brcb repeat=1（8 * 4B = 32B 对齐）
constexpr uint32_t M_TOKENS  = BLOCK_DIM * ROWS_PER_BLK; // 16 tokens
constexpr uint32_t N_CHANS   = 64;                       // 64 channels（256B 对齐）

class KernelPerTokenDequant {
public:
    void Init(int32_t* acc, float* rowScale, float* colScale, half* out, int32_t* rintOut, float* rintIn) {
        uint32_t blk = GetBlockIdx();
        uint32_t rowBase = blk * ROWS_PER_BLK;

        accGm_.SetGlobalBuffer(acc + rowBase * N_CHANS, ROWS_PER_BLK * N_CHANS);
        rowScaleGm_.SetGlobalBuffer(rowScale + rowBase, ROWS_PER_BLK);
        colScaleGm_.SetGlobalBuffer(colScale, N_CHANS);
        outGm_.SetGlobalBuffer(out + rowBase * N_CHANS, ROWS_PER_BLK * N_CHANS);

        // 额外在 Block 0 上演示 CAST_RINT（float -> int32_t）就近偶数舍入
        if (blk == 0 && rintIn && rintOut) {
            doRintCheck_ = true;
            rintInGm_.SetGlobalBuffer(rintIn, 8);
            rintOutGm_.SetGlobalBuffer(rintOut, 8);
        }

        pipe_.InitBuffer(inQueueAcc_, 2, N_CHANS * sizeof(int32_t), "inQueueAcc");
        pipe_.InitBuffer(outQueueY_,  2, N_CHANS * sizeof(half),    "outQueueY");
        pipe_.InitBuffer(rowScaleBuf_, ROWS_PER_BLK * sizeof(float),      "rowScaleBuf");
        pipe_.InitBuffer(rowBrcbBuf_,  ROWS_PER_BLK * 8u * sizeof(float), "rowBrcbBuf");
        pipe_.InitBuffer(colScaleBuf_, N_CHANS * sizeof(float),           "colScaleBuf");
        pipe_.InitBuffer(accF32Buf_,   N_CHANS * sizeof(float),           "accF32Buf");
        pipe_.InitBuffer(rintF32Buf_,  8u * sizeof(float),                "rintF32Buf");
        pipe_.InitBuffer(rintI32Buf_,  8u * sizeof(int32_t),              "rintI32Buf");
    }

    void Process() {
        LocalTensor<float> rowScaleUb = rowScaleBuf_.Get<float>();
        LocalTensor<float> rowBrcbUb  = rowBrcbBuf_.Get<float>();
        LocalTensor<float> colScaleUb = colScaleBuf_.Get<float>();
        LocalTensor<float> accF32Ub   = accF32Buf_.Get<float>();

        // 1. 搬入行尺度与列尺度到 TBuf（非 TQue，必须显式插入 MTE2_V 屏障！）
        DataCopy(rowScaleUb, rowScaleGm_, ROWS_PER_BLK);
        DataCopy(colScaleUb, colScaleGm_, N_CHANS);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        // 若 Scalar 核要读取刚由 MTE2 搬入的 UB 数据，必须显式等 MTE2_S 屏障
        SetFlag<HardEvent::MTE2_S>(EVENT_ID1);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID1);
        volatile float checkFirstScale = rowScaleUb.GetValue(0);
        (void)checkFirstScale;

        // 2. Brcb(repeat=1)：将 8 个 token 的 rowScale 各自广播为 8 个连续 float（32B 数据块）
        //    rowBrcbUb[r * 8 .. r * 8 + 7] == rowScaleUb[r]
        Brcb(rowBrcbUb, rowScaleUb, 1u);

        // 3. 逐行（逐 token）双缓冲流水：INT32 -> FP32 -> *colScale -> *rowScale -> FP16
        for (uint32_t r = 0; r < ROWS_PER_BLK; ++r) {
            LocalTensor<int32_t> accI32 = inQueueAcc_.AllocTensor<int32_t>();
            DataCopy(accI32, accGm_[r * N_CHANS], N_CHANS);
            inQueueAcc_.EnQue(accI32);

            accI32 = inQueueAcc_.DeQue<int32_t>();
            LocalTensor<half> outF16 = outQueueY_.AllocTensor<half>();

            // INT32 -> FP32
            Cast<float, int32_t>(accF32Ub, accI32, RoundMode::CAST_NONE, N_CHANS);
            // Per-Channel 乘列尺度
            Mul(accF32Ub, accF32Ub, colScaleUb, N_CHANS);
            // Per-Token 复用 Brcb 广播好的 8-float 行尺度块，逐 8 元素块相乘
            LocalTensor<float> curRowScaleBlock = rowBrcbUb[r * 8u];
            for (uint32_t c = 0; c < N_CHANS; c += 8u) {
                Mul(accF32Ub[c], accF32Ub[c], curRowScaleBlock, 8u);
            }
            // FP32 -> FP16（精确 IEEE-754 round-half-to-even）
            Cast<half, float>(outF16, accF32Ub, RoundMode::CAST_RINT, N_CHANS);

            outQueueY_.EnQue(outF16);
            inQueueAcc_.FreeTensor(accI32);

            outF16 = outQueueY_.DeQue<half>();
            DataCopy(outGm_[r * N_CHANS], outF16, N_CHANS);
            outQueueY_.FreeTensor(outF16);
        }

        // 4. 在 Block 0 上使用 TBuf + 显式同步演示 CAST_RINT（银行家舍入）
        if (doRintCheck_) {
            LocalTensor<float>   inUb  = rintF32Buf_.Get<float>();
            LocalTensor<int32_t> outUb = rintI32Buf_.Get<int32_t>();
            DataCopy(inUb, rintInGm_, 8u);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);

            Cast<int32_t, float>(outUb, inUb, RoundMode::CAST_RINT, 8u);

            SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
            DataCopy(rintOutGm_, outUb, 8u);
        }
    }

private:
    TPipe pipe_;
    TQue<QuePosition::VECIN, 2>  inQueueAcc_{"inQueueAcc"};
    TQue<QuePosition::VECOUT, 2> outQueueY_{"outQueueY"};
    TBuf<TPosition::VECCALC> rowScaleBuf_{"rowScaleBuf"};
    TBuf<TPosition::VECCALC> rowBrcbBuf_{"rowBrcbBuf"};
    TBuf<TPosition::VECCALC> colScaleBuf_{"colScaleBuf"};
    TBuf<TPosition::VECCALC> accF32Buf_{"accF32Buf"};
    TBuf<TPosition::VECCALC> rintF32Buf_{"rintF32Buf"};
    TBuf<TPosition::VECCALC> rintI32Buf_{"rintI32Buf"};

    GlobalTensor<int32_t> accGm_, rintOutGm_;
    GlobalTensor<float>   rowScaleGm_, colScaleGm_, rintInGm_;
    GlobalTensor<half>    outGm_;
    bool doRintCheck_ = false;
};

int main() {
    AscendSim::Reset();

    std::vector<int32_t> hAcc(M_TOKENS * N_CHANS);
    std::vector<float>   hRowScale(M_TOKENS);
    std::vector<float>   hColScale(N_CHANS);
    std::vector<half>    hOut(M_TOKENS * N_CHANS, half(0.0f));

    for (uint32_t r = 0; r < M_TOKENS; ++r) {
        hRowScale[r] = 0.01f * static_cast<float>(r + 2);
        for (uint32_t c = 0; c < N_CHANS; ++c) {
            hAcc[r * N_CHANS + c] = static_cast<int32_t>(((r * 13 + c * 7) % 251) - 125) * 4;
        }
    }
    for (uint32_t c = 0; c < N_CHANS; ++c) {
        hColScale[c] = 0.005f * static_cast<float>((c % 11) + 1);
    }

    // 银行家舍入（round-half-to-even）边界测试用例
    std::vector<float>   hRintIn  = { 2.5f, 3.5f, -2.5f, -3.5f, 0.5f, -0.5f, 1.5f, -1.5f };
    std::vector<int32_t> hRintRef = { 2,    4,    -2,    -4,    0,     0,    2,    -2    };
    std::vector<int32_t> hRintOut(8, 0);

    AscendSim::LaunchVector(BLOCK_DIM, [&]() {
        KernelPerTokenDequant op;
        op.Init(hAcc.data(), hRowScale.data(), hColScale.data(), hOut.data(),
                hRintOut.data(), hRintIn.data());
        op.Process();
    });

    // 1. 反量化数值对拍
    float maxErr = 0.0f;
    uint32_t mismatch = 0;
    for (uint32_t r = 0; r < M_TOKENS; ++r) {
        for (uint32_t c = 0; c < N_CHANS; ++c) {
            float refF32 = static_cast<float>(hAcc[r * N_CHANS + c]) * hColScale[c] * hRowScale[r];
            half refF16(refF32);
            half got = hOut[r * N_CHANS + c];
            float err = std::fabs(static_cast<float>(got) - static_cast<float>(refF16));
            if (err > maxErr) maxErr = err;
            if (got.bits != refF16.bits) ++mismatch;
        }
    }

    bool allPass = true;
    if (mismatch == 0) {
        std::cout << "[PASS] Per-Token + Per-Channel 反量化对拍 (" << M_TOKENS << "x" << N_CHANS
                  << " FP16 逐位一致, max_err=" << std::fixed << std::setprecision(6) << maxErr << ")\n";
    } else {
        std::cout << "[FAIL] Per-Token + Per-Channel 反量化对拍 | mismatch=" << mismatch
                  << ", max_err=" << maxErr << "\n";
        allPass = false;
    }

    // 2. CAST_RINT 银行家舍入验证
    bool rintOk = true;
    for (size_t i = 0; i < 8; ++i) {
        if (hRintOut[i] != hRintRef[i]) rintOk = false;
    }
    if (rintOk) {
        std::cout << "[PASS] CAST_RINT 银行家舍入验证 (2.5->2, 3.5->4, -2.5->-2, -3.5->-4 全对)\n";
    } else {
        std::cout << "[FAIL] CAST_RINT 银行家舍入验证 | 结果不符合 round-half-to-even\n";
        allPass = false;
    }

    if (AscendSim::AllChecksPassed()) {
        std::cout << "[PASS] 昇腾 910B 硬件约束检查 (Brcb / MTE2_V / MTE2_S / V_MTE3 全绿)\n";
    } else {
        std::cout << "[FAIL] 昇腾 910B 硬件约束检查 | 存在内存/对齐/同步告警\n";
        allPass = false;
    }

    AscendSim::EmitTraceJSON();
    return allPass ? 0 : 1;
}
