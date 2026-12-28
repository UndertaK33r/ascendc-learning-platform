#pragma once
#include "ascendc_sim.h"
#include <cstdint>

using namespace AscendC;

// 第 03 课实战：Per-Token × Per-Channel 反量化 + ReduceMax + Brcb 广播 + 显式事件同步
// 计算：
//   f[r, c]   = float(acc[r, c]) * wScale[c] * xScale[r]
//   rowMax[r] = max_{0 <= c < N} f[r, c]    (使用 ReduceMax)
//   y[r, c]   = half_rint(f[r, c])          (使用 Cast(..., RoundMode::CAST_RINT, ...))
class KernelPerTokenDequant {
public:
    void Init(int32_t* accGm, float* xScaleGm, float* wScaleGm,
              half* yGm, float* rowMaxGm, uint32_t M, uint32_t N) {
        // TODO 1: 使用 GetBlockIdx() / GetBlockNum() 按行切分 [0, M) 得到本核 rowStart_ 与 myRows_；
        //         处理 myRows_ == 0 || N == 0 的空核保护。
        (void)accGm;
        (void)xScaleGm;
        (void)wScaleGm;
        (void)yGm;
        (void)rowMaxGm;
        M_ = M;
        N_ = N;
        myRows_ = 0u;

        // TODO 2: 计算列对齐步距 pitch_ = (N + 15u) & ~15u 与安全的行块数 tileRows_（确保 UB <= 192 KiB），
        //         绑定 GlobalTensor，并用 pipe_.InitBuffer 为各 TBuf<TPosition::VECCALC> 分配空间：
        //         accBuf_, fBuf_, yBuf_, wsBuf_, xsBuf_, brBuf_, rowMaxBuf_, reduceTmpBuf_。
    }

    void Process() {
        if (myRows_ == 0u || N_ == 0u) {
            return;
        }
        // TODO 3:
        //   (a) 循环前用 DataCopyPad 搬入一次 wScale[0..N) 并通过 MTE2_V(EVENT_ID1) 同步；
        //   (b) 发放初始许可：SetFlag<HardEvent::V_MTE2>(EVENT_ID0) 与 SetFlag<HardEvent::MTE3_V>(EVENT_ID0)；
        //   (c) 按 tileRows_ 推进循环：
        //       1. Wait V_MTE2 -> DataCopyPad 搬入当前行块的 acc 和 xScale -> Set MTE2_V
        //       2. Wait MTE2_V -> Brcb(br, xs, (curRows+7)/8) -> 逐行 Cast(int32->fp32, CAST_RINT) ->
        //          Mul(wScale) -> 按 8 宽块用 br[r*8] 做 Mul(xScale) -> Set V_MTE2（释放输入缓冲）
        //       3. Wait MTE3_V -> 逐行 ReduceMax -> PipeBarrier<PIPE_ALL>() -> 写 rowMaxLocal ->
        //          Cast(fp32->half, CAST_RINT) -> Set V_MTE3
        //       4. Wait V_MTE3 -> DataCopyPad 写回 yGm 与 rowMaxGm -> Set MTE3_V
        //   (d) 退出循环后回收 V_MTE2(EVENT_ID0) 与 MTE3_V(EVENT_ID0)。
    }

private:
    TPipe pipe_;
    TBuf<TPosition::VECCALC> accBuf_;
    TBuf<TPosition::VECCALC> fBuf_;
    TBuf<TPosition::VECCALC> yBuf_;
    TBuf<TPosition::VECCALC> wsBuf_;
    TBuf<TPosition::VECCALC> xsBuf_;
    TBuf<TPosition::VECCALC> brBuf_;
    TBuf<TPosition::VECCALC> rowMaxBuf_;
    TBuf<TPosition::VECCALC> reduceTmpBuf_;

    GlobalTensor<int32_t> accG_;
    GlobalTensor<float> xScaleG_;
    GlobalTensor<float> wScaleG_;
    GlobalTensor<half> yG_;
    GlobalTensor<float> rowMaxG_;

    uint32_t M_ = 0u;
    uint32_t N_ = 0u;
    uint32_t pitch_ = 0u;
    uint32_t rowStart_ = 0u;
    uint32_t myRows_ = 0u;
    uint32_t tileRows_ = 0u;
};
