#pragma once
#include "ascendc_sim.h"
#include <cmath>
#include <cstdint>
#include <limits>

using namespace AscendC;

// 第 74 课实战：FlashAttentionScore 分块 Online Softmax 与 UB 驻留
// 输入：
//   sGm   : float[M, N]   注意力分数矩阵 S（行主序）
//   vGm   : float[N, D]   值矩阵 V（行主序）
// 输出：
//   outGm : half[M, D]    精确 Softmax(S) @ V 的 FP16 输出（CAST_RINT 舍入）
// 参数：
//   Bc     : K/V 序列分块宽度（若导致 UB 超限需在 Init 内安全钳制）
//   causal : 若为 true，第 r 行仅允许关注列 c <= r（右上三角整块跳过，防全 -inf NaN）
class KernelOnlineSoftmaxAttention {
public:
    void Init(const float* sGm, const float* vGm, half* outGm,
              uint32_t M, uint32_t N, uint32_t D,
              uint32_t Bc, bool causal) {
        // TODO 1: 使用 GetBlockIdx() / GetBlockNum() 按行均匀切分 [0, M) 得到本核 rowStart_ 与 myRows_；
        //         当 M == 0 || N == 0 || D == 0 || myRows_ == 0 时直接返回（空核保护）。
        (void)sGm;
        (void)vGm;
        (void)outGm;
        (void)Bc;
        M_ = M;
        N_ = N;
        D_ = D;
        causal_ = causal;
        myRows_ = 0u;

        // TODO 2: 计算 32B 对齐列步距 dPitch_ = (D + 15u) & ~15u（同时满足 float 与 half 32B 对齐），
        //         根据 192 KiB UB 红线（建议预算 <= 128 KiB）动态钳制安全块宽 tileBc_ 并计算 bcPitch_，
        //         绑定 GlobalTensor，并用 pipe_.InitBuffer 分配各 TBuf<TPosition::VECCALC>：
        //         sBuf_, pBuf_, vBuf_, oBuf_, tmpBuf_, outBuf_, reduceTmpBuf_。
    }

    void Process() {
        if (myRows_ == 0u || N_ == 0u || D_ == 0u) {
            return;
        }
        // TODO 3:
        //   (a) 发放初始许可：SetFlag<HardEvent::V_MTE2>(EVENT_ID0) 与 SetFlag<HardEvent::MTE3_V>(EVENT_ID0)；
        //   (b) 遍历本核负责的全局行 r = rowStart_ .. rowStart_ + myRows_ - 1：
        //       1. 初始化滚动状态 m = -inf, l = 0, Duplicate(oLocal, 0.0f, D_)；
        //       2. 计算本行可见列数 validN = causal_ ? min(N_, r + 1) : N_（跳过右上三角全遮蔽块）；
        //       3. 按 tileBc_ 迭代 j = 0, tileBc_, ... < validN，curBc = min(tileBc_, validN - j)：
        //          - Wait V_MTE2 -> DataCopy/DataCopyPad 搬入 S[r, j..j+curBc) 与 V[j..j+curBc, 0..D) -> Set MTE2_V
        //          - Wait MTE2_V -> ReduceMax 求 mBlk -> PipeBarrier<PIPE_ALL>() -> 更新 mNew 与 alpha
        //          - Adds(sLocal, sLocal, -mNew, curBc) -> 逐元素 std::exp 写入 pLocal -> ReduceSum 求 lBlk
        //          - 若 j > 0 用 Muls(oLocal, oLocal, alpha, D_) 修正旧累加器
        //          - 累加 Σ_k p_k * V_blk[k] 到 oLocal（Muls + Add）-> 更新 m, l -> Set V_MTE2
        //       4. 全部块结束后 Wait MTE3_V -> Muls(oLocal, oLocal, 1/l, D_) ->
        //          Cast(outLocal, oLocal, RoundMode::CAST_RINT, D_) -> Set V_MTE3
        //       5. Wait V_MTE3 -> DataCopy/DataCopyPad 写出 outG_[r * D_] -> Set MTE3_V
        //   (c) 退出行循环后回收 V_MTE2(EVENT_ID0) 与 MTE3_V(EVENT_ID0)。
    }

private:
    TPipe pipe_;
    TBuf<TPosition::VECCALC> sBuf_;
    TBuf<TPosition::VECCALC> pBuf_;
    TBuf<TPosition::VECCALC> vBuf_;
    TBuf<TPosition::VECCALC> oBuf_;
    TBuf<TPosition::VECCALC> tmpBuf_;
    TBuf<TPosition::VECCALC> outBuf_;
    TBuf<TPosition::VECCALC> reduceTmpBuf_;

    GlobalTensor<float> sG_;
    GlobalTensor<float> vG_;
    GlobalTensor<half> outG_;

    uint32_t M_ = 0u;
    uint32_t N_ = 0u;
    uint32_t D_ = 0u;
    uint32_t dPitch_ = 0u;
    uint32_t tileBc_ = 0u;
    uint32_t bcPitch_ = 0u;
    uint32_t rowStart_ = 0u;
    uint32_t myRows_ = 0u;
    bool causal_ = false;
};
