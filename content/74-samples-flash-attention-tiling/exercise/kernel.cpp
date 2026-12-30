// 第 74 课实战（官方 CANN 8.5.0 / Ascend910B1）：FlashAttention 分块 Online Softmax
// 计算：对每行 r in [0, M)，out[r] = half_rint( Softmax(S[r, 0..validN)) @ V[0..validN, 0..D) )
//   - 若 causal != 0，validN = min(N, r + 1)（严格跳过右上三角全遮蔽列，避免全 -inf NaN）
//   - 使用真实 AscendC::ReduceMax / Adds / Exp / ReduceSum / Muls / Add / Cast(CAST_RINT)
#include "kernel_operator.h"

struct AttnTiling {
    uint32_t M;
    uint32_t N;      // 16 的倍数
    uint32_t D;      // 16 的倍数
    uint32_t Bc;     // 分块宽度（8 的倍数）
    uint32_t causal; // 0 或 1
};

class KernelOnlineSoftmaxAttention {
public:
    __aicore__ inline KernelOnlineSoftmaxAttention() {}

    __aicore__ inline void Init(GM_ADDR s, GM_ADDR v, GM_ADDR out, const AttnTiling &til)
    {
        // TODO 1: 使用 GetBlockIdx() / GetBlockNum() 按行均匀切分 [0, til.M)（含空核保护）
        // TODO 2: 绑定 GlobalTensor 并分配各 TBuf<VECCALC> / TQue
        (void)s; (void)v; (void)out;
        M_ = til.M; N_ = til.N; D_ = til.D; Bc_ = til.Bc; causal_ = til.causal;
        myRows_ = 0;
    }

    __aicore__ inline void Process()
    {
        if (myRows_ == 0 || N_ == 0 || D_ == 0) {
            return;
        }
        // TODO 3: 对每行 r：维护在线统计量 m（初值 -1e30f）、l（初值 0.0f）、累加向量 oLocal[D_]（初值 0）：
        //   按 Bc_ 遍历 j < validN（causal_ ? min(N_, r+1) : N_）：
        //     - 搬入 sLocal = S[r, j..j+curBc)
        //     - ReduceMax 求 mBlk -> V_S 读标量 -> mNew = max(m, mBlk)
        //     - alpha = (j == 0) ? 0.0f : exp_approx(m - mNew)（设备侧可用 AscendC::Exp 向量算！）
        //     - Adds(sLocal, sLocal, -mNew, curBc) -> Exp(pLocal, sLocal, curBc) -> ReduceSum 求 lBlk
        //     - 若 j > 0：Muls(oLocal, oLocal, alpha, D_)
        //     - 累加 sum_k p[k] * V[j+k, 0..D_) 到 oLocal（Muls + Add）
        //     - l = l * alpha + lBlk; m = mNew;
        //   最后 Muls(oLocal, oLocal, 1/l, D_) -> Cast(outLocal, oLocal, CAST_RINT, D_) 写回 out[r]
    }

private:
    AscendC::TPipe pipe_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> sBuf_, pBuf_, vBuf_, oBuf_, tmpBuf_, redBuf_, workBuf_, outBuf_;
    AscendC::GlobalTensor<float> sGm_, vGm_;
    AscendC::GlobalTensor<half> outGm_;
    uint32_t M_ = 0, N_ = 0, D_ = 0, Bc_ = 0, causal_ = 0, rowStart_ = 0, myRows_ = 0;
};

extern "C" __global__ __aicore__ void online_softmax_attention_custom(GM_ADDR s, GM_ADDR v, GM_ADDR out, GM_ADDR tilingGm)
{
    AttnTiling til;
    const __gm__ uint32_t *sp = reinterpret_cast<const __gm__ uint32_t *>(tilingGm);
    uint32_t *dp = reinterpret_cast<uint32_t *>(&til);
    for (size_t i = 0; i < sizeof(til) / sizeof(uint32_t); ++i) dp[i] = sp[i];
    KernelOnlineSoftmaxAttention op;
    op.Init(s, v, out, til);
    op.Process();
}
