// 第 63 课实战（官方 CANN 8.5.0 / Ascend910B1）：Per-Token × Per-Channel 反量化 + ReduceMax + CAST_RINT
// 计算（每行 r in [0, M)，每列 c in [0, N)，N 为 16 的倍数且 <= 128）：
//   f[r, c]   = float(acc[r, c]) * wScale[c] * xScale[r]
//   rowMax[r] = max_{0 <= c < N} f[r, c]     （使用真实 ReduceMax）
//   y[r, c]   = half_rint(f[r, c])           （使用 RoundMode::CAST_RINT）
#include "kernel_operator.h"

struct DequantTiling {
    uint32_t M;
    uint32_t N;
};

class KernelPerTokenDequant {
public:
    __aicore__ inline KernelPerTokenDequant() {}

    __aicore__ inline void Init(GM_ADDR acc, GM_ADDR xScale, GM_ADDR wScale, GM_ADDR y, GM_ADDR rowMax, uint32_t M, uint32_t N)
    {
        // TODO 1: 使用 GetBlockIdx() / GetBlockNum() 按行均匀切分 [0, M)，处理空核
        // TODO 2: 绑定 GlobalTensor，并用 pipe_.InitBuffer 分配队列与 TBuf<VECCALC>
        (void)acc; (void)xScale; (void)wScale; (void)y; (void)rowMax;
        M_ = M;
        N_ = N;
        myRows_ = 0;
    }

    __aicore__ inline void Process()
    {
        if (myRows_ == 0 || N_ == 0) {
            return;
        }
        // TODO 3:
        //   (a) 循环前搬入一次 wScale[0..N)
        //   (b) 逐行：搬入 acc[r] -> Cast(int32->fp32, CAST_NONE) -> Mul(wScale) -> Muls(xScale[r])
        //       -> ReduceMax(redDst, fLocal, workLocal, N_, false) 写 rowMax[r]
        //       -> Cast(fp32->half, CAST_RINT) 写回 y[r]
    }

private:
    AscendC::TPipe pipe_;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inAccQue_;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inWScaleQue_;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outYQue_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> fBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> redDstBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> workBuf_;
    AscendC::GlobalTensor<int32_t> accGm_;
    AscendC::GlobalTensor<float> xScaleGm_;
    AscendC::GlobalTensor<float> wScaleGm_;
    AscendC::GlobalTensor<half> yGm_;
    AscendC::GlobalTensor<float> rowMaxGm_;
    uint32_t M_ = 0;
    uint32_t N_ = 0;
    uint32_t rowStart_ = 0;
    uint32_t myRows_ = 0;
};

extern "C" __global__ __aicore__ void pertoken_dequant_custom(
    GM_ADDR acc, GM_ADDR xScale, GM_ADDR wScale, GM_ADDR y, GM_ADDR rowMax, GM_ADDR tilingGm)
{
    __gm__ DequantTiling *t = reinterpret_cast<__gm__ DequantTiling *>(tilingGm);
    KernelPerTokenDequant op;
    op.Init(acc, xScale, wScale, y, rowMax, t->M, t->N);
    op.Process();
}
