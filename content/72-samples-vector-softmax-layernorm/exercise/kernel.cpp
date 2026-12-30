// 第 72 课实战（官方 CANN 8.5.0 / Ascend910B1）：RMSNorm 两趟 UB 归约
// 公式：rms = sqrt( (1/D) * sum_c x[r, c]^2 + eps ),  y[r, c] = half_rint( (x[r, c] / rms) * gamma[c] )
// 要求：
//   1. 按行多核切分（含空核保护），D 为 16 的倍数且 <= 256
//   2. 循环前常驻搬入 gamma[D]，主循环复用 workBuf_ 完成两趟归约（Mul -> ReduceSum -> Muls(invD) -> Adds(eps) -> Sqrt）
//   3. 显式插入 HardEvent::V_S / S_V 同步读标量 rms，注意 bisheng 禁止 uint32->float 强转（传 float invD）
#include "kernel_operator.h"

struct RmsNormCustomTiling {
    uint32_t M;
    uint32_t D;
    float invD;
    float eps;
};

class KernelRmsNorm {
public:
    __aicore__ inline KernelRmsNorm() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR gamma, GM_ADDR y, uint32_t M, uint32_t D, float invD, float eps)
    {
        // TODO 1: 使用 GetBlockIdx() / GetBlockNum() 按行切分 [0, M)
        // TODO 2: 绑定 GlobalTensor 并初始化队列与 TBuf<VECCALC>
        (void)x; (void)gamma; (void)y;
        M_ = M; D_ = D; invD_ = invD; eps_ = eps;
        myRows_ = 0;
    }

    __aicore__ inline void Process()
    {
        if (myRows_ == 0 || D_ == 0) {
            return;
        }
        // TODO 3: 循环前搬入 gamma[D]；逐行执行 Pass1 (Mul+ReduceSum+Muls(invD)+Adds(eps)+Sqrt+V_S/S_V)
        //         与 Pass2 (Muls(1/rms)+Mul(gamma)+Cast(CAST_RINT))
    }

private:
    AscendC::TPipe pipe_;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inXQue_, inGammaQue_;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outYQue_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> sqBuf_, redDstBuf_, workBuf_;
    AscendC::GlobalTensor<float> xGm_, gammaGm_;
    AscendC::GlobalTensor<half> yGm_;
    uint32_t M_ = 0, D_ = 0, rowStart_ = 0, myRows_ = 0;
    float invD_ = 0.0f, eps_ = 1e-5f;
};

extern "C" __global__ __aicore__ void rmsnorm_custom(GM_ADDR x, GM_ADDR gamma, GM_ADDR y, GM_ADDR tilingGm)
{
    __gm__ RmsNormCustomTiling *t = reinterpret_cast<__gm__ RmsNormCustomTiling *>(tilingGm);
    KernelRmsNorm op;
    op.Init(x, gamma, y, t->M, t->D, t->invD, t->eps);
    op.Process();
}
