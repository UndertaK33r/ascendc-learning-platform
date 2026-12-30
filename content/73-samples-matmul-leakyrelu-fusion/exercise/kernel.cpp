// 第 73 课实战（官方 CANN 8.5.0 / Ascend910B1）：Matmul + LeakyReLU 融合（AIV 后融合核）
// 判题环境已提供真实 AIC Cube 核（cube_mm.cpp，使用 matmul::MatmulImpl 计算 C_fp32 = A_fp16 @ B_fp16 写入 workspace）。
// 你需要在本文件实现真实 AIV 后融合算子 matmul_leakyrelu_epilogue_custom：
//   scaled[i] = workspace[i] * dequantScale
//   out[i]    = half_rint( scaled[i] > 0 ? scaled[i] : alpha * scaled[i] )
// 支持正/负 alpha（提示：pos = Relu(x), neg = Mins(x, 0), out = pos + alpha * neg）
#include "kernel_operator.h"

struct EpilogueTiling {
    uint32_t totalElements;
    uint32_t tileLength; // 16 的倍数
    float dequantScale;
    float alpha;
};

class KernelMatmulLeakyEpilogue {
public:
    __aicore__ inline KernelMatmulLeakyEpilogue() {}

    __aicore__ inline void Init(GM_ADDR wsC, GM_ADDR outY, uint32_t totalElements, uint32_t tileLength, float dequantScale, float alpha)
    {
        // TODO 1: 使用 GetBlockIdx() / GetBlockNum() 按 16 元素切分，绑定 GlobalTensor 并初始化队列与 TBuf
        (void)wsC; (void)outY; (void)totalElements; (void)tileLength;
        dequantScale_ = dequantScale;
        alpha_ = alpha;
        myLength_ = 0;
        tileLength_ = 0;
    }

    __aicore__ inline void Process()
    {
        if (myLength_ == 0 || tileLength_ == 0) {
            return;
        }
        // TODO 2: 循环执行 CopyIn(float) -> Muls(dequantScale_) -> LeakyReLU(alpha_) -> Cast(half, CAST_RINT) -> CopyOut(half)
    }

private:
    AscendC::TPipe pipe_;
    AscendC::TQue<AscendC::QuePosition::VECIN, 2> inQueue_;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 2> outQueue_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> posBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> negBuf_;
    AscendC::GlobalTensor<float> wsGm_;
    AscendC::GlobalTensor<half> outGm_;
    float dequantScale_ = 1.0f;
    float alpha_ = 0.1f;
    uint32_t tileLength_ = 0;
    uint32_t myLength_ = 0;
};

extern "C" __global__ __aicore__ void matmul_leakyrelu_epilogue_custom(GM_ADDR wsC, GM_ADDR outY, GM_ADDR tilingGm)
{
    __gm__ EpilogueTiling *t = reinterpret_cast<__gm__ EpilogueTiling *>(tilingGm);
    KernelMatmulLeakyEpilogue op;
    op.Init(wsC, outY, t->totalElements, t->tileLength, t->dequantScale, t->alpha);
    op.Process();
}
