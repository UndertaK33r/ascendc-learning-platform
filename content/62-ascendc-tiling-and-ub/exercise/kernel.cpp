// 第 03 课实战（官方 CANN 8.5.0 / Ascend910B1）：双缓冲 + TBuf 临时缓冲（对齐输入 LeakyReLU）
// 计算：y[i] = x[i] > 0 ? x[i] : alpha * x[i]
// 说明：本课所有用例均为 32B 对齐长度（float 8 的倍数），专注掌握：
//   1. TQue<VECIN/VECOUT, 2> 双缓冲队列与 1 步预取流水（或标准循环）
//   2. TBuf<TPosition::VECCALC> 临时缓冲与 Get<float>()
//   3. 多步向量指令组合 Relu -> Sub -> Muls -> Add，以及相邻步骤间的 PipeBarrier<PIPE_V>()
//   （非 32B 对齐尾块与 DataCopyPad 放到第 04 课单独讲解。）
#include "kernel_operator.h"

struct LeakyTiling {
    uint32_t totalLength; // 8 的倍数（32B 对齐）
    uint32_t tileLength;  // 8 的倍数（32B 对齐）
    float alpha;
};

class KernelLeakyRelu {
public:
    static constexpr uint32_t BUFFER_NUM = 2;

    __aicore__ inline KernelLeakyRelu() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, uint32_t totalLength, uint32_t tileLength, float alpha)
    {
        alpha_ = alpha;
        // TODO 1: 使用 GetBlockIdx() / GetBlockNum() 按 8 个 float (32B) 粒度切分本核区间（含空核保护）
        (void)x;
        (void)y;
        (void)totalLength;
        (void)tileLength;
        myLength_ = 0;
        tileLength_ = 0;

        // TODO 2: 绑定 xGm_ / yGm_（加 blockOffset 偏移），并用 pipe_.InitBuffer 初始化：
        //         inQueueX_  (BUFFER_NUM, tileLength_ * sizeof(float))
        //         outQueueY_ (BUFFER_NUM, tileLength_ * sizeof(float))
        //         posBuf_    (tileLength_ * sizeof(float))
        //         negBuf_    (tileLength_ * sizeof(float))
    }

    __aicore__ inline void Process()
    {
        if (myLength_ == 0 || tileLength_ == 0) {
            return;
        }
        // TODO 3: 循环按 tileLength_ 分块执行 CopyIn -> Compute -> CopyOut（对齐输入直接用 DataCopy）。
        //         进阶：可尝试循环前预取第 0 块、循环内预取 i+1 块以充分发挥 BUFFER_NUM=2 的重叠效果。
    }

private:
    AscendC::TPipe pipe_;
    AscendC::TQue<AscendC::QuePosition::VECIN, BUFFER_NUM> inQueueX_;
    AscendC::TQue<AscendC::QuePosition::VECOUT, BUFFER_NUM> outQueueY_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> posBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> negBuf_;
    AscendC::GlobalTensor<float> xGm_;
    AscendC::GlobalTensor<float> yGm_;
    float alpha_ = 0.1f;
    uint32_t tileLength_ = 0;
    uint32_t myLength_ = 0;
};

extern "C" __global__ __aicore__ void leaky_relu_custom(GM_ADDR x, GM_ADDR y, GM_ADDR tilingGm)
{
    LeakyTiling t{0, 0, 0.0f};
    const __gm__ uint32_t *s = reinterpret_cast<const __gm__ uint32_t *>(tilingGm);
    uint32_t *d = reinterpret_cast<uint32_t *>(&t);
    for (size_t i = 0; i < sizeof(t) / sizeof(uint32_t); ++i) {
        d[i] = s[i];
    }
    KernelLeakyRelu op;
    op.Init(x, y, t.totalLength, t.tileLength, t.alpha);
    op.Process();
}
