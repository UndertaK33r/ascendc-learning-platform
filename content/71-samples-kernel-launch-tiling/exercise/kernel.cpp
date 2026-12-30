// 第 71 课实战（官方 CANN 8.5.0 / Ascend910B1）：动态 Tiling + 双缓冲 5 阶泰勒 SinhApprox
// 目标：y[i] = x[i] + x[i]^3 / 6 + x[i]^5 / 120
// 要求：
//   1. 从 GM tilingGm 读取 SinhTiling { totalLength, tileLength }
//   2. 使用 TQue<VECIN/VECOUT, 2> 双缓冲与 TBuf<VECCALC>（x2Buf_ / termBuf_）
//   3. 对齐块使用 DataCopy，非 32B 对齐尾块使用 4 参/3 参 DataCopyPad（防哨兵越界）
//   4. 向量计算使用 Mul / Muls / Add 与 PipeBarrier<PIPE_V>()
#include "kernel_operator.h"

struct SinhTiling {
    uint32_t totalLength;
    uint32_t tileLength; // 8 的倍数（32B 对齐）
};

class KernelSinhApprox {
public:
    static constexpr uint32_t BUFFER_NUM = 2;

    __aicore__ inline KernelSinhApprox() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, uint32_t totalLength, uint32_t tileLength)
    {
        // TODO 1: 使用 GetBlockIdx() / GetBlockNum() 按 8 个 float (32B) 对齐切分本核区间
        // TODO 2: 绑定 xGm_ / yGm_，调用 pipe_.InitBuffer 分配双缓冲队列与 x2Buf_ / termBuf_
        (void)x; (void)y; (void)totalLength; (void)tileLength;
        myLength_ = 0;
        tileLength_ = 0;
    }

    __aicore__ inline void Process()
    {
        if (myLength_ == 0 || tileLength_ == 0) {
            return;
        }
        // TODO 3: 循环执行 CopyIn -> Compute(x + x^3/6 + x^5/120) -> CopyOut（尾块用 DataCopyPad）
    }

private:
    AscendC::TPipe pipe_;
    AscendC::TQue<AscendC::QuePosition::VECIN, BUFFER_NUM> inQueueX_;
    AscendC::TQue<AscendC::QuePosition::VECOUT, BUFFER_NUM> outQueueY_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> x2Buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> termBuf_;
    AscendC::GlobalTensor<float> xGm_;
    AscendC::GlobalTensor<float> yGm_;
    uint32_t tileLength_ = 0;
    uint32_t myLength_ = 0;
};

extern "C" __global__ __aicore__ void sinh_custom(GM_ADDR x, GM_ADDR y, GM_ADDR tilingGm)
{
    __gm__ SinhTiling *t = reinterpret_cast<__gm__ SinhTiling *>(tilingGm);
    KernelSinhApprox op;
    op.Init(x, y, t->totalLength, t->tileLength);
    op.Process();
}
