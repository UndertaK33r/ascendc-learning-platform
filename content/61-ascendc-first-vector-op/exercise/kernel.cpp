// 第 01 课实战（官方 CANN 8.5.0 / Ascend910B1）：最小可运行算子骨架（单核单块 AddCustom）
// 目标：完成单核 half 类型向量加法 z[i] = x[i] + y[i]，本课只关注 5 个核心对象与三级流水：
//   GM_ADDR / GlobalTensor / TPipe / TQue(VECIN/VECOUT, 1) / DataCopy / Add
// 注意：本课所有测试均固定 cores=1、length <= 256 且为 16 的倍数（32B 对齐）；
//       多核切分与 Tiling 结构体放到第 02 课引入。
#include "kernel_operator.h"

constexpr uint32_t MAX_TILE_LENGTH = 256;

class KernelAddSingle {
public:
    __aicore__ inline KernelAddSingle() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, uint32_t length)
    {
        length_ = length;
        // TODO 1: 使用 SetGlobalBuffer 将 GM_ADDR x / y / z 绑定到 xGm_ / yGm_ / zGm_
        //         示例：xGm_.SetGlobalBuffer((__gm__ half *)x, length_);
        (void)x;
        (void)y;
        (void)z;

        // TODO 2: 使用 pipe_.InitBuffer 初始化三个队列（注意第三参数单位是字节数）：
        //         inQueueX_ / inQueueY_ / outQueueZ_，长度均为 MAX_TILE_LENGTH * sizeof(half)
    }

    __aicore__ inline void Process()
    {
        // TODO 3: 按顺序调用 CopyIn() -> Compute() -> CopyOut()
    }

private:
    __aicore__ inline void CopyIn()
    {
        // TODO 4:
        //   1. 从 inQueueX_ / inQueueY_ 调用 AllocTensor<half>() 申请 UB 张量
        //   2. 调用 AscendC::DataCopy(dstLocal, gmTensor, length_) 从 GM 搬入 UB
        //   3. 调用 EnQue() 提交给 Vector 阶段
    }

    __aicore__ inline void Compute()
    {
        // TODO 5:
        //   1. 从 inQueueX_ / inQueueY_ 调用 DeQue<half>() 取出输入
        //   2. 从 outQueueZ_ 调用 AllocTensor<half>() 申请输出
        //   3. 调用 AscendC::Add(zLocal, xLocal, yLocal, length_)
        //   4. 调用 outQueueZ_.EnQue(zLocal)
        //   5. 调用 inQueueX_.FreeTensor(xLocal) / inQueueY_.FreeTensor(yLocal)
    }

    __aicore__ inline void CopyOut()
    {
        // TODO 6:
        //   1. 从 outQueueZ_ 调用 DeQue<half>() 取出输出
        //   2. 调用 AscendC::DataCopy(zGm_, zLocal, length_) 搬回 GM
        //   3. 调用 outQueueZ_.FreeTensor(zLocal)
    }

private:
    AscendC::TPipe pipe_;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inQueueX_;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inQueueY_;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outQueueZ_;
    AscendC::GlobalTensor<half> xGm_;
    AscendC::GlobalTensor<half> yGm_;
    AscendC::GlobalTensor<half> zGm_;
    uint32_t length_ = 0;
};

extern "C" __global__ __aicore__ void add_single_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z, uint32_t length)
{
    KernelAddSingle op;
    op.Init(x, y, z, length);
    op.Process();
}
