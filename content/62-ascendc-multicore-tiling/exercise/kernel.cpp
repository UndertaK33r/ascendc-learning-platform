// 第 02 课实战（官方 CANN 8.5.0 / Ascend910B1）：Tiling 结构体与多核 32B 对齐分块 AddCustom
// 目标：对 half 类型张量 z[i] = x[i] + y[i]（totalLength 与 tileLength 均为 16 的倍数）
// 本课新增：
//   1. 从 GM_ADDR tilingGm 按 uint32_t 逐字拷贝 AddTiling { totalLength, tileLength } 到栈变量
//   2. 使用 AscendC::GetBlockIdx() / AscendC::GetBlockNum() 按 16 个 half (32B) 切分各核区间，处理空核
//   3. 在单核内按 tileLength_ 分块循环执行 CopyIn -> Compute -> CopyOut（含最后一轮 curLen <= tileLength_）
#include "kernel_operator.h"

struct AddTiling {
    uint32_t totalLength;
    uint32_t tileLength;
};

class KernelAddCustom {
public:
    __aicore__ inline KernelAddCustom() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, uint32_t totalLength, uint32_t tileLength)
    {
        // TODO 1: 使用 GetBlockIdx() / GetBlockNum() 计算本核的 32B 对齐块范围：
        //   totalUnits = (totalLength + 15u) / 16u;
        //   baseUnits  = totalUnits / blkNum;
        //   remUnits   = totalUnits % blkNum;
        //   startUnit  = blkIdx * baseUnits + (blkIdx < remUnits ? blkIdx : remUnits);
        //   myUnits    = baseUnits + (blkIdx < remUnits ? 1u : 0u);
        //   blockOffset = startUnit * 16u;
        //   若 blockOffset >= totalLength 或 myUnits == 0，将 blockLength_ / tileLength_ 置 0 后直接 return。
        (void)x;
        (void)y;
        (void)z;
        (void)totalLength;
        (void)tileLength;
        blockLength_ = 0;
        tileLength_ = 0;

        // TODO 2: 绑定本核的 xGm_ / yGm_ / zGm_（注意加上 blockOffset 偏移），
        //         并用 pipe_.InitBuffer 初始化 inQueueX_ / inQueueY_ / outQueueZ_（长度 tileLength_ * sizeof(half)）。
    }

    __aicore__ inline void Process()
    {
        if (blockLength_ == 0 || tileLength_ == 0) {
            return;
        }
        // TODO 3: 循环 for (uint32_t off = 0; off < blockLength_; off += tileLength_)
        //         计算 curLen = min(tileLength_, blockLength_ - off)，依次调用 CopyIn -> Compute -> CopyOut。
    }

private:
    __aicore__ inline void CopyIn(uint32_t offset, uint32_t curLen)
    {
        // TODO 4: AllocTensor -> DataCopy(GM->UB) -> EnQue
        (void)offset;
        (void)curLen;
    }

    __aicore__ inline void Compute(uint32_t curLen)
    {
        // TODO 5: DeQue(x, y) -> AllocTensor(z) -> AscendC::Add -> EnQue(z) -> FreeTensor(x, y)
        (void)curLen;
    }

    __aicore__ inline void CopyOut(uint32_t offset, uint32_t curLen)
    {
        // TODO 6: DeQue(z) -> DataCopy(UB->GM) -> FreeTensor(z)
        (void)offset;
        (void)curLen;
    }

private:
    AscendC::TPipe pipe_;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inQueueX_;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inQueueY_;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outQueueZ_;
    AscendC::GlobalTensor<half> xGm_;
    AscendC::GlobalTensor<half> yGm_;
    AscendC::GlobalTensor<half> zGm_;
    uint32_t blockLength_ = 0;
    uint32_t tileLength_ = 0;
};

extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR tilingGm)
{
    // TODO 0: 将 tilingGm 按 uint32_t 逐字拷贝到栈变量 AddTiling t，再传给 op.Init(...)
    AddTiling t{0, 0};
    const __gm__ uint32_t *s = reinterpret_cast<const __gm__ uint32_t *>(tilingGm);
    uint32_t *d = reinterpret_cast<uint32_t *>(&t);
    for (size_t i = 0; i < sizeof(t) / sizeof(uint32_t); ++i) {
        d[i] = s[i];
    }
    KernelAddCustom op;
    op.Init(x, y, z, t.totalLength, t.tileLength);
    op.Process();
}
