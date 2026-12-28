#pragma once
#include "ascendc_sim.h"
#include <cstdint>

using namespace AscendC;

// 第 01 课实战：实现你的第一个多核 Ascend C 向量加法算子 z = x + y
// 要求：
//   1. Init 中按 8 元素 (32B) 对齐完成多核切分，绑定 GlobalTensor 并初始化 TPipe / TQue
//   2. Process 中按 tileLength 分块循环执行 CopyIn -> Compute -> CopyOut
//   3. DataCopy 严格满足 32B 对齐，AllocTensor 得到的 LocalTensor 全部成对 FreeTensor
class KernelAddCustom {
public:
    void Init(float* xGm, float* yGm, float* zGm, uint32_t totalLength, uint32_t tileLength) {
        // TODO 1: 使用 GetBlockIdx() / GetBlockNum() 按 8 个 float (32B) 粒度计算本核的
        //         blockOffset_ 与 blockLength_（注意处理 blockLength_ == 0 的空核）。
        (void)xGm;
        (void)yGm;
        (void)zGm;
        (void)totalLength;
        (void)tileLength;
        blockLength_ = 0u;
        tileLength_ = 0u;

        // TODO 2: 调用 xG_.SetGlobalBuffer / yG_.SetGlobalBuffer / zG_.SetGlobalBuffer
        //         绑定本核负责的 GM 区间。

        // TODO 3: 调用 pipe_.InitBuffer 为 inQueueX_ / inQueueY_ / outQueueZ_ 分配
        //         tileLength_ * sizeof(float) 字节的 UB 缓冲。
    }

    void Process() {
        if (blockLength_ == 0u || tileLength_ == 0u) {
            return;
        }
        // TODO 4: 以 tileLength_ 为步长遍历 [0, blockLength_)，
        //         对每个分块依次调用 CopyIn(offset, curLen) -> Compute(curLen) -> CopyOut(offset, curLen)。
    }

private:
    void CopyIn(uint32_t offset, uint32_t curLen) {
        // TODO 5: AllocTensor -> DataCopy(GM -> UB) -> EnQue
        (void)offset;
        (void)curLen;
    }

    void Compute(uint32_t curLen) {
        // TODO 6: DeQue -> AllocTensor(z) -> Add -> EnQue(z) -> FreeTensor(x, y)
        (void)curLen;
    }

    void CopyOut(uint32_t offset, uint32_t curLen) {
        // TODO 7: DeQue(z) -> DataCopy(UB -> GM) -> FreeTensor(z)
        (void)offset;
        (void)curLen;
    }

    TPipe pipe_;
    TQue<QuePosition::VECIN, 1> inQueueX_;
    TQue<QuePosition::VECIN, 1> inQueueY_;
    TQue<QuePosition::VECOUT, 1> outQueueZ_;
    GlobalTensor<float> xG_;
    GlobalTensor<float> yG_;
    GlobalTensor<float> zG_;
    uint32_t blockLength_ = 0u;
    uint32_t tileLength_ = 0u;
};
