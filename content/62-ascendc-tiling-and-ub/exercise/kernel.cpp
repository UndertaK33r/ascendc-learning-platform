#pragma once
#include "ascendc_sim.h"
#include <cstdint>

using namespace AscendC;

struct LeakyReluTiling {
    uint32_t totalLength = 0u;
    uint32_t blockLength = 0u;     // 常规核元素数（8 的倍数，32B 对齐）
    uint32_t tailBlockLength = 0u; // 最后一个活跃核的实际元素数（可非对齐）
    uint32_t tileLength = 0u;      // 单 tile 元素数（8 的倍数，满足 24*tileLength <= 192 KiB）
    uint32_t tileNum = 0u;         // 常规核的 tile 数量
    uint32_t lastTileLength = 0u;  // 常规核最后一块长度
    uint32_t usedCoreNum = 0u;     // 实际有任务的核数
};

// TODO 1: 实现 Host 侧 Tiling 计算函数
// 约束：
//   - 若 totalLength == 0 || coreNum == 0 返回全 0
//   - tileLength 向下对齐到 8 的倍数（至少 8），且不超过 4096（保证双缓冲 UB <= 96 KiB << 192 KiB）
//   - 按 8 元素 (32B) 块向上均分到 coreNum 核，保证每个活跃核的起点偏移都是 8 的倍数
inline LeakyReluTiling ComputeLeakyReluTiling(
    uint32_t totalLength, uint32_t coreNum, uint32_t maxTileElems = 1024u) {
    LeakyReluTiling t{};
    (void)totalLength;
    (void)coreNum;
    (void)maxTileElems;
    return t;
}

// 第 02 课实战：带双缓冲 (BUFFER_NUM=2) 与 DataCopyPad 尾块处理的 LeakyReLU 算子
// y[i] = x[i] > 0 ? x[i] : alpha * x[i]
class KernelLeakyRelu {
public:
    static constexpr uint32_t BUFFER_NUM = 2u;

    void Init(float* xGm, float* yGm, float alpha, const LeakyReluTiling& tiling) {
        // TODO 2: 判断 GetBlockIdx() >= tiling.usedCoreNum 时直接空返回；
        //         确定本核 myLength_ / myTileNum_ / myLastTile_，绑定 xG_ / yG_，
        //         并用 pipe_.InitBuffer 初始化双缓冲队列 inQueueX_ / outQueueY_ 与两块 TBuf (posBuf_, negBuf_)。
        (void)xGm;
        (void)yGm;
        alpha_ = alpha;
        (void)tiling;
        myLength_ = 0u;
        myTileNum_ = 0u;
    }

    void Process() {
        if (myLength_ == 0u || myTileNum_ == 0u) {
            return;
        }
        // TODO 3: 利用 BUFFER_NUM = 2 流水循环处理所有 tile（支持 1 步预取或标准三段循环），
        //         注意尾块长度 curLen 可能不是 8 的倍数。
    }

private:
    void CopyIn(uint32_t offset, uint32_t curLen) {
        // TODO 4: 对齐块用 DataCopy，非 32B 对齐尾块用 DataCopyPad
        (void)offset;
        (void)curLen;
    }

    void Compute(uint32_t curLen) {
        // TODO 5: Relu -> PipeBarrier<PIPE_V> -> Sub -> PipeBarrier<PIPE_V> -> Muls -> PipeBarrier<PIPE_V> -> Add
        (void)curLen;
    }

    void CopyOut(uint32_t offset, uint32_t curLen) {
        // TODO 6: 对齐块用 DataCopy，非 32B 对齐尾块用 DataCopyPad（切勿向上取整写穿！）
        (void)offset;
        (void)curLen;
    }

    TPipe pipe_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueY_;
    TBuf<TPosition::VECCALC> posBuf_;
    TBuf<TPosition::VECCALC> negBuf_;
    GlobalTensor<float> xG_;
    GlobalTensor<float> yG_;
    float alpha_ = 0.0f;
    uint32_t tileLength_ = 0u;
    uint32_t myLength_ = 0u;
    uint32_t myTileNum_ = 0u;
    uint32_t myLastTile_ = 0u;
};
