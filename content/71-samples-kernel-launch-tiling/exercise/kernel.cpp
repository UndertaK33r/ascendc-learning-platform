#pragma once
#include "ascendc_sim.h"
#include <cstdint>

using namespace AscendC;

// CANN-Samples 实战 01：KernelLaunch / TilingData 与 SinhApprox (5 阶泰勒多项式)
// 目标：计算 y[i] = x[i] + x[i]^3 / 6 + x[i]^5 / 120
// 要求：
//   1. ComputeSinhTiling 完成按 8 元素 (32B) 对齐的多核切分与 UB 安全上限钳制 (<= 192 KiB)
//   2. KernelSinhApprox 启用 TQue<VECIN, 2> / TQue<VECOUT, 2> 双缓冲 1 步预取流水
//   3. 非 32B 对齐尾块必须自动切换 DataCopyPad，严防越界踩踏哨兵
//   4. 在 UB 内使用 Mul / Muls / Add 组合 5 阶泰勒多项式并插入 PipeBarrier<PIPE_V>()

struct SinhTilingData {
    uint32_t totalLength = 0u;
    uint32_t blockLength = 0u;
    uint32_t tailBlockLength = 0u;
    uint32_t tileLength = 0u;
    uint32_t tileNum = 0u;
    uint32_t lastTileLength = 0u;
    uint32_t usedCoreNum = 0u;
};

inline SinhTilingData ComputeSinhTiling(
    uint32_t totalLength, uint32_t coreNum, uint32_t maxTileElems = 1024u) {
    SinhTilingData t{};
    // TODO 1: 按 8 个 float (32B) 为最小粒度计算 blockLength、usedCoreNum、tailBlockLength；
    //         将 maxTileElems 向下对齐到 8 的倍数并钳制在 UB 安全上限 (如 <= 4096，确保 24 * tileLength <= 192 KiB)；
    //         计算 tileNum 与 lastTileLength 并返回填充完整的 SinhTilingData。
    (void)totalLength;
    (void)coreNum;
    (void)maxTileElems;
    return t;
}

class KernelSinhApprox {
public:
    static constexpr uint32_t BUFFER_NUM = 2u;

    void Init(float* xGm, float* yGm, const SinhTilingData& tiling) {
        // TODO 2: 读取 GetBlockIdx()，跳过 bid >= tiling.usedCoreNum 的空闲核；
        //         计算本核 blockOffset、myLength_（尾核取 tailBlockLength）、myTileNum_、myLastTile_；
        //         绑定 xG_ / yG_ 并调用 pipe_.InitBuffer 初始化双缓冲队列与两块临时 TBuf (x2Buf_, termBuf_)。
        (void)xGm;
        (void)yGm;
        (void)tiling;
        tileLength_ = 0u;
        myLength_ = 0u;
        myTileNum_ = 0u;
        myLastTile_ = 0u;
    }

    void Process() {
        if (myLength_ == 0u || myTileNum_ == 0u) {
            return;
        }
        // TODO 3: 实现双缓冲 1 步预取循环：
        //         先调用 CopyIn(0, tileLenOf(0))，循环内若 i + 1 < myTileNum_ 预取下一块，
        //         再依次执行 Compute(curLen) 与 CopyOut(i * tileLength_, curLen)。
    }

private:
    void CopyIn(uint32_t offset, uint32_t curLen) {
        // TODO 4: AllocTensor -> 32B 对齐走 DataCopy，非对齐尾块走 DataCopyPad -> EnQue
        (void)offset;
        (void)curLen;
    }

    void Compute(uint32_t curLen) {
        // TODO 5: DeQue(x) -> AllocTensor(y) -> 用 Mul/Muls/Add 计算 x + x^3/6 + x^5/120
        //         -> EnQue(y) -> FreeTensor(x)
        (void)curLen;
    }

    void CopyOut(uint32_t offset, uint32_t curLen) {
        // TODO 6: DeQue(y) -> 32B 对齐走 DataCopy，非对齐尾块走 DataCopyPad -> FreeTensor(y)
        (void)offset;
        (void)curLen;
    }

    TPipe pipe_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueY_;
    TBuf<TPosition::VECCALC> x2Buf_;
    TBuf<TPosition::VECCALC> termBuf_;
    GlobalTensor<float> xG_;
    GlobalTensor<float> yG_;
    uint32_t tileLength_ = 0u;
    uint32_t myLength_ = 0u;
    uint32_t myTileNum_ = 0u;
    uint32_t myLastTile_ = 0u;
};
