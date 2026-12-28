// ============================================================================
// 模板 01：Vector AddCustom（三级流水 CopyIn -> Compute -> CopyOut）
// 教学目标：
//   1. 理解昇腾 910B GlobalTensor（GM）与 LocalTensor（UB）的两级访存模型
//   2. 掌握 TPipe / TQue<VECIN/VECOUT> 的显式片上内存管理与自动队列同步
//   3. 掌握多核切分（GetBlockIdx / GetBlockNum）与 32B 对齐搬运
// ============================================================================

#include "ascendc_sim.h"

#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <vector>

using namespace AscendC;

constexpr uint32_t BLOCK_DIM    = 8;
constexpr uint32_t TILE_NUM     = 8;
constexpr uint32_t BUFFER_NUM   = 1;
constexpr uint32_t TILE_LENGTH  = 256; // 256 * sizeof(half) = 512 B（32B 对齐）
constexpr uint32_t BLOCK_LENGTH = TILE_NUM * TILE_LENGTH;
constexpr uint32_t TOTAL_LENGTH = BLOCK_DIM * BLOCK_LENGTH;

class KernelAdd {
public:
    void Init(half* x, half* y, half* z) {
        uint32_t blockOffset = GetBlockIdx() * BLOCK_LENGTH;
        xGm_.SetGlobalBuffer(x + blockOffset, BLOCK_LENGTH);
        yGm_.SetGlobalBuffer(y + blockOffset, BLOCK_LENGTH);
        zGm_.SetGlobalBuffer(z + blockOffset, BLOCK_LENGTH);

        // 为每个输入/输出队列在 UB 中申请 32B 对齐缓冲
        pipe_.InitBuffer(inQueueX_, BUFFER_NUM, TILE_LENGTH * sizeof(half), "inQueueX");
        pipe_.InitBuffer(inQueueY_, BUFFER_NUM, TILE_LENGTH * sizeof(half), "inQueueY");
        pipe_.InitBuffer(outQueueZ_, BUFFER_NUM, TILE_LENGTH * sizeof(half), "outQueueZ");
    }

    void Process() {
        for (uint32_t i = 0; i < TILE_NUM; ++i) {
            CopyIn(i);
            Compute();
            CopyOut(i);
        }
    }

private:
    void CopyIn(uint32_t tileIdx) {
        LocalTensor<half> xLocal = inQueueX_.AllocTensor<half>();
        LocalTensor<half> yLocal = inQueueY_.AllocTensor<half>();

        uint32_t offset = tileIdx * TILE_LENGTH;
        DataCopy(xLocal, xGm_[offset], TILE_LENGTH);
        DataCopy(yLocal, yGm_[offset], TILE_LENGTH);

        inQueueX_.EnQue(xLocal);
        inQueueY_.EnQue(yLocal);
    }

    void Compute() {
        // DeQue 自动完成 MTE2 -> Vector 隐式同步
        LocalTensor<half> xLocal = inQueueX_.DeQue<half>();
        LocalTensor<half> yLocal = inQueueY_.DeQue<half>();
        LocalTensor<half> zLocal = outQueueZ_.AllocTensor<half>();

        Add(zLocal, xLocal, yLocal, TILE_LENGTH);

        outQueueZ_.EnQue(zLocal);
        inQueueX_.FreeTensor(xLocal);
        inQueueY_.FreeTensor(yLocal);
    }

    void CopyOut(uint32_t tileIdx) {
        // DeQue 自动完成 Vector -> MTE3 隐式同步
        LocalTensor<half> zLocal = outQueueZ_.DeQue<half>();
        DataCopy(zGm_[tileIdx * TILE_LENGTH], zLocal, TILE_LENGTH);
        outQueueZ_.FreeTensor(zLocal);
    }

    TPipe pipe_;
    TQue<QuePosition::VECIN, BUFFER_NUM>  inQueueX_{"inQueueX"};
    TQue<QuePosition::VECIN, BUFFER_NUM>  inQueueY_{"inQueueY"};
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueZ_{"outQueueZ"};
    GlobalTensor<half> xGm_, yGm_, zGm_;
};

int main() {
    AscendSim::Reset();

    std::vector<half> hX(TOTAL_LENGTH), hY(TOTAL_LENGTH), hZ(TOTAL_LENGTH, half(0.0f));
    for (uint32_t i = 0; i < TOTAL_LENGTH; ++i) {
        float a = static_cast<float>((static_cast<int>(i % 97) - 48)) * 0.125f;
        float b = static_cast<float>((static_cast<int>((i * 7) % 83) - 41)) * 0.25f;
        hX[i] = half(a);
        hY[i] = half(b);
    }

    AscendSim::LaunchVector(BLOCK_DIM, [&]() {
        KernelAdd op;
        op.Init(hX.data(), hY.data(), hZ.data());
        op.Process();
    });

    // 与 CPU 参考值对拍
    float maxErr = 0.0f;
    uint32_t mismatchCount = 0;
    for (uint32_t i = 0; i < TOTAL_LENGTH; ++i) {
        half expected = half(static_cast<float>(hX[i]) + static_cast<float>(hY[i]));
        float err = std::fabs(static_cast<float>(hZ[i]) - static_cast<float>(expected));
        if (err > maxErr) maxErr = err;
        if (hZ[i].bits != expected.bits) ++mismatchCount;
    }

    bool allPass = true;
    if (mismatchCount == 0) {
        std::cout << "[PASS] AddCustom FP16 数值对拍 (" << TOTAL_LENGTH
                  << " elements, max_err=" << std::fixed << std::setprecision(6) << maxErr << ")\n";
    } else {
        std::cout << "[FAIL] AddCustom FP16 数值对拍 | mismatch=" << mismatchCount
                  << ", max_err=" << maxErr << "\n";
        allPass = false;
    }

    if (AscendSim::AllChecksPassed()) {
        std::cout << "[PASS] 昇腾 910B 硬件约束检查 (UB 容量 / 32B 对齐 / 流水同步全绿)\n";
    } else {
        std::cout << "[FAIL] 昇腾 910B 硬件约束检查 | 存在内存/对齐/同步告警\n";
        allPass = false;
    }

    AscendSim::EmitTraceJSON();
    return allPass ? 0 : 1;
}
