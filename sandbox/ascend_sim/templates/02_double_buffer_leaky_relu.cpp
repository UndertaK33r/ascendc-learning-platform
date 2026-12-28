// ============================================================================
// 模板 02：Double Buffer LeakyReLU（BUFFER_NUM=2 双缓冲 + DataCopyPad 非对齐尾块）
// 教学目标：
//   1. 理解 BUFFER_NUM=2 乒乓双缓冲如何让 MTE2 / Vector / MTE3 三级流水真正重叠
//   2. 掌握 DataCopyPad 处理非 32B 对齐尾块（避免对齐告警且绝不越界踩内存）
//   3. 掌握 TBuf<TPosition::VECCALC> 片上临时计算缓冲的复用方式
// ============================================================================

#include "ascendc_sim.h"

#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <vector>

using namespace AscendC;

constexpr uint32_t BLOCK_DIM    = 4;
constexpr uint32_t BUFFER_NUM   = 2;     // 乒乓双缓冲
constexpr uint32_t TILE_LENGTH  = 64;    // 64 * 4B = 256B（32B 整数倍）
constexpr uint32_t TOTAL_LENGTH = 1003;  // 刻意设置非 32B 对齐总长度（1003 * 4B = 4012B）
constexpr float    NEG_SLOPE    = 0.125f;

class KernelLeakyRelu {
public:
    void Init(float* x, float* y, uint32_t totalLength, float alpha) {
        alpha_ = alpha;
        uint32_t blkIdx = GetBlockIdx();
        uint32_t blkNum = GetBlockNum();

        // 均匀切分到 4 个 Vector 核（前 rem 个核多分 1 个元素，保证全覆盖）
        uint32_t baseLen = totalLength / blkNum;
        uint32_t rem     = totalLength % blkNum;
        blockLength_     = baseLen + (blkIdx < rem ? 1u : 0u);
        uint32_t offset  = blkIdx * baseLen + (blkIdx < rem ? blkIdx : rem);

        xGm_.SetGlobalBuffer(x + offset, blockLength_);
        yGm_.SetGlobalBuffer(y + offset, blockLength_);

        // 队列采用双缓冲（Depth=2），每个槽位 256B
        pipe_.InitBuffer(inQueueX_,  BUFFER_NUM, TILE_LENGTH * sizeof(float), "inQueueX");
        pipe_.InitBuffer(outQueueY_, BUFFER_NUM, TILE_LENGTH * sizeof(float), "outQueueY");
        // 临时 UB 缓冲：存放正半部与负半部
        pipe_.InitBuffer(posBuf_, TILE_LENGTH * sizeof(float), "tmpPosBuf");
        pipe_.InitBuffer(negBuf_, TILE_LENGTH * sizeof(float), "tmpNegBuf");
    }

    void Process() {
        uint32_t tileNum = (blockLength_ + TILE_LENGTH - 1u) / TILE_LENGTH;
        for (uint32_t t = 0; t < tileNum; ++t) {
            uint32_t offset = t * TILE_LENGTH;
            uint32_t curLen = std::min<uint32_t>(TILE_LENGTH, blockLength_ - offset);
            bool isAligned  = ((curLen * sizeof(float)) % 32u == 0u);

            CopyIn(offset, curLen, isAligned);
            Compute(curLen);
            CopyOut(offset, curLen, isAligned);
        }
    }

private:
    void CopyIn(uint32_t offset, uint32_t curLen, bool isAligned) {
        LocalTensor<float> xLocal = inQueueX_.AllocTensor<float>();
        if (isAligned) {
            DataCopy(xLocal, xGm_[offset], curLen);
        } else {
            // 非 32B 对齐尾块必须走 DataCopyPad，硬件自动处理尾字节不触发对齐告警
            DataCopyPad(xLocal, xGm_[offset], curLen);
        }
        inQueueX_.EnQue(xLocal);
    }

    void Compute(uint32_t curLen) {
        LocalTensor<float> xLocal   = inQueueX_.DeQue<float>();
        LocalTensor<float> yLocal   = outQueueY_.AllocTensor<float>();
        LocalTensor<float> posLocal = posBuf_.Get<float>();
        LocalTensor<float> negLocal = negBuf_.Get<float>();

        // LeakyReLU(x) = max(x, 0) + alpha * min(x, 0)
        //              = Relu(x) + alpha * (x - Relu(x))
        Relu(posLocal, xLocal, curLen);
        Sub(negLocal, xLocal, posLocal, curLen);
        Muls(negLocal, negLocal, alpha_, curLen);
        Add(yLocal, posLocal, negLocal, curLen);

        outQueueY_.EnQue(yLocal);
        inQueueX_.FreeTensor(xLocal);
    }

    void CopyOut(uint32_t offset, uint32_t curLen, bool isAligned) {
        LocalTensor<float> yLocal = outQueueY_.DeQue<float>();
        if (isAligned) {
            DataCopy(yGm_[offset], yLocal, curLen);
        } else {
            DataCopyPad(yGm_[offset], yLocal, curLen);
        }
        outQueueY_.FreeTensor(yLocal);
    }

    TPipe pipe_;
    TQue<QuePosition::VECIN, BUFFER_NUM>  inQueueX_{"inQueueX"};
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueY_{"outQueueY"};
    TBuf<TPosition::VECCALC> posBuf_{"tmpPosBuf"};
    TBuf<TPosition::VECCALC> negBuf_{"tmpNegBuf"};
    GlobalTensor<float> xGm_, yGm_;
    uint32_t blockLength_ = 0;
    float alpha_ = 0.0f;
};

int main() {
    AscendSim::Reset();

    // 在输出末尾放置 16 个哨兵值，验证 DataCopyPad 严格不越界踩写
    constexpr uint32_t GUARD = 16;
    constexpr float SENTINEL = -9999.25f;

    std::vector<float> hX(TOTAL_LENGTH);
    std::vector<float> hY(TOTAL_LENGTH + GUARD, SENTINEL);
    for (uint32_t i = 0; i < TOTAL_LENGTH; ++i) {
        hX[i] = static_cast<float>(static_cast<int>(i % 41) - 20) * 0.35f;
    }

    AscendSim::LaunchVector(BLOCK_DIM, [&]() {
        KernelLeakyRelu op;
        op.Init(hX.data(), hY.data(), TOTAL_LENGTH, NEG_SLOPE);
        op.Process();
    });

    float maxErr = 0.0f;
    uint32_t mismatch = 0;
    for (uint32_t i = 0; i < TOTAL_LENGTH; ++i) {
        float ref = (hX[i] > 0.0f) ? hX[i] : (hX[i] * NEG_SLOPE);
        float err = std::fabs(hY[i] - ref);
        if (err > maxErr) maxErr = err;
        if (err > 1e-5f) ++mismatch;
    }

    bool guardOk = true;
    for (uint32_t i = 0; i < GUARD; ++i) {
        if (hY[TOTAL_LENGTH + i] != SENTINEL) guardOk = false;
    }

    bool allPass = true;
    if (mismatch == 0) {
        std::cout << "[PASS] DoubleBuffer LeakyReLU 数值对拍 (" << TOTAL_LENGTH
                  << " 非对齐元素, max_err=" << std::scientific << std::setprecision(2) << maxErr << ")\n";
    } else {
        std::cout << "[FAIL] DoubleBuffer LeakyReLU 数值对拍 | mismatch=" << mismatch
                  << ", max_err=" << maxErr << "\n";
        allPass = false;
    }

    if (guardOk) {
        std::cout << "[PASS] DataCopyPad 尾块哨兵保护 (末尾 " << GUARD << " 哨兵零踩写)\n";
    } else {
        std::cout << "[FAIL] DataCopyPad 尾块哨兵保护 | 尾块写出越界污染了哨兵内存\n";
        allPass = false;
    }

    if (AscendSim::AllChecksPassed()) {
        std::cout << "[PASS] 昇腾 910B 硬件约束检查 (双缓冲 UB / 非对齐 DataCopyPad / 同步全绿)\n";
    } else {
        std::cout << "[FAIL] 昇腾 910B 硬件约束检查 | 存在内存/对齐/同步告警\n";
        allPass = false;
    }

    AscendSim::EmitTraceJSON();
    return allPass ? 0 : 1;
}
