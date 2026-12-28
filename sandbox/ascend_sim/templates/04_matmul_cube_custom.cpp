// ============================================================================
// 模板 04：Matmul Cube Custom（L1/L0A/L0B/L0C + Mmad INT8->INT32 + Fixpipe DEQF16）
// 教学目标：
//   1. 理解昇腾 910B DaVinci Cube 完整存储层级：GM -> L1(A1/B1) -> L0A/L0B(A2/B2) -> L0C(CO1) -> GM
//   2. 掌握 K 维累加分块（initZero=true 首块清零、后续块累加）与完整 Cube 事件屏障
//      （MTE2_MTE1 / MTE1_M / M_MTE1 / MTE1_MTE2 / FIX_M）
//   3. 掌握 Fixpipe 随路反量化（QuantMode_t::DEQF16 + IEEE-754 float32 deqScalar -> half 输出）
// ============================================================================

#include "ascendc_sim.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <vector>

using namespace AscendC;

constexpr uint32_t M_DIM  = 64;
constexpr uint32_t N_DIM  = 64;
constexpr uint32_t K_DIM  = 128;
constexpr uint32_t TILE_M = 32;
constexpr uint32_t TILE_N = 32;
constexpr uint32_t TILE_K = 64; // TILE_K=64B, TILE_N=32B，均严格满足 32B 对齐

constexpr uint32_t M_TILES = M_DIM / TILE_M; // 2
constexpr uint32_t N_TILES = N_DIM / TILE_N; // 2
constexpr uint32_t K_TILES = K_DIM / TILE_K; // 2
constexpr uint32_t CUBE_BLOCKS = 2;

static inline uint64_t PackDeqScalarF32(float scale) {
    uint32_t bits = 0;
    std::memcpy(&bits, &scale, sizeof(bits));
    return static_cast<uint64_t>(bits);
}

class KernelMatmulCube {
public:
    void Init(int8_t* a, int8_t* b, half* c, uint64_t deqScalar) {
        aGm_.SetGlobalBuffer(a, M_DIM * K_DIM);
        bGm_.SetGlobalBuffer(b, K_DIM * N_DIM);
        cGm_.SetGlobalBuffer(c, M_DIM * N_DIM);
        deqScalar_ = deqScalar;

        // 严格按 910B 达芬奇存储层级申请片上空间：
        // L1 (512KB) <- A1, B1
        // L0A (64KB) <- A2,  L0B (64KB) <- B2
        // L0C (256KB) <- CO1 (INT32 累加器)
        pipe_.InitBuffer(bufA1_, TILE_M * TILE_K * sizeof(int8_t),  "L1_A1");
        pipe_.InitBuffer(bufB1_, TILE_K * TILE_N * sizeof(int8_t),  "L1_B1");
        pipe_.InitBuffer(bufA2_, TILE_M * TILE_K * sizeof(int8_t),  "L0A_A2");
        pipe_.InitBuffer(bufB2_, TILE_K * TILE_N * sizeof(int8_t),  "L0B_B2");
        pipe_.InitBuffer(bufC0_, TILE_M * TILE_N * sizeof(int32_t), "L0C_CO1");
    }

    void Process() {
        LocalTensor<int8_t>  a1 = bufA1_.Get<int8_t>();
        LocalTensor<int8_t>  b1 = bufB1_.Get<int8_t>();
        LocalTensor<int8_t>  a2 = bufA2_.Get<int8_t>();
        LocalTensor<int8_t>  b2 = bufB2_.Get<int8_t>();
        LocalTensor<int32_t> c0 = bufC0_.Get<int32_t>();

        uint32_t blkIdx = GetBlockIdx();
        uint32_t blkNum = GetBlockNum();
        uint32_t totalOutTiles = M_TILES * N_TILES;

        for (uint32_t t = blkIdx; t < totalOutTiles; t += blkNum) {
            uint32_t mTile = t / N_TILES;
            uint32_t nTile = t % N_TILES;
            uint32_t m0 = mTile * TILE_M;
            uint32_t n0 = nTile * TILE_N;

            // K 维切分循环：在 L0C 上累加多个 K-tile
            for (uint32_t kTile = 0; kTile < K_TILES; ++kTile) {
                uint32_t k0 = kTile * TILE_K;

                // Stage 1 (MTE2): GM -> L1（逐行按 32B 对齐搬入当前子块）
                for (uint32_t r = 0; r < TILE_M; ++r) {
                    DataCopy(a1[r * TILE_K], aGm_[(m0 + r) * K_DIM + k0], TILE_K);
                }
                for (uint32_t p = 0; p < TILE_K; ++p) {
                    DataCopy(b1[p * TILE_N], bGm_[(k0 + p) * N_DIM + n0], TILE_N);
                }
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);

                // Stage 2 (MTE1): L1 -> L0A / L0B
                DataCopy(a2, a1, TILE_M * TILE_K);
                DataCopy(b2, b1, TILE_K * TILE_N);
                SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
                WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);

                // Stage 3 (CUBE): L0A x L0B -> L0C（首 K 块清零，后续块累加）
                bool initZero = (kTile == 0u);
                Mmad(c0, a2, b2, TILE_M, TILE_N, TILE_K, initZero);

                // WAR 同步：确保 Cube 消费完 L0A/L0B 且 MTE1 消费完 L1，才允许下一 K 块覆盖
                if (kTile + 1u < K_TILES) {
                    SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
                    WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
                    SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
                }
            }

            // Stage 4 (FIXPIPE): L0C (INT32) -> 随路 DEQF16 反量化 -> GM (FP16)
            Fixpipe<half>(cGm_[m0 * N_DIM + n0], c0, TILE_M, TILE_N, N_DIM,
                          QuantMode_t::DEQF16, deqScalar_);

            // 确保 Fixpipe 排空 L0C 后，下一个输出块再写入 L0C
            SetFlag<HardEvent::FIX_M>(EVENT_ID0);
            WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
        }
    }

private:
    TPipe pipe_;
    TBuf<TPosition::A1>  bufA1_{"L1_A1"};
    TBuf<TPosition::B1>  bufB1_{"L1_B1"};
    TBuf<TPosition::A2>  bufA2_{"L0A_A2"};
    TBuf<TPosition::B2>  bufB2_{"L0B_B2"};
    TBuf<TPosition::CO1> bufC0_{"L0C_CO1"};
    GlobalTensor<int8_t> aGm_, bGm_;
    GlobalTensor<half>   cGm_;
    uint64_t deqScalar_ = 0;
};

int main() {
    AscendSim::Reset();

    std::vector<int8_t> hA(M_DIM * K_DIM);
    std::vector<int8_t> hB(K_DIM * N_DIM);
    std::vector<half>   hC(M_DIM * N_DIM, half(0.0f));

    for (uint32_t i = 0; i < M_DIM; ++i) {
        for (uint32_t p = 0; p < K_DIM; ++p) {
            hA[i * K_DIM + p] = static_cast<int8_t>(((i * 5 + p * 3) % 23) - 11);
        }
    }
    for (uint32_t p = 0; p < K_DIM; ++p) {
        for (uint32_t j = 0; j < N_DIM; ++j) {
            hB[p * N_DIM + j] = static_cast<int8_t>(((p * 7 + j * 11) % 19) - 9);
        }
    }

    constexpr float DEQ_SCALE = 0.005f;
    uint64_t deqScalar = PackDeqScalarF32(DEQ_SCALE);

    AscendSim::LaunchVector(CUBE_BLOCKS, [&]() {
        KernelMatmulCube op;
        op.Init(hA.data(), hB.data(), hC.data(), deqScalar);
        op.Process();
    });

    // 与 CPU 参考矩阵乘 + DEQF16 对拍
    float maxErr = 0.0f;
    uint32_t mismatch = 0;
    for (uint32_t i = 0; i < M_DIM; ++i) {
        for (uint32_t j = 0; j < N_DIM; ++j) {
            int32_t acc = 0;
            for (uint32_t p = 0; p < K_DIM; ++p) {
                acc += static_cast<int32_t>(hA[i * K_DIM + p]) *
                       static_cast<int32_t>(hB[p * N_DIM + j]);
            }
            half expected(static_cast<float>(acc) * DEQ_SCALE);
            half got = hC[i * N_DIM + j];
            float err = std::fabs(static_cast<float>(got) - static_cast<float>(expected));
            if (err > maxErr) maxErr = err;
            if (got.bits != expected.bits) ++mismatch;
        }
    }

    bool allPass = true;
    if (mismatch == 0) {
        std::cout << "[PASS] Cube Matmul INT8->INT32 + Fixpipe DEQF16 对拍 ("
                  << M_DIM << "x" << N_DIM << "x" << K_DIM
                  << ", FP16 逐位一致, max_err=" << std::fixed << std::setprecision(6) << maxErr << ")\n";
    } else {
        std::cout << "[FAIL] Cube Matmul INT8->INT32 + Fixpipe DEQF16 对拍 | mismatch=" << mismatch
                  << ", max_err=" << maxErr << "\n";
        allPass = false;
    }

    if (AscendSim::AllChecksPassed()) {
        std::cout << "[PASS] 昇腾 910B 硬件约束检查 (L1/L0A/L0B/L0C 容量与 Cube 事件屏障全绿)\n";
    } else {
        std::cout << "[FAIL] 昇腾 910B 硬件约束检查 | 存在内存/对齐/同步告警\n";
        allPass = false;
    }

    AscendSim::EmitTraceJSON();
    return allPass ? 0 : 1;
}
