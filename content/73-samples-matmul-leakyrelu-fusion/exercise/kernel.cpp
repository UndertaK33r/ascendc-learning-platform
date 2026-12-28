#pragma once
#include "ascendc_sim.h"
#include <cstdint>
#include <cstring>

using namespace AscendC;

// CANN-Samples 实战 03：融合标杆 MatmulLeakyReluCustom (1 AIC : 2 AIV)
// 计算链路：INT8 A[M,K] x INT8 B[K,N] -> Fixpipe DEQF16(dequantScale) -> LeakyReLU(alpha) -> half C[M,N]
// 要求：
//   1. 使用 AscendSim::LaunchMixAicAiv(aicBlocks, aicFn, aivFn) 启动 1 AIC : 2 AIV 异构融合
//   2. AIC 走完整 L1(A1/B1) -> L0A/L0B(A2/B2) -> Mmad(L0C, initZero=(k0==0)) -> Fixpipe(DEQF16)
//      写共享 2 槽环形工作区 workspaceGm，并遵守回绕等待与循环末尾 drain 排空协议
//   3. 2 个 AIV 子核对半分行读工作区，MTE2 搬完即回发 CrossCoreSetFlag(slot + FUSION_RING_SLOTS)；
//      单行空子核 (rb >= re) 必须补发回执防死锁！
//   4. AIV 用 Relu / Mins / Muls / Add 实现兼容负值 alpha 的 LeakyReLU，并 CAST_RINT 写回 half cGm

constexpr uint32_t FUSION_TILE_M = 16u;
constexpr uint32_t FUSION_TILE_K = 64u;
constexpr uint32_t FUSION_RING_SLOTS = 2u;

inline uint64_t PackDeqScale(float f) {
    uint32_t bits = 0u;
    std::memcpy(&bits, &f, sizeof(bits));
    return static_cast<uint64_t>(bits);
}

inline void RunMatmulLeakyRelu(
    int8_t* aGm, int8_t* bGm,
    half* workspaceGm, half* cGm,
    uint32_t M, uint32_t N, uint32_t K,
    float dequantScale, float alpha,
    uint32_t aicBlocks) {
    if (M == 0u || N == 0u || K == 0u || aicBlocks == 0u) {
        return;
    }

    // TODO 1: 计算总 M-Tile 数 totalTiles = (M + FUSION_TILE_M - 1u) / FUSION_TILE_M。
    // TODO 2: 编写 aicFn：
    //         - 通过 TPipe 分配 A1/B1/A2/B2/CO1 五块片上缓冲（严控容量上限）
    //         - 遍历 tile = pair; tile < totalTiles; tile += aicBlocks
    //         - 分 K 维循环：MTE2(GM->L1) -> MTE1(L1->L0A/L0B) -> Cube Mmad(initZero=(k0==0))
    //         - 当 wave >= FUSION_RING_SLOTS 时 CrossCoreWaitFlag<2>(slot + FUSION_RING_SLOTS)
    //         - 调用 Fixpipe(..., QuantMode_t::DEQF16, PackDeqScale(dequantScale)) 写环形槽并 CrossCoreSetFlag<2, PIPE_FIX>(slot)
    //         - 循环后回收本地许可，并排空最后 min(issued, FUSION_RING_SLOTS) 个跨核回执
    // TODO 3: 编写 aivFn：
    //         - 通过 TPipe 分配 UB 缓冲（inHalfBuf, vBuf, posBuf, negBuf, outHalfBuf）
    //         - 每轮 CrossCoreWaitFlag<2>(slot)，按 sub = GetSubBlockIdx() 将 curRows 对半分行 [rb, re)
    //         - 若 rb >= re（单行空子核），立即补发 CrossCoreSetFlag<2, PIPE_MTE2>(slot + FUSION_RING_SLOTS) 并 continue
    //         - MTE2 读槽位并立即还槽 -> Cast(F32) -> Relu + Mins(0) + Muls(alpha) + Add -> Cast(half, CAST_RINT) -> MTE3 写回 cGm
    // TODO 4: 调用 AscendSim::LaunchMixAicAiv(aicBlocks, aicFn, aivFn);
    (void)aGm;
    (void)bGm;
    (void)workspaceGm;
    (void)cGm;
    (void)dequantScale;
    (void)alpha;
}
