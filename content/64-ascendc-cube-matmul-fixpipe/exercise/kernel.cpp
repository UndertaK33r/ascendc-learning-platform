#pragma once
#include "ascendc_sim.h"
#include <cstdint>
#include <cstring>

using namespace AscendC;

constexpr uint32_t MIX_TILE_M = 16u;
constexpr uint32_t MIX_TILE_K = 64u;
constexpr uint32_t MIX_RING_SLOTS = 2u;

// 910B Fixpipe DEQF16 硬件位编码：将 float 缩放因子的 IEEE-754 位模式装入 uint64_t 低 32 位
inline uint64_t PackDeqScalar(float f) {
    uint32_t bits = 0u;
    std::memcpy(&bits, &f, sizeof(bits));
    return static_cast<uint64_t>(bits);
}

// 第 04 课实战：1 AIC : 2 AIV 混合协作 INT8 矩阵乘 + Fixpipe(NoQuant/DEQF16) + AIV 反量化
// 参数说明：
//   aGm:         [M, K] int8_t  (K 为 32 的倍数)
//   bGm:         [K, N] int8_t  (N 为 16 的倍数)
//   xScaleGm:    [M]    float   每行激活缩放因子
//   wScaleGm:    [N]    float   每列权重缩放因子
//   workspaceGm: GM 环形工作区，每 pair 占 MIX_RING_SLOTS * MIX_TILE_M * N 个元素
//                (useDeqF16=false 时为 int32_t，useDeqF16=true 时为 half)
//   yGm:         [M, N] half    最终输出矩阵
//   useDeqF16:   是否开启 Fixpipe 随路 DEQF16 (HalfC) 量化
//   deqScalar:   DEQF16 随路缩放因子（AIV 侧需对 wScale 乘以 1.0f / deqScalar 抵消）
inline void RunMatmulDequantMix(
    int8_t* aGm, int8_t* bGm,
    float* xScaleGm, float* wScaleGm,
    void* workspaceGm, half* yGm,
    uint32_t M, uint32_t N, uint32_t K,
    uint32_t aicBlocks,
    bool useDeqF16 = false,
    float deqScalar = 1.0f) {
    if (M == 0u || N == 0u || K == 0u || aicBlocks == 0u) {
        return;
    }

    auto aicFn = [=]() {
        // TODO 1 (AIC Cube 侧):
        //   1. 用 GetBlockIdx() 取得 pair，按 tile = pair, pair + aicBlocks, ... 枚举 MIX_TILE_M 行块；
        //   2. 申请 TBuf<A1>, TBuf<B1>, TBuf<A2>, TBuf<B2>, TBuf<CO1>（严格遵守 L1/L0A/L0B/L0C 容量）；
        //   3. 发放初始许可 MTE1_MTE2 / M_MTE1 / FIX_M；
        //   4. 每个 tile 内按 MIX_TILE_K 分块循环：
        //        GM -> L1 (MTE2) -> L0A/L0B (MTE1) -> Mmad(c0, a0, b0, curRows, N, curK, k0 == 0u)；
        //   5. 若 wave >= MIX_RING_SLOTS 先 CrossCoreWaitFlag<2>(slot + MIX_RING_SLOTS)，
        //      再调用 Fixpipe(..., useDeqF16 ? DEQF16 : NoQuant, PackDeqScalar(deqScalar)) 写工作区槽位，
        //      发 FIX_M 与 CrossCoreSetFlag<2, PIPE_FIX>(slot)；
        //   6. 退出循环后回收本地许可，并排空最后 min(issued, MIX_RING_SLOTS) 个跨核回执！
        (void)aGm;
        (void)bGm;
        (void)workspaceGm;
        (void)useDeqF16;
        (void)deqScalar;
    };

    auto aivFn = [=]() {
        // TODO 2 (AIV Vector 侧，1 AIC 配 2 AIV):
        //   1. 在 LaunchMixAicAiv 中 pair = GetBlockIdx()（所属协作对）与 sub = GetSubBlockIdx()（0 或 1）；
        //   2. 申请 UB (TBuf<VECCALC>)，循环前搬入一次 wScale；若 useDeqF16 为真，先用 Muls 预乘 1.0f / deqScalar；
        //   3. 按与 AIC 相同的 tile 顺序循环：
        //        - 先 CrossCoreWaitFlag<2>(slot)
        //        - 按 halfRows = (curRows + 1u) / 2u 把 [0, curRows) 分给 sub=0 和 sub=1
        //        - 【防死锁关键】若 rb >= re（单行空子核），务必先 CrossCoreSetFlag<2, PIPE_MTE2>(slot + MIX_RING_SLOTS) 再 continue！
        //        - MTE2 搬入工作区对应行与 xScale 后立刻发 CrossCoreSetFlag<2, PIPE_MTE2>(slot + MIX_RING_SLOTS)
        //        - Vector 完成 Cast -> Brcb -> Mul(wScale) -> Mul(xScale) -> Cast(half, CAST_RINT)
        //        - MTE3 写回 yGm，退出循环后回收本地事件许可。
        (void)xScaleGm;
        (void)wScaleGm;
        (void)workspaceGm;
        (void)yGm;
        (void)useDeqF16;
        (void)deqScalar;
    };

    AscendSim::LaunchMixAicAiv(aicBlocks, aicFn, aivFn);
}
