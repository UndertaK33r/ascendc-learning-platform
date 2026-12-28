# 04｜Cube 矩阵乘、Fixpipe 与异构跨核协作

大模型计算量的大部分集中在矩阵乘法。在昇腾 910B 达芬奇架构中，矩阵乘由独立的 AIC 核执行，并通常与 2 个 AIV 向量子核组成 1 AIC 对 2 AIV 的协作组，经由 GM 环形工作区衔接完成矩阵乘与后处理反量化。

## 1. 五级片上存储与跨核协作路径

| 存储池 | `TPosition` | 910B 容量 | 读写单元 | 主要用途 |
| --- | --- | --- | --- | --- |
| L1 | `A1` / `B1` | 512 KiB | MTE2 写、MTE1 读 | 从 GM 搬入的左、右矩阵复用缓存 |
| L0A | `A2` | 64 KiB | MTE1 写、Cube 读 | 当前计算的左矩阵分块 |
| L0B | `B2` | 64 KiB | MTE1 写、Cube 读 | 当前计算的右矩阵分块 |
| L0C | `CO1` | 256 KiB | Cube 累加、Fixpipe 读 | INT8 矩阵乘 INT32 累加结果 |
| UB | `VECCALC` | 每 AIV 192 KiB | MTE2、Vector、MTE3 | 两个 AIV 各自的反量化缓存 |

```text
  ======== AIC (Cube, pair = GetBlockIdx()) ========
  GM(A, B) ──MTE2──► L1(A1/B1) ──MTE1──► L0A/L0B(A2/B2) ──Mmad──► L0C(CO1)
             (MTE1_MTE2/MTE2_MTE1)       (M_MTE1/MTE1_M)          (FIX_M)
                                                                     │ Fixpipe (NoQuant / DEQF16)
  GM 环形工作区 workspace[pair][slot = wave % SLOTS] ◄───────────────┘
       │  CrossCoreSetFlag<2, PIPE_FIX>(slot)       ──► 唤醒同组 2 个 AIV
       │◄─CrossCoreWaitFlag<2>(slot + SLOTS)        ──┤ (复用旧槽 & 末尾排空)
       ▼
  ======== 2 × AIV (pair = GetBlockIdx(), sub = GetSubBlockIdx()) ========
  CrossCoreWaitFlag<2>(slot) → 按行对半分 [rb, re)
    · 若 rb >= re (单行空子核) → 仍需发 CrossCoreSetFlag<2,PIPE_MTE2>(slot+SLOTS)
    · 否则 MTE2 读入后即还槽 → Vector 反量化 → MTE3 写回 yGm
```

## 2. 分 K 累加 Mmad 与 Fixpipe 随路反量化

![ND→NZ 分形排布转换与 L1/L0A/L0B → Mmad → L0C → Fixpipe 矩阵乘全链路](/media/diagrams/07-nd2nz-fractal-cube.svg)

受限于 L0A 和 L0B 各 64 KiB 的容量，当归约维度 `K` 大于分块宽度 `MIX_TILE_K = 64` 时，必须沿 `K` 维循环累加。只有首块 `k0 == 0` 时向 `Mmad` 传入 `initZero = true` 以清空 L0C，后续分块均传 `false` 在原地继续累加；待整条 `K` 循环全部完成后，再调用一次 `Fixpipe` 把 L0C 结果写出。

`Fixpipe` 支持两种常见写出模式。`QuantMode_t::NoQuant` 直接写出 `int32_t`，每个元素占 4 B；`QuantMode_t::DEQF16` 在写出途中顺带乘以缩放因子并转换为 `half`，每个元素占 2 B，可将工作区双程流量减半。AIV 侧只需在循环前对 `wScale` 预乘 `1.0f / deqScalar` 即可抵消该预缩放。

需要特别留意 `deqScalar` 的位编码格式。`Fixpipe` 末参接收 `uint64_t`，但硬件读取的是其低 32 位存放的 `float` IEEE-754 位模式，因此必须使用 `PackDeqScalar(deqScalar)`，即通过 `std::memcpy` 拷贝到 `uint32_t` 后再转宽整数。若直接做整型转换，`0.0625f` 会被截断为 `0`。

## 3. 跨核环形槽握手与空子核防死锁

在仿真接口 `LaunchMixAicAiv(aicBlocks, aicFn, aivFn)` 中，AIC 与 AIV 调用 `GetBlockIdx()` 均直接返回协作对号 `pair`，AIV 再用 `GetSubBlockIdx()` 区分 0 号与 1 号子核。在真实硬件上，AIV 的块号覆盖 `0` 到 `2 * aicBlocks - 1`，需要用 `GetBlockIdx() / GetSubBlockNum()` 换算对号。

以环形槽数 `MIX_RING_SLOTS = 2` 为例，AIC 在 `wave >= 2` 覆写旧槽之前必须先调用 `CrossCoreWaitFlag<2>(slot + 2)` 等待两个 AIV 都消费完毕，写完新槽后发出 `CrossCoreSetFlag<2, PIPE_FIX>(slot)`，并在全部循环结束后排空最后 `min(issued, 2)` 个未回收回执。

当某块只有 1 行即 `curRows == 1` 时，`sub = 0` 会分到 `[0, 1)`，而 `sub = 1` 会分到空区间 `[1, 1)`。由于 AIC 必须集齐两个子核的回执才能继续推进，空子核在 `continue` 之前必须补发 `CrossCoreSetFlag<2, PIPE_MTE2>(slot + 2)`，否则会导致 AIC 永久等待。

![1 AIC : 2 AIV 环形工作区跨核同步协议与单行空子核漏发回执死锁反例](/media/diagrams/08-aic-aiv-ring-sync.svg)

```cpp
CrossCoreWaitFlag<2>(slot);
uint32_t halfRows = (curRows + 1u) / 2u;
uint32_t rb = (sub == 0u) ? 0u : halfRows;
uint32_t re = (sub == 0u) ? halfRows : curRows;
if (rb >= re) {
    CrossCoreSetFlag<2, PIPE_MTE2>(slot + MIX_RING_SLOTS);
    continue;
}
```

## 4. 沙盒关键 API 签名速查

本课在 `ascendc_sim.h` 中使用的核心接口签名如下，写代码时请核对参数顺序：

```cpp
// 启动 1 AIC : 2 AIV 协作核函数
AscendSim::LaunchMixAicAiv(aicBlocks, aicFn, aivFn);

// 矩阵乘累加，initZero=true 表示清零 L0C
Mmad(c0, a0, b0, m, n, k, /*initZero=*/(k0 == 0u));

// Fixpipe 写出：NoQuant 写 int32_t，DEQF16 随路缩放写 half
Fixpipe(dstGlobal, c0, m, n, dstStride,
        QuantMode_t::DEQF16, PackDeqScalar(deqScalar));

// 跨核同步：AIC 用 PIPE_FIX 通知就绪，AIV 用 PIPE_MTE2 归还槽位
CrossCoreSetFlag<2, PIPE_FIX>(slot);
CrossCoreWaitFlag<2>(slot);
CrossCoreSetFlag<2, PIPE_MTE2>(slot + MIX_RING_SLOTS);
CrossCoreWaitFlag<2>(slot + MIX_RING_SLOTS);
```

## 5. 本课练习

本课练习共 7 条测试。请在 `kernel.cpp` 中补全 `RunMatmulDequantMix`，保留 `MIX_TILE_M=16`、`MIX_TILE_K=64`、`MIX_RING_SLOTS=2`、`PackDeqScalar` 及函数签名不变；AIC 侧需使用 `A1`、`B1`、`A2`、`B2`、`CO1` 五块缓冲，完成分 `K` 累加 `Mmad`、`Fixpipe` 两种量化模式切换、环形槽复用等待与末尾排空；两个 AIV 分担上下半行，空子核补发回执，启用 `DEQF16` 时提前对 `wScale` 预乘 `1 / deqScalar`。
