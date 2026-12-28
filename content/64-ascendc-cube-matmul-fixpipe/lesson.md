# 04｜迈入 Cube 矩阵世界：L1/L0/L0C、Mmad、Fixpipe 与 1 AIC : 2 AIV 协作

大模型 90% 以上算力来自矩阵乘法。在昇腾 910B 达芬奇架构中，矩阵乘由独立的 **AIC（Cube 核）** 执行，并与 **2 个 AIV（向量子核）** 组成 **1 AIC : 2 AIV** 异构协作对，通过 GM 环形工作区接力完成“INT8 矩阵乘 + 反量化”。

## 1. 达芬奇五级片上存储地图

| 存储池 | `TPosition` | 910B 容量 | 读写流水线 | 装什么数据 |
|---|---|---|---|---|
| **L1** | `A1` / `B1` | **512 KiB** | MTE2 写 / MTE1 读 | 从 GM 搬入的 `A`/`B` 复用缓存 |
| **L0A** | `A2` | **64 KiB** | MTE1 写 / Cube 读 | 左矩阵 `A` 分块 |
| **L0B** | `B2` | **64 KiB** | MTE1 写 / Cube 读 | 右矩阵 `B` 分块 |
| **L0C** | `CO1` | **256 KiB** | Cube 累加 / Fixpipe 读 | `INT8×INT8→INT32` 矩阵累加器 |
| **UB** | `VECCALC` | **192 KiB / AIV** | MTE2 / Vector / MTE3 | 2 个 AIV 各自的反量化缓存 |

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
    · 若 rb >= re (单行空子核！) → 务必仍发 CrossCoreSetFlag<2,PIPE_MTE2>(slot+SLOTS)!
    · 否则 MTE2 读入后即还槽 → Vector 反量化 → MTE3 写回 yGm
```

## 2. `Mmad` 分 K 累加与 `Fixpipe` 随路 `DEQF16`

![ND→NZ 分形排布转换与 L1/L0A/L0B → Mmad → L0C → Fixpipe 矩阵乘全链路](/media/diagrams/07-nd2nz-fractal-cube.svg)

1. **分 K 累加不爆 64 KiB L0A/L0B**：当 `K > MIX_TILE_K (64)` 时，按 64 列循环；**仅首块 `k0 == 0` 传 `initZero = true` 清零 L0C**，后续块传 `false` 原地累加！K 循环全部结束再调一次 `Fixpipe`。
2. **`Fixpipe` 随路 `DEQF16`（HalfC 流量减半）**：
   - `QuantMode_t::NoQuant`：写出 `int32_t`（4 B/元素）。
   - `QuantMode_t::DEQF16`：随路乘以缩放因子并转 `half`（2 B/元素），**工作区带宽直接减半**！AIV 循环前对 `wScale` 预乘 `1.0f / deqScalar` 即可无损抵消。
   - **硬件位编码细节**：与真实 910B（见 `HalfCDeqScalarForK 硬件位编码`）一致，`Fixpipe` 末参 `deqScalar` 是 `uint64_t`，低 32 位存放 `float` 的 IEEE-754 位模式，须用 `PackDeqScalar(deqScalar)`（`memcpy` 到 `uint32_t`）打包传入，绝不能把 `0.0625f` 直接隐式转整型 `0`！

## 3. 1 AIC : 2 AIV 跨核握手与防死锁铁律

在沙盒 `LaunchMixAicAiv(aicBlocks, aicFn, aivFn)` 中，AIC 与 AIV 的 `GetBlockIdx()` 均直接返回协作对号 `pair ∈ [0, aicBlocks)`，AIV 用 `sub = GetSubBlockIdx()`（0/1）区分两子核（提示：真实硬件 `kernel.asc:532` 中 AIV 块号覆盖 `0..2*aicBlocks-1`，需写 `GetBlockIdx() / GetSubBlockNum()`）。

环形槽协议（`MIX_RING_SLOTS = 2`）：
- AIC 在 `wave >= 2` 覆写旧槽前先 `CrossCoreWaitFlag<2>(slot + 2)`，写完发 `CrossCoreSetFlag<2, PIPE_FIX>(slot)`；循环结束回收本地许可并排空最后 `min(issued, 2)` 个回执。
- **单行空子核防死锁**：当 `curRows == 1` 时，`sub = 0` 拿 `[0, 1)`，`sub = 1` 拿空区间 `[1, 1)`。AIC 必须集齐两份回执才会放行，因此空子核 `rb >= re` 时**必须先补发 `CrossCoreSetFlag<2, PIPE_MTE2>(slot + 2)` 再 `continue`**！

![1 AIC : 2 AIV 环形工作区跨核同步协议与单行空子核漏发回执死锁反例](/media/diagrams/08-aic-aiv-ring-sync.svg)

```cpp
// AIV 侧跨核接收与防死锁标准写法（pair = GetBlockIdx(), sub = GetSubBlockIdx()）
CrossCoreWaitFlag<2>(slot);                                  // 1. 等 AIC Fixpipe 完成
uint32_t halfRows = (curRows + 1u) / 2u;
uint32_t rb = (sub == 0u) ? 0u : halfRows;
uint32_t re = (sub == 0u) ? halfRows : curRows;
if (rb >= re) {                                              // 2. 单行空子核保护！
    CrossCoreSetFlag<2, PIPE_MTE2>(slot + MIX_RING_SLOTS);   //    必须补发回执防死锁
    continue;
}
```

## 4. 工程映射与本课练习

对照 `ResidentProducer 完整 AIC 生产与排空` 与 `ConsumeTiles 空子核安全回执`，今天的代码就是决赛核心引擎的精简教学版。

本课练习共 7 条测试。请在 `kernel.cpp` 中补全 `RunMatmulDequantMix`：
- 保持 `MIX_TILE_M=16, MIX_TILE_K=64, MIX_RING_SLOTS=2`、`PackDeqScalar` 与 `RunMatmulDequantMix(...)` 签名；
- AIC 使用 `TBuf<A1/B1/A2/B2/CO1>`、分 K `Mmad`、`Fixpipe(NoQuant/DEQF16, PackDeqScalar(...))`、环形复用等待与末尾排空；
- 2 个 AIV 分担上下半行、单行空子核补发回执、`DEQF16` 时 `wScale` 预乘 `1/deqScalar`，全五池合规且零死锁。
