# 03｜进阶 Vector 算子：Per-Token 反量化、ReduceMax 与 Brcb 广播

INT8 矩阵乘产出 `int32_t` 累加结果 `acc[M, N]` 后，需要立刻接上**反量化（Dequantization）**还原为 `half` 并统计每行最大值 `rowMax[M]`：

```text
  f[r, c]   = Cast_fp32(acc[r, c]) * wScale[c] * xScale[r]
  rowMax[r] = max_{0 <= c < N} f[r, c]     (ReduceMax 行归约)
  y[r, c]   = Cast_fp16_RINT(f[r, c])      (就近向偶数舍入)
```

三个输入的生命周期完全不同：`wScale[N]` 按列共享、**进核加载一次常驻 UB**；`acc` 与 `xScale` 随行块轮换。因此本课走出 `TQue` 黑盒，改用 **`TBuf<TPosition::VECCALC>` + 显式硬件事件同步**。

## 1. 显式事件同步：`SetFlag` / `WaitFlag` 怎么配对？

把 `SetFlag<HardEvent::A_B>(id)` 看作“A 流水线盖章放行给 B”，`WaitFlag` 则是“B 等到印章才开工”：

```text
  循环前：SetFlag<V_MTE2>(0)  SetFlag<MTE3_V>(0)  （发放初始空槽许可）

  ┌────────────┐  MTE2_V(0)  ┌─────────────────────────┐  V_MTE3(0)  ┌────────────┐
  │ MTE2 搬入  │────────────►│ Vector 反量化 + RowMax  │────────────►│ MTE3 搬出  │
  │Wait V_MTE2 │◄────────────│ Wait MTE2_V → 算完输入  │◄────────────│Wait V_MTE3 │
  │DataCopyPad │  V_MTE2(0)  │ Set V_MTE2 → Wait MTE3_V│  MTE3_V(0)  │DataCopyPad │
  └────────────┘             └─────────────────────────┘             └────────────┘

  循环后：WaitFlag<V_MTE2>(0)  WaitFlag<MTE3_V>(0) （回收末尾多余的一对许可）
```

两条安全底线：
- **释放 `V_MTE2` 的最早时机**：必须在 `Brcb` 读完 `xsLocal` 且 `Cast` 读完 `accLocal` 之后，提前放行会触发 WAR 竞态（新行覆盖旧行）！
- **写 `yLocal` 和 `rowMaxLocal` 之前**：必须先 `WaitFlag<HardEvent::MTE3_V>(EVENT_ID0)`，防止覆写 MTE3 正在读的上一轮输出。

## 2. 三件进阶向量武器

![Per-Token 反量化向量流水、Brcb 32B 块行广播扩展与 CAST_RINT 偶舍入](/media/diagrams/06-pertoken-brcb-dequant.svg)

### ① `Brcb(brLocal, xsLocal, repeat)` —— 行缩放广播
`xScale` 每行只有 1 个 `float`，`Brcb` 每 **1 次 `repeat`** 读取 `xsLocal` 中 **8 个元素**，把每个元素复制成一个 32B 块（8 个 `float`），共写出 **64 个 `float`**（256B）：

```text
  xsLocal: [ s0, s1, ..., s7 ]
               │   │   Brcb(brLocal, xsLocal, repeat = (curRows + 7) / 8)
               ▼   ▼
  brLocal: [ s0×8 (br[0]) | s1×8 (br[8]) | ... | s7×8 (br[56]) ]
```

之后对第 `r` 行以 8 列为步长调 `Mul(fRow[c], fRow[c], brLocal[r * 8u], min(8u, N - c))` 即可完成行缩放。**切记** `repeat = (curRows + 7u) / 8u`，绝不能直接传 `curRows`（会 8 倍写爆 `brLocal`）！

### ② `ReduceMax(reduceTmp, fRow, N)` —— 行级最大值
`ReduceMax` 将长度为 `N` 的 `fRow` 规约出最大值存入 `reduceTmp.GetValue(0)`（为 `reduceTmp` 至少分配 32B）。注意两处细节：
- 全负数行 `[-5, -2, -9]` 应精确返回 `-2.0f`（不能手写初值 `0.0f`）；
- `ReduceMax` 在 `PIPE_V` 写结果，紧跟标量 `.GetValue(0)` 前插入 `PipeBarrier<PIPE_ALL>()` 确保 Vector→Scalar 可见。

### ③ `Cast(..., RoundMode::CAST_RINT, N)` —— 就近向偶数舍入
fp16 在 `[2048, 4096)` 步长为 2（仅偶数精确可表示）。遇到正中点时 `CAST_RINT` 向尾数偶侧舍入：`2049 → 2048`、`2051 → 2052`、`2053 → 2052`、`-2049 → -2048`、`-2051 → -2052`。

### ④ 单核 UB 硬件账本（以 `N = 256`、`tileRows = 16` 为例）

| 缓冲对象 (`TBuf<VECCALC>`) | 形状 / 对齐规则 | 字节数 |
|---|---|---|
| `accBuf_` / `fBuf_` | `16 × 256 × 4 B` × 2 | `32 KiB` |
| `yBuf_` | `16 × 256 × 2 B` | `8 KiB` |
| `wsBuf_`（列缩放常驻） | `256 × 4 B` | `1 KiB` |
| `xsBuf_` / `brBuf_` / `rowMaxBuf_` / `reduceTmpBuf_` | 按 8 行对齐 | `< 1 KiB` |
| **合计** | **全核 UB 峰值** | **≈ 41.7 KiB ≪ 192 KiB** |

行步距向上对齐到 16 元素（`pitch = (N + 15u) & ~15u`），能同时保证 `int32_t`（64B）、`float`（64B）与 `half`（32B）每一行首地址全部 32B 对齐！

## 3. 工程映射与本课练习

打开决赛 `ConsumeTiles 反量化链路`，你会看到完全一致的流程：L543–544 发初始许可、L590–592 `Cast(CAST_RINT)` + `Brcb`、L597–602 先乘 `ww`、L599 释放 `V_MTE2`、再乘 `br`、L604–610 等 `MTE3_V` 写回 `half`、L615–616 回收许可。

本课练习共 7 条测试。请在 `kernel.cpp` 中补全 `KernelPerTokenDequant`：
- 保持签名 `Init(int32_t* accGm, float* xScaleGm, float* wScaleGm, half* yGm, float* rowMaxGm, uint32_t M, uint32_t N)` 与 `Process()`；
- 按行多核切分（跳过空核），列步距 `pitch = (N + 15u) & ~15u`，动态选安全 `tileRows` 严守 192 KiB UB；
- 用显式 `MTE2_V / V_MTE2 / V_MTE3 / MTE3_V` + `DataCopyPad` + `Brcb` + `ReduceMax` + `Cast(CAST_RINT)` 实现全流程并回收许可。
