# 03｜进阶向量算子：反量化、行归约与广播

在 INT8 矩阵乘产出 `int32_t` 累加矩阵 `acc[M, N]` 之后，通常需要紧跟反量化步骤将其还原为 `half` 类型，并统计每一行的最大值 `rowMax[M]`：

```text
  f[r, c]   = Cast_fp32(acc[r, c]) * wScale[c] * xScale[r]
  rowMax[r] = max_{0 <= c < N} f[r, c]
  y[r, c]   = Cast_fp16_RINT(f[r, c])
```

这里三个输入的生命周期并不相同：`wScale[N]` 按列共享，进核后只需搬入一次并常驻 UB；而 `acc` 与 `xScale` 随行块不断轮换。在这种复用策略下，使用 `TBuf<TPosition::VECCALC>` 配合显式硬件事件同步往往比单纯使用 `TQue` 更灵活。

## 1. 显式事件同步如何配对

使用 `TBuf` 后，硬件不再自动维护队列生产消费关系，必须由开发者通过 `SetFlag<HardEvent::A_B>(id)` 通知下游，并由下游调用 `WaitFlag<HardEvent::A_B>(id)` 等待前置操作完成：

```text
  循环前：SetFlag<V_MTE2>(0)  SetFlag<MTE3_V>(0)

  ┌────────────┐  MTE2_V(0)  ┌─────────────────────────┐  V_MTE3(0)  ┌────────────┐
  │ MTE2 搬入  │────────────►│ Vector 反量化 + RowMax  │────────────►│ MTE3 搬出  │
  │Wait V_MTE2 │◄────────────│ Wait MTE2_V → 算完输入  │◄────────────│Wait V_MTE3 │
  │DataCopyPad │  V_MTE2(0)  │ Set V_MTE2 → Wait MTE3_V│  MTE3_V(0)  │DataCopyPad │
  └────────────┘             └─────────────────────────┘             └────────────┘

  循环后：WaitFlag<V_MTE2>(0)  WaitFlag<MTE3_V>(0)
```

配对时要守住两条边界。首先是释放 `V_MTE2` 的时机必须在 `Brcb` 读完 `xsLocal` 且 `Cast` 读完 `accLocal` 之后，否则下一轮 MTE2 搬入的新行可能提前覆盖旧数据，产生写后读竞态。其次是在写入 `yLocal` 和 `rowMaxLocal` 之前，必须先等待 `HardEvent::MTE3_V`，确保上一轮输出搬运已经读完缓冲。

## 2. 行广播、归约与就近偶数舍入

![Per-Token 反量化向量流水、Brcb 32B 块行广播扩展与 CAST_RINT 偶舍入](/media/diagrams/06-pertoken-brcb-dequant.svg)

首先是 `Brcb(brLocal, xsLocal, repeat)` 行缩放广播。`xScale` 每行只有 1 个 `float`，`Brcb` 每执行 1 次 `repeat` 会从 `xsLocal` 读取 8 个元素，把每个元素复制为一个包含 8 个 `float` 的 32B 块，总共写出 64 个 `float` 即 256 B：

```text
  xsLocal: [ s0, s1, ..., s7 ]
               │   │   Brcb(brLocal, xsLocal, repeat = (curRows + 7) / 8)
               ▼   ▼
  brLocal: [ s0×8 (br[0]) | s1×8 (br[8]) | ... | s7×8 (br[56]) ]
```

广播完成后，对第 `r` 行以 8 列为步长调用 `Mul(fRow[c], fRow[c], brLocal[r * 8u], min(8u, N - c))` 即可完成行缩放。需要特别注意 `repeat` 必须按 `(curRows + 7u) / 8u` 计算；如果误传 `curRows`，输出规模会扩大 8 倍并导致缓冲越界。

其次是 `ReduceMax(reduceTmp, fRow, N)` 行最大值归约。它把长度为 `N` 的 `fRow` 规约结果写入 `reduceTmp.GetValue(0)`，`reduceTmp` 至少应分配 32B。全负数行例如 `[-5, -2, -9]` 应返回 `-2.0f`，不能把初值硬编码为 0；由于 `ReduceMax` 在 `PIPE_V` 异步写入结果，标量侧读取 `.GetValue(0)` 之前应插入 `PipeBarrier<PIPE_ALL>()` 保证可见性。

最后是 `Cast(..., RoundMode::CAST_RINT, N)` 转换。FP16 在 `[2048, 4096)` 区间内的可表示步长为 2，仅偶数精确存在。遇到两个相邻偶数的中点时，`CAST_RINT` 会舍入到尾数最低位为偶数的那一侧，例如 `2049` 舍入为 `2048`，`2051` 和 `2053` 均舍入为 `2052`，`-2049` 舍入为 `-2048`，`-2051` 舍入为 `-2052`。

## 3. 单核 UB 容量核算

以 `N = 256`、`tileRows = 16` 为例，将行步距向上对齐到 16 个元素即 `pitch = (N + 15u) & ~15u`，可以同时保证 `int32_t`、`float` 和 `half` 三种数据类型每一行的首地址都满足 32B 对齐。各缓冲占用如下：

| `TBuf<VECCALC>` 缓冲 | 形状与对齐规则 | 字节数 |
| --- | --- | --- |
| `accBuf_` / `fBuf_` | `16 × 256 × 4 B` 各 1 块 | `32 KiB` |
| `yBuf_` | `16 × 256 × 2 B` | `8 KiB` |
| `wsBuf_` 列缩放常驻 | `256 × 4 B` | `1 KiB` |
| `xsBuf_` / `brBuf_` / `rowMaxBuf_` / `reduceTmpBuf_` | 按 8 行对齐 | 小于 `1 KiB` |
| 合计 | 全核 UB 峰值 | 约 `41.7 KiB`，低于 `192 KiB` |

## 4. 本课练习

本课练习共 7 条测试。请在 `kernel.cpp` 中补全 `KernelPerTokenDequant`，保持 `Init(int32_t* accGm, float* xScaleGm, float* wScaleGm, half* yGm, float* rowMaxGm, uint32_t M, uint32_t N)` 与 `Process()` 签名不变；按行做多核切分并跳过空核，取列步距 `pitch = (N + 15u) & ~15u` 动态计算安全 `tileRows`，确保 UB 不超过 192 KiB；使用显式 `MTE2_V`、`V_MTE2`、`V_MTE3`、`MTE3_V` 同步以及 `DataCopyPad`、`Brcb`、`ReduceMax`、`Cast` 完成反量化与行最大值输出，并在循环结束时回收多余的一对许可。
