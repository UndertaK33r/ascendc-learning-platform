# 02｜Host Tiling 与双缓冲实战：把 192 KiB UB 压榨到极限而不溢出

真实大模型里的张量既动辄十万元素，又常出现 `N = 1003` 这种非 32B 对齐尾数。本课一次打通三个工程基本功：**UB 硬件账本与 Host Tiling**、**双缓冲（`BUFFER_NUM = 2`）流水重叠**，以及 **`DataCopyPad` 吃尾块**。

## 1. 先算死 UB 账本：为什么大张量必须分 Tile？

对 `N = 100,003` 个 `float` 做 `LeakyReLU(x) = x > 0 ? x : alpha * x`，就算分 2 核，单核仅输入 `x` 就要 `50,000 × 4 B ≈ 195.3 KiB`，已直接撑爆 910B 单核 **192 KiB（196,608 B）** UB 上限！

用基础向量原语计算任意 `alpha` 的 `LeakyReLU`（每步间插 `PipeBarrier<PIPE_V>()` 防同流水线 RAW 冒险）：
1. `Relu(pos, x, cnt)` → `pos = max(x, 0)`
2. `Sub(neg, x, pos, cnt)` → `neg = x - pos = min(x, 0)`
3. `Muls(neg, neg, alpha, cnt)` → `neg = alpha * min(x, 0)`
4. `Add(y, pos, neg, cnt)` → `y = pos + neg`

按单 tile 元素数 `T` 和双缓冲 `BUFFER_NUM = 2` 核算全核 UB：

| 缓冲对象 | 类型 | 槽数 | 字节数 |
|---|---|---|---|
| `inQueueX_` | `TQue<VECIN, 2>` | 2 | `8T` |
| `outQueueY_` | `TQue<VECOUT, 2>` | 2 | `8T` |
| `posBuf_` / `negBuf_` | `TBuf<VECCALC>` × 2 | 各 1 | `4T + 4T = 8T` |
| **总计** | **全核 UB** | — | **`24T`（红线 ≤ 196,608 B）** |

因此 `T` 理论上限为 `8,192`（工程安全上限取 `4,096`，仅占 96 KiB）。若漏算双缓冲倍率错选 `T = 10,240`，UB 实占 `240 KiB` 当场炸核。

## 2. 双缓冲如何把搬运气泡吃掉？

- **单缓冲（`BUFFER_NUM = 1`）**：只有一块案板，MTE2、Vector、MTE3 轮流发呆。
- **双缓冲（`BUFFER_NUM = 2`）**：左右双案板乒乓交替。Vector 算第 `i` 块时，MTE2 同步预取第 `i+1` 块！

![Host Tiling 两级切分与 Double Buffer 双缓冲流水重叠时序对比](/media/diagrams/04-tiling-and-double-buffer.svg)

```text
BUFFER_NUM = 1 (串行气泡):
  MTE2  : [In 0]          [In 1]          [In 2]
  Vector:       [Comp 0]        [Comp 1]        [Comp 2]
  MTE3  :             [Out 0]         [Out 1]         [Out 2]

BUFFER_NUM = 2 (1步预取重叠):
  MTE2  : [In 0][In 1][In 2][In 3]
  Vector:       [Comp0][Comp1][Comp2][Comp3]
  MTE3  :              [Out 0][Out 1][Out 2][Out 3]
```

在 `Process()` 循环前先 `CopyIn(0)`，循环第 `i` 轮先 `if (i+1 < myTileNum) CopyIn(i+1)` 再 `Compute(i)` 和 `CopyOut(i)`，FIFO 队列深度 2 自动保证顺序不乱！

```cpp
// 双缓冲 1 步预取流水示例（BUFFER_NUM = 2）
CopyIn(0u, tileLenOf(0u));                     // 预热：先把第 0 块推入 inQueueX
for (uint32_t i = 0u; i < myTileNum_; ++i) {
    if (i + 1u < myTileNum_) {
        CopyIn((i + 1u) * tileLength_, tileLenOf(i + 1u)); // 预取第 i+1 块进第二槽
    }
    Compute(tileLenOf(i));                     // 取出第 i 块计算并立刻 FreeTensor
    CopyOut(i * tileLength_, tileLenOf(i));    // 写回第 i 块结果并立刻 FreeTensor
}
```

> **为什么不会撞车？** 预热后 `inQueueX_` 里占了 1 槽；循环中预取第 `i+1` 块占满第 2 槽，紧接着 `Compute(i)` 按 FIFO 弹出第 `i` 块并在算完后 `FreeTensor` 腾出空槽，下一轮预取正好复用刚释放的槽位！

## 3. Host Tiling 公式与 `DataCopyPad` 尾块分流

由 Host 提前算好 `LeakyReluTiling`，目标是**每个活跃核起点仍 32B 对齐，仅最后一核末尾可能出现非对齐尾块**：

```cpp
uint32_t totalChunks     = (totalLength + 7u) / 8u;
uint32_t blockChunks     = (totalChunks + coreNum - 1u) / coreNum;
uint32_t blockLength     = blockChunks * 8u;                       // 常规核 8 的倍数
uint32_t usedCoreNum     = (totalLength + blockLength - 1u) / blockLength;
uint32_t tailBlockLength = totalLength - (usedCoreNum - 1u) * blockLength;
```

手算验证：`N = 1003, coreNum = 4` → `blockLength = 256`，`usedCoreNum = 4`，`tailBlockLength = 235`（核 3 从对齐偏移 `768` 开始算 `235` 个）；`N = 7, coreNum = 4` → `usedCoreNum = 1`，核 1..3 直接返回！

搬运尾块 `235`（940 B）时，**绝不能向上凑整成 `240` 去调 `DataCopy`**（会多写 5 个 `float` 踩穿输出末尾！），而要按对齐分流调用支持任意长度的 **`DataCopyPad(dst, src, curLen)`**（沙盒精简 3 参，真实硬件附带 `DataCopyExtParams`）：

```cpp
if ((curLen * sizeof(float)) % 32u == 0u) DataCopy(dst, src, curLen);
else                                      DataCopyPad(dst, src, curLen);
```

![32B 硬件对齐刻度与 DataCopy 踩脏邻行 vs DataCopyPad 精准补零对比](/media/diagrams/05-32b-alignment-datacopypad.svg)

## 4. 工程映射与本课练习

决赛代码中 `MakePlan 192 KiB UB 预算搜索`、`ConsumeTiles 双缓冲 TBuf 分配` 与 `对齐 DataCopy / 尾块 DataCopyPad 分流` 正是本课三招的工程放大版。

本课练习共 7 条测试。请在 `kernel.cpp` 中补全：
1. `ComputeLeakyReluTiling(uint32_t totalLength, uint32_t coreNum, uint32_t maxTileElems = 1024u)`：计算核间与 tile 切分，钳制 `tileLength <= 4096` 且为 8 的倍数。
2. `KernelLeakyRelu::Init` / `Process`：启用 `BUFFER_NUM = 2` 双缓冲队列与 `posBuf_/negBuf_`、`PipeBarrier<PIPE_V>()`，对齐走 `DataCopy`、尾块走 `DataCopyPad`，通过 `N = 1003`、`N = 1/7/9`、`N = 100003` 及双缓冲追踪验证。
