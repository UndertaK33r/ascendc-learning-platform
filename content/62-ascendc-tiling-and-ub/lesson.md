# 02｜Host Tiling、双缓冲与非对齐尾块处理

实际推理场景中的张量规模往往远超片上容量，同时还经常出现像 `N = 1003` 这样不能被 32B 整除的长度。本课围绕三个基础工程能力展开：如何根据 UB 容量推导 Host Tiling 参数，如何通过双缓冲让搬运与计算重叠，以及如何使用 `DataCopyPad` 安全处理非对齐尾块。

## 1. 先算 UB 容量：为何大张量必须分 Tile

以 `N = 100,003` 个 `float` 的 `LeakyReLU(x) = x > 0 ? x : alpha * x` 为例。即使平均分给 2 个核，单核仅存放输入 `x` 就需要 `50,000 × 4 B ≈ 195.3 KiB`，已经超过 910B 单核 192 KiB 即 196,608 B 的 UB 上限。因此必须按固定 `tileLength` 分块处理。

在基础向量原语下，任意斜率 `alpha` 的 `LeakyReLU` 可以拆成四步，每两步之间需要插入 `PipeBarrier<PIPE_V>()` 避免同流水线写后读冒险：先执行 `Relu(pos, x, cnt)` 得到 `max(x, 0)`，再用 `Sub(neg, x, pos, cnt)` 得到 `min(x, 0)`，随后用 `Muls(neg, neg, alpha, cnt)` 乘以斜率，最后调用 `Add(y, pos, neg, cnt)` 合并结果。

设单 tile 元素数为 `T`，队列启用双缓冲 `BUFFER_NUM = 2`，全核同时活跃的 UB 占用如下：

| 缓冲对象 | 类型 | 槽数 | 字节数 |
| --- | --- | --- | --- |
| `inQueueX_` | `TQue<VECIN, 2>` | 2 | `8T` |
| `outQueueY_` | `TQue<VECOUT, 2>` | 2 | `8T` |
| `posBuf_` / `negBuf_` | `TBuf<VECCALC>` 各 1 块 | 各 1 | `4T + 4T = 8T` |
| 总计 | 全核 UB | — | `24T`，红线为 196,608 B |

由此可知 `T` 的理论上限是 8,192；工程上常留出余量取 4,096，此时仅占 96 KiB。如果忽略双缓冲的 2 倍系数而误选 `T = 10,240`，UB 实际需求将达到 240 KiB，在编译期检查或运行期就会溢出报错。

## 2. 双缓冲如何减少流水线等待

当 `BUFFER_NUM = 1` 时，输入输出各只有一块缓冲，MTE2 搬入、Vector 计算与 MTE3 搬出只能串行交替，其余单元大部分时间处于空闲等待状态。改为 `BUFFER_NUM = 2` 后，左右两个槽位交替复用：Vector 计算第 `i` 块时，MTE2 可以同时预取第 `i+1` 块。

![Host Tiling 两级切分与 Double Buffer 双缓冲流水重叠时序对比](/media/diagrams/04-tiling-and-double-buffer.svg)

```text
BUFFER_NUM = 1 (串行等待):
  MTE2  : [In 0]          [In 1]          [In 2]
  Vector:       [Comp 0]        [Comp 1]        [Comp 2]
  MTE3  :             [Out 0]         [Out 1]         [Out 2]

BUFFER_NUM = 2 (1步预取重叠):
  MTE2  : [In 0][In 1][In 2][In 3]
  Vector:       [Comp0][Comp1][Comp2][Comp3]
  MTE3  :              [Out 0][Out 1][Out 2][Out 3]
```

对应的代码写法只需要在循环前预热一次 `CopyIn(0)`，然后在每一轮先预取下一块，再依次完成当前块的计算与写出：

```cpp
CopyIn(0u, tileLenOf(0u));
for (uint32_t i = 0u; i < myTileNum_; ++i) {
    if (i + 1u < myTileNum_) {
        CopyIn((i + 1u) * tileLength_, tileLenOf(i + 1u));
    }
    Compute(tileLenOf(i));
    CopyOut(i * tileLength_, tileLenOf(i));
}
```

预热后 `inQueueX_` 占用了 1 个槽位；循环内预取第 `i+1` 块时占满第 2 个槽位，紧接着 `Compute(i)` 按先进先出顺序取出第 `i` 块并在计算结束后调用 `FreeTensor` 释放该槽，正好供下一轮预取使用。

## 3. Host Tiling 公式与 DataCopyPad 尾块分流

核间切分参数建议统一在 Host 侧算好并打包下发，目标是让每个活跃核的起始地址保持 32B 对齐，只允许最后一个活跃核的末尾出现非对齐尾块：

```cpp
uint32_t totalChunks     = (totalLength + 7u) / 8u;
uint32_t blockChunks     = (totalChunks + coreNum - 1u) / coreNum;
uint32_t blockLength     = blockChunks * 8u;
uint32_t usedCoreNum     = (totalLength + blockLength - 1u) / blockLength;
uint32_t tailBlockLength = totalLength - (usedCoreNum - 1u) * blockLength;
```

以 `N = 1003`、`coreNum = 4` 为例，计算得到 `blockLength = 256`、`usedCoreNum = 4`、`tailBlockLength = 235`，其中核 3 从对齐偏移 768 开始处理剩余的 235 个元素。如果 `N = 7`、`coreNum = 4`，则 `usedCoreNum = 1`，其余 3 个核直接返回即可。

搬运尾块 235 个元素即 940 B 时，绝不能为了凑齐 32B 而把搬运长度向上取整为 240，否则会多写 5 个 `float` 覆盖输出缓冲区之外的内存。正确做法是在对齐时使用 `DataCopy`，非对齐尾块改用支持精确长度的 `DataCopyPad`；本沙盒提供了精简三参数形式，真实硬件上需附带 `DataCopyExtParams` 描述字节数与步长：

```cpp
if ((curLen * sizeof(float)) % 32u == 0u) DataCopy(dst, src, curLen);
else                                      DataCopyPad(dst, src, curLen);
```

![32B 硬件对齐刻度与 DataCopy 越界风险 vs DataCopyPad 精确搬运对比](/media/diagrams/05-32b-alignment-datacopypad.svg)

## 4. 本课练习

本课练习共 7 条测试。请在 `kernel.cpp` 中补全两部分内容：首先是 `ComputeLeakyReluTiling(uint32_t totalLength, uint32_t coreNum, uint32_t maxTileElems = 1024u)`，完成核间与 tile 切分，并将 `tileLength` 向下对齐到 8 的倍数且不超过 4096；其次是 `KernelLeakyRelu` 的 `Init` 与 `Process`，启用 `BUFFER_NUM = 2` 双缓冲队列、`posBuf_` 与 `negBuf_` 临时缓冲以及 `PipeBarrier<PIPE_V>()`，对齐块走 `DataCopy` 而尾块走 `DataCopyPad`，覆盖 `N = 1003`、`N = 1/7/9` 和 `N = 100003` 等用例。
