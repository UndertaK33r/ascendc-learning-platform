# 03｜双缓冲流水与 TBuf 临时缓冲：对齐输入的 LeakyReLU

前两课使用 `TQue<..., 1>` 单缓冲队列，且每个计算只有一条 `Add` 指令。本课引入三个工程中常用的机制：

1. **双缓冲（`BUFFER_NUM = 2`）**：将 `TQue` 深度从 1 提到 2，允许 `MTE2`、`Vector`、`MTE3` 跨分块重叠执行。
2. **`TBuf<TPosition::VECCALC>`**：分配只供 `Vector` 核内复用的临时缓冲，不经过队列出入队。
3. **`PipeBarrier<PIPE_V>()`**：当多条向量指令存在读写依赖时，在同流水线内显式插入屏障，防止 RAW（先写后读）数据冒险。

本课选用 `float` 类型 `LeakyReLU(x) = x > 0 ? x : alpha * x`，所有测试用例均保证长度为 8 个 `float`（32B）的倍数；非对齐尾块留到第 04 课单独处理。

## 一、用基础向量指令分解 LeakyReLU

无论 `alpha` 为正还是为负，都可以将 `LeakyReLU` 分解为四条无分支的向量指令：

```text
pos = Relu(x)          // max(x, 0)
neg = Sub(x, pos)      // x - max(x, 0) = min(x, 0)
neg = Muls(neg, alpha) // alpha * min(x, 0)
y   = Add(pos, neg)    // pos + neg
```

检验边界值：`x = 2.0` 时 `pos = 2.0, neg = 0.0`，输出 `2.0`；`x = -2.0, alpha = -0.2` 时 `pos = 0.0, neg = -2.0 × (-0.2) = 0.4`，输出 `0.4`。这种分解不依赖标量分支，也不要求 `alpha >= 0`。

## 二、UB 缓冲账本与双缓冲倍率

`TQue<QuePosition, BUFFER_NUM>` 在 `pipe_.InitBuffer(que, BUFFER_NUM, slotBytes)` 中实际占用的 UB 空间是 **`BUFFER_NUM × slotBytes`**，而 `TBuf<VECCALC>` 只有单份 `slotBytes`。对于单块 `tileLength = T` 个 `float`（4 B/元素）、`BUFFER_NUM = 2`：

| 成员 | 类型 | 槽数 | 字节数 |
| :--- | :--- | :--- | :--- |
| `inQueueX_` | `TQue<VECIN, 2>` | 2 | `2 × 4T = 8T` |
| `outQueueY_` | `TQue<VECOUT, 2>` | 2 | `2 × 4T = 8T` |
| `posBuf_` | `TBuf<VECCALC>` | 1 | `4T` |
| `negBuf_` | `TBuf<VECCALC>` | 1 | `4T` |
| 合计 | — | — | `24T`（上限 196,608 B） |

由此可得单核理论上限 `T <= 196,608 / 24 = 8,192`（即 8,192 个 `float`）。工程中若漏算 `BUFFER_NUM = 2` 而按单缓冲估算 `T = 10,240`，实际 UB 占用将达 `240 KiB`，超过硬件上限。

## 三、双缓冲的流水重叠原理

当 `BUFFER_NUM = 1` 时，一个分块必须等 `MTE2` 搬入、`Vector` 计算、`MTE3` 写回全部完成后，下一块才能复用缓冲，各单元串行等待。开启 `BUFFER_NUM = 2` 后，`inQueueX_` 与 `outQueueY_` 各有两个独立槽位，可实现以下重叠：

```text
时间 →
MTE2   : [In 0][In 1][In 2][In 3]
Vector :       [Comp 0][Comp 1][Comp 2][Comp 3]
MTE3   :               [Out 0][Out 1][Out 2][Out 3]
```

如果采用 1 步预取写法：在循环前先对块 0 执行 `CopyIn`，循环处理第 `i` 块时先预取 `i + 1`，再执行第 `i` 块的 `Compute` 和 `CopyOut`。队列的 FIFO 语义与 `AllocTensor` / `DeQue` 自动阻塞会确保不会覆盖尚未消费的槽位。

## 四、官方 API 详解：`TBuf` 与 `PipeBarrier<PIPE_V>()`

1. **初始化与获取 `TBuf`**
   ```cpp
   pipe_.InitBuffer(posBuf_, tileLength_ * sizeof(float));
   AscendC::LocalTensor<float> posLocal = posBuf_.Get<float>();
   ```
   `TBuf` 用于纯核内临时变量，**不需要** `AllocTensor`、`EnQue`、`DeQue` 或 `FreeTensor`。同一块 `TBuf` 在每次计算结束后即可被下一轮覆盖，前提是所有读取该缓冲的指令已经同步完成。

2. **向量指令与屏障**
   ```cpp
   AscendC::Relu(posLocal, xLocal, curLen);
   AscendC::PipeBarrier<PIPE_V>();
   AscendC::Sub(negLocal, xLocal, posLocal, curLen);
   AscendC::PipeBarrier<PIPE_V>();
   AscendC::Muls(negLocal, negLocal, alpha_, curLen);
   AscendC::PipeBarrier<PIPE_V>();
   AscendC::Add(yLocal, posLocal, negLocal, curLen);
   ```
   Ascend 910B 的 `Vector` 单元允许连续发射多条异步指令。相邻两条指令如果后一条读取前一条的目标张量（或原地覆写 `negLocal`），必须插入 `AscendC::PipeBarrier<PIPE_V>()`。`PIPE_V` 只等待 `Vector` 内部前序指令完成，不阻塞 `MTE2` 和 `MTE3`。

## 五、多核切分（`float` 粒度）与参考流程

`float` 每个元素 4 字节，32B 对齐粒度为 **8 个元素**。因此多核切分与第 02 课完全对称，只需将 `16` 替换为 `8`：

```cpp
uint32_t totalUnits  = (totalLength + 7u) / 8u;
uint32_t baseUnits   = totalUnits / blkNum;
uint32_t remUnits    = totalUnits % blkNum;
uint32_t startUnit   = blkIdx * baseUnits + (blkIdx < remUnits ? blkIdx : remUnits);
uint32_t myUnits     = baseUnits + (blkIdx < remUnits ? 1u : 0u);
uint32_t blockOffset = startUnit * 8u;
```

核内循环按 `tileLength_` 步进（可先写标准顺序循环跑通，再改为循环前预取第 0 块、循环内预取 `i+1` 块的写法，对比 `camodel` 周期数变化）。

## 六、课后练习指南

本课练习文件为 `exercise/kernel.cpp`，评测覆盖三组 CPU 孪生用例（`N=256/tile=64/alpha=0.25/cores=2`、`N=512/tile=64/alpha=0.1/cores=2`、`N=64/tile=32/alpha=-0.2/cores=4`）和一组 `bisheng` + `camodel` 仿真（`N=256/tile=64/cores=2`）。请按顺序完成：

- `TODO 1`：按 8 个 `float`（32B）切分多核区间，空核直接返回。
- `TODO 2`：绑定 `xGm_` / `yGm_`（加 `blockOffset` 偏移），用 `pipe_.InitBuffer` 初始化双缓冲队列 `inQueueX_` / `outQueueY_` 和临时缓冲 `posBuf_` / `negBuf_`。
- `TODO 3`：完成 `CopyIn`（`DataCopy`）、`Compute`（`Relu` → `PipeBarrier` → `Sub` → `PipeBarrier` → `Muls` → `PipeBarrier` → `Add`）和 `CopyOut`（`DataCopy`）。

常见错误：一是 `posBuf_` / `negBuf_` 忘记乘 `sizeof(float)`；二是漏插 `PipeBarrier<PIPE_V>()` 导致 `Sub` 或 `Add` 读到上一指令尚未写完的中间值；三是仍按 `half` 的 16 元素切核而非 `float` 的 8 元素。
