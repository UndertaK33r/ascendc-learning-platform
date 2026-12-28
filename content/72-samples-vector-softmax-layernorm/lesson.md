# 02｜CANN-Samples 高阶 Vector：Safe Softmax 数值稳定与 RMSNorm 两趟归约

逐元素算子（如 `AddCustom`、`SinhCustom`）每个输出只看同一个位置的输入，数据流过 UB 一次就能写回 GM。但到了华为 `CANN-Samples` 的 `3_lib` 与 `4_best_practices`（典型代表：`SoftmaxCustom`、`LayerNormCustom`、`RmsNorm`），问题立刻升维——**输出第 $j$ 列依赖整行所有列的统计量（最大值、平方和或方差）**。这就是归约类（Reduction）高阶 Vector 算子的核心挑战。

## 1. 为什么直接算 `exp(x)` 会 FP16 上溢？Safe Softmax 两趟归约

在 Attention 分数归一化里，如果按教科书公式直接计算 $\text{softmax}(x_j) = e^{x_j} / \sum_k e^{x_k}$，在半精度（FP16）下极易瞬间崩溃：
- **FP16 有限最大值仅 `65504`**，而 $e^{11.09} \approx 65512 > 65504$！只要某一行里出现 `x = 12.0`（大模型 logits 中非常常见），`exp(12.0)` 在 FP16 里立刻上溢成 `+Inf`，随后 `+Inf / +Inf = NaN` 污染整行注意力权重。
- **数学恒等解药 —— Safe Softmax**：先求出整行最大值 $m = \max_k x_k$，再做指数平移：

$$\text{softmax}(x_j) = \frac{e^{x_j - m}}{\sum_{k=0}^{D-1} e^{x_k - m}}$$

平移后所有输入 $x_j - m \le 0$，于是 $e^{x_j - m} \in (0, 1]$：**绝对不会上溢**；而且最大值位置必有 $e^0 = 1$，分母恒 $\ge 1$，**绝对不会除零**。代价是整行数据必须在片上 UB 里扫描两趟：
- **Pass 1**：`ReduceMax` 求出标量 $m$ → `Adds(-m)` + `Exp` + `ReduceSum` 求出分母 $S$；
- **Pass 2**：Scalar 计算 `invS = 1.0f / S` → `Muls(invS)` 缩放写出。

## 2. 从 LayerNorm 到 RMSNorm：大模型标配的两趟 UB 归约

LLaMA、Qwen、DeepSeek 等现代大模型用 **RMSNorm** 取代传统 LayerNorm：省去求均值 $\mu$ 与减均值步骤，只保留均方根（Root Mean Square）归一化：

$$\text{rms}(x) = \sqrt{\frac{1}{D}\sum_{j=0}^{D-1} x_j^2 + \varepsilon}, \qquad y_j = \text{half}\!\left(\frac{x_j}{\text{rms}(x)} \cdot \gamma_j\right)$$

虽然最终输出是 `half`（FP16），但 **Pass 1 的平方与归约必须在 FP32 中完成**：若某元素 `x = 300.0`，在 FP16 里 `300^2 = 90000 > 65504` 直接爆 `+Inf`，而 FP32 可轻松承载到 $3.4 \times 10^{38}$。整条两趟 UB 流水清晰如下：

```text
  GM: x[M, D] (float), gamma[D] (float)
   │  MTE2: 循环前常驻搬入 gamma[D]；每行块按行 DataCopyPad 搬入 x[curRows, D]
   ▼  SetFlag/WaitFlag<HardEvent::MTE2_V>
  UB (VECCALC): 对块内每一行 r = 0 .. curRows-1 复用同一块单行 workBuf:
   ├─ Pass 1: Mul(work, xRow, xRow, D)       → PipeBarrier<PIPE_V>()
   │          ReduceSum(redTmp, work, D)     → PipeBarrier<PIPE_V>()
   │          SetFlag/WaitFlag<HardEvent::V_S>  // 必等 Vector 归约写完再让 Scalar 读！
   │          invRms = 1.0f / sqrt(redTmp.GetValue(0) / D + eps)
   └─ Pass 2: Muls(work, xRow, invRms, D)    → PipeBarrier<PIPE_V>()
              Mul(work, work, gammaLocal, D) → PipeBarrier<PIPE_V>()
              Cast(yRow, work, CAST_RINT, D) → PipeBarrier<PIPE_V>()
   │  SetFlag/WaitFlag<HardEvent::V_MTE3>
   ▼  MTE3: 按行 DataCopyPad 写回 y[M, D] (half)
```

![Safe Softmax 与 RMSNorm 192 KiB UB 两趟归约及原地复用流水图](/media/diagrams/14-softmax-rmsnorm-twopass.svg)

## 3. 归约算子三大实战红线：同步、脏尾与全零保护

1. **`ReduceSum` / `ReduceMax` 后读标量前必须同步**：Vector 单元异步执行 `ReduceSum(redTmp, work, D)`，`PipeBarrier<PIPE_V>()` 只保证 Vector 内部指令先后有序，并不能阻止标量核（Scalar）抢跑。因此在 `redTmp.GetValue(0)` 之前必须插入 **`SetFlag/WaitFlag<HardEvent::V_S>`**（或 `PipeBarrier<PIPE_ALL>()`）；同理，`TBuf` 不像 `TQue` 带隐式队列同步，MTE2 搬完后必须显式 **`MTE2_V`**，写完输出交给 MTE3 前必须显式 **`V_MTE3`**，且用 `V_MTE2` / `MTE3_V` 防止下一轮提前覆写缓冲。
2. **非对齐隐藏维 `D` 的脏尾污染**：为了让 `float` 行与 `half` 行在 UB 内每行起点都 32B 对齐，行步距取 `pitch = AlignUp(D, 16)`（16 个 `half` = 32 B，16 个 `float` = 64 B）。但调用 `Mul`、`ReduceSum` 和均值除法时**必须严格传入真实隐藏维 `D` 而非 `pitch`**！例如 `D = 37, pitch = 48` 时，若误写 `ReduceSum(redTmp, work, pitch)`，尾部 11 个位置残留的上一行数据会直接算进平方和，导致整行数值漂移。
3. **全零行防除零**：当输入某一行全为 `0` 时，`sumSq = 0`，全靠 `+ eps` 保证分母 `sqrt(eps) > 0` 不触发 `0 / 0 = NaN`，最终 `0 * invRms * gamma = 0`。

## 4. TBuf 复用账本：大隐藏维 `D = 2048` 严控 192 KiB

新手写 RMSNorm 常为 `xSqBuf`、`normBuf`、`scaledBuf` 各自开一整块 `tileRows × pitch` 缓存，大隐藏维一来立刻爆 UB。其实按行执行时，Pass 1 的 `x^2` 归约完就没用了，Pass 2 的 `x * invRms` 与 `* gamma` 可以**原地复用同一块单行 `workBuf`**（仅 `1 × pitch × 4 B`）！

以 `M = 32, D = 2048`（`pitch = 2048`）对比单核 UB 峰值（上限 **192 KiB**）：
- **不复用（8 行 × 3 份 FP32 中间块 + x/y/gamma）**：`8 + 8 × (8 + 8 + 8 + 8 + 4) = 296 KiB > 192 KiB`（直接溢出！）
- **复用 1 块单行 `workBuf` + 动态行分块（取 10 行）**：
  - 常驻缓冲：`gammaBuf` (`8 KiB`) + `workBuf` (`8 KiB`) + `reduceBuf` (`32 B`) = `16.03 KiB`
  - 行块缓冲：`xBuf` (`10 × 8 KiB = 80 KiB`) + `yBuf` (`10 × 4 KiB = 40 KiB`) = `120 KiB`
  - **单核峰值总计：`136.03 KiB < 192 KiB`**，无论 `M` 多大都稳健不爆仓！

## 5. 本课实战练习

本课练习共 7 条测试。请在 `kernel.cpp` 中补全 `KernelRmsNorm`：
- 保持签名 `Init(float* xGm, float* gammaGm, half* yGm, uint32_t M, uint32_t D, float eps)` 与 `Process()`；
- 支持多核按行均匀切分（含空核保护）、按 UB 预算动态算 `tileRows` 并复用单行 `TBuf<TPosition::VECCALC>`；
- 用 `DataCopyPad` 处理非对齐 `D`，显式完成 `MTE2_V`/`V_MTE2`/`V_S`/`V_MTE3`/`MTE3_V` 同步与 `CAST_RINT` 转 `half`，实现零冒险全绿通关。
