# 02｜归约类向量算子：Safe Softmax 与 RMSNorm 两趟归约

逐元素算子如 `AddCustom` 和 `SinhCustom` 只需读取同一位置的输入，数据流过 UB 一遍即可写回。而在 `CANN-Samples` 的 `SoftmaxCustom`、`LayerNormCustom` 与 `RmsNorm` 等归约算子中，第 $j$ 个输出依赖整行所有列的统计量，例如最大值、平方和或方差。因此需要围绕片上两趟扫描、跨单元同步与临时缓冲复用进行设计。

## 1. FP16 指数溢出与 Safe Softmax 两趟归约

在半精度 FP16 下，直接按定义计算 $\text{softmax}(x_j) = e^{x_j} / \sum_k e^{x_k}$ 很容易发生溢出。FP16 能表示的最大有限值是 `65504`，而 $e^{11.09} \approx 65512$ 已经超出该上限。只要输入 logits 中出现 `12.0` 这样常见的数值，`exp(12.0)` 就会变为 `+Inf`，继而产生 `NaN` 污染整行结果。

常用的等价写法是 Safe Softmax，即先求整行最大值 $m = \max_k x_k$，再将所有元素减去 $m$ 后求指数：

$$\text{softmax}(x_j) = \frac{e^{x_j - m}}{\sum_{k=0}^{D-1} e^{x_k - m}}$$

平移后所有指数输入均不大于 0，因此 $e^{x_j - m}$ 落在 $(0, 1]$ 区间内不会上溢；同时最大值位置对应 $e^0 = 1$，分母恒不小于 1，也不会除零。相应地，UB 内的计算需要分为两趟：第一趟通过 `ReduceMax` 求出 $m$，再执行 `Adds(-m)`、`Exp` 和 `ReduceSum` 得到分母 $S$；第二趟在标量单元算出 `invS = 1.0f / S`，再通过 `Muls(invS)` 缩放输出。

## 2. RMSNorm 的两趟 UB 归约流水

与传统 LayerNorm 相比，RMSNorm 省去了均值计算与减均值步骤，只做均方根归一化：

$$\text{rms}(x) = \sqrt{\frac{1}{D}\sum_{j=0}^{D-1} x_j^2 + \varepsilon}, \qquad y_j = \text{half}\!\left(\frac{x_j}{\text{rms}(x)} \cdot \gamma_j\right)$$

虽然最终输出是 `half`，但第一趟的平方与累加必须在 FP32 精度下进行。如果某个元素为 `300.0`，在 FP16 下平方会得到 `90000` 并直接溢出为 `+Inf`，而 FP32 可以轻松表示。整条两趟 UB 流水如下：

```text
  GM: x[M, D] (float), gamma[D] (float)
   │  MTE2: 循环前常驻搬入 gamma[D]；每行块按行 DataCopyPad 搬入 x[curRows, D]
   ▼  SetFlag/WaitFlag<HardEvent::MTE2_V>
  UB (VECCALC): 对块内每一行 r = 0 .. curRows-1 复用同一块单行 workBuf:
   ├─ Pass 1: Mul(work, xRow, xRow, D)       → PipeBarrier<PIPE_V>()
   │          ReduceSum(redTmp, work, D)     → PipeBarrier<PIPE_V>()
   │          SetFlag/WaitFlag<HardEvent::V_S>
   │          invRms = 1.0f / sqrt(redTmp.GetValue(0) / D + eps)
   └─ Pass 2: Muls(work, xRow, invRms, D)    → PipeBarrier<PIPE_V>()
              Mul(work, work, gammaLocal, D) → PipeBarrier<PIPE_V>()
              Cast(yRow, work, CAST_RINT, D) → PipeBarrier<PIPE_V>()
   │  SetFlag/WaitFlag<HardEvent::V_MTE3>
   ▼  MTE3: 按行 DataCopyPad 写回 y[M, D] (half)
```

![Safe Softmax 与 RMSNorm 192 KiB UB 两趟归约及原地复用流水图](/media/diagrams/14-softmax-rmsnorm-twopass.svg)

## 3. 同步、尾列脏数据与全零行保护

归约算子实现中有三处需要重点核查。首先是 Vector 到 Scalar 的同步：`ReduceSum` 和 `ReduceMax` 由 Vector 单元异步执行，`PipeBarrier<PIPE_V>()` 只能保证向量指令之间的顺序，无法阻止标量核提前读取 `redTmp.GetValue(0)`。因此在读取归约标量之前，必须插入 `SetFlag` 与 `WaitFlag<HardEvent::V_S>`，或使用 `PipeBarrier<PIPE_ALL>()`。同时，由于 `TBuf` 不提供队列级自动同步，MTE2 搬入后需要 `MTE2_V`，写回前需要 `V_MTE3`，复用缓冲前还需 `V_MTE2` 和 `MTE3_V`。

其次是非对齐列宽 `D` 的尾列污染问题。为了让 `float` 行与 `half` 行在 UB 内的每行起点都满足 32B 对齐，行步距取 `pitch = AlignUp(D, 16)`。但调用 `Mul`、`ReduceSum` 以及除以 `D` 时，长度参数必须严格传入真实隐藏维 `D` 而非 `pitch`。例如 `D = 37`、`pitch = 48` 时，若误将 `pitch` 传入 `ReduceSum`，尾部 11 个位置残留的上一行数值会被计入平方和，引起整行结果偏差。

最后是全零行保护。当某一输入行全为 0 时，平方和为 0，依赖 `+ eps` 保证分母 `sqrt(eps)` 为正数，即可避免 `0 / 0` 产生 `NaN`，最终输出为 0。

## 4. 复用单行 `workBuf` 控制 UB 占用

如果为平方、归一化和缩放各自分配一块 `tileRows * pitch` 的 FP32 缓冲，当隐藏维 `D = 2048` 时很容易超过 192 KiB。事实上，在逐行计算时，第一趟的平方值在归约完成后不再需要，第二趟计算可以直接原地复用同一块单行 `workBuf`，只占 `1 * pitch * 4 B`。

以 `M = 32`、`D = 2048` 且 `pitch = 2048` 为例：如果不复用并一次处理 8 行，仅三份 FP32 中间块加上输入、输出与 `gamma` 就会达到 296 KiB，超出 192 KiB 上限。改用单行 `workBuf` 并动态取 `tileRows = 10` 时，常驻的 `gammaBuf` 占 8 KiB、`workBuf` 占 8 KiB、`reduceBuf` 占 32 B，行块 `xBuf` 占 80 KiB、`yBuf` 占 40 KiB，总峰值降至 136.03 KiB，无论 `M` 增大到多少都能保持在预算以内。

## 5. 沙盒关键 API 签名速查

本课练习使用的核心 `ascendc_sim.h` 接口签名如下：

```cpp
void DataCopyPad(const LocalTensor<T>& dst, const GlobalTensor<T>& src, uint32_t count);
void DataCopyPad(const GlobalTensor<T>& dst, const LocalTensor<T>& src, uint32_t count);
void Mul(const LocalTensor<T>& dst, const LocalTensor<T>& src0, const LocalTensor<T>& src1, uint32_t count);
void Muls(const LocalTensor<T>& dst, const LocalTensor<T>& src, S scalar, uint32_t count);
void ReduceSum(const LocalTensor<T>& dst, const LocalTensor<T>& src, uint32_t count);
void Cast(const LocalTensor<DstT>& dst, const LocalTensor<SrcT>& src, RoundMode mode, uint32_t count);
void SetFlag<HardEvent::V_S>(int id);
void WaitFlag<HardEvent::V_S>(int id);
```

## 6. 本课练习

本课练习共 7 条测试。请在 `kernel.cpp` 中补全 `KernelRmsNorm`，保持 `Init(float* xGm, float* gammaGm, half* yGm, uint32_t M, uint32_t D, float eps)` 与 `Process()` 签名不变；实现多核按行均匀切分与空核保护，根据 UB 预算动态计算 `tileRows` 并复用单行 `TBuf<TPosition::VECCALC>`；使用 `DataCopyPad` 处理非对齐 `D`，显式配对 `MTE2_V`、`V_MTE2`、`V_S`、`V_MTE3`、`MTE3_V` 同步并使用 `RoundMode::CAST_RINT` 转换为 `half`。
