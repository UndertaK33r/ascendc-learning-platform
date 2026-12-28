# 04｜分块注意力算子：FlashAttentionScore 与 Online Softmax

在 `CANN-Samples` 与 `ops-transformer` 中，`FlashAttentionScore` 是代表性的大模型融合算子。它不改变注意力本身的数学定义，而是利用 Online Softmax 递推公式，把原本需要写回 HBM 的 $S \times S$ 中间分数矩阵拆成小块留在片上 UB 内流式归约，从而消除中间结果往返外部显存的开销。

## 1. 标准注意力的显存与带宽瓶颈

标准注意力 $O = \text{Softmax}(QK^T / \sqrt{d}) V$ 的非融合实现需要四趟外部访存：写出分数矩阵 $S$、读回 $S$ 计算 Softmax、写出概率矩阵 $P$、再读回 $P$ 与 $V$ 相乘。

以单头 $M = N = 4096$ 且采用 FP32 存储中间分数为例，仅单头 $S$ 就需要 `4096 × 4096 × 4 B = 64 MiB`；如果是 32 个头，四趟读写总量达到 8 GiB。相比之下，昇腾 910B 单个 AIV 的 UB 容量仅有 192 KiB 即 196,608 B，无法容纳整张 $S$ 矩阵。即使只看单行，当 $N = 65536$ 时一行 FP32 分数也需要 256 KiB，依然超过 UB 上限。

## 2. Online Softmax 分块更新公式与手算示例

沿 $K$、$V$ 的序列维将长度为 $N$ 的一行分数切分为块宽 $B_c$，末块长度记为 `curBc = min(Bc, N - j)`。对于每一行查询向量 $r$，UB 中只需要维护三个滚动状态：当前最大值 $m$ 初值为 $-\infty$、归一化分母 $l$ 初值为 0、累积输出向量 $O \in \mathbb{R}^{D}$ 初值为全 0。

处理第 $j$ 块分数 $s_{\text{blk}} \in \mathbb{R}^{\text{curBc}}$ 与值块 $V_{\text{blk}} \in \mathbb{R}^{\text{curBc} \times D}$ 时，按如下公式更新：

$$m_{\text{blk}} = \max_{0 \le k < \text{curBc}} s_k, \qquad m_{\text{new}} = \max(m_{\text{old}}, m_{\text{blk}})$$
$$\alpha = e^{m_{\text{old}} - m_{\text{new}}} \in [0, 1], \qquad p_k = e^{s_k - m_{\text{new}}} \in (0, 1]$$
$$l_{\text{new}} = \alpha \cdot l_{\text{old}} + \sum_{k=0}^{\text{curBc}-1} p_k, \qquad O_{\text{new}} = \alpha \cdot O_{\text{old}} + \sum_{k=0}^{\text{curBc}-1} p_k V_{\text{blk}}[k]$$

遍历完所有分块后，最后只需执行一次除法并转存为 FP16，即 $\text{Out}[r] = \text{Cast}_{\text{fp16}}(O / l)$，结果与全量 Softmax 数学等价。由于每步指数输入都不大于 0，也不会出现大数上溢。

下面用一个两块样例验证递推过程。设 $N = 4$、$B_c = 2$、$D = 2$，分数为 `[100, 101 | 103, 99]`，直接计算 $e^{103}$ 会超过 FP32 上限变为 `Inf`；取 $V_0 = [[1, 0], [0, 2]]$、$V_1 = [[3, 1], [0, 4]]$：

| 分块 | $m_{\text{new}}$ | $\alpha$ | $p = e^{s - m_{\text{new}}}$ | $l_{\text{new}}$ | $O_{\text{new}}$ |
| --- | --- | --- | --- | --- | --- |
| 块 0 | 101 | 0 | `[0.3679, 1.0]` | 1.3679 | `[0.3679, 2.0000]` |
| 块 1 | 103 | $e^{-2} = 0.1353$ | `[1.0, 0.0183]` | 1.2034 | `0.1353 * O_0 + [3, 1] + 0.0183 * [0, 4] = [3.0498, 1.3439]` |

最后计算 $O / l$ 得到 `[2.534, 1.117]`，与全局 Softmax 一致。实现中必须确保旧的 $l$ 与旧的 $O$ 同步乘以修正因子 $\alpha$；若漏掉对 $O$ 的缩放，最终输出就会偏离为 `[2.80, 2.55]`。

![FlashAttentionScore UB 流式分块、Online Softmax 递推状态机与因果掩码跳块图](/media/diagrams/15-flashattention-online-softmax.svg)

## 3. 因果掩码块跳过与 UB 容量核算

在昇腾 910B 上，完整 FlashAttention 通常由 1 个 AIC 计算 `BMM1` 与 `BMM2`，配对的 2 个 AIV 平分行维度，在 192 KiB UB 中完成因果掩码、Online Softmax 与输出重缩放累加，再通过跨核信号衔接。

对于因果掩码，第 $r$ 行只能关注 $c \le r$ 的位置，可见列数记为 `validN = causal ? min(N, r + 1) : N`。当分块起点 $j \ge \text{validN}$ 时，整块都位于遮蔽区，可以直接跳过不搬运也不计算指数，约可节省一半流量和计算量，同时避免了全 $-\infty$ 块因 `(-inf) - (-inf)` 触发 `NaN` 的问题。对角块仅需处理 `curBc = min(Bc, validN - j)` 列。

取 `Bc = 64`、`D = 128`，列步距 `dPitch = AlignUp(D, 16)` 同时满足 `float` 与 `half` 的 32B 对齐，各缓冲占用如下：

| `TBuf<VECCALC>` 缓冲 | 形状与字节 | 占比说明 |
| --- | --- | --- |
| `vBuf_` | `tileBc * dPitch * 4 B = 32 KiB` | 主要占用 |
| `sBuf_` / `pBuf_` / `oBuf_` / `tmpBuf_` | `(2 * bcPitch + 2 * dPitch) * 4 B = 1.5 KiB` | 较小 |
| `outBuf_` / `reduceTmpBuf_` | `dPitch * 2 B + 32 B = 0.3 KiB` | 较小 |
| 峰值合计 | 仅与 $B_c D$ 有关，与序列长 $N$ 无关 | 约 33.8 KiB，低于 192 KiB |

当调用方传入过大的 `Bc` 或 `D` 时，可在 `Init` 中把 `tileBc_` 钳制在 128 KiB 安全预算以内，Online Softmax 的数学结果不受分块宽度影响。

## 4. 沙盒关键 API 签名速查

本课练习使用的核心 `ascendc_sim.h` 接口签名如下：

```cpp
void DataCopy(const LocalTensor<T>& dst, const GlobalTensor<T>& src, uint32_t count);
void DataCopyPad(const LocalTensor<T>& dst, const GlobalTensor<T>& src, uint32_t count);
void Duplicate(const LocalTensor<T>& dst, S scalar, uint32_t count);
void ReduceMax(const LocalTensor<T>& dst, const LocalTensor<T>& src, uint32_t count);
void ReduceSum(const LocalTensor<T>& dst, const LocalTensor<T>& src, uint32_t count);
void Adds(const LocalTensor<T>& dst, const LocalTensor<T>& src, S scalar, uint32_t count);
void Muls(const LocalTensor<T>& dst, const LocalTensor<T>& src, S scalar, uint32_t count);
void Add(const LocalTensor<T>& dst, const LocalTensor<T>& src0, const LocalTensor<T>& src1, uint32_t count);
void Cast(const LocalTensor<DstT>& dst, const LocalTensor<SrcT>& src, RoundMode mode, uint32_t count);
void PipeBarrier<PIPE_ALL>();
```

## 5. 本课练习

本课练习共 7 条测试。请在 `kernel.cpp` 中补全 `KernelOnlineSoftmaxAttention`，保持 `Init(const float* sGm, const float* vGm, half* outGm, uint32_t M, uint32_t N, uint32_t D, uint32_t Bc, bool causal)` 与 `Process()` 签名不变；实现按行多核切分与空核保护，计算 32B 对齐步距 `dPitch_`、`bcPitch_` 与安全 `tileBc_`；使用 `TBuf<VECCALC>` 配合显式 `MTE2_V`、`V_MTE2`、`V_MTE3`、`MTE3_V` 同步流式搬入 `S` 和 `V` 分块，借助 `ReduceMax`、`Adds`、`std::exp`、`ReduceSum`、`Muls`、`Add` 与 `Cast` 完成 Online Softmax，正确处理非整除尾块、大数防溢出与按全局行号截断的 `causal` 掩码跳过。
