# 08｜分块 Online Softmax：UB 驻留与因果掩码

标准 `Softmax` 需要先完整扫描一整行求出全局最大值 `m`，再扫描第二遍计算指数和 `l`，最后做第三遍除法。当注意力序列长度达到数万时，如果把整张分数矩阵落盘回 Global Memory 再读回，外部显存带宽会立刻成为瓶颈。FlashAttention 的核心技巧是在片上 UB 中按块推进 Online Softmax，只用一遍扫描就同步更新局部最大值、归一化分母与输出累加器。

## 一、Online Softmax 分块递推公式

假设某一行被切分为若干长度为 `Bc` 的分块，处理到第 `j` 块分数向量 $s^{(j)}$ 时，已维护历史最大值 $m_{\text{old}}$、历史指数和 $l_{\text{old}}$ 以及未归一化的历史加权结果 $o_{\text{old}}$。按以下步骤更新即可保证数值稳定且与全局 `Softmax` 数学等价：

$$m_{\text{cur}} = \max(s^{(j)}), \qquad m_{\text{new}} = \max(m_{\text{old}}, m_{\text{cur}})$$

$$\alpha = e^{m_{\text{old}} - m_{\text{new}}}, \qquad p^{(j)} = e^{s^{(j)} - m_{\text{new}}}$$

$$l_{\text{new}} = \alpha \cdot l_{\text{old}} + \sum p^{(j)}, \qquad \text{最后输出 } y^{(j)} = \frac{e^{s^{(j)} - m_{\text{final}}}}{l_{\text{final}}}$$

![FlashAttention Online Softmax 分块递推](/media/diagrams/15-flashattention-online-softmax.svg)

递推的本质在于每当看到更大的局部最大值 $m_{\text{new}}$ 时，用缩放因子 $\alpha = e^{m_{\text{old}} - m_{\text{new}}} \le 1$ 统一修正此前已经累计的指数和与输出值，因此全程不会发生 `exp` 上溢，也不必把所有中间分块同时保存在片上。

## 二、因果掩码与非对齐块尾

在自回归解码或预填充阶段，对于全局行号为 `row` 的查询位置，列下标满足 `col > row` 的位置应当被屏蔽。在分块实现中，可以把整块的掩码判断分为三类：整块位于下三角时无需遮罩；整块位于对角线以上时直接跳过，节省计算；跨过对角线的分块则只对有效区间 `col <= row` 参与求最大值与指数累加，被遮蔽的位置置为一个足够小的负数或直接置零。

## 三、单行 UB 驻留账本与同步细节

以每块长度 `TILE = 64`、`float` 类型为例，核内仅需一个 `TQue<VECIN, 1>` 输入缓冲、一个 `TQue<VECOUT, 1>` 输出缓冲，以及若干 `TBuf<VECCALC>` 临时区用于 `shift`、`exp`、`work` 与归约结果标量，总计占用不足 `2 KiB`，即使序列长度 `S` 增长到数万，片上 UB 占用依然维持常数。

需要注意的是，在每轮读取 `ReduceMax` 与 `ReduceSum` 的结果时，都要在 Vector 与 Scalar 之间插入 `HardEvent::V_S` 与 `HardEvent::S_V` 同步，避免标量侧读到旧值；同时在 `Adds`、`Exp` 与 `Muls` 连续原地复用同一块 `TBuf` 时，必须补齐 `PipeBarrier<PIPE_V>()`。

## 四、课后练习指南

本节练习要求在 `kernel.asc` 中补全 `online_softmax_custom`，输入为形状 `(rows, seqLen)` 的 `FP32` 矩阵，分块大小固定为 `TILE = 64`，`seqLen` 为 `TILE` 的整数倍。核函数按两趟分块方式先在线更新每行的全局最大值 `m` 与指数和 `l`，再逐块重读输入、计算 `exp(x - m) / l` 并写回输出。评测包含 `4×128 2核` 与 `8×256 4核` 两个用例，输入含较大正负值以检验防溢出能力，要求最大绝对误差不超过 `1e-5`。
