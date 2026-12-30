# 09｜分块 Online Softmax：FlashAttention UB 驻留与因果掩码

标准 Attention 在计算出得分矩阵 $S = QK^T / \sqrt{d} \in \mathbb{R}^{M \times N}$ 后，若先将整张 `S` 写回 GM、再读出做 Softmax、再写回 GM 乘 $V$，当序列长度 $N$ 增大时，GM 访存开销按 $O(N^2)$ 增长。FlashAttention 的核心思想是在片上缓冲中按列块 `Bc` 遍历 `S[r, j..j+Bc)`，利用 **Online Softmax** 递推公式边遍历边更新行最大值、归一化分母和输出累加向量，无需将完整注意力权重矩阵落回 GM。

本课在官方 CANN 8.5.0 上使用 `TBuf<VECCALC>` 和显式硬件事件同步，实现支持可选 Causal 掩码的分块 Online Softmax 注意力聚合：

```text
对每行 r in [0, M):
  validN = causal ? min(N, r + 1) : N
  out[r, 0..D) = half_rint( Softmax(S[r, 0..validN)) @ V[0..validN, 0..D) )
```

## 一、Online Softmax 分块递推公式

对行 `r` 的前 `j` 个元素，假设已维护三个在线统计量：

- 当前最大值 $m$（初始值 `-1e30f`）
- 当前指数归一化分母 $l = \sum_{t < j} e^{S_{r,t} - m}$（初始值 `0.0f`）
- 当前未归一化输出累加向量 $o \in \mathbb{R}^D$（初始全 `0.0f`）

读入下一块 $S_{\text{blk}} = S[r, j..j+\text{curBc})$ 后，按以下步骤更新：

1. 求当前块最大值 $m_{\text{blk}} = \max(S_{\text{blk}})$，更新全局最大值 $m_{\text{new}} = \max(m, m_{\text{blk}})$。
2. 计算旧统计量的重标定系数：
   $$\alpha = \begin{cases} 0, & j = 0 \\ e^{m - m_{\text{new}}}, & j > 0 \end{cases}$$
   注意当 $j = 0$ 时直接令 $\alpha = 0$，不要计算 `exp(-1e30f - mNew)`。
3. 计算当前块的局部指数权重与分母：
   $$p = e^{S_{\text{blk}} - m_{\text{new}}}, \qquad l_{\text{blk}} = \sum_{k=0}^{\text{curBc}-1} p_k$$
4. 用 $\alpha$ 缩放旧的累加输出并加上当前块的贡献：
   $$o \leftarrow \alpha \cdot o + \sum_{k=0}^{\text{curBc}-1} p_k \cdot V[j+k, :]$$
   $$l \leftarrow \alpha \cdot l + l_{\text{blk}}, \qquad m \leftarrow m_{\text{new}}$$

全部有效块遍历完成后，统一做一次归一化并转为 `half` 写回：

$$\text{out}[r, :] = \text{half\_rint}\!\left(\frac{1}{l} \cdot o\right)$$

## 二、Causal 掩码与非对齐块尾处理

启用因果掩码（`causal != 0`）时，第 `r` 行只允许关注 `0 .. min(N, r + 1) - 1` 列。直接将外层列循环上界截断为 `validN` 有两个好处：第一，完全跳过右上三角无效块，减少搬运和计算量；第二，当 `validN` 不是 `Bc`（或 8 个 `float`）的倍数时，最后一个块用 `DataCopyPad` 补齐：

```cpp
uint32_t curBc = (j + Bc_ > validN) ? (validN - j) : Bc_;
uint32_t padBc = ((curBc + 7u) / 8u) * 8u;

AscendC::DataCopyExtParams cp{1, static_cast<uint32_t>(curBc * sizeof(float)), 0, 0, 0};
AscendC::DataCopyPadExtParams<float> pp{
    true, 0, static_cast<uint8_t>(padBc - curBc), -1e30f
};
AscendC::DataCopyPad(sLocal, sGm_[r * N_ + j], cp, pp);
```

注意这里的 `paddingValue` 必须填 **`-1e30f`**（而不是 `0.0f`）：如果填 `0.0f` 且有效分数全为负数，`ReduceMax` 会把填充的 `0.0f` 误当成最大值；同时在 `Exp` 之后、调用 `ReduceSum` 之前，如果 `curBc < padBc`，还需要把尾部 `[curBc, padBc)` 清零（避免极小值残留影响）。

## 三、显式 `TBuf` 同步配对

本课全部缓冲均为 `TBuf<TPosition::VECCALC>`，不带 `TQue` 自动同步，因此在相邻不同硬件流水线读写同一块 `TBuf` 时必须显式插入 `SetFlag` / `WaitFlag`：

| 数据交接方向 | 所需事件 | 作用 |
| :--- | :--- | :--- |
| `Vector` → `MTE2` | `HardEvent::V_MTE2` | 确保上一轮 `Adds` / `Muls` 读完 `sLocal` 或 `vLocal` 后再搬入新块 |
| `MTE2` → `Vector` | `HardEvent::MTE2_V` | 确保 `DataCopy` / `DataCopyPad` 写完 UB 后再执行计算 |
| `Vector` → `Scalar` | `HardEvent::V_S` | 确保 `ReduceMax` / `ReduceSum` / `Exp` 写完后再用 `GetValue` 读标量 |
| `Scalar` → `Vector` | `HardEvent::S_V` | 确保 Scalar 读完或 `SetValue` 写完后再启动下一条向量指令 |
| `Scalar` → `MTE2` | `HardEvent::S_MTE2` | 确保读取完标量 `pk = pLocal.GetValue(k)` 后再衔接 `vLocal` 搬运 |
| `Vector` → `MTE3` | `HardEvent::V_MTE3` | 确保 `Cast(outLocal, ...)` 写完后再启动 `DataCopy` 写回 GM |
| `MTE3` → `Vector` | `HardEvent::MTE3_V` | 确保上一行 `outLocal` 写回 GM 完成后再覆写 `outLocal` |

## 四、UB 缓冲驻留账本

本课 `Bc <= 16`、`D <= 16` 时，单核常驻 8 块 `TBuf` 的字节数如下：

```text
sBuf_   : Bc × 4 B
pBuf_   : Bc × 4 B
vBuf_   : D  × 4 B
oBuf_   : D  × 4 B
tmpBuf_ : D  × 4 B
redBuf_ : 32 B
workBuf_: Bc × 4 B + 256 B
outBuf_ : D  × 2 B
```

对于 `Bc = 16, D = 16`，总计不足 1 KiB。即使扩展到 `Bc = 128, D = 128`，总占用也仅约 `4.3 KiB`（远低于 192 KiB）。

## 五、关键计算片段与 `AscendC::Exp`

设备侧计算重标定系数 `alpha` 与局部指数权重均直接调用 `AscendC::Exp`（注意标量位置同样按 8 元素宽度调用，保证 32B 向量对齐）：

```cpp
// 计算 alpha = exp(m - mNew)（仅 j > 0）
redLocal.SetValue(0, m - mNew);
AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
AscendC::Exp(redLocal, redLocal, 8);
AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
alpha = redLocal.GetValue(0);

// 计算当前块 p = exp(s - mNew)
AscendC::Adds(sLocal, sLocal, -mNew, padBc);
AscendC::PipeBarrier<PIPE_V>();
AscendC::Exp(pLocal, sLocal, padBc);
AscendC::PipeBarrier<PIPE_V>();
```

累加 `V` 时逐行 `k = 0..curBc-1` 取出 `pk = pLocal.GetValue(k)`，搬入 `vGm_[(j + k) * D_]`，用 `Muls(tmpLocal, vLocal, pk, D_)` 与 `Add(oLocal, oLocal, tmpLocal, D_)` 累加到 `oLocal`。

## 六、课后练习指南

本课练习文件为 `exercise/kernel.cpp`，评测覆盖两组 CPU 孪生用例（全注意力 `M=4, N=32, D=16, Bc=16, causal=0, cores=2` 与 Causal 掩码 `M=16, N=32, D=16, Bc=8, causal=1, cores=2`）以及一组 `camodel` 仿真（`M=4, N=32, D=16, Bc=16, causal=1, cores=2`）。请按顺序完成：

- `TODO 1`：按行均匀切分 `[0, til.M)`，处理 `myRows_ == 0` 空核。
- `TODO 2`：绑定 `sGm_`、`vGm_`、`outGm_`，初始化 8 块 `TBuf<VECCALC>`。
- `TODO 3`：对每行用 `AscendC::Duplicate(oLocal, 0.0f, D_)` 初始化累加器；按 `Bc_` 遍历 `j < validN`，完成 `DataCopyPad` 补 `-1e30f`、`ReduceMax`、`Exp`（`alpha` 与 `p`）、尾部清零、`ReduceSum`、缩放 `oLocal` 与累加 `p[k] * V[j+k]`；循环结束后 `Muls(oLocal, oLocal, 1.0f / l, D_)`、`Cast(CAST_RINT)` 并写回 `outGm_[r * D_]`。

常见错误：一是 `DataCopyPad` 尾部填充 `0.0f` 导致负分数行 `mBlk` 错算为 `0`；二是 `j == 0` 时没有跳过 `alpha` 缩放，导致 `exp(-1e30f)` 或旧 `oLocal` 异常；三是 `V_S` / `S_V` / `V_MTE2` / `MTE2_V` 漏配对造成标量读到旧结果或 DMA 覆盖未消费缓冲。
