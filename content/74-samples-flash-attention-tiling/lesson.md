# 04｜CANN-Samples 大模型经典：FlashAttentionScore 分块 Online Softmax 与 UB 驻留

在华为官方 `CANN-Samples`（`4_best_practices`）与 `ops-transformer` 中，**`FlashAttentionScore`** 是最具代表性的大模型融合算子。它不改注意力数学，而是把原本必须写回 HBM 的 $S \times S$ 分数矩阵**拆成小块锁死在 910B 片上存储（192 KiB UB）中流式归约**，借 **Online Softmax** 彻底消除中间矩阵的 GM 往返。

## 1. 为什么标准 Attention 会撑爆 HBM 与 192 KiB UB？

标准注意力 $O = \text{Softmax}(QK^T / \sqrt{d}) V$ 的非融合实现要走四趟 HBM 访存：写 $S$、读 $S$ 算 Softmax、写概率 $P$、读 $P$ 算 $PV$。

算一笔硬账：单头 $M = N = 4096$、FP32 存储中间分数时：
- 单头 $S$ 占 $4096 \times 4096 \times 4\text{ B} = 64\text{ MiB}$（32 头即 $2\text{ GiB}$，四趟 HBM 达 $8\text{ GiB}$）；
- 昇腾 910B 单 AIV 核 UB 物理容量仅 **`192 KiB`**（`196608 B`），比单头 $S$ 小 **341 倍**——整张 $S$ 根本进不了片上，甚至单行 $N = 65536$ 的 FP32 分数就要 `256 KiB`，直接撑爆 UB。

## 2. 手推 Online Softmax 分块更新公式

沿 $K/V$ 维度把一行长度为 $N$ 的分数切成块宽 $B_c$（末块 `curBc = min(Bc, N - j)`）。对每个查询行 $r$，UB 内只维护三个滚动状态：最大值 $m$（初值 $-\infty$）、归一化分母 $l$（初值 $0$）、累积输出 $O \in \mathbb{R}^{D}$（初值全 $0$）。

处理第 $j$ 个 $K/V$ 块（$s_{\text{blk}} \in \mathbb{R}^{\text{curBc}}$、$V_{\text{blk}} \in \mathbb{R}^{\text{curBc} \times D}$）时，精确更新为：

$$m_{\text{blk}} = \max_{0 \le k < \text{curBc}} s_k, \qquad m_{\text{new}} = \max(m_{\text{old}}, m_{\text{blk}})$$
$$\alpha = e^{m_{\text{old}} - m_{\text{new}}} \in [0, 1], \qquad p_k = e^{s_k - m_{\text{new}}} \in (0, 1]$$
$$l_{\text{new}} = \alpha \cdot l_{\text{old}} + \sum_{k=0}^{\text{curBc}-1} p_k, \qquad O_{\text{new}} = \alpha \cdot O_{\text{old}} + \sum_{k=0}^{\text{curBc}-1} p_k V_{\text{blk}}[k]$$

所有块结束后，**最后仅除一次** $\text{Out}[r] = \text{Cast}_{\text{fp16}}(O / l)$ 即精确还原全量 Softmax，无需把 $S \times S$ 写回 GM；且每步指数 $\le 0$，**彻底杜绝大数上溢与负数下溢**。

### 手算对拍（2 块防溢出样例，$N=4, B_c=2, D=2$）

设分数 `[100, 101 | 103, 99]`（直接算 $e^{103} \approx 5.4\times 10^{44}$ 会溢出 FP32 变 `Inf/NaN`），$V_0 = [[1,0],[0,2]]$、$V_1 = [[3,1],[0,4]]$：

| 块 | $m_{\text{new}}$ | $\alpha$ | $p = e^{s-m_{\text{new}}}$ | $l_{\text{new}}$ | $O_{\text{new}}$ |
|---|---|---|---|---|---|
| 块 0 | `101` | `0` | `[0.3679, 1.0]` | `1.3679` | `[0.3679, 2.0000]` |
| 块 1 | `103` | $e^{-2}=0.1353$ | `[1.0, 0.0183]` | `1.2034` | `0.1353·O_0 + [3,1] + 0.0183·[0,4] = [3.0498, 1.3439]` |

最终 $O / l = [2.534, 1.117]$，与全局 Softmax 完全一致。**警钟**：旧 $l$ 与旧 $O$ 必须同乘 $\alpha$，漏修 $O$ 会静默偏移成 `[2.80, 2.55]`。

![FlashAttentionScore UB 流式分块、Online Softmax 递推状态机与因果掩码跳块图](/media/diagrams/15-flashattention-online-softmax.svg)

## 3. 昇腾 910B 1 AIC : 2 AIV 流水与因果掩码优化

在 910B 上，1 个 **AIC** 专算高算密度的 `BMM1`（$Q_i K_j^T \to S_{ij}$）与 `BMM2`（$P_{ij} V_j \to \Delta O_{ij}$），配对的 2 个 **AIV** 平分 $B_r$ 行（各 $B_r/2$ 行），在 `192 KiB` UB 内完成因果掩码、Online Softmax 与旧 $O$ 重缩放累加，通过 `CrossCoreSetFlag/WaitFlag` 流水衔接。

- **因果掩码（Causal Mask）跳过右上三角**：第 $r$ 行只可见 $c \le r$（`validN = causal ? min(N, r + 1) : N`）。当 $j \ge \text{validN}$ 时整块全被遮蔽，**直接跳过不搬运不算 `exp`**，省约 50% 流量与算力；对角块仅处理 `curBc = min(Bc, validN - j)` 列。这同时根治了全 `-inf` 块因 `m_blk = -inf` 触发 `(-inf) - (-inf) = NaN` 的经典 Bug！
- **单核 UB 硬件账本**（`Bc = 64, D = 128`，列步距 `dPitch = AlignUp(D, 16)` 同时满足 `float`/`half` 32B 对齐）：

| `TBuf<VECCALC>` 缓冲 | 形状与字节 | 占比 |
|---|---|---|
| `vBuf_` | `tileBc × dPitch × 4 B` = `32 KiB` | 主体 |
| `sBuf_` / `pBuf_` / `oBuf_` / `tmpBuf_` | `(2·bcPitch + 2·dPitch) × 4 B` = `1.5 KiB` | 极小 |
| `outBuf_` / `reduceTmpBuf_` | `dPitch × 2 B + 32 B` = `0.3 KiB` | 极小 |
| **峰值合计** | **与序列长 `N` 无关，恒为 $O(B_c D)$** | **≈ 33.8 KiB ≪ 192 KiB** |

当调用方传入超大 `Bc/D` 时，可在 `Init` 中把 `tileBc_` 钳制在 `128 KiB` 安全预算内（Online Softmax 对 $B_c$ 严格无关）。

## 4. 本课实战练习

本课练习共 7 条测试。请在 `kernel.cpp` 中补全 `KernelOnlineSoftmaxAttention`：
- 保持 `Init(const float* sGm, const float* vGm, half* outGm, uint32_t M, uint32_t N, uint32_t D, uint32_t Bc, bool causal)` 与 `Process()`；
- 按行多核切分（空核保护），算好 32B 对齐步距 `dPitch_`、`bcPitch_` 与安全 `tileBc_`（严守 `192 KiB` UB）；
- 用 `TBuf<VECCALC>` + 显式 `MTE2_V/V_MTE2/V_MTE3/MTE3_V` 同步，流式搬入 `S`/`V` 块，配合 `ReduceMax`、`Adds`、`std::exp`、`ReduceSum`、`Muls`、`Add`、`Cast(CAST_RINT)` 完成 Online Softmax，支持非整除尾块、大数防溢出与按全局行号截断的 `causal` 掩码跳过。
