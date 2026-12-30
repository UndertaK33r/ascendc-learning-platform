# 05｜msprof 性能剖析与 Roofline：看懂 aic_mte2 / pipe_time 与瓶颈定位

写出精度正确的 Ascend C 算子只是起点，把耗时压到硬件物理极限才算入门性能工程。调优最贵的弯路不是“改不动”，而是**在带宽受限时猛调 Cube 模板，或把温控波动当成 8% 收益**。本课用昇腾 910B 的 `msprof` 计数器、GMM Roofline 账本和真实 `stepM` 否证反例，建立瓶颈定位闭环。

## 一、读懂 910B `msprof` 的 7 个核心计数器

在 910B `1 AIC : 2 AIV` 架构下，算子慢只有五类根因：Cube 算力满、Vector 过重、HBM 搬运满、跨核同步空洞，或短任务被 Launch 吞没。拿到 `msprof` 汇总先盯这 7 项：

| 计数器 | 单元 | 物理含义 | 偏高/偏低信号 |
|---|---|---|---|
| `aic_mac_ratio` | AIC Cube | 矩阵乘累加忙时占比 | `>= 0.65` 且最高 → **Compute Bound**，查 tile 与 L0 复用 |
| `aic_mte2_ratio` | AIC MTE2 | GM → L1 搬运占比 | 最高 → Cube 喂数卡在 HBM/L2 读带宽，查 L1 复用与连续访存 |
| `aic_fixpipe_ratio` | AIC Fixpipe | L0C → GM 写出占比 | 最高 → 写工作区拥堵，查 [[src:kernel.asc:368-375|Fixpipe DEQF16]] 砍半写出 |
| `aiv_vec_ratio` | AIV Vector | 向量指令执行占比 | `>= 0.60` 且高于 Cube/HBM → **Vector Bound**，查多行批处理 |
| `aiv_mte2_ratio` | AIV MTE2 | GM → UB 读入占比 | 最高 → 读工作区/尺度受限，与 `aic_fixpipe_ratio` 联动看工作区 |
| `aiv_mte3_ratio` | AIV MTE3 | UB → GM 写回占比 | 最高 → 输出 `y` 写回拥堵或尾列碎写 |
| `pipe_time_us` | 流水活跃时间 | 单元真实干活微秒数 | 与 `task_duration_us` 比值 `< 0.55` → 大段 **Sync Bound** 空洞 |

若 `0 < task_duration_us < 15 us` 且各流水占比全 `< 0.30`，则属 **Launch Bound**，改片内 tiling 无效，必须算子融合或减下发。

## 二、GMM 的 Roofline 账本：别漏算工作区双程

按 910B 常用核算口径：`peak_tflops = 280.0`、`hbm_bw_gbs = 1600.0` GB/s，拐点 $\text{ridge} = 280\text{e}12 / 1600\text{e}9 = 175.0\ \text{OP/Byte}$。

算 `GroupedMatmulPerTokenQuant` 时，**最致命错误是只算逻辑 I/O，漏算 AIC→AIV 工作区的一写一读（双程 2×）**：
- $\text{FLOPs} = 2 M K N$（每行 token 仅走 1 个专家，与 $E$ 无关）；
- 逻辑 I/O：`x` ($MK$) + `weight` ($EKN$) + `y` ($2MN$)；
- 工作区双程：关 `HalfC`（INT32）为 $8MN$，开 `HalfC`（FP16）直降为 $4MN$。

| 工况 `(M, K, N, E)` | `FLOPs` | 逻辑 I/O | 工作区双程 | 总流量 | `AI` | 相对 `175` 判定 |
|---|---|---|---|---|---|---|
| 大 `M` 关 `HalfC` `(4096,768,1024,4)` | `6.44e9` | `14.68 MB` | `33.55 MB` | `48.23 MB` | **133.57** | **Memory Bound**（工作区占 70%） |
| 大 `M` 开 `HalfC` `(4096,768,1024,4)` | `6.44e9` | `14.68 MB` | `16.78 MB` | `31.46 MB` | **204.80** | **Compute Bound**（跨过拐点） |
| 小 `M` 多专家 `(32,768,1024,8)` | `5.03e7` | `6.38 MB` | `0.26 MB` | `6.64 MB` | **7.58** | **重度 Memory Bound**（权重主导） |

大 `M` 靠压工作区跨入 Cube Bound，小 `M`/窄 `N` 则被权重搬运或 Launch 开销锁死。

![昇腾 910B Roofline 性能屋顶模型与 msprof 计数器瓶颈诊断图](/media/diagrams/09-msprof-roofline-model.svg)

## 三、假设否证：`stepM` 实录与 `GeometryCost`

对照 [[src:kernel.asc:3464-3481|GeometryCost 估算]]：它同时核算并行波次 `waves` 与重复搬运 `traffic`，并取均衡和偏斜路由的最坏值——调大行块虽可能减 B 重读，却会减任务数、破坏 Cube-Vector 重叠。

一次真实否证：曾怀疑 B 重读导致 `aic_mte2` 高，调大 `stepM` 后 c15 的 `aic_mte2` 仅从 `397.51 us` 变为 `397.35 us`。**指标未按预测下降就果断否证止损**，转向查工作区与流水重叠。验证小收益必须用**交错 `A-B-B-A` 配对**（忌先连测 A 再连测 B），看逐对增益中位数、MAD 噪声与胜率。

## 四、实战练习

本课练习共 8 条测试，在 `solution.py` 实现三函数：

1. `compute_gmm_roofline(M, K, N, E, half_c=False, peak_tflops=280.0, hbm_bw_gbs=1600.0)`：非正参数抛 `ValueError`。返回 `flops, workspace_bytes, total_bytes, ai, ridge_point, compute_us, memory_us, roofline_us, bound`（`ai >= ridge_point` 为 `"compute_bound"`，否则 `"memory_bound"`）。
2. `diagnose_msprof(counters)`：读 6 项 `*_ratio`、`task_duration_us`（缺省 `0.0`）与可选 `pipe_time_us`。记 `hbm_peak` 为四项 MTE/Fixpipe 最大值、`all_peak` 为全部占比最大值，按顺序返回 `{"bottleneck", "dominant_metric", "lever"}`：
   - `0 < task_duration_us < 15.0` 且 `all_peak < 0.30` → `launch_bound` / `task_duration_us` / `merge_small_kernels_or_reduce_launch_overhead`；
   - 提供了 `pipe_time_us` 且 `task_duration_us > 0` 且 `pipe_time_us / task_duration_us < 0.55`（主导 `pipe_time_us`），或 `all_peak < 0.45`（主导 `all_pipes_idle`）→ `sync_bound` / `overlap_double_buffer_and_reduce_sync`；
   - `aic_mac_ratio >= 0.65` 且不低于 `hbm_peak` 与 `aiv_vec_ratio` → `compute_bound` / `aic_mac_ratio` / `improve_cube_tiling_and_l0_reuse`；
   - `aiv_vec_ratio >= 0.60` 且 `>= hbm_peak` 且 `> aic_mac_ratio` → `vector_bound` / `aiv_vec_ratio` / `vectorize_epilogue_and_batch_rows`；
   - 其余为 `hbm_bound`：主导指标取四项 HBM 最大者（平局按 `aic_mte2_ratio, aic_fixpipe_ratio, aiv_mte2_ratio, aiv_mte3_ratio`）；若 `max(aic_fixpipe_ratio, aiv_mte2_ratio) >= max(aic_mte2_ratio, aiv_mte3_ratio)` 杠杆 `enable_halfc_or_shrink_workspace`，否则 `increase_l1_reuse_and_coalesce_gm`。
3. `evaluate_ab_experiment(a_us, b_us, min_gain_pct=2.0)`：校验等长 `>= 2` 且全 `> 0`（否抛 `ValueError`）。由逐对增益 `g = (a - b) / a * 100` 算 `median_a_us, median_b_us, median_gain_pct, mad_pct, win_rate`；满足 `median_gain_pct >= min_gain_pct`、`> 2 * mad_pct`、`win_rate >= 0.75` 判 `"improved"`；对称满足 `<= -min_gain_pct`、`abs > 2 * mad_pct`、`win_rate <= 0.25` 判 `"regressed"`；否则 `"inconclusive"`。

**性能口诀** 先算双程账，再看七指标；预测未兑现，果断翻新篇。
