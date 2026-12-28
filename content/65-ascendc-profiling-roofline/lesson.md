# 05｜性能剖析与 Roofline 模型：msprof 指标与瓶颈定位

写出结果正确的算子只是第一步。开展性能优化时，如果缺乏对硬件瓶颈的判断，很容易在访存受限时反复调整计算分块，或者把环境噪声误认为有效收益。本课引入一个典型的 MoE 分组量化矩阵乘算子作为分析案例，结合 `msprof` 计数器、Roofline 计算与交错对比实验，建立可验证的定位方法。

本课及后续两课均以 `GroupedMatmulPerTokenQuant` 作为分析对象：输入激活矩阵 `x` 的形状为 `[M, K]`、类型为 INT8；权重 `weight` 的形状为 `[E, K, N]`、类型为 INT8；`groupList` 指定每个专家对应的连续 token 行区间；AIC 核做 INT32 累加矩阵乘后，通过 GM 工作区把中间结果交给 AIV 核，再按 token 行尺度与通道列尺度反量化为 FP16 或 BF16 输出 `y[M, N]`。由于中间结果先由 AIC 写入 GM、再由 AIV 从 GM 读回，工作区会产生一次写加一次读的双程流量。所谓 `HalfC` 优化，是指在输出为 FP16 时通过 Fixpipe 随路缩放将工作区从 INT32 降为 FP16，使这部分双程流量减半。

## 一、解读 910B `msprof` 的七项核心指标

在昇腾 910B 的 1 AIC 对 2 AIV 架构下，算子耗时偏高通常对应五类原因：Cube 计算饱和、Vector 后处理过重、HBM 读写带宽打满、跨核同步空洞较多，或是短任务受核函数启动开销主导。拿到 `msprof` 汇总报告后，通常优先检查以下七项指标：

| 计数器 | 对应单元 | 含义 | 常见判定信号 |
| --- | --- | --- | --- |
| `aic_mac_ratio` | AIC Cube | 矩阵乘累加忙时占比 | 不低于 0.65 且为最高项，偏向 Compute Bound，可检查 tile 与 L0 复用 |
| `aic_mte2_ratio` | AIC MTE2 | GM 到 L1 搬运占比 | 最高项，说明 Cube 输入受限，可检查 L1 复用与连续访存 |
| `aic_fixpipe_ratio` | AIC Fixpipe | L0C 到 GM 写出占比 | 最高项，说明写工作区拥堵，可评估 `Fixpipe DEQF16` |
| `aiv_vec_ratio` | AIV Vector | 向量计算忙时占比 | 不低于 0.60 且高于 Cube 与搬运，偏向 Vector Bound，可检查多行批处理 |
| `aiv_mte2_ratio` | AIV MTE2 | GM 到 UB 读入占比 | 最高项，说明读工作区或尺度受限，需结合 `aic_fixpipe_ratio` 联动分析 |
| `aiv_mte3_ratio` | AIV MTE3 | UB 到 GM 写回占比 | 最高项，说明输出写回拥堵或尾列写入零碎 |
| `pipe_time_us` | 流水活跃时长 | 硬件单元实际执行微秒数 | 与 `task_duration_us` 之比低于 0.55，说明同步等待空洞明显 |

当 `task_duration_us` 处于 0 到 15 微秒之间且各流水占比均低于 0.30 时，任务主要受 Launch 开销限制，此时调整片内分块通常没有效果，需要考虑算子融合或减少核函数下发次数。

## 二、Roofline 核算中不要漏掉工作区双程流量

按 910B 常见理论口径计算，峰值算力取 `280.0` TFLOPS，HBM 带宽取 `1600.0` GB/s，对应的算术强度拐点为 `ridge = 280e12 / 1600e9 = 175.0 OP/Byte`。

对 `GroupedMatmulPerTokenQuant` 核算访存时，容易忽略 AIC 与 AIV 之间 GM 工作区的一写一读。每个 token 只经过一个专家，因此总计算量 `FLOPs = 2 * M * K * N`，与专家数 `E` 无关；逻辑输入输出流量为 `x` 的 `MK`、`weight` 的 `EKN` 与 `y` 的 `2MN`；工作区双程流量在关闭 `HalfC` 时为 `8MN`，开启 `HalfC` 后降至 `4MN`。

| 工况 `M, K, N, E` | FLOPs | 逻辑 I/O | 工作区双程 | 总流量 | AI | 相对 175 的判定 |
| --- | --- | --- | --- | --- | --- | --- |
| 大 M 关 HalfC，4096, 768, 1024, 4 | `6.44e9` | `14.68 MB` | `33.55 MB` | `48.23 MB` | 133.57 | Memory Bound，工作区占 70% |
| 大 M 开 HalfC，4096, 768, 1024, 4 | `6.44e9` | `14.68 MB` | `16.78 MB` | `31.46 MB` | 204.80 | Compute Bound，越过拐点 |
| 小 M 多专家，32, 768, 1024, 8 | `5.03e7` | `6.38 MB` | `0.26 MB` | `6.64 MB` | 7.58 | Memory Bound，权重搬运主导 |

可以看出，大 `M` 形状通过缩减工作区流量有机会进入计算受限区，而小 `M` 多专家形状主要受权重搬运或启动开销制约，两者需要采取不同的优化手段。

![昇腾 910B Roofline 性能屋顶模型与 msprof 计数器瓶颈诊断图](/media/diagrams/09-msprof-roofline-model.svg)

## 三、假设否证与交错 A-B-B-A 测量

建模估算通常需要同时权衡并行波次与重复搬运。例如增大行 tile 虽然有机会减少权重重复读取，但同时会减少总任务数，可能削弱 Cube 与 Vector 之间的流水重叠。

因此每项改动都应先写出可否证的预测。在某一中等尺寸测试形状的实验中，我们曾推测权重重读是 `aic_mte2` 偏高的主因，并尝试调大 `stepM` 参数。实测结果显示 `aic_mte2` 仅从 `397.51 us` 变为 `397.35 us`，几乎没有变化。指标没有按预期下降时，就应及时否定该假设，转而排查工作区流量和跨核等待。此外，评估较小的性能变化时应采用 `A-B-B-A` 交错配对测量，同时观察逐对增益中位数、波动范围和胜率，避免把顺序运行时的温度或频率漂移误判为优化收益。

## 四、本课练习

本课练习共 8 条测试，请在 `solution.py` 中实现以下三个函数。

首先是 `compute_gmm_roofline(M, K, N, E, half_c=False, peak_tflops=280.0, hbm_bw_gbs=1600.0)`。参数非正时抛出 `ValueError`，返回 `flops`、`workspace_bytes`、`total_bytes`、`ai`、`ridge_point`、`compute_us`、`memory_us`、`roofline_us` 和 `bound`；当 `ai >= ridge_point` 时 `bound` 为 `"compute_bound"`，否则为 `"memory_bound"`。

其次是 `diagnose_msprof(counters)`。函数读取 6 项 `*_ratio`、`task_duration_us` 默认 `0.0` 以及可选的 `pipe_time_us`。记 `hbm_peak` 为四项 MTE 或 Fixpipe 占比的最大值，`all_peak` 为全部占比的最大值，并按以下优先级返回 `{"bottleneck", "dominant_metric", "lever"}`：如果 `0 < task_duration_us < 15.0` 且 `all_peak < 0.30`，返回 `launch_bound`、`task_duration_us`、`merge_small_kernels_or_reduce_launch_overhead`；如果提供了 `pipe_time_us` 且 `task_duration_us > 0` 且 `pipe_time_us / task_duration_us < 0.55`，则主导指标为 `pipe_time_us`，或者 `all_peak < 0.45` 时主导指标为 `all_pipes_idle`，均返回 `sync_bound` 与 `overlap_double_buffer_and_reduce_sync`；如果 `aic_mac_ratio >= 0.65` 且不低于 `hbm_peak` 与 `aiv_vec_ratio`，返回 `compute_bound`、`aic_mac_ratio`、`improve_cube_tiling_and_l0_reuse`；如果 `aiv_vec_ratio >= 0.60` 且不低于 `hbm_peak` 且大于 `aic_mac_ratio`，返回 `vector_bound`、`aiv_vec_ratio`、`vectorize_epilogue_and_batch_rows`；其余情况归为 `hbm_bound`，主导指标取四项 HBM 占比中的最大者，平局按 `aic_mte2_ratio`、`aic_fixpipe_ratio`、`aiv_mte2_ratio`、`aiv_mte3_ratio` 排序；若 `max(aic_fixpipe_ratio, aiv_mte2_ratio) >= max(aic_mte2_ratio, aiv_mte3_ratio)`，建议措施为 `enable_halfc_or_shrink_workspace`，否则为 `increase_l1_reuse_and_coalesce_gm`。

最后是 `evaluate_ab_experiment(a_us, b_us, min_gain_pct=2.0)`。校验两列表等长、长度至少为 2 且元素全大于 0，否则抛出 `ValueError`。由逐对增益 `g = (a - b) / a * 100` 计算 `median_a_us`、`median_b_us`、`median_gain_pct`、`mad_pct` 和 `win_rate`。同时满足 `median_gain_pct >= min_gain_pct`、`median_gain_pct > 2 * mad_pct` 且 `win_rate >= 0.75` 时判为 `"improved"`；对称满足 `<= -min_gain_pct`、绝对值 `> 2 * mad_pct` 且 `win_rate <= 0.25` 时判为 `"regressed"`；其余情况判为 `"inconclusive"`。
