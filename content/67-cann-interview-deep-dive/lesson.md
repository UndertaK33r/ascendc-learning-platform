# 07｜算子开发高频原理推导与技术复盘

CANN 算子开发与 AI 芯片相关技术面试通常不会停留在概念名词上，而是会顺着简历中的某个指标或某段实现连续追问底层容量、对齐和同步细节。本课整理五个常见推导主题以及项目复盘表达方式，并配套两个用于核验手算结果的 Python 小工具。

## 一、五个常见原理推导主题

讨论每个主题时，建议按照结论、底层机制、代价与边界三个层次依次展开。

### 1. 达芬奇架构与 GPU CUDA 的差异

| 维度 | 昇腾 910B 达芬奇架构 | NVIDIA GPU CUDA | 常见追问点 |
| --- | --- | --- | --- |
| 计算单元 | 1 AIC 与 2 AIV 物理分离，分别处理矩阵和向量 | SM 内同时托管 CUDA Core 与 TensorCore | AIC 到 AIV 常需经 GM 工作区交接，进而产生 `HalfC` 等带宽优化需求 |
| 片上存储 | 显式划分 L1 512K、L0A 64K、L0B 64K、L0C 256K、UB 192K | SharedMem 搭配隐式 L1/L2 Cache | 减少大面积隐式缓存换取确定性算力，但把分块责任前移给了开发者 |
| 搬运同步 | 显式编排 MTE1/2/3、Fixpipe 与跨核事件 | 依靠 Warp 切换与硬件记分牌，新架构引入 TMA 与 mbarrier | 缺少一条同步信号即可导致竞态或死锁，需要明确每块缓冲的最后读者 |

### 2. 手推 Tiling 与 192 KiB UB 双缓冲上限

手推向量 Tiling 通常分四步。第一步做核间切分，`block_elems = ceil(total_elems / num_cores)`，`active_cores = ceil(total_elems / block_elems)`。第二步算单槽预算，`slot_budget = ub_limit // (buffers * copies)`；例如双缓冲 `buffers=2` 且同时驻留 `copies=3` 份时，单槽为 `32768 B`。第三步必须执行 32B 向下取整，即 `aligned_slot = (slot_budget // 32) * 32`，再除以 `dtype_bytes` 得到 `max_tile_elems`；例如 `copies=5` 时 `196608 // 10 = 19660 B`，若不向下对齐到 `19648 B`，`DataCopy` 就会发生对齐违规。第四步确定单核尾块，`tile_elems = min(block_elems, max_tile_elems)`，末块字节数不是 32 的倍数时改用 `DataCopyPad`。

### 3. 1 AIC 对 2 AIV 跨核死锁分析

一个常见追问是为什么前 4 个任务正常完成，到第 5 个任务却卡住。以 4 槽环形缓冲 `SLOTS=4` 为例，复用槽 0 前 AIC 必须收齐两个 AIV 对槽 0 的回执。如果某单行任务只有 `sub=0` 有数据而 `sub=1` 为空区间，一旦 `sub=1` 提前 `continue` 却漏发 `CrossCoreSetFlag`，前 4 槽因为尚未发生回绕仍能看似推进，到了第 5 槽复用或末尾排空阶段就会永久等待。

### 4. HalfC 带宽减半与精度边界

在 `GroupedMatmulPerTokenQuant` 中，当 `K <= 8192` 且输入输出为 INT8 时，累加值绝对值不超过 `16384K`。选取最小的 `shift` 使缩放后的上界不超过 `32768`，让 Fixpipe 在写出途中乘以 `2^(-shift)` 转 FP16，AIV 读回后再乘回 `2^(+shift)`，就能把工作区双程流量从 `8MN` 减至 `4MN`。然而 BF16 的动态范围宽且仅 7 位尾数，经 FP16 中转会引入下溢和二次窄格式舍入误差，因此通常只在 FP16 输出路径启用。此外，若在循环内缓存 `weightScale`，必须用 `loadScale && (r == rb)` 限定仅加载一次，避免重复乘上缩放因子。

![HalfC IEEE-754 位域对照与 Fixpipe/AIV 缩放全链路图](/media/diagrams/13-halfc-ieee754-precision.svg)

### 5. CPU/SIMD 与 NPU 算子优化的方法共性

无论是端侧 CPU 上的 SIMD 调优还是昇腾 NPU 上的算子开发，底层思路是相通的：首先剖析多核负载失衡与访存等待，接着核算存储容量与带宽账本，再通过 `msprof` 或对应 profiler 定位瓶颈，最后用假设驱动和交错 A/B 测试验证改动，包括及时记录并否定未见效的参数假设，同时守住边界正确性。

![昇腾 910B Roofline 性能屋顶模型与 msprof 计数器诊断图](/media/diagrams/09-msprof-roofline-model.svg)

## 二、项目复盘的客观表述框架

技术面试中应严格区分已经实测验证的结论与尚未验证的设想，只陈述自己能讲清机理并给出依据的部分。如果需要在 90 秒内简要介绍一个量化矩阵乘算子项目，可以依次说明四点：计算场景与主要难点，例如分组偏斜与工作区带宽限制；核心机制，如 `HalfC` 缩放与 1:2 环形槽同步；实际落地的工程验证，如静态检查清单、`0xA5` 哨兵与双门限边界测试及负结果复盘；最后明确交代测试口径是离线仿真还是真机实测。

如果面试官愿意展开到 10 分钟，可以把时间大致分配为：1 分钟交代角色与问题，2 分钟阐述硬件数据流与 Roofline 分析，2 分钟深挖一个最容易出错的正确性问题，2 分钟介绍调试与测试基建，2 分钟复盘一次被否证的优化假设，最后 1 分钟总结与 CPU/SIMD 优化之间的共性方法。

## 三、本课练习

本课练习共 8 条测试，请在 `solution.py` 中实现两个推导验算函数。

首先是 `whiteboard_tiling_solver(total_elems, dtype_bytes, num_cores, ub_limit=196608, buffers=2, copies=3)`。校验参数均为正整数、`dtype_bytes` 属于 `(1, 2, 4, 8)`、`ub_limit >= 32` 且 `ub_limit // (buffers * copies) >= 32`，不合法时抛出 `ValueError`。返回 `block_elems`、`active_cores`、`last_core_elems`、`max_tile_elems`、`tile_elems`、`tile_num`、`last_tile_elems`、`ub_used_bytes` 与 `needs_tail_pad`，其中 `max_tile_elems` 按 32B 向下对齐再除以 `dtype_bytes`，`tile_elems = min(block_elems, max_tile_elems)`，`ub_used_bytes = ceil(tile_elems * dtype_bytes / 32) * 32 * buffers * copies`，`needs_tail_pad = (last_tile_elems * dtype_bytes) % 32 != 0`。

其次是 `estimate_cube_ai(M, K, N, in_bytes=1, out_bytes=2, peak_tflops=280.0, hbm_bw_gbs=1600.0)`。校验参数全部大于 0，否则抛出 `ValueError`。按单次 GEMM 计算 `flops = 2 * M * K * N`、`bytes_moved = (M * K + K * N) * in_bytes + (M * N) * out_bytes`、`ai = flops / bytes_moved`、`ridge_point = (peak_tflops * 1e12) / (hbm_bw_gbs * 1e9)` 以及 `is_compute_bound = ai >= ridge_point`。对于 INT8 输入、FP16 输出的方阵，`AI = S / 2`，因此在默认参数下 `S >= 350` 才进入计算受限区。
