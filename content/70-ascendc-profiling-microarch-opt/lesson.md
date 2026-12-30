# 10｜msprof 剖析与达芬奇微架构调优

功能验证通过之后，优化的第一原则是先看数据定位瓶颈，再决定动哪一行代码。本节结合官方 `cann-learning-hub` 第 `05.03`、`05.04` 与 `06.02` 课内容，梳理 `msprof` 采集方法、Roofline 算术强度账本以及昇腾 910B 平台上最常见的微架构级优化方向。

## 一、`msprof op` 上板采集与仿真采集

`msprof` 工具位于 CANN 安装包内，支持上板实测与离线仿真两种采集模式。上板采集时常用 `--kernel-name` 过滤目标核函数名称，`--warm-up` 提前预热避免芯片因任务过短处于降频状态，`--launch-count` 控制采集次数，`--output` 指定输出目录。仿真采集则在无真实卡环境下运行：`cmake` 或 `bisheng` 编译时加入 `-g` 可以保留源码行号映射，执行时调用 `msprof op simulator --soc-version=Ascend910B1 --core-id=0 --output=./prof ./demo`。产出目录中的 `core*_instr_exe.csv` 统计每条硬件指令的调用次数与累计周期，`trace.json` 则用于观测 `MTE2`、`MTE1`、`CUBE`、`FIXPIPE`、`VECTOR` 与 `MTE3` 六条流水的真实并行重叠与气泡。

![msprof op simulator 仿真流水时间线示意](/media/official/timeline.png)

## 二、Roofline 账本与核心瓶颈归类

在 GroupedMatmulPerTokenQuant 等混合计算算子中，除输入激活、权重与最终输出外，切忌漏算 `Cube` 与 `Vector` 之间通过 GM 工作区中转产生的读写双程流量。关掉 `HalfC` 时，工作区通常为 `FP32` 写加读共 `8 × M × N` 字节；打开 `HalfC` 降为半精度后流量减半为 `4 × M × N` 字节。将总浮点运算量 `2 × M × K × N` 除以总显存流量得到算术强度 `AI`，再与硬件脊点 `ridge = peak_tflops / hbm_bw_gbs` 对照，即可判断算子处于 `memory_bound` 还是 `compute_bound`。

![msprof 计数器与 Roofline 模型](/media/diagrams/09-msprof-roofline-model.svg)

配合 `msprof` 计数器可以进一步细化瓶颈：`aic_mac_ratio` 偏高说明受限于 Cube 计算吞吐；`aiv_vec_ratio` 偏高说明受限于后处理向量计算；`aic_fixpipe_ratio` 与 `aiv_mte2_ratio` 同时偏高往往指向工作区往返带宽；而总耗时极短且各管线利用率皆低时，通常属于任务启动受限或核内同步等待过长。

## 三、达芬奇五大微架构优化方向

定位到主瓶颈后，通常沿多核、流水与访存三个层次推进优化。

首先是**多核均衡与流水重叠**。将余数块分散到前几个大核以降低最慢核的拖尾耗时；在核内启用 `Double Buffer` 使搬入与计算交错执行。

![Double Buffer 流水重叠效果示意](/media/official/double_buffer.png)对于 Cube 矩阵乘，`mmCFG.enUnitFlag = true` 可以开启硬件 `UnitFlag` 机制，允许 `Cube` 计算与 `Fixpipe` 搬出在子块粒度上更紧密地衔接，缩短两段管线间的同步空泡。

其次是**UB Bank 冲突与数据拌匀**。Unified Buffer 内部由多个 Bank 与 Bank Group 组成。当一条矢量指令的多个源操作数或输出地址恰好落在同一个 Bank Group 上时，硬件会被迫串行化访问，导致实际有效带宽低于理论值。调整张量起点偏移、行跨度或填充间隔可以错开冲突。

最后是**L2 Cache 策略与多核同地址冲突**。对于只读取一次、复用度低的流式输入，可以通过 `globalTensor.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE)` 绕过 L2 缓存，避免把真正需要复用的权重数据挤出缓存。当多个核在同一时刻集中读取同一段 GM 地址时，可能造成片上访存争用，此时可按 `GetBlockIdx()` 错开各核遍历数据分块的起始顺序，在保持总工作量不变的前提下分散瞬时访存压力。

## 四、性能实验纪律与课后练习

每次优化应当只改动一个变量，使用交错的 `A-B-B-A` 配对采样记录耗时，并以中位数增益、离散度 `MAD` 以及胜率共同判定是否真实提速，防止把环境波动误判为收益。本节 Python 练习要求实现 `compute_gmm_roofline`、`diagnose_msprof` 与 `evaluate_ab_experiment` 三个分析函数，并通过全部 `8` 个用例检验。
