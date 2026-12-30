# 04｜CANN 算子岗求职面试深挖与白板推导

在 CANN 算子开发岗面试中，面试官通常从简历里的一个具体算子或项目出发，沿架构原理、片上存储、同步安全、性能瓶颈与框架接入五个层次逐级追问。本节把前文吸收自 `cann-learning-hub` 的官方知识点与竞赛复盘经验整理为高频白板推导框架。

## 一、核心白板推导题与追问链条

首先是**达芬奇架构与片上存储账本**。需要能够脱口而出 Ascend 910B1 的核心容量红线：`UB = 192 KiB`、`L1 = 512 KiB`、`L0A/L0B = 64 KiB`、`L0C = 128 KiB`，以及 `32B` 对齐规则。白板手推双缓冲 Tiling 时，遵循固定步骤：先计算总 `32B` 块数并按余数均摊拆分为大小核；再把 `UB` 上限除以 `buffers × copies` 得到单槽原始字节数，按 `32B` **向下**取整得到安全 `tileBytes`，避免总占用超出 `192 KiB`；最后判断尾块字节数是否能被 `32B` 整除，决定是否走 `DataCopyPad` 分支。

其次是**静态 Tensor 同步与 `__mix__(1, 2)` 跨核同步**。常见的深挖问题是：脱离 `TQue` 后，为什么只写 `MTE2_V` 与 `V_MTE3` 会在多轮循环下算出错误结果。标准回答应指出缺少 `V_MTE2` 与 `MTE3_V` 两条反向同步，并补充首尾边界条件 `i != 0` 与 `i + 1 < loopCount` 确保配对；若进一步追问 CV 融合，则需说明 `1 AIC : 2 AIV` 映射关系 `GetBlockIdx() / 2` 与 `GetBlockIdx() % 2`，以及 `M_FIX` 核内同步与 `CrossCoreSetFlag/CrossCoreWaitFlag` 核间同步的分工。

第三是**性能定位与微架构优化**。不要一上来就罗列优化名词，而应按先采集、再定界、后验证的顺序回答：先说明如何结合 `msprof` 计数器区分 `compute_bound`、`vector_bound`、`hbm_bound` 与 `sync_bound`；再针对性引出对应杠杆，例如 `Cube` 与 `Fixpipe` 重叠使用 `enUnitFlag = true`，流式一次性输入用 `SetL2CacheHint(CACHE_MODE_DISABLE)` 防止冲刷热权重，多核集中读同地址时按核编号轮转访问顺序，以及通过调整地址偏移避开 `UB Bank` 冲突。

第四是**框架接入与 `Aclgraph` 入图**。面试官经常追问 `.asc` 算子如何进入 PyTorch 并进一步降时延：应清晰对比 `pybind11` 直绑与 `torch.library`（`PrivateUse1` 分发键 + `Meta` 推导）的边界；解释 `Aclgraph` 是 Runtime 执行流图而非 FX Graph，点明捕获、实例化、重放三阶段以及输入 `shape`、控制流和静态内存地址复用三大硬约束。

## 二、量化与融合项目陈述主线

介绍 `GroupedMatmulPerTokenQuant` 或同类融合算子时，建议沿三个逻辑点紧凑展开：一是阐明业务约束与计算口径，即 A8W8、`INT32` 累加、`FP32` 反量化及 `CAST_RINT` 就近偶数舍入，同时覆盖空专家与非对齐尾块；二是给出存储账本与 `Cube/Vector` 流水配合思路，解释关闭与开启 `HalfC` 时工作区双程流量从 `8MN` 降至 `4MN` 如何改变 `Roofline` 算术强度；三是讲清验证方法，包括 `0xA5` 脏内存、末尾哨兵、半整数边界用例以及交错 `A-B-B-A` 配对性能实验。

## 三、课后练习指南

本节 Python 练习提供两个面试白板高频速算器：`whiteboard_tiling_solver`（验证大小核、向下 `32B` 对齐与尾块 `DataCopyPad` 判定）以及 `estimate_cube_ai`（快速估算单次 `Cube GEMM` 算术强度并判断是否进入计算受限区），共 `8` 个测试用例。
