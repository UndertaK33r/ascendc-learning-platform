# 00｜CANN 架构、昇腾 NPU 原理与学习路线

本课程面向具备 C/C++ 基础、计划系统掌握 Ascend C 算子开发的读者。全套实践基于官方 `cann-learning-hub` 的单文件 `.asc` 直调写法组织，在本地 `Ascend910B1` 仿真镜像中通过 `bisheng` 编译并经由 `msprof op simulator` 采集真实指令周期。

## 一、为什么需要异构计算架构

通用 CPU 面向复杂分支与标量控制设计，单个周期通常只能完成少量标量乘加运算。以人工智能模型中最基础的 `16×16` 矩阵乘为例，若不考虑访存等待且每个周期仅执行一次乘或加指令，三层标量循环需要执行 `16×16×16×2 = 8192` 个理论周期。若改用面向一维数组并行的 Vector 矢量单元，在每次并行完成一行与一列乘加的简化模型下，理论周期可降至 `16×16 = 256`。而集成度更高的 Cube 矩阵计算单元专为分块矩阵乘加设计，在理想条件下单个周期即可完成整块 `16×16` 矩阵乘加运算。上述数字仅用于刻画标量、矢量与矩阵三类硬件单元在峰值并行度上的数量级差异，实际端到端耗时还受片上数据搬运与同步开销制约。

![16×16 矩阵乘在标量、矢量与矩阵单元上的计算效率对比](/media/official/matrix_multiplication_example.png)

CANN 即 Compute Architecture for Neural Networks，是连接上层人工智能框架与底层昇腾 NPU 硬件的异构计算软件栈。其设计目标是分层解耦：向上兼容 PyTorch 等训练与推理框架，提供统一图编译与算子调度接口；向下封装昇腾处理器的计算、搬运与集合通信原子能力，使开发者不必直接编写底层指令序列即可释放硬件算力。

![CANN 软件架构总览](/media/official/cann_software_architecture.png)

常规业务场景可直接调用 CANN 内置算子库，只有在以下几种情形下需要自行开发 Ascend C 算子：一是模型迁移或离线转换时遇到平台尚未支持的算子；二是业务后处理中存在可硬件加速的数学逻辑；三是性能调优定位出某个原生算子耗时过高，需要针对具体形状或数据排布重写更高效率的融合算子。

## 二、AI Core 抽象硬件架构与三大关键流

一枚昇腾处理器内部集成多个 AI Core。Ascend C 对不同型号硬件的底层差异进行了适度抽象，将 AI Core 归纳为计算单元、存储单元与搬运单元三类核心组件。计算单元包含标量单元 Scalar、矢量单元 Vector 与矩阵单元 Cube：Scalar 负责地址计算、循环分支控制以及向其他单元发射异步指令；Vector 负责逐元素、归约、类型转换等矢量运算；Cube 负责密集矩阵乘加运算。存储单元分为外部的 Global Memory 与片上的 Local Memory，二者分别对应 Ascend C 中的 `GlobalTensor` 与 `LocalTensor`。由于计算单元只能直接访问 Local Memory，算子必须先通过 DMA 搬运单元把输入数据从 Global Memory 读入片上，计算完成后再写回外部显存。

![Ascend C 抽象硬件架构](/media/official/ai_core_abstract_architecture.png)

在 Ascend 910B1 平台上，与后续课程直接相关的片上存储容量边界如下：Unified Buffer 即 UB 容量为 `192 KiB`，用于 Vector 计算与数据暂存；L1 Buffer 容量为 `512 KiB`，作为 Cube 侧前级缓冲；L0A 与 L0B 容量各为 `64 KiB`；L0C 累加缓冲容量为 `128 KiB`。同时，DMA 搬运指令要求起始地址与搬运字节数通常满足 `32B` 对齐。

阅读任何一段 Ascend C 代码时，都可以顺着异步指令流、同步信号流与计算数据流三条线索进行拆解。异步指令流由 Scalar 发起，将搬入、计算、搬出等命令非阻塞地送入各执行单元的指令队列，使不同单元得以并行工作。同步信号流负责维护异步执行单元之间的读写依赖，防止计算单元读取尚未搬运完的数据，也防止下一轮搬运覆写尚未被消费的片上缓冲。计算数据流则记录张量在 Global Memory、UB 或 L1/L0 之间的实际搬移路径与格式变换。

## 三、Ascend C 四层 API 体系

Ascend C 基于标准 C++ 语法扩展，按抽象层次分为四个级别。语言扩展层 C API 直接面向指针与静态数组，控制粒度最细。基础 API 将计算单元与搬运单元抽象为基于 `Tensor` 的 C++ 函数，如 `DataCopy`、`Add`、`Cast`、`Mmad`、`Fixpipe` 等，是理解硬件行为与精细调优的核心工具。高阶 API 在基础 API 之上封装了单核常见复杂算法，典型代表是 `matmul::MatmulImpl` 与归一化接口，能够显著缩短开发周期。算子模板库与 Python 前端则进一步面向批量工程化场景与快速原型验证。

![Ascend C 多层级编程架构](/media/official/ascend_c_architecture.png)

本系列课程重点聚焦基础 API 与高阶 API。在写下第一个核函数之前，需要明确两个关键概念：张量 `Tensor` 的核心描述属性包括形状 `shape`、数据类型 `dtype` 以及内存物理排布格式 `format`，其中 `ND` 为通用行优先布局，而矩阵乘在 Cube 侧还会涉及分形排布格式；维度轴 `axis` 用于指定归约、切片或转置所作用的具体维度。

## 四、课程路径与官方参考

本平台的 `Ascend C 算子实战` 共安排十一节课，按官方 `cann-learning-hub` 的知识梯度递进推进：从 `01` 核函数与 `.asc` 直调、`02` `TPipe/TQue` 双缓冲流水、`03` 静态 Tensor 自主内存与显式同步、`04` 泛化 Tiling 与 `DataCopyPad` 尾块防护，逐步过渡到 `05` 归约与量化归一化、`06` 矩阵乘分形格式与高阶 `Matmul`、`07` 真正的 `__mix__(1, 2)` CV 融合算子、`08` 分块 Online Softmax，再收束于 `09` 调试排障与 `10` `msprof` 微架构调优。随后的 `Ascend C 进阶与工程` 覆盖 `TilingKey` 与开源仓测试、PyTorch 接入与 `Aclgraph` 入图、官方开发指南全景及面试白板推导。

学习期间建议配合以下官方一手资料随时查阅接口定义与硬件限制：`cann/cann-learning-hub` 教程仓库、`cann/asc-devkit` API 文档与最佳实践样例、华为昇腾社区最新版《Ascend C 算子开发指南》以及开源算子仓 `ops-math` 与 `ops-nn`。
