# 00｜CANN-Samples 样例仓库结构与学习路线

本课介绍 CANN 官方样例仓库的当前分布、两种常见工程组织方式以及 `op_host` 与 `op_kernel` 的分工，并列出后续 71 至 75 课的练习对应关系，方便在阅读源码和动手实现之间快速定位。

## 一、官方样例仓库的当前位置

初学时容易打开已经过时的仓库。[`github.com/Ascend/samples`](https://github.com/Ascend/samples) 仍停留在 CANN 5.1 时期，不包含 `operator/ascendc/` 目录；经典主仓 [`gitee.com/ascend/samples`](https://gitee.com/ascend/samples) 已停止更新。当前维护的样例主要集中在 GitCode 的 [`cann`](https://gitcode.com/cann) 组织下。

首先是 [`gitcode.com/cann/cann-samples`](https://gitcode.com/cann/cann-samples)，面向 CANN 9.0 及以上版本，重点收集端到端的性能调优案例，涵盖矩阵乘、融合算子、分组矩阵乘、Softmax、FlashAttention 与 MoE。其次是 [`gitcode.com/cann/asc-devkit`](https://gitcode.com/cann/asc-devkit)，提供最新的基础 API、高阶 API 与最佳实践示例，覆盖 Atlas A2 与 Ascend 950 平台。如果需要查阅经典 `FrameworkLaunch` 与 `aclnn` 工程，仍可参考归档的 [`operator/ascendc`](https://gitee.com/ascend/samples/tree/master/operator/ascendc) 与 [`operator_contrib`](https://gitee.com/ascend/samples/tree/master/operator_contrib) 目录。配套文档入口为[Ascend C 指南](https://www.hiascend.com/document/redirect/CannCommunityOpdevAscendC)、[最佳实践](https://hiascend.com/document/redirect/CannCommunityAscendCBestPractice)以及工具仓 [`asc-tools`](https://gitcode.com/cann/asc-tools)。

```text
经典坐标 gitee.com/ascend/samples/operator/ascendc/      现役主仓 gitcode.com/cann/
├── tutorials/          Add/Matmul/Fusion 教学样板    ─► asc-devkit/examples/01_simd_cpp_api/00_introduction
├── 0_introduction/     Add/非对齐/Matmul/混合样例    ─► asc-devkit/.../00_introduction & 02_features
├── 1_utilities/        printf/assert/DumpTensor 调测 ─► asc-devkit/.../01_utilities
├── 2_features/         TBufPool/CubeGroup/IBShare    ─► asc-devkit/.../03_basic_api
├── 3_libraries/        类库入口样例                  ─► asc-devkit/.../04_advanced_api
├── 4_best_practices/   Bank/QuantGMM/L2/MATA/MC²     ─► cann-samples/Samples/2_Performance
└── ../operator_contrib/ FlashAttention/MoeTopK/LN    ─► cann-samples/Samples/1_Features & 2_Performance
```

在昇腾 910B 上，单 AIC 拥有 512 KiB L1、64 KiB L0A、64 KiB L0B 与 256 KiB L0C，单 AIV 拥有 192 KiB UB。所有队列乘以双缓冲份数与临时缓冲之和都不能超过对应上限。

## 二、KernelLaunch 与 FrameworkLaunch 的对比

官方样例中同一个算子通常会提供两种工程外壳。以 `3_add_kernellaunch` 与 `1_add_frameworklaunch` 为例，主要差异如下：

| 维度 | `KernelLaunch` 核函数直调 | `FrameworkLaunch` 标准框架工程 |
| --- | --- | --- |
| 工程目录 | 精简的 `CMakeLists.txt`、`main.cpp` 与 `kernel.cpp` | 由 `msOpGen` 生成的 `op_host/`、`op_kernel/` 与 OPP 安装包 |
| 调用方式 | 直接通过 `<<<blockDim, l2ctrl, stream>>>` 或 `ACLRT_LAUNCH_KERNEL` 启动，CPU 调测使用 `ICPU_RUN_KF` | 采用两段式 `aclnn` 接口，即先调用 `GetWorkspaceSize` 再调用执行函数 |
| Tiling 传递 | Host 填写结构体后直接作为参数传入核函数 | `op_host` 序列化后下发，Device 侧调用 `GET_TILING_DATA` 解包 |
| 工作区管理 | 开发者自行申请外部显存并传入指针 | 通过 `GetWorkspaceSizes(1)` 上报用户空间加系统空间大小 |
| 适用场景 | 编译快、支持 CPU/仿真/NPU 切换，适合算法验证与调优 | 打包安装后可接入 `torch_npu` 等框架，适合正式部署 |

`aclnn` 之所以分为两段调用，主要有三个原因：首先是动态形状的工作区大小只能在第一阶段运行时计算；其次是将显存分配交还给框架内存池，可以避免算子内部自行申请显存引发同步停顿与碎片；最后是第二阶段仅执行异步入队，便于融入 Stream 流水和图捕获。

## 三、Host 与 Kernel 的职责分工

以 `12_matmulleakyrelu_frameworklaunch` 这类完整算子为例，工程上通常将 Host 侧与 Device 侧严格分离。`op_host` 负责定义 Tiling 结构体，在 `TilingFunc` 中查询硬件资源、计算切分并调用 `SetBlockDim`；纯向量算子填写 AIV 核数，而 1 AIC 配 2 AIV 的融合算子需要填写 AIC 核数。同时还需设置 `SetTilingKey` 并上报用户工作区与 `GetLibApiWorkSpaceSize()` 之和，漏加系统保留区会导致运行越界。

`op_kernel` 侧通过 `GET_TILING_DATA` 解包参数，并用 `TILING_KEY_IS` 在编译期裁剪出不同的模板特化分支，以减少运行期判断和指令缓存压力。片上缓冲统一交由单个 `TPipe` 管理。开发与验证时建议依次走通 CPU 单步调试与 `DumpTensor`、`msSanitizer` 内存与同步检查，以及 `msprof op` 或仿真器流水分析。

![CANN 社区版 Ascend C 算子端到端 6 步开发流程](/media/diagrams/02-cann-dev-workflow.svg)

## 四、后续 71 至 75 课安排

| 课号 | 课程主题 | 对应算子与核心技术 |
| --- | --- | --- |
| 71 课 | 核函数拉起与多项式算子 | `SinhApprox`，对比 `KernelLaunch` 与 `FrameworkLaunch`，练习 `SinhTilingData` 与五阶泰勒逼近 |
| 72 课 | 归约类向量算子 | Safe Softmax 与 `RMSNorm`，练习 FP16 防溢出、两趟 UB 归约、`V_S` 同步与单行 `workBuf` 复用 |
| 73 课 | 矩阵乘与激活融合 | `MatmulLeakyReluCustom`，练习 HBM 带宽核算、正负分解 LeakyReLU 与 1 AIC 对 2 AIV 跨核协作 |
| 74 课 | 分块注意力算子 | `FlashAttentionScore`，练习 Online Softmax 递推、因果掩码块跳过与 UB 驻留 |
| 75 课 | 动态形状算子工程化 | 5-bit `TilingKey` 编译期分发、小输入控核、大小核均衡拆分与 `aclnn` 512 B 工作区对齐 |
