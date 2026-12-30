# 01｜工程化算子交付：TilingKey 模板、Workspace 与 ops-math UT/ST

前面通过单文件 `.asc` 直调可以快速验证核函数算法与硬件流水，但在实际业务与开源算子仓中，算子需要以标准包的形式支持任意形状、数据类型和属性组合，并供 `aclnn` 两段式接口与上层框架调用。本节结合官方 `cann-learning-hub` 完整版第 `03.05` 与第 `06.02` 至 `06.04` 课，梳理工程化算子交付的核心组件。

## 一、`op_host` / `op_kernel` 结构与 `TilingKey` 模板化

标准自定义算子工程通常划分为主机侧 `op_host` 与设备侧 `op_kernel` 两部分。`op_host` 负责注册算子原型定义 `op_def`、实现形状推导 `InferShape` 以及根据运行时输入形状与属性计算 Tiling 参数；`op_kernel` 则负责具体的核函数计算实现。

![TilingKey 模板分发机制](/media/official/tilingkey.png)

当同一个算子需要兼顾多种数据类型、对齐路径、双缓冲开关或尾块分支时，如果在核函数运行期写大量 `if/else`，既增加标量开销又浪费寄存器。工程化做法是在 `op_host` 侧把这些编译期常量特征打包成整数位掩码 `TilingKey`，在设备侧通过模板特化或 `TILING_KEY_IS` 宏分发到各自精简的二进制核函数分支。本节练习即以 `5-bit` 编码为例，将 `dtype`、`aligned`、`double_buf` 与 `has_tail` 打包至 `0..31`。

## 二、属性 `Attr` 与 `Workspace` 对齐契约

算子属性分为必选属性与可选属性两类，在 `op_host` 中解析并写入 Tiling 结构体下发给核函数。对于单个核或跨核计算无法完全驻留在片上 UB 或 L1 的中间数据，需要申请设备侧全局临时缓冲即 `Workspace`。在 `aclnn` 两段式调用中，第一阶段由 `GetWorkspaceSize` 返回所需字节数，框架分配显存后传入第二阶段执行。

计算 `Workspace` 总大小时需要注意两项契约：一是高阶 API 或框架本身可能占用一段系统保留区，例如默认的 `16 MiB` 系统空间；二是用户自定义各段临时缓冲区应当紧跟系统区之后，且每段起始偏移与对齐长度均按 `512B` 向上取整（零字节段保持不变），避免相邻临时区之间产生伪共享或非对齐访存隐患。

![Ascend C Workspace 存储排布示意](/media/official/workspace.png)

## 三、`ops-math` 开源算子仓目录与 UT/ST 规范

向 `ops-math` 或 `ops-nn` 等 CANN 开源算子仓提交算子时，通常在 `experimental/<category>/<op_name>/` 下组织如下文件：`op_host/` 存放 `*_def.cpp`、`*_infershape.cpp` 与 `*_tiling.cpp`；`op_kernel/` 存放 `*_tiling_data.h`、`*_tiling_key.h`、`*.h` 与 `*.cpp`；`examples/` 提供 `aclnn` 端到端调用示例；`tests/ut/` 则拆分主机侧 `Tiling UT`、`InferShape UT` 与基于 CPU 孪生的 `Kernel UT`。编译打包通过 `bash build.sh --pkg --soc=ascend910b --ops=<op_name>` 完成，安装自定义算子包后即可运行回归测试。

![开源算子仓开发与验证流程](/media/official/opensource_repo_operator_dev_flow.png)

## 四、课后练习指南

本节 Python 练习要求在 `solution.py` 中实现 `encode_tiling_key`、`decode_tiling_key`、`plan_dynamic_tiling` 与 `compute_aclnn_workspace` 四个核心工程函数，覆盖 `32` 种组合往返编解码、小输入控核、大小核对齐拆分、单槽 `32B` 向下取整以及 `512B` 多段 `Workspace` 偏移规划，共计 `8` 个测试用例。
