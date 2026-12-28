# 08｜CANN 社区版开发指南导读：编程模型、API 分级与工具链

本课对照[CANN 社区版最新 Ascend C 算子开发指南](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/latest/programug/Ascendcopdevg/docs/zh/guide)与 GitCode 源文档 [cann/asc-devkit](https://gitcode.com/cann/asc-devkit/tree/master/docs/zh/guide)，梳理官方架构中的关键概念与工具分工。

阅读建议：如果当前仍在昇腾 910B 上练习入门算子，只需重点掌握 2 级基础 API、`KERNEL_TYPE_AIV_ONLY` 与 `KERNEL_TYPE_MIX_AIC_1_2` 两种核型，以及第四节的四步调试工具链；关于 Ascend 950 的 SIMT 混合编程与 0 级单指令步长控制，可以作为后续查阅的参考资料。

![CANN 社区版 Ascend C 算子开发 6 步流程与工具链总览](/media/diagrams/02-cann-dev-workflow.svg)

## 一、编程模型：SIMD、SIMT 与混合编程

传统 Ascend C 以 SIMD 为主，借助 `TPipe` 与 `TQue` 把 GM 数据搬入片上缓冲再批量计算。最新社区版指南面向新一代 Ascend 950 硬件增加编译选项 `--enable-simt`，引入类 CUDA 的 SIMT 模型以及以 VF 向量函数为切换粒度的混合编程方式。

| 维度 | SIMD | SIMT | SIMD 与 SIMT 混合 |
| --- | --- | --- | --- |
| 硬件支持 | AIV 与 AIC，910B 和 950 均支持 | 仅 AIV 支持，Cube 仅走 SIMD，当前面向 Ascend 950 | 核内按 VF 切换，通过 `__simt_vf__` 与 `Simt::VF_CALL` 调用 |
| 存储与访存 | 通过 MTE2/3 显式搬入 192 KiB UB 或 L1/L0 缓存 | 通过 `Simt::GetThreadIdx()` 经 Data Cache 直访 `__gm__`，也可共享 `__ubuf__` | 规整大块走 MTE2 满带宽搬运，离散索引交由 SIMT 处理 |
| 适用特征 | 规则张量计算 | 分支较多、间接寻址 `arr[idx[i]]` 以及远端原子更新 | 矩阵或连续向量保留在 SIMD，稀疏路由或 Scatter 切换到 SIMT |
| 约束与代价 | 不规则访存效率明显下降 | 线程数需编译期确定，连续算力低于 SIMD | 同一 AIV 任意时刻仅运行一种模式，跨模式访问同段 GM 需维护缓存一致 |

## 二、Ascend C API 的四层分级与选型

| 层级 | 典型调用形式 | 硬件约束 | 适用场景 |
| --- | --- | --- | --- |
| 0 级单指令接口 | `Add(dst, src0, src1, mask, repeatTimes, BinaryRepeatParams{...})` | 单次 repeat 宽 256 B 即 8 个 32 B 块，`repeatTimes` 最大 255，步长单位为 32 B | 需要非连续访存、跨步广播或精细位掩码的热点路径，配置错误容易越界 |
| 2 级连续接口 | `Add(dst, src0, src1, count)` | 一维连续 `count` 元素，内部自动拆分超过 255 次的 repeat 与尾块 | 大多数常规连续 Vector 算子的首选，写法简洁但不支持跨步广播 |
| 3 级运算符重载 | `dst = src0 + src1;` | 作用于整块 `LocalTensor`，跨代兼容性好 | 原型验证与简单公式，粒度固定为整张张量 |
| 高阶 API | `Matmul`、`SoftMax`、`LayerNorm`、`TopK` | 由基础 API 组合并自动管理切分与临时缓冲 | 快速构建核心模块，代价是额外占用临时 UB 且定制自由度略低 |

日常开发的推荐选型顺序是：先用高阶 API 验证整体结构，常规连续向量计算优先使用 2 级接口，只有在确实需要非连续广播或深挖热点性能时才下沉到 0 级接口，3 级重载则适合快速验证表达式逻辑。

## 三、核型声明与 `op_host` 工程结构

核函数入口通常配合 `TPipe`、`TQue` 和 `TBuf` 使用。其中 `TBuf` 分配的片上空间硬件不会自动清零，在做累加之前必须先调用 `Duplicate` 初始化。核型通过 `KERNEL_TASK_TYPE_DEFAULT` 或 `KERNEL_TASK_TYPE` 声明：

| 核型常量 | 计算核配比 | `SetBlockDim(n)` 含义 | 主要注意事项 |
| --- | --- | --- | --- |
| `KERNEL_TYPE_AIV_ONLY` | 纯 Vector | 启动 `n` 个 AIV 核 | 纯向量算子专用，不要误标为 Mix |
| `KERNEL_TYPE_AIC_ONLY` | 纯 Cube | 启动 `n` 个 AIC 核 | 纯矩阵乘专用，核内不做 Vector 计算 |
| `KERNEL_TYPE_MIX_AIC_1_2` | 1 AIC 配 2 AIV | 启动 `n` 组，共 `n` 个 AIC 与 `2n` 个 AIV | 须同时提供 `ASCEND_IS_AIC` 与 `ASCEND_IS_AIV` 分支，Workspace 需大于 0，跨核同步需覆盖两个 AIV 否则容易超时报错 `507015` |

在 Host 侧的 `op_host` 目录中，标准工程依次包含 Tiling 结构体定义与注册、`InferShape` 与 `InferDataType`、`TilingFunc`、算子定义 `ops::OpDef` 以及注册宏 `OP_ADD`。其中 `TilingFunc` 负责计算分块、设置 `SetBlockDim` 与 `SetTilingKey`，并把各用户工作区分别按 512 B 对齐后加上系统保留区通常 16 MiB 上报给框架。

![TilingKey 编译期模板分发与 aclnn 两段式工程架构](/media/diagrams/16-dynamic-tilingkey-aclnn.svg)

## 四、四步官方调试与性能分析工具链

| 步骤 | 工具 | 常用调用方式 | 主要用途与注意点 |
| --- | --- | --- | --- |
| 1. CPU 单步调试 | `ICPU_RUN_KF` 与 `gdb` | `ICPU_RUN_KF(kernel, blockDim, ...);` | 检查公式、索引与 Tiling 逻辑；无法复现多核异步竞态和跨核死锁 |
| 2. 设备侧探针 | `DumpTensor`、`printf`、`assert` | `DumpTensor(local, desc, dumpSize);` | 二分定位设备侧 `NaN` 或数值偏差；`dumpSize` 表示元素数而非字节数，单核缓存约 1 MiB，发布前需关闭 dump |
| 3. 自动检查 | `msSanitizer` | `mssanitizer --tool=memcheck\|racecheck\|initcheck\|synccheck ./bin` | 依次排查越界与非对齐、数据竞态、未初始化读取以及同步配对问题 |
| 4. 性能分析 | `msprof op` 与仿真器 | `msprof op --application="./bin" --output="./out" --aic-metrics="PipeUtilization"` | 真机关注各类 ratio 指标定位瓶颈类型；仿真器输出 `Visualize_data.bin` 与 `trace.json` 用于观察源码热点和流水空泡 |

## 五、后续练习建议

学完本课后，可以先完成本课附带的 4 道自测题和 2 道代码审视题，确认自己掌握了 0 级接口步长约束、核型声明差异与未初始化 `TBuf` 的风险，然后再进入第 70 至 75 课的 CANN-Samples 实战部分进行对照练习。
