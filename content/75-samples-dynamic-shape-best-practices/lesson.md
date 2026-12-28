# 05｜动态形状算子工程化：TilingKey、控核与 aclnn 工作区

完成单个固定形状核函数的验证只是入门。要把算子交付给 PyTorch-NPU、MindSpore 或推理引擎使用，通常还需要解决三个工程问题：首先是如何在不引入热路径分支的前提下支持多种配置组合，其次是在动态形状下如何控制启用核数并均衡划分大小核，最后是如何遵循 `aclnn` 的两段式工作区对齐约定。

## 1. 位编码 `TilingKey` 与编译期模板分发

动态形状算子往往需要同时应对多种数据类型、是否 32B 对齐、是否启用双缓冲以及是否存在尾块。如果把这些标志全部放在 `TilingData` 中，并在 Device 核函数循环内部用运行时 `if/else` 判断，会同时带来代码体积增大、寄存器按最复杂分支分配以及指令缓存抖动等问题。

`CANN-Samples` 中常见的做法是 Host 计算键、Device 编译期裁剪。`op_host` 侧在 `TilingFunc` 内将离散策略位打包为紧凑整数 `tiling_key`，通过 `context->SetTilingKey(key)` 下发；`op_kernel` 侧通过 `TILING_KEY_IS(k)` 分发到对应模板特化，编译器会在构建阶段消除未选中分支，为每个键生成精简的代码路径。

本课采用 5-bit `TilingKey` 布局，合法取值范围为 0 至 31：

| 位域 | 字段含义 | 编码规则 |
| --- | --- | --- |
| `bit [1:0]` | `dtype` | `"float16"` 为 0，`"float32"` 为 1，`"bfloat16"` 为 2，`"int8"` 为 3 |
| `bit 2` | `aligned` | `1` 表示 32B 对齐走 `DataCopy`，`0` 表示非对齐走 `DataCopyPad` |
| `bit 3` | `double_buf` | `1` 表示开启双缓冲 `BUFFER_NUM=2`，`0` 表示单缓冲 |
| `bit 4` | `has_tail` | `1` 表示核内末块为非满尾块，`0` 表示纯满块无尾块分支 |

例如配置 `("float16", aligned=True, double_buf=True, has_tail=False)` 对应的编码为 `0 | (1 << 2) | (1 << 3) | (0 << 4) = 12`。

## 2. 动态形状控核与大小核均衡拆分

单核 UB 容量为 192 KiB 即 `196608 B`。给定元素字节宽 `dtype_bytes`、同时驻留的张量份数 `copies` 以及缓冲深度 `buf_num = 2 if double_buf else 1`，单槽可用字节为 `ub_limit // (copies * buf_num)`。必须先将其按 32B 向下取整，再除以 `dtype_bytes` 得到 `tile_elems`。例如 FP16、`copies=5` 且开启双缓冲时，单槽预算为 `196608 // 10 = 19660 B`，向下对齐后为 `19648 B`，对应 9824 个元素。

多核任务划分需要守住两条规则。首先是小输入控核 `used_cores = min(available_cores, total_blocks)`。以 32B 粒度 `align_elems = 32 // dtype_bytes` 计算总块数 `total_blocks = ceil(total_elems / align_elems)`；当 `total_elems = 48` 个 FP16 元素即 3 个 32B 块，而设备共有 20 个核时，只需启动 `used_cores = 3` 个核，空张量则启动 0 核，同时在核内保留 `if (blockIdx >= usedCores) return;` 防护。

其次是大小核均衡拆分，始终满足 `former_num + tail_num == used_cores` 与 `former_num * former_elems + tail_num * tail_elems == total_elems`。如果总长度已按 32B 对齐，则按 `total_blocks` 均分给 `used_cores`，每核长度和起点均保持 32B 对齐；例如 1024 个 FP16 共 64 块分给 6 核，得到 4 个大核各 176 元素和 2 个小核各 160 元素。如果总长度未对齐，则改走 `DataCopyPad` 路径，直接按 `divmod(total_elems, used_cores)` 均分元素，各核差距不超过 1。此外，只要大核或小核的元素数不能被 `tile_elems` 整除，就自动将 `has_tail` 置为 `True`。

## 3. `aclnn` 两段式调用与 Workspace 对齐约定

`aclnn` 把算子执行拆为两个阶段。第一阶段 `GetWorkspaceSize` 在 Host 计算所需临时 GM 字节数并交由框架显存池分配；第二阶段执行接口接收 `workspaceAddr` 并异步下发到 `aclrtStream`。计算工作区时必须预留系统保留区 `sysWorkspaceSize`，在昇腾 910B 上通常为 `16 MiB` 即 `16777216 B`，用户段从 `AlignUp(sys_workspace, align)` 之后开始排布；此外每个用户临时缓冲都要独立按 `align` 默认 512 B 向上对齐，以满足总线突发对齐并避免相邻段重叠。例如 `user_buffers = [100, 512, 513]` 对齐后分别占用 `512`、`512` 与 `1024` 字节，加上系统保留区后总量为 `16 MiB + 2048 B`。

![动态 Shape 工程化 5-bit TilingKey、aclnn Workspace 512B 对齐与编译期特化图](/media/diagrams/16-dynamic-tilingkey-aclnn.svg)

## 4. 静态多路分发与标准框架工程对比

| 维度 | 核函数静态多路分发 | 标准 `op_host + TilingKey` 工程 |
| --- | --- | --- |
| 分发机制 | Host 按形状条件直接选择不同模板分支 | Host 调用 `SetTilingKey`，Device 用 `TILING_KEY_IS` 编译期特化 |
| 主要特点 | 框架样板少，便于快速实验与定向裁剪 | Host 与 Device 解耦，便于接入 `aclnn`、PyTorch-NPU 与图引擎 |
| 需要注意 | 难以直接注册进标准框架算子库 | 需收敛正交维度并裁剪无效键，控制编译产物体积 |

典型的标准算子工程目录结构如下：

```text
CustomOp/
├── op_host/          # xxx_tiling.h (TilingData) + xxx.cpp (TilingFunc/TilingKey/Workspace)
├── op_kernel/        # xxx.cpp (TILING_KEY_IS 模板分发 + Kernel 类)
├── AclNNInvocation/  # 两段式 aclnn 调用与精度对拍示例
├── tests/{ut,st}/    # 单元与多形状系统回归测试
└── build.sh          # 编译、打包 .run 与安装脚本
```

## 5. 本课练习

本课练习共 8 条测试，请在 `solution.py` 中实现以下四个函数。首先是 `encode_tiling_key(dtype, aligned, double_buf, has_tail)` 与 `decode_tiling_key(key)`，按上述 5-bit 布局互转，遇到非法类型、非 `bool` 标志或越界键时抛出 `ValueError`。其次是 `plan_dynamic_tiling(total_elems, dtype_bytes, available_cores, ub_limit=196608, copies=3, double_buf=True, dtype=None)`，按 32B 向下取整计算 `tile_elems`、小输入控核、大小核均衡拆分并自动生成 `tiling_key`。最后是 `compute_aclnn_workspace(user_buffers, sys_workspace=16*1024*1024, align=512)`，对齐系统保留区与各用户段并返回总字节、用户总字节、`offsets` 与 `aligned_sizes`。
