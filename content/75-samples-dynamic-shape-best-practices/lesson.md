# 05｜CANN-Samples 工程最佳实践：动态 Shape、TilingKey 分发与算子工程化交付

会写单个固定 Shape 的 Kernel 只是入门；能交付给 PyTorch-NPU、MindSpore 或生产推理引擎的 CANN 算子，必须闯过 `CANN-Samples` `2_features` 与 `4_best_practices` 定义的三道工程关卡：**位编码 `TilingKey` 分发、动态 Shape 大小核与控核策略、`aclnn` 两段式 Workspace 对齐契约**。

## 1. `op_host` 位编码 `TilingKey` 与 Device 侧 `TILING_KEY_IS` 特化

动态 Shape 算子同时面对多种数据类型、是否 32B 对齐、是否开启双缓冲以及是否存在尾块。如果把这些标志塞进 `TilingData` 里在 Device 循环内部做运行时 `if/else`，会引发三重灾难：**代码体积膨胀、寄存器按最重分支分配导致占用率暴跌、高频分支引发 I-Cache 抖动**。

官方 `CANN-Samples` 的标准解法是 **Host 算键 + Device 编译期裁剪**：

1. **`op_host` 侧**：在 `TilingFunc` 里把离散策略位打包成紧凑整数 `tiling_key`，调用 `context->SetTilingKey(key)`；
2. **`op_kernel` 侧**：通过 `if (TILING_KEY_IS(k))` 分发到对应模板特化，编译器在构建期直接做死代码消除，为每个有效键生成精简紧凑的指令流。

本课采用典型 5-bit `TilingKey` 布局（合法值域 `0..31`）：

| 位域 | 含义 | 编码表 |
|---|---|---|
| `bit [1:0]` | `dtype` | `"float16"→0`, `"float32"→1`, `"bfloat16"→2`, `"int8"→3` |
| `bit 2` | `aligned` | `1` = 32B 对齐走 `DataCopy` 快路径；`0` = 非对齐走 `DataCopyPad` |
| `bit 3` | `double_buf` | `1` = 开启双缓冲（`BUFFER_NUM=2`）；`0` = 单缓冲 |
| `bit 4` | `has_tail` | `1` = 核内末次迭代有非满尾块；`0` = 纯满块零分支 |

例如 `("float16", aligned=True, double_buf=True, has_tail=False)` 编码为 `0 | (1<<2) | (1<<3) | (0<<4) = 12`。

## 2. 动态 Shape 控核策略与大小核均衡拆分

单核 UB 容量仅 `192 KiB`（`196608 B`）。对元素宽 `dtype_bytes`、同驻 `copies` 份张量、缓冲数 `buf_num = 2 if double_buf else 1`，单槽可用字节为 `ub_limit // (copies * buf_num)`，**必须先按 32B 向下取整**再除 `dtype_bytes` 得单核 `tile_elems`（例：`FP16`、`copies=5`、`double_buf=True` 时 `196608 // 10 = 19660 B → 19648 B → 9824` 元素）。

多核划分必须严守两条铁律：

- **小输入控核 `used_cores = min(available_cores, total_blocks)`**：以 32B 块粒度 `align_elems = 32 // dtype_bytes` 计总块数 `total_blocks = ceil(total_elems / align_elems)`。当 `total_elems = 48`（`FP16` 仅 3 个 32B 块）而芯片有 20 核时，只应启动 **`used_cores = 3`** 核（空张量 `0` 核），并在核内二次防护 `if (blockIdx >= usedCores) return;`——绝不能按全部 `available_cores` 裸起导致空核越界踩踏 GM！
- **大小核（Former / Tail）均衡拆分**：始终满足 `former_num + tail_num == used_cores` 与 `former_num * former_elems + tail_num * tail_elems == total_elems`：
  - 若 `aligned = (total_elems % align_elems == 0)`：按 `total_blocks` 均分给 `used_cores`，每核长度与起始偏移**全部 32B 对齐**（例：`1024` 个 `FP16` = 64 块分 6 核 → 4 个大核各 `176` 元素、2 个小核各 `160` 元素，最大差仅 1 个 32B 块）。
  - 若非对齐（`aligned = False`）：走 `DataCopyPad` 路径，直接按元素均分 `divmod(total_elems, used_cores)`，各核负载差不超过 1 个元素。
  - 若 `former_elems % tile_elems != 0` 或 `(tail_num > 0 and tail_elems % tile_elems != 0)`，自动置位 `has_tail = True`。

## 3. `aclnn` 两段式调用与 Workspace 512B 对齐契约

`aclnn` 将算子执行拆为两步：**第一段 `GetWorkspaceSize`** 在 Host 计算精确临时 GM 字节数（供框架缓存池复用），**第二段执行接口**传入 `workspaceAddr` 异步下发到 `aclrtStream`。计算 Workspace 时有两条硬红线：

1. **必须预留系统工作区 `sysWorkspaceSize`**（昇腾 910B 常规为 `16 MiB = 16777216 B`），用户段从 `AlignUp(sys_workspace, align)` 之后起排；
2. **每个用户临时缓冲必须独立按 `align`（默认 `512 B`）向上对齐**：既满足 L2/HBM 突发对齐，也保证相邻段绝不重叠。例如 `user_buffers = [100, 512, 513]`，对齐后分别占 `512 / 512 / 1024 B`，总计 `16 MiB + 2048 B`。

![动态 Shape 工程化 5-bit TilingKey、aclnn Workspace 512B 对齐与编译期特化全貌图](/media/diagrams/16-dynamic-tilingkey-aclnn.svg)

## 4. 决赛四级分发 vs 官方 `CANN-Samples` 工程化模板

对照决赛代码 [[src:kernel.asc:5155-5182|run_kernel 分发]] 与官方 `CANN-Samples` 架构：

| 维度 | 决赛 `run_kernel`（`Micro→Slab1→C2→General`） | 官方 `CANN-Samples`（`op_host + TilingKey`） |
|---|---|---|
| 分发机制 | Host 侧按 Shape 依次调 4 级 × 4 类型模板（16 路） | `SetTilingKey` 传整数键，Device 侧 `TILING_KEY_IS` 编译期特化 |
| 优势 | 零框架样板、极速调优、针对特定赛题极致裁剪 | Host/Device 二进制解耦，原生接入 `aclnn` / PyTorch-NPU / GE |
| 风险控制 | 难直接注册进框架图引擎 | 需压缩正交维度、裁剪无效键，防止编译产物组合爆炸 |

可直接用于面试阐述与开源贡献的算子工程目录模板：

```text
CustomOp/
├── op_host/      # xxx_tiling.h (TilingData) + xxx.cpp (TilingFunc/TilingKey/Workspace)
├── op_kernel/    # xxx.cpp (TILING_KEY_IS 模板分发 + Kernel 类)
├── AclNNInvocation/  # 两段式 aclnn 调用与精度对拍示例
├── tests/{ut,st}/    # 单元(CPU) + 系统(NPU 多 Shape 对抗用例) 回归套件
└── build.sh          # 一键编译、打包 .run 与安装到 opp/vendors
```

## 5. 本课实战练习

本课练习共 8 条测试，请在 `solution.py` 实现 4 个核心工程函数：
1. `encode_tiling_key(dtype, aligned, double_buf, has_tail)` 与 `decode_tiling_key(key)`：按上述 5-bit 布局互转，非法类型、非 `bool` 标志或越界键抛 `ValueError`；
2. `plan_dynamic_tiling(total_elems, dtype_bytes, available_cores, ub_limit=196608, copies=3, double_buf=True, dtype=None)`：按 32B 向下取整算 `tile_elems`、小输入控核、大小核均衡拆分并自动推导 `tiling_key`；
3. `compute_aclnn_workspace(user_buffers, sys_workspace=16*1024*1024, align=512)`：对齐系统保留区与各用户段并返回总字节、用户总字节、`offsets` 与 `aligned_sizes`。
