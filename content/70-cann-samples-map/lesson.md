# 00｜CANN-Samples 官方仓全图鉴：从 AddCustom 到大模型融合算子

> 18 个必读官方样例 4 周精读表、源码级拆解与 6 类排障手册见 `research/2026-12-cann-samples-deep-guide.md`。本课作为「**CANN-Samples 实战**」导学，帮你一次理清官方仓版图、工程范式、TilingKey 架构与 71–75 课实训路线。

## 一、先认准真仓：官方 CANN 样例 2026 迁移版图

新手最常见弯路是克隆错仓：[`github.com/Ascend/samples`](https://github.com/Ascend/samples) 停留在 CANN 5.1 时代，**不含 `operator/ascendc/`**；经典主仓 [`gitee.com/ascend/samples`](https://gitee.com/ascend/samples) 已公告停更，现役样例全面迁至 GitCode [`cann`](https://gitcode.com/cann) 组织：

- **现役调优知识库**：[`gitcode.com/cann/cann-samples`](https://gitcode.com/cann/cann-samples)（CANN 9.0+，`Samples/` 含 13+ 篇端到端 Perf Stories，覆盖 MatMul、CV 融合、GroupedMatmul、Softmax、FA 与 MoE）。
- **现役 Ascend C 主仓**：[`gitcode.com/cann/asc-devkit`](https://gitcode.com/cann/asc-devkit)（`examples/01_simd_cpp_api/` 全面扩充基础/高阶 API 与最佳实践，覆盖 Atlas A2 `dav-2201` 与 Ascend 950 `dav-3510`）。
- **经典 CANN 8.x 归档**：[`gitee.com/ascend/samples/tree/master/operator/ascendc`](https://gitee.com/ascend/samples/tree/master/operator/ascendc) 与 [`operator_contrib`](https://gitee.com/ascend/samples/tree/master/operator_contrib)（教程面经引用最广，保留完整 `FrameworkLaunch` / `aclnn` 工程）。
- **官方文档与工具**：[Ascend C 指南](https://www.hiascend.com/document/redirect/CannCommunityOpdevAscendC) · [最佳实践](https://hiascend.com/document/redirect/CannCommunityAscendCBestPractice) · [`asc-tools`](https://gitcode.com/cann/asc-tools)。

```text
经典坐标 gitee.com/ascend/samples/operator/ascendc/      现役主仓 gitcode.com/cann/
├── tutorials/          Add/Matmul/Fusion 四大教学样板 ─► asc-devkit/examples/01_simd_cpp_api/00_introduction
├── 0_introduction/     29实装: Add/非对齐/Matmul/混合 ─► asc-devkit/.../00_introduction & 02_features
├── 1_utilities/        printf/assert/DumpTensor 调测  ─► asc-devkit/.../01_utilities
├── 2_features/         TBufPool/CubeGroup/IBShare     ─► asc-devkit/.../03_basic_api (DataCopyPad/SyncAll/Atomic)
├── 3_libraries/        类库入口 (Scatter 等)          ─► asc-devkit/.../04_advanced_api (Matmul/Softmax/LN/TopK)
├── 4_best_practices/   Bank/QuantGMM/L2/MATA/MC²      ─► cann-samples/Samples/2_Performance (13+ Perf Stories)
└── ../operator_contrib/ FlashAttention/MoeTopK/LN     ─► cann-samples/Samples/1_Features & 2_Performance
```

> **910B（`dav-2201`）片上容量硬刻度**：单 AIC 含 `L1 512 KiB`、`L0A 64 KiB`、`L0B 64 KiB`、`L0C 256 KiB`，单 AIV 含 `UB 192 KiB`。任何 `TQue`（× `BUFFER_NUM`）与 `TBuf` 账本总和绝不能越界。

## 二、核心工程范式：`KernelLaunch` vs `FrameworkLaunch`

以官方 [`3_add_kernellaunch`](https://gitee.com/ascend/samples/tree/master/operator/ascendc/0_introduction/3_add_kernellaunch) 与 [`1_add_frameworklaunch`](https://gitee.com/ascend/samples/tree/master/operator/ascendc/0_introduction/1_add_frameworklaunch) 为例，面试高频对比如下：

| 维度 | `KernelLaunch`（核函数直调） | `FrameworkLaunch`（标准工程 + `aclnn`） |
|---|---|---|
| **工程骨架** | 轻量 `CMakeLists.txt` + `main.cpp` + `kernel.cpp` | `msOpGen` 生成 `op_host/` + `op_kernel/` + OPP 安装包 |
| **调用接口** | `<<<blockDim, l2ctrl, stream>>>` / `ACLRT_LAUNCH_KERNEL`；CPU 走 `ICPU_RUN_KF` | **`aclnn` 两段式**：`aclnnXxxGetWorkspaceSize` + `aclnnXxx` |
| **Tiling 传递** | Host 填结构体直接传参给核函数 | `op_host` 跑 `TilingFunc` 序列化，Device 调 `GET_TILING_DATA` |
| **Workspace** | 开发者自行 `aclrtMalloc` 并传入指针 | `GetWorkspaceSizes(1)` 上报 `user + GetLibApiWorkSpaceSize()` |
| **定位** | 秒级编译、`-r cpu/sim/npu` 三模切换，**调优首选** | 安装 `custom_opp_*.run`，**接入 `torch_npu`/生产部署必备** |

**为什么 `aclnn` 必须是两段式？** ① 动态 Shape 的 Workspace 只能在 Stage 1 运行时算清；② 把显存分配交给 PyTorch/框架内存池，避免算子内部私自 `aclrtMalloc` 引发同步停顿与碎片；③ Stage 2 仅做异步入队，契合 Stream 流水与图捕获。

## 三、Host ↔ Kernel 协作与 `TilingKey` 架构

对照 [`12_matmulleakyrelu_frameworklaunch`](https://gitee.com/ascend/samples/tree/master/operator/ascendc/0_introduction/12_matmulleakyrelu_frameworklaunch)，生产级算子严格分层：

- **`op_host` 侧**：用 `BEGIN_TILING_DATA_DEF` 定义参数；在 `TilingFunc` 中依据 `PlatformAscendC` 算切分并调 `SetBlockDim`（纯 Vector 填 AIV 核数；`1 AIC : 2 AIV` 融合算子填 **AIC 核数**）；调 `SetTilingKey(key)` 路由分支；上报 `GetWorkspaceSizes(1)[0] = user + GetLibApiWorkSpaceSize()`（漏加系统空间必越界）。
- **`op_kernel` 侧**：`GET_TILING_DATA` 解包后用 `TILING_KEY_IS(key)` 编译期裁剪独立精简二进制（消分支、降 icache miss）；单 `TPipe` 统筹 `TQue<VECIN/VECOUT, 2>` 双缓冲与 `TBuf<VECCALC>` 临时缓冲。
- **排障闭环**：先 `-r cpu` 孪生 + `DumpTensor`，再跑 `msSanitizer`（`memcheck`/`racecheck`/`synccheck`）抓越界与 `SyncAll` 死锁，最后用 `msprof op` / `npusim` 定位流水气泡。

![CANN 社区版 Ascend C 算子端到端 6 步开发闭环（Host Tiling、msSanitizer、msprof 与 aclnn）](/media/diagrams/02-cann-dev-workflow.svg)

## 四、71–75 课「CANN-Samples 实战」精读与仿真路线

| 课次 | 专题主线 | 锚定官方样例 | 核心产出与面试武器 |
|---|---|---|---|
| **71 课** | **Vector 工程化与非对齐** | `3_add_kernellaunch` · `21_vectoradd` · `16_unaligned_abs` · `data_copy_pad` | 32B 块大小核均衡公式、`DataCopyPad` 字节/块单位规则与 Padding 防污染 |
| **72 课** | **内存复用、原子加与同步** | `2_tbufpool` · `atomic_operations` · `sync_all` · `4_bank_conflict` | `192 KiB` UB 压缩、`SetAtomicAdd/None` 闭环、`SyncAll` 防死锁与 Bank/MATA 冲突 |
| **73 课** | **高阶 API 源码透视** | `asc-devkit/04_advanced_api`（`softmax`/`layernorm`/`transpose`）· `softmax_membase_story` | 高阶 API 临时 UB 核算、`AdjustSoftMaxRes` 掩码与 Online Softmax 递进调优 |
| **74 课** | **Cube Matmul 与 CV 融合** | `10_matmul` · `20_mmad` · `12_matmulleakyrelu` · `matmul_leakyrelu_fusion_story` | 穿透 `LoadData/Mmad/Fixpipe`，复盘 910B4 4096³ 从 6214 ms → 1.38 ms 演进 |
| **75 课** | **大模型融合与排障闭环** | `FlashAttentionScore` · `6_group_matmul` · `MoeSoftMaxTopk` · `21_all_gather_matmul` | 贯通 FA、QuantGroupMatmul、MoE Routing、MC² 与 `msSanitizer` 排障体系 |
