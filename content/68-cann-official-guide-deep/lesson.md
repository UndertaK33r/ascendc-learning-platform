# 08｜CANN 社区版最新官方开发指南精读：SIMD/SIMT、API 分级与全工具链

> 本课对标 [CANN 社区版最新 Ascend C 算子开发指南](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/latest/programug/Ascendcopdevg/docs/zh/guide) 与 GitCode 源文档 [cann/asc-devkit（`docs/zh/guide`）](https://gitcode.com/cann/asc-devkit/tree/master/docs/zh/guide)（完整精读与 `50–56` / `60–68` / `70–75` 映射见 `research/2026-12-cann-community-guide-notes.md`）。学完你能按官方最新蓝图选定 **SIMD/SIMT、API 层级、核型声明与四步排障工具**。

![CANN 社区版 Ascend C 算子开发 6 步全链路与工具链总览](/media/diagrams/02-cann-dev-workflow.svg)

## 一、编程范式演进：SIMD vs SIMT 与混合编程

传统 Ascend C 以 **SIMD** 为核心，通过 `TPipe`/`TQue` 将 GM 数据搬入 `UB（192 KiB）` 或 `L1（512 KiB）` 批处理。CANN 社区版最新指南面向新一代硬件（Ascend 950 / `dav-3510`，编译加 `--enable-simt`）引入类 CUDA 的 **SIMT** 与 **SIMD+SIMT 混合编程**，以 **VF（Vector Function）** 为切换粒度取长补短。

| 维度 | SIMD（矢量/矩阵主力） | SIMT（类 CUDA 线程范式） | SIMD + SIMT 混合编程 |
|---|---|---|---|
| **硬件与代际** | AIV + AIC；910B（`dav-2201`）与 950（`dav-3510`）全支持 | 仅 AIV，**Cube 仅支持 SIMD**；Ascend 950 支持 | 核内按 **VF** 切换（`__simt_vf__` / `Simt::VF_CALL<Fn>(Simt::Dim3{...})`） |
| **存储与访存** | 强制 MTE2/3 `DataCopy` 经 `UB（192 KiB）`/`L1（512 KiB）`/`L0A&B（64 KiB）`/`L0C（128 KiB）` | `Simt::GetThreadIdx()` / `GetThreadNum()` 经 **Data Cache** 直访 `__gm__`（可配 `SetLocalMemorySize`），亦可共享 `__ubuf__` | 规整大块走 MTE2→UB 满带宽；离散索引走 SIMT DCache 省对齐搬运 |
| **分支与原子** | 擅长规则张量；发散分支与离散更新写 Mask 繁琐 | 原生支持分支、间接寻址 `arr[idx[i]]`、协作组与远端 `atomicAdd` | 大块矩阵/逐元素留 SIMD，MoE 路由/Scatter-Gather 切 SIMT |
| **代价与边界** | 不规则访存带宽骤降 | 线程数须编译期常量（`LAUNCH_BOUND`）；连续算力低于 SIMD | 单 AIV 同刻仅跑一种模式，跨模式访同段 GM 须控缓存一致（`asc_dcci`） |

## 二、Ascend C API 四层分级体系与选型法则

| 层级 | 典型调用形态 | 硬件映射与约束 | 适用场景与代价 |
|---|---|---|---|
| **0 级（单指令高控制）** | `Add(dst, src0, src1, mask, repeatTimes, BinaryRepeatParams{...})` | 单次 repeat 宽 **256 B = 8 × 32 B**（`float` 64 / `half` 128 元素）；`repeatTimes` 上限 **255**；`blkStride`/`repStride` 单位 **32 B** | 非连续访存、跨步广播（`src1RepStride=0` 零拷贝加 Bias）、位掩码。代价：极易配错越界；`float` 单指令最多 `255 × 64 = 16,320` 元素（`63.75 KiB`） |
| **2 级（连续计算）** | `Add(dst, src0, src1, count)` | 一维连续 `count` 元素，内部自动拆 >255 repeat 与尾块 mask | 90% 常规连续 Vector 算子主力。代价：不支持跨步与单指令广播 |
| **3 级（运算符重载）** | `dst = src0 + src1;`（支持 `+ - * / \| & < > <= >= == !=`） | 针对整块 `LocalTensor` 生成通用计算指令，跨代兼容性最强 | 快速原型与整 Tensor 规则公式。代价：粒度锁死为整张 Tensor |
| **高阶 API（单核算法）** | `Matmul`（`REGIST_MATMUL_OBJ`/`Iterate`）、`SoftMax`、`LayerNorm`、`TopK` | 由基础 API 组合，自动编排 L1/L0/UB 切分与临时缓冲 | 大模型核心模块快速达峰。代价：额外占临时 UB（`sharedTmpBuffer`），定制自由度不如基础 API |

**选型顺序**：高阶 API 搭骨架 → 常规连续向量写 2 级 → 仅需非连续/广播或抠热路径时下沉 0 级 → 3 级用于原型验证。

## 三、核型声明与 `op_host` 标准工程架构

Device 入口 `extern "C" __global__ __aicore__ void xxx(GM_ADDR x, ..., GM_ADDR workspace, GM_ADDR tiling)` 配合 `TPipe`（`192 KiB` UB）、`TQue`（自动同步）与 `TBuf`（**硬件不清零**，累加前必须 `Duplicate(..., 0)`）。核型用 `KERNEL_TASK_TYPE_DEFAULT(...)` 或 `KERNEL_TASK_TYPE(key, ...)` 声明：

| 核型常量 | 配比 | `SetBlockDim(n)` 含义 | 适用场景与硬红线 |
|---|---|---|---|
| `KERNEL_TYPE_AIV_ONLY` | 纯 Vector | `n` 个 AIV 核 | 纯向量算子，禁止误标 Mix |
| `KERNEL_TYPE_AIC_ONLY` | 纯 Cube | `n` 个 AIC 核 | 纯矩阵乘，禁止核内 Vector 计算 |
| `KERNEL_TYPE_MIX_AIC_1_2` | **1 AIC : 2 AIV** | **`n` 组组合**（`n` AIC + **`2n` AIV**） | CV 融合算子。**三红线**：① 必须实现 `ASCEND_IS_AIC`/`ASCEND_IS_AIV` 双分支，纯 Vector 误配报 **Error 95**；② `Workspace > 0`（加 `16 MiB` 系统区）；③ `CrossCoreSetFlag`/`WaitFlag` 须覆盖 **2 个 AIV**，漏同步致孤儿核超时（**`507015`**） |

Host 侧 `op_host` 五件套：`BEGIN_TILING_DATA_DEF` + `REGISTER_TILING_DATA_CLASS` → `InferShape` / `InferDataType` → `TilingFunc`（`SetBlockDim`、`SetTilingKey`、用户 Workspace 独立按 **512 B** 对齐并加 `16 MiB` 系统区）→ `ops::OpDef` → `OP_ADD(XxxCustom)`，衔接 `aclnn` 两段式调用与 `TILING_KEY_IS` 编译期特化。

![TilingKey 编译期模板分发与 aclnn 两段式工程架构](/media/diagrams/16-dynamic-tilingkey-aclnn.svg)

## 四、四步官方排障与性能验真闭环

| 步骤 | 官方工具 | 核心命令 / 用法 | 定位问题与红线 |
|---|---|---|---|
| **1. 孪生单步** | `ICPU_RUN_KF` + `gdb` | `ICPU_RUN_KF(kernel, blockDim, ...);` | 查公式、索引与 Tiling；**盲区**：无法复现多核异步流水与 1:2 跨核死锁 |
| **2. 设备探针** | `DumpTensor`、`printf`、`assert` | `DumpTensor(local, desc, dumpSize);`<br>`assert(off < len);` | NPU 域二分定位 NaN/漂移。`dumpSize` 是**元素数**非字节；单核缓存约 **`1 MiB`**；发布必加 **`-DASCENDC_DUMP=0`** |
| **3. 自动扫雷** | `msSanitizer` | `mssanitizer --tool=memcheck\|racecheck\|initcheck\|synccheck ./bin` | 依次抓：越界/多核踩踏/非对齐、流水/核间竞态、未初始化 UB/GM 读、未配对同步/死锁 |
| **4. 性能剖析** | `msprof op` 与 `msprof op simulator` | `msprof op --application="./bin" --output="./out" --aic-metrics="PipeUtilization"`<br>`msprof op simulator --soc-version=Ascend910B --output=./out ./bin` | 真机看 `aic_mte2_ratio` / `vec_ratio` / `cube_ratio` 定性瓶颈；仿真产 `Visualize_data.bin`（源码热点）与 `trace.json`（流水空泡） |

## 五、动手复盘顺序

1. 完成 **4 道自测题**：验算 SIMT VF 边界、0 级步长、`MIX_AIC_1_2` 核数与四步排障闭环；
2. 完成 **2 道 Code Review**：拿下「0 级 `mask`/步长越界」与「纯 Vector 误配 Mix + 未初始化 `TBuf`」；
3. 按 `research/2026-12-cann-community-guide-notes.md` 映射表衔接 `70–75` 与 `50–56`。
