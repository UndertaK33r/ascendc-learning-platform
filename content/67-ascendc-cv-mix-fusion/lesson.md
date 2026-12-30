# 07｜真 CV 混合核融合：高阶 API 与基础 API 双路径

在实际模型中，矩阵乘之后往往紧跟偏置加法、反量化缩放或 `LeakyReLU`、`SiLU` 等激活函数。如果拆成两个独立算子串行执行，所有矩阵分块必须先由 Cube 算完并写回 Global Memory，再重新启动 Vector 算子从 Global Memory 读回计算，期间不仅多出一次完整的外部显存往返和内核启动开销，Cube 与 Vector 硬件也会交替闲置。通过 `__global__ __mix__(1, 2)` 编写单个 CV 融合核函数，可以让 Cube 完成分块后立即经由跨核信号通知对应的 Vector 核接力处理，实现核间流水重叠。

## 一、分离架构下的 `1:2` 核间配比与分工

Ascend 910B 采用 Cube 与 Vector 分离架构，每个逻辑 Task Group 包含 `1` 个 Cube 核与 `2` 个 Vector 核，因此核函数声明使用 `__mix__(1, 2)`。同一份核函数代码通过编译期分支 `if ASCEND_IS_AIC` 与 `if ASCEND_IS_AIV` 区分两侧逻辑：

![融合前串行执行时序](/media/official/serial_timeline_before_fusion.png)

![融合后 Cube 与 Vector 流水重叠时序](/media/official/pipeline_timeline_after_fusion.png)

![基础 API CV 融合算子数据流与跨核同步](/media/official/cv_basic_api_dataflow.png)

当主机侧以 `numBlocks = M / singleCoreM` 启动时，AIC 侧的 `AscendC::GetBlockIdx()` 取值为 `0 .. numBlocks-1`；AIV 侧则是它的两倍，因此每个 AIV 核通过 `GetBlockIdx() / 2` 找到自己配对的那个 AIC 核的输出块，再通过 `GetBlockIdx() % 2` 判断自己负责上半块 `baseM / 2` 行还是下半块 `baseM / 2` 行。这种 `1:2` 协同映射正是阅读工业级融合算子和竞赛决赛源码时的必备基础。

## 二、基础 API 融合全链路拆解

官方 `cann-learning-hub` 第 `04.03` 课给出了高阶 `Matmul` API 与基础 API 两套实现。本课重点剖析基础 API 版本，因为它不依赖任何隐藏封装，完整暴露了达芬奇 Cube 到 Vector 的每一条硬件指令和事件号：

首先在 AIC 侧，使用 `LocalMemAllocator` 依次分配 `L1` 中的 `a1Local/b1Local`、`L0A/L0B` 中的 `a2Local/b2Local` 以及 `L0C` 中的 `cLocal`。接着调用带 `Nd2NzParams` 的 `DataCopy` 把 `GM` 上的 `ND` 矩阵搬运并转换为 `NZ` 布局存入 `L1`，插入 `HardEvent::MTE2_MTE1` 同步。随后通过循环调用 `LoadData`（`LoadData2DParams`），将 `L1` 分形搬入 `L0A` 与 `L0B` 并插入 `HardEvent::MTE1_M` 同步。此时数据就绪，调用 `AscendC::Mmad(cLocal, a2Local, b2Local, MmadParams{baseM, baseN, baseK, 0, false, true})` 执行矩阵乘累加，再用 `HardEvent::M_FIX` 等待计算完成。最后调用 `AscendC::Fixpipe`（`FixpipeParamsV220`）将 `L0C` 的 `NZ` 结果随路转回 `ND` 并写回 GM，并立即通过 `AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(0)` 唤醒对应的两个 AIV 核。

```cpp
AscendC::Fixpipe(
    cGM, cLocal,
    AscendC::FixpipeParamsV220{baseN, baseM, baseM, N, false,
                               QuantMode_t::NoQuant, 0, 1, 0, 0, 0});
AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(0);
```

其次在 AIV 侧，两个 Vector 核在进入计算前先调用 `AscendC::CrossCoreWaitFlag<0x2>(0)` 等待同组 AIC 核的 `Fixpipe` 写回结束。随后各自依据 `GetBlockIdx() % 2 * (baseM / 2 * N)` 计算半块偏移，使用 `DataCopyPad` 搬入 `baseM / 2` 行矩阵结果与长度 `baseN` 的 `bias`；插入 `HardEvent::MTE2_V` 后逐行执行 `AscendC::Add` 加偏置、插入 `PipeBarrier<PIPE_V>()` 后调用 `AscendC::LeakyRelu(vecLocal, vecLocal, 0.001f, tileLen)`；最后经由 `HardEvent::V_MTE3` 同步并用 3 参数 `DataCopyPad` 把激活后的半块写回 GM 原位置。

> 注意：完整的官方基础 API 模板已预置在实验室「`官方教程 00d · 真 __mix__(1,2) CV 融合`」中，可直接切换查看真实 `camodel` 流水。

## 三、课后练习指南

本节练习提供 `M=256, K=128, N=128, singleCoreM=128` 的真 `__mix__(1, 2)` 融合骨架，启动 `numBlocks=2` 共 `2 AIC + 4 AIV`。AIC 侧的 `ND→NZ` 与 `LoadData` 已经写好，需要补全核心的三步接力：AIC 侧的 `Mmad`、`Fixpipe` 与 `CrossCoreSetFlag`；以及 AIV 侧的 `CrossCoreWaitFlag`、加 `bias` 与 `LeakyRelu` 后处理写回。评测输出全量包含正数、负数与零值，确保 `1:2` 配对无遗漏且数值误差不超过 `1e-3`。
