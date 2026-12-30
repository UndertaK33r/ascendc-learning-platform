# 06｜矩阵乘分形格式与高阶 Matmul API

在前面几节中，全部计算都在 Vector 单元完成。真正决定大模型算力上限的矩阵乘运算由达芬奇架构中的 Cube 单元承接。想要高效驱动 Cube，必须先弄懂分形存储格式为什么存在，再掌握 `MatmulImpl` 高阶接口的调用约定与真实硬件容量边界。

## 一、Cube 最小计算块与三类分形格式

Cube 单元不按逐元素方式读取数据，而是以固定尺寸的矩阵分片为最小并行计算单位。以 `half` 为例，单次读取 `32B` 沿内维恰好容纳 `16` 个元素，因此最小计算块为 `M0 = 16, K0 = 16, N0 = 16`；若输入为 `int8`，单个元素占 `1B`，则 `K0 = 32B / 1B = 32`，最小计算块为 `16×32×16`。如果矩阵仍保持传统的行优先 `ND` 排布，硬件每次取一个 `16×16` 小块就需要跨行跳跃访存，带宽利用率会大幅下降。

![矩阵乘分形排布总览（ZZ / ZN / NZ）](/media/official/nz_format.png)

![FRACTAL_NZ 分形排布示意](/media/official/FRACTAL_NZ.png)

![FRACTAL_ZZ 分形排布示意](/media/official/FRACTAL_ZZ.png)

![FRACTAL_ZN 分形排布示意](/media/official/FRACTAL_ZN.png)

因此，使用基础 `Mmad` 指令时要求三个位置各自满足对应的分形格式。首先是 `FRACTAL_NZ`，常用于 `L1` 与 `L0C` 中的矩阵存储：把 `(M, N)` 按 `(M0, N0)` 切分为 `M1 × N1` 个分形，分形之间按列优先即 N 字形排列，而每个分形内部按行优先即 Z 字形排列，维序变换写作：

$$(M, N) \xrightarrow{\text{pad, reshape}} (M_1, M_0, N_1, N_0) \xrightarrow{\text{transpose}} (N_1, M_1, M_0, N_0)$$

其次是位于 `L0A` 的 `FRACTAL_ZZ`，左矩阵 A 的分形之间与分形内部均按行优先排列，维序为 `(M1, K1, M0, K0)`，以便 Cube 沿 M 与 K 方向连续取数。最后是位于 `L0B` 的 `FRACTAL_ZN`，右矩阵 B 的分形沿 K 方向优先排列、分形内部按列优先即转置后的 Z 字形存放，维序为 `(K1, N1, N0, K0)`。高阶 API `matmul::MatmulImpl` 在内部封装了 `ND` 到 `NZ`、`ZZ`、`ZN` 的随路转换，使初学者不必一开始就手写复杂的 `Nd2NzParams` 与 `LoadData2DParams`。

![Matmul 矩阵乘与偏置计算示意](/media/official/matmul_matrix_multiplication_diagram.png)

## 二、Ascend 910B1 Cube 存储容量红线

在 Ascend 910B1 硬件上，Cube 侧片上存储容量严格限定为 `L1 = 512 KiB`、`L0A = 64 KiB`、`L0B = 64 KiB`、`L0C = 128 KiB`。规划 `TCubeTiling` 中的 `baseM`、`baseN`、`baseK` 时，务必校验单块结果矩阵 `baseM × baseN × sizeof(accum)` 不能超出 `128 KiB` 的 `L0C` 上限。例如当累加类型为 `FP32` 或 `INT32` 且每元素占 `4B` 时，`128 KiB` 最多只能容纳 `32768` 个累加元素，双缓冲模式下单块则不能超过 `16384` 个累加元素。

## 三、纯 Cube 核函数的编译宏与 MatmulImpl 调用骨架

编写纯 AIC 核函数时，需要在包含 `lib/matmul_intf.h` 之前定义 `#define ASCENDC_CUBE_ONLY`，并在核函数签名上显式标注 `__global__ __cube__`。同时，高阶 `MatmulImpl` 内部可能使用系统 `workspace`，因此主机侧必须分配一段设备显存并通过参数传入。

```cpp
#define ASCENDC_CUBE_ONLY
#include "lib/matmul_intf.h"

__global__ __cube__ void matmul_int8_custom(
    GM_ADDR a, GM_ADDR b, GM_ADDR bias, GM_ADDR c, GM_ADDR workspace,
    AscendC::tiling::TCubeTiling tiling)
{
    AscendC::TPipe pipe;
    AscendC::GlobalTensor<int8_t> aGm, bGm;
    AscendC::GlobalTensor<int32_t> biasGm, cGm;
    aGm.SetGlobalBuffer((__gm__ int8_t*)a, tiling.M * tiling.Ka);
    bGm.SetGlobalBuffer((__gm__ int8_t*)b, tiling.Kb * tiling.N);
    biasGm.SetGlobalBuffer((__gm__ int32_t*)bias, tiling.N);
    cGm.SetGlobalBuffer((__gm__ int32_t*)c, tiling.M * tiling.N);

    using AType = matmul::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, int8_t>;
    using BType = matmul::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, int8_t>;
    using CType = matmul::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, int32_t>;
    using BiasType = matmul::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, int32_t>;
    matmul::MatmulImpl<AType, BType, CType, BiasType> mm;
    mm.SetSubBlockIdx(0);
    mm.Init(&tiling, &pipe);
    mm.SetTensorA(aGm);
    mm.SetTensorB(bGm);
    mm.SetBias(biasGm);
    mm.IterateAll(cGm);
    mm.End();
}
```

主机侧构造 `AscendC::tiling::TCubeTiling` 时需要填写 `usedCoreNum`、矩阵尺寸 `M / N / Ka / Kb`、单核块尺寸 `singleCoreM / singleCoreN / singleCoreK`、基本计算块 `baseM / baseN / baseK`、以及 `shareL1Size = 512 * 1024`、`shareL0CSize = 128 * 1024`、`isBias = 1` 等字段。提交运行后，在仿真结果中可以直接观测到 `MOV_OUT_TO_L1_MULTI_ND2NZ`、`LOAD_L1_TO_DST_3DV2`、`MMAD` 与 `FIX_L0C_TO_DST` 四类真实 Cube 管线指令。

## 四、课后练习指南

本节练习对应官方 `03.04` 课后综合实践：在 `kernel.asc` 中补全 `INT8 × INT8 + INT32 Bias → INT32` 矩阵乘核函数 `matmul_int8_custom`。评测覆盖 `32×32×32` 与 `64×64×64` 两个用例，均采用 `base=(16, 16, 32)` 并执行精确整数逐位校验。
