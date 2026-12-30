# 07｜进入 AIC Cube 矩阵计算：L1/L0/L0C 与 MatmulImpl

前六课全部运行在 AIV（Vector 核）上，数据路径为 `GM ↔ UB ↔ Vector`。从本课开始进入昇腾 910B 的矩阵计算单元 AIC（Cube 核），用于执行 $C = A \times B$。

本课使用官方 CANN 8.5.0 高阶矩阵模板 **`matmul::MatmulImpl`** 实现纯 AIC 的 `FP16 × FP16 → FP32` 矩阵乘。底层自动完成 ND 到分形格式（NZ）转换、L1/L0A/L0B 搬运、`MMAD` 乘加以及 `Fixpipe` 从 L0C 写回 GM。

## 一、达芬奇 Cube 侧存储层级与容量边界

AIC 核拥有独立的片上存储池，与 AIV 的 UB 完全分开：

| 存储池 | 硬件容量（Ascend 910B1） | 数据来源与去向 | 用途 |
| :--- | :--- | :--- | :--- |
| `L1`（`A1`/`B1`） | **512 KiB** | `MTE2` 从 GM 搬入，`MTE1` 搬向 L0 | 矩阵分块复用缓存 |
| `L0A`（`A2`） | **64 KiB** | `MTE1` 从 L1 搬入，Cube 读 | 左矩阵分块（16×16 分形） |
| `L0B`（`B2`） | **64 KiB** | `MTE1` 从 L1 搬入，Cube 读 | 右矩阵分块（16×16 分形） |
| `L0C`（`CO1`） | **128 KiB** | Cube 累加写入，`Fixpipe` 读出 | FP32 / INT32 矩阵乘累加器 |

需要特别留意：**Ascend 910B1 的单 AIC `L0C` 物理容量是 128 KiB（131,072 字节）**，并非 256 KiB。规划 `(baseM, baseN)` 时必须满足 `baseM × baseN × sizeof(acc) <= 131072`。

在 `msprof op simulator` 的真实指令轨迹中，一次 `MatmulImpl` 执行会依次出现在以下流水单元上：

```text
GM(A, B) ──[MTE2: MOV_OUT_TO_L1_MULTI_ND2NZ]──► L1
         ──[MTE1: LOAD_L1_TO_DST_3DV2]────────► L0A / L0B
         ──[CUBE: MMAD]───────────────────────► L0C
         ──[FIX : FIX_L0C_TO_DST]─────────────► GM(C)
```

## 二、纯 AIC 核所需的编译宏与命名空间规则

在 CANN 8.5.0 下编写纯 AIC `MatmulImpl` 核函数，有四条必须遵守的硬性规则：

1. **在 `#include` 之前定义 `#define ASCENDC_CUBE_ONLY`**
   ```cpp
   #define ASCENDC_CUBE_ONLY
   #include "kernel_operator.h"
   #include "lib/matmul_intf.h"
   ```
   这样编译器会按纯 Cube 模式裁剪头文件与符号，避免与 Vector 侧接口冲突。

2. **在核函数入口显式声明核型**
   ```cpp
   KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
   ```

3. **使用全局命名空间 `matmul::`，不要写 `AscendC::matmul::`**
   官方头文件中 `namespace matmul = AscendC;` 定义在全局作用域，写成 `AscendC::matmul::MatmulType` 会报找不到命名空间。

4. **Host 侧包含 `kernel_tiling/kernel_tiling.h`，Device 侧逐字拷贝 `TCubeTiling`**
   `mm.Init(&tiling, &pipe)` 要求传入普通的栈指针 `TCubeTiling *`，不能直接强转 `__gm__ TCubeTiling *` 传入。

## 三、官方 `matmul::MatmulImpl` 完整调用骨架

```cpp
#define ASCENDC_CUBE_ONLY
#include "kernel_operator.h"
#include "lib/matmul_intf.h"

extern "C" __global__ __aicore__ void mm_cube_custom(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR tilingGm)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);

    // 1. 按 uint32_t 逐字拷贝 TCubeTiling 到栈变量
    TCubeTiling tiling;
    const __gm__ uint32_t *s = reinterpret_cast<const __gm__ uint32_t *>(tilingGm);
    uint32_t *d = reinterpret_cast<uint32_t *>(&tiling);
    for (size_t i = 0; i < sizeof(tiling) / sizeof(uint32_t); ++i) {
        d[i] = s[i];
    }

    // 2. 声明输入输出矩阵类型（位置、布局、数据类型）
    using AType = matmul::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, half>;
    using BType = matmul::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, half>;
    using CType = matmul::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, float>;

    // 3. 绑定 GlobalTensor（元素数使用 uint64_t 避免大矩阵乘积溢出）
    AscendC::GlobalTensor<half> aGm, bGm;
    AscendC::GlobalTensor<float> cGm;
    aGm.SetGlobalBuffer((__gm__ half *)a, static_cast<uint64_t>(tiling.M) * tiling.Ka);
    bGm.SetGlobalBuffer((__gm__ half *)b, static_cast<uint64_t>(tiling.Kb) * tiling.N);
    cGm.SetGlobalBuffer((__gm__ float *)c, static_cast<uint64_t>(tiling.M) * tiling.N);

    // 4. 初始化并执行矩阵乘
    AscendC::TPipe pipe;
    matmul::MatmulImpl<AType, BType, CType> mm;
    mm.SetSubBlockIdx(0);
    mm.Init(&tiling, &pipe);
    mm.SetTensorA(aGm);
    mm.SetTensorB(bGm);
    mm.IterateAll(cGm);
    mm.End();
}
```

### 关键 API 参数说明

- `MatmulType<Pos, Format, T>`：描述张量来自哪一级存储（`GM`）、逻辑排布（`CubeFormat::ND` 表示行主序连续二维矩阵）、元素类型（`half` 输入，`float` 累加输出）。
- `mm.SetSubBlockIdx(0)`：纯 AIC 核只有 1 个 Cube 块，固定传 `0`。
- `mm.Init(&tiling, &pipe)`：依据 Host 计算好的 `M / N / Ka / Kb / baseM / baseN / baseK / depthA1 / depthB1 / step*` 配置内部流水与片上缓冲。
- `mm.IterateAll(cGm)`：自动完成分块迭代、分 `K` 累加以及通过 `Fixpipe` 将结果写回 `cGm`。
- `mm.End()`：释放内部资源并完成同步收尾，必须显式调用。

## 四、Host 侧 `TCubeTiling` 关键字段

本课评测 Host 已按以下方式构造 `TCubeTiling`（以 `32×32×32`、`base=16` 为例）：

- `usedCoreNum = 1`
- `M = 32, N = 32, Ka = 32, Kb = 32`
- `singleCoreM = 32, singleCoreN = 32, singleCoreK = 32`
- `baseM = 16, baseN = 16, baseK = 16`（16×16 对齐 FP16 分形基本块）
- `depthA1 = 1, depthB1 = 1, stepM = 1, stepN = 1, stepKa = 1, stepKb = 1`
- `batchM = 1, batchN = 1, singleBatchM = 1, singleBatchN = 1`

注意在官方 `tikicpulib` CPU 孪生模式下，启动纯 AIC 核前 Host 必须调用 `AscendC::SetKernelMode(KernelMode::AIC_MODE);`，而非 `AIV_MODE`。

## 五、课后练习指南

本课练习文件为 `exercise/kernel.cpp`，评测覆盖两组 CPU 孪生用例（`16×16×16` 单块矩阵乘、`32×32×32 base=16` 分块累加）和一组 `camodel` 仿真（`32×32×32`），通过后会看到真实的 `cube` 与 `fixpipe` 周期数。请按顺序补全：

- `TODO 1`：逐 `uint32_t` 拷贝 `tilingGm` 到栈变量 `TCubeTiling tiling`。
- `TODO 2`：定义 `AType`、`BType`、`CType`（使用全局 `matmul::MatmulType`）。
- `TODO 3`：绑定 `aGm`、`bGm`、`cGm`。
- `TODO 4`：实例化 `TPipe` 与 `matmul::MatmulImpl<AType, BType, CType>`，依次调用 `SetSubBlockIdx(0)`、`Init`、`SetTensorA`、`SetTensorB`、`IterateAll`、`End`。

常见错误：一是误删 `#define ASCENDC_CUBE_ONLY` 或 `KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY)`；二是将 `matmul::MatmulType` 错写成 `AscendC::matmul::MatmulType`；三是直接把 `reinterpret_cast<__gm__ TCubeTiling *>(tilingGm)` 传给 `mm.Init`。
