# 06｜两趟 UB 归约与缓冲复用：Safe Softmax 原理与 RMSNorm

第 05 课完成了单趟行归约 `ReduceMax` 并输出了标量最大值。本课处理一类更典型的归一化算子：输出元素需要依赖**整行归约后的统计量**再做第二次逐元素缩放（即两趟 UB 计算）。

以现代大模型常用的 `RMSNorm` 为例，对输入 `x[M, D]`（`float`）和缩放权重 `gamma[D]`（`float`），每行 `r` 的计算为：

$$\text{rms}(x_r) = \sqrt{\frac{1}{D}\sum_{c=0}^{D-1} x_{r,c}^2 + \varepsilon}, \qquad y_{r,c} = \text{half\_rint}\!\left(\frac{x_{r,c}}{\text{rms}(x_r)} \cdot \gamma_c\right)$$

本课新增 `ReduceSum`、`Sqrt`、单行临时缓冲的原地复用，以及 `bisheng` 编译器的一个常见类型转换限制（禁止在 `__aicore__` 内直接 `static_cast<float>(uint32_t)`）。

## 一、为什么中间归约必须保持 FP32

同样属于归一化算子，`Safe Softmax` 和 `RMSNorm` 都要求中间计算在 FP32 中完成：

- **Safe Softmax**：`half`（FP16）最大有限值为 `65504`，而 $e^{11.09} \approx 65512$ 直接上溢为 `+Inf`。因此先计算整行最大值 $m = \max_c x_c$，再计算 $e^{x_c - m} / \sum_k e^{x_k - m}$，确保所有指数输入非正、分母至少为 `1`。
- **RMSNorm**：若某元素值为 `300.0`，在 FP16 下 `300^2 = 90000 > 65504` 会直接溢出为 `+Inf`。在 FP32 下平方与求和都不会溢出，最终写回输出时再用 `Cast(..., CAST_RINT, D_)` 转为 `half`。

此外，全零输入行满足 `sum(x^2) = 0`，依靠 `+ eps` 保证分母 `sqrt(eps) > 0`，不会出现除零 `NaN`。

## 二、缓冲原地复用与 UB 账本

对于 `RMSNorm`，第一趟（求平方和）算出的 `x^2` 在 `ReduceSum` 结束后不再需要；第二趟（乘 `invRms` 和 `gamma`）可以直接复用同一块 `sqBuf_` 存放中间结果，无需为 `xSq`、`norm`、`scaled` 分别申请三块缓冲。

以本课上限 `D = 256` 为例，单核缓冲账本如下：

| 成员 | 类型 | 大小 |
| :--- | :--- | :--- |
| `inXQue_` | `TQue<VECIN, 1>` | `256 × 4 B = 1,024 B` |
| `inGammaQue_` | `TQue<VECIN, 1>` | `256 × 4 B = 1,024 B` |
| `outYQue_` | `TQue<VECOUT, 1>` | `256 × 2 B = 512 B` |
| `sqBuf_`（两趟复用） | `TBuf<VECCALC>` | `256 × 4 B = 1,024 B` |
| `redDstBuf_` | `TBuf<VECCALC>` | `32 B`（至少 8 个 `float`） |
| `workBuf_` | `TBuf<VECCALC>` | `256 × 4 B + 256 B = 1,280 B` |
| 合计 | — | `4,896 B`（约 `4.8 KiB`，远低于 `192 KiB`） |

`gamma[D]` 在所有行之间共享，因此在行循环开始前搬入一次并常驻 UB，循环结束后再调用 `inGammaQue_.FreeTensor(gLocal)`。

## 三、官方 CANN 8.5.0 API 与 `bisheng` 注意事项

### 1. `AscendC::ReduceSum` 与 `AscendC::Sqrt`

官方 Level-2 `ReduceSum` 原型（4 参数，无 `calIndex`）：

```cpp
AscendC::ReduceSum(redLocal, sqLocal, workLocal, static_cast<int32_t>(D_));
```

对单个归约标量 `redLocal[0]` 做向量化后处理时，操作长度传 `8`（对应 32B，避免单元素非对齐）：

```cpp
AscendC::Muls(redLocal, redLocal, invD_, 8);
AscendC::PipeBarrier<PIPE_V>();
AscendC::Adds(redLocal, redLocal, eps_, 8);
AscendC::PipeBarrier<PIPE_V>();
AscendC::Sqrt(redLocal, redLocal, 8);
```

### 2. `bisheng` 禁止设备侧 `uint32_t -> float`

在 `Ascend910B1` 的 `bisheng` 编译器中，直接在 `__aicore__` 函数里写 `static_cast<float>(D_)`（`D_` 为 `uint32_t`）会报编译错误。本课采取的标准工程做法是在 Host 侧预先算好 `float invD = 1.0f / float(D)` 放进 Tiling 结构体下发：

```cpp
struct RmsNormCustomTiling {
    uint32_t M;
    uint32_t D;
    float invD;
    float eps;
};
```

注意结构体名称使用 `RmsNormCustomTiling`，避免与 CANN 8.5.0 系统头文件 `adv_api/kernel_tiling.h` 内置的 `AscendC::tiling::RmsNormTiling` 重名。

### 3. 标量读取 `rms` 前后的 `V_S` / `S_V` 同步

```cpp
AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
float invRms = 1.0f / redLocal.GetValue(0);
AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
```

### 4. Pass 2 计算（原地复用 `sqLocal`）

```cpp
AscendC::Muls(sqLocal, xLocal, invRms, D_);
AscendC::PipeBarrier<PIPE_V>();
AscendC::Mul(sqLocal, sqLocal, gLocal, D_);
AscendC::PipeBarrier<PIPE_V>();
AscendC::Cast(yLocal, sqLocal, AscendC::RoundMode::CAST_RINT, D_);
```

注意第二步 `Mul` 的两个输入分别是刚算完的 `sqLocal` 和常驻的 `gLocal`，因此前一步 `Muls` 之后必须插入 `PipeBarrier<PIPE_V>()`。

## 四、课后练习指南

本课练习文件为 `exercise/kernel.cpp`，评测包含三组 CPU 孪生用例（`M=4, D=64, cores=2`、`M=2, D=128, cores=1`、`M=2, D=32, cores=4` 含空核）和一组 `camodel` 仿真（`M=4, D=64, cores=2`）。`D` 均为 16 的倍数且 `<= 256`。请按顺序完成：

- `TODO 1`：按行均匀切分 `[0, M)`，处理 `myRows_ == 0` 空核。
- `TODO 2`：绑定 `xGm_`、`gammaGm_`、`yGm_`，初始化三个队列以及 `sqBuf_`、`redDstBuf_`（`32` 字节）、`workBuf_`（`D_ * sizeof(float) + 256`）。
- `TODO 3`：循环前搬入常驻 `gamma[D]`；每行执行 Pass 1（`Mul` → `ReduceSum` → `Muls(invD_)` → `Adds(eps_)` → `Sqrt` → `V_S` → 计算 `invRms` → `S_V`）与 Pass 2（`Muls(invRms)` → `Mul(gLocal)` → `Cast(CAST_RINT)`），写回 `yGm_[r * D_]`；循环后释放 `gLocal`。

常见错误：一是误把 `redDstBuf_` 的 `Muls`/`Adds`/`Sqrt` 长度写成 `1`（应传 `8` 满足 32B 向量粒度）；二是尝试在核内自己写 `1.0f / static_cast<float>(D_)` 触发 `bisheng` 编译失败；三是漏插 `V_S` / `S_V` 导致读取到上一行的 `rms`。
