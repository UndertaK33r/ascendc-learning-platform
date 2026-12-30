# 05｜多类型转换、行归约 ReduceMax 与 V_S/S_V 跨流水同步

前四课处理的是逐元素运算，输出元素彼此独立且输入输出类型一致。从本课开始进入二维行处理与归约算子。以量化推理中的 `PerTokenDequant` 为例，对输入矩阵 `acc[M, N]`（`int32_t`）、行缩放 `xScale[M]`（`float`）和列缩放 `wScale[N]`（`float`），每行 `r` 需要同时算出两个输出：

```text
f[r, c]   = float(acc[r, c]) * wScale[c] * xScale[r]
rowMax[r] = max_{0 <= c < N} f[r, c]
y[r, c]   = half_rint(f[r, c])
```

本课新增四个关键机制：按行切分多核与常驻列向量 `wScale`、不同精度间的 `Cast`（含 `CAST_NONE` 和 `CAST_RINT`）、带 `workLocal` 的官方 5 参数 `ReduceMax`，以及 `Vector` 与 `Scalar` 之间的显式事件同步 `HardEvent::V_S` / `S_V`。

## 一、输入复用特征与按行切分

`wScale[N]` 在所有行之间共享。如果每处理一行都从 GM 重新搬入 `wScale`，会造成 `M` 倍重复读流量。因此在 `Process()` 循环开始前只搬入一次 `wScale`，并保持其在 UB 中常驻直到循环结束再 `FreeTensor`。

多核切分按行维度 `M` 均匀分配（本课测试中 `N` 均为 16 的倍数且 `<= 128`，因此每行字节数均为 32B 的倍数）：

```cpp
uint32_t baseRows = M / blkNum;
uint32_t remRows  = M % blkNum;
rowStart_ = blkIdx * baseRows + (blkIdx < remRows ? blkIdx : remRows);
myRows_   = baseRows + (blkIdx < remRows ? 1u : 0u);
if (myRows_ == 0 || N_ == 0) return;
```

各核单行所需的 UB 缓冲容量（以 `N = 128` 为例）：

| 缓冲对象 | 类型 | 大小 |
| :--- | :--- | :--- |
| `inAccQue_` | `TQue<VECIN, 1>` | `128 × 4 B = 512 B` |
| `inWScaleQue_` | `TQue<VECIN, 1>` | `128 × 4 B = 512 B` |
| `outYQue_` | `TQue<VECOUT, 1>` | `128 × 2 B = 256 B` |
| `fBuf_` | `TBuf<VECCALC>` | `128 × 4 B = 512 B` |
| `redDstBuf_` | `TBuf<VECCALC>` | `32 B`（标量归约结果需 32B 对齐） |
| `workBuf_` | `TBuf<VECCALC>` | `N × 4 B + 256 B`（归约内部暂存） |

总占用不足 3 KiB，远低于 192 KiB。

## 二、官方 CANN 8.5.0 新增 API 详解

### 1. 类型转换 `AscendC::Cast`

```cpp
// int32 -> float（精确/默认舍入）
AscendC::Cast(fLocal, accLocal, AscendC::RoundMode::CAST_NONE, N_);

// float -> half（就近偶数舍入 round-half-to-even）
AscendC::Cast(yLocal, fLocal, AscendC::RoundMode::CAST_RINT, N_);
```

第三参数 `RoundMode` 必须显式指定。在量化与反量化场景中，最终输出 `float -> half` 通常要求 `RoundMode::CAST_RINT`（中点向偶数舍入，减少累积偏置）。

### 2. 行级最大值归约 `AscendC::ReduceMax`

官方 Level-2 5 参数原型：

```cpp
AscendC::ReduceMax(redLocal, fLocal, workLocal, static_cast<int32_t>(N_), false);
```

参数说明：

- `redLocal`：输出张量，至少预留 32 字节；归约最大值写入 `redLocal[0]`。
- `fLocal`：待归约输入向量。
- `workLocal`：与 `fLocal` 同类型的临时工作缓冲（分配 `N_ * sizeof(float) + 256` 足够覆盖本课尺寸）。
- `count`：类型为 `int32_t`，表示参与归约的有效元素数。
- `calIndex`：`bool`，传 `false` 表示只计算最大值、不输出索引位置。

### 3. `HardEvent::V_S` 与 `HardEvent::S_V` 跨流水同步

`PipeBarrier<PIPE_V>()` 只对 `Vector` 单元内部的指令排序，**不会阻止 Scalar 核提前读取 UB**。在调用 `redLocal.GetValue(0)` 把归约结果读进标量寄存器之前，必须显式等待 `Vector` 写完：

```cpp
AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
float rmVal = redLocal.GetValue(0);
rowMaxGm_.SetValue(r, rmVal);
AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
```

后面的 `S_V` 配对确保下一轮 `Vector` 覆盖 `redLocal` 之前，Scalar 已经读完上一轮结果，避免 WAR 冒险。

### 4. 标量读写 `GlobalTensor`

对于每行仅一个元素的 `xScale[r]` 和 `rowMax[r]`，可以直接使用 `GetValue` 与 `SetValue`：

```cpp
float xs = xScaleGm_.GetValue(r);
rowMaxGm_.SetValue(r, rmVal);
```

因为 `rowMaxGm_` 仅在少量行输出场景下用标量写回，本课允许使用 `SetValue`；若是大规模矩阵输出，仍应通过 `DataCopy` / `DataCopyPad` 经由 `MTE3` 写回。

## 三、单行处理完整顺序

```cpp
for (uint32_t i = 0; i < myRows_; ++i) {
    uint32_t r = rowStart_ + i;
    auto accLocal = inAccQue_.AllocTensor<int32_t>();
    AscendC::DataCopy(accLocal, accGm_[r * N_], N_);
    inAccQue_.EnQue(accLocal);

    accLocal = inAccQue_.DeQue<int32_t>();
    auto yLocal = outYQue_.AllocTensor<half>();
    float xs = xScaleGm_.GetValue(r);

    AscendC::Cast(fLocal, accLocal, AscendC::RoundMode::CAST_NONE, N_);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(fLocal, fLocal, wLocal, N_);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Muls(fLocal, fLocal, xs, N_);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::ReduceMax(redLocal, fLocal, workLocal, static_cast<int32_t>(N_), false);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(yLocal, fLocal, AscendC::RoundMode::CAST_RINT, N_);

    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    rowMaxGm_.SetValue(r, redLocal.GetValue(0));
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);

    outYQue_.EnQue(yLocal);
    inAccQue_.FreeTensor(accLocal);

    yLocal = outYQue_.DeQue<half>();
    AscendC::DataCopy(yGm_[r * N_], yLocal, N_);
    outYQue_.FreeTensor(yLocal);
}
```

## 四、课后练习指南

本课练习文件为 `exercise/kernel.cpp`，评测覆盖三组 CPU 孪生用例（`M=4, N=64, cores=2`、`M=8, N=32, cores=1`、`M=2, N=16, cores=4` 含空核）和一组 `camodel` 仿真（`M=4, N=64, cores=2`）。请按顺序完成：

- `TODO 1`：按行均匀切分 `[0, M)`，处理 `myRows_ == 0` 空核。
- `TODO 2`：绑定五个 `GlobalTensor`（注意 `accGm_`、`yGm_` 长度是 `M_ * N_`），并初始化队列及 `fBuf_`、`redDstBuf_`（至少 32B）、`workBuf_`（`N_ * sizeof(float) + 256`）。
- `TODO 3`：在循环前搬入一次 `wScale[0..N)`；逐行执行 `Cast(CAST_NONE)` → `Mul(wLocal)` → `Muls(xs)` → `ReduceMax` → `Cast(CAST_RINT)`，并在 `redLocal.GetValue(0)` 前后插入 `V_S` / `S_V` 同步；循环结束后调用 `inWScaleQue_.FreeTensor(wLocal)`。

常见错误：一是忘记给 `ReduceMax` 传 `static_cast<int32_t>(N_)` 与 `workLocal`；二是漏插 `V_S` 导致 `rowMax` 读到旧值或随机初值；三是误将 `wLocal` 的 `FreeTensor` 放进循环内部，导致第 2 行起访问已释放缓冲。
