# 01｜最小可运行算子骨架：单核 AddCustom、GM/UB 与 TQue 三级流水

在 Ascend 910B 上，Vector 计算单元不能直接读写全局显存 GM，而是只能操作片上 Unified Buffer（UB，单核容量 192 KiB，即 196,608 字节）。因此，一个最简单的向量加法 `z[i] = x[i] + y[i]` 也必须显式拆成三个阶段：先用 DMA 单元 `MTE2` 将输入从 GM 搬入 UB（`CopyIn`），再由 `Vector` 单元在 UB 内执行加法（`Compute`），最后用 DMA 单元 `MTE3` 将结果从 UB 写回 GM（`CopyOut`）。

本课只处理单核、单块、且长度已经满足 32 字节对齐的 `half` 类型向量加法。多核切分、Tiling 结构体、双缓冲和非对齐尾块留到后续课程逐课引入。

## 一、核心对象与内存位置

本课只需掌握以下五个基础对象，以及它们各自负责的内存层级：

| 对象 | 所属层级 | 作用 |
| :--- | :--- | :--- |
| `GM_ADDR` | 全局内存（GM） | 核函数入口指针类型（实际为 `__gm__ uint8_t*`），接收 Host 侧分配的设备显存地址 |
| `AscendC::GlobalTensor<T>` | 全局内存视图 | 封装 GM 首地址与元素个数，支持用 `xGm_[offset]` 生成带偏移的子视图 |
| `AscendC::LocalTensor<T>` | 片上内存（UB） | 指向 UB 中的一段连续缓冲，供 `DataCopy` 和 `Add` 等指令直接读写 |
| `AscendC::TPipe` | 片上内存管理 | 统一为本核的队列和临时缓冲分配 UB 地址空间，避免不同缓冲区间相互覆盖 |
| `AscendC::TQue<QuePosition, depth>` | 队列与隐式同步 | 在相邻流水线之间传递 `LocalTensor`，自动维护生产/消费同步标志 |

队列位置枚举决定它连接哪两条硬件流水线：

- `AscendC::QuePosition::VECIN`：连接 `MTE2`（生产者，GM → UB）和 `Vector`（消费者）。
- `AscendC::QuePosition::VECOUT`：连接 `Vector`（生产者）和 `MTE3`（消费者，UB → GM）。

每个队列必须严格按照 `AllocTensor` → `EnQue` → `DeQue` → `FreeTensor` 的顺序成对使用。`EnQue` 会通知下游流水线数据已就绪，`DeQue` 会等待上游完成写入，`FreeTensor` 则归还该槽位供后续轮次复用；漏调 `FreeTensor` 会导致队列槽位耗尽。

## 二、32 字节对齐与单核 UB 账本

昇腾 910B 的基础搬运指令 `AscendC::DataCopy` 要求传输字节数及起止地址按 32 字节对齐。换算到不同数据类型，单次对齐粒度如下：

- `int8_t`：32 个元素（`32 × 1 B = 32 B`）
- `half` / `bfloat16_t`：16 个元素（`16 × 2 B = 32 B`）
- `float` / `int32_t`：8 个元素（`8 × 4 B = 32 B`）

本课使用 `half` 类型，队列深度 `depth = 1`，预留上限 `MAX_TILE_LENGTH = 256`。三个队列的 UB 总占用为：

```text
inQueueX_  : 1 × 256 × 2 B = 512 B
inQueueY_  : 1 × 256 × 2 B = 512 B
outQueueZ_ : 1 × 256 × 2 B = 512 B
合计       : 1,536 B（1.5 KiB，远低于 192 KiB）
```

## 三、官方 CANN 8.5.0 接口说明

以下签名与本课编译环境（`tikicpulib::Ascend910B1` 及 `bisheng` + `Ascend910B1 camodel`）完全一致：

1. **核函数入口声明**
   ```cpp
   extern "C" __global__ __aicore__ void add_single_custom(
       GM_ADDR x, GM_ADDR y, GM_ADDR z, uint32_t length)
   ```
   `extern "C"` 防止 C++ 名称修饰，便于 Host 侧通过 `ACLRT_LAUNCH_KERNEL` 或 `ICPU_RUN_KF` 查找符号；`__global__ __aicore__` 标识该函数运行在 AI Core 设备侧。

2. **绑定 GM 地址**
   ```cpp
   xGm_.SetGlobalBuffer((__gm__ half *)x, length_);
   ```
   `__gm__` 是全局地址空间限定符。第一参数为强制转换后的元素指针，第二参数为**元素个数**（不是字节数）。

3. **初始化 UB 队列**
   ```cpp
   pipe_.InitBuffer(inQueueX_, 1, MAX_TILE_LENGTH * sizeof(half));
   ```
   第二参数为缓冲槽数量（本课为 `1`），第三参数为**单槽字节数**（注意必须乘 `sizeof(half)`，传入元素个数会导致容量少一半）。

4. **搬运与计算**
   ```cpp
   AscendC::DataCopy(xLocal, xGm_, length_);        // GM -> UB
   AscendC::Add(zLocal, xLocal, yLocal, length_);   // UB 内逐元素相加：dst = src0 + src1
   AscendC::DataCopy(zGm_, zLocal, length_);        // UB -> GM
   ```
   `DataCopy` 和 `Add` 的第一参数始终是目标张量，最后一个参数 `length_` 均表示**元素个数**。

## 四、三阶段参考实现

```cpp
__aicore__ inline void CopyIn()
{
    AscendC::LocalTensor<half> xLocal = inQueueX_.AllocTensor<half>();
    AscendC::LocalTensor<half> yLocal = inQueueY_.AllocTensor<half>();
    AscendC::DataCopy(xLocal, xGm_, length_);
    AscendC::DataCopy(yLocal, yGm_, length_);
    inQueueX_.EnQue(xLocal);
    inQueueY_.EnQue(yLocal);
}

__aicore__ inline void Compute()
{
    AscendC::LocalTensor<half> xLocal = inQueueX_.DeQue<half>();
    AscendC::LocalTensor<half> yLocal = inQueueY_.DeQue<half>();
    AscendC::LocalTensor<half> zLocal = outQueueZ_.AllocTensor<half>();
    AscendC::Add(zLocal, xLocal, yLocal, length_);
    outQueueZ_.EnQue(zLocal);
    inQueueX_.FreeTensor(xLocal);
    inQueueY_.FreeTensor(yLocal);
}

__aicore__ inline void CopyOut()
{
    AscendC::LocalTensor<half> zLocal = outQueueZ_.DeQue<half>();
    AscendC::DataCopy(zGm_, zLocal, length_);
    outQueueZ_.FreeTensor(zLocal);
}
```

需要注意 `Compute()` 中 `outQueueZ_.EnQue(zLocal)` 之前不要提前释放输入 `xLocal` 和 `yLocal`，否则如果开启多槽缓冲，输入槽位可能在 `Add` 尚未完成前被新数据覆盖。

## 五、课后练习指南

本课练习文件为 `exercise/kernel.cpp`，评测在官方 CANN 8.5.0 容器内同时执行 CPU 孪生对拍（`N=64`、`N=256`，均为 `cores=1`）和 `bisheng` + `camodel` 仿真。请按顺序补全：

- `TODO 1`：将 `x`、`y`、`z` 绑定到 `xGm_`、`yGm_`、`zGm_`，长度均为 `length_`。
- `TODO 2`：调用 `pipe_.InitBuffer` 初始化 `inQueueX_`、`inQueueY_`、`outQueueZ_`，槽数为 `1`，单槽字节数为 `MAX_TILE_LENGTH * sizeof(half)`。
- `TODO 3`：在 `Process()` 中依次调用 `CopyIn()`、`Compute()`、`CopyOut()`。
- `TODO 4–6`：对照第四节实现三阶段函数，确认 `DataCopy` 方向、`Add` 参数顺序以及 `FreeTensor` 配对完整。

常见的两个编译或运行错误：一是忘记给 `GM_ADDR` 加 `(__gm__ half *)` 强转；二是 `InitBuffer` 漏乘 `sizeof(half)`，导致 `DataCopy` 越过已分配的 UB 槽位边界。
