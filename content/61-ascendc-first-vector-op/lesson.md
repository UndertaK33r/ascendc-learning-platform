# 01｜第一个 Ascend C 算子：AddCustom 与三级流水

第一次阅读 Ascend C 算子代码时，通常会看到大量关于 `GM`、`UB`、`TPipe`、`TQue` 和 `DataCopy` 的语句。在 CPU 上编写向量加法 `z[i] = x[i] + y[i]` 只需几行循环，因为硬件已经自动管理了多级缓存。而在昇腾 910B 上，为了更可控地利用片上带宽与计算单元，Ascend C 把数据何时搬入片上、存放在哪块缓冲以及何时写回外部内存的控制权直接交给了开发者。

## 1. 用厨房流水线建立存储与分工直觉

可以把昇腾 910B 的执行模型类比成一座中央厨房。Host 端 CPU 相当于店长，只负责分配任务并调用 `LaunchVector` 启动核函数，自己不直接计算；每个 AI Core 是独立工作的灶台，多个核执行同一份代码，各自通过 `GetBlockIdx()` 获取编号并通过 `GetBlockNum()` 获取总核数。

在存储与计算上，外部显存 GM，即 HBM，相当于容量达到数十 GiB 但访问较慢的大冷库，输入输出张量初始都存放在这里。每核独享的统一缓冲区 UB 容量只有 192 KiB，即 196,608 B，相当于厨师手边的案板。Vector 计算单元只能处理 UB 上的数据，无法直接对 GM 中的张量做运算；MTE2 搬运单元负责把数据从 GM 搬入 UB，MTE3 负责把结果从 UB 写回 GM。因此，绝大多数向量算子都遵循 CopyIn、Compute、CopyOut 三段式节拍。

![昇腾 910B 达芬奇分离架构：Host CPU、GM/L2 与 1 AIC : 2 AIV 片上存储全图](/media/diagrams/01-davinci-910b-arch.svg)

```text
  Host (CPU) ── LaunchVector(blocks) ──► AI Core #0 .. #(blocks-1)
                                                  │
        ┌─────────── 全局显存 GM (HBM, 几十 GiB) ───────────┐
        │  xG[offset..]     yG[offset..]      zG[offset..]  │
        └──────┬─────────────────┬──────────────────▲───────┘
               │ MTE2: DataCopy  │ (32B 对齐)       │ MTE3: DataCopy
               ▼                 ▼                  │
        ┌───────────────────────────────────────────────────┐
        │             片上缓存 UB (每核 192 KiB)             │
        │  [inQueueX:VECIN] [inQueueY:VECIN] [outQueueZ]    │
        │         └───────► Vector: Add() ──────▲           │
        └───────────────────────────────────────────────────┘
```

## 2. 需要先认识的对象与对齐规则

入门阶段最常接触的是五个基础概念。首先是 `GlobalTensor<T>`，它用于描述 GM 上的张量区间，通过 `SetGlobalBuffer(ptr, len)` 绑定地址，并用 `xG[off]` 切出子视图。其次是 `LocalTensor<T>`，表示 UB 上的局部切片，既可以传给向量指令，也可以在调试或小规模场景下通过 `.GetValue(i)` 与 `.SetValue(i, v)` 读写单个元素。

然后是负责片上内存分配的 `TPipe`，所有队列和缓冲都通过 `pipe.InitBuffer` 统一规划，避免人工计算偏移造成重叠。再往上是带自动同步能力的队列 `TQue<QuePosition, Depth>`，其中 `VECIN` 连接 MTE2 与 Vector，`VECOUT` 连接 Vector 与 MTE3。使用队列时必须严格配对 `AllocTensor`、`EnQue`、`DeQue` 和 `FreeTensor` 四个步骤，如果漏掉 `FreeTensor`，后续申请就会一直等待可用槽位。

最后需要注意硬件对齐规则。`DataCopy` 要求搬运字节数 `count * sizeof(T)` 必须是 32 字节的倍数。换算为元素个数后，`int8_t` 应为 32 的倍数，`half` 应为 16 的倍数，`float` 应为 8 的倍数。非对齐尾块的处理方式会在第 02 课通过 `DataCopyPad` 展开。

![AddCustom 三级流水全生命周期：CopyIn → Compute → CopyOut 与 TQue 四步流程](/media/diagrams/03-addcustom-3stage-pipeline.svg)

## 3. UB 容量核算与多核对齐切分

假设单核每次搬运 `tileLength = 256` 个 `float`，且队列深度为 1。此时 `inQueueX`、`inQueueY` 与 `outQueueZ` 三块缓冲总共占用 `3 × 256 × 4 B = 3 KiB`，远低于 192 KiB 上限。即使总张量达到 65,536 个元素，只要分块循环处理，片上占用依然可控。

进行多核切分时，可以先将 `float` 总长度折算成 32B 块，每块 8 个元素，再均匀分配给各核。这样可以保证每个核的起始偏移 `blockOffset` 和长度 `blockLength` 都是 8 的倍数：

```cpp
uint32_t totalBlocks32 = totalLength / 8u;
uint32_t baseBlocks    = totalBlocks32 / bnum, rem = totalBlocks32 % bnum;
uint32_t myBlocks      = baseBlocks + (bid < rem ? 1u : 0u);
uint32_t startBlock    = bid * baseBlocks + (bid < rem ? bid : rem);
uint32_t blockOffset   = startBlock * 8u, blockLength = myBlocks * 8u;
```

例如 `totalLength = 512` 对应 64 个 32B 块，分给 3 个核时，各核分别分得 176、168 和 168 个 `float`，起始偏移 0、176 和 344 均满足 32B 对齐。若某核分到的 `blockLength` 为 0，应当直接返回跳过后续计算。

## 4. 三级流水核心代码结构

在真实 NPU 上核函数方法需要加上 `__aicore__ inline` 修饰符，在本平台的 910B 仿真沙盒中直接以标准 C++17 编译运行。核心三步如下：

```cpp
void CopyIn(uint32_t off, uint32_t len) {
    auto xL = inQueueX_.AllocTensor<float>(), yL = inQueueY_.AllocTensor<float>();
    DataCopy(xL, xG_[off], len);
    DataCopy(yL, yG_[off], len);
    inQueueX_.EnQue(xL);
    inQueueY_.EnQue(yL);
}
void Compute(uint32_t len) {
    auto xL = inQueueX_.DeQue<float>(), yL = inQueueY_.DeQue<float>();
    auto zL = outQueueZ_.AllocTensor<float>();
    Add(zL, xL, yL, len);
    outQueueZ_.EnQue(zL);
    inQueueX_.FreeTensor(xL);
    inQueueY_.FreeTensor(yL);
}
void CopyOut(uint32_t off, uint32_t len) {
    auto zL = outQueueZ_.DeQue<float>();
    DataCopy(zG_[off], zL, len);
    outQueueZ_.FreeTensor(zL);
}
```

## 5. 与工程代码的对应关系及本课练习

生产环境中的向量核函数骨架与上面的模板基本一致：进入核函数后获取 `GetBlockIdx()`，用 `TPipe` 申请片上空间，用 `GlobalTensor` 绑定外部指针，再分块循环完成搬入、计算与搬出。

本课练习共 7 条测试。请在 `kernel.cpp` 中补全 `KernelAddCustom`，保持 `Init(float* xGm, float* yGm, float* zGm, uint32_t totalLength, uint32_t tileLength)` 与 `Process()` 签名不变；按 8 个元素即 32B 为粒度切分多核并跳过 `blockLength == 0` 的空核；使用 `TQue<VECIN/VECOUT, 1>` 与 `DataCopy` 分 tile 完成 `z = x + y`，确保 `N = 65536` 时 UB 远低于 192 KiB 且不越界写前后哨兵。
