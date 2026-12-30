# 03｜静态 Tensor 自主内存分配与显式同步

使用 `TPipe` 与 `TQue` 可以快速搭建三段流水，但其内部隐藏了缓冲偏移分配和跨流水同步事件。进入高性能定制算子与融合算子领域后，开发者往往需要精确控制每一块片上缓冲位于何处、何时被哪个硬件单元写入以及何时可以安全复用。官方 `cann-learning-hub` 第 `02.04` 课介绍的静态 Tensor 编程模式正是从自动调度迈向显式控制的关键一步。

## 一、InitSocState 与线性分配器 LocalMemAllocator

在静态 Tensor 核函数中，入口处必须先调用 `AscendC::InitSocState()` 初始化全局状态寄存器；退出前必须调用 `AscendC::PipeBarrier<PIPE_ALL>()`，等待所有已经发出的异步搬运和计算指令全部落盘，避免核函数提前结束引发在途写入丢失。

片上内存分配不再借助 `TPipe::InitBuffer`，而是直接按目标物理存储创建对应的线性分配器 `AscendC::LocalMemAllocator`。常见硬件位置包括用于向量计算的 `Hardware::UB`，以及后续矩阵课程会用到的 `Hardware::L1`、`Hardware::L0A`、`Hardware::L0B`、`Hardware::L0C` 与 `Hardware::BIAS`。

```cpp
AscendC::LocalMemAllocator<AscendC::Hardware::UB> ubAllocator;
auto xLocal = ubAllocator.Alloc<float, TILE_LENGTH>();
auto yLocal = ubAllocator.Alloc<float, TILE_LENGTH>();
auto zLocal = ubAllocator.Alloc<float, TILE_LENGTH>();
```

同一核函数生命周期内，同一种物理存储只应当创建一个分配器对象，并且把 `Alloc` 调用放在分块循环之外。分配器仅按调用顺序线性递增切分偏移，不提供释放接口也不自动插入同步，循环内的多轮数据分块通过显式同步安全复用同一组片上缓冲区。以 `TILE_LENGTH = 256`、`float` 类型为例，三个张量各自占据 `1024 B`，总计在 UB 中顺序占据 `3072 B`。

## 二、正向同步与反向同步

脱离 `TQue` 之后，向量核内至少有三条硬件流水并行工作：`MTE2` 负责从 GM 搬入 UB，`V` 即 Vector 负责在 UB 内运算，`MTE3` 负责把结果从 UB 写回 GM。显式同步可以分为同流水依赖与跨流水依赖两类。同流水内部的先后顺序依赖用 `AscendC::PipeBarrier<PIPE_V>()` 保护；跨流水依赖则必须成对调用 `SetFlag<HardEvent>(eventId)` 与 `WaitFlag<HardEvent>(eventId)`。

![静态 Tensor 基本计算流程](/media/official/1_basic_compute_flow.svg)

![跨流水同步与反向同步关系](/media/official/3_pipeline_sync.svg)

![静态 Tensor 完整流水执行时序](/media/official/4_pipeline_flow.svg)

只写正向同步是初学者最容易犯的错误。正向同步确保“数据就绪后才开始消费”：`MTE2` 完成 `DataCopy` 后发出 `MTE2_V`，`V` 在执行算术计算前等待 `MTE2_V`；`V` 完成计算后发出 `V_MTE3`，`MTE3` 在写回 GM 前等待 `V_MTE3`。然而一旦进入多轮循环，第 `i+1` 轮的 `MTE2` 会立刻试图往同一块 `xLocal`、`yLocal` 写入新数据，如果第 `i` 轮的 `V` 尚未读完，就会发生严重的数据覆盖；同理，第 `i+1` 轮的 `V` 如果在第 `i` 轮的 `MTE3` 读完 `zLocal` 之前就把新结果写进去，写回 GM 的就会是错乱的半成品。

因此，多轮复用同一块缓冲区时必须同时补齐两条反向同步。首先是 `V_MTE2`：第 `i` 轮 `V` 读完 `xLocal`、`yLocal` 后，若还有下一轮则发出 `SetFlag<HardEvent::V_MTE2>(EVENT_ID0)`；第 `i+1` 轮在 `i != 0` 时于 `MTE2` 搬入之前调用 `WaitFlag<HardEvent::V_MTE2>(EVENT_ID0)`。其次是 `MTE3_V`：第 `i` 轮 `MTE3` 发出写回后，若还有下一轮则发出 `SetFlag<HardEvent::MTE3_V>(EVENT_ID0)`；第 `i+1` 轮在 `i != 0` 时于 `V` 写入 `zLocal` 之前调用 `WaitFlag<HardEvent::MTE3_V>(EVENT_ID0)`。需要格外留意的是，只有当 `i + 1 < loopCount` 时才发出反向 `SetFlag`，保证整个循环内每一次 `SetFlag` 与 `WaitFlag` 严格一一配对，避免尾部多出悬空信号或少发信号引发死锁。

## 三、官方静态 Tensor 加法核心结构

```cpp
for (uint32_t i = 0; i < loopCount; ++i) {
    const uint32_t offset = i * TILE_LENGTH;
    if (i != 0) {
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    }
    AscendC::DataCopy(xLocal, xGm[offset], TILE_LENGTH);
    AscendC::DataCopy(yLocal, yGm[offset], TILE_LENGTH);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

    if (i != 0) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    }
    AscendC::Add(zLocal, xLocal, yLocal, TILE_LENGTH);
    if (i + 1 < loopCount) {
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    }

    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    AscendC::DataCopy(zGm[offset], zLocal, TILE_LENGTH);
    if (i + 1 < loopCount) {
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    }
}
```

这一段代码只有三十余行，却把达芬奇异步硬件最核心的同步模型摊开了：如果我们在实验室的 `msprof` 仿真中观察它的热点指令，可以直接看到 `BAR`、`WAIT_FLAG`、`SET_FLAG` 与 `MOV_OUT_TO_UB` 在各条管线上的实际周期分布。

## 四、课后练习指南

本节练习对应官方 `02.04` 课后作业：在 `kernel.asc` 中采用静态 Tensor 模式实现多核向量减法 `sub_static_custom`，计算 `z = x - y`，使用 `AscendC::Sub`。评测会检查源码中不得出现 `TQue`，并且必须在 `4` 核多 tile 与 `8` 核多 tile 两个用例下完成精确对拍。如果遗漏任何一条反向同步，在多 tile 循环下就会暴露数据竞争错误或挂起超时。
