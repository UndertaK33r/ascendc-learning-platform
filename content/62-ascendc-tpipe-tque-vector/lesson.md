# 02｜TPipe/TQue 矢量编程范式与双缓冲流水

在单缓冲实现中，每个数据分块必须严格按搬入、计算、搬出串行执行，搬运单元与向量计算单元在大多数周期内交替空闲。Ascend C 的矢量编程范式通过 `TPipe` 与 `TQue` 将这一流程拆分为 `CopyIn`、`Compute`、`CopyOut` 三个相对独立的任务，并借助双缓冲机制让不同分块的搬运与计算在时间轴上重叠。

## 一、TPipe、TQue 与三段式生命周期

`TPipe` 统一管理核内片上缓冲区的分配与同步事件池，`TQue<TPosition::VECIN, BUFFER_NUM>` 与 `TQue<TPosition::VECOUT, BUFFER_NUM>` 则分别连接搬入与计算、计算与搬出两个相邻阶段。数据流经每个队列时必须严格遵循四步闭环：生产端调用 `AllocTensor` 申请空闲槽位，填充完毕后调用 `EnQue` 推入队列并自动释放上游完成信号；消费端调用 `DeQue` 等待并取出就绪张量，使用完成后调用 `FreeTensor` 归还槽位。只要漏掉一次 `FreeTensor`，队列槽位就会在循环数轮后彻底耗尽，导致硬件流水线永久挂起。

![流水线并行示意图](/media/official/pipeline_parallelism_schematic.png)

![矢量编程范式：CopyIn → Compute → CopyOut](/media/official/vector_programming_paradigm.png)

`TQue` 的模板第二个参数 `BUFFER_NUM` 决定每个队列在 UB 中预留的槽位数。设为 `2` 时即开启双缓冲：当 Vector 正在处理第 `i` 块数据时，MTE2 可以同时把第 `i+1` 块数据搬入另一块空闲槽位，MTE3 则可以把第 `i-1` 块计算结果异步写回显存。代价是每个队列占用的 UB 容量翻倍，因此必须核算总字节数不能超过 `192 KiB`。

![串行执行与 Double Buffer 流水重叠对比](/media/official/serial_vs_double_buffer.png)

## 二、官方 AddCustom 双缓冲写法逐段解析

官方 `cann-learning-hub` 中的 `02.03/add_custom.asc` 定义了简洁的值传递参数结构体 `AddCustomTilingData`，并在 `KernelAdd` 类中按 `Init`、`Process`、`CopyIn`、`Compute`、`CopyOut` 分离职责。

```cpp
constexpr uint32_t BUFFER_NUM = 2;

struct AddCustomTilingData {
    uint32_t totalLength;
    uint32_t tileNum;
};
```

在 `Init` 函数中，每个核负责的长度为 `blockLength = totalLength / AscendC::GetBlockNum()`。需要特别注意 `tileLength` 的计算公式：`tileLength = blockLength / tileNum / BUFFER_NUM`，总循环次数则是 `loopCount = tileNum * BUFFER_NUM`。这样设计之后，`tileNum` 表示双缓冲交替执行的轮数，每一轮包含两块长度为 `tileLength` 的物理分块。对应的 UB 总占用为三个队列乘以 `BUFFER_NUM = 2` 再乘以 `tileLength * sizeof(float)`。例如 `totalLength = 8 * 2048`、`8` 核、`tileNum = 8`、`BUFFER_NUM = 2` 时，每核 `2048` 元素，`tileLength = 128` 个 `float` 即 `512 B`，三个双缓冲队列合计仅占用 `3 × 2 × 512 = 3072 B`，远低于 `192 KiB` 上限。

调用核函数时，结构体 `tiling` 可直接按值传入 `add_custom<<<numBlocks, nullptr, stream>>>(xDevice, yDevice, zDevice, tiling)`，无需额外申请设备侧 Tiling 显存并执行 `aclrtMemcpy`。

## 三、用矢量指令拆解 Sigmoid 算子

本节练习将加法算子升级为官方 `02.05` 同款的 `Sigmoid` 算子，数学定义为：

$$\mathrm{sigmoid}(x) = \frac{1}{1 + e^{-x}}$$

在 Ascend C 中，这一公式可以拆解为四条基础矢量指令：`AscendC::Muls(dst, src, -1.0f, len)` 取负，`AscendC::Exp(dst, dst, len)` 求自然指数，`AscendC::Adds(dst, dst, 1.0f, len)` 加一，以及 `AscendC::Reciprocal(dst, dst, len)` 求倒数。如果四步计算原地复用输出张量 `yLocal`，由于四条指令全部运行在同一条 `PIPE_V` 矢量流水线上，相邻步骤之间存在写后读数据依赖，因此建议在每步原地改写后补充 `AscendC::PipeBarrier<PIPE_V>()`，确保上一条矢量计算彻底写回 UB 后再供下一条指令读取。若改用 `TBuf<TPosition::VECCALC>` 存放中间结果，则同样需要在同一条 `PIPE_V` 上注意读写顺序。

## 四、课后练习指南

本节练习要求在 `kernel.asc` 中补全 `KernelSigmoid` 与核函数入口 `sigmoid_custom`，采用 `BUFFER_NUM = 2` 双缓冲 `TQue` 实现多核均分 `FP32` 的 `Sigmoid` 计算。需要注意的是，Ascend 910B 硬件上的 `AscendC::Reciprocal` 为快速近似倒数指令，在 `FP32` 下的最大绝对误差约为 `2.4e-3`；若追求更高精度可改用 `AscendC::Div` 或内置 `AscendC::Sigmoid`。评测覆盖 `4` 核 `totalLength = 512, tileNum = 2` 以及 `8` 核 `totalLength = 2048, tileNum = 4` 两个用例，输入包含正值、负值与零值，要求最大绝对误差不超过 `5e-3`。
