# 05｜归约、类型转换与量化归一化

在逐元素算子之外，大模型中最常见的向量算子是归一化与量化反量化。这两类算子的共同特征包含三点：一是中间归约必须提升到 `FP32` 避免溢出与累积误差；二是需要使用 `TBuf` 申请仅供核内计算使用的临时缓冲；三是需要把向量归约得到的标量统计量取回 `Scalar` 单元完成开方或倒数，因而涉及 `V_S` 与 `S_V` 跨流水同步。

## 一、TBuf 临时缓冲、Cast 与银行家舍入

与连接两个阶段的 `TQue` 不同，`TBuf<TPosition::VECCALC>` 不具备入队与出队语义，仅用于申请仅供当前计算阶段使用的片上临时工作区。在 `Init` 阶段调用 `pipe_.InitBuffer(buf_, bytes)` 分配一次，在计算阶段通过 `buf_.Get<float>()` 获取 `LocalTensor`。由于不存在队列同步，连续两步指令读写同一块 `TBuf` 区域时必须使用 `AscendC::PipeBarrier<PIPE_V>()`。

在量化反量化与低精度归一化中，`AscendC::Cast(dst, src, roundMode, count)` 负责类型转换。将 `INT32` 或 `FP16` 提升至 `FP32` 时通常使用 `RoundMode::CAST_NONE`；而把 `FP32` 结果写回 `FP16` 或 `BF16` 时，按照 IEEE 754 与赛题规范必须使用就近偶数舍入 `RoundMode::CAST_RINT`，例如 `2.5` 舍入为 `2`、`3.5` 舍入为 `4`、`-2.5` 舍入为 `-2`，避免系统性舍入偏差累积。

![per-token 反量化与广播示意](/media/diagrams/06-pertoken-brcb-dequant.svg)

## 二、ReduceSum 与 V_S / S_V 标量同步

RMSNorm 对输入矩阵的每一行执行如下计算：

$$\mathrm{RMS}(x) = \sqrt{\frac{1}{H}\sum_{j=0}^{H-1} x_j^2 + \varepsilon}, \qquad y_j = \frac{x_j}{\mathrm{RMS}(x)} \cdot \gamma_j$$

如果把整行 `x` 与权重 `gamma` 从 GM 搬入 UB 并升精度到 `FP32`，第一遍计算 `sq = x_f32 * x_f32`，再调用 `AscendC::ReduceSum<float>(sumBuf, sq, workBuf, H)` 把平方和规约到 `sumBuf` 的第 `0` 个元素。此时 `ReduceSum` 在 `PIPE_V` 流水线上异步执行；接下来代码需要用标量指令 `sumBuf.GetValue(0)` 把这个浮点结果读到 `Scalar` 单元计算 `invRms = 1.0f / sqrt(meanSq + eps)`。

![两趟归约缓冲复用流程](/media/diagrams/14-softmax-rmsnorm-twopass.svg)

这里存在最容易被忽略的跨流水同步：`GetValue` 运行在 `Scalar` 流水，如果不插入 `V_S` 同步，标量单元可能读到 `ReduceSum` 尚未写入的旧值；同理，计算完 `invRms` 并通过 `Muls` 下发给 `PIPE_V` 之前，需要补齐 `S_V` 同步保证标量计算已经完成。此外，在 CANN 8.5.0 的 `bisheng` 设备侧编译中，应当避免使用 `static_cast<float>(uint32_t)` 这类设备侧受限转换，行长度倒数 `invH` 推荐由主机侧预先算好并放进 Tiling 结构体直接传入。同时需要注意头文件冲突：CANN 8.5.0 的 `adv_api/kernel_tiling.h` 内置了 `AscendC::tiling::RmsNormTiling`，自定义结构体应当避开重名，本课统一命名为 `RmsNormCustomTiling`。

## 三、原地复用节省 UB 容量

完成 `ReduceSum` 取得 `invRms` 之后，原有的平方结果缓冲 `sq` 已经失去作用，可以直接用来存放 `x_f32 * invRms` 与乘上 `gamma_f32` 的中间结果，无需额外再申请一份 `H * 4 B` 的临时空间。每行处理结束后即可写回 `FP16` 输出，使整张矩阵即使行数很多也仅需容纳单行 UB 缓冲。

## 四、课后练习指南

本节练习要求在 `kernel.asc` 中补全 `rmsnorm_custom`，实现多核按行切分的 `FP16` 输入输出 `RMSNorm`。中间平方、归约、缩放与乘 `gamma` 全部使用 `FP32` 计算，最终写回前使用 `RoundMode::CAST_RINT` 转为 `half`。评测包含 `4` 行 `64` 列 `2` 核与 `8` 行 `128` 列 `4` 核两个用例，输入覆盖正值、负值与较小幅值，要求最大绝对误差不超过 `5e-3`。
