# 08｜AIC 与 AIV 两阶段融合：Cube 矩阵乘接 Vector 后处理

在 Ascend 910B 达芬奇架构中，AIC（Cube）擅长高密度矩阵乘，AIV（Vector）擅长逐元素缩放、激活函数、归约和类型转换。实际大模型算子（如 `Matmul + LeakyReLU`、`GroupedMatmulPerTokenQuant`）通常由这两类核心协同完成。

本课构建一条完整可运行的两阶段协作链路：

```text
Stage 1 (AIC, cube_mm.cpp):     A[M, K](half) × B[K, N](half) -> wsC[M, N](float, GM workspace)
Stage 2 (AIV, kernel.cpp):      outY[i] = half_rint(LeakyReLU(wsC[i] * dequantScale, alpha))
```

判题环境已提供 Stage 1 的真实 AIC Cube 核 `cube_mm.cpp`（与第 07 课相同的 `matmul::MatmulImpl` 实现），你的任务是在 `exercise/kernel.cpp` 中完成 Stage 2 的多核双缓冲 AIV 后融合算子 `matmul_leakyrelu_epilogue_custom`。

## 一、为什么多阶段算子必须分清 AIC 与 AIV 边界

将 Stage 1 与 Stage 2 串联时，有两个实际约束需要理解清楚：

1. **编译单元分离**：纯 AIC 核依赖 `#define ASCENDC_CUBE_ONLY` 与 `KERNEL_TYPE_AIC_ONLY`；纯 AIV 核运行在 `AIV_MODE` 下使用 `TQue<VECIN/VECOUT>` 与 `Vector` 指令。在官方 CANN 8.5.0 工程中，两者可分别编为独立的 `ascendc_library` 目标，避免核型宏冲突。
2. **中间 Workspace 带宽与精度**：
   - 本课的 `wsC` 采用 `float`（FP32，4 字节/元素）保存 Cube 矩阵乘累加结果，避免过早截断为 `half` 损失精度。
   - AIV 从 `wsC` 读入 `float` 到 UB，先乘 `dequantScale`，再执行支持正/负 `alpha` 的 `LeakyReLU`，最后用 `Cast(..., RoundMode::CAST_RINT)` 转为 `half` 写回输出 `outY`。
   - 对 `M × N` 个元素而言，中间 `wsC` 写一次、读一次的额外 GM 流量为 `2 × 4 × M × N = 8MN` 字节。后续在「决赛代码解剖」中会看到如何用 Fixpipe `DEQF16`（`HalfC`）在 FP16 路径上将这部分流量压缩一半。

## 二、UB 缓冲账本（输入 `float`，输出 `half`）

与第 03 课相比，本课输入与输出类型不同：输入 `inQueue_` 为 `float`（4 B/元素），输出 `outQueue_` 为 `half`（2 B/元素），临时缓冲 `posBuf_`、`negBuf_` 仍为 `float`（4 B/元素）。在 `BUFFER_NUM = 2` 下，单块 `tileLength = T` 的 UB 总占用为：

| 缓冲成员 | 类型 | 槽数 | 字节数 |
| :--- | :--- | :--- | :--- |
| `inQueue_` | `TQue<VECIN, 2>` | 2 | `2 × 4T = 8T` |
| `outQueue_` | `TQue<VECOUT, 2>` | 2 | `2 × 2T = 4T` |
| `posBuf_` | `TBuf<VECCALC>` | 1 | `4T` |
| `negBuf_` | `TBuf<VECCALC>` | 1 | `4T` |
| 合计 | — | — | `20T`（上限 196,608 B） |

因为输出类型是 `half`（2 B/元素），**多核切分的 32B 对齐粒度应取 16 个元素**（`16 × 2 B = 32 B`，同时也是 `float` 的 `16 × 4 B = 64 B`，两种类型在每核起点上均满足 32B 对齐）。

## 三、AIV 后融合核心计算流程

```cpp
__aicore__ inline void Process()
{
    if (myLength_ == 0 || tileLength_ == 0) {
        return;
    }
    for (uint32_t off = 0; off < myLength_; off += tileLength_) {
        uint32_t curLen = (off + tileLength_ > myLength_) ? (myLength_ - off) : tileLength_;

        auto inLocal = inQueue_.AllocTensor<float>();
        AscendC::DataCopy(inLocal, wsGm_[off], curLen);
        inQueue_.EnQue(inLocal);

        inLocal = inQueue_.DeQue<float>();
        auto outLocal = outQueue_.AllocTensor<half>();
        auto pos = posBuf_.Get<float>();
        auto neg = negBuf_.Get<float>();

        AscendC::Muls(inLocal, inLocal, dequantScale_, curLen);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Relu(pos, inLocal, curLen);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Sub(neg, inLocal, pos, curLen);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(neg, neg, alpha_, curLen);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(pos, pos, neg, curLen);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(outLocal, pos, AscendC::RoundMode::CAST_RINT, curLen);

        outQueue_.EnQue(outLocal);
        inQueue_.FreeTensor(inLocal);

        outLocal = outQueue_.DeQue<half>();
        AscendC::DataCopy(outGm_[off], outLocal, curLen);
        outQueue_.FreeTensor(outLocal);
    }
}
```

这里有两点值得注意：

1. **兼容负 `alpha`**：通过 `pos = Relu(x)`、`neg = x - pos`、`pos = pos + alpha * neg`，无论 `alpha` 是 `0.25` 还是 `-0.2` 都能得到正确结果。如果错写成 `Maxs(x, alpha * x)`，在 `alpha < 0` 或 `alpha > 1` 时会算错。
2. **原地复用 `inLocal` 与 `pos`**：`inLocal` 在 `Sub` 之后不再需要，因此 `Add` 结果可以直接写回 `pos`，节省一块额外的 `TBuf`。

## 四、在 Host 侧衔接两阶段启动

评测脚本 `tests.py` 中的启动顺序体现了真实两阶段执行：

- 在 `tikicpulib` CPU 孪生模式下：先 `SetKernelMode(AIC_MODE)` 启动 `cube_mm_stage(1, a, b, ws, ctBuf)`，再 `SetKernelMode(AIV_MODE)` 启动 `matmul_leakyrelu_epilogue_custom(vecCores, ws, out, etBuf)`。
- 在 `camodel` 仿真模式下：向同一条 `aclrtStream` 顺序下发 `ACLRT_LAUNCH_KERNEL(cube_mm_stage)` 和 `ACLRT_LAUNCH_KERNEL(matmul_leakyrelu_epilogue_custom)`，Stream 自动保证 Stage 1 写完 `ws` 后 Stage 2 才启动。

## 五、课后练习指南

本课练习文件为 `exercise/kernel.cpp`，评测覆盖两组 CPU 孪生用例（`32×32×32, scale=0.5, alpha=0.25, vecCores=2`、`16×16×16, scale=0.25, alpha=-0.2, vecCores=2`）和一组 `camodel` 仿真（`32×32×32`）。请按顺序完成：

- `TODO 1`：按 **16 个元素**粒度切分 `[0, totalElements)`（确保 `half` 输出与 `float` 输入均 32B 对齐），处理空核；绑定 `wsGm_`（`float`）和 `outGm_`（`half`）；按 `tileLength_ * sizeof(float)` 与 `tileLength_ * sizeof(half)` 分别初始化队列和 `posBuf_` / `negBuf_`。
- `TODO 2`：按第三节顺序实现 `DataCopy` → `Muls(dequantScale_)` → `LeakyReLU(alpha_)` → `Cast(half, CAST_RINT)` → `DataCopy`，每步依赖间插入 `PipeBarrier<PIPE_V>()`。

常见错误：一是 `outQueue_` 的 `InitBuffer` 字节数误乘 `sizeof(float)`（虽不溢出但浪费一倍空间）或反过来把 `inQueue_` 误乘 `sizeof(half)`（直接越界）；二是多核按 8 元素切分导致 `half` 输出起始地址只 16B 对齐；三是漏处理负 `alpha`。
