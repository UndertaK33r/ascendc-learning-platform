# 04｜泛化 Tiling 设计、大小核均衡与 DataCopyPad

前面两节假设输入总长度恰好能被核数整除，并且每个分块长度都满足 `32B` 对齐。实际工程和竞赛中，张量形状可以是 `(7, 83)` 或 `(13, 37)` 这类任意质数规模。想要让一份核函数通吃所有合法形状，必须在主机侧设计泛化 Tiling 算法，并在设备侧引入 `DataCopyPad` 精确处理非对齐尾块。

## 一、四类 Tiling 场景与 `(1, 660)` 手算示例

按核间是否均匀、核内是否均匀两个维度划分，Tiling 共有四种典型情形：核间均分且核内均分是最简单的基准情况；核间均分但核内不均分需要处理核内尾块；核间不均分但核内均分需要引入大小核，即尾核概念；核间不均分且核内不均分则是现实中最普遍的情况，需要同时处理大小核与尾块。

以官方 `cann-learning-hub` 的经典算例 `shape=(1, 660)`、`dtype=half`、`4` 核、`UB` 单核上限 `768 B` 为例，可以清晰走完一次完整推导。首先进行 `32B` 向上补齐：`660` 个 `half` 共占 `1320 B`，除以 `32` 向上取整得 `42` 个 `32B` 数据块，对齐后总长度为 `42 × 32 = 1344 B`，即 `672` 个 `half` 元素。接着进行核间拆分：将 `42` 个块平均分给 `4` 个核，基础每核为 `42 / 4 = 10` 块，剩余 `42 % 4 = 2` 块。为了避免把所有剩余工作压给最后一个核形成拖尾木桶效应，通常把余数分散给前两个核，于是前两个核即大核各分得 `11` 块共 `352 B`，后两个核即小核各分得 `10` 块共 `320 B`。

随后是核内切分：在双缓冲 `Add` 需要三组双缓冲队列且 UB 容量为 `768 B` 的约束下，单个缓冲槽可用容量为 `768 / 6 = 128 B`，恰好对应 `4` 个 `32B` 块。于是大核的 `11` 块拆为 `2` 个满块 `4` 块加 `1` 个尾块 `3` 块；小核的 `10` 块拆为 `2` 个满块 `4` 块加 `1` 个尾块 `2` 块。

![输入 32B 向上对齐示意](/media/official/align_32.png)

![大小核核间数据拆分示意](/media/official/core_data_split.png)

![核内主块与尾块切分示意](/media/official/intra_kernel_partition.png)这就是官方泛化 `TilingData` 中经常出现的八字段结构来源：`smallCoreDataNum`、`bigCoreDataNum`、`finalBigTileNum`、`finalSmallTileNum`、`tileDataNum`、`smallTailDataNum`、`bigTailDataNum` 以及 `tailBlockNum`。

## 二、非 32B 对齐尾块与 DataCopyPad

当原始元素总字节数不是 `32B` 的整数倍时，如果直接用普通 `DataCopy` 按向上对齐后的长度写回 GM，多出的几个字节就会覆盖紧跟在输出数组之后的合法内存。`DataCopyPad` 专门用来解决这一越界踩写问题：它按字节粒度指定有效搬运长度 `blockLen`，硬件在搬入时自动补齐填充值，在搬出时严格只写回有效字节数。

![32B 对齐与 DataCopyPad 尾块保护机制](/media/diagrams/05-32b-alignment-datacopypad.svg)

CANN 8.5.0 中涉及两个关键配置结构体：

```cpp
AscendC::DataCopyExtParams copyParams{1, static_cast<uint32_t>(len * sizeof(float)), 0, 0, 0};
AscendC::DataCopyPadExtParams<float> padParams{false, 0, 0, 0.0f};
```

`DataCopyExtParams` 的五个字段依次为连续块数 `blockCount`、单块有效字节数 `blockLen`、源端块间步长 `srcStride`、目的端块间步长 `dstStride` 以及保留位 `rsv`。需要注意，从 GM 搬入 UB 的 `DataCopyPad` 接收四个参数，末尾必须传入 `padParams`；而从 UB 写回 GM 的 `DataCopyPad` 只接收三个参数，不包含 `padParams`。

```cpp
// GM -> UB：4 参数
AscendC::DataCopyPad(xLocal, xGm[offset], copyParams, padParams);

// UB -> GM：3 参数
AscendC::DataCopyPad(yGm[offset], yLocal, copyParams);
```

对于尾部有效长度不足 `tileDataNum` 的尾块，计算指令如 `Muls`、`Exp`、`Adds`、`Reciprocal` 的元素数量建议向上对齐到 `32B` 粒度或者使用完整 `tileDataNum` 作为矢量指令长度，但写回 GM 时严格传入真实剩余字节数 `curLen * sizeof(float)`，这样既能满足矢量指令的对齐执行，又能保证相邻内存哨兵一个字节都不会被改动。

## 三、课后练习指南

本节练习对应官方 `02.07` 课后综合实践：在 `kernel.asc` 中实现泛化 `FP32` `Sigmoid` 算子 `sigmoid_general_custom`。主机侧评测程序会按上述大小核算法填写 `GeneralTilingData` 结构体，涵盖 `coreStart`、`coreLen`、`tileLen` 逻辑下发——核内只需依据 `GetBlockIdx() < tiling.tailBlockNum` 选择大核或小核的起始偏移与长度，再循环切分主块与尾块并通过 `DataCopyPad` 完成搬入与写回。评测包含 `(7, 83)`、`4` 核、`(16, 64)`、`4` 核与 `(13, 37)`、`8` 核三个用例，并在输出缓冲末尾额外布置了 `16` 个哨兵值校验零踩写。
