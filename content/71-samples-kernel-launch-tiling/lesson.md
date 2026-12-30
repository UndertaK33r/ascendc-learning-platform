# 04｜非 32B 对齐尾块与 DataCopyPad：越界防护与多项式逼近

前三课均假设张量长度是 32B 的整数倍，因此可以直接使用 `DataCopy`。但在实际业务和竞赛中，经常遇到 `N = 131` 或 `N = 7` 这类非对齐尾数：对 `float` 来说，`131 × 4 = 524` 字节不是 32 的倍数。若仍将长度向上取整到 136 再调 `DataCopy` 写回 GM，多出的 5 个 `float`（20 字节）会越界覆盖输出数组后方的相邻内存或哨兵数据。

本课专门解决两个问题：如何使用官方 CANN 8.5.0 的 **`DataCopyPad`** 精确搬运任意字节长度的尾块，以及如何在 `TBuf` 复用中用基础向量指令实现 5 阶泰勒逼近 `sinh(x)`。

## 一、对齐块与尾块的分流策略

在多核切分时，仍按 32B 粒度（`float` 为 8 元素）计算各核起点 `blockOffset`，这样所有活跃核的起始地址依然保持 32B 对齐，只有最后一个有效核的末尾长度 `curLen` 可能不是 8 的倍数。

核内每个分块按以下条件分流：

```cpp
uint32_t alignedLen = ((curLen + 7u) / 8u) * 8u;
bool isAligned = (curLen % 8u == 0u);
```

- 当 `isAligned == true`：直接调用 `AscendC::DataCopy(dst, src, curLen)`。
- 当 `isAligned == false`：改用 `AscendC::DataCopyPad` 精确限制 GM 侧读写字节数为 `curLen * sizeof(float)`，并在 UB 侧补齐到 `alignedLen` 个元素供后续向量指令计算。

## 二、官方 CANN 8.5.0 `DataCopyPad` 参数详解

`DataCopyPad` 在两个方向上的参数个数不同，单位也与 `DataCopy` 不同——**必须传入字节数，而不是元素个数**。

### 1. 两个配置结构体

```cpp
struct DataCopyExtParams {
    uint16_t blockCount;   // 连续搬运的块数，一维连续数组传 1
    uint32_t blockLen;     // 每块实际有效的字节数，例如 curLen * sizeof(float)
    uint32_t srcStride;    // 源端相邻块间隔，一维连续搬运传 0
    uint32_t dstStride;    // 目的端相邻块间隔，一维连续搬运传 0
    uint32_t rsv;          // 保留字段，固定传 0
};

template <typename T>
struct DataCopyPadExtParams {
    bool isPad;            // 是否对 UB 端尾部不足 32B 的位置做填充
    uint8_t leftPadding;   // 左侧填充元素数，一般传 0
    uint8_t rightPadding;  // 右侧填充元素数，设为 alignedLen - curLen
    T paddingValue;        // 填充值，如 0.0f（后续若做 ReduceMax 需填 -inf 或极小值）
};
```

### 2. GM → UB（4 参数）

```cpp
AscendC::DataCopyExtParams copyParams{
    1,
    static_cast<uint32_t>(curLen * sizeof(float)),
    0, 0, 0
};
AscendC::DataCopyPadExtParams<float> padParams{
    true,
    0,
    static_cast<uint8_t>(alignedLen - curLen),
    0.0f
};
AscendC::DataCopyPad(xLocal, xGm_[off], copyParams, padParams);
```

硬件从 `xGm_[off]` 只读取 `curLen * 4` 字节，绝不触碰 GM 尾部的越界位置；并在 UB 槽位尾部补 `alignedLen - curLen` 个 `0.0f`。后续 `Vector` 计算可以安全地使用 `alignedLen` 作为长度，避免读取上一轮残留的垃圾值。

### 3. UB → GM（3 参数）

```cpp
AscendC::DataCopyExtParams outParams{
    1,
    static_cast<uint32_t>(curLen * sizeof(float)),
    0, 0, 0
};
AscendC::DataCopyPad(yGm_[off], yLocal, outParams);
```

写回方向没有填充参数结构体。硬件只把 `yLocal` 的前 `curLen * 4` 字节写入 GM，尾部的 `alignedLen - curLen` 个补齐元素被自动丢弃，从而保证输出缓冲区后方的哨兵不被修改。

## 三、5 阶泰勒逼近 `sinh(x)` 与 UB 核算

本课以 `CANN-Samples` 中的经典算子 `SinhCustom` 为练习，使用 5 阶奇次泰勒多项式计算：

$$\sinh(x) \approx x + \frac{x^3}{6} + \frac{x^5}{120}$$

在 $|x| \le 0.5$ 时截断误差低于 $3.5 \times 10^{-6}$。复用两块临时缓冲 `x2Buf_` 和 `termBuf_`，分 7 步完成（相邻依赖指令间插 `PipeBarrier<PIPE_V>()`）：

```cpp
AscendC::Mul(x2, xLocal, xLocal, alignedLen);
AscendC::PipeBarrier<PIPE_V>();
AscendC::Mul(term, xLocal, x2, alignedLen);            // term = x^3
AscendC::PipeBarrier<PIPE_V>();
AscendC::Muls(yLocal, term, 1.0f / 6.0f, alignedLen); // y = x^3 / 6
AscendC::PipeBarrier<PIPE_V>();
AscendC::Add(yLocal, yLocal, xLocal, alignedLen);     // y = x + x^3 / 6
AscendC::PipeBarrier<PIPE_V>();
AscendC::Mul(term, term, x2, alignedLen);             // term = x^5
AscendC::PipeBarrier<PIPE_V>();
AscendC::Muls(term, term, 1.0f / 120.0f, alignedLen); // term = x^5 / 120
AscendC::PipeBarrier<PIPE_V>();
AscendC::Add(yLocal, yLocal, term, alignedLen);       // y = x + x^3/6 + x^5/120
```

双缓冲 `BUFFER_NUM = 2` 下，单核 UB 账本与第 03 课相同：`inQueueX_(8T) + outQueueY_(8T) + x2Buf_(4T) + termBuf_(4T) = 24T` 字节。注意 `alignedLen <= tileLength_`，因此尾块补齐不会超出 `InitBuffer` 分配的槽位大小（前提是 `tileLength_` 为 8 的倍数）。

## 四、课后练习指南

本课练习文件为 `exercise/kernel.cpp`，评测会在输入与输出末尾各布置 16 个 `0x5A5A5A5A` 哨兵值，检验非对齐尾块是否发生越界读写：

- CPU 孪生用例：`N=256/tile=64/cores=2`、`N=131/tile=64/cores=2`、`N=7/tile=32/cores=4`（含空核保护与尾块）。
- `camodel` 仿真用例：`N=131/tile=64/cores=2`。

请按顺序完成：

- `TODO 1`：按 8 个 `float`（32B）切分多核区间，`myLength_` 需用 `totalLength - blockOffset` 截断尾核长度，空核直接返回。
- `TODO 2`：绑定 `xGm_`、`yGm_`，初始化 `inQueueX_`、`outQueueY_`（深度 2）以及 `x2Buf_`、`termBuf_`。
- `TODO 3`：在分块循环中计算 `curLen`、`alignedLen`、`isAligned`；对齐块调用 `DataCopy`，非对齐尾块调用 4 参 GM→UB 和 3 参 UB→GM `DataCopyPad`；向量计算严格使用 `alignedLen` 并配合 `PipeBarrier<PIPE_V>()`。

常见错误：一是把 `blockLen` 误填为元素数 `curLen` 而不是字节数 `curLen * sizeof(float)`；二是尾块计算误用 `curLen` 而导致非 32B 对齐或未清零尾部参与运算；三是 `CopyOut` 使用了 `DataCopy` 向上凑整写回，直接踩坏哨兵。
