# 01｜核函数拉起与多项式算子：KernelLaunch 与 SinhApprox

在前面第 61、62 课中，我们已经接触了三级流水、双缓冲与 `DataCopyPad` 的基本用法。进入 `CANN-Samples` 的 `0_introduction` 目录后，`AddCustom` 与 `SinhCustom` 通常会成对提供 `*_kernellaunch` 与 `*_frameworklaunch` 两种版本。本课重点关注如何把切分参数收拢为独立的 `TilingData` 结构体，以及如何用基础向量指令组合出五阶泰勒多项式 `SinhApprox`。

## 1. KernelLaunch 与 FrameworkLaunch 结构对比

两种工程模式内部的核函数逻辑基本相同，差异集中在 Host 与 Device 之间的衔接方式：

| 维度 | `KernelLaunch` 核函数直调 | `FrameworkLaunch` 框架工程 |
| --- | --- | --- |
| 典型样例 | `0_introduction/3_add_kernellaunch` | `0_introduction/14_sinh_frameworklaunch` |
| Tiling 传递 | Host 填写 `struct TilingData` 后直接传参 | `op_host/` 使用 `BEGIN_TILING_DATA_DEF` 序列化，核内 `GET_TILING_DATA` 解包 |
| 调用路径 | `main.cpp` 直接调用核函数启动接口 | `msopgen` 构建安装 OPP 包，供 `aclnn` 或框架调用 |
| 适用阶段 | 算法验证、仿真排错与快速调优，与本平台沙盒一致 | 接入 PyTorch 或 MindSpore 正式部署 |

两者的核心原则是一致的：把核间切分、对齐除法与 UB 容量上限检查留在 Host 侧一次性算完，装进只读的 `TilingData` 下发；Device 上各核只需完成轻量的偏移计算。

```text
  Host (CPU): ComputeSinhTiling(N, coreNum, maxTile)
       │  打包 TilingData { totalLength, blockLength, tailBlockLength,
       │                   tileLength, tileNum, lastTileLength, usedCoreNum }
       ▼
  AscendSim::LaunchVector(coreNum) ──► AI Core #0 .. #(coreNum-1)
       │  bid >= usedCoreNum ? 空核直接退出
       │  常规核: myLen = blockLength (8 的倍数)
       │  尾核:   myLen = tailBlockLength (允许非 32B 对齐)
       ▼
  UB 双缓冲流水: TQue<VECIN, 2> ─► Mul/Muls/Add (5 阶泰勒) ─► TQue<VECOUT, 2>
```

## 2. 非对齐多核的 TilingData 计算示例

对于 4 字节的 `float`，`DataCopy` 要求搬运长度是 32 B 即 8 个元素的倍数。以 `totalLength = 1005`、`coreNum = 4`、`maxTileElems = 128` 为例，按 32B 块向上均分得到总块数 `ceil(1005 / 8) = 126`，每核块数 `ceil(126 / 4) = 32`，即 `blockLength = 256`。因此活跃核数 `usedCoreNum = 4`，最后一个核的 `tailBlockLength = 1005 - 3 * 256 = 237`，常规核需要 `tileNum = 2` 且 `lastTileLength = 128`。

在这个划分下，0、1、2 号核的起点分别是 0、256 和 512，均满足 32B 对齐，每块 128 个 `float` 可直接调用 `DataCopy`。3 号核的起点 768 依然对齐，但剩余 237 个元素需要拆为满块 128 与尾块 109；尾块占 436 B 不是 32 的倍数，必须改用 `DataCopyPad`。如果输入很小，例如 `N = 7`、`coreNum = 4`，则 `blockLength = 8`、`usedCoreNum = 1`、`tailBlockLength = 7`，其余 3 个核满足 `bid >= usedCoreNum` 时应直接退出。

## 3. 五阶泰勒多项式与双缓冲 UB 核算

`SinhCustom` 的数学定义为 $\sinh(x) = \frac{e^x - e^{-x}}{2}$。当仅使用基础向量算术指令时，可以采用五阶奇次泰勒多项式近似：

$$\sinh(x) \approx x + \frac{x^3}{6} + \frac{x^5}{120}$$

在 $|x| \le 0.5$ 的区间内截断误差小于 $3.5 \times 10^{-6}$，同时保留奇函数性质与零点值。配合两块临时缓冲 `x2Buf_` 和 `termBuf_`，核心计算只需调用 `Mul`、`Muls` 与 `Add`，并在相邻依赖指令之间插入 `PipeBarrier<PIPE_V>()`：

```cpp
Mul(x2, xLocal, xLocal, curLen);          PipeBarrier<PIPE_V>();
Mul(term, xLocal, x2, curLen);            PipeBarrier<PIPE_V>();
Muls(yLocal, term, 1.0f / 6.0f, curLen);  PipeBarrier<PIPE_V>();
Add(yLocal, xLocal, yLocal, curLen);      PipeBarrier<PIPE_V>();
Mul(term, term, x2, curLen);              PipeBarrier<PIPE_V>();
Muls(term, term, 1.0f / 120.0f, curLen);  PipeBarrier<PIPE_V>();
Add(yLocal, yLocal, term, curLen);        PipeBarrier<PIPE_V>();
```

核算双缓冲 UB 容量时，`inQueueX_` 与 `outQueueY_` 深度为 2，各占 `8 * tileLength` 字节；`x2Buf_` 与 `termBuf_` 为单缓冲临时空间，合计也占 `8 * tileLength` 字节。因此单核总需求为 `24 * tileLength` 字节，理论上限为 8192 元素。Host 侧将 `tileLength` 向下对齐到 8 的倍数并钳制在 4096 以内时，UB 峰值不超过 96 KiB，留出了充足余量。

## 4. 沙盒关键 API 签名速查

本课练习在 `ascendc_sim.h` 中主要调用以下接口：

```cpp
void DataCopy(const LocalTensor<T>& dst, const GlobalTensor<T>& src, uint32_t count);
void DataCopy(const GlobalTensor<T>& dst, const LocalTensor<T>& src, uint32_t count);
void DataCopyPad(const LocalTensor<T>& dst, const GlobalTensor<T>& src, uint32_t count);
void DataCopyPad(const GlobalTensor<T>& dst, const LocalTensor<T>& src, uint32_t count);
void Mul(const LocalTensor<T>& dst, const LocalTensor<T>& src0, const LocalTensor<T>& src1, uint32_t count);
void Muls(const LocalTensor<T>& dst, const LocalTensor<T>& src, S scalar, uint32_t count);
void Add(const LocalTensor<T>& dst, const LocalTensor<T>& src0, const LocalTensor<T>& src1, uint32_t count);
void PipeBarrier<PIPE_V>();
```

## 5. 本课练习

本课练习共 7 条测试。请在 `kernel.cpp` 中补全 `ComputeSinhTiling` 与 `KernelSinhApprox`，按 8 个元素即 32B 为粒度完成多核切分并填满 `SinhTilingData` 的全部字段，将 `tileLength` 限制在安全 UB 范围内；随后启用 `TQue<VECIN, 2>` 与 `TQue<VECOUT, 2>` 的一步预取双缓冲流水，对齐块走 `DataCopy`、尾块走 `DataCopyPad`，在 UB 内用 `Mul`、`Muls` 和 `Add` 完成五阶泰勒 `SinhApprox` 计算。
