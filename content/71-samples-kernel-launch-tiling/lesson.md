# 01｜CANN-Samples 经典入门：KernelLaunch / Tiling 结构体与 SinhCustom 数学算子

走进华为官方仓库 `CANN-Samples` 的 `operator/ascendc/0_introduction` 目录，第一组经典样例就是 `AddCustom` 与 `SinhCustom`，且每个算子通常成对提供 **`*_kernellaunch`** 与 **`*_frameworklaunch`**。初学者最常卡住的，不是调用 `Add`/`Mul`，而是分不清 Host 的 `TilingData` 该算什么、Device 核函数怎么接、以及非对齐尾块和多项式逼近怎样同时塞进单核 **192 KiB** UB。

## 1. KernelLaunch vs FrameworkLaunch：两种拉起范式

同一份 Ascend C 核逻辑（`Init` + `Process` + `CopyIn/Compute/CopyOut`）在 `CANN-Samples` 中对应两种工程外壳：

| 维度 | `KernelLaunch`（核函数直调） | `FrameworkLaunch`（工程入库） |
| :--- | :--- | :--- |
| **典型样例** | `0_introduction/3_add_kernellaunch` | `0_introduction/14_sinh_frameworklaunch` |
| **Tiling 传递** | Host 填好 `struct TilingData` 直接传入核函数 | `op_host/` `BEGIN_TILING_DATA_DEF` 序列化，核内 `GET_TILING_DATA` 解包 |
| **调用路径** | `main.cpp` 直接 `aclrtLaunch` / `<<<blockDim>>>` | `msopgen` 编译安装 OPP 包，供 `aclnn` / `torch_npu` 调用 |
| **适用阶段** | 算法验证、快速调优与仿真排错（与本沙盒一致） | 接入 PyTorch/MindSpore 框架上线交付 |

核心思想完全一致：把复杂的核间切分、对齐除法与 UB 上限校验全部留在 **Host 侧一次性算完**，装进只读 `TilingData` 广播下发；Device 各 AI Core 只做轻量的偏移计算。

```text
  Host (CPU): ComputeSinhTiling(N, coreNum, maxTile)
       │  打包 TilingData { totalLength, blockLength, tailBlockLength,
       │                   tileLength, tileNum, lastTileLength, usedCoreNum }
       ▼
  AscendSim::LaunchVector(coreNum) ──► AI Core #0 .. #(coreNum-1)
       │  bid >= usedCoreNum ? 空核直接退出
       │  常规核: myLen = blockLength (必为 8 的倍数)
       │  尾核:   myLen = tailBlockLength (允许非 32B 对齐!)
       ▼
  UB 双缓冲流水: TQue<VECIN, 2> ─► Mul/Muls/Add (5 阶泰勒) ─► TQue<VECOUT, 2>
```

## 2. TilingData 切分账本：手算 `N = 1005` 非对齐多核

对 `float`（4 B）而言，910B `DataCopy` 要求字节数必须是 **32 B**（即 **8 个 `float`**）的整数倍。设 `totalLength = 1005`、`coreNum = 4`、`maxTileElems = 128`：
1. **按 32B 块向上均分**：总块数 `ceil(1005 / 8) = 126`，每核块数 `ceil(126 / 4) = 32` → `blockLength = 32 × 8 = 256`；活跃核数 `usedCoreNum = ceil(1005 / 256) = 4`；尾核长度 `tailBlockLength = 1005 - 3 × 256 = 237`；常规核 `tileNum = ceil(256 / 128) = 2`、`lastTileLength = 128`。
2. **核间对齐与尾块分流**：核 0/1/2 起点 `0 / 256 / 512` 全部 32B 对齐，每块 128 个 `float`（512 B）直走 `DataCopy`；核 3 起点 `768` 仍对齐，但仅 `237` 元素 → 拆成 `128`（`DataCopy`）+ 尾块 `109`（`436 B`，非 32B 倍数，必须走 **`DataCopyPad`**，避免对齐异常与尾部越界写）。
3. **空核保护**：当 `N = 7, coreNum = 4` 时，`blockLength = 8, usedCoreNum = 1, tailBlockLength = 7`，核 1/2/3 满足 `bid >= usedCoreNum` 安全跳过。

## 3. 用基础向量指令拼装 SinhCustom：5 阶泰勒与 UB 预算

官方 `SinhCustom` 经典练习计算 $\sinh(x) = \frac{e^x - e^{-x}}{2}$。在受限向量原语集下，工程常用 5 阶奇次泰勒多项式逼近：

$$\sinh(x) \approx x + \frac{x^3}{6} + \frac{x^5}{120}$$

在 $|x| \le 0.5$ 时截断误差小于 $3.5 \times 10^{-6}$，且天然保持 $\sinh(-x) = -\sinh(x)$ 与 $\sinh(0) = 0$。只用 `Mul`、`Muls`、`Add` 三条基础向量指令配合 2 块复用临时 `TBuf`（`x2Buf_`、`termBuf_`）即可算完：

```cpp
Mul(x2, xLocal, xLocal, curLen);          PipeBarrier<PIPE_V>(); // x^2
Mul(term, xLocal, x2, curLen);            PipeBarrier<PIPE_V>(); // x^3
Muls(yLocal, term, 1.0f / 6.0f, curLen);  PipeBarrier<PIPE_V>(); // x^3 / 6
Add(yLocal, xLocal, yLocal, curLen);      PipeBarrier<PIPE_V>(); // x + x^3/6
Mul(term, term, x2, curLen);              PipeBarrier<PIPE_V>(); // x^5
Muls(term, term, 1.0f / 120.0f, curLen);  PipeBarrier<PIPE_V>(); // x^5 / 120
Add(yLocal, yLocal, term, curLen);        PipeBarrier<PIPE_V>(); // 5 阶泰勒结果
```

**双缓冲 UB 硬件账本（910B 单核上限 192 KiB = 196,608 B）**：
- `inQueueX_`（`TQue<VECIN, 2>`）：`2 × 4 × tileLength = 8 × tileLength` B
- `outQueueY_`（`TQue<VECOUT, 2>`）：`2 × 4 × tileLength = 8 × tileLength` B
- `x2Buf_` + `termBuf_`（2 块 `TBuf<VECCALC>`）：`2 × 4 × tileLength = 8 × tileLength` B
- **单核合计 `24 × tileLength` B**：硬上限 `tileLength <= 8192`，Host 侧须钳制在安全值（如 `4096`，仅占 **96 KiB < 192 KiB**）。配合 1 步预取循环（循环前发 `CopyIn(0)`，循环内先预取 `i+1` 再算第 `i` 块），甘特图上 MTE2 与 Vector/MTE3 清晰重叠。

## 4. 本课实战练习

本课练习共 7 条测试。请在 `kernel.cpp` 补全 `ComputeSinhTiling` 与 `KernelSinhApprox`：
- 按 8 元素（32B）切分多核、填充 `SinhTilingData` 全部字段并严控 UB ≤ **192 KiB**；
- 启用 `TQue<VECIN/VECOUT, 2>` 双缓冲 1 步预取与非对齐 `DataCopyPad`，在 UB 内用 `Mul`/`Muls`/`Add` 实现 5 阶泰勒 `SinhApprox` 并全绿通过硬件审计。
