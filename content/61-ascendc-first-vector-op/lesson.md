# 01｜第一个 Ascend C 算子：AddCustom、GM/UB 与 CopyIn→Compute→CopyOut 三级流水

第一次打开昇腾（Ascend）算子代码，满屏的 `GM`、`UB`、`TPipe`、`TQue`、`DataCopy` 很容易让人困惑：在 CPU 上写 `z[i] = x[i] + y[i]` 明明只要三行 `for` 循环，为什么 NPU 要写这么多？

因为 CPU 硬件偷偷帮你管好了多级缓存，而昇腾 910B 为了把带宽和算力压到极限，**把“数据何时搬进片上、放哪块内存、何时搬走”的控制权完整交给了程序员**。这就是 Ascend C。

## 1. 用中央厨房类比建立全局直觉

把一颗昇腾 910B 芯片看成一座**中央厨房**：
- **Host（CPU）= 店长**：分配任务、喊一声开工（`LaunchVector(blocks, fn)`），自己不下锅。
- **AI Core（计算核）= 独立灶台**：多核执行同一份代码（SPMD），靠 `GetBlockIdx()` 认领自己的编号，靠 `GetBlockNum()` 知道总核数。
- **GM（Global Memory / HBM）= 城郊大冷库**：几十 GiB，张量一开始都躺在这里，容量大但访存慢。
- **UB（Unified Buffer）= 厨师手边的切菜案板**：每核仅 **192 KiB**（196,608 B），离计算单元最近、读写极快。
- **Vector 单元 = 主厨**：**只能加工案板（UB）上的数据，绝不能直接伸手去冷库（GM）里算！**
- **MTE2 / MTE3 = 两位搬运工**：MTE2 管搬入（GM → UB），MTE3 管搬出（UB → GM）。

于是所有向量算子都遵循同一套三步节拍：**CopyIn（搬入）→ Compute（计算）→ CopyOut（搬出）**。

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

## 2. 必认 5 个对象与 32B 对齐红线

1. **`GlobalTensor<T>`**：GM 地址卡。`SetGlobalBuffer(ptr, len)` 绑定区间，`xG[off]` 切出子视图。
2. **`LocalTensor<T>`**：UB 切片托盘。`loc[off]` 返回子张量，读写单元素用 `.GetValue(i)` / `.SetValue(i, v)`。
3. **`TPipe`**：UB 总管家，用 `pipe.InitBuffer(...)` 统一划地盘，防止缓冲重叠。
4. **`TQue<QuePosition, Depth>`**：带自动同步的传菜窗口（`VECIN` 接 MTE2↔V，`VECOUT` 接 V↔MTE3）。固定四步闭环：**`AllocTensor` → `EnQue` → `DeQue` → `FreeTensor`**，漏调 `FreeTensor` 会让下一轮申请卡死。
5. **硬件红线 —— `DataCopy` 必须 32 字节对齐**：搬运总字节 `count * sizeof(T)` 须是 32 的倍数（`int8_t` 按 32 个、`half` 按 16 个、**`float` 按 8 个**）。非对齐尾块下一课用 `DataCopyPad` 解决。

![AddCustom 三级流水全生命周期：CopyIn → Compute → CopyOut 与 TQue 四步闭环](/media/diagrams/03-addcustom-3stage-pipeline.svg)

## 3. UB 账本与 32B 对齐多核切分

单核每次搬 `tileLength = 256` 个 `float`：`inQueueX` + `inQueueY` + `outQueueZ` = `3 × 256 × 4 B = 3 KiB ≪ 192 KiB`，哪怕总张量 65,536 元素也能轻松跑完。

多核切分时先折算成 32B 块（每块 8 个 `float`）再均分，即可保证每核起点 `blockOffset` 和长度 `blockLength` 全是 8 的倍数：

```cpp
uint32_t totalBlocks32 = totalLength / 8u;
uint32_t baseBlocks    = totalBlocks32 / bnum, rem = totalBlocks32 % bnum;
uint32_t myBlocks      = baseBlocks + (bid < rem ? 1u : 0u);
uint32_t startBlock    = bid * baseBlocks + (bid < rem ? bid : rem);
uint32_t blockOffset   = startBlock * 8u, blockLength = myBlocks * 8u;
```

例如 `totalLength = 512`（64 块）分给 3 核：三核分别拿到 `22×8=176`、`21×8=168`、`21×8=168` 个 `float`，起点 `0 / 176 / 344` 全对齐。

## 4. 五件套核心代码模板

真实硬件上方法需加 `__aicore__ inline`，在网页 910B 仿真沙盒中直接以标准 C++17 编译运行：

```cpp
void CopyIn(uint32_t off, uint32_t len) {
    auto xL = inQueueX_.AllocTensor<float>(), yL = inQueueY_.AllocTensor<float>();
    DataCopy(xL, xG_[off], len); DataCopy(yL, yG_[off], len); // GM -> UB
    inQueueX_.EnQue(xL); inQueueY_.EnQue(yL);
}
void Compute(uint32_t len) {
    auto xL = inQueueX_.DeQue<float>(), yL = inQueueY_.DeQue<float>();
    auto zL = outQueueZ_.AllocTensor<float>();
    Add(zL, xL, yL, len);                                     // Vector 加法
    outQueueZ_.EnQue(zL);
    inQueueX_.FreeTensor(xL); inQueueY_.FreeTensor(yL);       // 必须归还
}
void CopyOut(uint32_t off, uint32_t len) {
    auto zL = outQueueZ_.DeQue<float>();
    DataCopy(zG_[off], zL, len);                              // UB -> GM
    outQueueZ_.FreeTensor(zL);
}
```

## 5. 工程映射与本课练习

典型工业算子中的 `run_kernel Host 分发入口` 与 `PrepackWeightNzAiv 向量内核` 骨架完全同源：进核取 `GetBlockIdx()`、`TPipe` 申 UB、`GlobalTensor` 绑 GM、再循环搬入计算搬出。

本课练习共 7 条测试。请在 `kernel.cpp` 中补全 `KernelAddCustom`：
- 保持签名 `Init(float* xGm, float* yGm, float* zGm, uint32_t totalLength, uint32_t tileLength)` 与 `Process()`；
- 按 8 元素（32B）切分多核（安全跳过 `blockLength == 0` 的空核），使用 `TQue<VECIN/VECOUT, 1>` 与 `DataCopy` 分 tile 完成 `z = x + y`，保证 `N = 65536` 时 UB 远低于 192 KiB 且不踩前后哨兵。
