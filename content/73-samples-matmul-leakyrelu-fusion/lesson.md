# 03｜矩阵乘与激活融合：MatmulLeakyReluCustom 的异构协同

在第 64 课中，我们已经实现了基于 1 AIC 对 2 AIV 环形工作区的 `Matmul + Dequant` 基础协作。本课对照 `CANN-Samples` 中的经典融合样例 `MatmulLeakyReluCustom`，重点关注融合前后的 HBM 流量账本、兼容负斜率的向量化 LeakyReLU 分解方式，以及五级片上存储的完整占用核算。

## 1. 从 HBM 带宽账看为什么要融合

在 Transformer FFN 与 MoE 专家层中，矩阵乘后面通常紧接反量化与逐元素激活。如果将 `INT8 Matmul`、`反量化` 和 `LeakyReLU` 拆成独立核函数串行调用，以 `4096 × 4096` 的 `half` 输出为例，整张中间矩阵占 32,768 KiB。分离执行时，第一个核函数需要将这 32,768 KiB 写回 HBM 并退出，Host 再次启动激活核函数后，Vector 又要把刚写出的 32,768 KiB 完整读回 UB。这不仅增加了一次启动延迟，还额外产生了 65,536 KiB 的 HBM 往返流量，并且大矩阵容易冲刷 L2 缓存。

采用 1 AIC 对 2 AIV 融合方案后，计算按 `16 × N` 切分为小 tile，只通过占数 KiB 的 2 槽环形工作区边产边消。AIC 经 `Fixpipe(DEQF16)` 写完当前槽并通知下游后即可推进下一块，两个 AIV 对半分行执行 LeakyReLU，使 MTE2、MTE1、Cube、Fixpipe、Vector 和 MTE3 六条流水能够重叠执行。

![ND→NZ 分形排布转换与 Cube 矩阵乘 Fixpipe(DEQF16) 随路反量化全链路](/media/diagrams/07-nd2nz-fractal-cube.svg)

```text
  AIC (Cube 核，负责 tile = pair, pair+aicBlocks, ...)
    GM(A,B) ─MTE2─► L1(A1/B1) ─MTE1─► L0A/L0B ─Mmad─► L0C(INT32 累加)
                                                        │ Fixpipe(DEQF16 随路反量化)
                                                        ▼ 写 half 到环形槽 slot (0/1)
                                             CrossCoreSetFlag<2, PIPE_FIX>(slot)
                                                │                   │
       ┌────────────────────────────────────────┘                   └────────────────┐
       ▼ AIV0 (sub=0, 算 [0, halfRows))                              ▼ AIV1 (sub=1, 算 [halfRows, curRows))
  CrossCoreWaitFlag<2>(slot)                                  CrossCoreWaitFlag<2>(slot)
  MTE2 读槽 ─► 立即 CrossCoreSetFlag(slot+2) 还槽             若 rb>=re：补发 CrossCoreSetFlag(slot+2)
  Vector: Cast(F32)→Relu/Mins/Muls/Add→Cast(F16)─► MTE3 写 GM
```

## 2. 用正负分解实现支持负斜率的 LeakyReLU

LeakyReLU 的定义为：当 $v \ge 0$ 时取 $v$，否则取 $\alpha v$。在不引入逐元素分支和双张量 `Max` 的前提下，可以先把输入拆成非负部分 `pos = max(v, 0)` 和非正部分 `neg = min(v, 0)`，再用四条基础向量指令完成：

```cpp
Relu(posLocal, vLocal, cnt);            PipeBarrier<PIPE_V>();
Mins(negLocal, vLocal, 0.0f, cnt);      PipeBarrier<PIPE_V>();
Muls(negLocal, negLocal, alpha, cnt);   PipeBarrier<PIPE_V>();
Add(vLocal, posLocal, negLocal, cnt);   PipeBarrier<PIPE_V>();
```

对于任意 $\alpha \le 1$，包括正斜率 `0.125`、退化为 ReLU 的 `0.0` 以及负斜率 `-0.25`，该表达式都与 $\max(v, \alpha v)$ 等价。例如当 $v = -8$、$\alpha = -0.25$ 时，得到 `pos = 0`、`neg = -8`、`alpha * neg = +2`，相加输出 `+2`。

## 3. 跨核同步与位编码回顾

与第 64 课一致，融合实现中仍需遵守三条约束：首先是 `Fixpipe(DEQF16)` 的 `deqScalar` 必须通过 `std::memcpy` 将 `float` 的 IEEE-754 位模式打包进 `uint64_t`，不能直接做整型转换。其次是当 `curRows == 1` 出现空子核 `rb >= re` 时，空子核在 `continue` 之前必须补发 `CrossCoreSetFlag<2, PIPE_MTE2>(slot + FUSION_RING_SLOTS)`，保证 AIC 能收齐两份回执。最后是 `wave >= 2` 覆写旧槽之前需要等待回执，主循环结束后还须排空最后 `min(issued, 2)` 个在途回执。

![1 AIC : 2 AIV 环形工作区跨核同步协议与单行空子核漏发回执死锁反例](/media/diagrams/08-aic-aiv-ring-sync.svg)

## 4. 五级片上存储容量明细

当取 `TILE_M = 16`、`TILE_K = 64`、`N = 64` 时，五级片上缓冲的实际占用如下：

| 存储池 | 驻留张量 | 当前占用 | 910B 单核上限 |
| --- | --- | --- | --- |
| L1 | `a1` 16×64×1B 与 `b1` 64×64×1B | 5 KiB | 512 KiB |
| L0A / L0B | `a0` 1 KiB 与 `b0` 4 KiB | 1 KiB / 4 KiB | 64 KiB / 64 KiB |
| L0C | `c0` 16×64×4B INT32 累加器 | 4 KiB | 256 KiB |
| UB 每 AIV | `inHalf` 1 KiB、`v/pos/neg` 6 KiB、`outHalf` 1 KiB | 8 KiB | 192 KiB |

## 5. 沙盒关键 API 签名速查

本课练习使用的核心 `ascendc_sim.h` 接口签名如下：

```cpp
AscendSim::LaunchMixAicAiv(aicBlocks, aicFn, aivFn);
void Mmad(const LocalTensor<int32_t>& c0, const LocalTensor<int8_t>& a0, const LocalTensor<int8_t>& b0, uint32_t m, uint32_t n, uint32_t k, bool initZero = true);
void Fixpipe(const GlobalTensor<OutT>& dst, const LocalTensor<int32_t>& c0, uint32_t m, uint32_t n, uint32_t dstStride, QuantMode_t qmode = QuantMode_t::NoQuant, uint64_t deqScalar = 0);
void Relu(const LocalTensor<T>& dst, const LocalTensor<T>& src, uint32_t count);
void Mins(const LocalTensor<T>& dst, const LocalTensor<T>& src, S scalar, uint32_t count);
void Muls(const LocalTensor<T>& dst, const LocalTensor<T>& src, S scalar, uint32_t count);
void Add(const LocalTensor<T>& dst, const LocalTensor<T>& src0, const LocalTensor<T>& src1, uint32_t count);
void Cast(const LocalTensor<DstT>& dst, const LocalTensor<SrcT>& src, RoundMode mode, uint32_t count);
```

## 6. 本课练习

本课练习共 7 条测试。请在 `kernel.cpp` 中补全 `RunMatmulLeakyRelu`，基于 `AscendSim::LaunchMixAicAiv` 连接 AIC 的 `L1 → L0A/L0B → Mmad → Fixpipe(DEQF16)` 与双 AIV 的 `Cast → Relu/Mins/Muls/Add → Cast(CAST_RINT)` 融合路径，并正确实现 2 槽环形回绕等待、空子核补发回执以及循环末尾排空。
