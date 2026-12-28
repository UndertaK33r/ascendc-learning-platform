# 03｜CANN-Samples 融合标杆：MatmulLeakyReluCustom 矩阵与激活协同融合

在华为官方 `CANN-Samples` 中，从基础向量迈向高阶异构算子的分水岭，正是经典融合标杆 **`MatmulLeakyReluCustom`**。在 Transformer FFN 与 MoE 专家层里，矩阵乘（Matmul）后面几乎紧跟着反量化与逐元素激活（LeakyReLU / GeLU / SiLU）。

## 1. 为什么必须融合？算一笔 HBM 带宽账

把 `INT8 Matmul → 反量化 → LeakyReLU` 拆成两个独立 Kernel 串行调用，以 `4096 × 4096` 输出 `half`（占 **32,768 KiB**）为例：
- **分离调用**：Matmul 把整张 **32,768 KiB** 中间矩阵写回 HBM 并退出 → Host 再启动 LeakyReLU Kernel → Vector 把刚写出的 **32,768 KiB** 完整读回 UB 做激活再写出。**多付 1 次启动延迟 + 1 轮 65,536 KiB 额外 HBM 读写**，且整张大矩阵早已挤爆 L2 Cache。
- **1 AIC : 2 AIV 异构融合**：910B 采用 Cube（AIC）与 Vector（AIV）物理分离架构（1 个 AIC 配 2 个 AIV）。按 `16 × N` 切 Tile，通过仅占几 **KiB** 的 **2 槽环形工作区**边产边消——AIC 经 `Fixpipe(DEQF16)` 写完槽 `slot` 唤醒 AIV 后立刻算下一块，2 个 AIV 对半分行做 LeakyReLU，实现 **MTE2 / MTE1 / Cube / Fixpipe / Vector / MTE3 六条流水全面重叠**！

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
  MTE2 读槽 ─► 立即 CrossCoreSetFlag(slot+2) 还槽             若 rb>=re：补发 CrossCoreSetFlag(slot+2) 防死锁!
  Vector: Cast(F32)→Relu/Mins/Muls/Add→Cast(F16)─► MTE3 写 GM
```

## 2. 正负分解实现全斜率 LeakyReLU（含负值 `alpha`）

LeakyReLU 定义为：$v \ge 0$ 时取 $v$，否则取 $\alpha v$。无需双张量逐元素 `Max`，只需把向量拆成非负部分 `pos = max(v, 0)` 与非正部分 `neg = min(v, 0)`，4 条基础指令即可零分支精确完成：

```cpp
Relu(posLocal, vLocal, cnt);            PipeBarrier<PIPE_V>(); // max(v, 0)
Mins(negLocal, vLocal, 0.0f, cnt);      PipeBarrier<PIPE_V>(); // min(v, 0)
Muls(negLocal, negLocal, alpha, cnt);   PipeBarrier<PIPE_V>(); // alpha * min(v, 0)
Add(vLocal, posLocal, negLocal, cnt);   PipeBarrier<PIPE_V>(); // pos + alpha * neg
```

对任意 $\alpha \le 1$（包括正斜率 `0.125`、退化 ReLU `0.0` 及**负斜率 `-0.25`**），该式与 $\max(v, \alpha v)$ 完全一致：例如 $v = -8, \alpha = -0.25 \implies \text{pos}=0, \text{neg}=-8, \alpha\cdot\text{neg}=+2, \text{out}=+2$。

## 3. 跨核同步三条铁律与 Fixpipe DEQF16 细节

1. **Fixpipe 随路反量化 `DEQF16`**：在 `L0C(int32) → GM(half)` 途中顺手乘 `dequantScale` 转 `half`，直接把 AIC→AIV 工作区流量砍半。注意 `deqScalar` 接收 **`float` 的 IEEE-754 位模式**（须用 `std::memcpy` 打包进 `uint64_t`），切忌写成 `static_cast<uint64_t>(dequantScale)`（`0.0625f` 会被截成 `0` 导致全零输出）。
2. **单行空子核防死锁**：当 `curRows == 1`（如 `M = 1` 或 `M = 33` 尾块），`halfRows = 1`，AIV0 拿 `[0, 1)`，**AIV1 拿空区间 `[1, 1)`（`rb >= re`）**。因为 AIC 的 `CrossCoreWaitFlag` 必须收齐**两个** AIV 的回执，空子核 AIV1 在 `continue` 前**必须补发 `CrossCoreSetFlag<2, PIPE_MTE2>(slot + FUSION_RING_SLOTS)`**，否则 AIC 永久死锁。
3. **槽位复用等待 + 循环末尾排空（drain）**：`S = FUSION_RING_SLOTS = 2` 时，AIC 在 `wave >= 2` 覆写旧槽前必须 `CrossCoreWaitFlag<2>(slot + 2)`；退出主循环后还须循环排空最后在途的 `drain = min(issued, 2)` 个回执，保证跨核信号 100% 对称。

![1 AIC : 2 AIV 环形工作区跨核同步协议与单行空子核漏发回执死锁反例](/media/diagrams/08-aic-aiv-ring-sync.svg)

## 4. 五级片上存储全池账本（`TILE_M=16, TILE_K=64, N=64`）

| 存储池 | 驻留张量 | 本配置占用 | 910B 单核上限 |
| :--- | :--- | :--- | :--- |
| **L1** | `a1 (16×64×1B)` + `b1 (64×64×1B)` | `5 KiB` | `512 KiB` |
| **L0A / L0B** | `a0 (1 KiB)` / `b0 (4 KiB)` | `1 KiB` / `4 KiB` | `64 KiB` / `64 KiB` |
| **L0C** | `c0 (16×64×4B INT32 累加)` | `4 KiB` | `256 KiB` |
| **UB (每 AIV)** | `inHalf(1)` + `v/pos/neg(6)` + `outHalf(1)` | `8 KiB` | `192 KiB` |

## 5. 本课实战练习

本课练习共 7 条测试。请在 `kernel.cpp` 补全 `RunMatmulLeakyRelu`：
- 基于 `AscendSim::LaunchMixAicAiv` 打通 AIC（`L1 → L0A/L0B → Mmad(initZero=(k0==0)) → Fixpipe(DEQF16)`）与 2×AIV（`Cast → Relu/Mins/Muls/Add → Cast(CAST_RINT)`）融合全链路；
- 正确实现 2 槽环形回绕等待、空子核补发回执防死锁与末尾 `drain`，通过五级存储池与跨核审计全绿检验。
