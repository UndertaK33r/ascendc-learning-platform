# 07｜CANN 算子岗求职面试冲刺：高频深挖、项目讲法与白板推导

华为海思/计算产品线 CANN 算子岗及大厂 AI 芯片岗的面试，最爱抓着简历里的一个数字或一行代码连追三层到底层账本。这一课沉淀**五大白板深挖模板**、**坦诚零越级的项目讲法**和白板手算验算器。

## 一、五大高频白板推导题与追问漏斗

每题坚持**“一句结论 → 机制/公式 → 代价与边界”**三段式，提前准备到第三层追问：

### 1. 达芬奇架构 vs GPU CUDA 对照
| 维度 | 昇腾 910B（达芬奇架构） | NVIDIA GPU（CUDA） | 深挖破局点 |
|---|---|---|---|
| 计算核 | `1 AIC : 2 AIV` 分离核（Cube 矩阵 / Vector 后处理） | SM 内统一托管 CUDA Core + TensorCore | AIC→AIV 常经 GM 工作区交接，由此催生 `HalfC` |
| 片上存储 | 显式三级：`L1(512K) / L0A(64K) / L0B(64K) / L0C(128K) / UB(192K)` | `SharedMem` + 隐式 `L1/L2 Cache` | 省掉大面积 Cache 给确定性算力，分块复杂度前移给开发者 |
| 搬运同步 | 显式 `MTE1/2/3 + Fixpipe` 与 `HardEvent / CrossCoreSetFlag` | Warp 隐藏延迟 + 硬件记分牌 / `TMA+mbarrier` | 少一条事件即竞态或死锁，必给每块缓冲标清“最后读者” |

### 2. 手推 Tiling 与 192 KiB UB 双缓冲上限
对照 [[src:kernel.asc:29-38|910B 片上存储硬边界]]，白板四步秒算 Vector Tiling：
1. 核间切分：`block_elems = ceil(total_elems / num_cores)`，`active_cores = ceil(total_elems / block_elems)`；
2. 单槽预算：`slot_budget = ub_limit // (buffers * copies)`（双缓冲 `buffers=2`、3 份 `copies=3` → `32768 B`）；
3. **32B 向下取整对齐（最高频翻车点）**：`aligned_slot = (slot_budget // 32) * 32`，`max_tile_elems = aligned_slot // dtype_bytes`。若 `copies=5`，`196608 // 10 = 19660 B` 不向下对齐到 `19648 B`（`9824` FP16 元素），`DataCopy` 直接崩溃；
4. 尾块收口：`tile_elems = min(block_elems, max_tile_elems)`，`tile_num = ceil(block_elems / tile_elems)`，末块字节非 32B 倍数须用 `DataCopyPad`。

### 3. 1 AIC : 2 AIV 跨核死锁排查
对照 [[src:kernel.asc:550-563|1 AIC : 2 AIV 空子核握手]]：追问“为何前 4 个任务正常、第 5 个卡死？”——答 `SLOTS=4` 环形槽复用须收齐两个 AIV 回执；单行 `cols<=128` 时 `sub=1` 无活可干却漏发 `CrossCoreSetFlag`，第 5 槽复用槽 0 或末尾逆序 `drain`（回收最后 `min(issued, SLOTS)` 槽）必挂死。

### 4. `HalfC` 带宽减半与误差分析
对照 [[src:kernel.asc:45-64|HalfC 位移缩放]]：$|acc| \le 16384K$，取最小 `shift` 使上界 $\le 32768$，Fixpipe 随路乘 $2^{-\text{shift}}$（`(127-shift)<<23`）转 FP16 写 GM，AIV 乘回 $2^{+\text{shift}}$，工作区双程从 `8MN` 砍至 `4MN`。**二层追问**：BF16 仅 7 位尾数且指数宽，经 FP16 中转会叠加下溢与双窄格式误差故禁开；缓存 `weightScale` 必须用 `loadScale && (r == rb)` 守护防重复乘 $2^{\text{shift}}$。

![HalfC IEEE-754 位域对照与 Fixpipe/AIV 缩放全链路图](/media/diagrams/13-halfc-ieee754-precision.svg)

### 5. 串起 `libjxl`（−15% / −10%）与 CANN 的统一方法论
- 端侧 `libjxl`：剖析异构核负载失衡与访存等待，重划任务粒度取得 **−15% / −10%** 实测降延迟；
- 昇腾 CANN：面对 `groupList` 偏斜与 1:2 协作，复用同一套**“算存储/带宽账本 → `msprof` 找瓶颈 → 假设驱动与交错 A/B 否证（如 `stepM` 反例）→ 严守边界正确性”**闭环。

![昇腾 910B Roofline 性能屋顶模型与 msprof 计数器诊断图](/media/diagrams/09-msprof-roofline-model.svg)

## 二、简历项目 90 秒 / 10 分钟讲稿框架

**红线：绝不越级吹嘘未测结论、绝不假装逐行写过未吃透的细节**，而是拿出三张实打实的王牌：架构解剖、6 步审视清单与对抗性测试工程、以及 910B 实证/否证纪律。

- **90 秒版**：① 赛题与难点（910B 分组 A8W8、`groupList` 偏斜、工作区带宽瓶颈）；② 核心机制（手讲 `HalfC`、1:2 环形槽握手与 UB 账本）；③ 你的工程抓手（6 步 Review Checklist、`0xA5`+双门限+6 类边界、`stepM` 否证复盘）；④ 诚实界定离线验证与实机口径。
- **10 分钟版**：`1m` 角色与问题 → `2m` 硬件数据流与 Roofline → `2m` 最难正确性深挖（空子核死锁 / `r==rb`）→ `2m` 调试测试基建 → `2m` `stepM` 负结果复盘 → `1m` 与 `libjxl` 方法论贯通。

## 三、实战练习

本课练习共 8 条测试，在 `solution.py` 实现两个白板验算器：

1. `whiteboard_tiling_solver(total_elems, dtype_bytes, num_cores, ub_limit=196608, buffers=2, copies=3)`：校验正整数、`dtype_bytes in (1,2,4,8)`、`ub_limit >= 32` 且 `ub_limit // (buffers * copies) >= 32`（否抛 `ValueError`）。返回 `block_elems`、`active_cores`、`last_core_elems`、`max_tile_elems`（32B 向下对齐后除以 `dtype_bytes`）、`tile_elems = min(block_elems, max_tile_elems)`、`tile_num`、`last_tile_elems`、`ub_used_bytes = ceil(tile_elems*dtype_bytes/32)*32*buffers*copies`、`needs_tail_pad = (last_tile_elems*dtype_bytes) % 32 != 0`。
2. `estimate_cube_ai(M, K, N, in_bytes=1, out_bytes=2, peak_tflops=280.0, hbm_bw_gbs=1600.0)`：校验参数全 `> 0`（否抛 `ValueError`）。按白板单次 GEMM 计算 `flops = 2*M*K*N`、`bytes_moved = (M*K + K*N)*in_bytes + (M*N)*out_bytes`、`ai = flops / bytes_moved`、`ridge_point = (peak_tflops*1e12)/(hbm_bw_gbs*1e9)`、`is_compute_bound = ai >= ridge_point`（INT8→FP16 方阵满足 `AI = S/2`，`S >= 350` 过拐点）。

**面试口诀** 白板账本秒手算，死锁精度讲机理；证据分层绝不夸，负果复盘最加分。
