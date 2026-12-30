# 00｜CANN 算子求职全景、全网精选资料库与 12 周成长路线

> 完整调研报告、30 道 6 模块高频真题库与简历改造模板见 `research/2026-12-cann-job-and-resources.md`。本课浓缩求职靶点、可点击资料表与 12 周执行路线，帮你把精力全押在面试真问的硬通货上。

## 一、目标岗位版图与能力分层

转向 **CANN 算子开发 / 异构计算性能优化**，核心目标分为三阵营：**华为计算产品线 / 海思**（[华为校招官网](https://career.huawei.com)，第一志愿 `ICT 产品与解决方案 → 计算产品线`）、**互联网大模型算子/推理组**（[字节 AI 算力基础设施](https://jobs.bytedance.com/campus/position/7664443138685667637/detail)、[阿里云](https://careers.aliyun.com/off-campus/position-detail?positionId=100012603001&lang=zh)、[腾讯招聘](https://careers.tencent.com)）以及**国产 AI 芯片厂**（沐曦 MACA、壁仞、燧原、寒武纪 BANG-C）。

| 档位 | 核心能力要求 | 校招自查红线 |
|---|---|---|
| **必备（过初筛与一面）** | 现代 C/C++、算法机考、体系结构（Cache/SIMD/Roofline）、达芬奇 AIC/AIV 分离与 Ascend C Tiling、经典算子原理（GEMM/Softmax/FlashAttention/A8W8） | 合书画出 910B 存储金字塔（L1 512 KiB / L0A&B 64 KiB / L0C 128 KiB / UB 192 KiB）与 7 条流水；机考稳定 Medium AC |
| **加分（拿 SP/SSP）** | `msprof op` / `simulator` 性能归因、`msSanitizer` 除虫、精读官方开源算子库与 CATLASS、双生态对照（Ascend C + Triton/CUDA） | 拿出“基线 → 瓶颈指标 → 改动 → 精度/性能对比”的 E3/E4 可复现证据，并能复盘失败尝试 |
| **避坑（高危踩坑）** | ❌ 只靠 AI 生成代码却讲不清同步/字节账本；❌ 按纯后端（Java/MySQL）思路备考；❌ 简历只写“获三等奖”无量化口径 | 写进简历的每条优化必须经得起 3 层技术追问 |

> **你的独特杠杆**：华为终端编解码性能优化实习沉淀的 **SIMD、访存对齐、Cache 局部性与 Profiler 闭环** 与 NPU 算子优化完全同源；叠加 **CANN 挑战赛赛区三等奖**（MoE A8W8 融合算子）真实战绩，内化透彻后极具竞争力。

![昇腾 910B 达芬奇分离架构：1 AIC : 2 AIV、五级片上存储与 7 条异步流水线](/media/diagrams/01-davinci-910b-arch.svg)

## 二、全网精选资料分层表（新手 → 进阶 → 专家）

> 2025–2026 年 CANN 核心算子库已开源至 **GitCode `cann` 组织**，请以 **Ascend C + CANN 8.x/9.x** 体系为主，不再投入旧版 TBE。

| 阶段 | 类型 | 核实入口（点击直达） | 精读与实战用法 |
|---|---|---|---|
| **新手起步** | 官方文档 | [CANN 社区版最新 Ascend C 指南](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/latest/programug/Ascendcopdevg/docs/zh/guide) · [昇腾文档中心](https://www.hiascend.com/document) · [Ascend C 开发指南 (9.0)](https://www.hiascend.com/document/detail/zh/canncommercial/900/opdevg/Ascendcopdevg/atlas_ascendc_10_0001.html) · [CANN 9.1 总览](https://www.hiascend.com/document/detail/zh/canncommercial/910/overview/index.html) | 先啃编程模型、Tiling 与 CPU/NPU 孪生调试三章，其余当字典按需检索 |
| **新手起步** | 样例与课程 | [Ascend/samples](https://gitee.com/ascend/samples) · [cann-samples](https://gitcode.com/cann/cann-samples) · [B 站「昇腾CANN」](https://space.bilibili.com/1190614918) · [昇腾学习中心](https://www.hiascend.com/developer/learning-center) | 1.5x 刷 CANN 训练营录播，跑通 `AddCustom` 与基础 `MatmulCustom` |
| **免费算力** | NPU & 仿真 | [华为开发者空间](https://developer.huaweicloud.com/space) · [OpenI 启智](https://openi.pcl.ac.cn) · [CANN 训练营](https://www.hiascend.com/developer/cann-camp) · [ModelArts](https://www.huaweicloud.com/product/modelarts) · [赛事专区](https://www.hiascend.com/developer/contests) | 开发者空间 + OpenI 领 910B 免费算力；无卡时用 CPU 孪生 + `msSanitizer` + `msprof op simulator` 查逻辑和流水气泡 |
| **进阶源码** | 生产级算子库 | [cann/ops-math](https://gitcode.com/cann/ops-math) · [cann/ops-nn](https://gitcode.com/cann/ops-nn) · [triton-ascend](https://github.com/Ascend/triton-ascend) · [Ascend/pytorch](https://gitee.com/ascend/pytorch) | 精读 `op_host`（Tiling/分核）+ `op_kernel`（流水/对齐）+ `test/golden.py` |
| **专家深水** | 融合与模板 | [ops-transformer](https://gitcode.com/cann/ops-transformer) · [cann/catlass](https://gitcode.com/cann/catlass)（[文档](https://catlass.readthedocs.io)） · [vllm-ascend](https://github.com/vllm-project/vllm-ascend) · [cann-recipes-infer](https://gitcode.com/cann/cann-recipes-infer) | 对照精读 GroupedMatmul / FlashAttention，掌握 CATLASS 白盒矩阵模板 |
| **调优与面经** | 工具与复盘 | [msprof-analyze](https://github.com/Ascend/msprof-analyze) · [mstt 精度工具](https://gitee.com/ascend/mstt) · [E0–E5 作品集标准](https://github.com/open-infra-ai/open-infra-ai/blob/master/docs/portfolio-graduation-and-interview-proof.md) · [华为海思面经](https://www.nowcoder.com/discuss/899808901892239360) | 学会读 `aic_mte2_ratio` / `trace.json`，按证据等级写简历 |

![CANN 社区版 Ascend C 算子端到端 6 步开发闭环](/media/diagrams/02-cann-dev-workflow.svg)

## 三、12 周路线与本平台课程联动

围绕 **2027 暑期实习** 与 **2028 秋招**，按四阶段串联平台三条课程线：

1. **W1–W3（筑基跑通）**：学完本课 `60` + **`61–67` 课（CANN 新手成长实战线）** 前半程，查漏补缺 `40–46` 入门课与 `27-roofline`。开通开发者空间/OpenI，独立手写 1 个带尾块对齐 + Double Buffer 的 Vector 融合算子，过 `msSanitizer` 零报错。
2. **W4–W6（决赛内化 + Matmul）**：精学 **`50–56` 课（决赛代码解剖 7 讲）**——吃透 `50` 黄金对拍、`51` 路由审视、`52` 任务游标、`53` L1/L0/UB 账本、`54` AIC-AIV 同步、`55` HalfC 精度边界与 `56` 六步审视；完成 `61–67` 后半程，对照 `ops-transformer` 手写 1 个带 Golden 对拍的 Tiled Matmul。
3. **W7–W9（msprof 证据 + 双生态）**：用 `msprof op` / `simulator` 做至少 **3 轮定向优化**并留存对比日志；精读 `catlass` 并用 `triton-ascend` 写对照核；补齐 `20–24`（KV Cache / FlashAttention / MoE / 量化），公开 1 个 E3/E4 级 GitHub/GitCode 算子作品集。
4. **W10–W12（简历、机考与冲刺）**：复盘 `10-jd-map`、`11-interview`、`34-project-resume` 与调研文档 **30 道高频真题**；每日 2 题 LeetCode Medium + 每周 2 次 C++/算子手撕，完成 3 轮模拟面并定稿简历。

## 四、每日学习与代码审视习惯

- **每日 1 笔硬件账本（15 分钟）**：看任何 Ascend C 代码前先手算三数——单核任务量、片上容量 × `BUFFER_NUM` 占几 KB、单次 MTE2 是否满足 32B/512B 对齐与 ≥16KB。
- **每周 1 次 6 步静态审视**：对照 `56-gmm-review-playbook` 逐项审视自己或 AI 写的代码：契约边界 → 类型指针宽度 → 片上容量与对齐 → 同步配对 → 低精度溢出 → 可证伪基准。
- **每次优化记一条实验日志**：记录 `Commit → 假设 → 指标变化（us / mte2_ratio / 误差）→ 留或弃`。真数据与失败复盘，是校招面试最有说服力的硬核证据。
