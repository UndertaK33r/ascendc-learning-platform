# 00｜CANN 算子学习路线与公开资料整理

本课整理 CANN 与 Ascend C 相关的官方文档、开源仓库、免费算力渠道以及配套课程的学习顺序。对于刚开始接触昇腾算子开发的同学，建议先了解核心能力要求，再按阶段结合代码练习逐步推进，避免过早陷入零散的 API 细节。

## 一、目标岗位与能力要求

CANN 算子开发与异构计算性能优化岗位主要集中在三类团队：首先是华为计算产品线与海思，相关校招入口见[华为校招官网](https://career.huawei.com)，通常对应 ICT 产品与解决方案下的计算产品线；其次是互联网大模型算子与推理团队，例如[字节 AI 算力基础设施](https://jobs.bytedance.com/campus/position/7664443138685667637/detail)、[阿里云](https://careers.aliyun.com/off-campus/position-detail?positionId=100012603001&lang=zh)与[腾讯招聘](https://careers.tencent.com)；最后是沐曦、壁仞、燧原、寒武纪等国产 AI 芯片公司。

| 档位 | 核心能力要求 | 自查标准 |
| --- | --- | --- |
| 必备 | 现代 C/C++、算法机考、体系结构基础、达芬奇 AIC/AIV 分离架构、Ascend C Tiling 与经典算子原理 | 合上文档能够画出 910B 片上存储结构与主要流水线，机考能稳定完成中等难度题目 |
| 进阶 | `msprof op` 与仿真器性能归因、`msSanitizer` 调试、官方开源算子库与 CATLASS 阅读、Triton 或 CUDA 对照 | 能给出基线、瓶颈指标、修改方案以及精度和性能对比记录，并能解释失败的尝试 |
| 常见误区 | 仅依赖工具生成代码却无法解释同步与内存容量、按纯业务后端思路准备、简历只写竞赛奖项而无量化口径 | 写进简历的每项优化都应能经受多层技术追问 |

![昇腾 910B 达芬奇分离架构：1 AIC : 2 AIV、五级片上存储与 7 条异步流水线](/media/diagrams/01-davinci-910b-arch.svg)

## 二、公开资料分层整理

近年来 CANN 的核心算子库已逐步迁往 GitCode 的 `cann` 组织。当前学习应以 Ascend C 与 CANN 8.x/9.x 体系为主，不再把时间花在旧版 TBE 上。

| 阶段 | 类型 | 入口链接 | 使用建议 |
| --- | --- | --- | --- |
| 入门起步 | 官方文档 | [CANN 社区版 Ascend C 指南](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/latest/programug/Ascendcopdevg/docs/zh/guide) · [昇腾文档中心](https://www.hiascend.com/document) · [Ascend C 9.0 开发指南](https://www.hiascend.com/document/detail/zh/canncommercial/900/opdevg/Ascendcopdevg/atlas_ascendc_10_0001.html) · [CANN 9.1 总览](https://www.hiascend.com/document/detail/zh/canncommercial/910/overview/index.html) | 先通读编程模型、Tiling 与 CPU/NPU 孪生调试章节，其余部分按需检索 |
| 入门起步 | 样例与课程 | [Ascend/samples](https://gitee.com/ascend/samples) · [cann-samples](https://gitcode.com/cann/cann-samples) · [B 站「昇腾CANN」](https://space.bilibili.com/1190614918) · [昇腾学习中心](https://www.hiascend.com/developer/learning-center) | 结合训练营视频跑通 `AddCustom` 与基础 `MatmulCustom` |
| 算力环境 | 真机与仿真 | [华为开发者空间](https://developer.huaweicloud.com/space) · [OpenI 启智](https://openi.pcl.ac.cn) · [CANN 训练营](https://www.hiascend.com/developer/cann-camp) · [ModelArts](https://www.huaweicloud.com/product/modelarts) · [赛事专区](https://www.hiascend.com/developer/contests) | 优先通过开发者空间和 OpenI 申请免费算力；无卡时用 CPU 调试、`msSanitizer` 与指令仿真器先排除逻辑和流水问题 |
| 进阶源码 | 开源算子库 | [cann/ops-math](https://gitcode.com/cann/ops-math) · [cann/ops-nn](https://gitcode.com/cann/ops-nn) · [triton-ascend](https://github.com/Ascend/triton-ascend) · [Ascend/pytorch](https://gitee.com/ascend/pytorch) | 重点阅读 `op_host` 的切分逻辑、`op_kernel` 的同步与对齐，以及配套的 `golden.py` |
| 深化专题 | 融合与模板 | [ops-transformer](https://gitcode.com/cann/ops-transformer) · [cann/catlass](https://gitcode.com/cann/catlass) · [CATLASS 文档](https://catlass.readthedocs.io) · [vllm-ascend](https://github.com/vllm-project/vllm-ascend) · [cann-recipes-infer](https://gitcode.com/cann/cann-recipes-infer) | 对照精读 GroupedMatmul 与 FlashAttention，了解分层矩阵模板设计 |
| 调优复盘 | 工具与经验 | [msprof-analyze](https://github.com/Ascend/msprof-analyze) · [mstt 精度工具](https://gitee.com/ascend/mstt) · [作品集证据标准](https://github.com/open-infra-ai/open-infra-ai/blob/master/docs/portfolio-graduation-and-interview-proof.md) · [相关面经参考](https://www.nowcoder.com/discuss/899808901892239360) | 学会解读 `aic_mte2_ratio` 与 `trace.json`，用可复现数据整理项目经历 |

![CANN 社区版 Ascend C 算子端到端 6 步开发流程](/media/diagrams/02-cann-dev-workflow.svg)

## 三、十二周学习路线与本仓库课程对应

可以将本仓库的 15 节课程分为四个阶段逐步推进。第一阶段为第 1 至第 3 周，先完成 60 至 63 课，掌握 GM 与 UB 的数据流、Host Tiling、双缓冲、`DataCopyPad` 尾块搬运以及 `TBuf` 显式事件同步，同时开通云端算力环境，独立完成一个带尾块对齐和双缓冲的向量算子并通过 `msSanitizer` 检查。

第二阶段为第 4 至第 6 周，学习 64 至 66 课以及 68 课，理解 L1、L0A、L0B、L0C 五级片上存储、`Mmad` 与 `Fixpipe` 的配合方式、AIC 与双 AIV 的跨核同步、精度对拍以及官方工具链的使用，并对照 `ops-transformer` 手写一个带参考对拍的分块矩阵乘。

第三阶段为第 7 至第 9 周，进入 70 至 75 课的 CANN-Samples 实战，依次练习 `SinhApprox`、`RMSNorm`、`MatmulLeakyReluCustom`、`FlashAttentionScore` 与 `TilingKey` 动态分发，并借助 `msprof op` 或仿真器记录至少三轮有对照数据的优化实验。

第四阶段为第 10 至第 12 周，结合第 67 课梳理常见原理推导和项目表述方式，保持每周算法与 C++ 编码练习，整理一个结构清晰、数据可复现的算子作品集。

## 四、日常学习与代码审视习惯

日常阅读任何 Ascend C 代码前，建议先花十几分钟算清三笔账：单核分到的任务量、片上缓冲乘以双缓冲份数后的总字节数，以及单次 MTE2 搬运是否满足 32B 对齐和合理的连续长度。每周可以抽一次时间按固定顺序做静态检查，依次核对契约边界、指针与数据类型宽度、片上容量与对齐、同步信号配对、低精度舍入与溢出以及测试基准是否可证伪。每次尝试优化后都记录代码版本、假设、指标变化和取舍结论，这样沉淀下来的实证记录和失败复盘，比单纯堆砌概念更有说服力。
