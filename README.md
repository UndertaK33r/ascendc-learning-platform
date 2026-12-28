# Ascend C & CANN-Samples 交互式实训平台

一个面向昇腾 **Ascend C** 算子开发学习的单二进制交互式实训平台，内置 **15 节系统化课程**（覆盖 **CANN 新手成长** 与 **CANN-Samples 实战** 两大模块，含 **12 节可运行编码/分析实训**）、**Ascend 910B 仿真沙箱**、**硬件流水线轨迹诊断面板** 以及 **可选的流式 AI 伴学助教**。

## 核心特性

- **交互式讲义与自测**：Vue 3 + TypeScript 前端内嵌于 Go 单二进制（`go:embed all:web/dist`），支持离线 KaTeX 公式渲染、14 张 SVG 架构图预览、可折叠目录、课后自测与代码审视挑战。
- **在线编码与输入用例展示**：经典分屏 / 专注讲义 / 专注编码三种布局；测试面板在运行前后均展示脱敏后的测试用例与输入概要（服务端绝不下发 `tests.py` 与期望输出），编辑器支持默认「对比基础模板」的 Diff 视图与纯净全屏编码模式。
- **Ascend 910B 隔离仿真沙箱**：通过 `sandbox/build.sh` 构建 Docker 镜像后，可直接在网页编译运行 Ascend C / C++17 算子代码，并在实验室与课程面板查看：
  - 六项硬件审计状态灯（编译状态 / 数值对拍 / 内存容量 / 32B 对齐 / 流水同步 / 跨核握手）
  - 片上 SRAM 五区独立水位（`L1 512 KiB` / `L0A 64 KiB` / `L0B 64 KiB` / `L0C 256 KiB` / `UB 192 KiB`）与 `TBuf/TQue` 明细表
  - 六泳道流水线甘特图（含刻度尺、重叠度与悬停详情）及达芬奇核内数据通路图
- **可选 AI 伴学助教**：兼容 OpenAI Chat Completions 协议（如 DeepSeek、通义等），支持多轮流式输出与服务端会话持久化（`data/chats.json`）。
- **浅色 / 护眼暖纸 / 暗色三主题**，支持 `⌘K` 全局快速跳转。

## 课程目录（共 15 课）

### CANN 新手成长（9 课）
1. `00｜CANN 算子求职全景、全网精选资料库与 12 周成长路线`（`60-cann-roadmap-and-resources`）
2. `01｜第一个 Ascend C 算子：AddCustom、GM/UB 与 CopyIn→Compute→CopyOut 三级流水`（`61-ascendc-first-vector-op`）
3. `02｜Host Tiling 与双缓冲实战：把 192 KiB UB 压榨到极限而不溢出`（`62-ascendc-tiling-and-ub`）
4. `03｜进阶 Vector 算子：Per-Token 反量化、ReduceMax 与 Brcb 广播`（`63-ascendc-vector-reduce-quant`）
5. `04｜迈入 Cube 矩阵世界：L1/L0/L0C、Mmad、Fixpipe 与 1 AIC : 2 AIV 协作`（`64-ascendc-cube-matmul-fixpipe`）
6. `05｜msprof 性能剖析与 Roofline：看懂 aic_mte2 / pipe_time 与瓶颈定位`（`65-ascendc-profiling-roofline`）
7. `06｜算子调试、精度对拍与工程化：CPU 调测、0xA5 脏内存与双门限误差标准`（`66-ascendc-debug-and-testing`）
8. `07｜CANN 算子岗求职面试冲刺：高频深挖、项目讲法与白板推导`（`67-cann-interview-deep-dive`）
9. `08｜CANN 社区版最新官方开发指南精读：SIMD/SIMT、API 分级与全工具链`（`68-cann-official-guide-deep`）

### CANN-Samples 实战（6 课）
1. `00｜CANN-Samples 官方仓全图鉴：从 AddCustom 到大模型融合算子`（`70-cann-samples-map`）
2. `01｜CANN-Samples 经典入门：KernelLaunch / Tiling 结构体与 SinhCustom 数学算子`（`71-samples-kernel-launch-tiling`）
3. `02｜CANN-Samples 高阶 Vector：Safe Softmax 数值稳定与 RMSNorm 两趟归约`（`72-samples-vector-softmax-layernorm`）
4. `03｜CANN-Samples 融合标杆：MatmulLeakyReluCustom 矩阵与激活协同融合`（`73-samples-matmul-leakyrelu-fusion`）
5. `04｜CANN-Samples 大模型经典：FlashAttentionScore 分块 Online Softmax 与 UB 驻留`（`74-samples-flash-attention-tiling`）
6. `05｜CANN-Samples 工程最佳实践：动态 Shape、TilingKey 分发与算子工程化交付`（`75-samples-dynamic-shape-best-practices`）

## 快速开始

### 环境要求
- **Go** `1.22+`（仓内已附带构建好的 `web/dist/` 静态资源，仅运行后端时无需 Node.js）
- **Node.js** `18+`（仅在修改前端代码后重新构建时需要）
- **Docker**（可选；启用在线代码判题与 910B 仿真沙箱时需要）

### 启动平台

```bash
git clone https://github.com/UndertaK33r/ascendc-learning-platform.git
cd ascendc-learning-platform
./run.sh
```

浏览器打开 `http://127.0.0.1:8789`。

### 构建 910B 仿真判题镜像（可选）

```bash
./sandbox/build.sh
```

未构建镜像时，平台仍可完整浏览讲义、架构图、课后自测与代码审视题。

### 配置 AI 助教（可选）

启动后点击左下角齿轮图标填写兼容 OpenAI 协议的 `Base URL`、`Model` 与 `API Key`（保存在本地 `data/config.json`，已加入 `.gitignore` 不会提交）。

### 前端开发与重新打包

```bash
# 重新构建前端并编译 Go 单二进制
cd frontend && npm install && cd ..
./run.sh --rebuild

# 或开启前端热更新（Vite 代理 /api 与 /media 到 127.0.0.1:8789）
./run.sh                  # 终端 1
cd frontend && npm run dev # 终端 2
```

## 目录结构

```text
.
├── content/          # 15 节课程内容（meta.json / lesson.md / quiz.json / review.json / exercise/）
├── media/diagrams/   # 14 张课程配套 SVG 架构图
├── sandbox/          # Ascend 910B 仿真沙箱 Dockerfile 与模拟头文件
├── frontend/         # Vue 3 + TypeScript + Vite 前端源码
├── web/dist/         # 打包后供 Go embed 的前端静态产物
├── *.go              # Go 服务端源码与单元测试
└── run.sh            # 一键启动与可选重建脚本
```
