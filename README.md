# Ascend C & CANN-Samples 交互式实训平台

这是一个面向昇腾 Ascend C 算子开发的单二进制交互式学习平台，收录了 **CANN 新手成长** 与 **CANN-Samples 实战** 两个模块的 15 节课程，其中包含 12 节可运行的编码与分析练习。平台提供基于 Docker 的 Ascend 910B 仿真沙箱、硬件流水线轨迹面板以及可选的流式 AI 伴学助教。

## 主要功能

- **讲义阅读与自测**：Vue 3 与 TypeScript 前端静态资源通过 `go:embed` 内嵌在 Go 单二进制中，支持离线 KaTeX 公式渲染、14 张 SVG 架构图缩放预览、可折叠目录、课后自测与代码审视题。
- **在线编码与测试用例展示**：支持经典分屏、专注讲义和专注编码三种布局。测试面板在运行前后均展示脱敏后的用例名与输入概要，服务端不向前端下发 `tests.py` 与期望答案；编辑器支持默认对比基础模板的 Diff 视图与全屏纯净编码模式。
- **Ascend 910B 仿真沙箱**：使用 `sandbox/build.sh` 构建镜像后，可以在网页内直接编译并运行 C++17 / Ascend C 算子代码，查看六项硬件审计状态、L1/L0A/L0B/L0C/UB 五区独立水位、`TBuf/TQue` 明细表、六泳道甘特图以及核内数据通路。
- **可选 AI 伴学助教**：兼容 OpenAI Chat Completions 接口，支持多轮流式输出与服务端会话持久化。配置保存在本地 `data/config.json`，已加入 `.gitignore`。
- **界面体验**：支持浅色、护眼暖纸与暗色三种主题，支持 `⌘K` 全局跳转。

## 课程目录

### CANN 新手成长
1. `00｜CANN 算子学习路线与公开资料整理`（`60-cann-roadmap-and-resources`）
2. `01｜第一个 Ascend C 算子：AddCustom 与三级流水`（`61-ascendc-first-vector-op`）
3. `02｜Host Tiling、双缓冲与非对齐尾块处理`（`62-ascendc-tiling-and-ub`）
4. `03｜进阶向量算子：反量化、行归约与广播`（`63-ascendc-vector-reduce-quant`）
5. `04｜Cube 矩阵乘、Fixpipe 与异构跨核协作`（`64-ascendc-cube-matmul-fixpipe`）
6. `05｜性能剖析与 Roofline 模型：msprof 指标与瓶颈定位`（`65-ascendc-profiling-roofline`）
7. `06｜算子调试与精度验证：脏内存探针、双门限与边界用例`（`66-ascendc-debug-and-testing`）
8. `07｜算子开发高频原理推导与技术复盘`（`67-cann-interview-deep-dive`）
9. `08｜CANN 社区版开发指南导读：编程模型、API 分级与工具链`（`68-cann-official-guide-deep`）

### CANN-Samples 实战
1. `00｜CANN-Samples 样例仓库结构与学习路线`（`70-cann-samples-map`）
2. `01｜核函数拉起与多项式算子：KernelLaunch 与 SinhApprox`（`71-samples-kernel-launch-tiling`）
3. `02｜归约类向量算子：Safe Softmax 与 RMSNorm 两趟归约`（`72-samples-vector-softmax-layernorm`）
4. `03｜矩阵乘与激活融合：MatmulLeakyReluCustom 的异构协同`（`73-samples-matmul-leakyrelu-fusion`）
5. `04｜分块注意力算子：FlashAttentionScore 与 Online Softmax`（`74-samples-flash-attention-tiling`）
6. `05｜动态形状算子工程化：TilingKey、控核与 aclnn 工作区`（`75-samples-dynamic-shape-best-practices`）

## 快速开始

### 环境要求
- Go 1.22 及以上。仓库已包含打包后的 `web/dist/`，仅启动服务无需安装 Node.js。
- Node.js 18 及以上，仅在修改前端代码后重新构建时需要。
- Docker，可选，用于启用在线判题与 Ascend 910B 仿真沙箱。未构建镜像时仍可阅读全部讲义、图表并完成自测与审视题。

### 启动步骤

```bash
git clone https://github.com/UndertaK33r/ascendc-learning-platform.git
cd ascendc-learning-platform
./run.sh
```

浏览器打开 `http://127.0.0.1:8789`。

如需构建 910B 仿真沙箱镜像：

```bash
./sandbox/build.sh
```

如需修改前端代码并重新打包：

```bash
cd frontend && npm install && cd ..
./run.sh --rebuild
```

或使用热更新开发模式，Vite 会将 `/api` 与 `/media` 代理到 `127.0.0.1:8789`：

```bash
./run.sh                   # 终端 1
cd frontend && npm run dev # 终端 2
```

## 目录结构

```text
.
├── content/          # 15 节课程内容与练习脚本
├── media/diagrams/   # 14 张 SVG 架构图
├── sandbox/          # 910B 仿真沙箱 Dockerfile 与模拟头文件
├── frontend/         # Vue 3 + TypeScript + Vite 前端源码
├── web/dist/         # 供 Go embed 的前端静态产物
├── *.go              # Go 服务端源码与单元测试
└── run.sh            # 启动与可选重建脚本
```
