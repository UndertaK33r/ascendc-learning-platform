# Ascend C & CANN 8.5.0 交互式实训平台

这是一个面向昇腾 Ascend C 算子开发的单二进制交互式学习平台，已全面统一使用华为官方 **CANN 8.5.0 Toolkit**（`tikicpulib::Ascend910B1` + `bisheng` + `Ascend910B1 camodel` + `msprof op simulator`）。收录 **Ascend C 算子实战**（`00–09`）与 **Ascend C 进阶与工程**（5 课）共 **15 节课程**，其中包含 **13 道可运行的编码与分析练习**以及 **6 套官方双模算子实验样板**。

## 主要功能

- **官方 CANN 8.5.0 双引擎仿真沙箱**：通过 `sandbox/build_cann_cpu.sh` 构建 `cann-cpu-sim:8.5.0` 镜像（ARM64 离线封装官方 Toolkit），支持在网页内直接编译并运行真实 `kernel_operator.h` 算子代码，切换「官方 CPU 孪生（`tikicpulib::Ascend910B1`）」多核多用例对拍与「官方 `camodel`（`bisheng` + `msprof op simulator --core-id=0`）」真实硬件指令流水采集（`MTE2 / MTE1 / Cube / Fixpipe / Vector / MTE3`）。
- **渐进式课程体系与自测**：Vue 3 + TypeScript 前端静态资源通过 `go:embed` 内嵌在 Go 单二进制中，支持离线 KaTeX 公式渲染、SVG 架构图缩放预览、可折叠目录、课后自测与代码审视题。测试面板展示脱敏后的用例名与输入概要，服务端不向前端下发 `tests.py` 与期望答案；编辑器支持基础模板 Diff 对比与全屏纯净编码模式。
- **升级版流式 AI 伴学助教**：兼容 OpenAI Chat Completions 接口，支持：
  - 一键拉取上游 `/models`（404 自动回退 `/v1/models`）与对话中途切换模型（亦支持手动输入）；
  - 可配置的思考强度 `reasoning_effort`（`默认 / low / medium / high`），显式开启时自动省略 `temperature`；
  - 可配置上下文窗口（`32K / 64K / 128K / 200K`，默认 `128K`）与日志头尾保留截断；
  - 右侧**可停靠并排、可拖拽调宽（360px–760px）**面板，也可切换浮层抽屉或全屏工作台；会话记录持久化至服务端 `data/chats.json`（已加入 `.gitignore`）。
- **界面体验**：支持浅色、护眼暖纸与暗色三种主题，支持 `⌘K` 全局跳转与 `⌘J` 唤起 AI 面板。

## 课程目录

### Ascend C 算子实战（00–09）
0. `00｜CANN 算子学习路线与官方资料索引`（`60-cann-roadmap-and-resources`）
1. `01｜最小可运行算子骨架：单核 AddCustom、GM/UB 与 TQue 三级流水`（`61-ascendc-first-vector-op`）
2. `02｜Tiling 结构体与多核切分：32B 对齐分核、空核保护与分块循环`（`62-ascendc-multicore-tiling`）
3. `03｜双缓冲流水与 TBuf 临时缓冲：对齐输入的 LeakyReLU`（`62-ascendc-tiling-and-ub`）
4. `04｜非 32B 对齐尾块与 DataCopyPad：越界防护与多项式逼近`（`71-samples-kernel-launch-tiling`）
5. `05｜多类型转换、行归约 ReduceMax 与 V_S/S_V 跨流水同步`（`63-ascendc-vector-reduce-quant`）
6. `06｜两趟 UB 归约与缓冲复用：Safe Softmax 原理与 RMSNorm`（`72-samples-vector-softmax-layernorm`）
7. `07｜进入 AIC Cube 矩阵计算：L1/L0/L0C 与 MatmulImpl`（`64-ascendc-cube-matmul-fixpipe`）
8. `08｜AIC 与 AIV 两阶段融合：Cube 矩阵乘接 Vector 后处理`（`73-samples-matmul-leakyrelu-fusion`）
9. `09｜分块 Online Softmax：FlashAttention UB 驻留与因果掩码`（`74-samples-flash-attention-tiling`）

### Ascend C 进阶与工程
1. `05｜msprof 性能剖析与 Roofline：看懂 aic_mte2 / pipe_time 与瓶颈定位`（`65-ascendc-profiling-roofline`）
2. `06｜算子调试、精度对拍与工程化：CPU 调测、0xA5 脏内存与双门限误差标准`（`66-ascendc-debug-and-testing`）
3. `08｜CANN 社区版最新官方开发指南精读：SIMD/SIMT、API 分级与全工具链`（`68-cann-official-guide-deep`）
4. `05｜CANN-Samples 工程最佳实践：动态 Shape、TilingKey 分发与算子工程化交付`（`75-samples-dynamic-shape-best-practices`）
5. `07｜CANN 算子岗求职面试冲刺：高频深挖、项目讲法与白板推导`（`67-cann-interview-deep-dive`）

## 快速开始

### 环境要求
- Go 1.22 及以上。仓库已包含打包后的 `web/dist/`，仅启动服务无需安装 Node.js。
- Node.js 18 及以上，仅在修改前端代码后重新构建时需要。
- Docker，可选，用于启用在线判题与官方 CANN 8.5.0 仿真沙箱。未构建镜像时仍可阅读全部讲义、图表并完成自测与审视题。

### 启动步骤

```bash
git clone https://github.com/UndertaK33r/ascendc-learning-platform.git
cd ascendc-learning-platform
./run.sh
```

浏览器打开 `http://127.0.0.1:8789`。

### 构建沙箱镜像

```bash
# 1. 官方 CANN 8.5.0 双引擎镜像（Ascend C 课程与 910B 实验室必需）
./sandbox/build_cann_cpu.sh

# 2. Python 判题镜像（进阶分析类 Python 练习必需）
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
├── content/          # 15 节公开 CANN 课程与官方练习脚本
├── media/diagrams/   # SVG 架构图
├── sandbox/          # 官方 CANN 8.5.0 镜像构建、判题辅助与 6 套实验样板
├── frontend/         # Vue 3 + TypeScript + Vite 前端源码
├── web/dist/         # 供 Go embed 的前端静态产物
├── *.go              # Go 服务端源码与单元测试
└── run.sh            # 启动与可选重建脚本
```
