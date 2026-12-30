# Ascend C 算子学习平台

这是一个面向昇腾 Ascend C 算子开发的本地交互式学习平台，收录 15 节公开课程与 13 道练习，涵盖单核基础骨架、多核 Tiling、双缓冲、非对齐尾块、行归约、Cube 矩阵乘、两阶段融合以及分块 Online Softmax 等内容。平台前端使用 Vue 3 与 TypeScript 构建并内嵌于 Go 服务中，算子运行与仿真统一接入官方 CANN 8.5.0 工具链，同时支持 CPU 孪生对拍与 camodel 行为仿真。

## 启动方式

运行前需要安装 Go 1.24 或更高版本；如需在线运行代码和算子仿真，另需安装 Docker 并构建对应镜像。

```bash
git clone https://github.com/UndertaK33r/ascendc-learning-platform.git
cd ascendc-learning-platform
./sandbox/build_cann_cpu.sh   # 构建官方 CANN 8.5.0 仿真镜像
./sandbox/build.sh            # 构建 Python 判题镜像
./run.sh                      # 启动服务，默认监听 http://127.0.0.1:8789
```

修改前端源码后可执行 `./run.sh --rebuild` 重新构建。若仅阅读讲义与完成自测，无需构建 Docker 镜像。可选的 AI 助教配置保存在本地 `data/config.json` 中，可在页面设置里填写 OpenAI 兼容接口并拉取可用模型。

## 目录结构

```text
cmd/server/      启动入口
internal/server/ 服务端实现与单元测试
web/             内嵌前端静态产物
frontend/        Vue 3 前端源码
content/         15 节 Ascend C 课程与练习脚本
sandbox/         判题与官方 CANN 8.5.0 仿真镜像配置
media/           课程配图
```
