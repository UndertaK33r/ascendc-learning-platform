# 判题沙箱镜像
#
# 提供装了 numpy/pytest 的 Python 环境以及 g++ + 昇腾 910B 软仿真沙盒（Ascend C 教学运行时），
# 让学生 Python 与 Ascend C 风格 C++17 算子代码都在隔离容器内编译运行。
# 显式钉版本，保证"昨天能过、今天也能过"。
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# 学习平台会用到的库就这几个；以后加库记得改这里并重新 build
# 国内直连 PyPI 很慢（实测拉一个索引页要 10s），默认走清华镜像。
# 换源：docker build --build-arg PIP_INDEX=https://pypi.org/simple .
ARG PIP_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple
RUN pip install --no-cache-dir -i "$PIP_INDEX" \
        numpy==2.0.2 \
        pytest==8.3.3

# 安装 C++17 编译器，支持容器内直接编译运行 Ascend C 软仿真算子
RUN apt-get update && \
    apt-get install -y --no-install-recommends g++ && \
    rm -rf /var/lib/apt/lists/*

# 安装昇腾 910B 教学级软仿真头文件、Python 辅助库与 6 个实验室模板
COPY ascend_sim /opt/ascend_sim

ENV PYTHONPATH=/opt/ascend_sim/py \
    CPLUS_INCLUDE_PATH=/opt/ascend_sim/include

WORKDIR /work
