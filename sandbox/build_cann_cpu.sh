#!/usr/bin/env bash
# 构建并自检华为官方 CANN 8.5.0 Toolkit arm64 CPU 孪生调试镜像（cann-cpu-sim:8.5.0）。
# 独立于教学平台软仿真镜像 learn-py:3.11，不修改 sandbox/Dockerfile。
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
IMAGE="${IMAGE:-cann-cpu-sim:8.5.0}"
CANN_VERSION="${CANN_VERSION:-8.5.0}"

echo "==> 构建 ${IMAGE}（CANN_VERSION=${CANN_VERSION}，原生 linux/arm64）"
docker build \
    --build-arg "CANN_VERSION=${CANN_VERSION}" \
    -f "${SCRIPT_DIR}/Dockerfile.cann-cpu" \
    -t "$IMAGE" \
    "$SCRIPT_DIR"

echo "==> 自检：断网运行官方 Ascend C (tikicpulib::Ascend910B1) add_custom CPU 孪生调试"
docker run --rm --network none \
    -v "${SCRIPT_DIR}/cann_cpu_demo:/work/demo:ro" \
    "$IMAGE" \
    bash -lc 'bash /work/demo/run_cpu.sh'

echo "✅ 官方 CANN CPU 仿真镜像就绪：${IMAGE}"
