#!/usr/bin/env bash
# 构建判题镜像（含 Python 3.11 + numpy/pytest + g++ + 昇腾 910B 软仿真沙盒）。
#
# 只在以下情况下需要重新跑：
#   1) 第一次部署
#   2) 改了 Dockerfile 或 sandbox/ascend_sim/ 下的软仿真运行时/模板
# 普通改课程内容 **不需要** 重建镜像。
set -euo pipefail

cd "$(dirname "$0")"
IMAGE="${IMAGE:-learn-py:3.11}"

echo "==> 构建 ${IMAGE}（首次需要联网装 numpy/pytest 与 g++，之后走缓存）"
docker build -t "$IMAGE" .

echo "==> 自检 1/2：Python / numpy / g++ / ascend_sim 模块可用且断网运行正常"
docker run --rm --network none "$IMAGE" bash -lc '
  python3 -c "import numpy, sys, ascend_sim; print(\"python\", sys.version.split()[0], \"/ numpy\", numpy.__version__, \"/ ascend_sim OK\")"
  g++ --version | head -n 1
'

echo "==> 自检 2/2：在容器内编译运行全部 6 个昇腾 910B 实验室模板并校验 @@NPU_TRACE@@"
docker run --rm -i --network none --memory 384m --memory-swap 384m --pids-limit 128 "$IMAGE" python3 - <<'PY'
import glob, os, sys, ascend_sim

templates = sorted(glob.glob("/opt/ascend_sim/templates/*.cpp"))
assert len(templates) == 6, f"Expected 6 templates, found {len(templates)}"

all_ok = True
for tpl in templates:
    res = ascend_sim.compile_and_run_cpp(tpl, timeout=15)
    green, reasons = ascend_sim.check_trace_all_green(res["trace"])
    status = "OK" if (res["ok"] and green) else "FAIL"
    cyc = res["trace"]["cycles"]["total"] if res["trace"] else -1
    name = os.path.basename(tpl)
    rc = res["returncode"]
    ms = res["duration_ms"]
    print(f"  [{status}] {name} (rc={rc}, total_cycles={cyc}, ms={ms})")
    for line in res["stdout"].strip().splitlines():
        print(f"         {line}")
    if not res["ok"] or not green:
        all_ok = False
        if res["stderr"]:
            print("         STDERR:", res["stderr"])
        if reasons:
            print("         REASONS:", reasons)

if not all_ok:
    sys.exit(1)
print("  全部 6 个昇腾 910B 模板编译、对拍与硬件检查全绿！")
PY

echo "✅ 镜像就绪：$IMAGE"
