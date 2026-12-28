#!/usr/bin/env python3
"""第 61 课判题脚本：KernelAddCustom（Ascend C 910B 仿真沙盒）。"""
import json
import os
import re
import subprocess
import sys

INCLUDE_DIR = os.environ.get("ASCEND_SIM_INCLUDE", "/opt/ascend_sim/include")
TMP_DIR = "/work/.tmp" if os.path.isdir("/work/.tmp") else os.path.join(os.getcwd(), ".tmp")
os.makedirs(TMP_DIR, exist_ok=True)
RUNNER_SRC = os.path.join(TMP_DIR, "runner_61.cpp")
RUNNER_BIN = os.path.join(TMP_DIR, "runner_61")

HARNESS_CPP = r'''
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

#include "ascendc_sim.h"
#include "kernel.cpp"

using namespace AscendC;

static void emit_trace() {
    AscendSim::EmitTraceJSON();
    std::cout << std::flush;
}

static bool run_add_case(uint32_t N, uint32_t blocks, uint32_t tileLen,
                         const std::vector<float>& x, const std::vector<float>& y,
                         bool checkCanary, std::string& err) {
    const uint32_t pad = checkCanary ? 64u : 0u;
    const float CANARY = -987654.25f;
    std::vector<float> zBuf(N + 2u * pad, CANARY);
    if (!checkCanary) {
        std::fill(zBuf.begin(), zBuf.end(), -123.5f);
    }
    std::vector<float> xCopy = x;
    std::vector<float> yCopy = y;

    AscendSim::Reset();
    AscendSim::LaunchVector(blocks, [&]() {
        KernelAddCustom op;
        op.Init(xCopy.data(), yCopy.data(), zBuf.data() + pad, N, tileLen);
        op.Process();
    });

    if (checkCanary) {
        for (uint32_t i = 0; i < pad; ++i) {
            if (zBuf[i] != CANARY) {
                std::ostringstream os;
                os << "前哨兵 z[-" << (pad - i) << "] 被踩踏：期望 " << CANARY << "，实际 " << zBuf[i];
                err = os.str();
                return false;
            }
            if (zBuf[pad + N + i] != CANARY) {
                std::ostringstream os;
                os << "后哨兵 z[N+" << i << "] 被踩踏：期望 " << CANARY << "，实际 " << zBuf[pad + N + i];
                err = os.str();
                return false;
            }
        }
    }

    for (uint32_t i = 0; i < N; ++i) {
        float want = x[i] + y[i];
        float got = zBuf[pad + i];
        if (!std::isfinite(got) || std::fabs(got - want) > 1e-5f) {
            std::ostringstream os;
            os << "下标 " << i << " 不一致：x=" << x[i] << ", y=" << y[i]
               << ", 期望 " << want << ", 实际 " << got;
            err = os.str();
            return false;
        }
    }
    return true;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "missing case name\n";
        return 1;
    }
    std::string cname = argv[1];
    std::string err;
    bool ok = false;

    if (cname == "basic_single") {
        uint32_t N = 256;
        std::vector<float> x(N), y(N);
        for (uint32_t i = 0; i < N; ++i) {
            x[i] = static_cast<float>(i) * 0.5f;
            y[i] = static_cast<float>(N - i) * 0.25f;
        }
        ok = run_add_case(N, 1, 256, x, y, false, err);
    } else if (cname == "multi_core") {
        uint32_t N = 1024;
        std::vector<float> x(N), y(N);
        for (uint32_t i = 0; i < N; ++i) {
            x[i] = static_cast<float>((i * 7) % 101) - 50.0f;
            y[i] = static_cast<float>((i * 13) % 89) * 0.125f;
        }
        ok = run_add_case(N, 4, 256, x, y, false, err);
    } else if (cname == "multi_tile") {
        uint32_t N = 8192;
        std::vector<float> x(N), y(N);
        for (uint32_t i = 0; i < N; ++i) {
            x[i] = static_cast<float>(i % 257) * 0.25f - 32.0f;
            y[i] = static_cast<float>((i * 3) % 193) * 0.5f - 48.0f;
        }
        ok = run_add_case(N, 4, 256, x, y, false, err);
    } else if (cname == "neg_frac") {
        uint32_t N = 512;
        std::vector<float> x(N), y(N);
        for (uint32_t i = 0; i < N; ++i) {
            if (i % 4 == 0) { x[i] = 0.0f; y[i] = 0.0f; }
            else if (i % 4 == 1) { x[i] = -128.75f; y[i] = 128.75f; }
            else if (i % 4 == 2) { x[i] = -static_cast<float>(i) * 0.0625f; y[i] = -0.125f; }
            else { x[i] = 1024.5f; y[i] = -0.5f; }
        }
        ok = run_add_case(N, 2, 128, x, y, false, err);
    } else if (cname == "uneven_blocks") {
        // 512 floats = 64 blocks of 32B across 3 cores -> 22, 21, 21 blocks (176, 168, 168)
        // Plus 16 floats across 8 cores -> 2 active cores, 6 idle cores (blockLength == 0)
        {
            uint32_t N = 512;
            std::vector<float> x(N), y(N);
            for (uint32_t i = 0; i < N; ++i) {
                x[i] = static_cast<float>(i) * 0.5f - 100.0f;
                y[i] = static_cast<float>(i % 17) * 1.25f;
            }
            ok = run_add_case(N, 3, 64, x, y, false, err);
        }
        if (ok) {
            uint32_t N = 16;
            std::vector<float> x(N), y(N);
            for (uint32_t i = 0; i < N; ++i) {
                x[i] = static_cast<float>(i) + 1.0f;
                y[i] = static_cast<float>(i) * 2.0f;
            }
            ok = run_add_case(N, 8, 8, x, y, false, err);
        }
    } else if (cname == "large_ub_tque") {
        // 65536 floats = 256 KiB per array; 2 cores -> 128 KiB per array (384 KiB total if untiled > 192 KiB UB!)
        uint32_t N = 65536;
        std::vector<float> x(N), y(N);
        for (uint32_t i = 0; i < N; ++i) {
            x[i] = static_cast<float>((i * 5) % 97) * 0.25f;
            y[i] = static_cast<float>((i * 11) % 83) * -0.25f;
        }
        ok = run_add_case(N, 2, 512, x, y, false, err);
    } else if (cname == "canary_relaunch") {
        uint32_t N = 1536;
        std::vector<float> x(N), y(N);
        for (uint32_t i = 0; i < N; ++i) {
            x[i] = static_cast<float>(i) * 0.125f;
            y[i] = -static_cast<float>(i % 31) * 0.5f;
        }
        ok = run_add_case(N, 4, 128, x, y, true, err);
        if (ok) {
            for (uint32_t i = 0; i < N; ++i) x[i] += 10.0f;
            ok = run_add_case(N, 3, 256, x, y, true, err);
        }
    } else {
        err = "unknown case: " + cname;
    }

    emit_trace();
    if (ok) {
        std::cout << "CASE_OK\n";
        return 0;
    }
    std::cout << "CASE_ERR|" << err << "\n";
    return 2;
}
'''

COMPILE_ERR = None
LAST_TRACE = None
PASSED = 0
TOTAL = 0


def compile_kernel():
    global COMPILE_ERR
    with open(RUNNER_SRC, "w", encoding="utf-8") as f:
        f.write(HARNESS_CPP)
    cmd = [
        "g++", "-std=c++17", "-O2",
        f"-I{INCLUDE_DIR}", "-I.",
        RUNNER_SRC, "-o", RUNNER_BIN,
    ]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=25)
    if p.returncode != 0:
        lines = [ln for ln in (p.stderr + "\n" + p.stdout).splitlines() if ln.strip()]
        COMPILE_ERR = " ; ".join(lines[:6])


def extract_trace(text):
    trace_line = None
    trace_obj = None
    for ln in text.splitlines():
        s = ln.strip()
        if s.startswith("@@NPU_TRACE@@"):
            trace_line = s
            payload = s[len("@@NPU_TRACE@@"):].strip()
            if payload:
                try:
                    trace_obj = json.loads(payload)
                except json.JSONDecodeError:
                    trace_obj = None
    return trace_line, trace_obj


def check_trace_health(obj, require_active_pipes=False, ub_limit=196608):
    if not isinstance(obj, dict):
        return
    checks = obj.get("checks") or {}
    for key, label in (
        ("memory_ok", "片上存储容量检查"),
        ("align_ok", "32B 对齐检查"),
        ("sync_ok", "流水线同步检查"),
        ("crosscore_ok", "跨核同步检查"),
    ):
        if checks.get(key) is False:
            haz = obj.get("hazards") or []
            detail = f" ({haz[0]})" if haz else ""
            raise AssertionError(f"仿真器 {label} 未通过 ({key}=false){detail}")
    hazards = obj.get("hazards") or []
    if hazards:
        raise AssertionError(f"仿真器检测到硬件冒险: {hazards[0]}")
    mem = obj.get("memory") or {}
    ub = mem.get("UB") or {}
    ub_used = ub.get("used", 0)
    if ub_used > ub_limit:
        raise AssertionError(f"UB 峰值 {ub_used} B 超过 910B 上限 {ub_limit} B")
    if require_active_pipes:
        if ub_used <= 0:
            raise AssertionError("UB 使用量为 0，请通过 TPipe/TQue 与 DataCopy 将数据搬入 UB 计算")
        cyc = obj.get("cycles") or {}
        for p in ("mte2", "vector", "mte3"):
            if cyc.get(p, 0) <= 0:
                raise AssertionError(f"流水线 {p.upper()} 周期为 0，请走完整 CopyIn(MTE2)→Compute(Vector)→CopyOut(MTE3)")


def run_case(case_name, check_tque=False):
    global LAST_TRACE
    if COMPILE_ERR is not None:
        raise AssertionError(f"编译失败: {COMPILE_ERR}")
    p = subprocess.run([RUNNER_BIN, case_name], capture_output=True, text=True, timeout=15)
    combined = p.stdout + "\n" + p.stderr
    tline, tobj = extract_trace(combined)
    if tline:
        LAST_TRACE = tline
    if p.returncode != 0:
        for ln in combined.splitlines():
            if ln.startswith("CASE_ERR|"):
                raise AssertionError(ln[len("CASE_ERR|"):])
        snippet = " ; ".join(ln.strip() for ln in combined.splitlines() if ln.strip() and not ln.startswith("@@NPU_TRACE@@"))
        raise AssertionError(f"运行异常(exit={p.returncode}): {snippet[:260]}")
    if "CASE_OK" not in p.stdout:
        raise AssertionError("未收到 CASE_OK 标记")
    if tobj is not None:
        check_trace_health(tobj, require_active_pipes=check_tque)
    if check_tque:
        src = open("kernel.cpp", encoding="utf-8").read()
        assert "TQue" in src and "DataCopy" in src, "kernel.cpp 需使用 TQue 队列与 DataCopy 搬运"
        assert tline is not None and tobj is not None, "未解析到合法的 @@NPU_TRACE@@ 硬件追踪 JSON"


def run(name, fn):
    global PASSED, TOTAL
    TOTAL += 1
    try:
        fn()
    except Exception as exc:
        print(f"[FAIL] {name} | {exc}")
    else:
        PASSED += 1
        print(f"[PASS] {name}")


compile_kernel()

run("单核基础向量加法 (N=256, 1 核)", lambda: run_case("basic_single"))
run("多核并行切分加法 (N=1024, 4 核)", lambda: run_case("multi_core"))
run("多 Tile 循环流水 (N=8192, tile=256)", lambda: run_case("multi_tile"))
run("负数、零值与小数精确对拍", lambda: run_case("neg_frac"))
run("非整除 32B 块多核切分与空核保护 (3 核 / 8 核)", lambda: run_case("uneven_blocks"))
run("大张量 UB 合规 (<192 KiB) 与 TQue 流水追踪 (N=65536)", lambda: run_case("large_ub_tque", check_tque=True))
run("输出前后哨兵防越界与连续重置复跑", lambda: run_case("canary_relaunch"))

print(f"结果：{PASSED}/{TOTAL} 通过")
if LAST_TRACE:
    print(LAST_TRACE)
sys.exit(0 if PASSED == TOTAL else 1)
