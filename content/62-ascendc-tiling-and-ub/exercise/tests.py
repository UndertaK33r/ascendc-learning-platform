#!/usr/bin/env python3
"""第 62 课判题脚本：Host Tiling + 双缓冲 + DataCopyPad（KernelLeakyRelu）。"""
import json
import os
import re
import subprocess
import sys

INCLUDE_DIR = os.environ.get("ASCEND_SIM_INCLUDE", "/opt/ascend_sim/include")
TMP_DIR = "/work/.tmp" if os.path.isdir("/work/.tmp") else os.path.join(os.getcwd(), ".tmp")
os.makedirs(TMP_DIR, exist_ok=True)
RUNNER_SRC = os.path.join(TMP_DIR, "runner_62.cpp")
RUNNER_BIN = os.path.join(TMP_DIR, "runner_62")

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

static bool run_leaky_case(uint32_t N, uint32_t blocks, float alpha, uint32_t maxTile,
                           const std::vector<float>& x, bool checkCanary, std::string& err) {
    const uint32_t pad = checkCanary ? 64u : 0u;
    const float CANARY = -777777.5f;
    std::vector<float> yBuf(N + 2u * pad, CANARY);
    if (!checkCanary) {
        std::fill(yBuf.begin(), yBuf.end(), 999.25f);
    }
    std::vector<float> xCopy = x;

    LeakyReluTiling tiling = ComputeLeakyReluTiling(N, blocks, maxTile);
    if (N > 0 && (tiling.usedCoreNum == 0u || tiling.tileLength == 0u || (tiling.tileLength % 8u) != 0u)) {
        std::ostringstream os;
        os << "ComputeLeakyReluTiling 返回非法参数: usedCoreNum=" << tiling.usedCoreNum
           << ", tileLength=" << tiling.tileLength;
        err = os.str();
        return false;
    }
    if (24u * tiling.tileLength > 196608u) {
        std::ostringstream os;
        os << "tileLength=" << tiling.tileLength << " 导致双缓冲 UB 理论占用 "
           << (24u * tiling.tileLength) << " B > 196608 B";
        err = os.str();
        return false;
    }

    AscendSim::Reset();
    AscendSim::LaunchVector(blocks, [&]() {
        KernelLeakyRelu op;
        op.Init(xCopy.data(), yBuf.data() + pad, alpha, tiling);
        op.Process();
    });

    if (checkCanary) {
        for (uint32_t i = 0; i < pad; ++i) {
            if (yBuf[i] != CANARY) {
                std::ostringstream os;
                os << "前哨兵 y[-" << (pad - i) << "] 被踩踏: " << yBuf[i];
                err = os.str();
                return false;
            }
            if (yBuf[pad + N + i] != CANARY) {
                std::ostringstream os;
                os << "后哨兵 y[N+" << i << "] 被踩踏（疑似尾块未用 DataCopyPad 而越界写）: " << yBuf[pad + N + i];
                err = os.str();
                return false;
            }
        }
    }

    for (uint32_t i = 0; i < N; ++i) {
        float want = (x[i] > 0.0f) ? x[i] : (alpha * x[i]);
        float got = yBuf[pad + i];
        float tol = 1e-4f + 1e-5f * std::fabs(want);
        if (!std::isfinite(got) || std::fabs(got - want) > tol) {
            std::ostringstream os;
            os << "下标 " << i << " 不一致: x=" << x[i] << ", alpha=" << alpha
               << ", 期望 " << want << ", 实际 " << got;
            err = os.str();
            return false;
        }
    }
    return true;
}

int main(int argc, char** argv) {
    if (argc < 2) return 1;
    std::string cname = argv[1];
    std::string err;
    bool ok = false;

    if (cname == "aligned_basic") {
        uint32_t N = 256;
        std::vector<float> x(N);
        for (uint32_t i = 0; i < N; ++i) {
            x[i] = static_cast<float>(static_cast<int32_t>(i) - 128) * 0.5f;
        }
        ok = run_leaky_case(N, 1, 0.1f, 128, x, false, err);
    } else if (cname == "unaligned_single") {
        uint32_t N = 1003;
        std::vector<float> x(N);
        for (uint32_t i = 0; i < N; ++i) {
            x[i] = static_cast<float>((static_cast<int32_t>(i * 17) % 201) - 100) * 0.25f;
        }
        ok = run_leaky_case(N, 1, 0.2f, 256, x, true, err);
    } else if (cname == "unaligned_multicore") {
        uint32_t N = 1003;
        std::vector<float> x(N);
        for (uint32_t i = 0; i < N; ++i) {
            x[i] = static_cast<float>((static_cast<int32_t>(i * 23) % 199) - 99) * 0.5f;
        }
        ok = run_leaky_case(N, 4, 0.05f, 128, x, true, err);
    } else if (cname == "tiny_idle_cores") {
        const uint32_t lens[3] = {1u, 7u, 9u};
        ok = true;
        for (uint32_t k = 0; k < 3 && ok; ++k) {
            uint32_t N = lens[k];
            std::vector<float> x(N);
            for (uint32_t i = 0; i < N; ++i) {
                x[i] = (i % 2 == 0) ? -(static_cast<float>(i) + 1.5f) : (static_cast<float>(i) + 0.5f);
            }
            ok = run_leaky_case(N, 4, 0.25f, 64, x, true, err);
        }
    } else if (cname == "special_alpha") {
        uint32_t N = 333;
        std::vector<float> x(N);
        for (uint32_t i = 0; i < N; ++i) {
            if (i % 5 == 0) x[i] = 0.0f;
            else if (i % 2 == 0) x[i] = -static_cast<float>(i + 1) * 1.5f;
            else x[i] = static_cast<float>(i + 1) * 0.75f;
        }
        ok = run_leaky_case(N, 3, 0.0f, 64, x, true, err)
          && run_leaky_case(N, 3, 1.0f, 64, x, true, err)
          && run_leaky_case(N, 3, 0.25f, 64, x, true, err);
    } else if (cname == "giant_ub_stress") {
        // 100003 floats (~390.6 KiB raw array): 2 cores, non-aligned tail, huge untiled size (>192 KiB UB!)
        uint32_t N = 100003;
        std::vector<float> x(N);
        for (uint32_t i = 0; i < N; ++i) {
            x[i] = static_cast<float>((static_cast<int32_t>(i * 7) % 101) - 50) * 0.125f;
        }
        // Intentionally pass huge maxTile=32768 to verify Host Tiling clamps tileLength within 192 KiB UB!
        ok = run_leaky_case(N, 2, 0.1f, 32768, x, true, err);
    } else if (cname == "double_buf_trace") {
        uint32_t N = 2051;
        std::vector<float> x(N);
        for (uint32_t i = 0; i < N; ++i) {
            x[i] = static_cast<float>((static_cast<int32_t>(i * 11) % 161) - 80) * 0.25f;
        }
        ok = run_leaky_case(N, 2, 0.2f, 256, x, true, err);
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


def check_trace_health(obj, require_double_buf=False, ub_limit=196608):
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
    if require_double_buf:
        if ub_used <= 0:
            raise AssertionError("UB 使用量为 0，请通过 TPipe/TQue 与 DataCopy/DataCopyPad 在 UB 内计算")
        bufs = mem.get("buffers") or []
        db_bufs = [b for b in bufs if isinstance(b, dict) and b.get("count", 0) >= 2]
        if len(db_bufs) < 2:
            raise AssertionError("仿真器内存账本未检测到输入/输出双缓冲队列 (count >= 2)")
        cyc = obj.get("cycles") or {}
        for p in ("mte2", "vector", "mte3"):
            if cyc.get(p, 0) <= 0:
                raise AssertionError(f"流水线 {p.upper()} 周期为 0，未执行完整三级流水")


def run_case(case_name, check_double_buf=False):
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
        check_trace_health(tobj, require_double_buf=check_double_buf)
    if check_double_buf:
        src = open("kernel.cpp", encoding="utf-8").read()
        assert "DataCopyPad" in src, "需使用 DataCopyPad 处理非 32B 对齐尾块"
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

run("基础对齐 LeakyReLU 对拍 (N=256, 1 核)", lambda: run_case("aligned_basic"))
run("非 32B 对齐尾块 DataCopyPad 验证 (N=1003, 1 核)", lambda: run_case("unaligned_single"))
run("多核非均匀尾核切分与哨兵校验 (N=1003, 4 核)", lambda: run_case("unaligned_multicore"))
run("极小长度与空核边界保护 (N=1, 7, 9 / 4 核)", lambda: run_case("tiny_idle_cores"))
run("特殊 alpha 退化测试 (alpha=0, 1, 0.25 与零值)", lambda: run_case("special_alpha"))
run("超大张量 UB 红线压力测试 (N=100003, 严格 <=192 KiB)", lambda: run_case("giant_ub_stress"))
run("双缓冲 BUFFER_NUM=2 深度与追踪零冒险验证", lambda: run_case("double_buf_trace", check_double_buf=True))

print(f"结果：{PASSED}/{TOTAL} 通过")
if LAST_TRACE:
    print(LAST_TRACE)
sys.exit(0 if PASSED == TOTAL else 1)
