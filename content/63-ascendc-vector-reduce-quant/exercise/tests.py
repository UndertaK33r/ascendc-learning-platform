#!/usr/bin/env python3
"""第 63 课判题脚本：Per-Token 反量化 + ReduceMax + Brcb + 显式同步。"""
import json
import os
import subprocess
import sys

INCLUDE_DIR = os.environ.get("ASCEND_SIM_INCLUDE", "/opt/ascend_sim/include")
TMP_DIR = "/work/.tmp" if os.path.isdir("/work/.tmp") else os.path.join(os.getcwd(), ".tmp")
os.makedirs(TMP_DIR, exist_ok=True)
RUNNER_SRC = os.path.join(TMP_DIR, "runner_63.cpp")
RUNNER_BIN = os.path.join(TMP_DIR, "runner_63")

HARNESS_CPP = r'''
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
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

// 独立手写 IEEE-754 fp32 -> fp16 (round-to-nearest-even) 参考转换，返回精确 fp16 值对应的 float
static float ref_fp16_rne(float x) {
    if (x == 0.0f) return 0.0f;
    uint32_t bits = 0;
    std::memcpy(&bits, &x, sizeof(bits));
    uint32_t sign = (bits >> 31) & 1u;
    int exp = static_cast<int>((bits >> 23) & 0xFFu) - 127;
    uint32_t frac = bits & 0x7FFFFFu;
    if (exp > 15) {
        return sign ? -65504.0f : 65504.0f;
    }
    if (exp < -14) {
        float scaled = std::ldexp(std::fabs(x), 24);
        float rounded = std::nearbyint(scaled);
        float out = std::ldexp(rounded, -24);
        return sign ? -out : out;
    }
    uint32_t mant = frac >> 13;
    uint32_t rem = frac & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (mant & 1u))) {
        ++mant;
        if (mant == 0x400u) {
            mant = 0u;
            ++exp;
        }
    }
    if (exp > 15) return sign ? -65504.0f : 65504.0f;
    float out = std::ldexp(1.0f + static_cast<float>(mant) / 1024.0f, exp);
    return sign ? -out : out;
}

static bool run_dequant_case(uint32_t M, uint32_t N, uint32_t blocks,
                             const std::vector<int32_t>& acc,
                             const std::vector<float>& xs,
                             const std::vector<float>& ws,
                             bool exactHalf, bool checkCanary,
                             std::string& err) {
    const uint32_t padY = checkCanary ? 64u : 0u;
    const uint32_t padM = checkCanary ? 16u : 0u;
    const half CANARY_H = static_cast<half>(-123.5f);
    const float CANARY_F = -43210.5f;

    std::vector<half> yBuf(M * N + 2u * padY, CANARY_H);
    std::vector<float> rmaxBuf(M + 2u * padM, CANARY_F);
    if (!checkCanary) {
        std::fill(yBuf.begin(), yBuf.end(), static_cast<half>(77.0f));
        std::fill(rmaxBuf.begin(), rmaxBuf.end(), 77.0f);
    }

    std::vector<int32_t> accCopy = acc;
    std::vector<float> xsCopy = xs;
    std::vector<float> wsCopy = ws;

    AscendSim::Reset();
    AscendSim::LaunchVector(blocks, [&]() {
        KernelPerTokenDequant op;
        op.Init(accCopy.data(), xsCopy.data(), wsCopy.data(),
                yBuf.data() + padY, rmaxBuf.data() + padM, M, N);
        op.Process();
    });

    if (checkCanary) {
        for (uint32_t i = 0; i < padY; ++i) {
            if (static_cast<float>(yBuf[i]) != static_cast<float>(CANARY_H) ||
                static_cast<float>(yBuf[padY + M * N + i]) != static_cast<float>(CANARY_H)) {
                err = "输出矩阵 y 前后哨兵被越界踩踏";
                return false;
            }
        }
        for (uint32_t i = 0; i < padM; ++i) {
            if (rmaxBuf[i] != CANARY_F || rmaxBuf[padM + M + i] != CANARY_F) {
                err = "rowMax 前后哨兵被越界踩踏";
                return false;
            }
        }
    }

    for (uint32_t r = 0; r < M; ++r) {
        float wantRowMax = -std::numeric_limits<float>::infinity();
        for (uint32_t c = 0; c < N; ++c) {
            float f = (static_cast<float>(acc[r * N + c]) * ws[c]) * xs[r];
            if (f > wantRowMax) wantRowMax = f;
            float wantH = ref_fp16_rne(f);
            float gotH = static_cast<float>(yBuf[padY + r * N + c]);
            float tol = exactHalf ? 0.0f : (1e-2f + 2e-3f * std::fabs(wantH));
            if (!std::isfinite(gotH) || std::fabs(gotH - wantH) > tol) {
                std::ostringstream os;
                os << "y[" << r << "," << c << "] 不一致: acc=" << acc[r * N + c]
                   << ", xs=" << xs[r] << ", ws=" << ws[c]
                   << ", 期望 " << wantH << ", 实际 " << gotH;
                err = os.str();
                return false;
            }
        }
        float gotMax = rmaxBuf[padM + r];
        float maxTol = 1e-4f + 1e-5f * std::fabs(wantRowMax);
        if (!std::isfinite(gotMax) || std::fabs(gotMax - wantRowMax) > maxTol) {
            std::ostringstream os;
            os << "rowMax[" << r << "] 不一致: 期望 " << wantRowMax << ", 实际 " << gotMax;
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

    if (cname == "basic_aligned") {
        uint32_t M = 8, N = 32;
        std::vector<int32_t> acc(M * N);
        std::vector<float> xs(M), ws(N);
        for (uint32_t r = 0; r < M; ++r) xs[r] = 0.25f * static_cast<float>(r + 1);
        for (uint32_t c = 0; c < N; ++c) ws[c] = 0.125f * static_cast<float>((c % 8) + 1);
        for (uint32_t r = 0; r < M; ++r)
            for (uint32_t c = 0; c < N; ++c)
                acc[r * N + c] = static_cast<int32_t>((r * 7 + c * 3) % 41) - 20;
        ok = run_dequant_case(M, N, 1, acc, xs, ws, false, false, err);
    } else if (cname == "unaligned_cols") {
        uint32_t M = 13, N = 19;
        std::vector<int32_t> acc(M * N);
        std::vector<float> xs(M), ws(N);
        for (uint32_t r = 0; r < M; ++r) xs[r] = 0.5f + 0.125f * static_cast<float>(r % 5);
        for (uint32_t c = 0; c < N; ++c) ws[c] = (c % 2 == 0 ? 0.25f : -0.25f) * static_cast<float>((c % 4) + 1);
        for (uint32_t r = 0; r < M; ++r)
            for (uint32_t c = 0; c < N; ++c)
                acc[r * N + c] = static_cast<int32_t>((r * 13 + c * 5) % 63) - 31;
        ok = run_dequant_case(M, N, 2, acc, xs, ws, false, true, err);
    } else if (cname == "cast_rint_midpoints") {
        // 精确测试 fp16 中点向偶数舍入：2049->2048, 2051->2052, 2053->2052, -2049->-2048, -2051->-2052
        uint32_t M = 2, N = 8;
        std::vector<int32_t> acc = {
            2049, 2051, 2053, 2055, -2049, -2051, -2053, 2048,
            4098, 4102, 4106, -4098, -4102, 2050, 2052, 0
        };
        std::vector<float> xs = {1.0f, 1.0f};
        std::vector<float> ws(N, 1.0f);
        ok = run_dequant_case(M, N, 1, acc, xs, ws, true, true, err);
    } else if (cname == "zero_and_all_neg") {
        // 行 0 全零，行 1 全负数（检验 ReduceMax 不误初始化为 0），行 2 含负缩放因子
        uint32_t M = 4, N = 11;
        std::vector<int32_t> acc(M * N, 0);
        for (uint32_t c = 0; c < N; ++c) {
            acc[0 * N + c] = 0;
            acc[1 * N + c] = -static_cast<int32_t>(c + 2) * 4;
            acc[2 * N + c] = static_cast<int32_t>(c + 1) * 2;
            acc[3 * N + c] = -100 + static_cast<int32_t>(c * 3);
        }
        std::vector<float> xs = {1.5f, 0.5f, -0.25f, 0.5f};
        std::vector<float> ws(N, 1.0f);
        ws[3] = 0.5f;
        ok = run_dequant_case(M, N, 2, acc, xs, ws, true, true, err);
    } else if (cname == "multicore_uneven_idle") {
        // 37 行 / 4 核（10, 9, 9, 9）+ 2 行 / 4 核（2 核空闲）
        {
            uint32_t M = 37, N = 64;
            std::vector<int32_t> acc(M * N);
            std::vector<float> xs(M), ws(N);
            for (uint32_t r = 0; r < M; ++r) xs[r] = 0.125f * static_cast<float>((r % 9) + 1);
            for (uint32_t c = 0; c < N; ++c) ws[c] = 0.0625f * static_cast<float>(static_cast<int32_t>(c % 7u) - 3);
            for (uint32_t r = 0; r < M; ++r)
                for (uint32_t c = 0; c < N; ++c)
                    acc[r * N + c] = static_cast<int32_t>((r * 19 + c * 11) % 127) - 63;
            ok = run_dequant_case(M, N, 4, acc, xs, ws, false, true, err);
        }
        if (ok) {
            uint32_t M = 2, N = 17;
            std::vector<int32_t> acc(M * N, 12);
            std::vector<float> xs = {0.5f, -0.5f};
            std::vector<float> ws(N, 0.25f);
            ok = run_dequant_case(M, N, 4, acc, xs, ws, true, true, err);
        }
    } else if (cname == "large_matrix_ub") {
        // 128 x 256: 单张 acc(128KiB)+f(128KiB)+y(64KiB)=320KiB > 192KiB，必须行块切分！
        uint32_t M = 128, N = 256;
        std::vector<int32_t> acc(M * N);
        std::vector<float> xs(M), ws(N);
        for (uint32_t r = 0; r < M; ++r) xs[r] = 0.0625f * static_cast<float>((r % 11) + 1);
        for (uint32_t c = 0; c < N; ++c) ws[c] = 0.125f * static_cast<float>(static_cast<int32_t>(c % 9u) - 4);
        for (uint32_t r = 0; r < M; ++r)
            for (uint32_t c = 0; c < N; ++c)
                acc[r * N + c] = static_cast<int32_t>((r * 29 + c * 17) % 101) - 50;
        ok = run_dequant_case(M, N, 2, acc, xs, ws, false, true, err);
    } else if (cname == "sync_primitives_trace") {
        uint32_t M = 24, N = 45;
        std::vector<int32_t> acc(M * N);
        std::vector<float> xs(M), ws(N);
        for (uint32_t r = 0; r < M; ++r) xs[r] = 0.25f * static_cast<float>((r % 6) + 1);
        for (uint32_t c = 0; c < N; ++c) ws[c] = 0.125f * static_cast<float>((c % 5) + 1);
        for (uint32_t r = 0; r < M; ++r)
            for (uint32_t c = 0; c < N; ++c)
                acc[r * N + c] = static_cast<int32_t>((r * 5 + c * 7) % 53) - 26;
        ok = run_dequant_case(M, N, 2, acc, xs, ws, false, true, err);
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
            raise AssertionError("UB 使用量为 0，请通过 TBuf<VECCALC> 与显式同步在 UB 内执行反量化")
        cyc = obj.get("cycles") or {}
        for p in ("mte2", "vector", "mte3"):
            if cyc.get(p, 0) <= 0:
                raise AssertionError(f"流水线 {p.upper()} 周期为 0，未执行完整搬入→计算→搬出")


def run_case(case_name, check_primitives=False):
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
        check_trace_health(tobj, require_active_pipes=check_primitives)
    if check_primitives:
        src = open("kernel.cpp", encoding="utf-8").read()
        for sym in ("Brcb", "ReduceMax", "CAST_RINT", "MTE2_V", "V_MTE2"):
            assert sym in src, f"kernel.cpp 需显式使用 {sym}"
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

run("基础对齐矩阵反量化与 RowMax 对拍 (8x32, 1 核)", lambda: run_case("basic_aligned"))
run("非 32B 对齐列宽 DataCopyPad 与哨兵校验 (13x19, 2 核)", lambda: run_case("unaligned_cols"))
run("CAST_RINT 精确中点向偶数舍入检验 (2049->2048, 2051->2052)", lambda: run_case("cast_rint_midpoints"))
run("全零行、全负行 ReduceMax 与负缩放因子边界测试", lambda: run_case("zero_and_all_neg"))
run("多核非均匀行切分与空核安全保护 (37x64 / 2x17)", lambda: run_case("multicore_uneven_idle"))
run("大矩阵行分块 UB 红线测试 (128x256, 严格 <=192 KiB)", lambda: run_case("large_matrix_ub"))
run("Brcb + ReduceMax + MTE2_V/V_MTE2 显式同步与零冒险追踪", lambda: run_case("sync_primitives_trace", check_primitives=True))

print(f"结果：{PASSED}/{TOTAL} 通过")
if LAST_TRACE:
    print(LAST_TRACE)
sys.exit(0 if PASSED == TOTAL else 1)
