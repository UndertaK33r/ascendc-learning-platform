#!/usr/bin/env python3
"""第 72 课判题脚本：CANN-Samples 高阶 Vector 归约 — RMSNorm 两趟 UB 归约。"""
import json
import os
import subprocess
import sys

INCLUDE_DIR = os.environ.get("ASCEND_SIM_INCLUDE", "/opt/ascend_sim/include")
TMP_DIR = "/work/.tmp" if os.path.isdir("/work/.tmp") else os.path.join(os.getcwd(), ".tmp")
os.makedirs(TMP_DIR, exist_ok=True)
RUNNER_SRC = os.path.join(TMP_DIR, "runner_72.cpp")
RUNNER_BIN = os.path.join(TMP_DIR, "runner_72")

HARNESS_CPP = r'''
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "ascendc_sim.h"
#include "kernel.cpp"

using namespace AscendC;

static void emit_trace() {
    AscendSim::EmitTraceJSON();
    std::cout << std::flush;
}

static float ref_fp16_rne(float x) {
    if (x == 0.0f) return 0.0f;
    uint32_t bits = 0;
    std::memcpy(&bits, &x, sizeof(bits));
    uint32_t sign = (bits >> 31) & 1u;
    int exp = static_cast<int>((bits >> 23) & 0xFFu) - 127;
    uint32_t frac = bits & 0x7FFFFFu;
    if (exp > 15) return sign ? -65504.0f : 65504.0f;
    if (exp < -14) {
        float out = std::ldexp(std::nearbyint(std::ldexp(std::fabs(x), 24)), -24);
        return sign ? -out : out;
    }
    uint32_t mant = frac >> 13;
    uint32_t rem = frac & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (mant & 1u))) {
        ++mant;
        if (mant == 0x400u) { mant = 0u; ++exp; }
    }
    if (exp > 15) return sign ? -65504.0f : 65504.0f;
    float out = std::ldexp(1.0f + static_cast<float>(mant) / 1024.0f, exp);
    return sign ? -out : out;
}

static bool run_rmsnorm_case(uint32_t M, uint32_t D, uint32_t blocks, float eps,
                             const std::vector<float>& x,
                             const std::vector<float>& gamma,
                             bool checkCanary, std::string& err) {
    const uint32_t padY = checkCanary ? 64u : 0u;
    const half CANARY_H = static_cast<half>(-173.5f);
    std::vector<half> yBuf(static_cast<size_t>(M) * D + 2u * padY, CANARY_H);
    if (!checkCanary) {
        std::fill(yBuf.begin(), yBuf.end(), static_cast<half>(99.5f));
    }

    std::vector<float> xCopy = x;
    std::vector<float> gCopy = gamma;

    AscendSim::Reset();
    AscendSim::LaunchVector(blocks, [&]() {
        KernelRmsNorm op;
        op.Init(xCopy.data(), gCopy.data(), yBuf.data() + padY, M, D, eps);
        op.Process();
    });

    if (checkCanary) {
        for (uint32_t i = 0; i < padY; ++i) {
            if (static_cast<float>(yBuf[i]) != static_cast<float>(CANARY_H) ||
                static_cast<float>(yBuf[padY + static_cast<size_t>(M) * D + i]) != static_cast<float>(CANARY_H)) {
                err = "输出矩阵 y 前后哨兵被越界踩踏（疑似非对齐尾列未用 DataCopyPad）";
                return false;
            }
        }
    }

    for (uint32_t r = 0; r < M; ++r) {
        double sumSq = 0.0;
        bool allZero = true;
        for (uint32_t c = 0; c < D; ++c) {
            double v = static_cast<double>(x[static_cast<size_t>(r) * D + c]);
            if (v != 0.0) allZero = false;
            sumSq += v * v;
        }
        double rms = std::sqrt(sumSq / static_cast<double>(D) + static_cast<double>(eps));
        for (uint32_t c = 0; c < D; ++c) {
            float wantF = static_cast<float>((static_cast<double>(x[static_cast<size_t>(r) * D + c]) / rms)
                                             * static_cast<double>(gamma[c]));
            float wantH = ref_fp16_rne(wantF);
            float gotH = static_cast<float>(yBuf[padY + static_cast<size_t>(r) * D + c]);
            if (!std::isfinite(gotH)) {
                std::ostringstream os;
                os << "y[" << r << "," << c << "] 出现非法 NaN/Inf: " << gotH;
                err = os.str();
                return false;
            }
            if (allZero && gotH != 0.0f) {
                std::ostringstream os;
                os << "全零行 y[" << r << "," << c << "] 期望 0，实际 " << gotH;
                err = os.str();
                return false;
            }
            float tol = 2e-3f + 2e-3f * std::fabs(wantH);
            if (std::fabs(gotH - wantH) > tol) {
                std::ostringstream os;
                os << "y[" << r << "," << c << "] 不一致: x=" << x[static_cast<size_t>(r) * D + c]
                   << ", gamma=" << gamma[c] << ", rms=" << rms
                   << ", 期望 " << wantH << ", 实际 " << gotH;
                err = os.str();
                return false;
            }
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
        uint32_t M = 8, D = 64;
        std::vector<float> x(M * D), gamma(D);
        for (uint32_t c = 0; c < D; ++c) gamma[c] = 0.5f + 0.125f * static_cast<float>(c % 9u);
        for (uint32_t r = 0; r < M; ++r)
            for (uint32_t c = 0; c < D; ++c)
                x[r * D + c] = static_cast<float>(static_cast<int32_t>((r * 17 + c * 7) % 41) - 20) * 0.25f;
        ok = run_rmsnorm_case(M, D, 1, 1e-5f, x, gamma, false, err);
    } else if (cname == "unaligned_hidden_dim") {
        // D = 37 (非 16 倍数，pitch=48)：严格验证尾部脏数据不会污染 ReduceSum
        uint32_t M = 11, D = 37;
        std::vector<float> x(M * D), gamma(D);
        for (uint32_t c = 0; c < D; ++c) gamma[c] = (c % 2u == 0u ? 1.25f : -0.75f) + 0.05f * static_cast<float>(c % 7u);
        for (uint32_t r = 0; r < M; ++r)
            for (uint32_t c = 0; c < D; ++c)
                x[r * D + c] = static_cast<float>(static_cast<int32_t>((r * 23 + c * 11) % 53) - 26) * 0.5f;
        ok = run_rmsnorm_case(M, D, 2, 1e-5f, x, gamma, true, err);
    } else if (cname == "zero_row_and_eps") {
        // 行 0 全零防除零，行 1 极小值，行 2 全负常数，行 3 正负交替；测试小 eps 与大 eps
        uint32_t M = 4, D = 25;
        std::vector<float> x(M * D, 0.0f), gamma(D);
        for (uint32_t c = 0; c < D; ++c) {
            gamma[c] = 0.5f + 0.1f * static_cast<float>(c % 5u);
            x[0 * D + c] = 0.0f;
            x[1 * D + c] = (c % 2u == 0u ? 1e-4f : -1e-4f);
            x[2 * D + c] = -3.0f;
            x[3 * D + c] = (c % 2u == 0u ? 2.5f : -2.5f);
        }
        ok = run_rmsnorm_case(M, D, 2, 1e-5f, x, gamma, true, err)
          && run_rmsnorm_case(M, D, 2, 0.25f, x, gamma, true, err);
    } else if (cname == "large_magnitude_stability") {
        // 输入幅值在 [-500, 500]：若误用 FP16 算平方 500^2=250000 > 65504 必爆 Inf/NaN
        uint32_t M = 10, D = 53;
        std::vector<float> x(M * D), gamma(D);
        for (uint32_t c = 0; c < D; ++c) gamma[c] = 1.0f + 0.0625f * static_cast<float>(c % 8u);
        for (uint32_t r = 0; r < M; ++r)
            for (uint32_t c = 0; c < D; ++c)
                x[r * D + c] = static_cast<float>(static_cast<int32_t>((r * 31 + c * 19) % 101) - 50) * 10.0f;
        ok = run_rmsnorm_case(M, D, 2, 1e-5f, x, gamma, true, err);
    } else if (cname == "multicore_uneven_idle") {
        // 29 行 / 4 核 (8,7,7,7) + 2 行 / 4 核 (2 空闲核)
        {
            uint32_t M = 29, D = 96;
            std::vector<float> x(M * D), gamma(D);
            for (uint32_t c = 0; c < D; ++c) gamma[c] = 0.75f + 0.0625f * static_cast<float>(c % 11u);
            for (uint32_t r = 0; r < M; ++r)
                for (uint32_t c = 0; c < D; ++c)
                    x[r * D + c] = static_cast<float>(static_cast<int32_t>((r * 13 + c * 5) % 61) - 30) * 0.25f;
            ok = run_rmsnorm_case(M, D, 4, 1e-5f, x, gamma, true, err);
        }
        if (ok) {
            uint32_t M = 2, D = 23;
            std::vector<float> x(M * D), gamma(D, 1.5f);
            for (uint32_t i = 0; i < M * D; ++i) x[i] = static_cast<float>(static_cast<int32_t>(i % 13u) - 6) * 0.5f;
            ok = run_rmsnorm_case(M, D, 4, 1e-5f, x, gamma, true, err);
        }
    } else if (cname == "large_hidden_ub_reuse") {
        // M=32, D=2048：整块未切分 x(256KiB)+y(128KiB) 远超 192 KiB，必须行分块 + TBuf 复用！
        uint32_t M = 32, D = 2048;
        std::vector<float> x(static_cast<size_t>(M) * D), gamma(D);
        for (uint32_t c = 0; c < D; ++c) gamma[c] = 0.5f + 0.0625f * static_cast<float>(c % 16u);
        for (uint32_t r = 0; r < M; ++r)
            for (uint32_t c = 0; c < D; ++c)
                x[static_cast<size_t>(r) * D + c] =
                    static_cast<float>(static_cast<int32_t>((r * 37 + c * 13) % 49) - 24) * 0.25f;
        ok = run_rmsnorm_case(M, D, 2, 1e-5f, x, gamma, true, err);
    } else if (cname == "reduce_sync_trace") {
        uint32_t M = 16, D = 73;
        std::vector<float> x(M * D), gamma(D);
        for (uint32_t c = 0; c < D; ++c) gamma[c] = 0.8f + 0.05f * static_cast<float>(c % 7u);
        for (uint32_t r = 0; r < M; ++r)
            for (uint32_t c = 0; c < D; ++c)
                x[r * D + c] = static_cast<float>(static_cast<int32_t>((r * 11 + c * 7) % 39) - 19) * 0.3f;
        ok = run_rmsnorm_case(M, D, 2, 1e-5f, x, gamma, true, err);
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
            raise AssertionError("UB 使用量为 0，请通过 TBuf<VECCALC> 在 UB 内执行两趟归约")
        cyc = obj.get("cycles") or {}
        for p in ("mte2", "vector", "mte3"):
            if cyc.get(p, 0) <= 0:
                raise AssertionError(f"流水线 {p.upper()} 周期为 0，未执行完整搬入→归约计算→搬出")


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
        snippet = " ; ".join(
            ln.strip() for ln in combined.splitlines()
            if ln.strip() and not ln.startswith("@@NPU_TRACE@@")
        )
        raise AssertionError(f"运行异常(exit={p.returncode}): {snippet[:260]}")
    if "CASE_OK" not in p.stdout:
        raise AssertionError("未收到 CASE_OK 标记")
    if tobj is not None:
        check_trace_health(tobj, require_active_pipes=check_primitives)
    if check_primitives:
        src = open("kernel.cpp", encoding="utf-8").read()
        for sym in ("ReduceSum", "TBuf", "DataCopyPad", "CAST_RINT"):
            assert sym in src, f"kernel.cpp 需显式使用 {sym}"
        assert ("MTE2_V" in src and "V_MTE3" in src) or "TQue" in src, \
            "kernel.cpp 需显式使用 MTE2_V / V_MTE3 同步原语或 TQue 队列"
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

run("基础对齐 RMSNorm 两趟归约对拍 (8x64, 1 核)", lambda: run_case("basic_aligned"))
run("非 32B 对齐隐藏维 DataCopyPad 与防脏尾污染 (11x37, 2 核)", lambda: run_case("unaligned_hidden_dim"))
run("全零行防除零、极小值与大 eps 数值校验", lambda: run_case("zero_row_and_eps"))
run("大数值幅值 ([-500, 500]) FP32 平方归约防上溢检验", lambda: run_case("large_magnitude_stability"))
run("多核非均匀行切分与空核保护 (29x96 / 2x23, 4 核)", lambda: run_case("multicore_uneven_idle"))
run("大隐藏维 UB 复用红线压测 (32x2048, 严格 <=192 KiB)", lambda: run_case("large_hidden_ub_reuse"))
run("ReduceSum + TBuf + 显式同步与硬件全绿追踪验证", lambda: run_case("reduce_sync_trace", check_primitives=True))

print(f"结果：{PASSED}/{TOTAL} 通过")
if LAST_TRACE:
    print(LAST_TRACE)
sys.exit(0 if PASSED == TOTAL else 1)
