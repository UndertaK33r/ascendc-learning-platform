#!/usr/bin/env python3
"""第 73 课判题脚本：CANN-Samples 融合标杆 MatmulLeakyReluCustom (1 AIC : 2 AIV)。"""
import json
import os
import subprocess
import sys

INCLUDE_DIR = os.environ.get("ASCEND_SIM_INCLUDE", "/opt/ascend_sim/include")
TMP_DIR = "/work/.tmp" if os.path.isdir("/work/.tmp") else os.path.join(os.getcwd(), ".tmp")
os.makedirs(TMP_DIR, exist_ok=True)
RUNNER_SRC = os.path.join(TMP_DIR, "runner_73.cpp")
RUNNER_BIN = os.path.join(TMP_DIR, "runner_73")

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

static bool run_fusion_case(uint32_t M, uint32_t N, uint32_t K, uint32_t aicBlocks,
                            const std::vector<int8_t>& A,
                            const std::vector<int8_t>& B,
                            float dequantScale, float alpha,
                            bool checkCanary, std::string& err) {
    const uint32_t padC = checkCanary ? 64u : 0u;
    const half CANARY_H = static_cast<half>(-247.5f);
    std::vector<half> cBuf(static_cast<size_t>(M) * N + 2u * padC, CANARY_H);
    if (!checkCanary) {
        std::fill(cBuf.begin(), cBuf.end(), static_cast<half>(91.5f));
    }

    const size_t wsElems = static_cast<size_t>(aicBlocks) * FUSION_RING_SLOTS * FUSION_TILE_M * N;
    std::vector<half> wsHalf(wsElems, static_cast<half>(-77.5f));

    std::vector<int8_t> aCopy = A;
    std::vector<int8_t> bCopy = B;

    AscendSim::Reset();
    RunMatmulLeakyRelu(
        aCopy.data(), bCopy.data(),
        wsHalf.data(), cBuf.data() + padC,
        M, N, K, dequantScale, alpha, aicBlocks);

    if (checkCanary) {
        for (uint32_t i = 0; i < padC; ++i) {
            if (static_cast<float>(cBuf[i]) != static_cast<float>(CANARY_H) ||
                static_cast<float>(cBuf[padC + static_cast<size_t>(M) * N + i]) != static_cast<float>(CANARY_H)) {
                err = "输出矩阵 C 前后哨兵被越界踩踏";
                return false;
            }
        }
    }

    for (uint32_t r = 0; r < M; ++r) {
        for (uint32_t c = 0; c < N; ++c) {
            int32_t acc = 0;
            for (uint32_t k = 0; k < K; ++k) {
                acc += static_cast<int32_t>(A[r * K + k]) * static_cast<int32_t>(B[k * N + c]);
            }
            float mid = ref_fp16_rne(static_cast<float>(acc) * dequantScale);
            float act = (mid >= 0.0f) ? mid : (alpha * mid);
            float want = ref_fp16_rne(act);
            float got = static_cast<float>(cBuf[padC + r * N + c]);
            float tol = 1e-2f + 2e-3f * std::fabs(want);
            if (!std::isfinite(got) || std::fabs(got - want) > tol) {
                std::ostringstream os;
                os << "C[" << r << "," << c << "] 不一致: acc=" << acc
                   << ", mid=" << mid << ", alpha=" << alpha
                   << ", 期望 " << want << ", 实际 " << got;
                err = os.str();
                return false;
            }
        }
    }
    return true;
}

static void fill_ab(uint32_t M, uint32_t N, uint32_t K, int range,
                    std::vector<int8_t>& A, std::vector<int8_t>& B) {
    A.resize(static_cast<size_t>(M) * K);
    B.resize(static_cast<size_t>(K) * N);
    for (size_t i = 0; i < A.size(); ++i) {
        int v = static_cast<int>((i * 19u + 5u) % static_cast<uint32_t>(2 * range + 1)) - range;
        A[i] = static_cast<int8_t>(v);
    }
    for (size_t i = 0; i < B.size(); ++i) {
        int v = static_cast<int>((i * 23u + 11u) % static_cast<uint32_t>(2 * range + 1)) - range;
        B[i] = static_cast<int8_t>(v);
    }
}

int main(int argc, char** argv) {
    if (argc < 2) return 1;
    std::string cname = argv[1];
    std::string err;
    bool ok = false;

    if (cname == "basic_fusion") {
        std::vector<int8_t> A, B;
        fill_ab(16, 32, 32, 8, A, B);
        ok = run_fusion_case(16, 32, 32, 1, A, B, 0.0625f, 0.125f, false, err);
    } else if (cname == "single_row_antideadlock") {
        // M = 1：AIV0 算第 0 行，AIV1 空区间 [1,1)，必须补发回执防 AIC 死锁！
        std::vector<int8_t> A, B;
        fill_ab(1, 32, 32, 10, A, B);
        ok = run_fusion_case(1, 32, 32, 1, A, B, 0.125f, 0.25f, true, err);
    } else if (cname == "negative_alpha_and_zero") {
        // 负值 alpha (-0.25f) 与零 alpha (退化 ReLU)，含全零行、正值和负值点积
        std::vector<int8_t> A, B;
        fill_ab(16, 32, 32, 10, A, B);
        for (uint32_t k = 0; k < 32; ++k) A[0 * 32 + k] = 0; // 行 0 强制全 0
        ok = run_fusion_case(16, 32, 32, 1, A, B, 0.0625f, -0.25f, true, err)
          && run_fusion_case(16, 32, 32, 1, A, B, 0.0625f, 0.0f, true, err);
    } else if (cname == "ring_slot_wraparound") {
        // M = 64 -> 4 个 16 行 Tile 跑过 2 槽环形缓冲，检验回绕等待与末尾 drain
        std::vector<int8_t> A, B;
        fill_ab(64, 32, 32, 6, A, B);
        ok = run_fusion_case(64, 32, 32, 1, A, B, 0.0625f, 0.2f, true, err);
    } else if (cname == "large_k_accum") {
        // K = 128 > FUSION_TILE_K (64)，验证跨 K 累加 initZero=(k0==0) + 负 alpha
        std::vector<int8_t> A, B;
        fill_ab(16, 64, 128, 5, A, B);
        ok = run_fusion_case(16, 64, 128, 1, A, B, 0.03125f, -0.125f, true, err);
    } else if (cname == "multi_pair_tail_extremes") {
        // 2 AIC + 4 AIV，M = 50 (16+16+16+2)，含极端 INT8 (-128 / 127)
        std::vector<int8_t> A, B;
        fill_ab(50, 64, 64, 10, A, B);
        A[0] = -128; A[1] = 127; B[0] = -128; B[64] = 127;
        ok = run_fusion_case(50, 64, 64, 2, A, B, 0.015625f, 0.125f, true, err);
    } else if (cname == "five_pool_crosscore_trace") {
        // 2 AIC + 4 AIV + 尾单行 (M=33 -> 16+16+1) + K=128 + 负 alpha，一站式全硬件审计
        std::vector<int8_t> A, B;
        fill_ab(33, 64, 128, 5, A, B);
        ok = run_fusion_case(33, 64, 128, 2, A, B, 0.03125f, -0.25f, true, err);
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
        "g++", "-std=c++17", "-O2", "-pthread",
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


def check_trace_health(obj, require_five_pools=False):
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
    limits = (("L1", 524288), ("L0A", 65536), ("L0B", 65536), ("L0C", 262144), ("UB", 196608))
    for pool, cap in limits:
        used = (mem.get(pool) or {}).get("used", 0)
        if used > cap:
            raise AssertionError(f"{pool} 峰值 {used} B 超过 910B 上限 {cap} B")
        if require_five_pools and used <= 0:
            raise AssertionError(f"片上存储池 {pool} 使用量为 0，请走完整 L1→L0A/L0B→L0C→Fixpipe→UB 融合通路")
    if require_five_pools:
        cyc = obj.get("cycles") or {}
        for p in ("mte2", "mte1", "cube", "fixpipe", "vector", "mte3"):
            if cyc.get(p, 0) <= 0:
                raise AssertionError(f"流水线 {p.upper()} 周期为 0，未执行完整的 Cube+Vector 混合融合链路")


def run_case(case_name, timeout_sec=10, check_fusion=False):
    global LAST_TRACE
    if COMPILE_ERR is not None:
        raise AssertionError(f"编译失败: {COMPILE_ERR}")
    try:
        p = subprocess.run([RUNNER_BIN, case_name], capture_output=True, text=True, timeout=timeout_sec)
    except subprocess.TimeoutExpired:
        raise AssertionError(
            f"执行超过 {timeout_sec}s 超时（疑似跨核死锁：请检查单行空子核是否补发 CrossCoreSetFlag，或末尾 drain 次数是否正确）"
        )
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
        check_trace_health(tobj, require_five_pools=check_fusion)
    if check_fusion:
        src = open("kernel.cpp", encoding="utf-8").read()
        for sym in ("LaunchMixAicAiv", "TPosition::A1", "TPosition::B1", "TPosition::A2",
                    "TPosition::B2", "TPosition::CO1", "Mmad", "Fixpipe", "DEQF16",
                    "CrossCoreSetFlag", "CrossCoreWaitFlag", "Muls"):
            assert sym in src, f"kernel.cpp 需显式使用融合原语 {sym}"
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

run("基础 1 AIC : 2 AIV Matmul+LeakyReLU 融合对拍 (16x32x32)", lambda: run_case("basic_fusion"))
run("单行空子核防死锁校验 (M=1, AIV1 必须补发回执)", lambda: run_case("single_row_antideadlock", timeout_sec=8))
run("负斜率 alpha=-0.25 与 alpha=0 退化及全零行验证", lambda: run_case("negative_alpha_and_zero"))
run("2 槽环形缓冲区多 Tile 回绕复用与末尾排空 (M=64, 4 tiles)", lambda: run_case("ring_slot_wraparound", timeout_sec=8))
run("大 K 维分块 Mmad(initZero) 累加与负 alpha 融合 (K=128)", lambda: run_case("large_k_accum"))
run("多对并行 2 AIC + 4 AIV 尾行与极端 INT8 (-128/127)", lambda: run_case("multi_pair_tail_extremes"))
run("五级存储池合规 + 六流水全绿 + 尾单行零死锁追踪 (M=33, K=128)", lambda: run_case("five_pool_crosscore_trace", check_fusion=True))

print(f"结果：{PASSED}/{TOTAL} 通过")
if LAST_TRACE:
    print(LAST_TRACE)
sys.exit(0 if PASSED == TOTAL else 1)
