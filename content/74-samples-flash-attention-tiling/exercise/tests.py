#!/usr/bin/env python3
"""第 74 课判题脚本：FlashAttentionScore 分块 Online Softmax 与 UB 驻留。"""
import json
import os
import subprocess
import sys

INCLUDE_DIR = os.environ.get("ASCEND_SIM_INCLUDE", "/opt/ascend_sim/include")
TMP_DIR = "/work/.tmp" if os.path.isdir("/work/.tmp") else os.path.join(os.getcwd(), ".tmp")
os.makedirs(TMP_DIR, exist_ok=True)
RUNNER_SRC = os.path.join(TMP_DIR, "runner_74.cpp")
RUNNER_BIN = os.path.join(TMP_DIR, "runner_74")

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
#include <vector>

#include "ascendc_sim.h"
#include "kernel.cpp"

using namespace AscendC;

static void emit_trace() {
    AscendSim::EmitTraceJSON();
    std::cout << std::flush;
}

static std::vector<float> ref_attention_f64(const std::vector<float>& S,
                                            const std::vector<float>& V,
                                            uint32_t M, uint32_t N, uint32_t D,
                                            bool causal) {
    std::vector<float> out(static_cast<size_t>(M) * D, 0.0f);
    for (uint32_t r = 0; r < M; ++r) {
        uint32_t validN = causal ? std::min(N, r + 1u) : N;
        if (validN == 0u) continue;
        double mx = -std::numeric_limits<double>::infinity();
        for (uint32_t c = 0; c < validN; ++c) {
            double v = static_cast<double>(S[static_cast<size_t>(r) * N + c]);
            if (v > mx) mx = v;
        }
        std::vector<double> w(validN, 0.0);
        double sumW = 0.0;
        for (uint32_t c = 0; c < validN; ++c) {
            double e = std::exp(static_cast<double>(S[static_cast<size_t>(r) * N + c]) - mx);
            w[c] = e;
            sumW += e;
        }
        for (uint32_t d = 0; d < D; ++d) {
            double acc = 0.0;
            for (uint32_t c = 0; c < validN; ++c) {
                acc += w[c] * static_cast<double>(V[static_cast<size_t>(c) * D + d]);
            }
            out[static_cast<size_t>(r) * D + d] = static_cast<float>(half(static_cast<float>(acc / sumW)));
        }
    }
    return out;
}

static bool run_attn_case(uint32_t M, uint32_t N, uint32_t D, uint32_t Bc,
                          bool causal, uint32_t blocks,
                          const std::vector<float>& S,
                          const std::vector<float>& V,
                          bool checkCanary,
                          std::vector<float>* outCaptured,
                          std::string& err) {
    const uint32_t pad = checkCanary ? 64u : 0u;
    const half CANARY = static_cast<half>(-91.25f);
    std::vector<half> outBuf(static_cast<size_t>(M) * D + 2u * pad, CANARY);
    if (!checkCanary) {
        std::fill(outBuf.begin(), outBuf.end(), static_cast<half>(33.0f));
    }

    AscendSim::Reset();
    AscendSim::LaunchVector(blocks, [&]() {
        KernelOnlineSoftmaxAttention op;
        op.Init(S.data(), V.data(), outBuf.data() + pad, M, N, D, Bc, causal);
        op.Process();
    });

    if (checkCanary) {
        for (uint32_t i = 0; i < pad; ++i) {
            if (static_cast<float>(outBuf[i]) != static_cast<float>(CANARY) ||
                static_cast<float>(outBuf[pad + static_cast<size_t>(M) * D + i]) != static_cast<float>(CANARY)) {
                err = "输出缓冲 out 前后哨兵被越界踩踏";
                return false;
            }
        }
    }

    std::vector<float> golden = ref_attention_f64(S, V, M, N, D, causal);
    if (outCaptured) {
        outCaptured->resize(static_cast<size_t>(M) * D);
    }
    for (uint32_t r = 0; r < M; ++r) {
        for (uint32_t d = 0; d < D; ++d) {
            size_t idx = static_cast<size_t>(r) * D + d;
            float got = static_cast<float>(outBuf[pad + idx]);
            float want = golden[idx];
            if (outCaptured) (*outCaptured)[idx] = got;
            float tol = 3e-3f + 3e-3f * std::fabs(want);
            if (!std::isfinite(got) || std::fabs(got - want) > tol) {
                std::ostringstream os;
                os << "out[" << r << "," << d << "] 误差超限: 期望 " << want
                   << ", 实际 " << got << " (M=" << M << ", N=" << N
                   << ", D=" << D << ", Bc=" << Bc << ", causal=" << causal << ")";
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

    if (cname == "basic_multi_block") {
        uint32_t M = 8, N = 64, D = 32, Bc = 16;
        std::vector<float> S(M * N), V(N * D);
        for (uint32_t r = 0; r < M; ++r)
            for (uint32_t c = 0; c < N; ++c)
                S[r * N + c] = 0.25f * static_cast<float>(static_cast<int32_t>((r * 13 + c * 7) % 29) - 14);
        for (uint32_t c = 0; c < N; ++c)
            for (uint32_t d = 0; d < D; ++d)
                V[c * D + d] = 0.125f * static_cast<float>(static_cast<int32_t>((c * 5 + d * 11) % 31) - 15);
        ok = run_attn_case(M, N, D, Bc, false, 1, S, V, false, nullptr, err);
    } else if (cname == "non_divisible_tail") {
        uint32_t M = 11, N = 53, D = 19, Bc = 16;
        std::vector<float> S(M * N), V(N * D);
        for (uint32_t r = 0; r < M; ++r)
            for (uint32_t c = 0; c < N; ++c)
                S[r * N + c] = 0.2f * static_cast<float>(static_cast<int32_t>((r * 17 + c * 9) % 37) - 18);
        for (uint32_t c = 0; c < N; ++c)
            for (uint32_t d = 0; d < D; ++d)
                V[c * D + d] = 0.25f * static_cast<float>(static_cast<int32_t>((c * 7 + d * 3) % 23) - 11);
        ok = run_attn_case(M, N, D, Bc, false, 2, S, V, true, nullptr, err);
    } else if (cname == "large_score_overflow_proof") {
        // 前 3 行分数 ~1000（且后续块最大值递增，严格检验 alpha 缩放 O 与 l）；后 3 行分数 ~-500（防全下溢 0/0）
        uint32_t M = 6, N = 48, D = 16, Bc = 12;
        std::vector<float> S(M * N), V(N * D);
        for (uint32_t r = 0; r < M; ++r) {
            float base = (r < 3u) ? 990.0f : -510.0f;
            for (uint32_t c = 0; c < N; ++c) {
                uint32_t blk = c / Bc;
                // 让块 0->1->2 最大值逐块抬升，迫使每块产生 alpha < 1 的旧 O/l 重缩放
                float lift = (blk == 0u) ? 0.0f : (blk == 1u ? 1.5f : (blk == 2u ? 3.2f : 1.0f));
                float local = 0.35f * static_cast<float>(static_cast<int32_t>((r * 5 + c * 3) % 11) - 5);
                S[r * N + c] = base + lift + local;
            }
        }
        for (uint32_t c = 0; c < N; ++c)
            for (uint32_t d = 0; d < D; ++d)
                V[c * D + d] = 0.5f * static_cast<float>(static_cast<int32_t>((c * 3 + d * 7) % 19) - 9);
        ok = run_attn_case(M, N, D, Bc, false, 2, S, V, true, nullptr, err);
    } else if (cname == "causal_mask_multicore") {
        uint32_t M = 16, N = 16, D = 32, Bc = 4;
        std::vector<float> S(M * N), V(N * D);
        for (uint32_t r = 0; r < M; ++r) {
            for (uint32_t c = 0; c < N; ++c) {
                if (c > r) {
                    // 右上三角埋入极大诱饵值：若未正确遮蔽/跳过则输出立刻爆炸
                    S[r * N + c] = 1.0e20f;
                } else {
                    S[r * N + c] = 0.3f * static_cast<float>(static_cast<int32_t>((r * 11 + c * 5) % 17) - 8);
                }
            }
        }
        for (uint32_t c = 0; c < N; ++c)
            for (uint32_t d = 0; d < D; ++d)
                V[c * D + d] = 0.25f * static_cast<float>(static_cast<int32_t>((c * 9 + d * 5) % 25) - 12);
        ok = run_attn_case(M, N, D, Bc, true, 2, S, V, true, nullptr, err);
    } else if (cname == "bc_invariance_and_idle_cores") {
        uint32_t M = 10, N = 35, D = 24;
        std::vector<float> S(M * N), V(N * D);
        for (uint32_t r = 0; r < M; ++r)
            for (uint32_t c = 0; c < N; ++c)
                S[r * N + c] = 0.25f * static_cast<float>(static_cast<int32_t>((r * 7 + c * 13) % 27) - 13);
        for (uint32_t c = 0; c < N; ++c)
            for (uint32_t d = 0; d < D; ++d)
                V[c * D + d] = 0.125f * static_cast<float>(static_cast<int32_t>((c * 11 + d * 7) % 29) - 14);
        std::vector<float> outA, outB;
        ok = run_attn_case(M, N, D, 7, false, 2, S, V, true, &outA, err);
        if (ok) {
            ok = run_attn_case(M, N, D, 32, false, 2, S, V, true, &outB, err);
        }
        if (ok) {
            for (size_t i = 0; i < outA.size(); ++i) {
                if (std::fabs(outA[i] - outB[i]) > 3e-3f) {
                    err = "不同分块宽度 Bc=7 与 Bc=32 结果不一致";
                    ok = false;
                    break;
                }
            }
        }
        if (ok) {
            // 空核保护：M=2 行交给 4 个核，且 Bc > N、D 非 32B 对齐
            uint32_t M2 = 2, N2 = 5, D2 = 11, Bc2 = 8;
            std::vector<float> S2 = {1.0f, 2.0f, 3.0f, 0.5f, -1.0f, -2.0f, 0.0f, 4.0f, 1.5f, 2.5f};
            std::vector<float> V2(N2 * D2);
            for (uint32_t i = 0; i < N2 * D2; ++i) V2[i] = 0.25f * static_cast<float>(static_cast<int32_t>(i % 13) - 6);
            ok = run_attn_case(M2, N2, D2, Bc2, true, 4, S2, V2, true, nullptr, err);
        }
    } else if (cname == "large_seq_ub_residency") {
        // 全量 S(24*1024*4=96KiB) + V(1024*64*4=256KiB) = 352KiB > 192KiB，必须分块流式驻留 UB！
        uint32_t M = 24, N = 1024, D = 64, Bc = 64;
        std::vector<float> S(M * N), V(N * D);
        for (uint32_t r = 0; r < M; ++r)
            for (uint32_t c = 0; c < N; ++c)
                S[r * N + c] = 0.1f * static_cast<float>(static_cast<int32_t>((r * 31 + c * 17) % 41) - 20);
        for (uint32_t c = 0; c < N; ++c)
            for (uint32_t d = 0; d < D; ++d)
                V[c * D + d] = 0.0625f * static_cast<float>(static_cast<int32_t>((c * 13 + d * 7) % 33) - 16);
        ok = run_attn_case(M, N, D, Bc, false, 2, S, V, true, nullptr, err);
    } else if (cname == "hw_primitives_trace") {
        uint32_t M = 12, N = 48, D = 32, Bc = 16;
        std::vector<float> S(M * N), V(N * D);
        for (uint32_t r = 0; r < M; ++r)
            for (uint32_t c = 0; c < N; ++c)
                S[r * N + c] = 0.2f * static_cast<float>(static_cast<int32_t>((r * 13 + c * 5) % 23) - 11);
        for (uint32_t c = 0; c < N; ++c)
            for (uint32_t d = 0; d < D; ++d)
                V[c * D + d] = 0.25f * static_cast<float>(static_cast<int32_t>((c * 7 + d * 3) % 19) - 9);
        ok = run_attn_case(M, N, D, Bc, true, 2, S, V, true, nullptr, err);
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
            raise AssertionError("UB 使用量为 0，请通过 TBuf<VECCALC> 在 UB 内执行流式 Online Softmax")
        cyc = obj.get("cycles") or {}
        for p in ("mte2", "vector", "mte3"):
            if cyc.get(p, 0) <= 0:
                raise AssertionError(f"流水线 {p.upper()} 周期为 0，未执行完整搬入→计算→搬出")


def run_case(case_name, check_primitives=False):
    global LAST_TRACE
    if COMPILE_ERR is not None:
        raise AssertionError(f"编译失败: {COMPILE_ERR}")
    p = subprocess.run([RUNNER_BIN, case_name], capture_output=True, text=True, timeout=20)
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
        for sym in ("TBuf", "ReduceMax", "MTE2_V", "V_MTE2", "V_MTE3", "MTE3_V"):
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

run("基础多块 Online Softmax 精确对拍 (8x64x32, Bc=16, 1 核)", lambda: run_case("basic_multi_block"))
run("非整除尾块与非 32B 对齐列宽哨兵校验 (11x53x19, Bc=16, 2 核)", lambda: run_case("non_divisible_tail"))
run("大数值防溢出与递增块最大值 alpha 缩放检验 (~+1000 / ~-500)", lambda: run_case("large_score_overflow_proof"))
run("因果掩码 (Causal Mask) 右上三角跳过与多核全局行号校验 (16x16x32)", lambda: run_case("causal_mask_multicore"))
run("跨分块宽度一致性 (Bc=7 vs Bc=32) 与空核安全保护 (2 行/4 核)", lambda: run_case("bc_invariance_and_idle_cores"))
run("长序列流式 UB 红线测试 (24x1024x64, 全量 352 KiB -> 严守 <=192 KiB)", lambda: run_case("large_seq_ub_residency"))
run("TBuf + ReduceMax + 显式同步与零冒险 @@NPU_TRACE@@ 追踪", lambda: run_case("hw_primitives_trace", check_primitives=True))

print(f"结果：{PASSED}/{TOTAL} 通过")
if LAST_TRACE:
    print(LAST_TRACE)
sys.exit(0 if PASSED == TOTAL else 1)
