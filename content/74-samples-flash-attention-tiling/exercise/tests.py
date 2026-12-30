import sys
sys.path.insert(0, "/opt/cann_runner")
from cann_exercise_helper import run_official_exercise

CPU_MAIN = r"""
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>
#include "kernel_operator.h"
#include "tikicpulib.h"

extern "C" __global__ __aicore__ void online_softmax_attention_custom(GM_ADDR s, GM_ADDR v, GM_ADDR out, GM_ADDR tilingGm);

struct AttnTiling { uint32_t M, N, D, Bc, causal; };

static float fp16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t(h) >> 15) & 1u, e = (uint32_t(h) >> 10) & 0x1Fu, m = uint32_t(h) & 0x3FFu;
    uint32_t out = (e == 0) ? (s << 31) : ((s << 31) | ((e + 112u) << 23) | (m << 13));
    float f = 0; std::memcpy(&f, &out, sizeof(f)); return f;
}

static bool run_case(const char* name, uint32_t M, uint32_t N, uint32_t D, uint32_t Bc, uint32_t causal, uint32_t cores) {
    AttnTiling til{M, N, D, Bc, causal};
    auto* s = (float*)AscendC::GmAlloc(M * N * 4);
    auto* v = (float*)AscendC::GmAlloc(N * D * 4);
    auto* o = (uint16_t*)AscendC::GmAlloc(M * D * 2);
    auto* t = (uint8_t*)AscendC::GmAlloc(32);
    std::memset(t, 0, 32); std::memcpy(t, &til, sizeof(til));
    for (uint32_t r = 0; r < M; ++r)
        for (uint32_t c = 0; c < N; ++c)
            s[r * N + c] = 0.2f * float(int((r * 5 + c * 3) % 13) - 6);
    for (uint32_t r = 0; r < N; ++r)
        for (uint32_t c = 0; c < D; ++c)
            v[r * D + c] = 0.1f * float(int((r * 3 + c * 7) % 11) - 5);
    std::memset(o, 0, M * D * 2);

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(online_softmax_attention_custom, cores, (uint8_t*)s, (uint8_t*)v, (uint8_t*)o, t);

    double maxErr = 0.0;
    for (uint32_t r = 0; r < M; ++r) {
        uint32_t validN = causal ? std::min(N, r + 1) : N;
        double mx = -1e30;
        for (uint32_t c = 0; c < validN; ++c) mx = std::max(mx, double(s[r * N + c]));
        double l = 0.0;
        std::vector<double> p(validN, 0.0);
        for (uint32_t c = 0; c < validN; ++c) { p[c] = std::exp(double(s[r * N + c]) - mx); l += p[c]; }
        for (uint32_t d = 0; d < D; ++d) {
            double acc = 0.0;
            for (uint32_t c = 0; c < validN; ++c) acc += (p[c] / l) * double(v[c * D + d]);
            double err = std::fabs(double(fp16_to_f32(o[r * D + d])) - acc);
            if (err > maxErr) maxErr = err;
        }
    }
    AscendC::GmFree((uint8_t*)s); AscendC::GmFree((uint8_t*)v); AscendC::GmFree((uint8_t*)o); AscendC::GmFree(t);
    if (maxErr > 5e-3) {
        std::cout << "[FAIL] " << name << " | max_abs_err=" << maxErr << std::endl;
        return false;
    }
    std::cout << "[PASS] " << name << " (max_abs_err=" << maxErr << ")" << std::endl;
    return true;
}

int main() {
    bool ok = true;
    ok &= run_case("全注意力分块 Online Softmax M=4 N=32 D=16 Bc=16", 4, 32, 16, 16, 0, 2);
    ok &= run_case("Causal 掩码分块 M=16 N=32 D=16 Bc=8", 16, 32, 16, 8, 1, 2);
    return ok ? 0 : 1;
}
"""

SIM_MAIN = r"""
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#include "acl/acl.h"
#include "aclrtlaunch_online_softmax_attention_custom.h"

struct AttnTiling { uint32_t M, N, D, Bc, causal; };

static float fp16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t(h) >> 15) & 1u, e = (uint32_t(h) >> 10) & 0x1Fu, m = uint32_t(h) & 0x3FFu;
    uint32_t out = (e == 0) ? (s << 31) : ((s << 31) | ((e + 112u) << 23) | (m << 13));
    float f = 0; std::memcpy(&f, &out, sizeof(f)); return f;
}

int main() {
    constexpr uint32_t M = 4, N = 32, D = 16, Bc = 16, causal = 1, cores = 2;
    AttnTiling til{M, N, D, Bc, causal};
    size_t sB = M * N * 4, vB = N * D * 4, oB = M * D * 2;
    if (aclInit(nullptr) != ACL_SUCCESS || aclrtSetDevice(0) != ACL_SUCCESS) return 1;
    aclrtStream st = nullptr; aclrtCreateStream(&st);
    uint8_t *sH,*vH,*oH,*tH,*sD,*vD,*oD,*tD;
    aclrtMallocHost((void**)&sH, sB); aclrtMallocHost((void**)&vH, vB); aclrtMallocHost((void**)&oH, oB); aclrtMallocHost((void**)&tH, 32);
    aclrtMalloc((void**)&sD, sB, ACL_MEM_MALLOC_HUGE_FIRST); aclrtMalloc((void**)&vD, vB, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&oD, oB, ACL_MEM_MALLOC_HUGE_FIRST); aclrtMalloc((void**)&tD, 32, ACL_MEM_MALLOC_HUGE_FIRST);
    auto* s = (float*)sH; auto* v = (float*)vH; auto* o = (uint16_t*)oH;
    std::memset(tH, 0, 32); std::memcpy(tH, &til, sizeof(til));
    for (uint32_t r = 0; r < M; ++r)
        for (uint32_t c = 0; c < N; ++c)
            s[r * N + c] = 0.2f * float(int((r * 5 + c * 3) % 13) - 6);
    for (uint32_t r = 0; r < N; ++r)
        for (uint32_t c = 0; c < D; ++c)
            v[r * D + c] = 0.1f * float(int((r * 3 + c * 7) % 11) - 5);
    aclrtMemcpy(sD, sB, sH, sB, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(vD, vB, vH, vB, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(tD, 32, tH, 32, ACL_MEMCPY_HOST_TO_DEVICE);
    ACLRT_LAUNCH_KERNEL(online_softmax_attention_custom)(cores, st, sD, vD, oD, tD);
    aclrtSynchronizeStream(st);
    aclrtMemcpy(oH, oB, oD, oB, ACL_MEMCPY_DEVICE_TO_HOST);
    bool ok = true;
    for (uint32_t r = 0; r < M; ++r) {
        uint32_t validN = std::min(N, r + 1);
        double mx = -1e30;
        for (uint32_t c = 0; c < validN; ++c) mx = std::max(mx, double(s[r * N + c]));
        double l = 0.0;
        std::vector<double> p(validN, 0.0);
        for (uint32_t c = 0; c < validN; ++c) { p[c] = std::exp(double(s[r * N + c]) - mx); l += p[c]; }
        for (uint32_t d = 0; d < D; ++d) {
            double acc = 0.0;
            for (uint32_t c = 0; c < validN; ++c) acc += (p[c] / l) * double(v[c * D + d]);
            if (std::fabs(double(fp16_to_f32(o[r * D + d])) - acc) > 5e-3) ok = false;
        }
    }
    aclrtFree(sD); aclrtFree(vD); aclrtFree(oD); aclrtFree(tD);
    aclrtFreeHost(sH); aclrtFreeHost(vH); aclrtFreeHost(oH); aclrtFreeHost(tH);
    aclrtDestroyStream(st); aclrtResetDevice(0); aclFinalize();
    return ok ? 0 : 1;
}
"""

sys.exit(run_official_exercise("kernel.cpp", CPU_MAIN, SIM_MAIN))
