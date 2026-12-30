import sys
sys.path.insert(0, "/opt/cann_runner")
from cann_exercise_helper import run_official_exercise

CPU_MAIN = r"""
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include "kernel_operator.h"
#include "tikicpulib.h"

extern "C" __global__ __aicore__ void rmsnorm_custom(GM_ADDR x, GM_ADDR gamma, GM_ADDR y, GM_ADDR tilingGm);

struct RmsNormCustomTiling { uint32_t M; uint32_t D; float invD; float eps; };

static float fp16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t(h) >> 15) & 1u, e = (uint32_t(h) >> 10) & 0x1Fu, m = uint32_t(h) & 0x3FFu;
    uint32_t out = (e == 0) ? (s << 31) : ((s << 31) | ((e + 112u) << 23) | (m << 13));
    float f = 0; std::memcpy(&f, &out, sizeof(f)); return f;
}

static bool run_case(const char* name, uint32_t M, uint32_t D, uint32_t cores) {
    constexpr float eps = 1e-5f;
    RmsNormCustomTiling til{M, D, 1.0f / float(D), eps};
    auto* x = (float*)AscendC::GmAlloc(M * D * 4);
    auto* g = (float*)AscendC::GmAlloc(D * 4);
    auto* y = (uint16_t*)AscendC::GmAlloc(M * D * 2);
    auto* t = (uint8_t*)AscendC::GmAlloc(32);
    std::memset(t, 0, 32); std::memcpy(t, &til, sizeof(til));
    for (uint32_t r = 0; r < M; ++r)
        for (uint32_t c = 0; c < D; ++c)
            x[r * D + c] = 0.25f * float((int(r) + 1) * (int(c % 8) - 3));
    for (uint32_t c = 0; c < D; ++c) g[c] = 1.0f + 0.01f * float(c);
    std::memset(y, 0, M * D * 2);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(rmsnorm_custom, cores, (uint8_t*)x, (uint8_t*)g, (uint8_t*)y, t);
    double maxErr = 0.0;
    for (uint32_t r = 0; r < M; ++r) {
        double ss = 0.0;
        for (uint32_t c = 0; c < D; ++c) ss += double(x[r * D + c]) * x[r * D + c];
        double inv = 1.0 / std::sqrt(ss / D + eps);
        for (uint32_t c = 0; c < D; ++c) {
            double err = std::fabs(double(fp16_to_f32(y[r * D + c])) - x[r * D + c] * inv * g[c]);
            if (err > maxErr) maxErr = err;
        }
    }
    AscendC::GmFree((uint8_t*)x); AscendC::GmFree((uint8_t*)g); AscendC::GmFree((uint8_t*)y); AscendC::GmFree(t);
    if (maxErr > 5e-3) {
        std::cout << "[FAIL] " << name << " | max_abs_err=" << maxErr << std::endl;
        return false;
    }
    std::cout << "[PASS] " << name << " (max_abs_err=" << maxErr << ")" << std::endl;
    return true;
}

int main() {
    bool ok = true;
    ok &= run_case("标准多核 RMSNorm M=4 D=64 cores=2", 4, 64, 2);
    ok &= run_case("宽隐藏维单核 M=2 D=128 cores=1", 2, 128, 1);
    ok &= run_case("含空核保护 M=2 D=32 cores=4", 2, 32, 4);
    return ok ? 0 : 1;
}
"""

SIM_MAIN = r"""
#include <cmath>
#include <cstdint>
#include <cstring>
#include "acl/acl.h"
#include "aclrtlaunch_rmsnorm_custom.h"

struct RmsNormCustomTiling { uint32_t M; uint32_t D; float invD; float eps; };

static float fp16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t(h) >> 15) & 1u, e = (uint32_t(h) >> 10) & 0x1Fu, m = uint32_t(h) & 0x3FFu;
    uint32_t out = (e == 0) ? (s << 31) : ((s << 31) | ((e + 112u) << 23) | (m << 13));
    float f = 0; std::memcpy(&f, &out, sizeof(f)); return f;
}

int main() {
    constexpr uint32_t M = 4, D = 64, cores = 2; constexpr float eps = 1e-5f;
    RmsNormCustomTiling til{M, D, 1.0f / float(D), eps};
    size_t xB = M * D * 4, gB = D * 4, yB = M * D * 2;
    if (aclInit(nullptr) != ACL_SUCCESS || aclrtSetDevice(0) != ACL_SUCCESS) return 1;
    aclrtStream st = nullptr; aclrtCreateStream(&st);
    uint8_t *xH,*gH,*yH,*tH,*xD,*gD,*yD,*tD;
    aclrtMallocHost((void**)&xH, xB); aclrtMallocHost((void**)&gH, gB); aclrtMallocHost((void**)&yH, yB); aclrtMallocHost((void**)&tH, 32);
    aclrtMalloc((void**)&xD, xB, ACL_MEM_MALLOC_HUGE_FIRST); aclrtMalloc((void**)&gD, gB, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&yD, yB, ACL_MEM_MALLOC_HUGE_FIRST); aclrtMalloc((void**)&tD, 32, ACL_MEM_MALLOC_HUGE_FIRST);
    auto* x = (float*)xH; auto* g = (float*)gH; auto* y = (uint16_t*)yH;
    std::memset(tH, 0, 32); std::memcpy(tH, &til, sizeof(til));
    for (uint32_t r = 0; r < M; ++r)
        for (uint32_t c = 0; c < D; ++c)
            x[r * D + c] = 0.25f * float((int(r) + 1) * (int(c % 8) - 3));
    for (uint32_t c = 0; c < D; ++c) g[c] = 1.0f + 0.01f * float(c);
    aclrtMemcpy(xD, xB, xH, xB, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(gD, gB, gH, gB, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(tD, 32, tH, 32, ACL_MEMCPY_HOST_TO_DEVICE);
    ACLRT_LAUNCH_KERNEL(rmsnorm_custom)(cores, st, xD, gD, yD, tD);
    aclrtSynchronizeStream(st);
    aclrtMemcpy(yH, yB, yD, yB, ACL_MEMCPY_DEVICE_TO_HOST);
    bool ok = true;
    for (uint32_t r = 0; r < M; ++r) {
        double ss = 0.0;
        for (uint32_t c = 0; c < D; ++c) ss += double(x[r * D + c]) * x[r * D + c];
        double inv = 1.0 / std::sqrt(ss / D + eps);
        for (uint32_t c = 0; c < D; ++c) {
            if (std::fabs(double(fp16_to_f32(y[r * D + c])) - x[r * D + c] * inv * g[c]) > 5e-3) ok = false;
        }
    }
    aclrtFree(xD); aclrtFree(gD); aclrtFree(yD); aclrtFree(tD);
    aclrtFreeHost(xH); aclrtFreeHost(gH); aclrtFreeHost(yH); aclrtFreeHost(tH);
    aclrtDestroyStream(st); aclrtResetDevice(0); aclFinalize();
    return ok ? 0 : 1;
}
"""

sys.exit(run_official_exercise("kernel.cpp", CPU_MAIN, SIM_MAIN))
