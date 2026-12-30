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

extern "C" __global__ __aicore__ void add_single_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z, uint32_t length);

static uint16_t f32_to_fp16(float f) {
    uint32_t u = 0; std::memcpy(&u, &f, sizeof(u));
    uint32_t s = (u >> 31) & 1u; int32_t e = int32_t((u >> 23) & 0xFFu) - 127; uint32_t m = u & 0x7FFFFFu;
    if (e < -14) return uint16_t(s << 15);
    if (e > 15) return uint16_t((s << 15) | 0x7C00u);
    return uint16_t((s << 15) | (uint32_t(e + 15) << 10) | (m >> 13));
}
static float fp16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t(h) >> 15) & 1u, e = (uint32_t(h) >> 10) & 0x1Fu, m = uint32_t(h) & 0x3FFu;
    uint32_t out = (e == 0) ? (s << 31) : ((s << 31) | ((e + 112u) << 23) | (m << 13));
    float f = 0; std::memcpy(&f, &out, sizeof(f)); return f;
}

static bool run_case(const char* name, uint32_t N) {
    size_t bytes = N * sizeof(uint16_t);
    auto* x = (uint16_t*)AscendC::GmAlloc(bytes);
    auto* y = (uint16_t*)AscendC::GmAlloc(bytes);
    auto* z = (uint16_t*)AscendC::GmAlloc(bytes);
    for (uint32_t i = 0; i < N; ++i) {
        x[i] = f32_to_fp16(float(int(i % 13) - 6) * 0.5f);
        y[i] = f32_to_fp16(float(int(i % 9) - 4) * 0.25f);
        z[i] = 0;
    }
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(add_single_custom, 1, (uint8_t*)x, (uint8_t*)y, (uint8_t*)z, N);
    double maxErr = 0.0;
    for (uint32_t i = 0; i < N; ++i) {
        double err = std::fabs(double(fp16_to_f32(z[i])) - (double(fp16_to_f32(x[i])) + double(fp16_to_f32(y[i]))));
        if (err > maxErr) maxErr = err;
    }
    AscendC::GmFree((uint8_t*)x); AscendC::GmFree((uint8_t*)y); AscendC::GmFree((uint8_t*)z);
    if (maxErr > 1e-3) {
        std::cout << "[FAIL] " << name << " | max_abs_err=" << maxErr << std::endl;
        return false;
    }
    std::cout << "[PASS] " << name << " (max_abs_err=" << maxErr << ")" << std::endl;
    return true;
}

int main() {
    bool ok = true;
    ok &= run_case("单核最小对齐块 N=64", 64);
    ok &= run_case("单核完整对齐块 N=256", 256);
    return ok ? 0 : 1;
}
"""

SIM_MAIN = r"""
#include <cmath>
#include <cstdint>
#include <cstring>
#include "acl/acl.h"
#include "aclrtlaunch_add_single_custom.h"

static uint16_t f32_to_fp16(float f) {
    uint32_t u = 0; std::memcpy(&u, &f, sizeof(u));
    uint32_t s = (u >> 31) & 1u; int32_t e = int32_t((u >> 23) & 0xFFu) - 127; uint32_t m = u & 0x7FFFFFu;
    if (e < -14) return uint16_t(s << 15);
    if (e > 15) return uint16_t((s << 15) | 0x7C00u);
    return uint16_t((s << 15) | (uint32_t(e + 15) << 10) | (m >> 13));
}
static float fp16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t(h) >> 15) & 1u, e = (uint32_t(h) >> 10) & 0x1Fu, m = uint32_t(h) & 0x3FFu;
    uint32_t out = (e == 0) ? (s << 31) : ((s << 31) | ((e + 112u) << 23) | (m << 13));
    float f = 0; std::memcpy(&f, &out, sizeof(f)); return f;
}

int main() {
    constexpr uint32_t N = 256;
    size_t bytes = N * sizeof(uint16_t);
    if (aclInit(nullptr) != ACL_SUCCESS || aclrtSetDevice(0) != ACL_SUCCESS) return 1;
    aclrtStream st = nullptr; aclrtCreateStream(&st);
    uint8_t *xH, *yH, *zH, *xD, *yD, *zD;
    aclrtMallocHost((void**)&xH, bytes); aclrtMallocHost((void**)&yH, bytes); aclrtMallocHost((void**)&zH, bytes);
    aclrtMalloc((void**)&xD, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&yD, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&zD, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    auto* x = (uint16_t*)xH; auto* y = (uint16_t*)yH; auto* z = (uint16_t*)zH;
    for (uint32_t i = 0; i < N; ++i) {
        x[i] = f32_to_fp16(float(int(i % 13) - 6) * 0.5f);
        y[i] = f32_to_fp16(float(int(i % 9) - 4) * 0.25f);
        z[i] = 0;
    }
    aclrtMemcpy(xD, bytes, xH, bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(yD, bytes, yH, bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    ACLRT_LAUNCH_KERNEL(add_single_custom)(1, st, xD, yD, zD, N);
    aclrtSynchronizeStream(st);
    aclrtMemcpy(zH, bytes, zD, bytes, ACL_MEMCPY_DEVICE_TO_HOST);
    bool ok = true;
    for (uint32_t i = 0; i < N; ++i) {
        if (std::fabs(double(fp16_to_f32(z[i])) - (double(fp16_to_f32(x[i])) + double(fp16_to_f32(y[i])))) > 1e-3) ok = false;
    }
    aclrtFree(xD); aclrtFree(yD); aclrtFree(zD);
    aclrtFreeHost(xH); aclrtFreeHost(yH); aclrtFreeHost(zH);
    aclrtDestroyStream(st); aclrtResetDevice(0); aclFinalize();
    return ok ? 0 : 1;
}
"""

sys.exit(run_official_exercise("kernel.cpp", CPU_MAIN, SIM_MAIN))
