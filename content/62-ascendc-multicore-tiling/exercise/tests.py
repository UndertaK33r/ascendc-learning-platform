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

extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR tilingGm);

struct AddTiling { uint32_t totalLength; uint32_t tileLength; };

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

static bool run_case(const char* name, uint32_t N, uint32_t tile, uint32_t cores) {
    size_t bytes = N * sizeof(uint16_t);
    AddTiling til{N, tile};
    auto* x = (uint16_t*)AscendC::GmAlloc(bytes);
    auto* y = (uint16_t*)AscendC::GmAlloc(bytes);
    auto* z = (uint16_t*)AscendC::GmAlloc(bytes);
    auto* t = (uint8_t*)AscendC::GmAlloc(32);
    std::memset(t, 0, 32); std::memcpy(t, &til, sizeof(til));
    for (uint32_t i = 0; i < N; ++i) {
        x[i] = f32_to_fp16(float(int(i % 13) - 6) * 0.5f);
        y[i] = f32_to_fp16(float(int(i % 9) - 4) * 0.25f);
        z[i] = 0;
    }
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(add_custom, cores, (uint8_t*)x, (uint8_t*)y, (uint8_t*)z, t);
    double maxErr = 0.0;
    for (uint32_t i = 0; i < N; ++i) {
        double err = std::fabs(double(fp16_to_f32(z[i])) - (double(fp16_to_f32(x[i])) + double(fp16_to_f32(y[i]))));
        if (err > maxErr) maxErr = err;
    }
    AscendC::GmFree((uint8_t*)x); AscendC::GmFree((uint8_t*)y); AscendC::GmFree((uint8_t*)z); AscendC::GmFree(t);
    if (maxErr > 1e-3) {
        std::cout << "[FAIL] " << name << " | max_abs_err=" << maxErr << std::endl;
        return false;
    }
    std::cout << "[PASS] " << name << " (max_abs_err=" << maxErr << ")" << std::endl;
    return true;
}

int main() {
    bool ok = true;
    ok &= run_case("单核分块循环 N=256 tile=64 cores=1", 256, 64, 1);
    ok &= run_case("多核均匀切分 N=512 tile=64 cores=4", 512, 64, 4);
    ok &= run_case("多核非整除块数 N=320 tile=64 cores=4", 320, 64, 4);
    ok &= run_case("含空核保护 N=64 tile=32 cores=8", 64, 32, 8);
    return ok ? 0 : 1;
}
"""

SIM_MAIN = r"""
#include <cmath>
#include <cstdint>
#include <cstring>
#include "acl/acl.h"
#include "aclrtlaunch_add_custom.h"

struct AddTiling { uint32_t totalLength; uint32_t tileLength; };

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
    constexpr uint32_t N = 512, tile = 64, cores = 4;
    size_t bytes = N * sizeof(uint16_t);
    AddTiling til{N, tile};
    if (aclInit(nullptr) != ACL_SUCCESS || aclrtSetDevice(0) != ACL_SUCCESS) return 1;
    aclrtStream st = nullptr; aclrtCreateStream(&st);
    uint8_t *xH, *yH, *zH, *tH, *xD, *yD, *zD, *tD;
    aclrtMallocHost((void**)&xH, bytes); aclrtMallocHost((void**)&yH, bytes); aclrtMallocHost((void**)&zH, bytes); aclrtMallocHost((void**)&tH, 32);
    aclrtMalloc((void**)&xD, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&yD, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&zD, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&tD, 32, ACL_MEM_MALLOC_HUGE_FIRST);
    auto* x = (uint16_t*)xH; auto* y = (uint16_t*)yH; auto* z = (uint16_t*)zH;
    std::memset(tH, 0, 32); std::memcpy(tH, &til, sizeof(til));
    for (uint32_t i = 0; i < N; ++i) {
        x[i] = f32_to_fp16(float(int(i % 13) - 6) * 0.5f);
        y[i] = f32_to_fp16(float(int(i % 9) - 4) * 0.25f);
        z[i] = 0;
    }
    aclrtMemcpy(xD, bytes, xH, bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(yD, bytes, yH, bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(tD, 32, tH, 32, ACL_MEMCPY_HOST_TO_DEVICE);
    ACLRT_LAUNCH_KERNEL(add_custom)(cores, st, xD, yD, zD, tD);
    aclrtSynchronizeStream(st);
    aclrtMemcpy(zH, bytes, zD, bytes, ACL_MEMCPY_DEVICE_TO_HOST);
    bool ok = true;
    for (uint32_t i = 0; i < N; ++i) {
        if (std::fabs(double(fp16_to_f32(z[i])) - (double(fp16_to_f32(x[i])) + double(fp16_to_f32(y[i])))) > 1e-3) ok = false;
    }
    aclrtFree(xD); aclrtFree(yD); aclrtFree(zD); aclrtFree(tD);
    aclrtFreeHost(xH); aclrtFreeHost(yH); aclrtFreeHost(zH); aclrtFreeHost(tH);
    aclrtDestroyStream(st); aclrtResetDevice(0); aclFinalize();
    return ok ? 0 : 1;
}
"""

sys.exit(run_official_exercise("kernel.cpp", CPU_MAIN, SIM_MAIN))
