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

extern "C" __global__ __aicore__ void sinh_custom(GM_ADDR x, GM_ADDR y, GM_ADDR tilingGm);

struct SinhTiling { uint32_t totalLength; uint32_t tileLength; };

static bool run_case(const char* name, uint32_t N, uint32_t tile, uint32_t cores) {
    constexpr uint32_t guard = 16;
    constexpr uint32_t sentinel = 0x5A5A5A5Au;
    size_t allocB = (N + guard) * sizeof(float);
    SinhTiling til{N, tile};
    auto* x = (float*)AscendC::GmAlloc(allocB);
    auto* y = (float*)AscendC::GmAlloc(allocB);
    auto* t = (uint8_t*)AscendC::GmAlloc(32);
    std::memset(t, 0, 32); std::memcpy(t, &til, sizeof(til));
    for (uint32_t i = 0; i < N; ++i) { x[i] = float(int(i % 21) - 10) * 0.1f; y[i] = -999.0f; }
    for (uint32_t i = 0; i < guard; ++i) { std::memcpy(&x[N + i], &sentinel, 4); std::memcpy(&y[N + i], &sentinel, 4); }
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(sinh_custom, cores, (uint8_t*)x, (uint8_t*)y, t);
    double maxErr = 0.0; uint32_t corrupt = 0;
    for (uint32_t i = 0; i < N; ++i) {
        double v = x[i];
        double exp = v + (v*v*v)/6.0 + (v*v*v*v*v)/120.0;
        double err = std::fabs(double(y[i]) - exp);
        if (err > maxErr) maxErr = err;
    }
    for (uint32_t i = 0; i < guard; ++i) {
        uint32_t sv = 0; std::memcpy(&sv, &y[N + i], 4);
        if (sv != sentinel) ++corrupt;
    }
    AscendC::GmFree((uint8_t*)x); AscendC::GmFree((uint8_t*)y); AscendC::GmFree(t);
    if (maxErr > 1e-4 || corrupt > 0) {
        std::cout << "[FAIL] " << name << " | max_abs_err=" << maxErr << " guard_corrupt=" << corrupt << std::endl;
        return false;
    }
    std::cout << "[PASS] " << name << " (max_abs_err=" << maxErr << ", 哨兵零踩写)" << std::endl;
    return true;
}

int main() {
    bool ok = true;
    ok &= run_case("对齐双缓冲多核 N=256 tile=64 cores=2", 256, 64, 2);
    ok &= run_case("非对齐尾块 N=131 tile=64 cores=2", 131, 64, 2);
    ok &= run_case("含空核极小尾块 N=7 tile=32 cores=4", 7, 32, 4);
    return ok ? 0 : 1;
}
"""

SIM_MAIN = r"""
#include <cmath>
#include <cstdint>
#include <cstring>
#include "acl/acl.h"
#include "aclrtlaunch_sinh_custom.h"

struct SinhTiling { uint32_t totalLength; uint32_t tileLength; };

int main() {
    constexpr uint32_t N = 131, tile = 64, cores = 2, guard = 16;
    constexpr uint32_t sentinel = 0x5A5A5A5Au;
    size_t allocB = (N + guard) * sizeof(float);
    SinhTiling til{N, tile};
    if (aclInit(nullptr) != ACL_SUCCESS || aclrtSetDevice(0) != ACL_SUCCESS) return 1;
    aclrtStream st = nullptr; aclrtCreateStream(&st);
    uint8_t *xH,*yH,*tH,*xD,*yD,*tD;
    aclrtMallocHost((void**)&xH, allocB); aclrtMallocHost((void**)&yH, allocB); aclrtMallocHost((void**)&tH, 32);
    aclrtMalloc((void**)&xD, allocB, ACL_MEM_MALLOC_HUGE_FIRST); aclrtMalloc((void**)&yD, allocB, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&tD, 32, ACL_MEM_MALLOC_HUGE_FIRST);
    std::memset(tH, 0, 32); std::memcpy(tH, &til, sizeof(til));
    auto* x = (float*)xH; auto* y = (float*)yH;
    for (uint32_t i = 0; i < N; ++i) { x[i] = float(int(i % 21) - 10) * 0.1f; y[i] = -999.0f; }
    for (uint32_t i = 0; i < guard; ++i) { std::memcpy(&x[N + i], &sentinel, 4); std::memcpy(&y[N + i], &sentinel, 4); }
    aclrtMemcpy(xD, allocB, xH, allocB, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(yD, allocB, yH, allocB, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(tD, 32, tH, 32, ACL_MEMCPY_HOST_TO_DEVICE);
    ACLRT_LAUNCH_KERNEL(sinh_custom)(cores, st, xD, yD, tD);
    aclrtSynchronizeStream(st);
    aclrtMemcpy(yH, allocB, yD, allocB, ACL_MEMCPY_DEVICE_TO_HOST);
    bool ok = true;
    for (uint32_t i = 0; i < N; ++i) {
        double v = x[i];
        double exp = v + (v*v*v)/6.0 + (v*v*v*v*v)/120.0;
        if (std::fabs(double(y[i]) - exp) > 1e-4) ok = false;
    }
    for (uint32_t i = 0; i < guard; ++i) {
        uint32_t sv = 0; std::memcpy(&sv, &y[N + i], 4);
        if (sv != sentinel) ok = false;
    }
    aclrtFree(xD); aclrtFree(yD); aclrtFree(tD);
    aclrtFreeHost(xH); aclrtFreeHost(yH); aclrtFreeHost(tH);
    aclrtDestroyStream(st); aclrtResetDevice(0); aclFinalize();
    return ok ? 0 : 1;
}
"""

sys.exit(run_official_exercise("kernel.cpp", CPU_MAIN, SIM_MAIN))
