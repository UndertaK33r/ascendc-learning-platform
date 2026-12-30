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

extern "C" __global__ __aicore__ void leaky_relu_custom(GM_ADDR x, GM_ADDR y, GM_ADDR tilingGm);

struct LeakyTiling { uint32_t totalLength; uint32_t tileLength; float alpha; };

static bool run_case(const char* name, uint32_t N, uint32_t tile, float alpha, uint32_t cores) {
    size_t allocBytes = N * sizeof(float);
    LeakyTiling til{N, tile, alpha};
    auto* x = (float*)AscendC::GmAlloc(allocBytes);
    auto* y = (float*)AscendC::GmAlloc(allocBytes);
    auto* t = (uint8_t*)AscendC::GmAlloc(32);
    std::memset(t, 0, 32); std::memcpy(t, &til, sizeof(til));
    for (uint32_t i = 0; i < N; ++i) {
        x[i] = float(int(i % 19) - 9) * 0.5f;
        y[i] = -999.0f;
    }
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(leaky_relu_custom, cores, (uint8_t*)x, (uint8_t*)y, t);
    double maxErr = 0.0;
    for (uint32_t i = 0; i < N; ++i) {
        double exp = x[i] > 0.0f ? x[i] : alpha * x[i];
        double err = std::fabs(double(y[i]) - exp);
        if (err > maxErr) maxErr = err;
    }
    AscendC::GmFree((uint8_t*)x); AscendC::GmFree((uint8_t*)y); AscendC::GmFree(t);
    if (maxErr > 1e-4) {
        std::cout << "[FAIL] " << name << " | max_abs_err=" << maxErr << std::endl;
        return false;
    }
    std::cout << "[PASS] " << name << " (max_abs_err=" << maxErr << ")" << std::endl;
    return true;
}

int main() {
    bool ok = true;
    ok &= run_case("对齐双缓冲多核 N=256 tile=64 alpha=0.25", 256, 64, 0.25f, 2);
    ok &= run_case("多轮预取分块 N=512 tile=64 alpha=0.1", 512, 64, 0.1f, 2);
    ok &= run_case("负 alpha 与空核 N=64 tile=32 alpha=-0.2", 64, 32, -0.2f, 4);
    return ok ? 0 : 1;
}
"""

SIM_MAIN = r"""
#include <cmath>
#include <cstdint>
#include <cstring>
#include "acl/acl.h"
#include "aclrtlaunch_leaky_relu_custom.h"

struct LeakyTiling { uint32_t totalLength; uint32_t tileLength; float alpha; };

int main() {
    constexpr uint32_t N = 256, tile = 64, cores = 2;
    constexpr float alpha = 0.25f;
    size_t allocBytes = N * sizeof(float);
    LeakyTiling til{N, tile, alpha};
    if (aclInit(nullptr) != ACL_SUCCESS || aclrtSetDevice(0) != ACL_SUCCESS) return 1;
    aclrtStream st = nullptr; aclrtCreateStream(&st);
    uint8_t *xH, *yH, *tH, *xD, *yD, *tD;
    aclrtMallocHost((void**)&xH, allocBytes); aclrtMallocHost((void**)&yH, allocBytes); aclrtMallocHost((void**)&tH, 32);
    aclrtMalloc((void**)&xD, allocBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&yD, allocBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&tD, 32, ACL_MEM_MALLOC_HUGE_FIRST);
    std::memset(tH, 0, 32); std::memcpy(tH, &til, sizeof(til));
    auto* x = (float*)xH; auto* y = (float*)yH;
    for (uint32_t i = 0; i < N; ++i) { x[i] = float(int(i % 19) - 9) * 0.5f; y[i] = -999.0f; }
    aclrtMemcpy(xD, allocBytes, xH, allocBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(yD, allocBytes, yH, allocBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(tD, 32, tH, 32, ACL_MEMCPY_HOST_TO_DEVICE);
    ACLRT_LAUNCH_KERNEL(leaky_relu_custom)(cores, st, xD, yD, tD);
    aclrtSynchronizeStream(st);
    aclrtMemcpy(yH, allocBytes, yD, allocBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    bool ok = true;
    for (uint32_t i = 0; i < N; ++i) {
        double exp = x[i] > 0.0f ? x[i] : alpha * x[i];
        if (std::fabs(double(y[i]) - exp) > 1e-4) ok = false;
    }
    aclrtFree(xD); aclrtFree(yD); aclrtFree(tD);
    aclrtFreeHost(xH); aclrtFreeHost(yH); aclrtFreeHost(tH);
    aclrtDestroyStream(st); aclrtResetDevice(0); aclFinalize();
    return ok ? 0 : 1;
}
"""

sys.exit(run_official_exercise("kernel.cpp", CPU_MAIN, SIM_MAIN))
