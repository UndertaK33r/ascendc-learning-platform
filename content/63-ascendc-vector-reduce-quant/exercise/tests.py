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

extern "C" __global__ __aicore__ void pertoken_dequant_custom(
    GM_ADDR acc, GM_ADDR xScale, GM_ADDR wScale, GM_ADDR y, GM_ADDR rowMax, GM_ADDR tilingGm);

struct DequantTiling { uint32_t M; uint32_t N; };

static float fp16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t(h) >> 15) & 1u, e = (uint32_t(h) >> 10) & 0x1Fu, m = uint32_t(h) & 0x3FFu;
    uint32_t out = 0;
    if (e == 0) out = s << 31;
    else if (e == 31) out = (s << 31) | 0x7F800000u | (m << 13);
    else out = (s << 31) | ((e + 112u) << 23) | (m << 13);
    float f = 0; std::memcpy(&f, &out, sizeof(f)); return f;
}

static bool run_case(const char* name, uint32_t M, uint32_t N, uint32_t cores) {
    DequantTiling til{M, N};
    size_t accB = M * N * 4, xsB = std::max<size_t>(M * 4, 32), wsB = N * 4, yB = M * N * 2, rmB = std::max<size_t>(M * 4, 32);
    auto* acc = (int32_t*)AscendC::GmAlloc(accB);
    auto* xs = (float*)AscendC::GmAlloc(xsB);
    auto* ws = (float*)AscendC::GmAlloc(wsB);
    auto* y = (uint16_t*)AscendC::GmAlloc(yB);
    auto* rm = (float*)AscendC::GmAlloc(rmB);
    auto* t = (uint8_t*)AscendC::GmAlloc(32);
    std::memset(t, 0, 32); std::memcpy(t, &til, sizeof(til));
    for (uint32_t r = 0; r < M; ++r) {
        xs[r] = 0.5f * float((r % 3) + 1);
        for (uint32_t c = 0; c < N; ++c) {
            acc[r * N + c] = int32_t((r * 7 + c * 3) % 19) - 9;
            y[r * N + c] = 0;
        }
        rm[r] = -1e9f;
    }
    for (uint32_t c = 0; c < N; ++c) ws[c] = 0.25f * float((c % 4) + 1);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(pertoken_dequant_custom, cores, (uint8_t*)acc, (uint8_t*)xs, (uint8_t*)ws, (uint8_t*)y, (uint8_t*)rm, t);
    double maxYErr = 0.0, maxRmErr = 0.0;
    for (uint32_t r = 0; r < M; ++r) {
        double best = -1e30;
        for (uint32_t c = 0; c < N; ++c) {
            double exp = double(acc[r * N + c]) * ws[c] * xs[r];
            if (exp > best) best = exp;
            double err = std::fabs(double(fp16_to_f32(y[r * N + c])) - exp);
            if (err > maxYErr) maxYErr = err;
        }
        double rerr = std::fabs(double(rm[r]) - best);
        if (rerr > maxRmErr) maxRmErr = rerr;
    }
    AscendC::GmFree((uint8_t*)acc); AscendC::GmFree((uint8_t*)xs); AscendC::GmFree((uint8_t*)ws);
    AscendC::GmFree((uint8_t*)y); AscendC::GmFree((uint8_t*)rm); AscendC::GmFree(t);
    if (maxYErr > 5e-3 || maxRmErr > 1e-4) {
        std::cout << "[FAIL] " << name << " | maxYErr=" << maxYErr << " maxRmErr=" << maxRmErr << std::endl;
        return false;
    }
    std::cout << "[PASS] " << name << " (maxYErr=" << maxYErr << ", maxRmErr=" << maxRmErr << ")" << std::endl;
    return true;
}

int main() {
    bool ok = true;
    ok &= run_case("基础反量化+ReduceMax M=4 N=64 cores=2", 4, 64, 2);
    ok &= run_case("单核多行 M=8 N=32 cores=1", 8, 32, 1);
    ok &= run_case("含空核保护 M=2 N=16 cores=4", 2, 16, 4);
    return ok ? 0 : 1;
}
"""

SIM_MAIN = r"""
#include <cmath>
#include <cstdint>
#include <cstring>
#include "acl/acl.h"
#include "aclrtlaunch_pertoken_dequant_custom.h"

struct DequantTiling { uint32_t M; uint32_t N; };

static float fp16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t(h) >> 15) & 1u, e = (uint32_t(h) >> 10) & 0x1Fu, m = uint32_t(h) & 0x3FFu;
    uint32_t out = (e == 0) ? (s << 31) : ((s << 31) | ((e + 112u) << 23) | (m << 13));
    float f = 0; std::memcpy(&f, &out, sizeof(f)); return f;
}

int main() {
    constexpr uint32_t M = 4, N = 64, cores = 2;
    DequantTiling til{M, N};
    size_t accB = M * N * 4, xsB = 32, wsB = N * 4, yB = M * N * 2, rmB = 32;
    if (aclInit(nullptr) != ACL_SUCCESS || aclrtSetDevice(0) != ACL_SUCCESS) return 1;
    aclrtStream st = nullptr; aclrtCreateStream(&st);
    uint8_t *aH,*xH,*wH,*yH,*rH,*tH,*aD,*xD,*wD,*yD,*rD,*tD;
    aclrtMallocHost((void**)&aH, accB); aclrtMallocHost((void**)&xH, xsB); aclrtMallocHost((void**)&wH, wsB);
    aclrtMallocHost((void**)&yH, yB);   aclrtMallocHost((void**)&rH, rmB); aclrtMallocHost((void**)&tH, 32);
    aclrtMalloc((void**)&aD, accB, ACL_MEM_MALLOC_HUGE_FIRST); aclrtMalloc((void**)&xD, xsB, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&wD, wsB, ACL_MEM_MALLOC_HUGE_FIRST); aclrtMalloc((void**)&yD, yB, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&rD, rmB, ACL_MEM_MALLOC_HUGE_FIRST); aclrtMalloc((void**)&tD, 32, ACL_MEM_MALLOC_HUGE_FIRST);
    auto* acc = (int32_t*)aH; auto* xs = (float*)xH; auto* ws = (float*)wH; auto* y = (uint16_t*)yH; auto* rm = (float*)rH;
    std::memset(tH, 0, 32); std::memcpy(tH, &til, sizeof(til));
    for (uint32_t r = 0; r < M; ++r) {
        xs[r] = 0.5f * float((r % 3) + 1);
        for (uint32_t c = 0; c < N; ++c) { acc[r * N + c] = int32_t((r * 7 + c * 3) % 19) - 9; y[r * N + c] = 0; }
        rm[r] = -1e9f;
    }
    for (uint32_t c = 0; c < N; ++c) ws[c] = 0.25f * float((c % 4) + 1);
    aclrtMemcpy(aD, accB, aH, accB, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(xD, xsB, xH, xsB, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(wD, wsB, wH, wsB, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(tD, 32, tH, 32, ACL_MEMCPY_HOST_TO_DEVICE);
    ACLRT_LAUNCH_KERNEL(pertoken_dequant_custom)(cores, st, aD, xD, wD, yD, rD, tD);
    aclrtSynchronizeStream(st);
    aclrtMemcpy(yH, yB, yD, yB, ACL_MEMCPY_DEVICE_TO_HOST);
    aclrtMemcpy(rH, rmB, rD, rmB, ACL_MEMCPY_DEVICE_TO_HOST);
    bool ok = true;
    for (uint32_t r = 0; r < M; ++r) {
        double best = -1e30;
        for (uint32_t c = 0; c < N; ++c) {
            double exp = double(acc[r * N + c]) * ws[c] * xs[r];
            if (exp > best) best = exp;
            if (std::fabs(double(fp16_to_f32(y[r * N + c])) - exp) > 5e-3) ok = false;
        }
        if (std::fabs(double(rm[r]) - best) > 1e-4) ok = false;
    }
    aclrtFree(aD); aclrtFree(xD); aclrtFree(wD); aclrtFree(yD); aclrtFree(rD); aclrtFree(tD);
    aclrtFreeHost(aH); aclrtFreeHost(xH); aclrtFreeHost(wH); aclrtFreeHost(yH); aclrtFreeHost(rH); aclrtFreeHost(tH);
    aclrtDestroyStream(st); aclrtResetDevice(0); aclFinalize();
    return ok ? 0 : 1;
}
"""

sys.exit(run_official_exercise("kernel.cpp", CPU_MAIN, SIM_MAIN))
