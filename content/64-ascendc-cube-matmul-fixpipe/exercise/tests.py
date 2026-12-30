import sys
sys.path.insert(0, "/opt/cann_runner")
from cann_exercise_helper import run_official_exercise

CPU_MAIN = r"""
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "tikicpulib.h"

extern "C" __global__ __aicore__ void mm_cube_custom(GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR tilingGm);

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
static TCubeTiling make_tiling(int32_t M, int32_t N, int32_t K, int32_t bM, int32_t bN, int32_t bK) {
    TCubeTiling t{};
    t.usedCoreNum = 1;
    t.M = M; t.N = N; t.Ka = K; t.Kb = K;
    t.singleCoreM = M; t.singleCoreN = N; t.singleCoreK = K;
    t.baseM = bM; t.baseN = bN; t.baseK = bK;
    t.depthA1 = 1; t.depthB1 = 1;
    t.stepM = 1; t.stepN = 1; t.stepKa = 1; t.stepKb = 1;
    t.batchM = 1; t.batchN = 1; t.singleBatchM = 1; t.singleBatchN = 1;
    return t;
}

static bool run_case(const char* name, int32_t M, int32_t N, int32_t K, int32_t bM, int32_t bN, int32_t bK) {
    TCubeTiling til = make_tiling(M, N, K, bM, bN, bK);
    size_t aB = M * K * 2, bB = K * N * 2, cB = M * N * 4, tB = sizeof(TCubeTiling) + 32;
    auto* a = (uint16_t*)AscendC::GmAlloc(aB);
    auto* b = (uint16_t*)AscendC::GmAlloc(bB);
    auto* c = (float*)AscendC::GmAlloc(cB);
    auto* t = (uint8_t*)AscendC::GmAlloc(tB);
    std::memset(t, 0, tB); std::memcpy(t, &til, sizeof(til));
    for (int i = 0; i < M * K; ++i) a[i] = f32_to_fp16(float((i % 7) - 3) * 0.5f);
    for (int i = 0; i < K * N; ++i) b[i] = f32_to_fp16(float((i % 5) - 2) * 0.5f);
    std::memset(c, 0, cB);
    AscendC::SetKernelMode(KernelMode::AIC_MODE);
    ICPU_RUN_KF(mm_cube_custom, 1, (uint8_t*)a, (uint8_t*)b, (uint8_t*)c, t);
    double maxErr = 0.0;
    for (int m = 0; m < M; ++m)
        for (int n = 0; n < N; ++n) {
            double acc = 0.0;
            for (int k = 0; k < K; ++k) acc += double(fp16_to_f32(a[m * K + k])) * double(fp16_to_f32(b[k * N + n]));
            double err = std::fabs(double(c[m * N + n]) - acc);
            if (err > maxErr) maxErr = err;
        }
    AscendC::GmFree((uint8_t*)a); AscendC::GmFree((uint8_t*)b); AscendC::GmFree((uint8_t*)c); AscendC::GmFree(t);
    if (maxErr > 1e-3) {
        std::cout << "[FAIL] " << name << " | max_abs_err=" << maxErr << std::endl;
        return false;
    }
    std::cout << "[PASS] " << name << " (max_abs_err=" << maxErr << ")" << std::endl;
    return true;
}

int main() {
    bool ok = true;
    ok &= run_case("单块矩阵乘 16x16x16", 16, 16, 16, 16, 16, 16);
    ok &= run_case("分块累加矩阵乘 32x32x32 base=16", 32, 32, 32, 16, 16, 16);
    return ok ? 0 : 1;
}
"""

SIM_MAIN = r"""
#include <cmath>
#include <cstdint>
#include <cstring>
#include "acl/acl.h"
#include "kernel_tiling/kernel_tiling.h"
#include "aclrtlaunch_mm_cube_custom.h"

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
    constexpr int32_t M = 32, N = 32, K = 32;
    TCubeTiling til{};
    til.usedCoreNum = 1; til.M = M; til.N = N; til.Ka = K; til.Kb = K;
    til.singleCoreM = M; til.singleCoreN = N; til.singleCoreK = K;
    til.baseM = 16; til.baseN = 16; til.baseK = 16;
    til.depthA1 = 1; til.depthB1 = 1; til.stepM = 1; til.stepN = 1; til.stepKa = 1; til.stepKb = 1;
    til.batchM = 1; til.batchN = 1; til.singleBatchM = 1; til.singleBatchN = 1;
    size_t aB = M * K * 2, bB = K * N * 2, cB = M * N * 4, tB = sizeof(TCubeTiling) + 32;
    if (aclInit(nullptr) != ACL_SUCCESS || aclrtSetDevice(0) != ACL_SUCCESS) return 1;
    aclrtStream st = nullptr; aclrtCreateStream(&st);
    uint8_t *aH,*bH,*cH,*tH,*aD,*bD,*cD,*tD;
    aclrtMallocHost((void**)&aH, aB); aclrtMallocHost((void**)&bH, bB);
    aclrtMallocHost((void**)&cH, cB); aclrtMallocHost((void**)&tH, tB);
    aclrtMalloc((void**)&aD, aB, ACL_MEM_MALLOC_HUGE_FIRST); aclrtMalloc((void**)&bD, bB, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&cD, cB, ACL_MEM_MALLOC_HUGE_FIRST); aclrtMalloc((void**)&tD, tB, ACL_MEM_MALLOC_HUGE_FIRST);
    std::memset(tH, 0, tB); std::memcpy(tH, &til, sizeof(til));
    auto* a = (uint16_t*)aH; auto* b = (uint16_t*)bH; auto* c = (float*)cH;
    for (int i = 0; i < M * K; ++i) a[i] = f32_to_fp16(float((i % 7) - 3) * 0.5f);
    for (int i = 0; i < K * N; ++i) b[i] = f32_to_fp16(float((i % 5) - 2) * 0.5f);
    aclrtMemcpy(aD, aB, aH, aB, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(bD, bB, bH, bB, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(tD, tB, tH, tB, ACL_MEMCPY_HOST_TO_DEVICE);
    ACLRT_LAUNCH_KERNEL(mm_cube_custom)(1, st, aD, bD, cD, tD);
    aclrtSynchronizeStream(st);
    aclrtMemcpy(cH, cB, cD, cB, ACL_MEMCPY_DEVICE_TO_HOST);
    bool ok = true;
    for (int m = 0; m < M; ++m)
        for (int n = 0; n < N; ++n) {
            double acc = 0.0;
            for (int k = 0; k < K; ++k) acc += double(fp16_to_f32(a[m * K + k])) * double(fp16_to_f32(b[k * N + n]));
            if (std::fabs(double(c[m * N + n]) - acc) > 1e-3) ok = false;
        }
    aclrtFree(aD); aclrtFree(bD); aclrtFree(cD); aclrtFree(tD);
    aclrtFreeHost(aH); aclrtFreeHost(bH); aclrtFreeHost(cH); aclrtFreeHost(tH);
    aclrtDestroyStream(st); aclrtResetDevice(0); aclFinalize();
    return ok ? 0 : 1;
}
"""

sys.exit(run_official_exercise("kernel.cpp", CPU_MAIN, SIM_MAIN))
