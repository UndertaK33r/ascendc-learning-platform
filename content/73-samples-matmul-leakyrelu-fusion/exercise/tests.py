import sys
sys.path.insert(0, "/opt/cann_runner")
from cann_exercise_helper import run_official_exercise

CUBE_MM_CPP = r"""
#define ASCENDC_CUBE_ONLY
#include "kernel_operator.h"
#include "lib/matmul_intf.h"

extern "C" __global__ __aicore__ void cube_mm_stage(GM_ADDR a, GM_ADDR b, GM_ADDR wsC, GM_ADDR tilingGm)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    TCubeTiling tiling;
    const __gm__ uint32_t *s = reinterpret_cast<const __gm__ uint32_t *>(tilingGm);
    uint32_t *d = reinterpret_cast<uint32_t *>(&tiling);
    for (size_t i = 0; i < sizeof(tiling) / sizeof(uint32_t); ++i) d[i] = s[i];
    using AType = matmul::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, half>;
    using BType = matmul::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, half>;
    using CType = matmul::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, float>;
    AscendC::GlobalTensor<half> aGm, bGm;
    AscendC::GlobalTensor<float> cGm;
    aGm.SetGlobalBuffer((__gm__ half *)a, static_cast<uint64_t>(tiling.M) * tiling.Ka);
    bGm.SetGlobalBuffer((__gm__ half *)b, static_cast<uint64_t>(tiling.Kb) * tiling.N);
    cGm.SetGlobalBuffer((__gm__ float *)wsC, static_cast<uint64_t>(tiling.M) * tiling.N);
    AscendC::TPipe pipe;
    matmul::MatmulImpl<AType, BType, CType> mm;
    mm.SetSubBlockIdx(0);
    mm.Init(&tiling, &pipe);
    mm.SetTensorA(aGm);
    mm.SetTensorB(bGm);
    mm.IterateAll(cGm);
    mm.End();
}
"""

CPU_MAIN = r"""
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "tikicpulib.h"

extern "C" __global__ __aicore__ void cube_mm_stage(GM_ADDR a, GM_ADDR b, GM_ADDR wsC, GM_ADDR tilingGm);
extern "C" __global__ __aicore__ void matmul_leakyrelu_epilogue_custom(GM_ADDR wsC, GM_ADDR outY, GM_ADDR tilingGm);

struct EpilogueTiling { uint32_t totalElements; uint32_t tileLength; float dequantScale; float alpha; };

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

static bool run_case(const char* name, int32_t M, int32_t N, int32_t K, float scale, float alpha, uint32_t vecCores) {
    TCubeTiling ct{};
    ct.usedCoreNum = 1; ct.M = M; ct.N = N; ct.Ka = K; ct.Kb = K;
    ct.singleCoreM = M; ct.singleCoreN = N; ct.singleCoreK = K;
    ct.baseM = 16; ct.baseN = 16; ct.baseK = 16;
    ct.depthA1 = 1; ct.depthB1 = 1; ct.stepM = 1; ct.stepN = 1; ct.stepKa = 1; ct.stepKb = 1;
    ct.batchM = 1; ct.batchN = 1; ct.singleBatchM = 1; ct.singleBatchN = 1;
    EpilogueTiling et{uint32_t(M * N), 64, scale, alpha};

    auto* a = (uint16_t*)AscendC::GmAlloc(M * K * 2);
    auto* b = (uint16_t*)AscendC::GmAlloc(K * N * 2);
    auto* ws = (float*)AscendC::GmAlloc(M * N * 4);
    auto* out = (uint16_t*)AscendC::GmAlloc(M * N * 2);
    auto* ctBuf = (uint8_t*)AscendC::GmAlloc(sizeof(TCubeTiling) + 32);
    auto* etBuf = (uint8_t*)AscendC::GmAlloc(32);
    std::memset(ctBuf, 0, sizeof(TCubeTiling) + 32); std::memcpy(ctBuf, &ct, sizeof(ct));
    std::memset(etBuf, 0, 32); std::memcpy(etBuf, &et, sizeof(et));
    for (int i = 0; i < M * K; ++i) a[i] = f32_to_fp16(float((i % 7) - 3) * 0.5f);
    for (int i = 0; i < K * N; ++i) b[i] = f32_to_fp16(float((i % 5) - 2) * 0.5f);
    std::memset(ws, 0, M * N * 4); std::memset(out, 0, M * N * 2);

    AscendC::SetKernelMode(KernelMode::AIC_MODE);
    ICPU_RUN_KF(cube_mm_stage, 1, (uint8_t*)a, (uint8_t*)b, (uint8_t*)ws, ctBuf);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(matmul_leakyrelu_epilogue_custom, vecCores, (uint8_t*)ws, (uint8_t*)out, etBuf);

    double maxErr = 0.0;
    for (int m = 0; m < M; ++m)
        for (int n = 0; n < N; ++n) {
            double acc = 0.0;
            for (int k = 0; k < K; ++k) acc += double(fp16_to_f32(a[m * K + k])) * double(fp16_to_f32(b[k * N + n]));
            double sc = acc * scale;
            double exp = sc > 0.0 ? sc : alpha * sc;
            double err = std::fabs(double(fp16_to_f32(out[m * N + n])) - exp);
            if (err > maxErr) maxErr = err;
        }
    AscendC::GmFree((uint8_t*)a); AscendC::GmFree((uint8_t*)b); AscendC::GmFree((uint8_t*)ws);
    AscendC::GmFree((uint8_t*)out); AscendC::GmFree(ctBuf); AscendC::GmFree(etBuf);
    if (maxErr > 5e-3) {
        std::cout << "[FAIL] " << name << " | max_abs_err=" << maxErr << std::endl;
        return false;
    }
    std::cout << "[PASS] " << name << " (max_abs_err=" << maxErr << ")" << std::endl;
    return true;
}

int main() {
    bool ok = true;
    ok &= run_case("Cube+Vec融合 32x32x32 scale=0.5 alpha=0.25", 32, 32, 32, 0.5f, 0.25f, 2);
    ok &= run_case("负 alpha 兼容 16x16x16 scale=0.25 alpha=-0.2", 16, 16, 16, 0.25f, -0.2f, 2);
    return ok ? 0 : 1;
}
"""

SIM_MAIN = r"""
#include <cmath>
#include <cstdint>
#include <cstring>
#include "acl/acl.h"
#include "kernel_tiling/kernel_tiling.h"
#include "aclrtlaunch_cube_mm_stage.h"
#include "aclrtlaunch_matmul_leakyrelu_epilogue_custom.h"

struct EpilogueTiling { uint32_t totalElements; uint32_t tileLength; float dequantScale; float alpha; };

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
    constexpr float scale = 0.5f, alpha = 0.25f;
    TCubeTiling ct{};
    ct.usedCoreNum = 1; ct.M = M; ct.N = N; ct.Ka = K; ct.Kb = K;
    ct.singleCoreM = M; ct.singleCoreN = N; ct.singleCoreK = K;
    ct.baseM = 16; ct.baseN = 16; ct.baseK = 16;
    ct.depthA1 = 1; ct.depthB1 = 1; ct.stepM = 1; ct.stepN = 1; ct.stepKa = 1; ct.stepKb = 1;
    ct.batchM = 1; ct.batchN = 1; ct.singleBatchM = 1; ct.singleBatchN = 1;
    EpilogueTiling et{uint32_t(M * N), 64, scale, alpha};
    size_t aB = M * K * 2, bB = K * N * 2, wB = M * N * 4, oB = M * N * 2, ctB = sizeof(TCubeTiling) + 32;
    if (aclInit(nullptr) != ACL_SUCCESS || aclrtSetDevice(0) != ACL_SUCCESS) return 1;
    aclrtStream st = nullptr; aclrtCreateStream(&st);
    uint8_t *aH,*bH,*oH,*ctH,*etH,*aD,*bD,*wD,*oD,*ctD,*etD;
    aclrtMallocHost((void**)&aH, aB); aclrtMallocHost((void**)&bH, bB); aclrtMallocHost((void**)&oH, oB);
    aclrtMallocHost((void**)&ctH, ctB); aclrtMallocHost((void**)&etH, 32);
    aclrtMalloc((void**)&aD, aB, ACL_MEM_MALLOC_HUGE_FIRST); aclrtMalloc((void**)&bD, bB, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&wD, wB, ACL_MEM_MALLOC_HUGE_FIRST); aclrtMalloc((void**)&oD, oB, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&ctD, ctB, ACL_MEM_MALLOC_HUGE_FIRST); aclrtMalloc((void**)&etD, 32, ACL_MEM_MALLOC_HUGE_FIRST);
    auto* a = (uint16_t*)aH; auto* b = (uint16_t*)bH; auto* o = (uint16_t*)oH;
    for (int i = 0; i < M * K; ++i) a[i] = f32_to_fp16(float((i % 7) - 3) * 0.5f);
    for (int i = 0; i < K * N; ++i) b[i] = f32_to_fp16(float((i % 5) - 2) * 0.5f);
    std::memset(ctH, 0, ctB); std::memcpy(ctH, &ct, sizeof(ct));
    std::memset(etH, 0, 32); std::memcpy(etH, &et, sizeof(et));
    aclrtMemcpy(aD, aB, aH, aB, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(bD, bB, bH, bB, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(ctD, ctB, ctH, ctB, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(etD, 32, etH, 32, ACL_MEMCPY_HOST_TO_DEVICE);
    ACLRT_LAUNCH_KERNEL(cube_mm_stage)(1, st, aD, bD, wD, ctD);
    ACLRT_LAUNCH_KERNEL(matmul_leakyrelu_epilogue_custom)(2, st, wD, oD, etD);
    aclrtSynchronizeStream(st);
    aclrtMemcpy(oH, oB, oD, oB, ACL_MEMCPY_DEVICE_TO_HOST);
    bool ok = true;
    for (int m = 0; m < M; ++m)
        for (int n = 0; n < N; ++n) {
            double acc = 0.0;
            for (int k = 0; k < K; ++k) acc += double(fp16_to_f32(a[m * K + k])) * double(fp16_to_f32(b[k * N + n]));
            double sc = acc * scale;
            double exp = sc > 0.0 ? sc : alpha * sc;
            if (std::fabs(double(fp16_to_f32(o[m * N + n])) - exp) > 5e-3) ok = false;
        }
    aclrtFree(aD); aclrtFree(bD); aclrtFree(wD); aclrtFree(oD); aclrtFree(ctD); aclrtFree(etD);
    aclrtFreeHost(aH); aclrtFreeHost(bH); aclrtFreeHost(oH); aclrtFreeHost(ctH); aclrtFreeHost(etH);
    aclrtDestroyStream(st); aclrtResetDevice(0); aclFinalize();
    return ok ? 0 : 1;
}
"""

sys.exit(run_official_exercise("kernel.cpp", CPU_MAIN, SIM_MAIN, extra_kernel_files={"cube_mm.cpp": CUBE_MM_CPP}))
