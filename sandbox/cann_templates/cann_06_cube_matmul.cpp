// 官方 CANN 8.5.0 · 纯 AIC Cube Matmul（ASCENDC_CUBE_ONLY + matmul::MatmulImpl）
// 实测产出真实 910B1 Cube 流水：MOV_OUT_TO_L1_MULTI_ND2NZ -> LOAD_L1_TO_DST_3DV2 -> MMAD -> FIX_L0C_TO_DST
#define ASCENDC_CUBE_ONLY
#include "kernel_operator.h"
#include "lib/matmul_intf.h"

#define MM_TILING_COPY(dst, srcGm)                                               \
    do {                                                                         \
        const __gm__ uint32_t *s_ = reinterpret_cast<const __gm__ uint32_t *>(srcGm); \
        uint32_t *d_ = reinterpret_cast<uint32_t *>(&(dst));                     \
        for (size_t i_ = 0; i_ < sizeof(dst) / sizeof(uint32_t); ++i_) {         \
            d_[i_] = s_[i_];                                                     \
        }                                                                        \
    } while (0)

constexpr uint32_t MM_M = 32;
constexpr uint32_t MM_N = 32;
constexpr uint32_t MM_K = 32;

extern "C" __global__ __aicore__ void matmul_cube_custom(GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR tilingGm)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    TCubeTiling tiling;
    MM_TILING_COPY(tiling, tilingGm);

    using AType = matmul::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, half>;
    using BType = matmul::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, half>;
    using CType = matmul::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, float>;

    AscendC::GlobalTensor<half> aGm, bGm;
    AscendC::GlobalTensor<float> cGm;
    aGm.SetGlobalBuffer((__gm__ half *)a, MM_M * MM_K);
    bGm.SetGlobalBuffer((__gm__ half *)b, MM_K * MM_N);
    cGm.SetGlobalBuffer((__gm__ float *)c, MM_M * MM_N);

    AscendC::TPipe pipe;
    matmul::MatmulImpl<AType, BType, CType> mm;
    mm.SetSubBlockIdx(0);
    mm.Init(&tiling, &pipe);
    mm.SetTensorA(aGm);
    mm.SetTensorB(bGm);
    mm.IterateAll(cGm);
    mm.End();
}

#ifndef ASCENDC_KERNEL_ONLY
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include "kernel_tiling/kernel_tiling.h"

#ifdef ASCENDC_CPU_DEBUG
#include "tikicpulib.h"
#else
#include "acl/acl.h"
#include "aclrtlaunch_matmul_cube_custom.h"
#endif

static inline uint16_t f32_to_fp16(float f)
{
    uint32_t u = 0;
    __builtin_memcpy(&u, &f, sizeof(u));
    uint32_t sign = (u >> 31) & 1u;
    int32_t exp = static_cast<int32_t>((u >> 23) & 0xFFu) - 127;
    uint32_t mant = u & 0x7FFFFFu;
    if (exp < -14) return static_cast<uint16_t>(sign << 15);
    if (exp > 15) return static_cast<uint16_t>((sign << 15) | 0x7C00u);
    return static_cast<uint16_t>((sign << 15) | (static_cast<uint32_t>(exp + 15) << 10) | (mant >> 13));
}

static inline float fp16_to_f32(uint16_t h)
{
    uint32_t sign = (static_cast<uint32_t>(h) >> 15) & 1u;
    uint32_t exp  = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
    uint32_t mant = static_cast<uint32_t>(h) & 0x3FFu;
    uint32_t out = 0;
    if (exp == 0) out = (sign << 31);
    else if (exp == 31) out = (sign << 31) | 0x7F800000u | (mant << 13);
    else out = (sign << 31) | ((exp + 112u) << 23) | (mant << 13);
    float f = 0.0f;
    __builtin_memcpy(&f, &out, sizeof(f));
    return f;
}

static inline TCubeTiling makeCubeTiling(int32_t M, int32_t N, int32_t K, int32_t baseM, int32_t baseN, int32_t baseK)
{
    TCubeTiling t{};
    t.usedCoreNum = 1;
    t.M = M; t.N = N; t.Ka = K; t.Kb = K;
    t.singleCoreM = M; t.singleCoreN = N; t.singleCoreK = K;
    t.baseM = baseM; t.baseN = baseN; t.baseK = baseK;
    t.depthA1 = 1; t.depthB1 = 1;
    t.stepM = 1; t.stepN = 1; t.stepKa = 1; t.stepKb = 1;
    t.iterateOrder = 0;
    t.batchM = 1; t.batchN = 1; t.singleBatchM = 1; t.singleBatchN = 1;
    t.isBias = 0;
    return t;
}

int main()
{
    constexpr int32_t M = 32, N = 32, K = 32;
    TCubeTiling tiling = makeCubeTiling(M, N, K, 16, 16, 16);
    constexpr size_t aBytes = M * K * sizeof(uint16_t);
    constexpr size_t bBytes = K * N * sizeof(uint16_t);
    constexpr size_t cBytes = M * N * sizeof(float);
    constexpr size_t tBytes = sizeof(TCubeTiling) + 32;

    auto init = [&](uint16_t *a, uint16_t *b, float *c, uint8_t *tBuf) {
        std::memset(tBuf, 0, tBytes);
        std::memcpy(tBuf, &tiling, sizeof(TCubeTiling));
        for (int i = 0; i < M * K; ++i) a[i] = f32_to_fp16(static_cast<float>((i % 7) - 3) * 0.5f);
        for (int i = 0; i < K * N; ++i) b[i] = f32_to_fp16(static_cast<float>((i % 5) - 2) * 0.5f);
        std::memset(c, 0, cBytes);
    };

#ifdef ASCENDC_CPU_DEBUG
    uint8_t *aBuf = static_cast<uint8_t *>(AscendC::GmAlloc(aBytes));
    uint8_t *bBuf = static_cast<uint8_t *>(AscendC::GmAlloc(bBytes));
    uint8_t *cBuf = static_cast<uint8_t *>(AscendC::GmAlloc(cBytes));
    uint8_t *tBuf = static_cast<uint8_t *>(AscendC::GmAlloc(tBytes));
    uint16_t *ah = reinterpret_cast<uint16_t *>(aBuf);
    uint16_t *bh = reinterpret_cast<uint16_t *>(bBuf);
    float *cf = reinterpret_cast<float *>(cBuf);
    init(ah, bh, cf, tBuf);
    AscendC::SetKernelMode(KernelMode::AIC_MODE);
    ICPU_RUN_KF(matmul_cube_custom, 1, aBuf, bBuf, cBuf, tBuf);
#else
    if (aclInit(nullptr) != ACL_SUCCESS) return 1;
    if (aclrtSetDevice(0) != ACL_SUCCESS) return 1;
    aclrtStream s = nullptr;
    aclrtCreateStream(&s);
    uint8_t *aH = nullptr, *bH = nullptr, *cH = nullptr, *tH = nullptr;
    uint8_t *aD = nullptr, *bD = nullptr, *cD = nullptr, *tD = nullptr;
    aclrtMallocHost(reinterpret_cast<void **>(&aH), aBytes);
    aclrtMallocHost(reinterpret_cast<void **>(&bH), bBytes);
    aclrtMallocHost(reinterpret_cast<void **>(&cH), cBytes);
    aclrtMallocHost(reinterpret_cast<void **>(&tH), tBytes);
    aclrtMalloc(reinterpret_cast<void **>(&aD), aBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(reinterpret_cast<void **>(&bD), bBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(reinterpret_cast<void **>(&cD), cBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(reinterpret_cast<void **>(&tD), tBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    uint16_t *ah = reinterpret_cast<uint16_t *>(aH);
    uint16_t *bh = reinterpret_cast<uint16_t *>(bH);
    float *cf = reinterpret_cast<float *>(cH);
    init(ah, bh, cf, tH);
    aclrtMemcpy(aD, aBytes, aH, aBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(bD, bBytes, bH, bBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(tD, tBytes, tH, tBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    ACLRT_LAUNCH_KERNEL(matmul_cube_custom)(1, s, aD, bD, cD, tD);
    aclrtSynchronizeStream(s);
    aclrtMemcpy(cH, cBytes, cD, cBytes, ACL_MEMCPY_DEVICE_TO_HOST);
#endif

    double maxErr = 0.0;
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            double acc = 0.0;
            for (int k = 0; k < K; ++k) {
                acc += static_cast<double>(fp16_to_f32(ah[m * K + k])) *
                       static_cast<double>(fp16_to_f32(bh[k * N + n]));
            }
            double err = std::fabs(static_cast<double>(cf[m * N + n]) - acc);
            if (err > maxErr) maxErr = err;
        }
    }

#ifdef ASCENDC_CPU_DEBUG
    AscendC::GmFree(aBuf); AscendC::GmFree(bBuf); AscendC::GmFree(cBuf); AscendC::GmFree(tBuf);
#else
    aclrtFree(aD); aclrtFree(bD); aclrtFree(cD); aclrtFree(tD);
    aclrtFreeHost(aH); aclrtFreeHost(bH); aclrtFreeHost(cH); aclrtFreeHost(tH);
    aclrtDestroyStream(s); aclrtResetDevice(0); aclFinalize();
#endif

    if (maxErr > 1e-3) {
        std::cerr << "[FAIL] matmul_cube_custom max_abs_err=" << maxErr << std::endl;
        return 1;
    }
    std::cout << "[PASS] matmul_cube_custom (FP16->FP32, 32x32x32, base=16x16x16, max_abs_err="
              << maxErr << ")" << std::endl;
    return 0;
}
#endif
