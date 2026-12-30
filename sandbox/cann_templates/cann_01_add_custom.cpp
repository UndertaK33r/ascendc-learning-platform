// 官方 CANN 8.5.0 · AddCustom 三段流水（双缓冲 FP16）
// 同一份源码支持「官方 camodel（bisheng + msprof）」与「官方 CPU 孪生（tikicpulib）」双模式。
#include "kernel_operator.h"

constexpr int32_t TOTAL_LENGTH = 256;
constexpr int32_t USE_CORE_NUM = 1;
constexpr int32_t BLOCK_LENGTH = TOTAL_LENGTH / USE_CORE_NUM;
constexpr int32_t TILE_NUM = 2;
constexpr int32_t BUFFER_NUM = 2;
constexpr int32_t TILE_LENGTH = BLOCK_LENGTH / TILE_NUM / BUFFER_NUM;

class KernelAdd {
public:
    __aicore__ inline KernelAdd() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z)
    {
        xGm.SetGlobalBuffer((__gm__ half *)x + BLOCK_LENGTH * AscendC::GetBlockIdx(), BLOCK_LENGTH);
        yGm.SetGlobalBuffer((__gm__ half *)y + BLOCK_LENGTH * AscendC::GetBlockIdx(), BLOCK_LENGTH);
        zGm.SetGlobalBuffer((__gm__ half *)z + BLOCK_LENGTH * AscendC::GetBlockIdx(), BLOCK_LENGTH);
        pipe.InitBuffer(inQueueX, BUFFER_NUM, TILE_LENGTH * sizeof(half));
        pipe.InitBuffer(inQueueY, BUFFER_NUM, TILE_LENGTH * sizeof(half));
        pipe.InitBuffer(outQueueZ, BUFFER_NUM, TILE_LENGTH * sizeof(half));
    }

    __aicore__ inline void Process()
    {
        constexpr int32_t loopCount = TILE_NUM * BUFFER_NUM;
        for (int32_t i = 0; i < loopCount; i++) {
            CopyIn(i);
            Compute(i);
            CopyOut(i);
        }
    }

private:
    __aicore__ inline void CopyIn(int32_t progress)
    {
        AscendC::LocalTensor<half> xLocal = inQueueX.AllocTensor<half>();
        AscendC::LocalTensor<half> yLocal = inQueueY.AllocTensor<half>();
        AscendC::DataCopy(xLocal, xGm[progress * TILE_LENGTH], TILE_LENGTH);
        AscendC::DataCopy(yLocal, yGm[progress * TILE_LENGTH], TILE_LENGTH);
        inQueueX.EnQue(xLocal);
        inQueueY.EnQue(yLocal);
    }

    __aicore__ inline void Compute(int32_t)
    {
        AscendC::LocalTensor<half> xLocal = inQueueX.DeQue<half>();
        AscendC::LocalTensor<half> yLocal = inQueueY.DeQue<half>();
        AscendC::LocalTensor<half> zLocal = outQueueZ.AllocTensor<half>();
        AscendC::Add(zLocal, xLocal, yLocal, TILE_LENGTH);
        outQueueZ.EnQue<half>(zLocal);
        inQueueX.FreeTensor(xLocal);
        inQueueY.FreeTensor(yLocal);
    }

    __aicore__ inline void CopyOut(int32_t progress)
    {
        AscendC::LocalTensor<half> zLocal = outQueueZ.DeQue<half>();
        AscendC::DataCopy(zGm[progress * TILE_LENGTH], zLocal, TILE_LENGTH);
        outQueueZ.FreeTensor(zLocal);
    }

private:
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, BUFFER_NUM> inQueueX, inQueueY;
    AscendC::TQue<AscendC::QuePosition::VECOUT, BUFFER_NUM> outQueueZ;
    AscendC::GlobalTensor<half> xGm, yGm, zGm;
};

extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z)
{
    KernelAdd op;
    op.Init(x, y, z);
    op.Process();
}

#ifndef ASCENDC_KERNEL_ONLY
#include <cmath>
#include <cstdint>
#include <iostream>

#ifdef ASCENDC_CPU_DEBUG
#include "tikicpulib.h"
#else
#include "acl/acl.h"
#include "aclrtlaunch_add_custom.h"
#endif

static inline float fp16_to_f32(uint16_t h)
{
    uint32_t sign = (static_cast<uint32_t>(h) >> 15) & 1u;
    uint32_t exp  = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
    uint32_t mant = static_cast<uint32_t>(h) & 0x3FFu;
    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) {
            out = sign << 31;
        } else {
            int e = -14;
            while ((mant & 0x400u) == 0) { mant <<= 1; --e; }
            mant &= 0x3FFu;
            out = (sign << 31) | (static_cast<uint32_t>(e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = (sign << 31) | 0x7F800000u | (mant << 13);
    } else {
        out = (sign << 31) | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    __builtin_memcpy(&f, &out, sizeof(f));
    return f;
}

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

int main()
{
    constexpr uint32_t blockDim = 1;
    constexpr size_t totalElements = 256;
    constexpr size_t byteSize = totalElements * sizeof(uint16_t);

#ifdef ASCENDC_CPU_DEBUG
    uint8_t *x = static_cast<uint8_t *>(AscendC::GmAlloc(byteSize));
    uint8_t *y = static_cast<uint8_t *>(AscendC::GmAlloc(byteSize));
    uint8_t *z = static_cast<uint8_t *>(AscendC::GmAlloc(byteSize));
    uint16_t *xh = reinterpret_cast<uint16_t *>(x);
    uint16_t *yh = reinterpret_cast<uint16_t *>(y);
    uint16_t *zh = reinterpret_cast<uint16_t *>(z);
    for (size_t i = 0; i < totalElements; ++i) {
        xh[i] = f32_to_fp16(static_cast<float>(i % 64) * 0.5f);
        yh[i] = f32_to_fp16(static_cast<float>((i * 3) % 64) * 0.25f);
        zh[i] = 0;
    }
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(add_custom, blockDim, x, y, z);
#else
    if (aclInit(nullptr) != ACL_SUCCESS) return 1;
    if (aclrtSetDevice(0) != ACL_SUCCESS) return 1;
    aclrtStream stream = nullptr;
    if (aclrtCreateStream(&stream) != ACL_SUCCESS) return 1;
    uint8_t *xHost = nullptr, *yHost = nullptr, *zHost = nullptr;
    uint8_t *xDev = nullptr, *yDev = nullptr, *zDev = nullptr;
    aclrtMallocHost(reinterpret_cast<void **>(&xHost), byteSize);
    aclrtMallocHost(reinterpret_cast<void **>(&yHost), byteSize);
    aclrtMallocHost(reinterpret_cast<void **>(&zHost), byteSize);
    aclrtMalloc(reinterpret_cast<void **>(&xDev), byteSize, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(reinterpret_cast<void **>(&yDev), byteSize, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(reinterpret_cast<void **>(&zDev), byteSize, ACL_MEM_MALLOC_HUGE_FIRST);
    uint16_t *xh = reinterpret_cast<uint16_t *>(xHost);
    uint16_t *yh = reinterpret_cast<uint16_t *>(yHost);
    uint16_t *zh = reinterpret_cast<uint16_t *>(zHost);
    for (size_t i = 0; i < totalElements; ++i) {
        xh[i] = f32_to_fp16(static_cast<float>(i % 64) * 0.5f);
        yh[i] = f32_to_fp16(static_cast<float>((i * 3) % 64) * 0.25f);
        zh[i] = 0;
    }
    aclrtMemcpy(xDev, byteSize, xHost, byteSize, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(yDev, byteSize, yHost, byteSize, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(zDev, byteSize, zHost, byteSize, ACL_MEMCPY_HOST_TO_DEVICE);
    ACLRT_LAUNCH_KERNEL(add_custom)(blockDim, stream, xDev, yDev, zDev);
    aclrtSynchronizeStream(stream);
    aclrtMemcpy(zHost, byteSize, zDev, byteSize, ACL_MEMCPY_DEVICE_TO_HOST);
#endif

    double maxErr = 0.0;
    size_t mismatches = 0;
    for (size_t i = 0; i < totalElements; ++i) {
        double got = static_cast<double>(fp16_to_f32(zh[i]));
        double exp = static_cast<double>(fp16_to_f32(xh[i])) + static_cast<double>(fp16_to_f32(yh[i]));
        double err = std::fabs(got - exp);
        if (err > maxErr) maxErr = err;
        if (err > 0.0) ++mismatches;
    }

#ifdef ASCENDC_CPU_DEBUG
    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(z);
#else
    aclrtFree(xDev); aclrtFree(yDev); aclrtFree(zDev);
    aclrtFreeHost(xHost); aclrtFreeHost(yHost); aclrtFreeHost(zHost);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();
#endif

    if (mismatches != 0) {
        std::cerr << "[FAIL] add_custom mismatches=" << mismatches << " max_abs_err=" << maxErr << std::endl;
        return 1;
    }
    std::cout << "[PASS] add_custom (FP16, blockDim=" << blockDim
              << ", N=" << totalElements << ", max_abs_err=" << maxErr << ")" << std::endl;
    return 0;
}
#endif
