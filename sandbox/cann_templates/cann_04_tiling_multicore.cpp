// 官方 CANN 8.5.0 · 多核动态 TilingData 下发（blockDim=2）
// 标准 Host/Kernel 参数分离：Host 侧填 TilingData，Kernel 侧通过 GetBlockIdx()/GetBlockNum() 切分。
#include "kernel_operator.h"

struct AddTilingData {
    uint32_t totalLength;
    uint32_t tileNum;
};

class KernelAddDynamic {
public:
    __aicore__ inline KernelAddDynamic() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, uint32_t totalLength, uint32_t tileNum)
    {
        uint32_t coreNum = AscendC::GetBlockNum();
        uint32_t coreIdx = AscendC::GetBlockIdx();
        blockLength = totalLength / coreNum;
        this->tileNum = tileNum;
        tileLength = blockLength / tileNum;

        xGm.SetGlobalBuffer((__gm__ half *)x + blockLength * coreIdx, blockLength);
        yGm.SetGlobalBuffer((__gm__ half *)y + blockLength * coreIdx, blockLength);
        zGm.SetGlobalBuffer((__gm__ half *)z + blockLength * coreIdx, blockLength);

        pipe.InitBuffer(inQueueX, 2, tileLength * sizeof(half));
        pipe.InitBuffer(inQueueY, 2, tileLength * sizeof(half));
        pipe.InitBuffer(outQueueZ, 2, tileLength * sizeof(half));
    }

    __aicore__ inline void Process()
    {
        for (uint32_t i = 0; i < tileNum; ++i) {
            AscendC::LocalTensor<half> xLocal = inQueueX.AllocTensor<half>();
            AscendC::LocalTensor<half> yLocal = inQueueY.AllocTensor<half>();
            AscendC::DataCopy(xLocal, xGm[i * tileLength], tileLength);
            AscendC::DataCopy(yLocal, yGm[i * tileLength], tileLength);
            inQueueX.EnQue(xLocal);
            inQueueY.EnQue(yLocal);

            AscendC::LocalTensor<half> xDeq = inQueueX.DeQue<half>();
            AscendC::LocalTensor<half> yDeq = inQueueY.DeQue<half>();
            AscendC::LocalTensor<half> zLocal = outQueueZ.AllocTensor<half>();
            AscendC::Add(zLocal, xDeq, yDeq, tileLength);
            outQueueZ.EnQue(zLocal);
            inQueueX.FreeTensor(xDeq);
            inQueueY.FreeTensor(yDeq);

            AscendC::LocalTensor<half> zDeq = outQueueZ.DeQue<half>();
            AscendC::DataCopy(zGm[i * tileLength], zDeq, tileLength);
            outQueueZ.FreeTensor(zDeq);
        }
    }

private:
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 2> inQueueX, inQueueY;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 2> outQueueZ;
    AscendC::GlobalTensor<half> xGm, yGm, zGm;
    uint32_t blockLength = 0;
    uint32_t tileNum = 0;
    uint32_t tileLength = 0;
};

extern "C" __global__ __aicore__ void add_dynamic_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR tilingGm)
{
    __gm__ AddTilingData *tiling = reinterpret_cast<__gm__ AddTilingData *>(tilingGm);
    KernelAddDynamic op;
    op.Init(x, y, z, tiling->totalLength, tiling->tileNum);
    op.Process();
}

#ifndef ASCENDC_KERNEL_ONLY
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>

#ifdef ASCENDC_CPU_DEBUG
#include "tikicpulib.h"
#else
#include "acl/acl.h"
#include "aclrtlaunch_add_dynamic_custom.h"
#endif

struct HostAddTilingData {
    uint32_t totalLength;
    uint32_t tileNum;
};

static inline float fp16_to_f32(uint16_t h)
{
    uint32_t sign = (static_cast<uint32_t>(h) >> 15) & 1u;
    uint32_t exp  = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
    uint32_t mant = static_cast<uint32_t>(h) & 0x3FFu;
    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) { out = sign << 31; }
        else {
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
    constexpr uint32_t blockDim = 2;
    constexpr uint32_t totalElements = 512;
    constexpr uint32_t tileNum = 4;
    constexpr size_t byteSize = totalElements * sizeof(uint16_t);
    constexpr size_t tilingBytes = 32; // 32B aligned GM buffer
    HostAddTilingData tiling{totalElements, tileNum};

#ifdef ASCENDC_CPU_DEBUG
    uint8_t *x = static_cast<uint8_t *>(AscendC::GmAlloc(byteSize));
    uint8_t *y = static_cast<uint8_t *>(AscendC::GmAlloc(byteSize));
    uint8_t *z = static_cast<uint8_t *>(AscendC::GmAlloc(byteSize));
    uint8_t *t = static_cast<uint8_t *>(AscendC::GmAlloc(tilingBytes));
    std::memset(t, 0, tilingBytes);
    std::memcpy(t, &tiling, sizeof(tiling));
    uint16_t *xh = reinterpret_cast<uint16_t *>(x);
    uint16_t *yh = reinterpret_cast<uint16_t *>(y);
    uint16_t *zh = reinterpret_cast<uint16_t *>(z);
    for (size_t i = 0; i < totalElements; ++i) {
        xh[i] = f32_to_fp16(static_cast<float>(i % 32) * 0.5f);
        yh[i] = f32_to_fp16(static_cast<float>((i * 5) % 32) * 0.25f);
        zh[i] = 0;
    }
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(add_dynamic_custom, blockDim, x, y, z, t);
#else
    if (aclInit(nullptr) != ACL_SUCCESS) return 1;
    if (aclrtSetDevice(0) != ACL_SUCCESS) return 1;
    aclrtStream stream = nullptr;
    if (aclrtCreateStream(&stream) != ACL_SUCCESS) return 1;
    uint8_t *xHost = nullptr, *yHost = nullptr, *zHost = nullptr, *tHost = nullptr;
    uint8_t *xDev = nullptr, *yDev = nullptr, *zDev = nullptr, *tDev = nullptr;
    aclrtMallocHost(reinterpret_cast<void **>(&xHost), byteSize);
    aclrtMallocHost(reinterpret_cast<void **>(&yHost), byteSize);
    aclrtMallocHost(reinterpret_cast<void **>(&zHost), byteSize);
    aclrtMallocHost(reinterpret_cast<void **>(&tHost), tilingBytes);
    aclrtMalloc(reinterpret_cast<void **>(&xDev), byteSize, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(reinterpret_cast<void **>(&yDev), byteSize, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(reinterpret_cast<void **>(&zDev), byteSize, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(reinterpret_cast<void **>(&tDev), tilingBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    std::memset(tHost, 0, tilingBytes);
    std::memcpy(tHost, &tiling, sizeof(tiling));
    uint16_t *xh = reinterpret_cast<uint16_t *>(xHost);
    uint16_t *yh = reinterpret_cast<uint16_t *>(yHost);
    uint16_t *zh = reinterpret_cast<uint16_t *>(zHost);
    for (size_t i = 0; i < totalElements; ++i) {
        xh[i] = f32_to_fp16(static_cast<float>(i % 32) * 0.5f);
        yh[i] = f32_to_fp16(static_cast<float>((i * 5) % 32) * 0.25f);
        zh[i] = 0;
    }
    aclrtMemcpy(xDev, byteSize, xHost, byteSize, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(yDev, byteSize, yHost, byteSize, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(zDev, byteSize, zHost, byteSize, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(tDev, tilingBytes, tHost, tilingBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    ACLRT_LAUNCH_KERNEL(add_dynamic_custom)(blockDim, stream, xDev, yDev, zDev, tDev);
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
    AscendC::GmFree(x); AscendC::GmFree(y); AscendC::GmFree(z); AscendC::GmFree(t);
#else
    aclrtFree(xDev); aclrtFree(yDev); aclrtFree(zDev); aclrtFree(tDev);
    aclrtFreeHost(xHost); aclrtFreeHost(yHost); aclrtFreeHost(zHost); aclrtFreeHost(tHost);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();
#endif

    if (mismatches != 0) {
        std::cerr << "[FAIL] add_dynamic_custom mismatches=" << mismatches << " max_abs_err=" << maxErr << std::endl;
        return 1;
    }
    std::cout << "[PASS] add_dynamic_custom (blockDim=" << blockDim
              << ", total=" << totalElements << ", tileNum=" << tileNum
              << ", max_abs_err=" << maxErr << ")" << std::endl;
    return 0;
}
#endif
