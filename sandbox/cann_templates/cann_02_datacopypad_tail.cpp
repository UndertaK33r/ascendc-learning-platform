// 官方 CANN 8.5.0 · DataCopyPad 非 32B 对齐尾块 + 哨兵越界校验
// 演示真实 CANN 910B1 的 DataCopyExtParams 与 DataCopyPadExtParams<half> API。
#include "kernel_operator.h"

constexpr uint32_t VALID_LEN = 100;     // 200 Bytes（非 32B 整数倍！）
constexpr uint32_t UB_CAP_LEN = 112;    // 224 Bytes（向上 32B 对齐）

class KernelScalePad {
public:
    __aicore__ inline KernelScalePad() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR z)
    {
        xGm.SetGlobalBuffer((__gm__ half *)x, VALID_LEN);
        zGm.SetGlobalBuffer((__gm__ half *)z, VALID_LEN);
        pipe.InitBuffer(inQueueX, 1, UB_CAP_LEN * sizeof(half));
        pipe.InitBuffer(outQueueZ, 1, UB_CAP_LEN * sizeof(half));
    }

    __aicore__ inline void Process()
    {
        // GM -> UB：仅搬运 200B，右侧自动补 0 至 32B 对齐边界
        AscendC::LocalTensor<half> xLocal = inQueueX.AllocTensor<half>();
        AscendC::DataCopyExtParams copyInParams{1, VALID_LEN * static_cast<uint32_t>(sizeof(half)), 0, 0, 0};
        AscendC::DataCopyPadExtParams<half> padParams{true, 0, 0, static_cast<half>(0.0f)};
        AscendC::DataCopyPad(xLocal, xGm, copyInParams, padParams);
        inQueueX.EnQue(xLocal);

        // Compute：逐元素乘 2.0
        AscendC::LocalTensor<half> xDeq = inQueueX.DeQue<half>();
        AscendC::LocalTensor<half> zLocal = outQueueZ.AllocTensor<half>();
        AscendC::Muls(zLocal, xDeq, static_cast<half>(2.0f), UB_CAP_LEN);
        outQueueZ.EnQue(zLocal);
        inQueueX.FreeTensor(xDeq);

        // UB -> GM：精确写回 200B，不破坏末尾哨兵区
        AscendC::LocalTensor<half> zDeq = outQueueZ.DeQue<half>();
        AscendC::DataCopyExtParams copyOutParams{1, VALID_LEN * static_cast<uint32_t>(sizeof(half)), 0, 0, 0};
        AscendC::DataCopyPad(zGm, zDeq, copyOutParams);
        outQueueZ.FreeTensor(zDeq);
    }

private:
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inQueueX;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outQueueZ;
    AscendC::GlobalTensor<half> xGm, zGm;
};

extern "C" __global__ __aicore__ void scale_pad_custom(GM_ADDR x, GM_ADDR z)
{
    KernelScalePad op;
    op.Init(x, z);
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
#include "aclrtlaunch_scale_pad_custom.h"
#endif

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
    constexpr size_t validLen = 100;
    constexpr size_t guardLen = 16;
    constexpr size_t totalAlloc = validLen + guardLen;
    constexpr size_t byteSize = totalAlloc * sizeof(uint16_t);
    constexpr uint16_t SENTINEL = 0x5A5Au;

#ifdef ASCENDC_CPU_DEBUG
    uint8_t *x = static_cast<uint8_t *>(AscendC::GmAlloc(byteSize));
    uint8_t *z = static_cast<uint8_t *>(AscendC::GmAlloc(byteSize));
    uint16_t *xh = reinterpret_cast<uint16_t *>(x);
    uint16_t *zh = reinterpret_cast<uint16_t *>(z);
    for (size_t i = 0; i < totalAlloc; ++i) {
        xh[i] = (i < validLen) ? f32_to_fp16(static_cast<float>(i) * 0.5f) : SENTINEL;
        zh[i] = (i < validLen) ? 0 : SENTINEL;
    }
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(scale_pad_custom, 1, x, z);
#else
    if (aclInit(nullptr) != ACL_SUCCESS) return 1;
    if (aclrtSetDevice(0) != ACL_SUCCESS) return 1;
    aclrtStream stream = nullptr;
    if (aclrtCreateStream(&stream) != ACL_SUCCESS) return 1;
    uint8_t *xHost = nullptr, *zHost = nullptr, *xDev = nullptr, *zDev = nullptr;
    aclrtMallocHost(reinterpret_cast<void **>(&xHost), byteSize);
    aclrtMallocHost(reinterpret_cast<void **>(&zHost), byteSize);
    aclrtMalloc(reinterpret_cast<void **>(&xDev), byteSize, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(reinterpret_cast<void **>(&zDev), byteSize, ACL_MEM_MALLOC_HUGE_FIRST);
    uint16_t *xh = reinterpret_cast<uint16_t *>(xHost);
    uint16_t *zh = reinterpret_cast<uint16_t *>(zHost);
    for (size_t i = 0; i < totalAlloc; ++i) {
        xh[i] = (i < validLen) ? f32_to_fp16(static_cast<float>(i) * 0.5f) : SENTINEL;
        zh[i] = (i < validLen) ? 0 : SENTINEL;
    }
    aclrtMemcpy(xDev, byteSize, xHost, byteSize, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(zDev, byteSize, zHost, byteSize, ACL_MEMCPY_HOST_TO_DEVICE);
    ACLRT_LAUNCH_KERNEL(scale_pad_custom)(1, stream, xDev, zDev);
    aclrtSynchronizeStream(stream);
    aclrtMemcpy(zHost, byteSize, zDev, byteSize, ACL_MEMCPY_DEVICE_TO_HOST);
#endif

    size_t valMismatch = 0;
    size_t guardCorrupt = 0;
    for (size_t i = 0; i < validLen; ++i) {
        double got = static_cast<double>(fp16_to_f32(zh[i]));
        double exp = static_cast<double>(fp16_to_f32(xh[i])) * 2.0;
        if (std::fabs(got - exp) > 0.0) ++valMismatch;
    }
    for (size_t i = validLen; i < totalAlloc; ++i) {
        if (zh[i] != SENTINEL) ++guardCorrupt;
    }

#ifdef ASCENDC_CPU_DEBUG
    AscendC::GmFree(x);
    AscendC::GmFree(z);
#else
    aclrtFree(xDev); aclrtFree(zDev);
    aclrtFreeHost(xHost); aclrtFreeHost(zHost);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();
#endif

    if (valMismatch != 0 || guardCorrupt != 0) {
        std::cerr << "[FAIL] scale_pad_custom valMismatch=" << valMismatch
                  << " guardCorrupt=" << guardCorrupt << std::endl;
        return 1;
    }
    std::cout << "[PASS] scale_pad_custom (200B unaligned DataCopyPad, 16 sentinels intact)" << std::endl;
    return 0;
}
#endif
