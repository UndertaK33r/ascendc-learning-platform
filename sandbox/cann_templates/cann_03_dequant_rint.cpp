// 官方 CANN 8.5.0 · INT32 反量化（Per-Channel * Per-Token）与 CAST_RINT 银行家舍入
// 演示真实 TBuf<VECCALC> + Cast + Mul + Muls + PipeBarrier<PIPE_V> 写法。
#include "kernel_operator.h"

constexpr uint32_t LEN = 128;

class KernelDequantRint {
public:
    __aicore__ inline KernelDequantRint() {}

    __aicore__ inline void Init(GM_ADDR accGmPtr, GM_ADDR wScaleGmPtr, GM_ADDR outGmPtr)
    {
        accGm.SetGlobalBuffer((__gm__ int32_t *)accGmPtr, LEN);
        wScaleGm.SetGlobalBuffer((__gm__ float *)wScaleGmPtr, LEN);
        outGm.SetGlobalBuffer((__gm__ half *)outGmPtr, LEN);
        pipe.InitBuffer(inAccQue, 1, LEN * sizeof(int32_t));
        pipe.InitBuffer(inScaleQue, 1, LEN * sizeof(float));
        pipe.InitBuffer(outQue, 1, LEN * sizeof(half));
        pipe.InitBuffer(tmpF32Buf, LEN * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        // CopyIn
        AscendC::LocalTensor<int32_t> accLocal = inAccQue.AllocTensor<int32_t>();
        AscendC::LocalTensor<float> wScaleLocal = inScaleQue.AllocTensor<float>();
        AscendC::DataCopy(accLocal, accGm, LEN);
        AscendC::DataCopy(wScaleLocal, wScaleGm, LEN);
        inAccQue.EnQue(accLocal);
        inScaleQue.EnQue(wScaleLocal);

        // Compute: INT32 -> FP32 -> * wScale -> * xScale(0.5) -> CAST_RINT -> FP16
        AscendC::LocalTensor<int32_t> accDeq = inAccQue.DeQue<int32_t>();
        AscendC::LocalTensor<float> wScaleDeq = inScaleQue.DeQue<float>();
        AscendC::LocalTensor<float> tmpF32 = tmpF32Buf.Get<float>();
        AscendC::LocalTensor<half> outLocal = outQue.AllocTensor<half>();

        AscendC::Cast(tmpF32, accDeq, AscendC::RoundMode::CAST_NONE, LEN);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(tmpF32, tmpF32, wScaleDeq, LEN);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(tmpF32, tmpF32, 0.5f, LEN);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(outLocal, tmpF32, AscendC::RoundMode::CAST_RINT, LEN);

        outQue.EnQue(outLocal);
        inAccQue.FreeTensor(accDeq);
        inScaleQue.FreeTensor(wScaleDeq);

        // CopyOut
        AscendC::LocalTensor<half> outDeq = outQue.DeQue<half>();
        AscendC::DataCopy(outGm, outDeq, LEN);
        outQue.FreeTensor(outDeq);
    }

private:
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inAccQue, inScaleQue;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outQue;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpF32Buf;
    AscendC::GlobalTensor<int32_t> accGm;
    AscendC::GlobalTensor<float> wScaleGm;
    AscendC::GlobalTensor<half> outGm;
};

extern "C" __global__ __aicore__ void dequant_rint_custom(GM_ADDR acc, GM_ADDR wScale, GM_ADDR out)
{
    KernelDequantRint op;
    op.Init(acc, wScale, out);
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
#include "aclrtlaunch_dequant_rint_custom.h"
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

int main()
{
    constexpr size_t len = 128;
    constexpr size_t accBytes = len * sizeof(int32_t);
    constexpr size_t scaleBytes = len * sizeof(float);
    constexpr size_t outBytes = len * sizeof(uint16_t);

    auto initInputs = [&](int32_t *acc, float *ws, uint16_t *out) {
        for (size_t i = 0; i < len; ++i) {
            // 包含正负奇数以测试 xScale=0.5 下的 2.5/3.5/-2.5/-3.5 等银行家舍入行为
            int32_t v = static_cast<int32_t>(i % 16) - 8;
            acc[i] = v;
            ws[i] = (i % 2 == 0) ? 1.0f : 0.5f;
            out[i] = 0;
        }
    };

#ifdef ASCENDC_CPU_DEBUG
    uint8_t *accBuf = static_cast<uint8_t *>(AscendC::GmAlloc(accBytes));
    uint8_t *wsBuf  = static_cast<uint8_t *>(AscendC::GmAlloc(scaleBytes));
    uint8_t *outBuf = static_cast<uint8_t *>(AscendC::GmAlloc(outBytes));
    int32_t *acc = reinterpret_cast<int32_t *>(accBuf);
    float *ws = reinterpret_cast<float *>(wsBuf);
    uint16_t *out = reinterpret_cast<uint16_t *>(outBuf);
    initInputs(acc, ws, out);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(dequant_rint_custom, 1, accBuf, wsBuf, outBuf);
#else
    if (aclInit(nullptr) != ACL_SUCCESS) return 1;
    if (aclrtSetDevice(0) != ACL_SUCCESS) return 1;
    aclrtStream stream = nullptr;
    if (aclrtCreateStream(&stream) != ACL_SUCCESS) return 1;
    uint8_t *accH = nullptr, *wsH = nullptr, *outH = nullptr;
    uint8_t *accD = nullptr, *wsD = nullptr, *outD = nullptr;
    aclrtMallocHost(reinterpret_cast<void **>(&accH), accBytes);
    aclrtMallocHost(reinterpret_cast<void **>(&wsH), scaleBytes);
    aclrtMallocHost(reinterpret_cast<void **>(&outH), outBytes);
    aclrtMalloc(reinterpret_cast<void **>(&accD), accBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(reinterpret_cast<void **>(&wsD), scaleBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(reinterpret_cast<void **>(&outD), outBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    int32_t *acc = reinterpret_cast<int32_t *>(accH);
    float *ws = reinterpret_cast<float *>(wsH);
    uint16_t *out = reinterpret_cast<uint16_t *>(outH);
    initInputs(acc, ws, out);
    aclrtMemcpy(accD, accBytes, accH, accBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(wsD, scaleBytes, wsH, scaleBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(outD, outBytes, outH, outBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    ACLRT_LAUNCH_KERNEL(dequant_rint_custom)(1, stream, accD, wsD, outD);
    aclrtSynchronizeStream(stream);
    aclrtMemcpy(outH, outBytes, outD, outBytes, ACL_MEMCPY_DEVICE_TO_HOST);
#endif

    size_t mismatches = 0;
    double maxErr = 0.0;
    for (size_t i = 0; i < len; ++i) {
        double got = static_cast<double>(fp16_to_f32(out[i]));
        double exp = static_cast<double>(static_cast<float>(acc[i]) * ws[i] * 0.5f);
        double err = std::fabs(got - exp);
        if (err > maxErr) maxErr = err;
        if (err > 1e-3) ++mismatches;
    }

#ifdef ASCENDC_CPU_DEBUG
    AscendC::GmFree(accBuf);
    AscendC::GmFree(wsBuf);
    AscendC::GmFree(outBuf);
#else
    aclrtFree(accD); aclrtFree(wsD); aclrtFree(outD);
    aclrtFreeHost(accH); aclrtFreeHost(wsH); aclrtFreeHost(outH);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();
#endif

    if (mismatches != 0) {
        std::cerr << "[FAIL] dequant_rint_custom mismatches=" << mismatches
                  << " max_abs_err=" << maxErr << std::endl;
        return 1;
    }
    std::cout << "[PASS] dequant_rint_custom (INT32->FP32->FP16 CAST_RINT, N=" << len
              << ", max_abs_err=" << maxErr << ")" << std::endl;
    return 0;
}
#endif
