// 官方 CANN 8.5.0 · RMSNorm 两趟 UB 归约（ReduceSum + Muls + Mul + CAST_RINT）
// 真实 910B1 向量归约：y[r, c] = half( x[r, c] / sqrt(mean(x[r]^2) + eps) * gamma[c] )
#include "kernel_operator.h"

constexpr uint32_t RMS_ROWS = 4;
constexpr uint32_t RMS_D = 64; // 64 float = 256B（32B 对齐且 1 个 repeat）
constexpr float RMS_EPS = 1e-5f;

class KernelRmsNorm {
public:
    __aicore__ inline KernelRmsNorm() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR gamma, GM_ADDR y)
    {
        xGm.SetGlobalBuffer((__gm__ float *)x, RMS_ROWS * RMS_D);
        gammaGm.SetGlobalBuffer((__gm__ float *)gamma, RMS_D);
        yGm.SetGlobalBuffer((__gm__ half *)y, RMS_ROWS * RMS_D);

        pipe.InitBuffer(inXQue, 1, RMS_D * sizeof(float));
        pipe.InitBuffer(inGammaQue, 1, RMS_D * sizeof(float));
        pipe.InitBuffer(outYQue, 1, RMS_D * sizeof(half));
        pipe.InitBuffer(sqBuf, RMS_D * sizeof(float));
        pipe.InitBuffer(reduceDstBuf, 32);
        pipe.InitBuffer(workBuf, RMS_D * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        AscendC::LocalTensor<float> gammaLocal = inGammaQue.AllocTensor<float>();
        AscendC::DataCopy(gammaLocal, gammaGm, RMS_D);
        inGammaQue.EnQue(gammaLocal);
        AscendC::LocalTensor<float> g = inGammaQue.DeQue<float>();

        AscendC::LocalTensor<float> sq = sqBuf.Get<float>();
        AscendC::LocalTensor<float> redDst = reduceDstBuf.Get<float>();
        AscendC::LocalTensor<float> work = workBuf.Get<float>();

        for (uint32_t r = 0; r < RMS_ROWS; ++r) {
            AscendC::LocalTensor<float> xLocal = inXQue.AllocTensor<float>();
            AscendC::DataCopy(xLocal, xGm[r * RMS_D], RMS_D);
            inXQue.EnQue(xLocal);
            AscendC::LocalTensor<float> x = inXQue.DeQue<float>();

            // Pass 1: 平方 + ReduceSum + Vector Sqrt（真实 910B1 向量指令）
            AscendC::Mul(sq, x, x, RMS_D);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::ReduceSum(redDst, sq, work, static_cast<int32_t>(RMS_D));
            AscendC::PipeBarrier<PIPE_V>();
            constexpr float INV_RMS_D = 1.0f / 64.0f;
            AscendC::Muls(redDst, redDst, INV_RMS_D, 8);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Adds(redDst, redDst, RMS_EPS, 8);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Sqrt(redDst, redDst, 8);

            // Vector -> Scalar 同步读取 rms 标量
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            float rms = redDst.GetValue(0);
            float invRms = 1.0f / rms;
            AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);

            // Pass 2: 归一化 + 乘 gamma + CAST_RINT 转 half
            AscendC::Muls(sq, x, invRms, RMS_D);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(sq, sq, g, RMS_D);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::LocalTensor<half> yLocal = outYQue.AllocTensor<half>();
            AscendC::Cast(yLocal, sq, AscendC::RoundMode::CAST_RINT, RMS_D);
            outYQue.EnQue(yLocal);
            inXQue.FreeTensor(x);

            AscendC::LocalTensor<half> yDeq = outYQue.DeQue<half>();
            AscendC::DataCopy(yGm[r * RMS_D], yDeq, RMS_D);
            outYQue.FreeTensor(yDeq);
        }
        inGammaQue.FreeTensor(g);
    }

private:
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inXQue, inGammaQue;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outYQue;
    AscendC::TBuf<AscendC::TPosition::VECCALC> sqBuf, reduceDstBuf, workBuf;
    AscendC::GlobalTensor<float> xGm, gammaGm;
    AscendC::GlobalTensor<half> yGm;
};

extern "C" __global__ __aicore__ void rmsnorm_custom(GM_ADDR x, GM_ADDR gamma, GM_ADDR y)
{
    KernelRmsNorm op;
    op.Init(x, gamma, y);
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
#include "aclrtlaunch_rmsnorm_custom.h"
#endif

static inline float fp16_to_f32(uint16_t h)
{
    uint32_t sign = (static_cast<uint32_t>(h) >> 15) & 1u;
    uint32_t exp  = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
    uint32_t mant = static_cast<uint32_t>(h) & 0x3FFu;
    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) out = sign << 31;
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
    constexpr size_t M = 4, D = 64;
    constexpr float eps = 1e-5f;
    constexpr size_t xBytes = M * D * sizeof(float);
    constexpr size_t gBytes = D * sizeof(float);
    constexpr size_t yBytes = M * D * sizeof(uint16_t);

    auto init = [&](float *x, float *g, uint16_t *y) {
        for (size_t r = 0; r < M; ++r)
            for (size_t c = 0; c < D; ++c)
                x[r * D + c] = 0.25f * static_cast<float>((static_cast<int>(r) + 1) * (static_cast<int>(c % 8) - 3));
        for (size_t c = 0; c < D; ++c) g[c] = 1.0f + 0.01f * static_cast<float>(c);
        for (size_t i = 0; i < M * D; ++i) y[i] = 0;
    };

#ifdef ASCENDC_CPU_DEBUG
    float *x = static_cast<float *>(AscendC::GmAlloc(xBytes));
    float *g = static_cast<float *>(AscendC::GmAlloc(gBytes));
    uint16_t *y = static_cast<uint16_t *>(AscendC::GmAlloc(yBytes));
    init(x, g, y);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(rmsnorm_custom, 1, reinterpret_cast<uint8_t *>(x), reinterpret_cast<uint8_t *>(g), reinterpret_cast<uint8_t *>(y));
#else
    if (aclInit(nullptr) != ACL_SUCCESS) return 1;
    if (aclrtSetDevice(0) != ACL_SUCCESS) return 1;
    aclrtStream s = nullptr;
    aclrtCreateStream(&s);
    float *x = nullptr, *g = nullptr, *xD = nullptr, *gD = nullptr;
    uint16_t *y = nullptr, *yD = nullptr;
    aclrtMallocHost(reinterpret_cast<void **>(&x), xBytes);
    aclrtMallocHost(reinterpret_cast<void **>(&g), gBytes);
    aclrtMallocHost(reinterpret_cast<void **>(&y), yBytes);
    aclrtMalloc(reinterpret_cast<void **>(&xD), xBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(reinterpret_cast<void **>(&gD), gBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(reinterpret_cast<void **>(&yD), yBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    init(x, g, y);
    aclrtMemcpy(xD, xBytes, x, xBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(gD, gBytes, g, gBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(yD, yBytes, y, yBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    ACLRT_LAUNCH_KERNEL(rmsnorm_custom)(1, s, xD, gD, yD);
    aclrtSynchronizeStream(s);
    aclrtMemcpy(y, yBytes, yD, yBytes, ACL_MEMCPY_DEVICE_TO_HOST);
#endif

    double maxErr = 0.0;
    for (size_t r = 0; r < M; ++r) {
        double ss = 0.0;
        for (size_t c = 0; c < D; ++c) ss += static_cast<double>(x[r * D + c]) * x[r * D + c];
        double inv = 1.0 / std::sqrt(ss / D + eps);
        for (size_t c = 0; c < D; ++c) {
            double exp = x[r * D + c] * inv * g[c];
            double got = static_cast<double>(fp16_to_f32(y[r * D + c]));
            double err = std::fabs(got - exp);
            if (err > maxErr) maxErr = err;
        }
    }

#ifdef ASCENDC_CPU_DEBUG
    AscendC::GmFree(reinterpret_cast<uint8_t *>(x));
    AscendC::GmFree(reinterpret_cast<uint8_t *>(g));
    AscendC::GmFree(reinterpret_cast<uint8_t *>(y));
#else
    aclrtFree(xD); aclrtFree(gD); aclrtFree(yD);
    aclrtFreeHost(x); aclrtFreeHost(g); aclrtFreeHost(y);
    aclrtDestroyStream(s); aclrtResetDevice(0); aclFinalize();
#endif

    if (maxErr > 5e-3) {
        std::cerr << "[FAIL] rmsnorm_custom max_abs_err=" << maxErr << std::endl;
        return 1;
    }
    std::cout << "[PASS] rmsnorm_custom (M=" << M << ", D=" << D << ", max_abs_err=" << maxErr << ")" << std::endl;
    return 0;
}
#endif
