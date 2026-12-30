import sys
sys.path.insert(0, "/opt/cann_runner")
from cann_exercise_helper import run_asc_exercise

HARNESS = r"""
#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

static aclrtStream g_stream = nullptr;

static bool run_case(const char* name, uint32_t M, uint32_t K, uint32_t N, uint32_t singleCoreM) {
    // 模板参数固定在 256x128x128 与 128x128x128 两种组合
    size_t aBytes = M * K * sizeof(aclFloat16);
    size_t bBytes = K * N * sizeof(aclFloat16);
    size_t cBytes = M * N * sizeof(float);
    size_t biasBytes = N * sizeof(float);
    std::vector<aclFloat16> ha(M * K), hb(K * N);
    std::vector<float> hbias(N), hc(M * N, 0.0f);
    for (uint32_t j = 0; j < N; ++j) hbias[j] = (static_cast<int>(j % 5) - 2) * 0.25f;
    for (uint32_t i = 0; i < M; ++i) {
        for (uint32_t k = 0; k < K; ++k) {
            ha[i * K + k] = aclFloatToFloat16(static_cast<float>((static_cast<int>(i % 7) - 3) * static_cast<int>(k % 3 + 1)));
        }
    }
    for (uint32_t k = 0; k < K; ++k) {
        for (uint32_t j = 0; j < N; ++j) {
            hb[k * N + j] = aclFloatToFloat16(static_cast<float>((static_cast<int>(j % 5) - 2) * static_cast<int>(k % 2 + 1)));
        }
    }

    void *da = nullptr, *db = nullptr, *dbias = nullptr, *dc = nullptr;
    aclrtMalloc(&da, aBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&db, bBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&dbias, biasBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&dc, cBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMemcpy(da, aBytes, ha.data(), aBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(db, bBytes, hb.data(), bBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(dbias, biasBytes, hbias.data(), biasBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemset(dc, cBytes, 0x7F, cBytes);

    uint32_t numBlocks = M / singleCoreM;
    if (M == 256) {
        mmad_leaky_mix_custom<256, 128, 128, 128, 128, 128, 128, 128, 128>
            <<<numBlocks, 0, g_stream>>>(
                static_cast<uint8_t*>(da), static_cast<uint8_t*>(db),
                static_cast<uint8_t*>(dbias), static_cast<uint8_t*>(dc));
    } else {
        mmad_leaky_mix_custom<128, 128, 128, 128, 128, 128, 128, 128, 128>
            <<<numBlocks, 0, g_stream>>>(
                static_cast<uint8_t*>(da), static_cast<uint8_t*>(db),
                static_cast<uint8_t*>(dbias), static_cast<uint8_t*>(dc));
    }
    aclrtSynchronizeStream(g_stream);
    aclrtMemcpy(hc.data(), cBytes, dc, cBytes, ACL_MEMCPY_DEVICE_TO_HOST);

    aclrtFree(da);
    aclrtFree(db);
    aclrtFree(dbias);
    aclrtFree(dc);

    constexpr float alpha = 0.001f;
    size_t errs = 0, pos = 0, neg = 0, zer = 0;
    float maxErr = 0.0f;
    for (uint32_t i = 0; i < M; ++i) {
        for (uint32_t j = 0; j < N; ++j) {
            float sum = 0.0f;
            for (uint32_t k = 0; k < K; ++k) {
                sum += aclFloat16ToFloat(ha[i * K + k]) * aclFloat16ToFloat(hb[k * N + j]);
            }
            float val = sum + hbias[j];
            float ref = val >= 0.0f ? val : val * alpha;
            pos += ref > 0.0f;
            neg += ref < 0.0f;
            zer += ref == 0.0f;
            float err = std::fabs(hc[i * N + j] - ref);
            if (err > maxErr) maxErr = err;
            if (!std::isfinite(hc[i * N + j]) || err > 1e-3f + 1e-3f * std::fabs(ref)) {
                ++errs;
            }
        }
    }
    if (errs > 0 || pos == 0 || neg == 0 || zer == 0) {
        std::cout << "[FAIL] " << name << " | errs=" << errs << " maxErr=" << maxErr << std::endl;
        return false;
    }
    std::cout << "[PASS] " << name << " (maxErr=" << maxErr << ", pos/neg/zero ok)" << std::endl;
    return true;
}

int main() {
    if (aclInit(nullptr) != ACL_SUCCESS || aclrtSetDevice(0) != ACL_SUCCESS) return 1;
    aclrtCreateStream(&g_stream);
    bool ok = true;
    ok &= run_case("Mix(1,2) 128x128x128", 128, 128, 128, 128);
    ok &= run_case("Mix(1,2) 256x128x128", 256, 128, 128, 128);
    aclrtDestroyStream(g_stream);
    aclrtResetDevice(0);
    aclFinalize();
    return ok ? 0 : 1;
}
"""

sys.exit(run_asc_exercise("kernel.asc", HARNESS))
