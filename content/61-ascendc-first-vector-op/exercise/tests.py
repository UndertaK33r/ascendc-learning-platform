import sys
sys.path.insert(0, "/opt/cann_runner")
from cann_exercise_helper import run_asc_exercise

HARNESS = r"""
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

static aclrtStream g_stream = nullptr;

static bool run_case(const char* name, uint32_t blocks, uint32_t totalLen, float alpha) {
    size_t bytes = totalLen * sizeof(float);
    std::vector<float> hx(totalLen), hy(totalLen), hz(totalLen, 0.0f);
    for (uint32_t i = 0; i < totalLen; ++i) {
        hx[i] = static_cast<float>(static_cast<int>(i % 17) - 8) * 0.5f;
        hy[i] = static_cast<float>(static_cast<int>(i % 11) - 5) * 0.25f;
    }
    void *dx = nullptr, *dy = nullptr, *dz = nullptr;
    aclrtMalloc(&dx, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&dy, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&dz, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMemcpy(dx, bytes, hx.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(dy, bytes, hy.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemset(dz, bytes, 0xA5, bytes);

    vec_scale_add<<<blocks, 0, g_stream>>>(
        static_cast<uint8_t*>(dx), static_cast<uint8_t*>(dy),
        static_cast<uint8_t*>(dz), alpha, totalLen);
    aclrtSynchronizeStream(g_stream);
    aclrtMemcpy(hz.data(), bytes, dz, bytes, ACL_MEMCPY_DEVICE_TO_HOST);

    aclrtFree(dx);
    aclrtFree(dy);
    aclrtFree(dz);

    float maxErr = 0.0f;
    for (uint32_t i = 0; i < totalLen; ++i) {
        float ref = alpha * hx[i] + hy[i];
        if (!std::isfinite(hz[i])) {
            std::cout << "[FAIL] " << name << " | non-finite output at idx=" << i << std::endl;
            return false;
        }
        maxErr = std::max(maxErr, std::fabs(hz[i] - ref));
    }
    if (maxErr > 1e-5f) {
        std::cout << "[FAIL] " << name << " | max_abs_err=" << maxErr << std::endl;
        return false;
    }
    std::cout << "[PASS] " << name << " (max_abs_err=" << maxErr << ")" << std::endl;
    return true;
}

int main() {
    if (aclInit(nullptr) != ACL_SUCCESS || aclrtSetDevice(0) != ACL_SUCCESS) return 1;
    aclrtCreateStream(&g_stream);
    bool ok = true;
    ok &= run_case("单核对齐 N=64 alpha=2.5", 1, 64, 2.5f);
    ok &= run_case("四核均分 N=256 alpha=-1.5", 4, 256, -1.5f);
    aclrtDestroyStream(g_stream);
    aclrtResetDevice(0);
    aclFinalize();
    return ok ? 0 : 1;
}
"""

sys.exit(run_asc_exercise("kernel.asc", HARNESS))
