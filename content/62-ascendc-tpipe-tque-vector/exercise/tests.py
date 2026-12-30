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

static bool run_case(const char* name, uint32_t blocks, uint32_t totalLen, uint32_t tileNum) {
    size_t bytes = totalLen * sizeof(float);
    std::vector<float> hx(totalLen), hy(totalLen, 0.0f);
    for (uint32_t i = 0; i < totalLen; ++i) {
        hx[i] = (static_cast<float>(i % 41) - 20.0f) * 0.25f;
    }
    void *dx = nullptr, *dy = nullptr;
    aclrtMalloc(&dx, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&dy, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMemcpy(dx, bytes, hx.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemset(dy, bytes, 0xA5, bytes);

    SigmoidTilingData tiling{totalLen, tileNum};
    sigmoid_custom<<<blocks, 0, g_stream>>>(
        static_cast<uint8_t*>(dx), static_cast<uint8_t*>(dy), tiling);
    aclrtSynchronizeStream(g_stream);
    aclrtMemcpy(hy.data(), bytes, dy, bytes, ACL_MEMCPY_DEVICE_TO_HOST);

    aclrtFree(dx);
    aclrtFree(dy);

    float maxErr = 0.0f;
    for (uint32_t i = 0; i < totalLen; ++i) {
        float ref = 1.0f / (1.0f + std::exp(-hx[i]));
        if (!std::isfinite(hy[i])) {
            std::cout << "[FAIL] " << name << " | non-finite at idx=" << i << std::endl;
            return false;
        }
        maxErr = std::max(maxErr, std::fabs(hy[i] - ref));
    }
    if (maxErr > 5e-3f) {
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
    ok &= run_case("4核双缓冲 N=512 tileNum=2", 4, 512, 2);
    ok &= run_case("8核双缓冲 N=2048 tileNum=4", 8, 2048, 4);
    aclrtDestroyStream(g_stream);
    aclrtResetDevice(0);
    aclFinalize();
    return ok ? 0 : 1;
}
"""

sys.exit(run_asc_exercise("kernel.asc", HARNESS))
