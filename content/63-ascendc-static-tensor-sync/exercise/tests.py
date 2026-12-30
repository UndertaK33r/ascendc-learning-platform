import pathlib
import sys
sys.path.insert(0, "/opt/cann_runner")
from cann_exercise_helper import run_asc_exercise

src = pathlib.Path("kernel.asc").read_text(encoding="utf-8", errors="replace")
if "TQue" in src:
    print("[FAIL] 静态 Tensor 约束 | 本练习要求自主分配内存，请勿使用 TQue，改用 LocalMemAllocator + SetFlag/WaitFlag", flush=True)
    sys.exit(1)
if "LocalMemAllocator" not in src:
    print("[FAIL] 静态 Tensor 约束 | 未检测到 LocalMemAllocator<AscendC::Hardware::UB>", flush=True)
    sys.exit(1)

HARNESS = r"""
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

static aclrtStream g_stream = nullptr;

static bool run_case(const char* name, uint32_t blocks, uint32_t totalLen) {
    size_t bytes = totalLen * sizeof(float);
    std::vector<float> hx(totalLen), hy(totalLen), hz(totalLen, 0.0f);
    for (uint32_t i = 0; i < totalLen; ++i) {
        hx[i] = static_cast<float>(static_cast<int>(i % 1021) - 510) * 0.125f;
        hy[i] = static_cast<float>(static_cast<int>((i * 17) % 509) - 254) * 0.0625f;
    }
    void *dx = nullptr, *dy = nullptr, *dz = nullptr;
    aclrtMalloc(&dx, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&dy, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&dz, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMemcpy(dx, bytes, hx.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(dy, bytes, hy.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemset(dz, bytes, 0xFF, bytes);

    sub_static_custom<<<blocks, 0, g_stream>>>(
        static_cast<uint8_t*>(dx), static_cast<uint8_t*>(dy),
        static_cast<uint8_t*>(dz), totalLen);
    aclrtSynchronizeStream(g_stream);
    aclrtMemcpy(hz.data(), bytes, dz, bytes, ACL_MEMCPY_DEVICE_TO_HOST);

    aclrtFree(dx);
    aclrtFree(dy);
    aclrtFree(dz);

    float maxErr = 0.0f;
    for (uint32_t i = 0; i < totalLen; ++i) {
        float ref = hx[i] - hy[i];
        if (!std::isfinite(hz[i])) {
            std::cout << "[FAIL] " << name << " | non-finite at idx=" << i << std::endl;
            return false;
        }
        maxErr = std::max(maxErr, std::fabs(hz[i] - ref));
    }
    if (maxErr > 1e-6f) {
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
    ok &= run_case("4核多 tile N=2048", 4, 2048);
    ok &= run_case("8核多 tile N=4096", 8, 4096);
    aclrtDestroyStream(g_stream);
    aclrtResetDevice(0);
    aclFinalize();
    return ok ? 0 : 1;
}
"""

sys.exit(run_asc_exercise("kernel.asc", HARNESS))
