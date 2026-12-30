import pathlib
import sys
sys.path.insert(0, "/opt/cann_runner")
from cann_exercise_helper import run_asc_exercise

_src = pathlib.Path("kernel.asc").read_text(encoding="utf-8", errors="replace")
_body = "\n".join(l for l in _src.splitlines() if not l.strip().startswith("//"))
if "ReduceSum" not in _body:
    print("[FAIL] 待补全实现 | 未检测到 AscendC::ReduceSum 调用，请先完成 kernel.asc 中的 TODO 步骤", flush=True)
    sys.exit(1)

HARNESS = r"""
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

static aclrtStream g_stream = nullptr;

static bool run_case(const char* name, uint32_t blocks, uint32_t rows, uint32_t cols, float eps) {
    size_t n = rows * cols;
    std::vector<aclFloat16> hx(n), hg(cols), hy(n);
    std::vector<float> fx(n), fg(cols);
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t c = 0; c < cols; ++c) {
            float v = (static_cast<float>((r * 7 + c * 3) % 23) - 11.0f) * 0.125f;
            fx[r * cols + c] = v;
            hx[r * cols + c] = aclFloatToFloat16(v);
        }
    }
    for (uint32_t c = 0; c < cols; ++c) {
        float g = 0.5f + static_cast<float>(c % 5) * 0.25f;
        fg[c] = g;
        hg[c] = aclFloatToFloat16(g);
    }
    void *dx = nullptr, *dg = nullptr, *dy = nullptr;
    aclrtMalloc(&dx, n * 2, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&dg, cols * 2, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&dy, n * 2, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMemcpy(dx, n * 2, hx.data(), n * 2, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(dg, cols * 2, hg.data(), cols * 2, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemset(dy, n * 2, 0xA5, n * 2);

    RmsNormCustomTiling t{rows, cols, eps, 1.0f / static_cast<float>(cols)};
    rmsnorm_custom<<<blocks, 0, g_stream>>>(
        static_cast<uint8_t*>(dx), static_cast<uint8_t*>(dg),
        static_cast<uint8_t*>(dy), t);
    aclrtSynchronizeStream(g_stream);
    aclrtMemcpy(hy.data(), n * 2, dy, n * 2, ACL_MEMCPY_DEVICE_TO_HOST);

    aclrtFree(dx);
    aclrtFree(dg);
    aclrtFree(dy);

    float maxErr = 0.0f;
    for (uint32_t r = 0; r < rows; ++r) {
        double sq = 0.0;
        for (uint32_t c = 0; c < cols; ++c) {
            double v = aclFloat16ToFloat(hx[r * cols + c]);
            sq += v * v;
        }
        double invRms = 1.0 / std::sqrt(sq / cols + eps);
        for (uint32_t c = 0; c < cols; ++c) {
            double ref = aclFloat16ToFloat(hx[r * cols + c]) * invRms * aclFloat16ToFloat(hg[c]);
            float got = aclFloat16ToFloat(hy[r * cols + c]);
            if (!std::isfinite(got)) {
                std::cout << "[FAIL] " << name << " | non-finite at (" << r << "," << c << ")" << std::endl;
                return false;
            }
            maxErr = std::max(maxErr, std::fabs(got - static_cast<float>(ref)));
        }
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
    ok &= run_case("RMSNorm 4x64 2核", 2, 4, 64, 1e-5f);
    ok &= run_case("RMSNorm 8x128 4核", 4, 8, 128, 1e-5f);
    aclrtDestroyStream(g_stream);
    aclrtResetDevice(0);
    aclFinalize();
    return ok ? 0 : 1;
}
"""

sys.exit(run_asc_exercise("kernel.asc", HARNESS))
