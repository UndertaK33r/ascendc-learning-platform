import pathlib
import sys
sys.path.insert(0, "/opt/cann_runner")
from cann_exercise_helper import run_asc_exercise

_src = pathlib.Path("kernel.asc").read_text(encoding="utf-8", errors="replace")
_body = "\n".join(l for l in _src.splitlines() if not l.strip().startswith("//"))
if "ReduceMax" not in _body or "ReduceSum" not in _body:
    print("[FAIL] 待补全实现 | 未检测到 AscendC::ReduceMax / ReduceSum 调用，请先完成 kernel.asc 中的 TODO 步骤", flush=True)
    sys.exit(1)

HARNESS = r"""
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

static aclrtStream g_stream = nullptr;

static bool run_case(const char* name, uint32_t blocks, uint32_t rows, uint32_t seqLen) {
    size_t n = rows * seqLen;
    std::vector<float> hx(n), hy(n, 0.0f);
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t c = 0; c < seqLen; ++c) {
            // 加入大偏移 80.0f 验证未减最大值时 exp 会直接溢出 inf
            float base = (r % 2 == 0) ? 80.0f : -40.0f;
            hx[r * seqLen + c] = base + (static_cast<float>((r * 13 + c * 7) % 29) - 14.0f) * 0.25f;
        }
    }
    void *dx = nullptr, *dy = nullptr;
    aclrtMalloc(&dx, n * 4, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&dy, n * 4, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMemcpy(dx, n * 4, hx.data(), n * 4, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemset(dy, n * 4, 0xA5, n * 4);

    online_softmax_custom<<<blocks, 0, g_stream>>>(
        static_cast<uint8_t*>(dx), static_cast<uint8_t*>(dy), rows, seqLen);
    aclrtSynchronizeStream(g_stream);
    aclrtMemcpy(hy.data(), n * 4, dy, n * 4, ACL_MEMCPY_DEVICE_TO_HOST);

    aclrtFree(dx);
    aclrtFree(dy);

    float maxErr = 0.0f;
    for (uint32_t r = 0; r < rows; ++r) {
        double m = -1e300;
        for (uint32_t c = 0; c < seqLen; ++c) m = std::max(m, static_cast<double>(hx[r * seqLen + c]));
        double s = 0.0;
        for (uint32_t c = 0; c < seqLen; ++c) s += std::exp(static_cast<double>(hx[r * seqLen + c]) - m);
        for (uint32_t c = 0; c < seqLen; ++c) {
            float ref = static_cast<float>(std::exp(static_cast<double>(hx[r * seqLen + c]) - m) / s);
            if (!std::isfinite(hy[r * seqLen + c])) {
                std::cout << "[FAIL] " << name << " | non-finite at (" << r << "," << c << ")" << std::endl;
                return false;
            }
            maxErr = std::max(maxErr, std::fabs(hy[r * seqLen + c] - ref));
        }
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
    ok &= run_case("OnlineSoftmax 4x128 2核", 2, 4, 128);
    ok &= run_case("OnlineSoftmax 8x256 4核", 4, 8, 256);
    aclrtDestroyStream(g_stream);
    aclrtResetDevice(0);
    aclFinalize();
    return ok ? 0 : 1;
}
"""

sys.exit(run_asc_exercise("kernel.asc", HARNESS))
