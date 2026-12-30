import sys
sys.path.insert(0, "/opt/cann_runner")
from cann_exercise_helper import run_asc_exercise

HARNESS = r"""
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

static aclrtStream g_stream = nullptr;

static uint16_t rint_f32_to_fp16_bits(float f) {
    // 严格按 IEEE 754 就近偶数舍入参考实现（小数值范围内直接用 rint 检查）
    aclFloat16 h = aclFloatToFloat16(f);
    uint16_t b = 0;
    std::memcpy(&b, &h, 2);
    return b;
}

static bool run_case(const char* name, const std::vector<int32_t>& hx, float scale) {
    uint32_t len = static_cast<uint32_t>(hx.size());
    constexpr uint32_t SENTINEL_N = 16;
    constexpr uint16_t SENTINEL_BITS = 0x5A5A;

    std::vector<uint16_t> hy(len + SENTINEL_N, SENTINEL_BITS);
    void *dx = nullptr, *dy = nullptr;
    aclrtMalloc(&dx, len * 4, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&dy, (len + SENTINEL_N) * 2, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMemcpy(dx, len * 4, hx.data(), len * 4, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(dy, (len + SENTINEL_N) * 2, hy.data(), (len + SENTINEL_N) * 2, ACL_MEMCPY_HOST_TO_DEVICE);

    dequant_buggy_custom<<<1, 0, g_stream>>>(
        static_cast<uint8_t*>(dx), static_cast<uint8_t*>(dy), scale, len);
    aclrtSynchronizeStream(g_stream);
    aclrtMemcpy(hy.data(), (len + SENTINEL_N) * 2, dy, (len + SENTINEL_N) * 2, ACL_MEMCPY_DEVICE_TO_HOST);

    aclrtFree(dx);
    aclrtFree(dy);

    for (uint32_t i = 0; i < len; ++i) {
        float val = static_cast<float>(hx[i]) * scale;
        // aclFloatToFloat16 默认执行 IEEE 754 就近偶数舍入（round-half-to-even）
        aclFloat16 refH = aclFloatToFloat16(val);
        uint16_t refBits = 0;
        std::memcpy(&refBits, &refH, 2);
        if (hy[i] != refBits) {
            aclFloat16 gotH;
            std::memcpy(&gotH, &hy[i], 2);
            std::cout << "[FAIL] " << name << " | idx=" << i << " input=" << val
                      << " got=" << aclFloat16ToFloat(gotH) << " expected_rint=" << aclFloat16ToFloat(refH) << std::endl;
            return false;
        }
    }
    for (uint32_t s = 0; s < SENTINEL_N; ++s) {
        if (hy[len + s] != SENTINEL_BITS) {
            std::cout << "[FAIL] " << name << " | sentinel corrupted at +" << s
                      << " bits=0x" << std::hex << hy[len + s] << std::dec << std::endl;
            return false;
        }
    }
    std::cout << "[PASS] " << name << " (rint_exact & sentinel_ok)" << std::endl;
    return true;
}

int main() {
    if (aclInit(nullptr) != ACL_SUCCESS || aclrtSetDevice(0) != ACL_SUCCESS) return 1;
    aclrtCreateStream(&g_stream);
    bool ok = true;
    // case 1: 真正的 IEEE 754 FP16 半距偶数舍入边界：
    //   在 [2048, 4096) 区间 FP16 步长为 2.0，因此 2049->2048、2051->2052、-2049->-2048、-2051->-2052；
    //   而 CAST_TRUNC 会错误截断为 2050 / -2050。
    ok &= run_case("FP16 银行家舍入边界 len=16",
                   {4098, 4102, -4098, -4102, 4106, -4106, 4110, -4110,
                    8196, 8204, -8196, -8204, 2048, -2048, 0, 1024}, 0.5f);
    // case 2: 非 32B 对齐尾块 + 哨兵保护（len=37，占 74B，非 32B 整数倍）
    std::vector<int32_t> tail37;
    for (int i = 0; i < 37; ++i) tail37.push_back((i % 2 == 0) ? 4102 : -4098);
    ok &= run_case("非对齐尾块哨兵 len=37", tail37, 0.5f);
    // case 3: 质数长度 len=19
    std::vector<int32_t> tail19;
    for (int i = 0; i < 19; ++i) tail19.push_back((i % 2 == 0) ? 4102 : -4102);
    ok &= run_case("质数长度边界 len=19", tail19, 0.5f);
    aclrtDestroyStream(g_stream);
    aclrtResetDevice(0);
    aclFinalize();
    return ok ? 0 : 1;
}
"""

sys.exit(run_asc_exercise("kernel.asc", HARNESS))
