import sys
sys.path.insert(0, "/opt/cann_runner")
from cann_exercise_helper import run_asc_exercise

HARNESS = r"""
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

static aclrtStream g_stream = nullptr;

static GeneralTilingData make_tiling(uint32_t totalLen, uint32_t numBlocks, uint32_t tileDataNum) {
    // 按 32B (8 floats) 粒度尽量均衡拆分到各核，最后不足部分落在最后一个有效核上。
    uint32_t alignElem = 8;
    uint32_t totalBlocks = (totalLen + alignElem - 1) / alignElem;
    uint32_t baseBlocks = totalBlocks / numBlocks;
    uint32_t remBlocks = totalBlocks % numBlocks;
    GeneralTilingData t{};
    t.totalLength = totalLen;
    t.tileDataNum = tileDataNum;
    if (baseBlocks == 0) {
        // 核数多于 32B 块数：前 remBlocks 个核各 1 块，其余核为 0
        t.bigCoreDataNum = alignElem;
        t.smallCoreDataNum = 0;
        t.tailBlockNum = remBlocks;
    } else {
        t.bigCoreDataNum = (baseBlocks + 1) * alignElem;
        t.smallCoreDataNum = baseBlocks * alignElem;
        t.tailBlockNum = remBlocks;
    }
    return t;
}

static bool run_case(const char* name, uint32_t blocks, uint32_t rows, uint32_t cols, uint32_t tileDataNum) {
    uint32_t totalLen = rows * cols;
    constexpr uint32_t SENTINEL_N = 16;
    constexpr float SENTINEL_VAL = -12345.5f;
    // 分配足够空间容纳向上对齐后的 padded 区域，但检查 totalLen 之后的 16 个哨兵是否被改写
    uint32_t paddedLen = ((totalLen + 7) / 8) * 8 + SENTINEL_N;
    size_t inBytes = paddedLen * sizeof(float);
    size_t outBytes = (totalLen + SENTINEL_N) * sizeof(float);

    std::vector<float> hx(paddedLen, 0.0f);
    std::vector<float> hy(totalLen + SENTINEL_N, SENTINEL_VAL);
    for (uint32_t i = 0; i < totalLen; ++i) {
        hx[i] = (static_cast<float>(i % 37) - 18.0f) * 0.25f;
    }
    void *dx = nullptr, *dy = nullptr;
    aclrtMalloc(&dx, inBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&dy, outBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMemcpy(dx, inBytes, hx.data(), inBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(dy, outBytes, hy.data(), outBytes, ACL_MEMCPY_HOST_TO_DEVICE);

    // 传入精确边界拆分（允许最后一核长度小于 blockSize）
    uint32_t bigNum = (totalLen + blocks - 1) / blocks;
    // 若非对齐且确保按 32B 块切分不越界：先算各核精确起始位置
    // 使用 make_tiling 的整数划分保证核内起始均对齐；尾核长度在 kernel 内通过 min(coreLen, totalLen - coreStart) 或 host 传入
    // 此处直接使用精确元素划分，测试非对齐读写与 DataCopyPad 哨兵防护：
    uint32_t smallNum = totalLen / blocks;
    uint32_t tailBlockNum = totalLen % blocks;
    GeneralTilingData t{totalLen, tileDataNum, bigNum, smallNum, tailBlockNum};

    sigmoid_general_custom<<<blocks, 0, g_stream>>>(
        static_cast<uint8_t*>(dx), static_cast<uint8_t*>(dy), t);
    aclrtSynchronizeStream(g_stream);
    aclrtMemcpy(hy.data(), outBytes, dy, outBytes, ACL_MEMCPY_DEVICE_TO_HOST);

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
    for (uint32_t s = 0; s < SENTINEL_N; ++s) {
        if (hy[totalLen + s] != SENTINEL_VAL) {
            std::cout << "[FAIL] " << name << " | sentinel corrupted at +" << s << " val=" << hy[totalLen + s] << std::endl;
            return false;
        }
    }
    std::cout << "[PASS] " << name << " (max_abs_err=" << maxErr << ", sentinel_ok)" << std::endl;
    return true;
}

int main() {
    if (aclInit(nullptr) != ACL_SUCCESS || aclrtSetDevice(0) != ACL_SUCCESS) return 1;
    aclrtCreateStream(&g_stream);
    bool ok = true;
    ok &= run_case("非对齐小形状 (7,83) 4核", 4, 7, 83, 64);
    ok &= run_case("对齐形状 (16,64) 4核", 4, 16, 64, 128);
    ok &= run_case("质数形状 (13,37) 8核", 8, 13, 37, 32);
    aclrtDestroyStream(g_stream);
    aclrtResetDevice(0);
    aclFinalize();
    return ok ? 0 : 1;
}
"""

sys.exit(run_asc_exercise("kernel.asc", HARNESS))
