import sys
sys.path.insert(0, "/opt/cann_runner")
from cann_exercise_helper import run_asc_exercise

HARNESS = r"""
#include <cstdint>
#include <iostream>
#include <vector>

static aclrtStream g_stream = nullptr;

static AscendC::tiling::TCubeTiling make_tiling(int32_t M, int32_t N, int32_t K) {
    AscendC::tiling::TCubeTiling t{};
    t.usedCoreNum = 1;
    t.M = M; t.N = N; t.Ka = K; t.Kb = K;
    t.singleCoreM = M; t.singleCoreN = N; t.singleCoreK = K;
    t.baseM = 16; t.baseN = 16; t.baseK = 32;
    t.depthA1 = 1; t.depthB1 = 1;
    t.stepM = 1; t.stepN = 1; t.stepKa = 1; t.stepKb = 1;
    t.isBias = 1;
    t.iterateOrder = 0;
    t.shareMode = 0;
    t.shareL1Size = 512 * 1024;
    t.shareL0CSize = 128 * 1024;
    t.shareUbSize = 0;
    t.batchM = 1; t.batchN = 1; t.singleBatchM = 1; t.singleBatchN = 1;
    return t;
}

static bool run_case(const char* name, int32_t M, int32_t N, int32_t K) {
    std::vector<int8_t> ha(M * K), hb(K * N);
    std::vector<int32_t> hbias(N), hc(M * N, 0);
    for (int i = 0; i < M * K; ++i) ha[i] = static_cast<int8_t>((i % 7) - 3);
    for (int i = 0; i < K * N; ++i) hb[i] = static_cast<int8_t>((i % 5) - 2);
    for (int i = 0; i < N; ++i) hbias[i] = i * 2 - 10;

    void *da = nullptr, *db = nullptr, *dbias = nullptr, *dc = nullptr, *dws = nullptr;
    aclrtMalloc(&da, M * K, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&db, K * N, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&dbias, N * 4, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&dc, M * N * 4, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&dws, 1024 * 1024, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMemcpy(da, M * K, ha.data(), M * K, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(db, K * N, hb.data(), K * N, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(dbias, N * 4, hbias.data(), N * 4, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemset(dc, M * N * 4, 0x5A, M * N * 4);

    auto tiling = make_tiling(M, N, K);
    matmul_int8_custom<<<1, 0, g_stream>>>(
        static_cast<uint8_t*>(da), static_cast<uint8_t*>(db),
        static_cast<uint8_t*>(dbias), static_cast<uint8_t*>(dc),
        static_cast<uint8_t*>(dws), tiling);
    aclrtSynchronizeStream(g_stream);
    aclrtMemcpy(hc.data(), M * N * 4, dc, M * N * 4, ACL_MEMCPY_DEVICE_TO_HOST);

    aclrtFree(da);
    aclrtFree(db);
    aclrtFree(dbias);
    aclrtFree(dc);
    aclrtFree(dws);

    int errs = 0;
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            int32_t ref = hbias[n];
            for (int k = 0; k < K; ++k) {
                ref += static_cast<int32_t>(ha[m * K + k]) * static_cast<int32_t>(hb[k * N + n]);
            }
            if (hc[m * N + n] != ref) {
                ++errs;
            }
        }
    }
    if (errs > 0) {
        std::cout << "[FAIL] " << name << " | mismatch_count=" << errs << std::endl;
        return false;
    }
    std::cout << "[PASS] " << name << " (errs=0)" << std::endl;
    return true;
}

int main() {
    if (aclInit(nullptr) != ACL_SUCCESS || aclrtSetDevice(0) != ACL_SUCCESS) return 1;
    aclrtCreateStream(&g_stream);
    bool ok = true;
    ok &= run_case("INT8 Matmul 32x32x32", 32, 32, 32);
    ok &= run_case("INT8 Matmul 64x64x64", 64, 64, 64);
    aclrtDestroyStream(g_stream);
    aclrtResetDevice(0);
    aclFinalize();
    return ok ? 0 : 1;
}
"""

sys.exit(run_asc_exercise("kernel.asc", HARNESS))
