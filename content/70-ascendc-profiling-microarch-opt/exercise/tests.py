import math
import sys

import solution as sol

passed = 0


def run(name, check):
    global passed
    try:
        check()
    except Exception as exc:
        print(f"[FAIL] {name} | {type(exc).__name__}: {exc}")
    else:
        passed += 1
        print(f"[PASS] {name}")


def close(a, b, rel=1e-6, abs_tol=1e-9):
    return math.isclose(a, b, rel_tol=rel, abs_tol=abs_tol)


def test_large_m_halfc_crosses_ridge():
    off = sol.compute_gmm_roofline(4096, 768, 1024, 4, half_c=False)
    on = sol.compute_gmm_roofline(4096, 768, 1024, 4, half_c=True)
    # 独立手算：flops = 2 * 4096 * 768 * 1024 = 6_442_450_944
    # io = 4096*768 + 4*768*1024 + 2*4096*1024 = 14_680_064
    # ws_off = 8*4096*1024 = 33_554_432 -> total = 48_234_496 -> ai = 133.56521739...
    # ws_on  = 4*4096*1024 = 16_777_216 -> total = 31_457_280 -> ai = 204.8
    assert off["flops"] == 6442450944, f"flops 错误: {off['flops']}"
    assert off["workspace_bytes"] == 33554432, f"关 HalfC 工作区应为双程 8MN: {off['workspace_bytes']}"
    assert off["total_bytes"] == 48234496, f"总流量错误: {off['total_bytes']}"
    assert close(off["ridge_point"], 175.0), f"拐点应为 175.0: {off['ridge_point']}"
    assert close(off["ai"], 6442450944 / 48234496), f"AI 错误: {off['ai']}"
    assert off["bound"] == "memory_bound", f"关 HalfC 应为 memory_bound: {off['bound']}"
    assert close(off["memory_us"], 48234496 / 1600e9 * 1e6), "memory_us 计算错误"
    assert close(off["roofline_us"], off["memory_us"]), "memory_bound 下 roofline_us 应等于 memory_us"

    assert on["workspace_bytes"] == 16777216, f"开 HalfC 工作区应减半为 4MN: {on['workspace_bytes']}"
    assert on["total_bytes"] == 31457280, f"开 HalfC 总流量错误: {on['total_bytes']}"
    assert close(on["ai"], 204.8), f"开 HalfC AI 应为 204.8: {on['ai']}"
    assert on["bound"] == "compute_bound", f"开 HalfC 应跨入 compute_bound: {on['bound']}"
    assert close(on["roofline_us"], on["compute_us"]), "compute_bound 下 roofline_us 应等于 compute_us"


def test_small_m_multi_expert_memory_bound():
    res = sol.compute_gmm_roofline(32, 768, 1024, 8, half_c=False)
    # flops = 50_331_648; io = 24_576 + 6_291_456 + 65_536 = 6_381_568; ws = 262_144; total = 6_643_712
    assert res["flops"] == 50331648
    assert res["total_bytes"] == 6643712
    assert close(res["ai"], 50331648 / 6643712)
    assert res["bound"] == "memory_bound"


def test_roofline_validation_and_custom_hw():
    for bad_args in (
        (0, 64, 64, 1),
        (64, -1, 64, 1),
        (64, 64, 64, 0),
    ):
        try:
            sol.compute_gmm_roofline(*bad_args)
        except ValueError:
            pass
        else:
            raise AssertionError(f"非法维度 {bad_args} 应抛 ValueError")
    try:
        sol.compute_gmm_roofline(64, 64, 64, 1, peak_tflops=0.0)
    except ValueError:
        pass
    else:
        raise AssertionError("peak_tflops <= 0 应抛 ValueError")

    custom = sol.compute_gmm_roofline(
        512, 512, 512, 1, half_c=True, peak_tflops=100.0, hbm_bw_gbs=1000.0
    )
    # flops = 2*512^3 = 268_435_456; bytes = (1+1+2+4)*512^2 = 8*262144 = 2_097_152 -> ai = 128.0 >= 100.0
    assert close(custom["ridge_point"], 100.0)
    assert close(custom["ai"], 128.0)
    assert custom["bound"] == "compute_bound"


def test_diagnose_compute_and_vector_bound():
    comp = sol.diagnose_msprof({
        "task_duration_us": 260.0,
        "pipe_time_us": 230.0,
        "aic_mac_ratio": 0.82,
        "aic_mte2_ratio": 0.45,
        "aic_fixpipe_ratio": 0.30,
        "aiv_vec_ratio": 0.40,
        "aiv_mte2_ratio": 0.32,
        "aiv_mte3_ratio": 0.25,
    })
    assert comp == {
        "bottleneck": "compute_bound",
        "dominant_metric": "aic_mac_ratio",
        "lever": "improve_cube_tiling_and_l0_reuse",
    }, f"compute_bound 诊断错误: {comp}"

    vec = sol.diagnose_msprof({
        "task_duration_us": 180.0,
        "pipe_time_us": 150.0,
        "aic_mac_ratio": 0.35,
        "aic_mte2_ratio": 0.28,
        "aiv_vec_ratio": 0.74,
        "aiv_mte2_ratio": 0.40,
        "aiv_mte3_ratio": 0.30,
    })
    assert vec == {
        "bottleneck": "vector_bound",
        "dominant_metric": "aiv_vec_ratio",
        "lever": "vectorize_epilogue_and_batch_rows",
    }, f"vector_bound 诊断错误: {vec}"


def test_diagnose_hbm_workspace_vs_l1():
    ws_hbm = sol.diagnose_msprof({
        "task_duration_us": 340.0,
        "pipe_time_us": 290.0,
        "aic_mac_ratio": 0.48,
        "aic_mte2_ratio": 0.52,
        "aic_fixpipe_ratio": 0.84,
        "aiv_vec_ratio": 0.41,
        "aiv_mte2_ratio": 0.79,
        "aiv_mte3_ratio": 0.45,
    })
    assert ws_hbm == {
        "bottleneck": "hbm_bound",
        "dominant_metric": "aic_fixpipe_ratio",
        "lever": "enable_halfc_or_shrink_workspace",
    }, f"工作区 HBM 诊断错误: {ws_hbm}"

    l1_hbm = sol.diagnose_msprof({
        "task_duration_us": 397.5,
        "pipe_time_us": 340.0,
        "aic_mac_ratio": 0.40,
        "aic_mte2_ratio": 0.88,
        "aic_fixpipe_ratio": 0.35,
        "aiv_vec_ratio": 0.30,
        "aiv_mte2_ratio": 0.38,
        "aiv_mte3_ratio": 0.22,
    })
    assert l1_hbm == {
        "bottleneck": "hbm_bound",
        "dominant_metric": "aic_mte2_ratio",
        "lever": "increase_l1_reuse_and_coalesce_gm",
    }, f"L1 读带宽诊断错误: {l1_hbm}"


def test_diagnose_launch_and_sync_bound():
    launch = sol.diagnose_msprof({
        "task_duration_us": 8.5,
        "pipe_time_us": 2.1,
        "aic_mac_ratio": 0.12,
        "aic_mte2_ratio": 0.18,
        "aiv_vec_ratio": 0.10,
    })
    assert launch == {
        "bottleneck": "launch_bound",
        "dominant_metric": "task_duration_us",
        "lever": "merge_small_kernels_or_reduce_launch_overhead",
    }, f"launch_bound 诊断错误: {launch}"

    sync_pipe = sol.diagnose_msprof({
        "task_duration_us": 420.0,
        "pipe_time_us": 180.0,
        "aic_mac_ratio": 0.50,
        "aic_mte2_ratio": 0.48,
        "aiv_vec_ratio": 0.46,
    })
    assert sync_pipe == {
        "bottleneck": "sync_bound",
        "dominant_metric": "pipe_time_us",
        "lever": "overlap_double_buffer_and_reduce_sync",
    }, f"pipe_time sync_bound 诊断错误: {sync_pipe}"

    sync_idle = sol.diagnose_msprof({
        "task_duration_us": 200.0,
        "aic_mac_ratio": 0.30,
        "aic_mte2_ratio": 0.35,
        "aiv_vec_ratio": 0.28,
    })
    assert sync_idle == {
        "bottleneck": "sync_bound",
        "dominant_metric": "all_pipes_idle",
        "lever": "overlap_double_buffer_and_reduce_sync",
    }, f"all_pipes_idle sync_bound 诊断错误: {sync_idle}"


def test_ab_improved_and_regressed():
    imp = sol.evaluate_ab_experiment(
        [100.0, 102.0, 99.0, 101.0],
        [94.0, 95.88, 93.06, 94.94],
        min_gain_pct=2.0,
    )
    assert imp["verdict"] == "improved", f"稳定 6% 提速应判 improved: {imp}"
    assert close(imp["median_gain_pct"], 6.0, rel=1e-4)
    assert imp["mad_pct"] < 0.05
    assert close(imp["win_rate"], 1.0)

    reg = sol.evaluate_ab_experiment(
        [200.0, 200.0, 200.0, 200.0],
        [212.0, 210.0, 214.0, 212.0],
        min_gain_pct=2.0,
    )
    assert reg["verdict"] == "regressed", f"稳定 6% 回退应判 regressed: {reg}"
    assert close(reg["median_gain_pct"], -6.0, rel=1e-4)
    assert close(reg["win_rate"], 0.0)


def test_ab_noisy_stepm_and_validation():
    # 高噪声假收益：配对增益为 [10, -5, 8, -1] -> median=3.5, mad=5.5, win_rate=0.5
    noisy = sol.evaluate_ab_experiment(
        [100.0, 100.0, 100.0, 100.0],
        [90.0, 105.0, 92.0, 101.0],
        min_gain_pct=2.0,
    )
    assert noisy["verdict"] == "inconclusive", f"高噪声样本不能判 improved: {noisy}"
    assert close(noisy["median_gain_pct"], 3.5)
    assert close(noisy["mad_pct"], 5.5)

    # stepM 否证反例：aic_mte2 从 397.51 变为 397.35 级别
    stepm = sol.evaluate_ab_experiment(
        [397.51, 397.60, 397.40, 397.55],
        [397.35, 397.48, 397.32, 397.45],
        min_gain_pct=2.0,
    )
    assert stepm["verdict"] == "inconclusive", f"微弱 0.03% 差异应判 inconclusive: {stepm}"

    for bad_a, bad_b in (([100.0], [95.0]), ([100.0, 100.0], [95.0]), ([100.0, 0.0], [95.0, 95.0])):
        try:
            sol.evaluate_ab_experiment(bad_a, bad_b)
        except ValueError:
            pass
        else:
            raise AssertionError(f"非法样本 {(bad_a, bad_b)} 应抛 ValueError")


run("大 M 开关 HalfC 跨越 Roofline 拐点", test_large_m_halfc_crosses_ridge)
run("小 M 多专家权重主导 Memory Bound", test_small_m_multi_expert_memory_bound)
run("Roofline 参数校验与自定义硬件口径", test_roofline_validation_and_custom_hw)
run("msprof 诊断：Compute Bound 与 Vector Bound", test_diagnose_compute_and_vector_bound)
run("msprof 诊断：HBM Bound 细分工作区与 L1 复用", test_diagnose_hbm_workspace_vs_l1)
run("msprof 诊断：Launch Bound 与 Sync Bound", test_diagnose_launch_and_sync_bound)
run("交错 A-B-B-A 判定：稳定提速与明确回退", test_ab_improved_and_regressed)
run("交错 A-B-B-A 判定：噪声假收益、stepM 反例与校验", test_ab_noisy_stepm_and_validation)

print(f"结果：{passed}/8 通过")
sys.exit(0 if passed == 8 else 1)
