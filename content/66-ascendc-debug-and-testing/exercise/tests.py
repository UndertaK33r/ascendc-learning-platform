import math
import sys

import numpy as np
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


def test_dual_threshold_fp16_pass():
    golden = np.array([0.0, 1e-5, 10.0, 20000.0, -500.0], dtype=np.float64)
    # 0.0 处差 5e-4 (由 atol=1e-3 兜底); 20000.0 处差 15.0 (15/20000=7.5e-4 < rtol=1e-3)
    actual = np.array([5e-4, 1e-5 + 2e-4, 10.005, 20015.0, -500.4], dtype=np.float64)
    res = sol.check_dual_threshold(actual, golden, rtol=1e-3, atol=1e-3, max_mismatch_ratio=0.0)
    assert res["passed"] is True, f"合法双门限样本应通过: {res}"
    assert res["total"] == 5
    assert res["mismatched"] == 0
    assert res["has_nan"] is False
    assert math.isclose(res["max_abs_err"], 15.0, rel_tol=1e-9)


def test_dual_threshold_bf16_vs_fp16_and_ratio_limit():
    golden = np.full(1000, 100.0, dtype=np.float64)
    actual = golden.copy()
    # BF16 典型半 ULP 相对误差约 0.38%：100.0 -> 100.38
    actual[:] = 100.38
    strict_fp16 = sol.check_dual_threshold(actual, golden, rtol=1e-3, atol=1e-3, max_mismatch_ratio=0.001)
    bf16_gate = sol.check_dual_threshold(actual, golden, rtol=4e-3, atol=4e-3, max_mismatch_ratio=0.001)
    assert strict_fp16["passed"] is False and strict_fp16["mismatched"] == 1000
    assert bf16_gate["passed"] is True and bf16_gate["mismatched"] == 0

    # 1000 点中允许 0.001 即最多 1 点超限；2 点超限必须拒收
    actual2 = golden.copy()
    actual2[0] = 105.0
    r1 = sol.check_dual_threshold(actual2, golden, rtol=1e-3, atol=1e-3, max_mismatch_ratio=0.001)
    actual2[1] = 105.0
    r2 = sol.check_dual_threshold(actual2, golden, rtol=1e-3, atol=1e-3, max_mismatch_ratio=0.001)
    assert r1["passed"] is True and r1["mismatched"] == 1
    assert r2["passed"] is False and r2["mismatched"] == 2


def test_dual_threshold_nan_and_inf_veto():
    golden = np.ones(10000, dtype=np.float64)
    actual = golden.copy()
    actual[-1] = np.nan  # 占比仅 1e-4 < 0.001，但 NaN 必须一票否决！
    res_nan = sol.check_dual_threshold(actual, golden, rtol=1e-3, atol=1e-3, max_mismatch_ratio=0.001)
    assert res_nan["has_nan"] is True
    assert res_nan["mismatched"] == 1
    assert res_nan["passed"] is False, f"单个 NaN 必须一票否决: {res_nan}"

    g_inf = np.array([np.inf, -np.inf, 1.0])
    a_same = np.array([np.inf, -np.inf, 1.0])
    a_flip = np.array([np.inf, np.inf, 1.0])
    assert sol.check_dual_threshold(a_same, g_inf, 1e-3, 1e-3, 0.0)["passed"] is True
    assert sol.check_dual_threshold(a_flip, g_inf, 1e-3, 1e-3, 0.0)["passed"] is False


def test_dual_threshold_validation():
    for args in (
        (np.zeros((2, 3)), np.zeros((3, 2)), 1e-3, 1e-3, 0.001),
        (np.array([]), np.array([]), 1e-3, 1e-3, 0.001),
        (np.ones(4), np.ones(4), -1e-3, 1e-3, 0.001),
        (np.ones(4), np.ones(4), 1e-3, 1e-3, 1.5),
    ):
        try:
            sol.check_dual_threshold(*args)
        except ValueError:
            pass
        else:
            raise AssertionError(f"非法参数 {args[2:]} 应抛 ValueError")


def test_sentinel_detects_tail_and_multi_runs():
    # 模拟 32 字节输出：前 16 字节正常覆写，中间 4 字节未写，接着 4 字节正常，末尾 8 字节尾块未写
    buf = bytes([0x12] * 16 + [0xA5] * 4 + [0x34] * 4 + [0xA5] * 8)
    res = sol.detect_unwritten_sentinel(buf)
    assert res["clean"] is False, f"应检出未写哨兵: {res}"
    assert res["runs"] == [(16, 4), (24, 8)], f"区间定位错误: {res['runs']}"
    assert res["suspicious_bytes"] == 12
    assert res["total_bytes"] == 32


def test_sentinel_ignores_isolated_bytes_and_validates():
    # 正常输出里偶发孤立 1~3 个 0xA5 字节，默认 min_run=4 不应误报
    buf = bytes([0x00, 0xA5, 0x01, 0xA5, 0xA5, 0xA5, 0x02, 0x03])
    res_default = sol.detect_unwritten_sentinel(buf, sentinel=0xA5)
    assert res_default["clean"] is True
    assert res_default["runs"] == []
    assert res_default["suspicious_bytes"] == 0

    # 严苛模式 min_run=2 应定位到索引 3 长度 3
    res_strict = sol.detect_unwritten_sentinel(buf, sentinel=0xA5, min_run=2)
    assert res_strict["clean"] is False
    assert res_strict["runs"] == [(3, 3)]
    assert res_strict["suspicious_bytes"] == 3

    for bad_sentinel, bad_run in ((-1, 4), (256, 4), (0xA5, 0)):
        try:
            sol.detect_unwritten_sentinel(b"\x00\x00", sentinel=bad_sentinel, min_run=bad_run)
        except ValueError:
            pass
        else:
            raise AssertionError("非法 sentinel 或 min_run 应抛 ValueError")


def test_adversarial_cases_cover_all_6_categories():
    cases = sol.generate_adversarial_gmm_cases()
    assert isinstance(cases, list) and len(cases) >= 6, "至少应返回 6 条对抗性用例"
    required = {
        "empty_experts",
        "e_gt_m",
        "unaligned_kn",
        "zero_rows",
        "int8_extreme",
        "half_integer",
    }
    cats = {c["category"] for c in cases}
    missing = required - cats
    assert not missing, f"缺少必测对抗类别: {missing}"
    names = [c["name"] for c in cases]
    assert len(names) == len(set(names)), "用例 name 必须唯一"

    dtypes = {c["output_dtype"] for c in cases}
    gtypes = {c["group_list_type"] for c in cases}
    assert dtypes == {"float16", "bfloat16"}, f"应同时覆盖 float16 和 bfloat16，实际 {dtypes}"
    assert gtypes == {0, 1}, f"应同时覆盖 group_list_type 0 和 1，实际 {gtypes}"


def test_adversarial_cases_contract_and_invariants():
    cases = sol.generate_adversarial_gmm_cases()
    by_cat = {}
    for c in cases:
        M, K, N, E = c["M"], c["K"], c["N"], c["E"]
        assert 1 <= E <= 128 and 1 <= M <= 32768 and 1 <= K <= 8192 and 1 <= N <= 8192, f"越界维度: {c}"
        gt = c["group_list_type"]
        gl = c["group_list"]
        assert gt in (0, 1) and isinstance(gl, list) and len(gl) == E, f"group_list 长度不合法: {c}"
        assert all(isinstance(v, int) and 0 <= v <= M for v in gl), f"group_list 元素越界: {c}"
        if gt == 0:
            assert gl == sorted(gl) and gl[-1] == M, f"mode=0 必须单调且末尾等于 M: {c}"
            counts = [gl[0]] + [gl[i] - gl[i - 1] for i in range(1, E)]
        else:
            assert sum(gl) == M, f"mode=1 之和必须等于 M: {c}"
            counts = list(gl)
        expected_ws = "float32" if c["output_dtype"] == "float16" else "bfloat16"
        assert c["output_dtype"] in ("float16", "bfloat16")
        assert c["weight_scale_dtype"] == expected_ws, f"dtype 配对错误: {c}"
        assert isinstance(c.get("notes"), str) and len(c["notes"].strip()) > 0
        by_cat.setdefault(c["category"], []).append((c, counts))

    # 校验每一类对抗属性真实成立
    assert any(
        len(cnts) >= 4 and cnts[0] == 0 and cnts[-1] == 0 and any(v == 0 for v in cnts[1:-1]) and sum(cnts) > 0
        for _, cnts in by_cat["empty_experts"]
    ), "empty_experts 必须同时包含首、中、尾空专家且至少有一个非空专家"
    assert any(c["E"] > c["M"] for c, _ in by_cat["e_gt_m"]), "e_gt_m 必须满足 E > M"
    assert any(c["K"] % 32 != 0 and c["N"] % 16 != 0 for c, _ in by_cat["unaligned_kn"]), "unaligned_kn 需 K%32!=0 且 N%16!=0"
    assert any(c.get("x_value") == 0 for c, _ in by_cat["zero_rows"]), "zero_rows 需标明 x_value == 0"
    assert any(c.get("x_value") == -128 for c, _ in by_cat["int8_extreme"]), "int8_extreme 需标明 x_value == -128"


run("FP16 双门限通过（小值 atol + 大值 rtol）", test_dual_threshold_fp16_pass)
run("BF16/FP16 门限区分与错点比例上限", test_dual_threshold_bf16_vs_fp16_and_ratio_limit)
run("单个 NaN 与反向 Inf 一票否决", test_dual_threshold_nan_and_inf_veto)
run("双门限非法参数校验", test_dual_threshold_validation)
run("0xA5 脏内存哨兵：抓尾块与多段漏写", test_sentinel_detects_tail_and_multi_runs)
run("0xA5 脏内存哨兵：过滤孤立偶发字节与自定义 min_run", test_sentinel_ignores_isolated_bytes_and_validates)
run("对抗性用例：6 类边界与 dtype/mode 全覆盖", test_adversarial_cases_cover_all_6_categories)
run("对抗性用例：赛题契约与边界不变量自检", test_adversarial_cases_contract_and_invariants)

print(f"结果：{passed}/8 通过")
sys.exit(0 if passed == 8 else 1)
