#!/usr/bin/env python3
"""第 75 课判题脚本：动态 Shape、TilingKey 分发与 aclnn Workspace 规划。"""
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


def test_tiling_key_roundtrip_all_32():
    dtype_codes = {"float16": 0, "float32": 1, "bfloat16": 2, "int8": 3}
    seen = set()
    for dtype, code in dtype_codes.items():
        for aligned in (False, True):
            for double_buf in (False, True):
                for has_tail in (False, True):
                    expected_key = (
                        code
                        | (int(aligned) << 2)
                        | (int(double_buf) << 3)
                        | (int(has_tail) << 4)
                    )
                    key = sol.encode_tiling_key(dtype, aligned, double_buf, has_tail)
                    assert isinstance(key, int) and not isinstance(key, bool)
                    assert key == expected_key, (
                        f"({dtype},{aligned},{double_buf},{has_tail}) 期望 key={expected_key}，实际 {key}"
                    )
                    seen.add(key)
                    dec = sol.decode_tiling_key(key)
                    assert dec == {
                        "dtype": dtype,
                        "aligned": aligned,
                        "double_buf": double_buf,
                        "has_tail": has_tail,
                    }, f"解码不匹配: key={key} -> {dec}"
    assert seen == set(range(32)), f"32 种组合应铺满 0..31，实际 {len(seen)} 种"


def test_tiling_key_validation():
    for args in (
        ("float64", True, True, False),
        ("int32", False, False, False),
        ("float16", 1, True, False),
        ("float16", True, "yes", False),
        ("float16", True, True, 0),
    ):
        try:
            sol.encode_tiling_key(*args)
        except ValueError:
            pass
        else:
            raise AssertionError(f"非法编码入参 {args} 应抛 ValueError")

    for bad_key in (-1, 32, 64, True, False, "12", 1.5):
        try:
            sol.decode_tiling_key(bad_key)
        except ValueError:
            pass
        else:
            raise AssertionError(f"非法 key={bad_key!r} 应抛 ValueError")


def test_dynamic_tiling_large_even_no_tail():
    # 262144 个 FP16（512 KiB），8 核，每核 32768 元素 = 2 * 16384，无尾块快路径
    plan = sol.plan_dynamic_tiling(
        total_elems=262144,
        dtype_bytes=2,
        available_cores=8,
        ub_limit=196608,
        copies=3,
        double_buf=True,
    )
    assert plan["used_cores"] == 8
    assert plan["former_num"] == 8 and plan["tail_num"] == 0
    assert plan["former_elems"] == 32768 and plan["tail_elems"] == 0
    assert plan["tile_bytes"] == 32768 and plan["tile_elems"] == 16384
    assert plan["aligned"] is True and plan["has_tail"] is False
    # float16(0) | aligned(4) | double_buf(8) | has_tail(0) = 12
    assert plan["tiling_key"] == 12, f"期望 tiling_key=12，实际 {plan['tiling_key']}"


def test_dynamic_tiling_uneven_former_tail_and_32b_floor():
    # 1024 个 FP16 = 64 个 32B 块，分 6 核 -> 4 个大核 11 块(176)，2 个小核 10 块(160)
    plan = sol.plan_dynamic_tiling(
        total_elems=1024,
        dtype_bytes=2,
        available_cores=6,
        ub_limit=196608,
        copies=3,
        double_buf=True,
    )
    assert plan["used_cores"] == 6
    assert plan["former_num"] == 4 and plan["tail_num"] == 2
    assert plan["former_elems"] == 176 and plan["tail_elems"] == 160
    assert plan["former_num"] * plan["former_elems"] + plan["tail_num"] * plan["tail_elems"] == 1024
    assert plan["former_elems"] % 16 == 0 and plan["tail_elems"] % 16 == 0
    assert plan["aligned"] is True and plan["has_tail"] is True
    # float16(0) | aligned(4) | double_buf(8) | has_tail(16) = 28
    assert plan["tiling_key"] == 28

    # 验证单槽字节非 32B 倍数时必须向下取整：196608 // (5*2) = 19660 -> 19648 B -> 9824 个 FP16
    plan5 = sol.plan_dynamic_tiling(
        total_elems=50000,
        dtype_bytes=2,
        available_cores=4,
        ub_limit=196608,
        copies=5,
        double_buf=True,
    )
    assert plan5["tile_bytes"] == 19648 and plan5["tile_elems"] == 9824
    assert plan5["tile_bytes"] % 32 == 0
    assert plan5["tile_bytes"] * 5 * 2 <= 196608


def test_dynamic_tiling_small_input_core_cap_and_empty():
    # 极小非对齐输入：10 个 FP16，仅占 1 个 32B 块 -> 只启 1 核，绝不启 20 核
    p1 = sol.plan_dynamic_tiling(total_elems=10, dtype_bytes=2, available_cores=20)
    assert p1["used_cores"] == 1
    assert p1["former_num"] == 1 and p1["tail_num"] == 0
    assert p1["former_elems"] == 10 and p1["tail_elems"] == 0
    assert p1["aligned"] is False and p1["has_tail"] is True
    # float16(0) | aligned(0) | double_buf(8) | has_tail(16) = 24
    assert p1["tiling_key"] == 24

    # 小对齐输入：48 个 FP16 = 3 个 32B 块 -> 只启 3 核
    p2 = sol.plan_dynamic_tiling(total_elems=48, dtype_bytes=2, available_cores=20)
    assert p2["used_cores"] == 3
    assert p2["former_num"] == 3 and p2["tail_num"] == 0
    assert p2["former_elems"] == 16 and p2["tail_elems"] == 0
    assert p2["aligned"] is True and p2["has_tail"] is True
    assert p2["tiling_key"] == 28

    # 空张量安全保护
    p0 = sol.plan_dynamic_tiling(total_elems=0, dtype_bytes=4, available_cores=8)
    assert p0["used_cores"] == 0
    assert p0["former_num"] == 0 and p0["tail_num"] == 0
    assert p0["former_elems"] == 0 and p0["tail_elems"] == 0
    assert p0["aligned"] is True and p0["has_tail"] is False
    # float32(1) | aligned(4) | double_buf(8) | has_tail(0) = 13
    assert p0["tiling_key"] == 13


def test_dynamic_tiling_unaligned_dtypes_and_validation():
    # 非对齐 FP32 单缓冲：1003 元素分 4 核 -> 3 个大核 251、1 个小核 250
    p_fp32 = sol.plan_dynamic_tiling(
        total_elems=1003,
        dtype_bytes=4,
        available_cores=4,
        ub_limit=196608,
        copies=3,
        double_buf=False,
    )
    assert p_fp32["used_cores"] == 4
    assert p_fp32["former_num"] == 3 and p_fp32["tail_num"] == 1
    assert p_fp32["former_elems"] == 251 and p_fp32["tail_elems"] == 250
    assert p_fp32["tile_bytes"] == 65536 and p_fp32["tile_elems"] == 16384
    assert p_fp32["aligned"] is False and p_fp32["has_tail"] is True
    # float32(1) | aligned(0) | double_buf(0) | has_tail(16) = 17
    assert p_fp32["tiling_key"] == 17

    # 显式 bfloat16 与默认 int8
    p_bf16 = sol.plan_dynamic_tiling(
        total_elems=128, dtype_bytes=2, available_cores=4, dtype="bfloat16"
    )
    assert sol.decode_tiling_key(p_bf16["tiling_key"])["dtype"] == "bfloat16"

    p_i8 = sol.plan_dynamic_tiling(total_elems=96, dtype_bytes=1, available_cores=8)
    assert p_i8["used_cores"] == 3 and p_i8["former_elems"] == 32
    assert sol.decode_tiling_key(p_i8["tiling_key"])["dtype"] == "int8"

    # 非法参数校验
    for kwargs in (
        {"total_elems": -1, "dtype_bytes": 2, "available_cores": 4},
        {"total_elems": 64, "dtype_bytes": 3, "available_cores": 4},
        {"total_elems": 64, "dtype_bytes": 2, "available_cores": 0},
        {"total_elems": 64, "dtype_bytes": 2, "available_cores": 4, "ub_limit": 64, "copies": 3, "double_buf": True},
        {"total_elems": 64, "dtype_bytes": 4, "available_cores": 4, "dtype": "bfloat16"},
    ):
        try:
            sol.plan_dynamic_tiling(**kwargs)
        except ValueError:
            pass
        else:
            raise AssertionError(f"非法参数 {kwargs} 应抛 ValueError")


def test_aclnn_workspace_sys_and_512b_alignment():
    sys_ws = 16 * 1024 * 1024  # 16777216 B
    res = sol.compute_aclnn_workspace([100, 512, 513], sys_workspace=sys_ws, align=512)
    assert res["sys_workspace"] == 16777216
    assert res["aligned_sizes"] == [512, 512, 1024]
    assert res["offsets"] == [16777216, 16777728, 16778240]
    assert res["user_bytes"] == 2048
    assert res["total_bytes"] == 16779264
    for off, raw, aln in zip(res["offsets"], [100, 512, 513], res["aligned_sizes"]):
        assert off >= res["sys_workspace"]
        assert off % 512 == 0 and aln >= raw and aln % 512 == 0
    for i in range(len(res["offsets"]) - 1):
        assert res["offsets"][i] + res["aligned_sizes"][i] <= res["offsets"][i + 1]


def test_aclnn_workspace_edge_cases_and_validation():
    empty = sol.compute_aclnn_workspace([])
    assert empty["sys_workspace"] == 16 * 1024 * 1024
    assert empty["user_bytes"] == 0
    assert empty["total_bytes"] == 16 * 1024 * 1024
    assert empty["offsets"] == [] and empty["aligned_sizes"] == []

    # 含 0 字节段 + 非对齐 sys_workspace + 自定义 align=64
    custom = sol.compute_aclnn_workspace([0, 33, 0, 64], sys_workspace=100, align=64)
    assert custom["sys_workspace"] == 128
    assert custom["aligned_sizes"] == [0, 64, 0, 64]
    assert custom["offsets"] == [128, 128, 192, 192]
    assert custom["user_bytes"] == 128
    assert custom["total_bytes"] == 256

    for args in (
        ([128], 1024, 0),
        ([128], 1024, 100),
        ([128], -1, 512),
        ([-16], 1024, 512),
        ([True], 1024, 512),
    ):
        try:
            sol.compute_aclnn_workspace(*args)
        except ValueError:
            pass
        else:
            raise AssertionError(f"非法 Workspace 参数 {args} 应抛 ValueError")


run("TilingKey 32 种全组合位编码与解码往返检验", test_tiling_key_roundtrip_all_32)
run("TilingKey 非法 dtype、非 bool 标志与越界 key 校验", test_tiling_key_validation)
run("动态 Tiling：大张量均匀对齐切分与无尾块快路径 (key=12)", test_dynamic_tiling_large_even_no_tail)
run("动态 Tiling：32B 块对齐大小核拆分与单槽 32B 向下取整", test_dynamic_tiling_uneven_former_tail_and_32b_floor)
run("动态 Tiling：极小输入控核 (used_cores < available_cores) 与空张量保护", test_dynamic_tiling_small_input_core_cap_and_empty)
run("动态 Tiling：非对齐多 dtype (FP32/BF16/INT8) 与非法参数校验", test_dynamic_tiling_unaligned_dtypes_and_validation)
run("aclnn Workspace：16 MiB 系统区与多段 512B 独立对齐偏移校验", test_aclnn_workspace_sys_and_512b_alignment)
run("aclnn Workspace：空列表、零字节段、自定义对齐与参数校验", test_aclnn_workspace_edge_cases_and_validation)

print(f"结果：{passed}/8 通过")
sys.exit(0 if passed == 8 else 1)
