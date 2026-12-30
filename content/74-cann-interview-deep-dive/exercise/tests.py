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


def test_tiling_standard_aligned():
    # 1M FP16 元素，32 核，192 KiB UB，双缓冲 3 份：每槽 32768 B -> 16384 元素
    res = sol.whiteboard_tiling_solver(1048576, 2, 32)
    assert res == {
        "block_elems": 32768,
        "active_cores": 32,
        "last_core_elems": 32768,
        "max_tile_elems": 16384,
        "tile_elems": 16384,
        "tile_num": 2,
        "last_tile_elems": 16384,
        "ub_used_bytes": 196608,
        "needs_tail_pad": False,
    }, f"标准双缓冲 Tiling 错误: {res}"


def test_tiling_floor_32b_alignment():
    # buffers=2, copies=5 -> 196608 // 10 = 19660 B -> 必须向下 32B 对齐到 19648 B -> 9824 个 FP16 元素
    res = sol.whiteboard_tiling_solver(200000, 2, 4, ub_limit=196608, buffers=2, copies=5)
    assert res["block_elems"] == 50000
    assert res["max_tile_elems"] == 9824, f"未向下 32B 对齐: {res['max_tile_elems']}"
    assert res["tile_elems"] == 9824
    assert (res["tile_elems"] * 2) % 32 == 0
    assert res["tile_num"] == 6
    assert res["last_tile_elems"] == 50000 - 5 * 9824  # 880
    assert res["ub_used_bytes"] == 196480 and res["ub_used_bytes"] <= 196608
    # 880 * 2 = 1760 B, 1760 % 32 == 0
    assert res["needs_tail_pad"] is False


def test_tiling_uneven_cores_and_tail_pad():
    # total_elems=100005, FP32(4B), num_cores=8 -> block_elems=12501, active_cores=8, last_core=12498
    # ub_limit=196608, buffers=2, copies=3 -> slot=32768 B -> max_tile_elems=8192
    # tile_num=2, last_tile_elems=4309 -> 4309*4=17236 B -> 17236 % 32 == 20 != 0 -> needs_tail_pad=True
    res = sol.whiteboard_tiling_solver(100005, 4, 8)
    assert res["block_elems"] == 12501
    assert res["active_cores"] == 8
    assert res["last_core_elems"] == 12498
    assert res["tile_elems"] == 8192
    assert res["tile_num"] == 2
    assert res["last_tile_elems"] == 4309
    assert res["needs_tail_pad"] is True
    assert res["ub_used_bytes"] == 196608


def test_tiling_small_tensor_single_tile_and_idle_cores():
    # total_elems=5, FP16(2B), num_cores=16 -> block_elems=1, active_cores=5, last_core_elems=1
    res = sol.whiteboard_tiling_solver(5, 2, 16)
    assert res["block_elems"] == 1
    assert res["active_cores"] == 5
    assert res["last_core_elems"] == 1
    assert res["tile_elems"] == 1
    assert res["tile_num"] == 1
    assert res["last_tile_elems"] == 1
    assert res["ub_used_bytes"] == 32 * 2 * 3  # 单槽向上对齐到 32B 再乘 6 = 192 B
    assert res["needs_tail_pad"] is True


def test_tiling_validation():
    for bad in (
        (0, 2, 8, 196608, 2, 3),
        (1024, 3, 8, 196608, 2, 3),
        (1024, 2, 0, 196608, 2, 3),
        (1024, 2, 8, 160, 2, 3),  # 160 // 6 = 26 < 32
    ):
        try:
            sol.whiteboard_tiling_solver(*bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"非法参数 {bad} 应抛 ValueError")


def test_cube_ai_square_and_exact_ridge():
    # INT8(1B) -> FP16(2B) 方阵：AI = S / 2，拐点 175 -> S=350 恰好进入 compute_bound，S=349 仍在 memory_bound
    at_ridge = sol.estimate_cube_ai(350, 350, 350, in_bytes=1, out_bytes=2)
    below = sol.estimate_cube_ai(349, 349, 349, in_bytes=1, out_bytes=2)
    assert at_ridge["flops"] == 2 * 350 * 350 * 350
    assert at_ridge["bytes_moved"] == 4 * 350 * 350
    assert math.isclose(at_ridge["ai"], 175.0, rel_tol=1e-9)
    assert math.isclose(at_ridge["ridge_point"], 175.0, rel_tol=1e-9)
    assert at_ridge["is_compute_bound"] is True
    assert below["is_compute_bound"] is False


def test_cube_ai_small_m_decode_and_custom_hw():
    # Decode 风格小 M：M=16, K=4096, N=4096, FP16->FP16
    dec = sol.estimate_cube_ai(16, 4096, 4096, in_bytes=2, out_bytes=2)
    want_flops = 2 * 16 * 4096 * 4096
    want_bytes = (16 * 4096 + 4096 * 4096) * 2 + (16 * 4096) * 2
    assert dec["flops"] == want_flops
    assert dec["bytes_moved"] == want_bytes
    assert math.isclose(dec["ai"], want_flops / want_bytes, rel_tol=1e-9)
    assert dec["is_compute_bound"] is False

    # 低拐点硬件（100 TFLOPS / 2000 GB/s -> ridge=50）下 M=128, K=1024, N=1024 INT8->FP16
    custom = sol.estimate_cube_ai(128, 1024, 1024, in_bytes=1, out_bytes=2, peak_tflops=100.0, hbm_bw_gbs=2000.0)
    assert math.isclose(custom["ridge_point"], 50.0, rel_tol=1e-9)
    # flops = 268_435_456; bytes = (131072 + 1048576)*1 + 131072*2 = 1_441_792 -> ai ≈ 186.18 >= 50
    assert math.isclose(custom["ai"], 268435456 / 1441792, rel_tol=1e-9)
    assert custom["is_compute_bound"] is True


def test_cube_ai_validation():
    for bad in (
        (0, 64, 64, 1, 2),
        (64, -8, 64, 1, 2),
        (64, 64, 64, 0, 2),
        (64, 64, 64, 1, 0),
    ):
        try:
            sol.estimate_cube_ai(*bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"非法参数 {bad} 应抛 ValueError")
    try:
        sol.estimate_cube_ai(64, 64, 64, peak_tflops=-10.0)
    except ValueError:
        pass
    else:
        raise AssertionError("负峰值算力应抛 ValueError")


run("标准双缓冲 3 份 FP16 Tiling（整除 32B）", test_tiling_standard_aligned)
run("非 32B 整除槽位必须向下对齐（copies=5）", test_tiling_floor_32b_alignment)
run("非均匀核间切分与尾块 DataCopyPad 判定", test_tiling_uneven_cores_and_tail_pad)
run("小张量单 Tile 与空闲核统计", test_tiling_small_tensor_single_tile_and_idle_cores)
run("Tiling 非法参数与 UB 不足 32B 校验", test_tiling_validation)
run("白板 Cube AI：方阵精确跨越拐点 S=350", test_cube_ai_square_and_exact_ridge)
run("白板 Cube AI：Decode 小 M 受限于带宽与自定义硬件", test_cube_ai_small_m_decode_and_custom_hw)
run("Cube AI 非法参数校验", test_cube_ai_validation)

print(f"结果：{passed}/8 通过")
sys.exit(0 if passed == 8 else 1)
