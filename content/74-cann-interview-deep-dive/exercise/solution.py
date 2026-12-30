"""第 67 课练习：面试白板 Tiling 求解器与 Cube 单次 GEMM 算术强度速算器。"""


def whiteboard_tiling_solver(
    total_elems,
    dtype_bytes,
    num_cores,
    ub_limit=196608,
    buffers=2,
    copies=3,
):
    """白板手推多核分块与 32B 对齐的 UB 双缓冲 Tiling 参数。"""
    raise NotImplementedError("TODO: whiteboard_tiling_solver")


def estimate_cube_ai(
    M,
    K,
    N,
    in_bytes=1,
    out_bytes=2,
    peak_tflops=280.0,
    hbm_bw_gbs=1600.0,
):
    """白板快速估算单次 Cube GEMM 的算术强度及是否进入计算受限区。"""
    raise NotImplementedError("TODO: estimate_cube_ai")
