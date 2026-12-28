"""第 66 课练习：双门限精度对拍、0xA5 脏内存哨兵检测与对抗性用例生成。"""


def check_dual_threshold(actual, golden, rtol, atol, max_mismatch_ratio=0.001):
    """按逐元素双门限与 NaN 一票否决规则对拍实际输出与 Golden。"""
    raise NotImplementedError("TODO: check_dual_threshold")


def detect_unwritten_sentinel(buf_bytes, sentinel=0xA5, min_run=4):
    """扫描输出字节流，定位连续未覆写的脏内存哨兵区间。"""
    raise NotImplementedError("TODO: detect_unwritten_sentinel")


def generate_adversarial_gmm_cases():
    """产出覆盖 6 类必测对抗性边界且满足赛题契约的 GMM 测试用例集。"""
    raise NotImplementedError("TODO: generate_adversarial_gmm_cases")
