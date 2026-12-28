"""第 65 课练习：msprof 瓶颈诊断、GMM Roofline 核算与交错 A-B-B-A 实验判定。"""


def compute_gmm_roofline(
    M,
    K,
    N,
    E,
    half_c=False,
    peak_tflops=280.0,
    hbm_bw_gbs=1600.0,
):
    """计算 GroupedMatmulPerTokenQuant 的 Roofline 指标与瓶颈归类。"""
    raise NotImplementedError("TODO: compute_gmm_roofline")


def diagnose_msprof(counters):
    """根据 msprof 计数器判定主瓶颈、主导指标与首选优化杠杆。"""
    raise NotImplementedError("TODO: diagnose_msprof")


def evaluate_ab_experiment(a_us, b_us, min_gain_pct=2.0):
    """基于交错 A-B-B-A 配对样本，用中位数、MAD 与胜率判定性能结论。"""
    raise NotImplementedError("TODO: evaluate_ab_experiment")
