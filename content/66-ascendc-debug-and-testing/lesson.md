# 06｜算子调试与精度验证：脏内存探针、双门限与边界用例

在算子开发中，比直接崩溃更难排查的问题是常规样例全部通过，但换到特殊形状或尾块后出现静默计算错误。可靠的验证体系通常包含四个部分：使用 `0xA5` 脏内存初始化输出缓冲、合理分工 CPU 调试与 NPU 验证、采用兼顾绝对与相对误差的双门限标准，以及主动构造覆盖边界条件的测试集合。

## 一、输出缓冲为什么要预填充 `0xA5`

宿主程序分配输出显存后，不应习惯性地清零，而更适合填入非零特征字节：

```cpp
check(aclrtMemset(ptr, spec.bytes, 0xA5, spec.bytes));
```

如果事先清成 `0x00`，一旦核函数漏写了全零行、空专家后的尾行或非对齐尾列，而参考结果在这些位置恰好也是 `0`，测试就会错误地显示通过。预填充为 `0xA5` 后，`0xA5A5` 解释为 FP16 是非零的 `-0.0220`；此外在原始字节流中检索连续至少 4 字节的 `0xA5` 片段，也能直接暴露漏写尾块和地址偏移错误。

## 二、CPU 调试与 NPU 实机验证的分工

CPU 孪生调试模式和 NPU 实机运行模式各自覆盖不同的风险，不能相互替代。

| 维度 | CPU 孪生调试 | NPU 实机验证 |
| --- | --- | --- |
| 核数 | `ASCENDC_CPU_DEBUG` 通常固定为单核 | 读取设备真实多核数 |
| 优势 | 编译快，支持 `printf`、GDB 断点与逻辑排查 | 执行真实的 AIC/AIV 硬件流水、Fixpipe 与跨核握手 |
| 主要检查 | 分组路由、空专家跳过、尾块索引与数学公式 | 多核写冲突、跨核死锁、32B 对齐异常与实测耗时 |
| 局限 | 单核通过不能说明多核无竞态，也无法暴露异步流水缺陷 | 直接定位复杂分支逻辑成本较高 |

因此工程上通常遵循先在 CPU 模式调通单核逻辑与公式，再在 NPU 上完成多核、对齐、精度和性能验证的顺序。

## 三、双门限精度标准与 FP16、BF16 差异

可靠的逐元素精度对比需要同时结合双门限公式、错点比例上限以及 `NaN` 否决规则：

$$|a_i - g_i| \le \text{atol} + \text{rtol} \cdot |g_i|$$

如果只看绝对误差 `atol`，大数值如 50000 的正常舍入间距就可能超过 `0.001`，造成误判；如果只看相对误差 `rtol`，接近 0 的位置极小噪声也会带来很大的相对偏差；如果只看均值 `MAE`，数百万个元素里混入个别 `NaN` 或尾列整体算错，平均值仍可能看似正常。

FP16 与 BF16 的精度容差也不能混用。FP16 拥有 10 位显式尾数，半个 ULP 约 `4.9e-4`，常用 `rtol=1e-3`、`atol=1e-3`；BF16 仅有 7 位尾数，半个 ULP 达到 `3.9e-3`，通常需要将 `rtol` 放宽到 `4e-3` 至 `8e-3`。无论采用哪种格式，只要输出中出现哪怕一个 `NaN`，就必须判定不通过，因为 `NaN` 进入后续归约层会扩散至整行输出。

![0xA5 脏内存探针与 FP16/BF16 双门限误差包络对比图](/media/diagrams/10-debug-0xa5-dual-threshold.svg)

## 四、六类必测的边界用例

沿用第 05 课介绍的 `GroupedMatmulPerTokenQuant` 契约，上板前至少应构造六类针对性用例。首先是 `empty_experts`，在首部、中部和尾部都设置空专家，用于检查分组游标跳转与空任务同步。其次是 `e_gt_m`，即专家数大于 token 行数，检查是否错误按专家数划分任务造成越界。再次是 `unaligned_kn`，令 `K` 不是 32 的倍数且 `N` 不是 16 的倍数，例如 `K=37`、`N=19`，检查片上残留脏值与尾列越界覆写。

此外还应包含三类数值边界用例：`zero_rows` 输入全零行并配合 `0xA5` 哨兵检查是否漏写；`int8_extreme` 取 INT8 极值 `-128`，此时 `-128 × -128 = 16384`，用于检验 INT32 累加与 `HalfC` 缩放上界；`half_integer` 构造 `j + 0.5` 等中点值，核验 `CAST_RINT` 是否严格按就近偶数舍入。

## 五、本课练习

本课练习共 8 条测试，请在 `solution.py` 中实现以下三个函数。

首先是 `check_dual_threshold(actual, golden, rtol, atol, max_mismatch_ratio=0.001)`。输入转 `float64` 后检查同形状、非空且参数合法，否则抛出 `ValueError`。任一侧出现 `NaN` 判为不匹配；非有限值仅同号无穷判匹配；有限值按 `|a - g| <= atol + rtol * |g|` 判断。在有限配对上统计 `max_abs_err` 与 `max_rel_err`，其中 `diff == 0` 时相对误差计 `0.0`，否则取 `diff / max(|g|, 1e-12)`，无有限配对时为 `inf`。最终 `has_nan = bool(np.any(np.isnan(a)))`，`passed = (not has_nan) and (mismatched <= max_mismatch_ratio * total)`，返回键为 `passed`、`total`、`mismatched`、`mismatch_ratio`、`max_abs_err`、`max_rel_err`、`has_nan` 的字典。

其次是 `detect_unwritten_sentinel(buf_bytes, sentinel=0xA5, min_run=4)`。校验 `0 <= sentinel <= 255` 且 `min_run >= 1`，否则抛出 `ValueError`。找出所有长度不小于 `min_run` 的极大连续 `sentinel` 字节段 `(start, length)`，返回 `clean`、`runs`、`suspicious_bytes` 和 `total_bytes`。

最后是 `generate_adversarial_gmm_cases()`。返回至少 6 条合法用例字典，包含 `name`、`category`、`M`、`K`、`N`、`E`、`group_list_type`、`group_list`、`output_dtype`、`weight_scale_dtype`、`x_value`、`notes` 等键，完整覆盖上述 6 个 `category` 且满足各自边界不变量，同时涵盖 `float16` 与 `bfloat16` 以及 `group_list_type` 为 0 和 1 的两种格式。
