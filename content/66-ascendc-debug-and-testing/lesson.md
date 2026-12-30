# 06｜算子调试、精度对拍与工程化：CPU 调测、0xA5 脏内存与双门限误差标准

算子工程最可怕的不是直接崩溃，而是**“本地样例全绿，换个形状就静默算错”**。成熟的 CANN 算子必须把防错嵌进测试基建：用 `0xA5` 脏内存抓漏写、用 CPU/NPU 分层调测提效、用双门限标准防漏判、用 6 类对抗性用例提前引爆边界 Bug。

## 一、为什么输出缓冲必须预先 `memset(0xA5)`？

打开 [[src:main.asc:103-105|输出 0xA5 脏内存初始化]]，宿主程序分配输出显存后并不清零，而是写入：

```cpp
check(aclrtMemset(ptr, spec.bytes, 0xA5, spec.bytes));
```

如果清成 `0x00`，一旦 Kernel 漏写了全零行、空专家后的尾行或非对齐尾列，而 Golden 恰好在这些位置也是 `0`，测试就会**假绿**。预先染成 `0xA5`（`10100101`）后，`0xA5A5` 解释为 `FP16` 是显著非零的 `-0.0220`，更重要的是在原始输出字节流里扫描连续 `>= 4` 字节的 `0xA5` 哨兵段，漏写尾块、偏移错位立刻原形毕露。

## 二、`run.sh cpu` 调测 vs `run.sh npu` 实机验证分工

对照 [[src:run.sh:4-19|CPU/NPU 双模式构建与验证]] 与 [[src:main.asc:145-150|CPU 调试单核 vs NPU 多核]]，两种模式各司其职、不可互相替代：

| 维度 | `run.sh cpu`（CPU 孪生调测） | `run.sh npu`（910B 实机验证） |
|---|---|---|
| 核数 | `ASCENDC_CPU_DEBUG` 固定 `cores = 1` | 读取设备真实多核数 |
| 强项 | 编译快、支持 `printf`/GDB 断点与越界排查 | 跑真实 AIC/AIV 硬件流水、Fixpipe 与跨核握手 |
| 专抓 | 分组路由、空专家跳过、尾块索引、数值公式 | 多核唯一写者冲突、跨核死锁、32B 对齐硬故障、实测性能 |
| 盲区 | **单核通过不代表多核无竞态**，测不出异步流水 Bug | 排逻辑 Bug 成本高，不适合直接裸调复杂分支 |

铁律：**单核逻辑先在 `cpu` 调清，再上 `npu` 过全量多核与精度门禁。**

## 三、双门限精度标准与 `FP16` / `BF16` 差异

对照 [[src:sample.py:62-83|双门限精度校验实现]]，合格对拍必须是**逐元素双门限 + 错点比例上限 + NaN 一票否决**：

$$|a_i - g_i| \le \text{atol} + \text{rtol} \cdot |g_i|$$

- **只看 `atol`**：大值（如 `50000`）1 ULP 已远超 `0.001`，误杀合法舍入；
- **只看 `rtol`**：接近 `0` 的点极微噪声即触发极大相对误差；
- **只看均值 `MAE`**：400 万点里藏进 1 个 `NaN`（`nanmean` 甚至静默吞掉）或尾列全错，均值依然达标，直接放行坏算子！

**`FP16` 与 `BF16` 门限绝不能混用**：`FP16` 有 10 位显式尾数（半 ULP ≈ `4.9e-4`），常用 `rtol=1e-3, atol=1e-3`；`BF16` 仅 7 位尾数（1 ULP ≈ `7.8e-3`，半 ULP 达 `3.9e-3`），必须放宽至 `rtol=4e-3 ~ 8e-3`。但无论何种格式，**哪怕只出现 1 个 `NaN` 都必须一票否决**，因为单个 `NaN` 进入下游 Softmax/LayerNorm 就会传染整张特征图。

![0xA5 脏内存探针与 FP16/BF16 双门限误差包络对比图](/media/diagrams/10-debug-0xa5-dual-threshold.svg)

## 四、构造 6 类必测「对抗性用例」

对照 [[src:reference.py:54-125|Golden 契约与分组校验]]，上板前至少配齐 6 类高杀伤用例：

1. **`empty_experts`**：首、中、尾全含空专家，抓 `TaskCursor` 跳组错位与空专家死锁；
2. **`e_gt_m`**：`E > M`，抓按专家数分配任务越界；
3. **`unaligned_kn`**：`K % 32 != 0` 且 `N % 16 != 0`（如 `K=37, N=19`），抓 `b1` 尾部脏值与 `DataCopy` 覆写下一行；
4. **`zero_rows`**：全零行（`x_value=0`），配合 `0xA5` 抓漏写全零行；
5. **`int8_extreme`**：`INT8 = -128` 极值（`x_value=-128`，`-128×-128=16384`），测 INT32 累加与 `HalfC` 上界；
6. **`half_integer`**：`j + 0.5` 半整数边界，测 `CAST_RINT` 就近偶数舍入。

## 五、实战练习

本课练习共 8 条测试，在 `solution.py` 实现三函数：

1. `check_dual_threshold(actual, golden, rtol, atol, max_mismatch_ratio=0.001)`：转 `float64` 后校验同形状、非空、参数合法（否抛 `ValueError`）。任一侧 `NaN` 判不匹配；非有限值仅同号无穷（`+inf==+inf` 或 `-inf==-inf`）判匹配；有限值按 `|a-g| <= atol + rtol*|g|`。在有限配对上求 `max_abs_err` 与 `max_rel_err`（`diff==0` 计 `0.0`，否则 `diff / max(|g|, 1e-12)`；无有限配对为 `inf`）。`has_nan = bool(np.any(np.isnan(a)))`，`passed = (not has_nan) and (mismatched <= max_mismatch_ratio * total)`，返回 `{"passed", "total", "mismatched", "mismatch_ratio", "max_abs_err", "max_rel_err", "has_nan"}`。
2. `detect_unwritten_sentinel(buf_bytes, sentinel=0xA5, min_run=4)`：校验 `0 <= sentinel <= 255` 且 `min_run >= 1`（否抛 `ValueError`）。找出所有长度 `>= min_run` 的极大连续 `sentinel` 字节段 `(start, length)`，返回 `{"clean", "runs", "suspicious_bytes", "total_bytes"}`。
3. `generate_adversarial_gmm_cases()`：返回 `>= 6` 条合法用例字典（键 `name, category, M, K, N, E, group_list_type, group_list, output_dtype, weight_scale_dtype, x_value, notes`），覆盖全部 6 个 `category`（满足各自边界不变量）、合法赛题契约，且同时覆盖 `float16/bfloat16` 与 `group_list_type=0/1`。

**工程口诀** 输出先染 `0xA5`，单核调清上多核；双门限拒单点 NaN，六类边界全拉满。
