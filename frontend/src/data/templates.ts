import type { LabTemplate } from '@/types'

export const BLANK_LAB_TEMPLATE: LabTemplate = {
  id: '__blank__',
  title: '空白算子 · 官方单文件 .asc（CANN 8.5.0）',
  level: '自由',
  category: '自定义算子',
  mode: 'cann_sim',
  description:
    '默认采用 cann-learning-hub 官方单文件 .asc 写法，支持 __global__ __vector__ / __cube__ / __mix__ 与 <<<>>> 直接启动核函数。',
  challenge: '修改核函数逻辑并在 Ascend910B1 camodel 下运行，查看控制台输出与 msprof 真实指令流水。',
  code: `// 官方单文件 .asc 写法（CANN 8.5.0 / Ascend910B1 camodel）
// 可直接使用 __global__ __vector__ / __cube__ / __mix__ 与 <<<>>> 调用核函数。
#include "acl/acl.h"
#include "kernel_operator.h"

__global__ __vector__ void hello_world()
{
    AscendC::printf("[Block (%lu/%lu)]: Hello World!!!\\n", AscendC::GetBlockIdx(), AscendC::GetBlockNum());
}

int32_t main(int argc, char const *argv[])
{
    aclInit(nullptr);
    int32_t deviceId = 0;
    aclrtSetDevice(deviceId);
    aclrtStream stream = nullptr;
    aclrtCreateStream(&stream);

    constexpr uint32_t numBlocks = 8;
    hello_world<<<numBlocks, 0, stream>>>();
    aclrtSynchronizeStream(stream);

    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return 0;
}
`,
}

export const BLANK_PYTHON_TEMPLATE = `# 纯净 Python 3 / NumPy 自由草稿（隔离沙箱直接运行，按 ⌘↵ 执行）
import numpy as np

def grouped_matmul_a8w8_demo(x_i8, w_i8, x_scale, w_scale, group_ends):
    """A8W8 GroupedMatmul Per-Token / Per-Channel 反量化参考原型"""
    M, K = x_i8.shape
    E, Kw, N = w_i8.shape
    assert K == Kw
    y = np.empty((M, N), dtype=np.float16)
    start = 0
    for e, end in enumerate(group_ends):
        if end > start:
            acc = x_i8[start:end].astype(np.int32) @ w_i8[e].astype(np.int32)
            val = acc.astype(np.float32) * w_scale[e][None, :] * x_scale[start:end, None]
            y[start:end] = val.astype(np.float16)
        start = end
    return y

rng = np.random.default_rng(42)
M, K, N, E = 12, 64, 32, 4
x = rng.integers(-64, 64, size=(M, K), dtype=np.int8)
w = rng.integers(-64, 64, size=(E, K, N), dtype=np.int8)
xs = rng.uniform(0.01, 0.1, size=(M,)).astype(np.float32)
ws = rng.uniform(0.01, 0.1, size=(E, N)).astype(np.float32)
ends = [3, 3, 9, 12]  # 含空专家 e=1

out = grouped_matmul_a8w8_demo(x, w, xs, ws, ends)
print("output shape:", out.shape, "dtype:", out.dtype, "mean:", float(out.mean()))
assert out.shape == (M, N) and np.all(np.isfinite(out))
print("[PASS] A8W8 GroupedMatmul NumPy 原型校验通过")
`

export const CHEATSHEET_910B = [
  { title: '片上内存红线', body: 'UB = 192 KB · L1 = 512 KB · L0A/L0B = 64 KB · L0C = 128 KB' },
  { title: '32B 对齐规则', body: 'DataCopy 搬运字节数须 32B 对齐（8×fp32 / 16×fp16 / 32×int8）；非对齐尾块用 DataCopyPad' },
  { title: 'TQue 成对铁律', body: 'AllocTensor → EnQue → DeQue → FreeTensor 严格成对；Double Buffer 传 bufferNum=2' },
  { title: '参数顺序防呆', body: 'DataCopy(dst, src, count) 与 Add/Mul(dst, src0, src1, count) 第 1 参永远是目标 dst' },
  { title: 'AIC / AIV 1:2 同步', body: 'CrossCoreSetFlag / CrossCoreWaitFlag 须成对配平；MoE 空专家（M_e=0）跳过计算时别破坏配对' },
  { title: 'A8W8 累加与舍入', body: 'INT8×INT8→INT32（K≤8192 不溢出）→ FP32 反量化 → RoundMode::CAST_RINT 转 FP16/BF16' },
]

export const CATEGORY_ORDER = [
  'Ascend C 算子实战',
  'Ascend C 进阶与工程',
  '决赛代码解剖',
  '推理优化',
  '性能工程',
  '分布式',
  'Transformer',
  '实战项目',
  '岗位情报',
  '面经',
  '结业',
]
