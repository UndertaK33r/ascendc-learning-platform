# 02｜Tiling 结构体与多核切分：32B 对齐分核、空核保护与分块循环

第 01 课将整个输入一次搬进 UB 并在单核上算完。实际算子会遇到两个直接限制：第一，单个 AI Core 的 UB 只有 192 KiB，装不下大张量，必须在核内按 `tileLength` 循环分块处理；第二，昇腾 910B 拥有多个并行 AI Core，需要由 Host 下发统一的 `Tiling` 参数，再由各核根据自身编号计算负责的区间。

本课在 `half` 类型 `AddCustom` 上引入三个概念：通过 `GM_ADDR tilingGm` 传递参数结构体、按 32B 粒度做多核负载均衡切分（含空核保护），以及核内 `tile` 循环。本课所有测试输入仍保持为 16 个 `half`（32B）的倍数，非对齐尾块留到第 04 课处理。

## 一、SPMD 执行模型与 Tiling 参数传递

Ascend C 采用单程序多数据（SPMD）模型：Host 启动 `blockDim` 个逻辑核，所有核执行同一份核函数代码。核内通过两个官方 API 区分各自身份：

- `AscendC::GetBlockIdx()`：返回当前核的编号，范围 `[0, blockDim - 1]`。
- `AscendC::GetBlockNum()`：返回本次启动的总核数 `blockDim`。

随着算子参数增多，工程中通常把形状与分块大小打包进一个结构体（如 `AddTiling`），通过 Host 侧拷贝到设备 GM，再作为 `GM_ADDR tilingGm` 传入核函数：

```cpp
struct AddTiling {
    uint32_t totalLength;
    uint32_t tileLength;
};

extern "C" __global__ __aicore__ void add_custom(
    GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR tilingGm)
{
    AddTiling t{0, 0};
    const __gm__ uint32_t *s = reinterpret_cast<const __gm__ uint32_t *>(tilingGm);
    uint32_t *d = reinterpret_cast<uint32_t *>(&t);
    for (size_t i = 0; i < sizeof(t) / sizeof(uint32_t); ++i) {
        d[i] = s[i];
    }
    KernelAddCustom op;
    op.Init(x, y, z, t.totalLength, t.tileLength);
    op.Process();
}
```

将 `tilingGm` 按 `uint32_t` 逐字拷贝到栈变量 `t` 有两个好处：第一，避免在核内多次解引用慢速 `__gm__` 地址；第二，后续使用官方高阶库（如第 07 课的 `matmul::MatmulImpl::Init(&tiling, &pipe)`）时，接口要求普通栈/私有指针，不能直接传入 `__gm__` 指针。

## 二、按 32B 粒度切分多核区间

不能直接用 `totalLength / blkNum` 按元素切分。例如 `half` 类型 `totalLength = 512` 分给 `blkNum = 3` 核时，若按元素均分得到 `171 / 171 / 170`，各核起点 `0 / 171 / 342` 不是 16 的倍数，字节偏移不再 32B 对齐，后续 `DataCopy` 会失败。

正确做法是先将总元素数折算成 32B 单位块数（对 `half` 每块 16 个元素），按余数均匀分配块数，再乘回 16 得到元素偏移和长度：

```cpp
uint32_t blkIdx = AscendC::GetBlockIdx();
uint32_t blkNum = AscendC::GetBlockNum();

uint32_t totalUnits  = (totalLength + 15u) / 16u;
uint32_t baseUnits   = totalUnits / blkNum;
uint32_t remUnits    = totalUnits % blkNum;
uint32_t startUnit   = blkIdx * baseUnits + (blkIdx < remUnits ? blkIdx : remUnits);
uint32_t myUnits     = baseUnits + (blkIdx < remUnits ? 1u : 0u);
uint32_t blockOffset = startUnit * 16u;
```

用 `totalLength = 320`、`blkNum = 4`、`tileLength = 64` 验证：

- `totalUnits = 320 / 16 = 20`，`baseUnits = 5`，`remUnits = 0`。
- 4 个核各得 5 块（80 个 `half`），起点为 `0 / 80 / 160 / 240`，全部是 16 的倍数。
- 每个核的 `80` 大于 `tileLength = 64`，因此核内循环执行两轮：第 1 轮处理 `off = 0, curLen = 64`，第 2 轮处理 `off = 64, curLen = 16`。

再看**非整除与空核**场景：`totalLength = 64`、`blkNum = 8`：

- `totalUnits = 4`，`baseUnits = 0`，`remUnits = 4`。
- 核 `0..3`：`myUnits = 1`，各负责 16 个 `half`（起点 `0 / 16 / 32 / 48`）。
- 核 `4..7`：`myUnits = 0`，`blockOffset = 64 >= totalLength`。必须在 `Init` 中将 `blockLength_` 置 0 并直接 `return`，同时在 `Process()` 开头保护 `if (blockLength_ == 0 || tileLength_ == 0) return;`。

最后，处理有效长度时仍要钳制防止最后一核越界：

```cpp
if (blockOffset >= totalLength || myUnits == 0) {
    blockLength_ = 0;
    tileLength_ = 0;
    return;
}
uint32_t maxLen = myUnits * 16u;
blockLength_ = (blockOffset + maxLen > totalLength) ? (totalLength - blockOffset) : maxLen;
tileLength_ = tileLength > 0 ? tileLength : 16u;
```

## 三、带偏移的 GlobalTensor 绑定与核内 Tile 循环

`SetGlobalBuffer` 支持直接绑定本核的起始偏移地址，这样核内循环中的 `offset` 只需从 `0` 递增到 `blockLength_`：

```cpp
xGm_.SetGlobalBuffer((__gm__ half *)x + blockOffset, blockLength_);
yGm_.SetGlobalBuffer((__gm__ half *)y + blockOffset, blockLength_);
zGm_.SetGlobalBuffer((__gm__ half *)z + blockOffset, blockLength_);
pipe_.InitBuffer(inQueueX_, 1, tileLength_ * sizeof(half));
pipe_.InitBuffer(inQueueY_, 1, tileLength_ * sizeof(half));
pipe_.InitBuffer(outQueueZ_, 1, tileLength_ * sizeof(half));
```

指针算术 `(__gm__ half *)x + blockOffset` 会自动按 `sizeof(half)`（2 字节）推进，因此 `blockOffset` 是**元素偏移**而不是字节偏移。

`Process()` 中的分块循环同时兼容整除与末块小于 `tileLength_` 的情况：

```cpp
for (uint32_t off = 0; off < blockLength_; off += tileLength_) {
    uint32_t curLen = (off + tileLength_ > blockLength_) ? (blockLength_ - off) : tileLength_;
    CopyIn(off, curLen);
    Compute(curLen);
    CopyOut(off, curLen);
}
```

`CopyIn` 与 `CopyOut` 中用 `xGm_[offset]` 与 `zGm_[offset]` 访问当前分块的 GM 起点，并将 `curLen`（而非固定 `tileLength_`）传给 `DataCopy` 和 `Add`。

## 四、UB 占用检查

若 `tileLength = 64`（`half`，队列深度 `1`），单核 UB 总占用为 `3 × 64 × 2 B = 384 B`。即使输入扩展到数十万元素，只要 `tileLength` 固定，UB 占用也保持不变。

## 五、课后练习指南

本课练习文件为 `exercise/kernel.cpp`，评测在官方 CANN 8.5.0 容器内覆盖四组 CPU 孪生用例（`N=256/tile=64/cores=1`、`N=512/tile=64/cores=4`、`N=320/tile=64/cores=4`、`N=64/tile=32/cores=8`）以及一组 `bisheng` + `camodel` 仿真（`N=512/tile=64/cores=4`）。请按顺序完成：

- `TODO 0`：骨架已给出 `tilingGm` 逐字拷贝示例，核对字段顺序与 `struct AddTiling` 一致。
- `TODO 1`：按 16 个 `half` 粒度计算 `blockOffset`、`blockLength_` 与 `tileLength_`，包含空核提前返回。
- `TODO 2`：用 `(__gm__ half *)x + blockOffset` 绑定本核 `GlobalTensor`，并按 `tileLength_ * sizeof(half)` 初始化三个队列。
- `TODO 3–6`：编写带 `curLen` 保护的 `for` 循环及 `CopyIn(off, curLen)`、`Compute(curLen)`、`CopyOut(off, curLen)`。

常见错误：一是 `SetGlobalBuffer` 漏加 `+ blockOffset`，导致所有核都在重复读写第 0 段数据；二是 `Compute` 或 `CopyOut` 误传 `tileLength_` 而不是 `curLen`，在 `N=320/tile=64/cores=4`（每核 80 元素，第二块仅 16 元素）时发生越界覆写相邻核结果。
