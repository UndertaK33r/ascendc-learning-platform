# 02｜PyTorch 算子接入与 Aclgraph 入图执行

写好一个独立运行的 `.asc` 算子后，最终目标往往是把它接入 PyTorch 训练或推理模型，并在低时延场景下消除频繁启动算子带来的 Host 调度开销。本节依据官方 `cann-learning-hub` 第 `07.02` 与第 `08.02` 课，梳理两条 PyTorch 绑定路线以及 `Aclgraph` 入图原理。

![pybind11 封装调用流程](/media/official/pybind_process_flow.png)

![NPUGraph 捕获与重放优势示意](/media/official/npugraph.jpg)

## 一、把 `.asc` Kernel 接入 PyTorch 的两种官方方式

第一种是 `pybind11` 直接绑定。在 C++ 封装文件中，通过 `PYBIND11_MODULE` 把接收 `at::Tensor` 的包装函数暴露给 Python，函数内部获取张量的 NPU 设备指针与当前流，直接以 `<<<>>>` 启动核函数。这种方式代码量最少、构建最简单，适合快速功能验证和 Eager 模式单算子测试；但缺点在于它绕过了 PyTorch 的 Dispatcher 分发体系，无法直接与 `torch.compile`、`autograd` 或后端图捕获无缝协同。

第二种是 `torch.library` 标准注册。开发者先通过 `TORCH_LIBRARY` 声明算子 schema，再通过 `TORCH_LIBRARY_IMPL(ns, PrivateUse1, m)` 注册昇腾 NPU 上的实际实现（PyTorch 中 NPU 设备对应的分发键为 `PrivateUse1`），同时为形状与类型推导注册 `Meta` 实现。走标准注册的算子能够自然接入 `torch.compile`、设备自动分发与图模式捕获，是工程交付推荐的长期方案。

## 二、Aclgraph 的定位与三阶段生命周期

PyTorch Eager 模式以单个算子为调度单位。模型每执行一步，Host CPU 都必须按顺序组织参数、检查状态并向 NPU 提交任务。对于大矩阵乘，Host 下发耗时只占很小比例；但对于大量连续执行的短算子，Host 侧调度间隙甚至可能超过 NPU 本身的计算耗时。

Aclgraph 是 CANN 与 ACL Runtime 提供的底层执行流记录能力。需要明确的是，Aclgraph 中的图既不是神经网络拓扑图，也不等同于 PyTorch 的 FX Graph，而是 Runtime 对一段提交到指定 Stream 上的 Device 任务序列、依赖关系、Kernel 参数与关键内存地址的固化表示。其完整生命周期包含三个阶段：首先是捕获 Capture，在指定 Stream 上录制一段真实下发的 NPU 任务；其次是实例化 Instantiate，将捕获结果编译为可直接启动的执行对象；最后是重放 Replay，每次执行只需一次启动指令即可把整段任务流完整提交给硬件执行。

## 三、PyTorch 入口与重放硬约束

在 PyTorch 侧，Aclgraph 可以通过两类入口使用。一是显式 `NPUGraph` API：开发者创建 `torch.npu.NPUGraph()` 对象，在 `with torch.npu.graph(g):` 上下文中完成一次前向捕获，之后反复调用 `g.replay()`。二是通过 `torch.compile(model, backend="npugraphs")` 或 `npugraph_ex` 后端从模型入口自动完成图切分与捕获。

无论采用哪一种入口，重放阶段都直接复用了捕获时记录下来的执行流与内存地址，因此必须遵守严格约束：输入张量的 `shape`、数据类型、控制流分支以及关键张量的设备内存地址都必须保持不变。每次新请求到来时，需要把新数据通过 `copy_()` 原地写入捕获时使用的静态输入张量，而不能每次重新分配新张量替换指针；如果动态分配或存在依赖于输入数值的 Host 端控制分支，就会导致捕获失效或重放读到过期数据。此外，只有当重放次数足够多、足以摊薄首次捕获与实例化开销，且算子本身较短受限于 Host 下发时，Aclgraph 才能带来明显端到端加速。
