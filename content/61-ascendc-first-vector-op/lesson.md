# 01｜核函数、SPMD 与 Hello World

从本节开始，所有实验均采用官方 `cann-learning-hub` 的单文件 `.asc` 直调写法。同一份源文件同时包含设备侧核函数与主机侧启动逻辑，经由 `bisheng --npu-arch=dav-2201` 直接编译并在 `Ascend910B1` 仿真器上运行。

## 一、核函数的定义与修饰符

核函数是 Ascend C 算子在设备侧的入口，其返回值类型必须为 `void`。

![Ascend C 核函数声明结构](/media/official/kernel_function.png)编写核函数时，需要在普通 C++ 函数声明之前同时添加函数类型限定符 `__global__` 与执行空间限定符。`__global__` 表明该函数可通过内核调用符 `<<<...>>>` 从主机侧异步拉起；执行空间限定符则告知编译器核函数运行在哪些硬件单元上，共有四种常见选择。

首先是 `__aicore__`，它表明代码在设备侧 AI Core 上执行，编译器根据函数体内是否出现 Vector 或 Cube 指令自动推断核型；需要注意，如果核函数只包含 `AscendC::printf` 等标量指令，自动识别会失败，此时必须显式指定核型。其次是 `__vector__` 与 `__cube__`，分别表示核函数只在 Vector 核或 Cube 核上运行。最后是 `__mix__(cube, vec)`，用于分离架构下同时启用 Cube 与 Vector 的融合算子，括号中的两个整数表示每组逻辑任务配比的核数，常见合法组合包括 `(1, 0)`、`(0, 1)`、`(1, 1)` 与 `(1, 2)`。

核函数的参数列表只允许基础数据类型、由基础数据类型组成的结构体以及基础数据类型的指针。对于指向 Global Memory 的指针参数，需要加上 `__gm__` 限定符。为了统一接口形态，官方模板通常将指针参数写成 `GM_ADDR`，它在头文件里等价于 `__gm__ uint8_t*`，进入核函数后再按实际类型转换绑定到 `GlobalTensor`。

## 二、SPMD 多核并行与内核调用符

Ascend C 在多个 AI Core 之间采用 SPMD 即单程序多数据并行模型，在单个 AI Core 内部采用 SIMD 即单指令多数据并行模型。主机侧通过 `<<<numBlocks, dynUBufSize, stream>>>` 下发任务时，会同时启动 `numBlocks` 个逻辑 Block；每个 Block 运行完全相同的核函数代码，唯一区别在于调用 `AscendC::GetBlockIdx()` 获得的逻辑编号不同，调用 `AscendC::GetBlockNum()` 则可取得总 Block 数。开发者依据这两个数值为每个核计算各自负责的数据起始偏移与长度。

![Host 与 Device 异构并行协同机制](/media/official/heterogeneous_parallel_programming.png)

![SPMD 单程序多数据并行示意图](/media/official/spmd_parallel_computing_schematic.png)

调用符中的第二个参数 `dynUBufSize` 用于配置动态 UB 空间大小，单位为字节，在 Atlas A2 与 A3 系列产品上通常设为 `0` 或 `nullptr`。第三个参数 `stream` 类型为 `aclrtStream`，用于维护异步任务的执行顺序。核函数调用提交后主机侧会立即返回，因此主机端在拷回结果或释放显存之前，必须调用 `aclrtSynchronizeStream(stream)` 等待全部设备侧任务执行完毕。

## 三、完整剖析 Hello World 与 AscendCL 生命周期

官方最小 `.asc` 示例同时展示了设备侧核函数与主机侧运行时管理资源的完整申请、使用与释放顺序。

```cpp
#include "acl/acl.h"
#include "kernel_operator.h"

__global__ __vector__ void hello_world()
{
    AscendC::printf("[Block (%lu/%lu)]: Hello World!!!\n",
                    AscendC::GetBlockIdx(), AscendC::GetBlockNum());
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
```

主机侧的调用顺序非常固定：先调用 `aclInit` 初始化 AscendCL 运行环境，再通过 `aclrtSetDevice` 选定设备并由 `aclrtCreateStream` 创建异步流；如果算子涉及张量输入输出，还需要成对调用 `aclrtMalloc`、`aclrtMemcpy` 进行设备显存申请与数据拷入；任务同步完成后，按与创建相反的顺序依次销毁显存、流、重置设备并调用 `aclFinalize`。

## 四、从 Hello World 到最小多核向量计算

在真正处理张量数据时，需要把输入从 GM 搬入 UB，调用矢量指令计算后再写回 GM。

![SIMD 矢量计算数据流](/media/official/simd_vector_data_flow.svg)下面这段简化流程演示了多核切分与最小 `TPipe`、`TQue` 搬运计算框架：每个核先按 `blockLen = totalLength / AscendC::GetBlockNum()` 计算自己负责的元素数与偏移，绑定 `GlobalTensor`；接着向 `TPipe` 注册输入队列 `VECIN` 与输出队列 `VECOUT`；随后按固定 `TILE` 分块执行 `AllocTensor`、`DataCopy`、`EnQue`、`DeQue`、矢量计算、`EnQue`、`DeQue`、`DataCopy` 与 `FreeTensor`。

其中需要特别留意 `AscendC::DataCopy` 与矢量算术指令的参数顺序：第一个参数永远是目标 `dst`，第二个参数才是源 `src`。在 `CopyIn` 中应当写 `DataCopy(xLocal, xGm[off], tile)`，在 `CopyOut` 中则应当写 `DataCopy(zGm[off], zLocal, tile)`。此外，`GlobalTensor` 的下标与 `DataCopy` 的第三个参数均以元素个数而非字节数为单位，而 `pipe.InitBuffer` 的第三个参数则必须以字节为单位。

## 五、课后练习指南

本节练习要求补全 `kernel.asc` 中的多核向量乘加核函数 `vec_scale_add`，实现 `z[i] = alpha * x[i] + y[i]`。输入 `x`、`y` 与输出 `z` 均为 `float` 类型，标量系数 `alpha` 直接按值传入核函数。评测用例保证每核处理长度均为 `TILE_LEN = 64` 的整数倍，并分别在 `1` 核 `N = 64` 与 `4` 核 `N = 256` 两种配置下运行 `camodel` 仿真对拍。
