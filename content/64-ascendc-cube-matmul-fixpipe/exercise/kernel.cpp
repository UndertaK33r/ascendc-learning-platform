// 第 64 课实战（官方 CANN 8.5.0 / Ascend910B1）：纯 AIC Cube Matmul（matmul::MatmulImpl）
// 硬件红线：910B1 L1=512 KiB, L0A=64 KiB, L0B=64 KiB, L0C=128 KiB（切勿按 256 KiB 算）
// 要求：
//   1. 保留 #define ASCENDC_CUBE_ONLY 与 KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY)
//   2. 按 uint32_t 逐字拷贝 GM tilingGm 到栈上 TCubeTiling tiling（禁止直接强转 __gm__ 指针传给 Init）
//   3. 使用全局 matmul::MatmulType 与 matmul::MatmulImpl<AType, BType, CType> 完成 FP16 x FP16 -> FP32 矩阵乘
#define ASCENDC_CUBE_ONLY
#include "kernel_operator.h"
#include "lib/matmul_intf.h"

extern "C" __global__ __aicore__ void mm_cube_custom(GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR tilingGm)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);

    // TODO 1: 把 GM_ADDR tilingGm 逐 uint32_t 拷贝到栈变量 TCubeTiling tiling
    (void)a;
    (void)b;
    (void)c;
    (void)tilingGm;

    // TODO 2: 定义 AType/BType (GM, ND, half) 与 CType (GM, ND, float)
    // TODO 3: 绑定 GlobalTensor aGm(M*Ka), bGm(Kb*N), cGm(M*N)
    // TODO 4: 实例化 TPipe pipe 与 matmul::MatmulImpl<AType, BType, CType> mm;
    //         调用 mm.SetSubBlockIdx(0); mm.Init(&tiling, &pipe);
    //         mm.SetTensorA(aGm); mm.SetTensorB(bGm); mm.IterateAll(cGm); mm.End();
}
