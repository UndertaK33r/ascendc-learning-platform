#pragma once
#include "ascendc_sim.h"
#include <cmath>
#include <cstdint>

using namespace AscendC;

// CANN-Samples 实战 02：高阶 Vector 归约 — RMSNorm 两趟 UB 归约
// 公式：对每一行 r in [0, M)：
//   rms = sqrt( (1/D) * sum_{c=0}^{D-1} x[r, c]^2 + eps )
//   y[r, c] = half( (x[r, c] / rms) * gamma[c] )
// 要求：
//   1. Init 中按行均匀多核切分（含空核保护），pitch = AlignUp(D, 16) 保证行起点 32B 对齐
//   2. 动态计算安全行块 tileRows_ 并复用单行 workBuf_，确保大隐藏维 (D=2048) 下 UB 严格 <= 192 KiB
//   3. 循环前常驻搬入 gamma[D]，主循环内用显式 MTE2_V / V_MTE2 / V_S / V_MTE3 / MTE3_V 同步
//   4. Pass 1 用 Mul + ReduceSum(D) 算平方和，Pass 2 复用 workBuf_ 算 Muls(invRms) + Mul(gamma) + Cast(CAST_RINT)
//   5. 非对齐列宽 D 必须用 DataCopyPad，严防越界踩踏哨兵或尾部脏数据污染

class KernelRmsNorm {
public:
    void Init(float* xGm, float* gammaGm, half* yGm, uint32_t M, uint32_t D, float eps) {
        // TODO 1: 使用 GetBlockIdx() / GetBlockNum() 按行均分 M 到各核，计算 rowStart_ 与 myRows_；
        //         若 myRows_ == 0 或 D == 0 直接返回。
        // TODO 2: 计算 pitch_ = (D + 15u) & ~15u；
        //         按 144 KiB 安全预算动态反推 tileRows_（固定开销 gammaBuf_ + workBuf_ + reduceBuf_，
        //         每行开销 xBuf_ 4B + yBuf_ 2B），保证任何合法 D 下 UB 峰值均 < 192 KiB。
        // TODO 3: 绑定 xG_ / gammaG_ / yG_，并用 pipe_.InitBuffer 分配 5 块 TBuf<VECCALC>。
        (void)xGm;
        (void)gammaGm;
        (void)yGm;
        M_ = M;
        D_ = D;
        eps_ = eps;
        pitch_ = 0u;
        rowStart_ = 0u;
        myRows_ = 0u;
        tileRows_ = 0u;
    }

    void Process() {
        if (myRows_ == 0u || D_ == 0u || tileRows_ == 0u) {
            return;
        }
        // TODO 4: 循环前常驻搬入 gamma[0..D) 到 gammaBuf_，完成 MTE2_V 同步。
        // TODO 5: 发放初始许可 V_MTE2 与 MTE3_V，按 tileRows_ 循环处理本核所有行：
        //         - Stage 1 (MTE2): 等 V_MTE2 -> 按行搬入 x -> 发 MTE2_V
        //         - Stage 2 (Vector): 等 MTE2_V 与 MTE3_V -> 逐行两趟归约（Mul + ReduceSum + V_S 同步读标量
        //           + Muls(invRms) + Mul(gamma) + Cast(CAST_RINT)）-> 发 V_MTE2 与 V_MTE3
        //         - Stage 3 (MTE3): 等 V_MTE3 -> 按行写回 y -> 发 MTE3_V
        // TODO 6: 循环结束后回收最后未消费的 V_MTE2 与 MTE3_V 许可。
    }

private:
    TPipe pipe_;
    TBuf<TPosition::VECCALC> xBuf_;
    TBuf<TPosition::VECCALC> yBuf_;
    TBuf<TPosition::VECCALC> gammaBuf_;
    TBuf<TPosition::VECCALC> workBuf_;
    TBuf<TPosition::VECCALC> reduceBuf_;

    GlobalTensor<float> xG_;
    GlobalTensor<float> gammaG_;
    GlobalTensor<half> yG_;

    uint32_t M_ = 0u;
    uint32_t D_ = 0u;
    float eps_ = 1e-5f;
    uint32_t pitch_ = 0u;
    uint32_t rowStart_ = 0u;
    uint32_t myRows_ = 0u;
    uint32_t tileRows_ = 0u;
};
