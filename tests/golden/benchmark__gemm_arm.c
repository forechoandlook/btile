#include <arm_neon.h>
#include <stdint.h>
#include <math.h>
#pragma clang attribute push(__attribute__((target("fp16fml,i8mm,bf16"))), apply_to=function)

void gemm(
    float *A,
    float *B,
    float *C,
    int32_t M,
    int32_t N,
    int32_t K,
    int gx, int gy, int gz,
    int tid, int nthr)
{
    int _sbx = (gx + 3) / 4, _sby = (gy + 3) / 4;
    int _nsb = _sbx * _sby;
    for (int _i = tid; _i < _nsb * gz; _i += nthr) {
        int _bz = _i / _nsb;
        int _sb = _i % _nsb;
        int _sbxi = _sb % _sbx, _sbyi = _sb / _sbx;
        for (int _dy = 0; _dy < 4; _dy++)
        for (int _dx = 0; _dx < 4; _dx++) {
            int _bx = _sbxi * 4 + _dx, _by = _sbyi * 4 + _dy;
            if (_bx >= gx || _by >= gy) continue;
#line 20 "benchmark/gemm_arm.btile"
    int32_t bm = _by * 8;
#line 21 "benchmark/gemm_arm.btile"
    int32_t bn = _bx * 32;
#line 23 "benchmark/gemm_arm.btile"
    __attribute__((aligned(16))) float sA[8][16];
#line 24 "benchmark/gemm_arm.btile"
    __attribute__((aligned(16))) float sB[16][32];
#line 25 "benchmark/gemm_arm.btile"
    float32x4_t acc[8][8];
    for (int __i = 0; __i < 8; __i++) for (int __j = 0; __j < 8; __j++) acc[__i][__j] = vdupq_n_f32(0);
#line 27 "benchmark/gemm_arm.btile"
    for (int32_t k = 0; k < K; k = k + 16)     {
#line 28 "benchmark/gemm_arm.btile"
        for (int32_t r = 0; r < 8; r = r + 1)         for (int32_t c = 0; c < 16; c = c + 1)         sA[r][c] = A[(bm + r) * K + k + c];
#line 31 "benchmark/gemm_arm.btile"
        for (int32_t r = 0; r < 16; r = r + 1)         for (int32_t c = 0; c < 32; c = c + 1)         sB[r][c] = B[(k + r) * N + bn + c];
#line 35 "benchmark/gemm_arm.btile"
        {
            for (int __ki = 0; __ki < 16; __ki++) {
                float32x4_t __b[8];
                for (int __ni = 0; __ni < 8; __ni++) __b[__ni] = vld1q_f32(((float*)sB[__ki]) + __ni*4);
                for (int __mi = 0; __mi < 8; __mi++) {
                    float32x4_t _a = vdupq_n_f32((float)sA[__mi][__ki]);
                    for (int __ni = 0; __ni < 8; __ni++)
                        acc[__mi][__ni] = vfmaq_f32(acc[__mi][__ni], _a, __b[__ni]);
                }
            }
        }
    }
#line 38 "benchmark/gemm_arm.btile"
    for (int __mi = 0; __mi < 8; __mi++) for (int __ni = 0; __ni < 8; __ni++)
        vst1q_f32(((float*)(C + bm * N + bn)) + __mi*(N) + __ni*4, acc[__mi][__ni]);
        }
    }
}
#pragma clang attribute pop

