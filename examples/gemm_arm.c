#include <arm_neon.h>
#include <stdint.h>
#include <math.h>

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
    int32_t bm = _by * 8;
    int32_t bn = _bx * 64;
    __attribute__((aligned(16))) float sA[8][16];
    __attribute__((aligned(16))) float sB[16][64];
    float32x4_t acc[8][16];
    for (int __i = 0; __i < 8; __i++) for (int __j = 0; __j < 16; __j++) acc[__i][__j] = vdupq_n_f32(0);
    for (int32_t k = 0; k < K; k = k + 16)     {
        for (int32_t r = 0; r < 8; r = r + 1)         for (int32_t c = 0; c < 16; c = c + 1)         sA[r][c] = A[(bm + r) * K + k + c];
        for (int32_t r = 0; r < 16; r = r + 1)         for (int32_t c = 0; c < 64; c = c + 1)         sB[r][c] = B[(k + r) * N + bn + c];
        {
            for (int __ki = 0; __ki < 16; __ki++) {
                float32x4_t __b[16];
                for (int __ni = 0; __ni < 16; __ni++) __b[__ni] = vld1q_f32(&sB[__ki][__ni*4]);
                for (int __mi = 0; __mi < 8; __mi++) {
                    float32x4_t _a = vdupq_n_f32(sA[__mi][__ki]);
                    for (int __ni = 0; __ni < 16; __ni++)
                        acc[__mi][__ni] = vfmaq_f32(acc[__mi][__ni], _a, __b[__ni]);
                }
            }
        }
    }
    for (int __mi = 0; __mi < 8; __mi++) for (int __ni = 0; __ni < 16; __ni++)
        vst1q_f32((C + bm * N + bn) + __mi*(N) + __ni*4, acc[__mi][__ni]);
        }
    }
}

