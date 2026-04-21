#include <immintrin.h>
#include <math.h>

void gemm(
    float *A,
    float *B,
    float *C,
    int M,
    int N,
    int K,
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
#line 11 "examples/gemm_x86.btile"
    int bm = _by * 8;
#line 12 "examples/gemm_x86.btile"
    int bn = _bx * 64;
#line 14 "examples/gemm_x86.btile"
    __attribute__((aligned(32))) float sA[8][16];
#line 15 "examples/gemm_x86.btile"
    __attribute__((aligned(32))) float sB[16][64];
#line 16 "examples/gemm_x86.btile"
    __m256 acc[8][8];
    for (int __i = 0; __i < 8; __i++) for (int __j = 0; __j < 8; __j++) acc[__i][__j] = _mm256_set1_ps(0);
#line 18 "examples/gemm_x86.btile"
    for (int k = 0; k < K; k = k + 16)     {
#line 19 "examples/gemm_x86.btile"
        for (int r = 0; r < 8; r = r + 1)         for (int c = 0; c < 16; c = c + 1)         sA[r][c] = A[(bm + r) * K + k + c];
#line 22 "examples/gemm_x86.btile"
        for (int r = 0; r < 16; r = r + 1)         for (int c = 0; c < 64; c = c + 1)         sB[r][c] = B[(k + r) * N + bn + c];
#line 26 "examples/gemm_x86.btile"
        {
            for (int __ki = 0; __ki < 16; __ki++) {
                __m256 __b[8];
                for (int __ni = 0; __ni < 8; __ni++) __b[__ni] = _mm256_loadu_ps(&sB[__ki][__ni*8]);
                for (int __mi = 0; __mi < 8; __mi++) {
                    __m256 _a = _mm256_set1_ps(sA[__mi][__ki]);
                    for (int __ni = 0; __ni < 8; __ni++)
                        acc[__mi][__ni] = _mm256_fmadd_ps(_a, __b[__ni], acc[__mi][__ni]);
                }
            }
        }
    }
#line 29 "examples/gemm_x86.btile"
    for (int __mi = 0; __mi < 8; __mi++) for (int __ni = 0; __ni < 8; __ni++)
        _mm256_storeu_ps((C + bm * N + bn) + __mi*(N) + __ni*8, acc[__mi][__ni]);
        }
    }
}

