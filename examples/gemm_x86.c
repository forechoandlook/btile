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
    for (int _i = tid; _i < gx * gy * gz; _i += nthr) {
        int _bx = _i % gx;
        int _by = (_i / gx) % gy;
        int _bz = _i / (gx * gy);
    int bm = _by * 8;
    int bn = _bx * 64;
    __attribute__((aligned(32))) float sA[8][16];
    __attribute__((aligned(32))) float sB[16][64];
    __m256 acc[8][8];
    for (int __i = 0; __i < 8; __i++) for (int __j = 0; __j < 8; __j++) acc[__i][__j] = _mm256_set1_ps(0);
    for (int k = 0; k < K; k = k + 16)     {
        for (int r = 0; r < 8; r = r + 1)         for (int c = 0; c < 16; c = c + 1)         sA[r][c] = A[(bm + r) * K + k + c];
        for (int r = 0; r < 16; r = r + 1)         for (int c = 0; c < 64; c = c + 1)         sB[r][c] = B[(k + r) * N + bn + c];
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
    for (int __mi = 0; __mi < 8; __mi++) for (int __ni = 0; __ni < 8; __ni++)
        _mm256_storeu_ps((C + bm * N + bn) + __mi*(N) + __ni*8, acc[__mi][__ni]);
    }
}

