#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
typedef float    v16f32 __attribute__((ext_vector_type(16)));
typedef _Float16 v4f16  __attribute__((ext_vector_type(4)));
typedef __bf16   v4bf16 __attribute__((ext_vector_type(4)));

__global__ void gemm(
    _Float16 *A,
    _Float16 *B,
    float *C,
    int M,
    int N,
    int K,
    int lda,
    int ldb,
    int ldc
)
{
#line 13 "examples/gemm_hip.btile"
    int bm = (int)blockIdx.y * 64;
#line 14 "examples/gemm_hip.btile"
    int bn = (int)blockIdx.x * 64;
#line 15 "examples/gemm_hip.btile"
    int tx = (int)threadIdx.x;
#line 17 "examples/gemm_hip.btile"
    __shared__ __attribute__((aligned(16))) char smem[16384];
#line 18 "examples/gemm_hip.btile"
    _Float16 (*sA)[32] = (_Float16 (*)[32])(smem + 0);
#line 19 "examples/gemm_hip.btile"
    _Float16 (*sB)[64] = (_Float16 (*)[64])(smem + 8192);
#line 21 "examples/gemm_hip.btile"
    v16f32 acc[2][2];
    { float __iv=(float)(0); for(int __mi=0;__mi<2;__mi++) for(int __ni=0;__ni<2;__ni++) for(int __r=0;__r<16;__r++) acc[__mi][__ni][__r]=__iv; }
#line 23 "examples/gemm_hip.btile"
    for (int k = 0; k < K; k = k + 32)     {
#line 25 "examples/gemm_hip.btile"
        for (int e = tx; e < 2048; e = e + 256)         {
#line 26 "examples/gemm_hip.btile"
            int r = e / 32, c = e % 32;
#line 27 "examples/gemm_hip.btile"
            sA[r][c] = A[(bm + r) * lda + (k + c)];
        }
#line 30 "examples/gemm_hip.btile"
        for (int e = tx; e < 2048; e = e + 256)         {
#line 31 "examples/gemm_hip.btile"
            int r = e / 64, c = e % 64;
#line 32 "examples/gemm_hip.btile"
            sB[r][c] = B[(k + r) * ldb + (bn + c)];
        }
#line 34 "examples/gemm_hip.btile"
        __syncthreads();
#line 35 "examples/gemm_hip.btile"
        {
            int _l = (int)(threadIdx.x % 64);
            int _lg = _l / 32, _ll = _l % 32;
            for(int __mi=0;__mi<2;__mi++) for(int __ki=0;__ki<4;__ki++) {
                v4f16 _af = {(_Float16)sA[__mi*32+_ll][__ki*8+_lg*4],(_Float16)sA[__mi*32+_ll][__ki*8+_lg*4+1],(_Float16)sA[__mi*32+_ll][__ki*8+_lg*4+2],(_Float16)sA[__mi*32+_ll][__ki*8+_lg*4+3]};
                for(int __ni=0;__ni<2;__ni++) {
                    v4f16 _bf = {(_Float16)sB[__ki*8+_lg*4][__ni*32+_ll],(_Float16)sB[__ki*8+_lg*4+1][__ni*32+_ll],(_Float16)sB[__ki*8+_lg*4+2][__ni*32+_ll],(_Float16)sB[__ki*8+_lg*4+3][__ni*32+_ll]};
                    acc[__mi][__ni] = __builtin_amdgcn_mfma_f32_32x32x8f16(_af, _bf, acc[__mi][__ni], 0, 0, 0);
                }
            }
        }
#line 36 "examples/gemm_hip.btile"
        __syncthreads();
    }
#line 39 "examples/gemm_hip.btile"
    {
        int _l = (int)(threadIdx.x % 64);
        int _row_off = _l % 32, _col_off = (_l / 32) * 16;
        auto *_base = (C + bm * ldc + bn);
        int _stride = (int)(ldc);
        for(int __mi=0;__mi<2;__mi++) for(int __ni=0;__ni<2;__ni++) {
            int _r = __mi*32 + _row_off;
            int _c = __ni*32 + _col_off;
            for(int __r=0;__r<16;__r++) _base[_r*_stride+_c+__r] = (float)acc[__mi][__ni][__r];
        }
    }
}

