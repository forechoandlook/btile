#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
using namespace metal;

kernel void gemm(
    device float *Ap [[buffer(0)]],
    device float *B [[buffer(1)]],
    device float *C [[buffer(2)]],
    constant int &M [[buffer(3)]],
    constant int &N [[buffer(4)]],
    constant int &K [[buffer(5)]],
    uint3 _btile_tgid [[threadgroup_position_in_grid]],
    uint3 _btile_tid  [[thread_position_in_threadgroup]],
    uint  _btile_sgid [[simdgroup_index_in_threadgroup]],
    uint  _btile_lane [[thread_index_in_simdgroup]]
)
{
#line 17 "examples/gemm_arm_packed.btile"
    int bm = (int)_btile_tgid.y * 8;
#line 18 "examples/gemm_arm_packed.btile"
    int bn = (int)_btile_tgid.x * 64;
#line 20 "examples/gemm_arm_packed.btile"
    threadgroup float sA[8][16];
#line 21 "examples/gemm_arm_packed.btile"
    threadgroup float sB[16][64];
#line 22 "examples/gemm_arm_packed.btile"
    simdgroup_float8x8 acc[1][8];
    for (int __i = 0; __i < 1; __i++) for (int __j = 0; __j < 8; __j++) acc[__i][__j] = simdgroup_float8x8(0);
#line 25 "examples/gemm_arm_packed.btile"
    for (int k = 0; k < K; k = k + 16)     {
#line 27 "examples/gemm_arm_packed.btile"
        for (int kc = 0; kc < 16; kc = kc + 1)         for (int mr = 0; mr < 8; mr = mr + 1)         sA[mr][kc] = Ap[bm * K + (k + kc) * 8 + mr];
#line 31 "examples/gemm_arm_packed.btile"
        for (int r = 0; r < 16; r = r + 1)         for (int c = 0; c < 64; c = c + 1)         sB[r][c] = B[(k + r) * N + bn + c];
#line 35 "examples/gemm_arm_packed.btile"
        {
            simdgroup_float8x8 _mma_a;
            simdgroup_float8x8 _mma_b;
            for (int __ki = 0; __ki < 2; __ki++) for (int __mi = 0; __mi < 1; __mi++) {
                simdgroup_load(_mma_a, &sA[__mi*8][__ki*8], 16);
                for (int __ni = 0; __ni < 8; __ni++) {
                    simdgroup_load(_mma_b, &sB[__ki*8][__ni*8], 64, ulong2(0), true);
                    simdgroup_multiply_accumulate(acc[__mi][__ni], _mma_a, _mma_b, acc[__mi][__ni]);
                }
            }
        }
    }
#line 38 "examples/gemm_arm_packed.btile"
    for (int __mi = 0; __mi < 1; __mi++) for (int __ni = 0; __ni < 8; __ni++)
        simdgroup_store(acc[__mi][__ni], (C + bm * N + bn) + __mi*8*(N) + __ni*8, (N));
}

