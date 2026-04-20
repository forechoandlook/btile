#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
using namespace metal;

kernel void gemm_big(
    device float *A [[buffer(0)]],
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
    int bm = (int)_btile_tgid.y * 64;
    int bn = (int)_btile_tgid.x * 64;
    int tx = (int)_btile_tid.x;
    threadgroup float sA[64][16];
    threadgroup float sB[16][64];
    simdgroup_float8x8 acc[8][8];
    for (int __i = 0; __i < 8; __i++) for (int __j = 0; __j < 8; __j++) acc[__i][__j] = simdgroup_float8x8(0);
    for (int k = 0; k < K; k = k + 16)     {
        for (int c = 0; c < 16; c = c + 1)         {
            sA[tx][c] = A[(bm + tx) * K + (k + c)];
            sA[tx + 32][c] = A[(bm + tx + 32) * K + (k + c)];
        }
        for (int r = 0; r < 16; r = r + 1)         {
            sB[r][tx * 2] = B[(k + r) * N + (bn + tx * 2)];
            sB[r][tx * 2 + 1] = B[(k + r) * N + (bn + tx * 2 + 1)];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            simdgroup_float8x8 _mma_a;
            simdgroup_float8x8 _mma_b;
            for (int __mi = 0; __mi < 8; __mi++) for (int __ni = 0; __ni < 8; __ni++) for (int __ki = 0; __ki < 2; __ki++) {
                simdgroup_load(_mma_a, &sA[__mi*8][__ki*8], 16);
                simdgroup_load(_mma_b, &sB[__ki*8][__ni*8], 64);
                simdgroup_multiply_accumulate(acc[__mi][__ni], _mma_a, _mma_b, acc[__mi][__ni]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int __mi = 0; __mi < 8; __mi++) for (int __ni = 0; __ni < 8; __ni++)
        simdgroup_store(acc[__mi][__ni], (C + bm * N + bn) + __mi*8*(N) + __ni*8, (N));
}

