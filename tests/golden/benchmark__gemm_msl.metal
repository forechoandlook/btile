#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
using namespace metal;

kernel void gemm(
    device half *A [[buffer(0)]],
    device half *B [[buffer(1)]],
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
#line 17 "benchmark/gemm_msl.btile"
    int bm = (int)_btile_tgid.y * 64;
#line 18 "benchmark/gemm_msl.btile"
    int bn = (int)_btile_tgid.x * 64;
#line 19 "benchmark/gemm_msl.btile"
    int sg = (int)_btile_sgid;
#line 20 "benchmark/gemm_msl.btile"
    int tx = (int)_btile_tid.x;
#line 22 "benchmark/gemm_msl.btile"
    threadgroup char smem[16384];
#line 23 "benchmark/gemm_msl.btile"
    threadgroup half (*sA)[32] = (threadgroup half (*)[32])((threadgroup char*)smem + 0);
#line 24 "benchmark/gemm_msl.btile"
    threadgroup half (*sB)[64] = (threadgroup half (*)[64])((threadgroup char*)smem + 8192);
#line 28 "benchmark/gemm_msl.btile"
    threadgroup half (*wA)[32] = (threadgroup half (*)[32])((threadgroup char*)smem + ((sg * 512)));
#line 29 "benchmark/gemm_msl.btile"
    simdgroup_float8x8 acc[1][8];
    for (int __i = 0; __i < 1; __i++) for (int __j = 0; __j < 8; __j++) acc[__i][__j] = simdgroup_float8x8(0);
#line 31 "benchmark/gemm_msl.btile"
    for (int k = 0; k < K; k = k + 32)     {
#line 33 "benchmark/gemm_msl.btile"
        for (int e = tx; e < 2048; e = e + 256)         {
#line 34 "benchmark/gemm_msl.btile"
            int r = e / 32, c = e % 32;
#line 35 "benchmark/gemm_msl.btile"
            sA[r][c] = A[(bm + r) * K + k + c];
        }
#line 37 "benchmark/gemm_msl.btile"
        for (int e = tx; e < 2048; e = e + 256)         {
#line 38 "benchmark/gemm_msl.btile"
            int r = e / 64, c = e % 64;
#line 39 "benchmark/gemm_msl.btile"
            sB[r][c] = B[(k + r) * N + bn + c];
        }
#line 41 "benchmark/gemm_msl.btile"
        threadgroup_barrier(mem_flags::mem_threadgroup);
#line 42 "benchmark/gemm_msl.btile"
        {
            simdgroup_half8x8 _mma_a;
            simdgroup_half8x8 _mma_b;
            for (int __ki = 0; __ki < 4; __ki++) for (int __mi = 0; __mi < 1; __mi++) {
                simdgroup_load(_mma_a, &wA[__mi*8][__ki*8], 32);
                for (int __ni = 0; __ni < 8; __ni++) {
                    simdgroup_load(_mma_b, &sB[__ki*8][__ni*8], 64, ulong2(0), true);
                    simdgroup_multiply_accumulate(acc[__mi][__ni], _mma_a, _mma_b, acc[__mi][__ni]);
                }
            }
        }
#line 43 "benchmark/gemm_msl.btile"
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#line 47 "benchmark/gemm_msl.btile"
    for (int __mi = 0; __mi < 1; __mi++) for (int __ni = 0; __ni < 8; __ni++)
        simdgroup_store(acc[__mi][__ni], (C + (bm + sg * 8) * N + bn) + __mi*8*(N) + __ni*8, (N));
}

