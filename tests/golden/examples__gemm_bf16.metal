#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
using namespace metal;

kernel void gemm_bf16(
    device bfloat *A [[buffer(0)]],
    device bfloat *B [[buffer(1)]],
    device bfloat *C [[buffer(2)]],
    constant int &M [[buffer(3)]],
    constant int &N [[buffer(4)]],
    constant int &K [[buffer(5)]],
    uint3 _btile_tgid [[threadgroup_position_in_grid]],
    uint3 _btile_tid  [[thread_position_in_threadgroup]],
    uint  _btile_sgid [[simdgroup_index_in_threadgroup]],
    uint  _btile_lane [[thread_index_in_simdgroup]]
)
{
#line 3 "examples/gemm_bf16.btile"
    int bm = (int)_btile_tgid.y * 8;
#line 4 "examples/gemm_bf16.btile"
    int bn = (int)_btile_tgid.x * 8;
#line 5 "examples/gemm_bf16.btile"
    int tx = (int)_btile_tid.x;
#line 6 "examples/gemm_bf16.btile"
    threadgroup bfloat sA[8][8];
#line 7 "examples/gemm_bf16.btile"
    threadgroup bfloat sB[8][8];
#line 8 "examples/gemm_bf16.btile"
    simdgroup_bfloat8x8 acc[1][1];
    for (int __i = 0; __i < 1; __i++) for (int __j = 0; __j < 1; __j++) acc[__i][__j] = simdgroup_bfloat8x8(0);
#line 9 "examples/gemm_bf16.btile"
    for (int k = 0; k < K; k = k + 8)     {
#line 10 "examples/gemm_bf16.btile"
        int r0 = tx / 8;
#line 11 "examples/gemm_bf16.btile"
        int c0 = tx % 8;
#line 12 "examples/gemm_bf16.btile"
        sA[r0][c0] = A[(bm + r0) * K + (k + c0)];
#line 13 "examples/gemm_bf16.btile"
        sA[r0 + 4][c0] = A[(bm + r0 + 4) * K + (k + c0)];
#line 14 "examples/gemm_bf16.btile"
        sB[r0][c0] = B[(k + r0) * N + (bn + c0)];
#line 15 "examples/gemm_bf16.btile"
        sB[r0 + 4][c0] = B[(k + r0 + 4) * N + (bn + c0)];
#line 16 "examples/gemm_bf16.btile"
        threadgroup_barrier(mem_flags::mem_threadgroup);
#line 17 "examples/gemm_bf16.btile"
        {
            simdgroup_bfloat8x8 _mma_a;
            simdgroup_bfloat8x8 _mma_b;
            for (int __ki = 0; __ki < 1; __ki++) for (int __mi = 0; __mi < 1; __mi++) {
                simdgroup_load(_mma_a, &sA[__mi*8][__ki*8], 8);
                for (int __ni = 0; __ni < 1; __ni++) {
                    simdgroup_load(_mma_b, &sB[__ki*8][__ni*8], 8, ulong2(0), true);
                    simdgroup_multiply_accumulate(acc[__mi][__ni], _mma_a, _mma_b, acc[__mi][__ni]);
                }
            }
        }
#line 18 "examples/gemm_bf16.btile"
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#line 20 "examples/gemm_bf16.btile"
    for (int __mi = 0; __mi < 1; __mi++) for (int __ni = 0; __ni < 1; __ni++)
        simdgroup_store(acc[__mi][__ni], (C + bm * N + bn) + __mi*8*(N) + __ni*8, (N));
}

