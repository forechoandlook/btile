#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
using namespace metal;

kernel void w4a16_gemm(
    device half *A [[buffer(0)]],
    device uchar *W_packed [[buffer(1)]],
    device half *W_scales [[buffer(2)]],
    device half *W_zeros [[buffer(3)]],
    device float *C [[buffer(4)]],
    constant int &M [[buffer(5)]],
    constant int &N [[buffer(6)]],
    constant int &K [[buffer(7)]],
    uint3 _btile_tgid [[threadgroup_position_in_grid]],
    uint3 _btile_tid  [[thread_position_in_threadgroup]],
    uint  _btile_sgid [[simdgroup_index_in_threadgroup]],
    uint  _btile_lane [[thread_index_in_simdgroup]]
)
{
    int bm = (int)_btile_tgid.y * 8;
    int bn = (int)_btile_tgid.x * 8;
    int tx = (int)_btile_tid.x;
    threadgroup half sA[8][16];
    threadgroup uchar sW_packed[16][4];
    threadgroup half sW[16][8];
    simdgroup_float8x8 acc[1][1];
    for (int __i = 0; __i < 1; __i++) for (int __j = 0; __j < 1; __j++) acc[__i][__j] = simdgroup_float8x8(0);
    half wscale = W_scales[bn / 8];
    half wzero = W_zeros[bn / 8];
    for (int k = 0; k < K; k = k + 16)     {
        for (int e = tx; e < 128; e = e + 32)         sA[e / 16][e % 16] = A[(bm + e / 16) * K + k + e % 16];
        for (int e = tx; e < 64; e = e + 32)         sW_packed[e / 4][e % 4] = W_packed[(k + e / 4) * (N / 2) + bn / 2 + e % 4];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int e = tx; e < 64; e = e + 32)         {
            int row = e / 4;
            int col = e % 4;
            uchar pk = sW_packed[row][col];
            sW[row][col * 2] = wscale * half(pk & 15) - wzero;
            sW[row][col * 2 + 1] = wscale * half((pk >> 4) & 15) - wzero;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            simdgroup_half8x8 _mma_a;
            simdgroup_half8x8 _mma_b;
            for (int __mi = 0; __mi < 1; __mi++) for (int __ni = 0; __ni < 1; __ni++) for (int __ki = 0; __ki < 2; __ki++) {
                simdgroup_load(_mma_a, &sA[__mi*8][__ki*8], 16);
                simdgroup_load(_mma_b, &sW[__ki*8][__ni*8], 8);
                simdgroup_multiply_accumulate(acc[__mi][__ni], _mma_a, _mma_b, acc[__mi][__ni]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int __mi = 0; __mi < 1; __mi++) for (int __ni = 0; __ni < 1; __ni++)
        simdgroup_store(acc[__mi][__ni], (C + bm * N + bn) + __mi*8*(N) + __ni*8, (N));
}

