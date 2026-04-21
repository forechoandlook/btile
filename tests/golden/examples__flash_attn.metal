#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
using namespace metal;

kernel void flash_attn(
    device half *Q [[buffer(0)]],
    device half *K_T [[buffer(1)]],
    device half *V [[buffer(2)]],
    device half *Out [[buffer(3)]],
    constant int &seq_len [[buffer(4)]],
    constant int &d [[buffer(5)]],
    constant float &scale [[buffer(6)]],
    uint3 _btile_tgid [[threadgroup_position_in_grid]],
    uint3 _btile_tid  [[thread_position_in_threadgroup]],
    uint  _btile_sgid [[simdgroup_index_in_threadgroup]],
    uint  _btile_lane [[thread_index_in_simdgroup]]
)
{
#line 36 "examples/flash_attn.btile"
    int bq = (int)_btile_tgid.x * 8;
#line 37 "examples/flash_attn.btile"
    int tx = (int)_btile_tid.x;
#line 39 "examples/flash_attn.btile"
    threadgroup half sQ[8][64];
#line 40 "examples/flash_attn.btile"
    threadgroup half sK[64][64];
#line 41 "examples/flash_attn.btile"
    threadgroup half sV[64][64];
#line 44 "examples/flash_attn.btile"
    threadgroup float s_tg[8][64];
#line 45 "examples/flash_attn.btile"
    threadgroup float o_tg[8][64];
#line 46 "examples/flash_attn.btile"
    threadgroup half p_tg[8][64];
#line 48 "examples/flash_attn.btile"
    simdgroup_float8x8 o[1][8];
    for (int __i = 0; __i < 1; __i++) for (int __j = 0; __j < 8; __j++) o[__i][__j] = simdgroup_float8x8(0);
#line 51 "examples/flash_attn.btile"
    float m[8];
#line 52 "examples/flash_attn.btile"
    float l[8];
#line 53 "examples/flash_attn.btile"
    for (int i = 0; i < 8; i = i + 1)     {
#line 53 "examples/flash_attn.btile"
        m[i] = -1e+38f;
#line 53 "examples/flash_attn.btile"
        l[i] = 0.0f;
    }
#line 56 "examples/flash_attn.btile"
    for (int e = tx; e < 512; e = e + 32)     sQ[e / 64][e % 64] = Q[(bq + e / 64) * d + e % 64];
#line 58 "examples/flash_attn.btile"
    threadgroup_barrier(mem_flags::mem_threadgroup);
#line 60 "examples/flash_attn.btile"
    for (int n = 0; n < seq_len; n = n + 64)     {
#line 63 "examples/flash_attn.btile"
        for (int e = tx; e < 4096; e = e + 32)         sK[e / 64][e % 64] = K_T[(e / 64) * seq_len + n + e % 64];
#line 65 "examples/flash_attn.btile"
        for (int e = tx; e < 4096; e = e + 32)         sV[e / 64][e % 64] = V[(n + e / 64) * d + e % 64];
#line 67 "examples/flash_attn.btile"
        threadgroup_barrier(mem_flags::mem_threadgroup);
#line 70 "examples/flash_attn.btile"
        simdgroup_float8x8 s[1][8];
        for (int __i = 0; __i < 1; __i++) for (int __j = 0; __j < 8; __j++) s[__i][__j] = simdgroup_float8x8(0);
#line 71 "examples/flash_attn.btile"
        {
            simdgroup_half8x8 _mma_a;
            simdgroup_half8x8 _mma_b;
            for (int __ki = 0; __ki < 8; __ki++) for (int __mi = 0; __mi < 1; __mi++) {
                simdgroup_load(_mma_a, &sQ[__mi*8][__ki*8], 64);
                for (int __ni = 0; __ni < 8; __ni++) {
                    simdgroup_load(_mma_b, &sK[__ki*8][__ni*8], 64, ulong2(0), true);
                    simdgroup_multiply_accumulate(s[__mi][__ni], _mma_a, _mma_b, s[__mi][__ni]);
                }
            }
        }
#line 72 "examples/flash_attn.btile"
        simdgroup_barrier(mem_flags::mem_threadgroup);
#line 75 "examples/flash_attn.btile"
        for (int __mi = 0; __mi < 1; __mi++) for (int __ni = 0; __ni < 8; __ni++)
            simdgroup_store(s[__mi][__ni], (&s_tg[0][0]) + __mi*8*(64) + __ni*8, (64));
#line 76 "examples/flash_attn.btile"
        simdgroup_barrier(mem_flags::mem_threadgroup);
#line 80 "examples/flash_attn.btile"
        float m_new[8];
#line 81 "examples/flash_attn.btile"
        for (int r = 0; r < 8; r = r + 1)         {
#line 82 "examples/flash_attn.btile"
            float lmax = m[r];
#line 83 "examples/flash_attn.btile"
            for (int c = tx; c < 64; c = c + 32)             lmax = max(lmax, scale * s_tg[r][c]);
#line 85 "examples/flash_attn.btile"
            m_new[r] = simd_max(lmax);
        }
#line 90 "examples/flash_attn.btile"
        for (int __mi = 0; __mi < 1; __mi++) for (int __ni = 0; __ni < 8; __ni++)
            simdgroup_store(o[__mi][__ni], (&o_tg[0][0]) + __mi*8*(64) + __ni*8, (64));
#line 91 "examples/flash_attn.btile"
        simdgroup_barrier(mem_flags::mem_threadgroup);
#line 92 "examples/flash_attn.btile"
        for (int r = 0; r < 8; r = r + 1)         {
#line 93 "examples/flash_attn.btile"
            float alpha = exp(m[r] - m_new[r]);
#line 94 "examples/flash_attn.btile"
            for (int c = tx; c < 64; c = c + 32)             o_tg[r][c] = o_tg[r][c] * alpha;
        }
#line 97 "examples/flash_attn.btile"
        simdgroup_barrier(mem_flags::mem_threadgroup);
#line 98 "examples/flash_attn.btile"
        for (int __mi = 0; __mi < 1; __mi++) for (int __ni = 0; __ni < 8; __ni++)
            simdgroup_load(o[__mi][__ni], (&o_tg[0][0]) + __mi*8*(64) + __ni*8, (64));
#line 101 "examples/flash_attn.btile"
        for (int r = 0; r < 8; r = r + 1)         for (int c = tx; c < 64; c = c + 32)         p_tg[r][c] = half(exp(scale * s_tg[r][c] - m_new[r]));
#line 106 "examples/flash_attn.btile"
        for (int r = 0; r < 8; r = r + 1)         {
#line 107 "examples/flash_attn.btile"
            float lsum = 0.0f;
#line 108 "examples/flash_attn.btile"
            for (int c = tx; c < 64; c = c + 32)             lsum = lsum + float(p_tg[r][c]);
#line 110 "examples/flash_attn.btile"
            l[r] = exp(m[r] - m_new[r]) * l[r] + simd_sum(lsum);
#line 111 "examples/flash_attn.btile"
            m[r] = m_new[r];
        }
#line 115 "examples/flash_attn.btile"
        simdgroup_barrier(mem_flags::mem_threadgroup);
#line 116 "examples/flash_attn.btile"
        {
            simdgroup_half8x8 _mma_a;
            simdgroup_half8x8 _mma_b;
            for (int __ki = 0; __ki < 8; __ki++) for (int __mi = 0; __mi < 1; __mi++) {
                simdgroup_load(_mma_a, &p_tg[__mi*8][__ki*8], 64);
                for (int __ni = 0; __ni < 8; __ni++) {
                    simdgroup_load(_mma_b, &sV[__ki*8][__ni*8], 64, ulong2(0), true);
                    simdgroup_multiply_accumulate(o[__mi][__ni], _mma_a, _mma_b, o[__mi][__ni]);
                }
            }
        }
#line 117 "examples/flash_attn.btile"
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#line 121 "examples/flash_attn.btile"
    for (int __mi = 0; __mi < 1; __mi++) for (int __ni = 0; __ni < 8; __ni++)
        simdgroup_store(o[__mi][__ni], (&o_tg[0][0]) + __mi*8*(64) + __ni*8, (64));
#line 122 "examples/flash_attn.btile"
    simdgroup_barrier(mem_flags::mem_threadgroup);
#line 123 "examples/flash_attn.btile"
    for (int e = tx; e < 512; e = e + 32)     {
#line 124 "examples/flash_attn.btile"
        int r = e / 64;
#line 125 "examples/flash_attn.btile"
        int c = e % 64;
#line 126 "examples/flash_attn.btile"
        Out[(bq + r) * d + c] = half(o_tg[r][c] / l[r]);
    }
}

