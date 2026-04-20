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
    int bq = (int)_btile_tgid.x * 8;
    int tx = (int)_btile_tid.x;
    threadgroup half sQ[8][64];
    threadgroup half sK[64][64];
    threadgroup half sV[64][64];
    threadgroup float s_tg[8][64];
    threadgroup float o_tg[8][64];
    threadgroup half p_tg[8][64];
    simdgroup_float8x8 o[1][8];
    for (int __i = 0; __i < 1; __i++) for (int __j = 0; __j < 8; __j++) o[__i][__j] = simdgroup_float8x8(0);
    float m[8];
    float l[8];
    for (int i = 0; i < 8; i = i + 1)     {
        m[i] = -1e+38f;
        l[i] = 0.0f;
    }
    for (int e = tx; e < 512; e = e + 32)     sQ[e / 64][e % 64] = Q[(bq + e / 64) * d + e % 64];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int n = 0; n < seq_len; n = n + 64)     {
        for (int e = tx; e < 4096; e = e + 32)         sK[e / 64][e % 64] = K_T[(e / 64) * seq_len + n + e % 64];
        for (int e = tx; e < 4096; e = e + 32)         sV[e / 64][e % 64] = V[(n + e / 64) * d + e % 64];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 s[1][8];
        for (int __i = 0; __i < 1; __i++) for (int __j = 0; __j < 8; __j++) s[__i][__j] = simdgroup_float8x8(0);
        {
            simdgroup_half8x8 _mma_a;
            simdgroup_half8x8 _mma_b;
            for (int __mi = 0; __mi < 1; __mi++) for (int __ni = 0; __ni < 8; __ni++) for (int __ki = 0; __ki < 8; __ki++) {
                simdgroup_load(_mma_a, &sQ[__mi*8][__ki*8], 64);
                simdgroup_load(_mma_b, &sK[__ki*8][__ni*8], 64);
                simdgroup_multiply_accumulate(s[__mi][__ni], _mma_a, _mma_b, s[__mi][__ni]);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (int __mi = 0; __mi < 1; __mi++) for (int __ni = 0; __ni < 8; __ni++)
            simdgroup_store(s[__mi][__ni], (&s_tg[0][0]) + __mi*8*(64) + __ni*8, (64));
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float m_new[8];
        for (int r = 0; r < 8; r = r + 1)         {
            float lmax = m[r];
            for (int c = tx; c < 64; c = c + 32)             lmax = max(lmax, scale * s_tg[r][c]);
            m_new[r] = simd_max(lmax);
        }
        for (int __mi = 0; __mi < 1; __mi++) for (int __ni = 0; __ni < 8; __ni++)
            simdgroup_store(o[__mi][__ni], (&o_tg[0][0]) + __mi*8*(64) + __ni*8, (64));
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (int r = 0; r < 8; r = r + 1)         {
            float alpha = exp(m[r] - m_new[r]);
            for (int c = tx; c < 64; c = c + 32)             o_tg[r][c] = o_tg[r][c] * alpha;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (int __mi = 0; __mi < 1; __mi++) for (int __ni = 0; __ni < 8; __ni++)
            simdgroup_load(o[__mi][__ni], (&o_tg[0][0]) + __mi*8*(64) + __ni*8, (64));
        for (int r = 0; r < 8; r = r + 1)         for (int c = tx; c < 64; c = c + 32)         p_tg[r][c] = half(exp(scale * s_tg[r][c] - m_new[r]));
        for (int r = 0; r < 8; r = r + 1)         {
            float lsum = 0.0f;
            for (int c = tx; c < 64; c = c + 32)             lsum = lsum + float(p_tg[r][c]);
            l[r] = exp(m[r] - m_new[r]) * l[r] + simd_sum(lsum);
            m[r] = m_new[r];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        {
            simdgroup_half8x8 _mma_a;
            simdgroup_half8x8 _mma_b;
            for (int __mi = 0; __mi < 1; __mi++) for (int __ni = 0; __ni < 8; __ni++) for (int __ki = 0; __ki < 8; __ki++) {
                simdgroup_load(_mma_a, &p_tg[__mi*8][__ki*8], 64);
                simdgroup_load(_mma_b, &sV[__ki*8][__ni*8], 64);
                simdgroup_multiply_accumulate(o[__mi][__ni], _mma_a, _mma_b, o[__mi][__ni]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int __mi = 0; __mi < 1; __mi++) for (int __ni = 0; __ni < 8; __ni++)
        simdgroup_store(o[__mi][__ni], (&o_tg[0][0]) + __mi*8*(64) + __ni*8, (64));
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (int e = tx; e < 512; e = e + 32)     {
        int r = e / 64;
        int c = e % 64;
        Out[(bq + r) * d + c] = half(o_tg[r][c] / l[r]);
    }
}

