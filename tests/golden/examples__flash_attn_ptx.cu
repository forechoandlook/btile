#include <cuda_fp16.h>
#include <cuda_bf16.h>

__global__ void flash_attn_ptx(
    half *Q,
    half *K_T,
    half *V,
    half *Out,
    int seq_len,
    int d,
    float scale
)
{
#line 20 "examples/flash_attn_ptx.btile"
    int bq = (int)blockIdx.x * 16;
#line 21 "examples/flash_attn_ptx.btile"
    int tx = (int)threadIdx.x;
#line 23 "examples/flash_attn_ptx.btile"
    /* BTILE_SMEM_BYTES=28672 BTILE_SMEM_DYNAMIC=0 */
__shared__ alignas(16) char smem[28672];
#line 24 "examples/flash_attn_ptx.btile"
    half (*sQ)[64] = (half (*)[64])(smem + 0);
#line 25 "examples/flash_attn_ptx.btile"
    half (*sK)[64] = (half (*)[64])(smem + 2048);
#line 26 "examples/flash_attn_ptx.btile"
    half (*sV)[64] = (half (*)[64])(smem + 10240);
#line 27 "examples/flash_attn_ptx.btile"
    float (*s_tg)[64] = (float (*)[64])(smem + 18432);
#line 28 "examples/flash_attn_ptx.btile"
    float (*o_tg)[64] = (float (*)[64])(smem + 22528);
#line 29 "examples/flash_attn_ptx.btile"
    half (*p_tg)[64] = (half (*)[64])(smem + 26624);
#line 31 "examples/flash_attn_ptx.btile"
    float o[1][4][2][4];
    for(int __i=0;__i<1;__i++) for(int __j=0;__j<4;__j++) for(int __h=0;__h<2;__h++) for(int __r=0;__r<4;__r++) o[__i][__j][__h][__r]=(float)0;
#line 33 "examples/flash_attn_ptx.btile"
    float m[16];
#line 34 "examples/flash_attn_ptx.btile"
    float l[16];
#line 35 "examples/flash_attn_ptx.btile"
    for (int i = 0; i < 16; i = i + 1)     {
#line 35 "examples/flash_attn_ptx.btile"
        m[i] = -1e+38f;
#line 35 "examples/flash_attn_ptx.btile"
        l[i] = 0.0f;
    }
#line 38 "examples/flash_attn_ptx.btile"
    for (int e = tx; e < 1024; e = e + 32)     sQ[e / 64][e % 64] = Q[(bq + e / 64) * d + e % 64];
#line 40 "examples/flash_attn_ptx.btile"
    __syncthreads();
#line 42 "examples/flash_attn_ptx.btile"
    for (int n = 0; n < seq_len; n = n + 64)     {
#line 44 "examples/flash_attn_ptx.btile"
        for (int e = tx; e < 4096; e = e + 32)         sK[e / 64][e % 64] = K_T[(e / 64) * seq_len + n + e % 64];
#line 46 "examples/flash_attn_ptx.btile"
        for (int e = tx; e < 4096; e = e + 32)         sV[e / 64][e % 64] = V[(n + e / 64) * d + e % 64];
#line 48 "examples/flash_attn_ptx.btile"
        __syncthreads();
#line 51 "examples/flash_attn_ptx.btile"
        float s[1][4][2][4];
        for(int __i=0;__i<1;__i++) for(int __j=0;__j<4;__j++) for(int __h=0;__h<2;__h++) for(int __r=0;__r<4;__r++) s[__i][__j][__h][__r]=(float)0;
#line 52 "examples/flash_attn_ptx.btile"
        {
            int _lane = (int)(threadIdx.x % 32);
            unsigned int _a[4], _b[4];
            (void)_lane;
            for(int __mi=0;__mi<1;__mi++) for(int __ki=0;__ki<4;__ki++) {
                {
                    unsigned _sa;
                    int _ar = __mi*16 + _lane%8 + ((_lane/8)%2)*8;
                    const half *_aptr = &sQ[_ar][((__ki*16 + (_lane/16)*8))];
                    asm("{ .reg .u64 t; cvta.to.shared.u64 t,%1; cvt.u32.u64 %0,t; }" : "=r"(_sa) : "l"(_aptr));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                        : "=r"(_a[0]),"=r"(_a[1]),"=r"(_a[2]),"=r"(_a[3]) : "r"(_sa));
                }
                for(int __ni=0;__ni<4;__ni++) {
                    {
                        unsigned _sb;
                        int _br = __ki*16 + _lane%8 + ((_lane/8)%2)*8;
                        const half *_bptr = &sK[_br][((__ni*16 + (_lane/16)*8))];
                        asm("{ .reg .u64 t; cvta.to.shared.u64 t,%1; cvt.u32.u64 %0,t; }" : "=r"(_sb) : "l"(_bptr));
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3},[%4];"
                            : "=r"(_b[0]),"=r"(_b[1]),"=r"(_b[2]),"=r"(_b[3]) : "r"(_sb));
                    }
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                        : "+f"(s[__mi][__ni][0][0]),"+f"(s[__mi][__ni][0][1]),"+f"(s[__mi][__ni][0][2]),"+f"(s[__mi][__ni][0][3])
                        : "r"(_a[0]),"r"(_a[1]),"r"(_a[2]),"r"(_a[3]),"r"(_b[0]),"r"(_b[1]));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                        : "+f"(s[__mi][__ni][1][0]),"+f"(s[__mi][__ni][1][1]),"+f"(s[__mi][__ni][1][2]),"+f"(s[__mi][__ni][1][3])
                        : "r"(_a[0]),"r"(_a[1]),"r"(_a[2]),"r"(_a[3]),"r"(_b[2]),"r"(_b[3]));
                }
            }
        }
#line 53 "examples/flash_attn_ptx.btile"
        __syncwarp();
#line 55 "examples/flash_attn_ptx.btile"
        {
            int _t = (int)(threadIdx.x % 32);
            int _dr = _t / 4, _dc = (_t % 4) * 2;
            auto *_base = (&s_tg[0][0]);
            int _stride = (int)(64);
            for(int __mi=0;__mi<1;__mi++) for(int __ni=0;__ni<4;__ni++) for(int __nh=0;__nh<2;__nh++) {
                int _r = __mi*16 + _dr;
                int _c = __ni*16 + __nh*8 + _dc;
                *(float2*)(&_base[ _r      * _stride + _c]) = make_float2(s[__mi][__ni][__nh][0], s[__mi][__ni][__nh][1]);
                *(float2*)(&_base[(_r + 8) * _stride + _c]) = make_float2(s[__mi][__ni][__nh][2], s[__mi][__ni][__nh][3]);
            }
        }
#line 56 "examples/flash_attn_ptx.btile"
        __syncwarp();
#line 59 "examples/flash_attn_ptx.btile"
        for (int r = 0; r < 16; r = r + 1)         for (int c = tx; c < 64; c = c + 32)         s_tg[r][c] = s_tg[r][c] * scale;
#line 64 "examples/flash_attn_ptx.btile"
        float s_max[16];
#line 65 "examples/flash_attn_ptx.btile"
        {
            for (int __r = 0; __r < 16; __r++) {
                float __v = (-3.402823466e+38f);
                for (int __c = threadIdx.x % 32; __c < 64; __c += 32) __v = fmaxf(__v, (float)s_tg[__r][__c]);
                __v = fmaxf(__v, __shfl_xor_sync(0xffffffffu, __v, 16));
                __v = fmaxf(__v, __shfl_xor_sync(0xffffffffu, __v, 8));
                __v = fmaxf(__v, __shfl_xor_sync(0xffffffffu, __v, 4));
                __v = fmaxf(__v, __shfl_xor_sync(0xffffffffu, __v, 2));
                __v = fmaxf(__v, __shfl_xor_sync(0xffffffffu, __v, 1));
                s_max[__r] = __v;
            }
        }
#line 66 "examples/flash_attn_ptx.btile"
        float m_new[16];
#line 67 "examples/flash_attn_ptx.btile"
        for (int r = 0; r < 16; r = r + 1)         m_new[r] = max(m[r], s_max[r]);
#line 71 "examples/flash_attn_ptx.btile"
        {
            int _t = (int)(threadIdx.x % 32);
            int _dr = _t / 4, _dc = (_t % 4) * 2;
            auto *_base = (&o_tg[0][0]);
            int _stride = (int)(64);
            for(int __mi=0;__mi<1;__mi++) for(int __ni=0;__ni<4;__ni++) for(int __nh=0;__nh<2;__nh++) {
                int _r = __mi*16 + _dr;
                int _c = __ni*16 + __nh*8 + _dc;
                *(float2*)(&_base[ _r      * _stride + _c]) = make_float2(o[__mi][__ni][__nh][0], o[__mi][__ni][__nh][1]);
                *(float2*)(&_base[(_r + 8) * _stride + _c]) = make_float2(o[__mi][__ni][__nh][2], o[__mi][__ni][__nh][3]);
            }
        }
#line 72 "examples/flash_attn_ptx.btile"
        __syncwarp();
#line 73 "examples/flash_attn_ptx.btile"
        for (int r = 0; r < 16; r = r + 1)         {
#line 74 "examples/flash_attn_ptx.btile"
            float alpha = exp(m[r] - m_new[r]);
#line 75 "examples/flash_attn_ptx.btile"
            for (int c = tx; c < 64; c = c + 32)             o_tg[r][c] = o_tg[r][c] * alpha;
        }
#line 78 "examples/flash_attn_ptx.btile"
        __syncwarp();
#line 79 "examples/flash_attn_ptx.btile"
        {
            int _t = (int)(threadIdx.x % 32);
            int _dr = _t / 4, _dc = (_t % 4) * 2;
            const auto *_base = (&o_tg[0][0]);
            int _stride = (int)(64);
            for(int __mi=0;__mi<1;__mi++) for(int __ni=0;__ni<4;__ni++) for(int __nh=0;__nh<2;__nh++) {
                int _r = __mi*16 + _dr;
                int _c = __ni*16 + __nh*8 + _dc;
                float2 _v0 = *(const float2*)(&_base[ _r      * _stride + _c]);
                float2 _v1 = *(const float2*)(&_base[(_r + 8) * _stride + _c]);
                o[__mi][__ni][__nh][0] = _v0.x;
                o[__mi][__ni][__nh][1] = _v0.y;
                o[__mi][__ni][__nh][2] = _v1.x;
                o[__mi][__ni][__nh][3] = _v1.y;
            }
        }
#line 82 "examples/flash_attn_ptx.btile"
        for (int r = 0; r < 16; r = r + 1)         for (int c = tx; c < 64; c = c + 32)         p_tg[r][c] = half(exp(s_tg[r][c] - m_new[r]));
#line 87 "examples/flash_attn_ptx.btile"
        float p_sum[16];
#line 88 "examples/flash_attn_ptx.btile"
        {
            for (int __r = 0; __r < 16; __r++) {
                float __v = 0.0f;
                for (int __c = threadIdx.x % 32; __c < 64; __c += 32) __v += (float)p_tg[__r][__c];
                __v += __shfl_xor_sync(0xffffffffu, __v, 16);
                __v += __shfl_xor_sync(0xffffffffu, __v, 8);
                __v += __shfl_xor_sync(0xffffffffu, __v, 4);
                __v += __shfl_xor_sync(0xffffffffu, __v, 2);
                __v += __shfl_xor_sync(0xffffffffu, __v, 1);
                p_sum[__r] = __v;
            }
        }
#line 89 "examples/flash_attn_ptx.btile"
        for (int r = 0; r < 16; r = r + 1)         {
#line 90 "examples/flash_attn_ptx.btile"
            l[r] = exp(m[r] - m_new[r]) * l[r] + p_sum[r];
#line 91 "examples/flash_attn_ptx.btile"
            m[r] = m_new[r];
        }
#line 94 "examples/flash_attn_ptx.btile"
        __syncwarp();
#line 95 "examples/flash_attn_ptx.btile"
        {
            int _lane = (int)(threadIdx.x % 32);
            unsigned int _a[4], _b[4];
            (void)_lane;
            for(int __mi=0;__mi<1;__mi++) for(int __ki=0;__ki<4;__ki++) {
                {
                    unsigned _sa;
                    int _ar = __mi*16 + _lane%8 + ((_lane/8)%2)*8;
                    const half *_aptr = &p_tg[_ar][((__ki*16 + (_lane/16)*8))];
                    asm("{ .reg .u64 t; cvta.to.shared.u64 t,%1; cvt.u32.u64 %0,t; }" : "=r"(_sa) : "l"(_aptr));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                        : "=r"(_a[0]),"=r"(_a[1]),"=r"(_a[2]),"=r"(_a[3]) : "r"(_sa));
                }
                for(int __ni=0;__ni<4;__ni++) {
                    {
                        unsigned _sb;
                        int _br = __ki*16 + _lane%8 + ((_lane/8)%2)*8;
                        const half *_bptr = &sV[_br][((__ni*16 + (_lane/16)*8))];
                        asm("{ .reg .u64 t; cvta.to.shared.u64 t,%1; cvt.u32.u64 %0,t; }" : "=r"(_sb) : "l"(_bptr));
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3},[%4];"
                            : "=r"(_b[0]),"=r"(_b[1]),"=r"(_b[2]),"=r"(_b[3]) : "r"(_sb));
                    }
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                        : "+f"(o[__mi][__ni][0][0]),"+f"(o[__mi][__ni][0][1]),"+f"(o[__mi][__ni][0][2]),"+f"(o[__mi][__ni][0][3])
                        : "r"(_a[0]),"r"(_a[1]),"r"(_a[2]),"r"(_a[3]),"r"(_b[0]),"r"(_b[1]));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                        : "+f"(o[__mi][__ni][1][0]),"+f"(o[__mi][__ni][1][1]),"+f"(o[__mi][__ni][1][2]),"+f"(o[__mi][__ni][1][3])
                        : "r"(_a[0]),"r"(_a[1]),"r"(_a[2]),"r"(_a[3]),"r"(_b[2]),"r"(_b[3]));
                }
            }
        }
#line 96 "examples/flash_attn_ptx.btile"
        __syncthreads();
    }
#line 100 "examples/flash_attn_ptx.btile"
    {
        int _t = (int)(threadIdx.x % 32);
        int _dr = _t / 4, _dc = (_t % 4) * 2;
        auto *_base = (&o_tg[0][0]);
        int _stride = (int)(64);
        for(int __mi=0;__mi<1;__mi++) for(int __ni=0;__ni<4;__ni++) for(int __nh=0;__nh<2;__nh++) {
            int _r = __mi*16 + _dr;
            int _c = __ni*16 + __nh*8 + _dc;
            *(float2*)(&_base[ _r      * _stride + _c]) = make_float2(o[__mi][__ni][__nh][0], o[__mi][__ni][__nh][1]);
            *(float2*)(&_base[(_r + 8) * _stride + _c]) = make_float2(o[__mi][__ni][__nh][2], o[__mi][__ni][__nh][3]);
        }
    }
#line 101 "examples/flash_attn_ptx.btile"
    __syncwarp();
#line 102 "examples/flash_attn_ptx.btile"
    for (int e = tx; e < 1024; e = e + 32)     {
#line 103 "examples/flash_attn_ptx.btile"
        int r = e / 64;
#line 104 "examples/flash_attn_ptx.btile"
        int c = e % 64;
#line 105 "examples/flash_attn_ptx.btile"
        Out[(bq + r) * d + c] = half(o_tg[r][c] / l[r]);
    }
}

