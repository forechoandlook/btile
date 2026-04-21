#include <cuda_fp16.h>
#include <cuda_bf16.h>

__global__ void gemm_pingpong(
    half *A,
    half *B,
    float *C,
    int M,
    int N,
    int K
)
{
#line 20 "examples/gemm_pingpong_ptx.btile"
    int bm = (int)blockIdx.y * 16;
#line 21 "examples/gemm_pingpong_ptx.btile"
    int bn = (int)blockIdx.x * 64;
#line 22 "examples/gemm_pingpong_ptx.btile"
    int tx = (int)threadIdx.x;
#line 24 "examples/gemm_pingpong_ptx.btile"
    /* BTILE_SMEM_BYTES=26624 BTILE_SMEM_DYNAMIC=0 */
__shared__ alignas(16) char smem[26624];
#line 25 "examples/gemm_pingpong_ptx.btile"
    half (*sA0)[64] = (half (*)[64])(smem + 0);
#line 26 "examples/gemm_pingpong_ptx.btile"
    half (*sB0)[64] = (half (*)[64])(smem + 2048);
#line 27 "examples/gemm_pingpong_ptx.btile"
    half (*sA1)[64] = (half (*)[64])(smem + 10240);
#line 28 "examples/gemm_pingpong_ptx.btile"
    half (*sB1)[64] = (half (*)[64])(smem + 18432);
#line 30 "examples/gemm_pingpong_ptx.btile"
    float acc[1][4][2][4];
    for(int __i=0;__i<1;__i++) for(int __j=0;__j<4;__j++) for(int __h=0;__h<2;__h++) for(int __r=0;__r<4;__r++) acc[__i][__j][__h][__r]=(float)0;
#line 33 "examples/gemm_pingpong_ptx.btile"
    for (int r = 0; r < 16; r = r + 1)     {
        unsigned _daddr;
        asm("{ .reg .u64 t; cvta.to.shared.u64 t,%1; cvt.u32.u64 %0,t; }" : "=r"(_daddr) : "l"((void*)(&sA0[r][0])));
        asm volatile("cp.async.ca.shared.global [%0],[%1],128;" :: "r"(_daddr), "l"((const void*)(A + (bm + r) * K + 0)));
    }
#line 35 "examples/gemm_pingpong_ptx.btile"
    for (int r = 0; r < 64; r = r + 1)     {
        unsigned _daddr;
        asm("{ .reg .u64 t; cvta.to.shared.u64 t,%1; cvt.u32.u64 %0,t; }" : "=r"(_daddr) : "l"((void*)(&sB0[r][0])));
        asm volatile("cp.async.ca.shared.global [%0],[%1],128;" :: "r"(_daddr), "l"((const void*)(B + r * N + bn)));
    }
#line 38 "examples/gemm_pingpong_ptx.btile"
    for (int k = 0; k < K; k = k + 64)     {
#line 41 "examples/gemm_pingpong_ptx.btile"
        asm volatile("cp.async.wait_all;" ::: "memory");
#line 42 "examples/gemm_pingpong_ptx.btile"
        __syncthreads();
#line 45 "examples/gemm_pingpong_ptx.btile"
        if (k + 64 < K)         {
#line 46 "examples/gemm_pingpong_ptx.btile"
            int kn = k + 64;
#line 47 "examples/gemm_pingpong_ptx.btile"
            if ((k / 64) % 2 == 0)             {
#line 49 "examples/gemm_pingpong_ptx.btile"
                for (int r = 0; r < 16; r = r + 1)                 {
                    unsigned _daddr;
                    asm("{ .reg .u64 t; cvta.to.shared.u64 t,%1; cvt.u32.u64 %0,t; }" : "=r"(_daddr) : "l"((void*)(&sA1[r][0])));
                    asm volatile("cp.async.ca.shared.global [%0],[%1],128;" :: "r"(_daddr), "l"((const void*)(A + (bm + r) * K + kn)));
                }
#line 51 "examples/gemm_pingpong_ptx.btile"
                for (int r = 0; r < 64; r = r + 1)                 {
                    unsigned _daddr;
                    asm("{ .reg .u64 t; cvta.to.shared.u64 t,%1; cvt.u32.u64 %0,t; }" : "=r"(_daddr) : "l"((void*)(&sB1[r][0])));
                    asm volatile("cp.async.ca.shared.global [%0],[%1],128;" :: "r"(_daddr), "l"((const void*)(B + (kn + r) * N + bn)));
                }
            }
            else             {
#line 55 "examples/gemm_pingpong_ptx.btile"
                for (int r = 0; r < 16; r = r + 1)                 {
                    unsigned _daddr;
                    asm("{ .reg .u64 t; cvta.to.shared.u64 t,%1; cvt.u32.u64 %0,t; }" : "=r"(_daddr) : "l"((void*)(&sA0[r][0])));
                    asm volatile("cp.async.ca.shared.global [%0],[%1],128;" :: "r"(_daddr), "l"((const void*)(A + (bm + r) * K + kn)));
                }
#line 57 "examples/gemm_pingpong_ptx.btile"
                for (int r = 0; r < 64; r = r + 1)                 {
                    unsigned _daddr;
                    asm("{ .reg .u64 t; cvta.to.shared.u64 t,%1; cvt.u32.u64 %0,t; }" : "=r"(_daddr) : "l"((void*)(&sB0[r][0])));
                    asm volatile("cp.async.ca.shared.global [%0],[%1],128;" :: "r"(_daddr), "l"((const void*)(B + (kn + r) * N + bn)));
                }
            }
        }
#line 63 "examples/gemm_pingpong_ptx.btile"
        if ((k / 64) % 2 == 0)         {
#line 64 "examples/gemm_pingpong_ptx.btile"
            {
                int _lane = (int)(threadIdx.x % 32);
                unsigned int _a[4], _b[4];
                (void)_lane;
                for(int __mi=0;__mi<1;__mi++) for(int __ki=0;__ki<4;__ki++) {
                    {
                        unsigned _sa;
                        int _ar = __mi*16 + _lane%8 + ((_lane/8)%2)*8;
                        const half *_aptr = &sA0[_ar][((__ki*16 + (_lane/16)*8))];
                        asm("{ .reg .u64 t; cvta.to.shared.u64 t,%1; cvt.u32.u64 %0,t; }" : "=r"(_sa) : "l"(_aptr));
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                            : "=r"(_a[0]),"=r"(_a[1]),"=r"(_a[2]),"=r"(_a[3]) : "r"(_sa));
                    }
                    for(int __ni=0;__ni<4;__ni++) {
                        {
                            unsigned _sb;
                            int _br = __ki*16 + _lane%8 + ((_lane/8)%2)*8;
                            const half *_bptr = &sB0[_br][((__ni*16 + (_lane/16)*8))];
                            asm("{ .reg .u64 t; cvta.to.shared.u64 t,%1; cvt.u32.u64 %0,t; }" : "=r"(_sb) : "l"(_bptr));
                            asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3},[%4];"
                                : "=r"(_b[0]),"=r"(_b[1]),"=r"(_b[2]),"=r"(_b[3]) : "r"(_sb));
                        }
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                            : "+f"(acc[__mi][__ni][0][0]),"+f"(acc[__mi][__ni][0][1]),"+f"(acc[__mi][__ni][0][2]),"+f"(acc[__mi][__ni][0][3])
                            : "r"(_a[0]),"r"(_a[1]),"r"(_a[2]),"r"(_a[3]),"r"(_b[0]),"r"(_b[1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                            : "+f"(acc[__mi][__ni][1][0]),"+f"(acc[__mi][__ni][1][1]),"+f"(acc[__mi][__ni][1][2]),"+f"(acc[__mi][__ni][1][3])
                            : "r"(_a[0]),"r"(_a[1]),"r"(_a[2]),"r"(_a[3]),"r"(_b[2]),"r"(_b[3]));
                    }
                }
            }
        }
        else         {
#line 66 "examples/gemm_pingpong_ptx.btile"
            {
                int _lane = (int)(threadIdx.x % 32);
                unsigned int _a[4], _b[4];
                (void)_lane;
                for(int __mi=0;__mi<1;__mi++) for(int __ki=0;__ki<4;__ki++) {
                    {
                        unsigned _sa;
                        int _ar = __mi*16 + _lane%8 + ((_lane/8)%2)*8;
                        const half *_aptr = &sA1[_ar][((__ki*16 + (_lane/16)*8))];
                        asm("{ .reg .u64 t; cvta.to.shared.u64 t,%1; cvt.u32.u64 %0,t; }" : "=r"(_sa) : "l"(_aptr));
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                            : "=r"(_a[0]),"=r"(_a[1]),"=r"(_a[2]),"=r"(_a[3]) : "r"(_sa));
                    }
                    for(int __ni=0;__ni<4;__ni++) {
                        {
                            unsigned _sb;
                            int _br = __ki*16 + _lane%8 + ((_lane/8)%2)*8;
                            const half *_bptr = &sB1[_br][((__ni*16 + (_lane/16)*8))];
                            asm("{ .reg .u64 t; cvta.to.shared.u64 t,%1; cvt.u32.u64 %0,t; }" : "=r"(_sb) : "l"(_bptr));
                            asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3},[%4];"
                                : "=r"(_b[0]),"=r"(_b[1]),"=r"(_b[2]),"=r"(_b[3]) : "r"(_sb));
                        }
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                            : "+f"(acc[__mi][__ni][0][0]),"+f"(acc[__mi][__ni][0][1]),"+f"(acc[__mi][__ni][0][2]),"+f"(acc[__mi][__ni][0][3])
                            : "r"(_a[0]),"r"(_a[1]),"r"(_a[2]),"r"(_a[3]),"r"(_b[0]),"r"(_b[1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                            : "+f"(acc[__mi][__ni][1][0]),"+f"(acc[__mi][__ni][1][1]),"+f"(acc[__mi][__ni][1][2]),"+f"(acc[__mi][__ni][1][3])
                            : "r"(_a[0]),"r"(_a[1]),"r"(_a[2]),"r"(_a[3]),"r"(_b[2]),"r"(_b[3]));
                    }
                }
            }
        }
#line 69 "examples/gemm_pingpong_ptx.btile"
        __syncthreads();
    }
#line 72 "examples/gemm_pingpong_ptx.btile"
    {
        int _t = (int)(threadIdx.x % 32);
        int _dr = _t / 4, _dc = (_t % 4) * 2;
        auto *_base = (C + bm * N + bn);
        int _stride = (int)(N);
        for(int __mi=0;__mi<1;__mi++) for(int __ni=0;__ni<4;__ni++) for(int __nh=0;__nh<2;__nh++) {
            int _r = __mi*16 + _dr;
            int _c = __ni*16 + __nh*8 + _dc;
            *(float2*)(&_base[ _r      * _stride + _c]) = make_float2(acc[__mi][__ni][__nh][0], acc[__mi][__ni][__nh][1]);
            *(float2*)(&_base[(_r + 8) * _stride + _c]) = make_float2(acc[__mi][__ni][__nh][2], acc[__mi][__ni][__nh][3]);
        }
    }
}

