#include <cuda_fp16.h>
#include <cuda_bf16.h>

__global__ void gemm(
    half *A,
    half *B,
    float *C,
    int M,
    int N,
    int K
)
{
#line 26 "benchmark/gemm_128_db_swz2_ptx.btile"
    int bm = (int)blockIdx.y * 128;
#line 27 "benchmark/gemm_128_db_swz2_ptx.btile"
    int bn = (int)blockIdx.x * 128;
#line 28 "benchmark/gemm_128_db_swz2_ptx.btile"
    int tx = (int)threadIdx.x;
#line 29 "benchmark/gemm_128_db_swz2_ptx.btile"
    int wm = tx / 32;
#line 31 "benchmark/gemm_128_db_swz2_ptx.btile"
    __shared__ alignas(16) char smem[32768];
#line 33 "benchmark/gemm_128_db_swz2_ptx.btile"
    half (*sA0)[32] = (half (*)[32])(smem + 0);
#line 34 "benchmark/gemm_128_db_swz2_ptx.btile"
    half (*sA1)[32] = (half (*)[32])(smem + 16384);
#line 35 "benchmark/gemm_128_db_swz2_ptx.btile"
    half (*sB0)[128] = (half (*)[128])(smem + 8192);
#line 36 "benchmark/gemm_128_db_swz2_ptx.btile"
    half (*sB1)[128] = (half (*)[128])(smem + 24576);
#line 38 "benchmark/gemm_128_db_swz2_ptx.btile"
    half (*wA0)[32] = (half (*)[32])((char*)smem + ((wm * 2048)));
#line 39 "benchmark/gemm_128_db_swz2_ptx.btile"
    half (*wA1)[32] = (half (*)[32])((char*)smem + ((16384 + wm * 2048)));
#line 41 "benchmark/gemm_128_db_swz2_ptx.btile"
    float acc[2][8][2][4];
    for(int __i=0;__i<2;__i++) for(int __j=0;__j<8;__j++) for(int __h=0;__h<2;__h++) for(int __r=0;__r<4;__r++) acc[__i][__j][__h][__r]=(float)0;
#line 44 "benchmark/gemm_128_db_swz2_ptx.btile"
    for (int j = 0; j < 4; j = j + 1)     {
#line 45 "benchmark/gemm_128_db_swz2_ptx.btile"
        int ch = tx * 4 + j;
#line 46 "benchmark/gemm_128_db_swz2_ptx.btile"
        int r = ch / 4, c = (ch % 4) * 8;
#line 47 "benchmark/gemm_128_db_swz2_ptx.btile"
        {
            unsigned _daddr;
            asm("{ .reg .u64 t; cvta.to.shared.u64 t,%1; cvt.u32.u64 %0,t; }" : "=r"(_daddr) : "l"((void*)(&sA0[r][((c) ^ (((r) & 3) << 3))])));
            asm volatile("cp.async.ca.shared.global [%0],[%1],16;" :: "r"(_daddr), "l"((const void*)(A + (bm + r) * K + c)));
        }
    }
#line 49 "benchmark/gemm_128_db_swz2_ptx.btile"
    for (int j = 0; j < 4; j = j + 1)     {
#line 50 "benchmark/gemm_128_db_swz2_ptx.btile"
        int ch = tx * 4 + j;
#line 51 "benchmark/gemm_128_db_swz2_ptx.btile"
        int r = ch / 16, c = (ch % 16) * 8;
#line 52 "benchmark/gemm_128_db_swz2_ptx.btile"
        {
            unsigned _daddr;
            asm("{ .reg .u64 t; cvta.to.shared.u64 t,%1; cvt.u32.u64 %0,t; }" : "=r"(_daddr) : "l"((void*)(&sB0[r][((c) ^ (((r) & 3) << 5))])));
            asm volatile("cp.async.ca.shared.global [%0],[%1],16;" :: "r"(_daddr), "l"((const void*)(B + r * N + bn + c)));
        }
    }
#line 54 "benchmark/gemm_128_db_swz2_ptx.btile"
    asm volatile("cp.async.commit_group;" ::: "memory");
#line 56 "benchmark/gemm_128_db_swz2_ptx.btile"
    for (int k = 0; k < K; k = k + 32)     {
#line 57 "benchmark/gemm_128_db_swz2_ptx.btile"
        int kn = k + 32;
#line 59 "benchmark/gemm_128_db_swz2_ptx.btile"
        if (kn < K)         {
#line 60 "benchmark/gemm_128_db_swz2_ptx.btile"
            if ((k / 32) % 2 == 0)             {
#line 61 "benchmark/gemm_128_db_swz2_ptx.btile"
                for (int j = 0; j < 4; j = j + 1)                 {
#line 62 "benchmark/gemm_128_db_swz2_ptx.btile"
                    int ch = tx * 4 + j;
#line 63 "benchmark/gemm_128_db_swz2_ptx.btile"
                    int r = ch / 4, c = (ch % 4) * 8;
#line 64 "benchmark/gemm_128_db_swz2_ptx.btile"
                    {
                        unsigned _daddr;
                        asm("{ .reg .u64 t; cvta.to.shared.u64 t,%1; cvt.u32.u64 %0,t; }" : "=r"(_daddr) : "l"((void*)(&sA1[r][((c) ^ (((r) & 3) << 3))])));
                        asm volatile("cp.async.ca.shared.global [%0],[%1],16;" :: "r"(_daddr), "l"((const void*)(A + (bm + r) * K + kn + c)));
                    }
                }
#line 66 "benchmark/gemm_128_db_swz2_ptx.btile"
                for (int j = 0; j < 4; j = j + 1)                 {
#line 67 "benchmark/gemm_128_db_swz2_ptx.btile"
                    int ch = tx * 4 + j;
#line 68 "benchmark/gemm_128_db_swz2_ptx.btile"
                    int r = ch / 16, c = (ch % 16) * 8;
#line 69 "benchmark/gemm_128_db_swz2_ptx.btile"
                    {
                        unsigned _daddr;
                        asm("{ .reg .u64 t; cvta.to.shared.u64 t,%1; cvt.u32.u64 %0,t; }" : "=r"(_daddr) : "l"((void*)(&sB1[r][((c) ^ (((r) & 3) << 5))])));
                        asm volatile("cp.async.ca.shared.global [%0],[%1],16;" :: "r"(_daddr), "l"((const void*)(B + (kn + r) * N + bn + c)));
                    }
                }
            }
            else             {
#line 72 "benchmark/gemm_128_db_swz2_ptx.btile"
                for (int j = 0; j < 4; j = j + 1)                 {
#line 73 "benchmark/gemm_128_db_swz2_ptx.btile"
                    int ch = tx * 4 + j;
#line 74 "benchmark/gemm_128_db_swz2_ptx.btile"
                    int r = ch / 4, c = (ch % 4) * 8;
#line 75 "benchmark/gemm_128_db_swz2_ptx.btile"
                    {
                        unsigned _daddr;
                        asm("{ .reg .u64 t; cvta.to.shared.u64 t,%1; cvt.u32.u64 %0,t; }" : "=r"(_daddr) : "l"((void*)(&sA0[r][((c) ^ (((r) & 3) << 3))])));
                        asm volatile("cp.async.ca.shared.global [%0],[%1],16;" :: "r"(_daddr), "l"((const void*)(A + (bm + r) * K + kn + c)));
                    }
                }
#line 77 "benchmark/gemm_128_db_swz2_ptx.btile"
                for (int j = 0; j < 4; j = j + 1)                 {
#line 78 "benchmark/gemm_128_db_swz2_ptx.btile"
                    int ch = tx * 4 + j;
#line 79 "benchmark/gemm_128_db_swz2_ptx.btile"
                    int r = ch / 16, c = (ch % 16) * 8;
#line 80 "benchmark/gemm_128_db_swz2_ptx.btile"
                    {
                        unsigned _daddr;
                        asm("{ .reg .u64 t; cvta.to.shared.u64 t,%1; cvt.u32.u64 %0,t; }" : "=r"(_daddr) : "l"((void*)(&sB0[r][((c) ^ (((r) & 3) << 5))])));
                        asm volatile("cp.async.ca.shared.global [%0],[%1],16;" :: "r"(_daddr), "l"((const void*)(B + (kn + r) * N + bn + c)));
                    }
                }
            }
#line 83 "benchmark/gemm_128_db_swz2_ptx.btile"
            asm volatile("cp.async.commit_group;" ::: "memory");
#line 84 "benchmark/gemm_128_db_swz2_ptx.btile"
            asm volatile("cp.async.wait_group %0;" :: "n"((int)(1)) : "memory");
        }
        else         {
#line 86 "benchmark/gemm_128_db_swz2_ptx.btile"
            asm volatile("cp.async.wait_group %0;" :: "n"((int)(0)) : "memory");
        }
#line 88 "benchmark/gemm_128_db_swz2_ptx.btile"
        __syncthreads();
#line 90 "benchmark/gemm_128_db_swz2_ptx.btile"
        if ((k / 32) % 2 == 0)         {
#line 91 "benchmark/gemm_128_db_swz2_ptx.btile"
            {
                int _lane = (int)(threadIdx.x % 32);
                unsigned int _a[4], _b[4];
                (void)_lane;
                for(int __mi=0;__mi<2;__mi++) for(int __ni=0;__ni<8;__ni++) for(int __ki=0;__ki<2;__ki++) {
                    {
                        unsigned _sa;
                        int _ar = __mi*16 + _lane%8 + ((_lane/8)%2)*8;
                        const half *_aptr = &wA0[_ar][(((__ki*16 + (_lane/16)*8)) ^ (((_ar) & 3) << 3))];
                        asm("{ .reg .u64 t; cvta.to.shared.u64 t,%1; cvt.u32.u64 %0,t; }" : "=r"(_sa) : "l"(_aptr));
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                            : "=r"(_a[0]),"=r"(_a[1]),"=r"(_a[2]),"=r"(_a[3]) : "r"(_sa));
                    }
                    {
                        unsigned _sb;
                        int _br = __ki*16 + _lane%8 + ((_lane/8)%2)*8;
                        const half *_bptr = &sB0[_br][(((__ni*16 + (_lane/16)*8)) ^ (((_br) & 3) << 5))];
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
        else         {
#line 93 "benchmark/gemm_128_db_swz2_ptx.btile"
            {
                int _lane = (int)(threadIdx.x % 32);
                unsigned int _a[4], _b[4];
                (void)_lane;
                for(int __mi=0;__mi<2;__mi++) for(int __ni=0;__ni<8;__ni++) for(int __ki=0;__ki<2;__ki++) {
                    {
                        unsigned _sa;
                        int _ar = __mi*16 + _lane%8 + ((_lane/8)%2)*8;
                        const half *_aptr = &wA1[_ar][(((__ki*16 + (_lane/16)*8)) ^ (((_ar) & 3) << 3))];
                        asm("{ .reg .u64 t; cvta.to.shared.u64 t,%1; cvt.u32.u64 %0,t; }" : "=r"(_sa) : "l"(_aptr));
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                            : "=r"(_a[0]),"=r"(_a[1]),"=r"(_a[2]),"=r"(_a[3]) : "r"(_sa));
                    }
                    {
                        unsigned _sb;
                        int _br = __ki*16 + _lane%8 + ((_lane/8)%2)*8;
                        const half *_bptr = &sB1[_br][(((__ni*16 + (_lane/16)*8)) ^ (((_br) & 3) << 5))];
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
#line 96 "benchmark/gemm_128_db_swz2_ptx.btile"
        __syncthreads();
    }
#line 99 "benchmark/gemm_128_db_swz2_ptx.btile"
    {
        int _t = (int)(threadIdx.x % 32);
        int _dr = _t / 4, _dc = (_t % 4) * 2;
        auto *_base = (C + (bm + wm * 32) * N + bn);
        int _stride = (int)(N);
        for(int __mi=0;__mi<2;__mi++) for(int __ni=0;__ni<8;__ni++) for(int __nh=0;__nh<2;__nh++) {
            int _r = __mi*16 + _dr;
            int _c = __ni*16 + __nh*8 + _dc;
            *(float2*)(&_base[ _r      * _stride + _c]) = make_float2(acc[__mi][__ni][__nh][0], acc[__mi][__ni][__nh][1]);
            *(float2*)(&_base[(_r + 8) * _stride + _c]) = make_float2(acc[__mi][__ni][__nh][2], acc[__mi][__ni][__nh][3]);
        }
    }
}

