/* benchmark/bench_ptx.cu — reusable GEMM benchmark harness for btile PTX kernels.
 *
 * Reads kernel smem size from extern constants emitted by btile (btile_smem_bytes,
 * btile_smem_dynamic).  Launch dims (grid / block / tile shape) are passed via CLI.
 *
 * Build with any generated kernel:
 *   nvcc -arch=sm_89 -O3 --use_fast_math \
 *        benchmark/bench_ptx.cu benchmark/YOUR_kernel.cu -lcublas -o bench
 *
 * Usage:
 *   ./bench --bm 128 --bn 64 --block 256 [--M 4096 --N 4096 --K 4096 --nrep 10]
 *
 * The harness:
 *   - runs a correctness test on a Mc×Nc matrix where Mc=bm, Nc=bn, Kc=max(32,128)
 *   - benchmarks btile vs cuBLAS cublasGemmEx (f16→f32)
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>

__global__ void gemm(__half *A, __half *B, float *C, int M, int N, int K);

/* Smem size: grep "BTILE_SMEM_BYTES" <kernel>.cu to find the value;
 * pass via --smem. If --smem > 48KB, driver opts into dynamic shared memory. */

#define CK(e) do{cudaError_t _=(e);if(_!=cudaSuccess){fprintf(stderr,"CUDA %s:%d: %s\n",__FILE__,__LINE__,cudaGetErrorString(_));exit(1);}}while(0)
#define CB(e) do{cublasStatus_t _=(e);if(_!=CUBLAS_STATUS_SUCCESS){fprintf(stderr,"cuBLAS %d\n",(int)_);exit(1);}}while(0)
static double gms(cudaEvent_t s,cudaEvent_t e){float m;cudaEventElapsedTime(&m,s,e);return m;}

static int g_smem_bytes = 0;   /* 0 = static smem (inside kernel) */

/* Helper: launch gemm with either static or dynamic smem. */
static inline void launch_gemm(dim3 grid, dim3 block,
                               __half *A, __half *B, float *C,
                               int M, int N, int K) {
    if (g_smem_bytes > 48 * 1024) {
        gemm<<<grid, block, g_smem_bytes>>>(A, B, C, M, N, K);
    } else {
        gemm<<<grid, block>>>(A, B, C, M, N, K);
    }
}

int main(int argc, char **argv) {
    int M=4096, N=4096, K=4096, nrep=10;
    int bm=128, bn=64, block=256, kc=128;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--M"))    M = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--N")) N = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--K")) K = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--nrep")) nrep = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--bm")) bm = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--bn")) bn = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--block")) block = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--kc")) kc = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--smem")) g_smem_bytes = atoi(argv[++i]);
        else { fprintf(stderr, "unknown arg: %s\n", argv[i]); return 1; }
    }

    cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, 0));
    printf("Device: %s  SM %d.%d   smem=%d %s\n",
           p.name, p.major, p.minor, g_smem_bytes,
           g_smem_bytes > 48 * 1024 ? "(dynamic)" : "(static)");

    if (g_smem_bytes > 48 * 1024) {
        CK(cudaFuncSetAttribute(gemm, cudaFuncAttributeMaxDynamicSharedMemorySize, g_smem_bytes));
        CK(cudaFuncSetAttribute(gemm, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    }

    /* Allocate + random init. */
    __half *dA,*dB; float *dC,*dCref;
    CK(cudaMalloc(&dA,(size_t)M*K*2)); CK(cudaMalloc(&dB,(size_t)K*N*2));
    CK(cudaMalloc(&dC,(size_t)M*N*4)); CK(cudaMalloc(&dCref,(size_t)M*N*4));
    __half *hA=(__half*)malloc((size_t)M*K*2);
    __half *hB=(__half*)malloc((size_t)K*N*2);
    srand(42);
    for (int i=0;i<M*K;i++) hA[i]=__float2half((float)rand()/RAND_MAX-.5f);
    for (int i=0;i<K*N;i++) hB[i]=__float2half((float)rand()/RAND_MAX-.5f);
    CK(cudaMemcpy(dA,hA,(size_t)M*K*2,cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dB,hB,(size_t)K*N*2,cudaMemcpyHostToDevice));

    /* Correctness on Mc=bm, Nc=bn, Kc=kc tile. */
    int Mc=bm, Nc=bn, Kc=kc;
    __half *csA,*csB; float *csC;
    CK(cudaMalloc(&csA,(size_t)Mc*Kc*2));
    CK(cudaMalloc(&csB,(size_t)Kc*Nc*2));
    CK(cudaMalloc(&csC,(size_t)Mc*Nc*4));
    CK(cudaMemcpy(csA,hA,(size_t)Mc*Kc*2,cudaMemcpyHostToDevice));
    CK(cudaMemcpy(csB,hB,(size_t)Kc*Nc*2,cudaMemcpyHostToDevice));
    CK(cudaMemset(csC,0,(size_t)Mc*Nc*4));

    launch_gemm(dim3(Nc/bn, Mc/bm, 1), dim3(block,1,1), csA, csB, csC, Mc, Nc, Kc);
    CK(cudaDeviceSynchronize());

    float *hCc=(float*)calloc(Mc*Nc,4), *hCr=(float*)calloc(Mc*Nc,4);
    for (int m=0;m<Mc;m++) for (int k=0;k<Kc;k++){
        float a=__half2float(hA[m*Kc+k]);
        for (int n=0;n<Nc;n++) hCr[m*Nc+n]+=a*__half2float(hB[k*Nc+n]);
    }
    CK(cudaMemcpy(hCc,csC,(size_t)Mc*Nc*4,cudaMemcpyDeviceToHost));
    float mx=0; for (int i=0;i<Mc*Nc;i++){ float e=fabsf(hCc[i]-hCr[i]); if(e>mx) mx=e; }
    printf("Correctness (M=%d N=%d K=%d): max_err=%g %s\n",
           Mc,Nc,Kc,mx, mx<0.5f?"OK":"FAIL");
    cudaFree(csA); cudaFree(csB); cudaFree(csC); free(hCc); free(hCr);

    /* Benchmark. */
    cublasHandle_t h; CB(cublasCreate(&h)); float a=1, b=0;
    dim3 grid(N/bn, M/bm, 1), blk(block,1,1);
    cudaEvent_t e0,e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));

    CK(cudaMemset(dC,0,(size_t)M*N*4));
    launch_gemm(grid, blk, dA, dB, dC, M, N, K);
    CK(cudaDeviceSynchronize());

    double best=1e9;
    for (int r=0;r<nrep;r++){
        CK(cudaMemset(dC,0,(size_t)M*N*4));
        CK(cudaEventRecord(e0));
        launch_gemm(grid, blk, dA, dB, dC, M, N, K);
        CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
        double ms=gms(e0,e1); if (ms<best) best=ms;
    }
    double bg = 2.0 * (double)M * N * K / best / 1e6;
    printf("btile    M=%d N=%d K=%d  block=%d  tile=%dx%dx%d: %.1f GFLOPS  (%.2f ms)\n",
           M, N, K, block, bm, bn, kc, bg, best);

    best=1e9;
    for (int r=0;r<nrep;r++){
        CK(cudaMemset(dCref,0,(size_t)M*N*4));
        CK(cudaEventRecord(e0));
        CB(cublasGemmEx(h,CUBLAS_OP_N,CUBLAS_OP_N,N,M,K,&a,dB,CUDA_R_16F,N,dA,CUDA_R_16F,K,&b,
                        dCref,CUDA_R_32F,N,CUBLAS_COMPUTE_32F_FAST_16F,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
        double ms=gms(e0,e1); if (ms<best) best=ms;
    }
    double cg = 2.0 * (double)M * N * K / best / 1e6;
    printf("cuBLAS   M=%d N=%d K=%d: %.1f GFLOPS  (%.2f ms)\n", M,N,K, cg, best);
    printf("Efficiency: %.1f%%\n", 100.0*bg/cg);

    cublasDestroy(h); cudaFree(dA); cudaFree(dB); cudaFree(dC); cudaFree(dCref);
    free(hA); free(hB);
    return 0;
}
