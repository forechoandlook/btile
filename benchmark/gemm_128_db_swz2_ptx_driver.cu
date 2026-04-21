/* benchmark/gemm_128_db_swz2_ptx_driver.cu — 128×128 block tile GEMM benchmark vs cuBLAS.
 *
 * Build (see gemm_128_db_swz2_ptx.btile header for full build instructions):
 *   ./btile -b ptx benchmark/gemm_128_db_swz2_ptx.btile -o benchmark/gemm_128_db_swz2_ptx_kernel.cu
 *   nvcc -arch=sm_89 -O3 --use_fast_math \
 *        benchmark/gemm_128_db_swz2_ptx_driver.cu benchmark/gemm_128_db_swz2_ptx_kernel.cu \
 *        -lcublas -o benchmark/gemm_128_db_swz2_ptx_bin
 *
 * Usage: ./benchmark/gemm_128_db_swz2_ptx_bin [M N K nrep]
 *   Defaults: M=4096, N=4096, K=4096, nrep=10
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>

__global__ void gemm(__half *A, __half *B, float *C, int M, int N, int K);

#define CUDA_CHECK(e) do { \
    cudaError_t _e = (e); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, \
                cudaGetErrorString(_e)); exit(1); } } while(0)

#define CUBLAS_CHECK(e) do { \
    cublasStatus_t _e = (e); \
    if (_e != CUBLAS_STATUS_SUCCESS) { \
        fprintf(stderr, "cuBLAS error %s:%d: %d\n", __FILE__, __LINE__, (int)_e); \
        exit(1); } } while(0)

static double gpu_ms(cudaEvent_t start, cudaEvent_t stop) {
    float ms; cudaEventElapsedTime(&ms, start, stop); return ms;
}

int main(int argc, char **argv) {
    int M = 4096, N = 4096, K = 4096, nrep = 10;
    if (argc > 1) M    = atoi(argv[1]);
    if (argc > 2) N    = atoi(argv[2]);
    if (argc > 3) K    = atoi(argv[3]);
    if (argc > 4) nrep = atoi(argv[4]);

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("Device: %s  SM %d.%d\n", prop.name, prop.major, prop.minor);

    __half *dA, *dB; float *dC, *dCref;
    CUDA_CHECK(cudaMalloc(&dA,    (size_t)M * K * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&dB,    (size_t)K * N * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&dC,    (size_t)M * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dCref, (size_t)M * N * sizeof(float)));

    size_t szA = (size_t)M * K, szB = (size_t)K * N, szC = (size_t)M * N;
    __half *hA = (__half*)malloc(szA * sizeof(__half));
    __half *hB = (__half*)malloc(szB * sizeof(__half));
    srand(42);
    for (size_t i = 0; i < szA; i++) hA[i] = __float2half((float)rand()/RAND_MAX - 0.5f);
    for (size_t i = 0; i < szB; i++) hB[i] = __float2half((float)rand()/RAND_MAX - 0.5f);
    CUDA_CHECK(cudaMemcpy(dA, hA, szA * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, hB, szB * sizeof(__half), cudaMemcpyHostToDevice));

    /* --- Correctness check: 128×128×32 (minimum tile size) --- */
    int Mc = 128, Nc = 128, Kc = 32;
    __half *csA, *csB; float *csC;
    CUDA_CHECK(cudaMalloc(&csA, (size_t)Mc * Kc * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&csB, (size_t)Kc * Nc * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&csC, (size_t)Mc * Nc * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(csA, hA, (size_t)Mc * Kc * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(csB, hB, (size_t)Kc * Nc * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(csC, 0, (size_t)Mc * Nc * sizeof(float)));

    dim3 cg(Nc/128, Mc/128, 1), cb(128, 1, 1);
    gemm<<<cg, cb>>>(csA, csB, csC, Mc, Nc, Kc);
    CUDA_CHECK(cudaDeviceSynchronize());

    float *hCc = (float*)calloc((size_t)Mc * Nc, sizeof(float));
    float *hCr = (float*)calloc((size_t)Mc * Nc, sizeof(float));
    for (int m = 0; m < Mc; m++)
        for (int k = 0; k < Kc; k++) {
            float a = __half2float(hA[m * Kc + k]);
            for (int n = 0; n < Nc; n++)
                hCr[m * Nc + n] += a * __half2float(hB[k * Nc + n]);
        }
    CUDA_CHECK(cudaMemcpy(hCc, csC, (size_t)Mc * Nc * sizeof(float), cudaMemcpyDeviceToHost));
    float maxerr = 0.0f;
    for (int i = 0; i < Mc * Nc; i++) {
        float e = fabsf(hCc[i] - hCr[i]);
        if (e > maxerr) maxerr = e;
    }
    printf("Correctness (M=%d N=%d K=%d): max_err=%g %s\n",
           Mc, Nc, Kc, maxerr, maxerr < 0.5f ? "OK" : "FAIL");
    cudaFree(csA); cudaFree(csB); cudaFree(csC);
    free(hCc); free(hCr);

    cublasHandle_t handle; CUBLAS_CHECK(cublasCreate(&handle));
    float alpha = 1.0f, beta = 0.0f;

    /* --- Benchmark: btile 128×128 kernel --- */
    dim3 grid(N/128, M/128, 1), block(128, 1, 1);
    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    CUDA_CHECK(cudaMemset(dC, 0, szC * sizeof(float)));
    gemm<<<grid, block>>>(dA, dB, dC, M, N, K);
    CUDA_CHECK(cudaDeviceSynchronize());

    double best_ms = 1e9;
    for (int r = 0; r < nrep; r++) {
        CUDA_CHECK(cudaMemset(dC, 0, szC * sizeof(float)));
        CUDA_CHECK(cudaEventRecord(ev0));
        gemm<<<grid, block>>>(dA, dB, dC, M, N, K);
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        double ms = gpu_ms(ev0, ev1);
        if (ms < best_ms) best_ms = ms;
    }
    double btile_gflops = 2.0 * M * N * K / best_ms / 1e6;
    printf("btile/ptx-128-db-swz2  M=%d N=%d K=%d: %.1f GFLOPS  (%.2f ms)\n",
           M, N, K, btile_gflops, best_ms);

    /* --- Benchmark: cuBLAS --- */
    CUDA_CHECK(cudaMemset(dCref, 0, szC * sizeof(float)));
    best_ms = 1e9;
    for (int r = 0; r < nrep; r++) {
        CUDA_CHECK(cudaMemset(dCref, 0, szC * sizeof(float)));
        CUDA_CHECK(cudaEventRecord(ev0));
        CUBLAS_CHECK(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N,
            N, M, K, &alpha, dB, CUDA_R_16F, N, dA, CUDA_R_16F, K,
            &beta, dCref, CUDA_R_32F, N,
            CUBLAS_COMPUTE_32F_FAST_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        double ms = gpu_ms(ev0, ev1);
        if (ms < best_ms) best_ms = ms;
    }
    double cublas_gflops = 2.0 * M * N * K / best_ms / 1e6;
    printf("cuBLAS         M=%d N=%d K=%d: %.1f GFLOPS  (%.2f ms)\n",
           M, N, K, cublas_gflops, best_ms);
    printf("Efficiency: %.1f%%\n", 100.0 * btile_gflops / cublas_gflops);

    cublasDestroy(handle);
    cudaFree(dA); cudaFree(dB); cudaFree(dC); cudaFree(dCref);
    free(hA); free(hB);
    return 0;
}
