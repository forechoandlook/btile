/* benchmark/flash_attn_ptx_check.cu — correctness + perf smoke-test for
 * examples/flash_attn_ptx.btile.  Single-head, single-batch, small seq.
 *
 * Build:
 *   ./btile -b ptx examples/flash_attn_ptx.btile -o /tmp/fa_kernel.cu
 *   nvcc -arch=sm_89 -O3 --use_fast_math \
 *        benchmark/flash_attn_ptx_check.cu /tmp/fa_kernel.cu \
 *        -o benchmark/fa_check
 */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

__global__ void flash_attn_ptx(__half *Q, __half *K_T, __half *V, __half *Out,
                               int seq_len, int d, float scale);

#define CK(e) do{cudaError_t _=(e);if(_!=cudaSuccess){fprintf(stderr,"CUDA %s:%d: %s\n",__FILE__,__LINE__,cudaGetErrorString(_));exit(1);}}while(0)
static double gms(cudaEvent_t s,cudaEvent_t e){float m;cudaEventElapsedTime(&m,s,e);return m;}

int main(int argc, char **argv) {
    int seq = argc > 1 ? atoi(argv[1]) : 256;
    int d   = 64;  /* kernel hard-codes d=64 */
    int nrep = argc > 2 ? atoi(argv[2]) : 20;
    float scale = 1.0f / sqrtf((float)d);

    __half *dQ,*dK,*dKT,*dV,*dO;
    CK(cudaMalloc(&dQ,  (size_t)seq*d*2));
    CK(cudaMalloc(&dK,  (size_t)seq*d*2));
    CK(cudaMalloc(&dKT, (size_t)d*seq*2));
    CK(cudaMalloc(&dV,  (size_t)seq*d*2));
    CK(cudaMalloc(&dO,  (size_t)seq*d*2));

    __half *hQ=(__half*)malloc((size_t)seq*d*2);
    __half *hK=(__half*)malloc((size_t)seq*d*2);
    __half *hV=(__half*)malloc((size_t)seq*d*2);
    __half *hKT=(__half*)malloc((size_t)d*seq*2);
    __half *hO =(__half*)malloc((size_t)seq*d*2);
    srand(7);
    for (int i = 0; i < seq*d; i++) {
        hQ[i] = __float2half(0.1f*((float)rand()/RAND_MAX - 0.5f));
        hK[i] = __float2half(0.1f*((float)rand()/RAND_MAX - 0.5f));
        hV[i] = __float2half(0.1f*((float)rand()/RAND_MAX - 0.5f));
    }
    /* K transposed: K_T[j][i] = K[i][j] */
    for (int i = 0; i < seq; i++)
        for (int j = 0; j < d; j++)
            hKT[j*seq + i] = hK[i*d + j];

    CK(cudaMemcpy(dQ,  hQ,  (size_t)seq*d*2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dKT, hKT, (size_t)d*seq*2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dV,  hV,  (size_t)seq*d*2, cudaMemcpyHostToDevice));

    /* Launch: grid=(seq/16, 1, 1), block=(32,1,1) */
    dim3 grid(seq/16, 1, 1), block(32, 1, 1);
    flash_attn_ptx<<<grid, block>>>(dQ, dKT, dV, dO, seq, d, scale);
    CK(cudaDeviceSynchronize());

    CK(cudaMemcpy(hO, dO, (size_t)seq*d*2, cudaMemcpyDeviceToHost));

    /* CPU reference: O = softmax(Q @ K^T * scale) @ V  (row-wise softmax) */
    float *ref = (float*)malloc((size_t)seq*d*sizeof(float));
    float *S   = (float*)malloc((size_t)seq*sizeof(float));
    for (int i = 0; i < seq; i++) {
        /* row i of S = Q[i] @ K^T * scale */
        float mx = -1e38f;
        for (int j = 0; j < seq; j++) {
            float s = 0;
            for (int k = 0; k < d; k++)
                s += __half2float(hQ[i*d+k]) * __half2float(hK[j*d+k]);
            S[j] = s * scale;
            if (S[j] > mx) mx = S[j];
        }
        float sum = 0;
        for (int j = 0; j < seq; j++) { S[j] = expf(S[j] - mx); sum += S[j]; }
        for (int j = 0; j < seq; j++) S[j] /= sum;
        for (int k = 0; k < d; k++) {
            float o = 0;
            for (int j = 0; j < seq; j++) o += S[j] * __half2float(hV[j*d+k]);
            ref[i*d+k] = o;
        }
    }
    float maxerr = 0;
    for (int i = 0; i < seq*d; i++) {
        float e = fabsf(__half2float(hO[i]) - ref[i]);
        if (e > maxerr) maxerr = e;
    }
    printf("Correctness seq=%d d=%d: max_err=%g %s\n",
           seq, d, maxerr, maxerr < 5e-3f ? "OK" : "FAIL");
    free(S); free(ref);

    /* bench */
    cudaEvent_t e0,e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    flash_attn_ptx<<<grid, block>>>(dQ,dKT,dV,dO,seq,d,scale);
    CK(cudaDeviceSynchronize());
    double best = 1e9;
    for (int r = 0; r < nrep; r++) {
        CK(cudaEventRecord(e0));
        flash_attn_ptx<<<grid, block>>>(dQ,dKT,dV,dO,seq,d,scale);
        CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
        double ms = gms(e0,e1); if (ms < best) best = ms;
    }
    /* 4 matmuls of size seq×d×seq (Q@K^T) and seq×seq×d (S@V) — approx 4*seq²*d FLOPs */
    double gflops = 4.0 * seq * seq * d / best / 1e6;
    printf("btile/fa_ptx  seq=%d d=%d:  %.2f ms  %.1f GFLOPS\n", seq, d, best, gflops);

    free(hQ); free(hK); free(hV); free(hKT); free(hO);
    cudaFree(dQ); cudaFree(dK); cudaFree(dKT); cudaFree(dV); cudaFree(dO);
    return 0;
}
