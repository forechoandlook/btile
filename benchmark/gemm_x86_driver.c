/* benchmark/gemm_x86_driver.c — x86 AVX2 GEMM benchmark driver.
 *
 * Compile:
 *   ./btile -b x86 benchmark/gemm_x86.btile -o benchmark/gemm_x86_kernel.c
 *   cc -O3 -march=native benchmark/gemm_x86_driver.c benchmark/gemm_x86_kernel.c \
 *      -o benchmark/gemm_x86 [-lopenblas | -lmkl_rt]
 *
 * Usage:  ./benchmark/gemm_x86 [M N K nrep nthr]
 *   Defaults: M=1024, N=1024, K=1024, nrep=5, nthr=4
 *
 * Output: GFLOPS for btile kernel + reference GFLOPS + max abs error.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <pthread.h>

/* Generated kernel declaration */
void gemm(float *A, float *B, float *C,
          int M, int N, int K,
          int gx, int gy, int gz, int tid, int nthr);

/* ---- timing ---- */
static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

/* ---- reference: cache-friendly k-inner loop ---- */
static void ref_gemm(const float *A, const float *B, float *C, int M, int N, int K) {
    memset(C, 0, (size_t)M * N * sizeof(float));
    for (int m = 0; m < M; m++)
        for (int k = 0; k < K; k++) {
            float a = A[m * K + k];
            for (int n = 0; n < N; n++)
                C[m * N + n] += a * B[k * N + n];
        }
}

/* ---- thread dispatch ---- */
typedef struct { float *A, *B, *C; int M, N, K, tid, nthr; } ThreadArg;

static void *thread_fn(void *varg) {
    ThreadArg *a = varg;
    /* Tile 6 rows × 16 cols */
    int gx = (a->N + 15) / 16;
    int gy = (a->M + 5)  / 6;
    gemm(a->A, a->B, a->C, a->M, a->N, a->K, gx, gy, 1, a->tid, a->nthr);
    return NULL;
}

int main(int argc, char **argv) {
    int M = 1024, N = 1024, K = 1024, nrep = 5, nthr = 4;
    if (argc > 1) M    = atoi(argv[1]);
    if (argc > 2) N    = atoi(argv[2]);
    if (argc > 3) K    = atoi(argv[3]);
    if (argc > 4) nrep = atoi(argv[4]);
    if (argc > 5) nthr = atoi(argv[5]);

    srand(42);
    float *A  = malloc((size_t)M * K * sizeof(float));
    float *B  = malloc((size_t)K * N * sizeof(float));
    float *C  = calloc((size_t)M * N, sizeof(float));
    float *Cr = calloc((size_t)M * N, sizeof(float));

    for (int i = 0; i < M * K; i++) A[i] = (float)rand() / RAND_MAX - 0.5f;
    for (int i = 0; i < K * N; i++) B[i] = (float)rand() / RAND_MAX - 0.5f;

    /* Correctness check: dedicated small tile-aligned matrices */
    int Mc = 6, Nc = 16, Kc = 32;
    float *cA = malloc((size_t)Mc * Kc * sizeof(float));
    float *cB = malloc((size_t)Kc * Nc * sizeof(float));
    float *cC = calloc((size_t)Mc * Nc, sizeof(float));
    float *cR = calloc((size_t)Mc * Nc, sizeof(float));
    for (int i = 0; i < Mc * Kc; i++) cA[i] = (float)rand() / RAND_MAX - 0.5f;
    for (int i = 0; i < Kc * Nc; i++) cB[i] = (float)rand() / RAND_MAX - 0.5f;
    ref_gemm(cA, cB, cR, Mc, Nc, Kc);
    {
        int gx = (Nc + 15) / 16, gy = (Mc + 5) / 6;
        gemm(cA, cB, cC, Mc, Nc, Kc, gx, gy, 1, 0, 1);
    }
    float maxerr = 0.0f;
    for (int i = 0; i < Mc * Nc; i++) {
        float e = fabsf(cC[i] - cR[i]);
        if (e > maxerr) maxerr = e;
    }
    free(cA); free(cB); free(cC); free(cR);
    printf("Correctness (M=%d N=%d K=%d): max_err=%g %s\n",
           Mc, Nc, Kc, maxerr, maxerr < 1e-4f ? "OK" : "FAIL");
    if (maxerr >= 1e-4f) {
        free(A); free(B); free(C); free(Cr);
        return 1;
    }

    /* Thread pool */
    pthread_t *threads = malloc((size_t)nthr * sizeof(pthread_t));
    ThreadArg *args    = malloc((size_t)nthr * sizeof(ThreadArg));
    for (int t = 0; t < nthr; t++)
        args[t] = (ThreadArg){A, B, C, M, N, K, t, nthr};

    /* Warm-up */
    memset(C, 0, (size_t)M * N * sizeof(float));
    for (int t = 0; t < nthr; t++) pthread_create(&threads[t], NULL, thread_fn, &args[t]);
    for (int t = 0; t < nthr; t++) pthread_join(threads[t], NULL);

    /* Benchmark */
    double best = 1e9;
    for (int rep = 0; rep < nrep; rep++) {
        memset(C, 0, (size_t)M * N * sizeof(float));
        double t0 = now_s();
        for (int t = 0; t < nthr; t++) pthread_create(&threads[t], NULL, thread_fn, &args[t]);
        for (int t = 0; t < nthr; t++) pthread_join(threads[t], NULL);
        double elapsed = now_s() - t0;
        if (elapsed < best) best = elapsed;
    }
    double gflops = 2.0 * M * N * K / best / 1e9;
    printf("btile x86 AVX2  M=%d N=%d K=%d nthr=%d: %.2f GFLOPS (%.3f ms)\n",
           M, N, K, nthr, gflops, best * 1e3);

    /* Reference timing (single-threaded naive, small size) */
    int Mr = 256, Nr = 256, Kr = 256;
    memset(Cr, 0, (size_t)M * N * sizeof(float));
    double rt0 = now_s();
    for (int rep = 0; rep < 3; rep++) ref_gemm(A, B, Cr, Mr, Nr, Kr);
    double ref_t = (now_s() - rt0) / 3.0;
    double ref_gflops = 2.0 * Mr * Nr * Kr / ref_t / 1e9;
    printf("reference naive M=%d N=%d K=%d: %.2f GFLOPS\n", Mr, Nr, Kr, ref_gflops);

    free(A); free(B); free(C); free(Cr); free(threads); free(args);
    return 0;
}
