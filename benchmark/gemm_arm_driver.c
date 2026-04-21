/* benchmark/gemm_arm_driver.c — ARM NEON GEMM benchmark driver.
 *
 * Compile:
 *   ./btile -b arm benchmark/gemm_arm.btile -o benchmark/gemm_arm_kernel.c
 *   cc -O3 -march=native benchmark/gemm_arm_driver.c benchmark/gemm_arm_kernel.c \
 *      -o benchmark/gemm_arm [-framework Accelerate | -lopenblas]
 *
 * Usage:  ./benchmark/gemm_arm [M N K nrep]
 *   Defaults: M=1024, N=1024, K=1024, nrep=5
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

/* ---- reference: naive triple loop ---- */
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
    int gx = (a->N + 31) / 32;   /* N / 32 blocks */
    int gy = (a->M + 7)  / 8;    /* M / 8  blocks */
    gemm(a->A, a->B, a->C, a->M, a->N, a->K, gx, gy, 1, a->tid, a->nthr);
    return NULL;
}

int main(int argc, char **argv) {
    int M = 1024, N = 1024, K = 1024, nrep = 5;
    int nthr = 4;
    if (argc > 1) M    = atoi(argv[1]);
    if (argc > 2) N    = atoi(argv[2]);
    if (argc > 3) K    = atoi(argv[3]);
    if (argc > 4) nrep = atoi(argv[4]);
    if (argc > 5) nthr = atoi(argv[5]);

    size_t szA = (size_t)M * K, szB = (size_t)K * N, szC = (size_t)M * N;
    float *A    = malloc(szA * sizeof(float));
    float *B    = malloc(szB * sizeof(float));
    float *C    = calloc(szC, sizeof(float));
    float *Cref = calloc(szC, sizeof(float));

    srand(42);
    for (size_t i = 0; i < szA; i++) A[i] = (float)rand() / RAND_MAX - 0.5f;
    for (size_t i = 0; i < szB; i++) B[i] = (float)rand() / RAND_MAX - 0.5f;

    /* Correctness check with dedicated small matrices (tile-aligned strides). */
    int Mc = 8, Nc = 32, Kc = 32;
    float *cA = malloc((size_t)Mc * Kc * sizeof(float));
    float *cB = malloc((size_t)Kc * Nc * sizeof(float));
    float *cC = calloc((size_t)Mc * Nc, sizeof(float));
    float *cR = calloc((size_t)Mc * Nc, sizeof(float));
    for (int i = 0; i < Mc * Kc; i++) cA[i] = (float)rand() / RAND_MAX - 0.5f;
    for (int i = 0; i < Kc * Nc; i++) cB[i] = (float)rand() / RAND_MAX - 0.5f;
    ref_gemm(cA, cB, cR, Mc, Nc, Kc);
    {
        int gx = (Nc + 31) / 32, gy = (Mc + 7) / 8;
        gemm(cA, cB, cC, Mc, Nc, Kc, gx, gy, 1, 0, 1);
    }
    float max_err = 0;
    for (int i = 0; i < Mc * Nc; i++) {
        float err = fabsf(cC[i] - cR[i]);
        if (err > max_err) max_err = err;
    }
    free(cA); free(cB); free(cC); free(cR);
    printf("Correctness (M=%d N=%d K=%d): max_err=%.2e %s\n",
           Mc, Nc, Kc, max_err, max_err < 1e-3f ? "OK" : "FAIL");
    if (max_err >= 1e-3f) { free(A); free(B); free(C); free(Cref); return 1; }

    /* Warm-up */
    pthread_t threads[64];
    ThreadArg args[64];
    memset(C, 0, szC * sizeof(float));
    for (int t = 0; t < nthr; t++) {
        args[t] = (ThreadArg){A, B, C, M, N, K, t, nthr};
        pthread_create(&threads[t], NULL, thread_fn, &args[t]);
    }
    for (int t = 0; t < nthr; t++) pthread_join(threads[t], NULL);

    /* Timed runs */
    double best_gflops = 0;
    for (int r = 0; r < nrep; r++) {
        memset(C, 0, szC * sizeof(float));
        double t0 = now_s();
        for (int t = 0; t < nthr; t++) {
            args[t] = (ThreadArg){A, B, C, M, N, K, t, nthr};
            pthread_create(&threads[t], NULL, thread_fn, &args[t]);
        }
        for (int t = 0; t < nthr; t++) pthread_join(threads[t], NULL);
        double elapsed = now_s() - t0;
        double gflops = 2.0 * M * N * K / elapsed * 1e-9;
        if (gflops > best_gflops) best_gflops = gflops;
    }

    printf("btile/arm  M=%d N=%d K=%d nthr=%d  %.2f GFLOPS\n",
           M, N, K, nthr, best_gflops);

    free(A); free(B); free(C); free(Cref);
    return 0;
}
