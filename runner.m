/* runner.m — v0.1 Metal validator for btile output.
 *
 *   clang -fobjc-arc -framework Foundation -framework Metal -o runner runner.m
 *   ./runner [-f16] [-e ENTRY] shader.metal [M N K]
 *
 * Compiles the emitted .metal source at runtime, dispatches the
 * kernel on deterministic data, and diffs against a CPU reference.
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

typedef _Float16 f16;

static NSString *slurp_utf8(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    char *buf = (char *)malloc(n + 1);
    if (fread(buf, 1, n, f) != (size_t)n) { fprintf(stderr, "read failed\n"); exit(1); }
    buf[n] = 0; fclose(f);
    return [[NSString alloc] initWithBytesNoCopy:buf length:n
                                        encoding:NSUTF8StringEncoding freeWhenDone:YES];
}

static void die_err(NSError *err, const char *what) {
    fprintf(stderr, "%s: %s\n", what,
            err.localizedDescription.UTF8String ?: "(no description)");
    exit(1);
}

static float genA(int i) { return (float)((i * 17 + 3) % 7) / 7.0f; }
static float genB(int i) { return (float)((i * 13 + 5) % 11) / 11.0f; }

int main(int argc, char **argv) {
    int M = 64, N = 64, K = 64;
    int use_f16 = 0;
    int tile = 8;
    const char *entry = NULL;
    const char *shader_path = NULL;
    int pos_idx = 0;

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-f16")) { use_f16 = 1; }
        else if (!strcmp(argv[i], "-e") && i + 1 < argc) { entry = argv[++i]; }
        else if (!strcmp(argv[i], "-tile") && i + 1 < argc) { tile = atoi(argv[++i]); }
        else if (argv[i][0] == '-') { fprintf(stderr, "unknown flag: %s\n", argv[i]); return 1; }
        else {
            switch (pos_idx++) {
            case 0: shader_path = argv[i]; break;
            case 1: M = atoi(argv[i]);    break;
            case 2: N = atoi(argv[i]);    break;
            case 3: K = atoi(argv[i]);    break;
            default: fprintf(stderr, "unexpected arg: %s\n", argv[i]); return 1;
            }
        }
    }
    if (!shader_path) {
        fprintf(stderr, "usage: runner [-f16] [-tile SZ] [-e ENTRY] shader.metal [M N K]\n"); return 1;
    }
    if (!entry) entry = use_f16 ? "gemm_f16" : "gemm";
    if (M % tile || N % tile || K % 8) { fprintf(stderr, "M,N must be multiples of tile(%d), K of 8\n", tile); return 1; }

    size_t elem = use_f16 ? sizeof(f16) : sizeof(float);

    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { fprintf(stderr, "no MTLDevice\n"); return 1; }
        printf("device: %s  dtype: %s  entry: %s\n",
               dev.name.UTF8String, use_f16 ? "f16" : "f32", entry);

        NSString *src = slurp_utf8(shader_path);
        NSError *err = nil;
        MTLCompileOptions *opts = [MTLCompileOptions new];
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
        if (!lib) die_err(err, "newLibraryWithSource");

        id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:entry]];
        if (!fn) { fprintf(stderr, "function '%s' not found\n", entry); return 1; }
        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) die_err(err, "newComputePipelineState");

        size_t A_sz = (size_t)M * K * elem;
        size_t B_sz = (size_t)K * N * elem;
        size_t C_sz = (size_t)M * N * elem;
        id<MTLBuffer> bA = [dev newBufferWithLength:A_sz options:MTLResourceStorageModeShared];
        id<MTLBuffer> bB = [dev newBufferWithLength:B_sz options:MTLResourceStorageModeShared];
        id<MTLBuffer> bC = [dev newBufferWithLength:C_sz options:MTLResourceStorageModeShared];

        if (use_f16) {
            f16 *A = (f16 *)bA.contents, *B = (f16 *)bB.contents, *C = (f16 *)bC.contents;
            for (int i = 0; i < M * K; i++) A[i] = (f16)genA(i);
            for (int i = 0; i < K * N; i++) B[i] = (f16)genB(i);
            memset(C, 0, C_sz);
        } else {
            float *A = (float *)bA.contents, *B = (float *)bB.contents, *C = (float *)bC.contents;
            for (int i = 0; i < M * K; i++) A[i] = genA(i);
            for (int i = 0; i < K * N; i++) B[i] = genB(i);
            memset(C, 0, C_sz);
        }

        id<MTLCommandQueue> q = [dev newCommandQueue];

        /* Warmup + timed iterations for stable GFLOPS. */
        int warmup = 2, iters = 10;
        double best = 1e30;
        for (int it = -warmup; it < iters; it++) {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:bA offset:0 atIndex:0];
            [enc setBuffer:bB offset:0 atIndex:1];
            [enc setBuffer:bC offset:0 atIndex:2];
            [enc setBytes:&M length:sizeof(int) atIndex:3];
            [enc setBytes:&N length:sizeof(int) atIndex:4];
            [enc setBytes:&K length:sizeof(int) atIndex:5];
            MTLSize grid = MTLSizeMake(N / tile, M / tile, 1);
            MTLSize tg   = MTLSizeMake(32, 1, 1);
            [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error) die_err(cb.error, "gpu");
            double dur = cb.GPUEndTime - cb.GPUStartTime;
            if (it >= 0 && dur < best) best = dur;
        }
        double flops = 2.0 * (double)M * (double)N * (double)K;
        printf("tile=%d  best=%.3f ms  %.1f GFLOPS\n", tile, best * 1e3, flops / best / 1e9);

        /* CPU reference, matching GPU accumulator width. */
        float max_err = 0.0f, max_abs = 0.0f;
        for (int i = 0; i < M; i++) {
            for (int j = 0; j < N; j++) {
                float ref;
                if (use_f16) {
                    f16 *A = (f16 *)bA.contents, *B = (f16 *)bB.contents, *C = (f16 *)bC.contents;
                    f16 sum = (f16)0;
                    for (int k = 0; k < K; k++) sum += A[i*K+k] * B[k*N+j];
                    ref = (float)sum;
                    float e = fabsf(ref - (float)C[i*N+j]);
                    if (e > max_err) max_err = e;
                } else {
                    float *A = (float *)bA.contents, *B = (float *)bB.contents, *C = (float *)bC.contents;
                    float sum = 0;
                    for (int k = 0; k < K; k++) sum += A[i*K+k] * B[k*N+j];
                    ref = sum;
                    float e = fabsf(ref - C[i*N+j]);
                    if (e > max_err) max_err = e;
                }
                if (fabsf(ref) > max_abs) max_abs = fabsf(ref);
            }
        }
        float rel = max_err / (max_abs + 1e-12f);
        printf("M=%d N=%d K=%d  max_abs_err=%.6g  max_ref=%.6g  rel=%.3g\n",
               M, N, K, max_err, max_abs, rel);
        /* f16 has coarser epsilon; allow ~0.5% relative. */
        float tol = use_f16 ? 5e-3f : 1e-3f;
        return rel < tol ? 0 : 2;
    }
}
