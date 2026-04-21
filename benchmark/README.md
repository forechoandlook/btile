# btile Benchmark 套件

每个后端一个标准 GEMM 驱动，编译生成代码 → 运行 → 打印 GFLOPS，对比参考实现。

## 构建

```
./btile                       前端（cc -O2 *.c -o btile）
btile -b <backend> src -o out 生成内核
cc / nvcc / hipcc / metal     编译二进制
./benchmark/...               运行，输出 GFLOPS + 最大误差
```

## 各后端基准

| .btile | 后端 | 参考实现 | 驱动 |
|------|------|----------|----------|
| `gemm_arm.btile` | ARM NEON f32 | Accelerate/OpenBLAS | `gemm_arm_driver.c` |
| `gemm_msl.btile` | Metal f16→f32 | MPSMatrixMultiplication | `gemm_msl_driver.metal` |
| `gemm_ptx.btile` | CUDA f16→f32 | cuBLAS cublasGemmEx | `gemm_ptx_driver.cu` 或 `bench_ptx.cu` |
| `gemm_hip.btile` | AMD CDNA mfma | rocBLAS | (todo) |
| `gemm_x86.btile` | x86 AVX2 f32 | OpenBLAS/MKL | `gemm_x86_driver.c` |

## Stats 输出

每次 `btile` 编译时都把 kernel 统计打到 stderr：

```
$ btile -b ptx benchmark/gemm_128x64_8w_db_ptx.btile -o k.cu
btile [ptx] kernel 'gemm': smem=49152 reg=4096B/thr mma=2(R1,K4,C4) \
    ldA=8 OK ldB=32 OK async_copy=6x(16B)
```

ldA/ldB 后的 `OK` 表示加载次数恰好是理论最小（mma 循环结构没冗余）；
若显示 `!`，说明 emitter 有冗余 ldmatrix（典型 silent 性能 bug）。

## PTX 优化结果（RTX 4090, M=N=K=4096）

| 版本 | TFLOPS | vs cuBLAS |
|------|--------|-----------|
| `gemm_ptx.btile` 教学最简版 | — | 参考 |
| `gemm_128x64_8w_db_ptx.btile` 最优版 | **132** | **86.5%** |

## 通用 PTX 基准 harness

`bench_ptx.cu` 避免为每个 PTX 内核单独写 driver。按 CLI 参数启动：

```
nvcc -arch=sm_89 -O3 --use_fast_math \
    benchmark/bench_ptx.cu benchmark/YOUR_kernel.cu -lcublas -o bench

./bench --bm 128 --bn 64 --block 256 --smem 49152 \
        [--M 4096 --N 4096 --K 4096 --nrep 10]
```

smem 大小见生成的 `_kernel.cu` 顶部注释 `/* BTILE_SMEM_BYTES=N ... */`。
