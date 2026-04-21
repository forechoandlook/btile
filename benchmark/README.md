# btile Benchmark 套件

每个后端的标准 GEMM 驱动，编译生成代码 → 运行 → 打印 GFLOPS，并对比参考实现。

## 构建流程

```
btile                       生成内核 C/HIP/Metal 源
cc / nvcc / hipcc / metal   编译为可执行文件
./benchmark/gemm_XXX        运行并输出 GFLOPS + 最大绝对误差
```

## 各后端

| 文件 | 后端 | 参考实现 | 构建命令 |
|------|------|----------|----------|
| `gemm_arm.btile` + `gemm_arm_driver.c` | ARM NEON f32 | Accelerate cblas / OpenBLAS | 见文件头 |
| `gemm_msl.btile` + `gemm_msl_driver.metal` | Metal f16→f32 | MPSMatrixMultiplication | 见文件头 |
| `gemm_ptx.btile` | CUDA f16→f32 | cuBLAS cublasGemmEx | 见文件头 |
| `gemm_x86.btile` + `gemm_x86_driver.c` (TODO) | x86 AVX2 f32 | OpenBLAS / MKL | 见文件头 |
| `gemm_hip.btile` | HIP CDNA2 f16→f32 | rocBLAS rocblas_gemm_ex | 见文件头 |

## 预期性能目标

| 后端 | 硬件 | f32 GFLOPS | 备注 |
|------|------|-----------|------|
| ARM | Apple M3 (Firestorm) | 120–160 | 4P核，OpenBLAS ≈200 |
| Metal | M3 GPU (10核) | 5000–8000 | MPS f32 ≈10000 |
| CUDA | RTX 4090 | 60000–80000 | cuBLAS f16 ≈165000 |
| x86 | AMD Zen4 / Intel ADL | 200–400 | MKL ≈800 |
| HIP | MI300X | 40000–60000 | rocBLAS f16 ≈383000 |

## 运行 ARM benchmark

```bash
# 生成内核
./btile -b arm benchmark/gemm_arm.btile -o benchmark/gemm_arm_kernel.c

# 编译 (macOS + Accelerate)
cc -O3 -march=native \
   benchmark/gemm_arm_driver.c benchmark/gemm_arm_kernel.c \
   -o benchmark/gemm_arm -lpthread -lm

# 运行 (M=1024, N=1024, K=1024, 5 reps, 4 threads)
./benchmark/gemm_arm 1024 1024 1024 5 4
```

预期输出示例：
```
btile/arm  M=1024 N=1024 K=1024 nthr=4  92.34 GFLOPS  max_err=2.13e-05
```
