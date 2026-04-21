# btile TODO
## P1 — Benchmark 基础设施

- [x] ARM → `benchmark/gemm_arm.btile` + `benchmark/gemm_arm_driver.c`（pthread, 正确性用独立小矩阵）
- [x] x86 → `benchmark/gemm_x86.btile` + `benchmark/gemm_x86_driver.c`
- [ ] Metal → MPS — 需 macOS host 代码
- [x] PTX → cuBLAS — RTX 4090 验证：correctness OK (err=3.6e-7)，11.7 TFLOPS (7.6% vs cuBLAS)
- [ ] PTX 性能优化：128×128 block tile + 4 warp 分割（需 DSL 支持 warp-local 动态 smem offset）
- [ ] HIP → rocBLAS — 需 HIP host 代码

## P4 — x86 backend

- [x] register spill warning：`R × nV > 14`
- [x] prefetch：`_mm_prefetch(..., _MM_HINT_T0)`
- [ ] f16 支持：`_mm256_cvtph_ps` / `_mm256_fmadd_ps`（AVX2 F16C）
- [ ] int8 VNNI：`_mm256_dpbusds_epi32`（AVXVNNI）
- [ ] AVX-512：`__m512` zmm，SIMD width 16
