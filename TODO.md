# btile TODO
## P1 — Benchmark 基础设施
- [ ] Metal → MPS — 需 macOS host 代码
## P4 — x86 backend
- [ ] f16 支持：`_mm256_cvtph_ps` / `_mm256_fmadd_ps`（AVX2 F16C）
- [ ] int8 VNNI：`_mm256_dpbusds_epi32`（AVXVNNI）
- [ ] AVX-512：`__m512` zmm，SIMD width 16

- dsl 扩展: warp specialization（两个 warp 只做 load，其他 warp 做 compute，divergent execution)
- 补 Metal 的 benchmark driver 
- 验证 HIP 后端（AMD 机器 benchmark）