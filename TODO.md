# btile TODO

## P0 — 正确性 bug

- [ ] Metal mma 循环顺序：`backend_msl.c:181` `mi×ni×ki` → `ki×mi×ni`，A fragment 提到 ni 外面
- [ ] ARM reg tile spill warning：`backend_arm.c:arm_tile_reg_decl` 中 `R × nV > 28` 时 warn
- [ ] `arm_emit_mma` 接入 MmaRule 表：加 `find_mma_rule()` 调用，让 `mma_fn` 字段有意义

## P1 — Benchmark 基础设施

每个 backend 写标准 GEMM driver（编译生成代码 → 跑 → 打印 GFLOPS），对比参考实现：

- [ ] ARM → BLIS / Accelerate
- [ ] Metal → MPS (MPSMatrixMultiplication)
- [ ] PTX → cuBLAS
- [ ] x86 → OpenBLAS / MKL
- [ ] HIP → rocBLAS

## P2 — ARM backend

### 缺失指令

- [ ] f16 reg tile：`float16x8_t` + `vfmaq_f16`（M1+，ARMv8.2-FP16）
- [ ] f16×f16→f32 mixed-precision mma：`vfmlalq_lo/hi_f32`（M1+，ARMv8.2-FHM）
- [ ] int8 SDOT：`vdotq_s32`，dequant 热路径改用此指令（M1+，ARMv8.2-DotProd）
- [ ] int8 SMMLA：`vsmmla`，比 SDOT 更高效（M1+，ARMv8-I8MM）
- [ ] bf16 BFMMLA：`vbfmmlaq_f32`（M2+，ARMv8.6）
- [ ] transpose 加速：`vtrn1q_f32` / `vzip1q_f32` 替代标量循环（AArch64 baseline）
- [ ] prefetch 原语：`__builtin_prefetch`

### 结构性问题

- [ ] `arm_emit_mma` 加 dtype dispatch（f32 / f16 / int8 走不同 intrinsic 路径）
- [ ] 考虑换 BLIS GEBP 微内核结构（4 A 寄存器 + 12 C 寄存器），彻底解决大 tile spill
- [ ] pipeline 数组支持（目前直接 die）

## P3 — Metal backend

- [ ] `async_copy` 原语：Metal 3+ threadgroup async load，实现 compute/memory 重叠
- [ ] `shared_bytes_limit` 可配置：目前写死 32KB，M3 可到 64KB
- [ ] `simdgroup_load` transpose 参数：B tile 用 `transpose_matrix=true`，省一次显式 transpose
- [ ] 软件流水线（依赖 async_copy）

## P4 — x86 backend

ARM 做完后对照移植：

- [ ] register spill warning：`R × nV > 14`（AVX2 有 16 个 ymm，留 2 个给临时）
- [ ] f16 支持：`_mm256_cvtph_ps` / `_mm256_fmadd_ps`，或 AVX-512 FP16
- [ ] int8 VNNI：`_mm256_dpbusds_epi32`（AVXVNNI / AVX-512 VNNI）
- [ ] AVX-512 支持：zmm 寄存器，SIMD width 16
- [ ] prefetch：`_mm_prefetch`

## P5 — HIP backend

- [ ] `async_copy` / `async_commit` / `async_wait`
- [ ] bf16 mma rule：`mfma_f32_32x32x4bf16`
- [ ] int8 mma rule：`mfma_i32_32x32x8i8`
- [ ] `reduce_block` 原语（目前只有 MSL / PTX 有）

## P6 — 文档

- [ ] `docs/performance_contract.md`：每个原语在每个后端的实现机制、维度约束、寄存器限制、预期吞吐
- [ ] `docs/tile_sizing_guide.md`：各后端安全 tile 大小上限与计算公式
- [ ] 各 `docs/*.md` 补充"即将支持 / 不支持"列

---

## 执行顺序

```
P0（bug）→ P1（benchmark）→ P2 / P3 并行 → P4 / P5 → P6
```

P1 的数字决定 P2 / P3 改哪里先改。
