# btile 性能合约

每个原语在每个后端的实现机制、维度约束、寄存器限制和预期吞吐。

---

## mma(acc, A, B)

### Metal (MSL)

**机制**：`simdgroup_multiply_accumulate`，8×8 片段粒度。  
**循环顺序**：`ki × mi`（外两层），`ni`（内层）。A 片段在 ni 循环外 load（节省 nC 次 A load）。B 用 `transpose_matrix=true` load，支持 B 行优先存储。  
**约束**：所有维度须为 8 的倍数。共享内存 B 必须行优先（btile 默认布局）。  
**寄存器**：`simdgroup_float8x8 acc[nR][nC]`。Apple M1 约 128 个矩阵寄存器上限。  
**吞吐**：M1 GPU 单 simdgroup ≈ 1 TFLOPS（f32），f16 翻倍。

### CUDA/PTX

**机制**：`mma.sync.aligned.m16n8k16`（sm_80+），ldmatrix x4 + x4.trans。  
**循环顺序**：`mi × ni × ki`（三层展开）。B 用单次 x4.trans 加载（每 ki-iter 只 1 条 ldmatrix）。  
**约束**：所有维度须为 16 的倍数。  
**寄存器**：`float acc[nR][nC][2][4]`，255 虚拟寄存器上限（nvcc 超限报错）。  
**吞吐**：RTX 4090 单 warp 约 260 TFLOPS（f16 tensor core 理论）。

### ARM NEON

**机制**：outer-product 微内核，hoist B 向量加载到 mi 循环外。  
- f32：`vdupq_n_f32` + `vfmaq_f32`  
- f16：`vdupq_n_f16` + `vfmaq_f16`（ARMv8.2-FP16，M1+）  
- i32/i8：SDOT 4×4 块，`vdotq_s32`（ARMv8.2-DotProd，M1+）  

**约束**：  
- f32：N 须为 4 的倍数；reg tile R×(N/4) ≤ 28 无 spill。  
- f16：N 须为 8 的倍数；reg tile R×(N/8) ≤ 28 无 spill。  
- i32/i8：N 须为 4 的倍数，K 须为 4 的倍数；B 在 emitter 内在线转置（4×4 块）。  

**寄存器**：NEON 共 32 个 128-bit V 寄存器；超过 28 个将 spill 到栈（编译时 warning）。  
**吞吐**：M3 Firestorm 单核 f32 ≈ 50 GFLOPS，f16 ≈ 100 GFLOPS（理论峰值 ~150）。

### x86 AVX2

**机制**：outer-product 微内核，hoist B YMM 加载到 mi 循环外。  
`_mm256_set1_ps` + `_mm256_fmadd_ps`。  
**约束**：N 须为 8 的倍数；reg tile R×(N/8) ≤ 14 无 spill（16 YMM 中 2 个留给临时值）。  
**寄存器**：超过 14 个 YMM 将 spill（编译时 warning）。  
**吞吐**：AMD Zen4 单核 f32 ≈ 64 GFLOPS（4-wide FMA × 2 ports × 8-wide SIMD）。

### AMD CDNA2 (HIP)

**机制**：`__builtin_amdgcn_mfma_f32_32x32x8f16/bf16`。A/B 从 LDS 内联加载（无 ldmatrix 等价物）。  
**约束**：acc M/N 须为 32 的倍数，K 须为 8 的倍数。  
**寄存器**：`v16f32 acc[nM][nN]`，每个 VGPRset 128 个 VGPR 上限。  
**吞吐**：MI300X 单 WGP 约 1.5 PFLOPS（fp16 mfma 理论）。

---

## store(ptr, stride, tile) / load(tile, ptr, stride)

| 后端 | 实现 | 备注 |
|------|------|------|
| Metal | `simdgroup_store/load` | 8 行 × (8 列/片段) |
| PTX | `st.global.v2` / `ld.global.v2` packed float2 | 每次写 2 个 f32 |
| ARM f32 | `vst1q_f32` / `vld1q_f32` | 4 个 f32/次 |
| ARM f16 | `vst1q_f16` / `vld1q_f16` | 8 个 f16/次 |
| x86 | `_mm256_storeu_ps` / `_mm256_loadu_ps` | 8 个 f32/次 |
| HIP | 标量循环（lane-stride scatter/gather） | 编译器可向量化 |

---

## barrier() / fence()

| 后端 | barrier | fence |
|------|---------|-------|
| Metal | `threadgroup_barrier(mem_flags::mem_threadgroup)` | `simdgroup_barrier(...)` |
| PTX | `__syncthreads()` | `__syncwarp()` |
| ARM | no-op（单线程 block） | `__dmb(sy)` |
| x86 | no-op（单线程 block） | `_mm_sfence()` |
| HIP | `__syncthreads()` | `__builtin_amdgcn_fence(...)` |

---

## async_copy / async_commit / async_wait

| 后端 | 机制 | 说明 |
|------|------|------|
| PTX | `cp.async.ca.shared.global` + `cp.async.commit_group` + `cp.async.wait_group N` | 真异步，软件流水线 |
| Metal | `simdgroup_async_copy` + `simdgroup_async_copy_wait` | Metal 3+（M2/A16+），每 kernel 单事件 |
| HIP | wavefront-stride 同步 load loop | 无真 async，编译器指令调度优化 |
| ARM/x86 | 不支持 | CPU backend 无需异步 |

---

## reduce_block(op, scratch, val, out)

| 后端 | 机制 | 约束 |
|------|------|------|
| Metal | `simd_sum/max/min` + threadgroup scratch + 2× `threadgroup_barrier` | scratch 行 ≤ simdgroup 数 |
| PTX | `__reduce_add/max/min_sync` + shared scratch + 2× `__syncthreads` | scratch 行 ≤ 32（warp 数） |
| HIP | `__shfl_xor` wavefront-reduce + shared scratch + `__syncthreads` | scratch 行 ≤ 64（wavefront 数） |
| ARM/x86 | 不支持 | — |

---

## pool(op, axis, result, tile)

**机制**：所有后端均支持，GPU 用 SIMD-lane stride，CPU 用密集向量循环（`-O3` 自动向量化）。  
**约束**：CPU 后端（ARM/x86）tile 仅支持 f32 dtype；列数须为 SIMD 宽度的倍数（ARM: 4，x86: 8）。

---

## 元素级原语（gather/scatter/transpose/dequant/dequant4/conv_mma）

在 `btile_emit.c` 实现一份，所有后端共用。  
GPU：`lane_expr` stride 循环；CPU：密集循环，`-O3` 向量化。  
无额外维度约束（除各后端基础对齐要求）。
