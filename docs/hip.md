# HIP 后端（backend_hip.c）

目标：HIP C++（`.hip`），AMD CDNA2（MI200 / gfx90a）及后续。

编译 btile：`cc -O2 btile.c btile_lex.c btile_emit.c backend_*.c -o btile`

使用：`./btile -b hip foo.btile -o foo.hip`

生成文件编译：`hipcc -O3 --offload-arch=gfx90a foo.hip -o foo`

---

## 共享内存预算

64 KB LDS per CU（`shared_bytes_limit = 65536`）。

独立 shared tile 生成 `__shared__ __attribute__((aligned(16))) dtype name[R][C]`。  
pool 成员用 pointer-view into char pool（同 PTX / MSL）。

---

## dtype 映射

| btile | HIP |
|-------|-----|
| i8/i16/i32/i64 | char/short/int/long long |
| u8/u16/u32/u64 | unsigned char/.../unsigned long long |
| f16 | `_Float16`（`<hip/hip_fp16.h>`） |
| bf16 | `__bf16` |
| f32 | float |
| f64 | double |

---

## MmaRule（`mma(acc, A, B)` 支持的 dtype 组合）

所有 tile 维度：**M、N 须为 32 的倍数，K 须为 8 的倍数**。

使用 CDNA 内建 mfma intrinsic（非 WMMA API）：

| acc  | A    | B    | intrinsic |
|------|------|------|-----------|
| f32  | f16  | f16  | `__builtin_amdgcn_mfma_f32_32x32x8f16` |
| f32  | bf16 | bf16 | `__builtin_amdgcn_mfma_f32_32x32x8bf16_1k` |
| i32  | i8   | i8   | `__builtin_amdgcn_mfma_i32_32x32x8i8`（CDNA2+） |

A、B **在 mma() 内部直接从 LDS inline 加载**（无 ldmatrix 等价物）。

### Wavefront 与 reg tile 布局

每个 wavefront 有 64 个 lane（`threadIdx.x % 64`），自然分两组：
- `_lg = lane / 32`（高/低 half-wavefront，0 或 1）
- `_ll = lane % 32`

**acc reg tile** → `v16f32 name[M/32][N/32]`

Lane t 的映射（每个 32×32 块）：
```
acc[mi][ni][r]  →  D[mi*32 + t%32][ni*32 + (t/32)*16 + r]
```

**A fragment**（32×8 块，per-lane 4 个 f16）：
```
_af[j]  =  A[mi*32 + _ll][ki*8 + _lg*4 + j]   j = 0..3
```

**B fragment**（8×32 块，per-lane 4 个 f16）：
```
_bf[j]  =  B[ki*8 + _lg*4 + j][ni*32 + _ll]   j = 0..3
```

---

## Statement 原语

| 原语 | 签名 | 生成 | 状态 |
|------|------|------|------|
| `mma` | `(acc, A, B)` | inline LDS 加载 A/B + mfma intrinsic 嵌套循环 | ✓ |
| `barrier` | `()` | `__syncthreads()` | ✓ |
| `fence` | `()` | `__builtin_amdgcn_fence(__ATOMIC_SEQ_CST, "wavefront")` | ✓ |
| `store` | `(ptr, stride, tile)` | 按 lane 公式 scatter 到目标指针（reg tile） | ✓ |
| `load` | `(tile, ptr, stride)` | 按 lane 公式 gather 自源指针（reg tile） | ✓ |
| `async_copy` | `(dst, src, N)` | wavefront-stride 同步 load loop（无真 async；编译器指令调度优化） | ✓ |
| `async_commit` | `()` | 空（HIP 无 commit 模型） | ✓ |
| `async_wait` | `()` / `(N)` | `__syncthreads()` | ✓ |
| `reduce_block` | `(op, scratch, val, out)` | `__shfl_xor` wavefront reduce → shared scratch → cross-wavefront | ✓ |
| `pool` | `(op, axis, result[], tile)` | lane-stride 循环 + `__shfl_xor` 64-lane 规约 | ✓ |
| `gather` | `(tile, ptr, indices, stride)` | `tile[r][c] = ptr[indices[r]*stride+c]`，lane-strided | ✓ |
| `scatter` | `(ptr, indices, stride, tile)` | 逆写回，lane-strided | ✓ |
| `transpose` | `(dst, src)` | `dst[c][r] = src[r][c]`，lane-strided | ✓ |
| `dequant` | `(dst, src, scale)` | element-wise int→f32，lane-strided | ✓ |
| `dequant4` | `(dst, src, scale)` | signed int4 nibble 解包，lane-strided | ✓ |
| `conv_mma` | `(acc, in, wt, sh, sw)` | weight-stationary 外积，lane-strided | ✓ |

**async_copy 注意**：HIP/CDNA 无 `cp.async` 等价指令。`async_copy` 发射同步 wavefront-stride load，依赖编译器指令调度实现计算/访存重叠。真正的 async 需要 GFX-specific DS_WRITE intrinsic。

### pool 细节

64-lane wavefront 规约用 `__shfl_xor` 6 步（mask 32→16→8→4→2→1）完成全波前归约：

```c
for(int __m = 32; __m > 0; __m >>= 1)
    __v = <op_expr>;    // e.g. __v + __shfl_xor(__v, __m)
```

`pool(op, cols, result, tile)`：每个 lane 负责 lane-stride 列，wavefront 内归约到各 lane，结果写 `result[c]`（无 barrier 保证，需外部 `barrier()` 同步）。  
`pool(op, rows, result, tile)`：每行所有列求和，wavefront 内归约，结果写 `result[r]`。

op：`sum`、`max`、`min`。

---

## Expression 原语

| btile | HIP |
|-------|-----|
| `block_x/y/z` | `(int)blockIdx.x/y/z` |
| `thread_x/y/z` | `(int)threadIdx.x/y/z` |
| `simd_lane` | `(int)(threadIdx.x%64)` |
| `simd_group` | `(int)(threadIdx.x/64)` |

---

## FuncPrim（函数调用重写）

HIP 后端**不提供 warp primitive 重写**；用户直接使用 HIP intrinsic：

```btile
// HIP wavefront: 直接写
__shfl_xor(val, mask)
__shfl_down(val, delta)
```

`simd_*` / `simd_*_sync` 系列未映射——HIP 无需 activemask，接口与 PTX/MSL 不同，建议用条件编译区分后端或直接写 HIP 内建函数。

---

## 共享内存 pool 与 at offset

```btile
shared smem[16384];                         // __shared__ __attribute__((aligned(16))) char smem[16384]
shared tile<f16, 64, 32> sA at 0;          // _Float16 (*sA)[32] = (_Float16 (*)[32])(smem + 0)
shared tile<f16, 32, 64> sB at 8192;       // _Float16 (*sB)[64] = ... smem + 8192
```

---

## 典型 GEMM 结构

```btile
// Launch: grid(N/64, M/64), block(256) — 4 wavefronts per CTA
__kernel void gemm(global f16 *A, global f16 *B, global f32 *C,
                   i32 M, i32 N, i32 K, i32 lda, i32 ldb, i32 ldc) {
    i32 bm = block_y() * 64, bn = block_x() * 64;
    i32 tx = thread_x();

    shared smem[16384];
    shared tile<f16, 64, 32> sA at 0;
    shared tile<f16, 32, 64> sB at 8192;
    reg tile<f32, 64, 64> acc = 0;          // v16f32 acc[2][2]

    for (i32 k = 0; k < K; k = k + 32) {
        // 每线程负责 8 个元素的 LDS 填充
        for (i32 e = tx; e < 2048; e = e + 256) {
            i32 r = e / 32, c = e % 32;
            sA[r][c] = A[(bm + r) * lda + (k + c)];
        }
        for (i32 e = tx; e < 2048; e = e + 256) {
            i32 r = e / 64, c = e % 64;
            sB[r][c] = B[(k + r) * ldb + (bn + c)];
        }
        barrier();
        mma(acc, sA, sB);
        barrier();
    }
    store(C + bm * ldc + bn, ldc, acc);
}
```

完整示例见 `examples/gemm_hip.btile`。
