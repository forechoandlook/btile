# ARM 后端（backend_arm.c）

目标：C + ARM NEON intrinsic，`-O3 -march=native` 编译。  
验证平台：Apple M 系列（ARMv8.2+，支持 `vaddvq_f32` / `vmaxvq_f32`）。

编译 btile：`cc -O2 btile.c backend_msl.c backend_ptx.c backend_x86.c backend_arm.c -o btile`

使用：`./btile -b arm foo.btile -o foo.c`

生成文件编译：`cc -O3 -march=native foo.c -o foo`

---

## 线程模型

与 x86 后端完全相同的 **tid / nthr** 模型：

```c
void kernel(float *A, ..., int gx, int gy, int gz, int tid, int nthr) {
    for (int _i = tid; _i < gx * gy * gz; _i += nthr) {
        int _bx = _i % gx;
        int _by = (_i / gx) % gy;
        int _bz = _i / (gx * gy);
        // kernel body
    }
}
```

---

## 共享内存预算

`shared_bytes_limit = 512 * 1024`（栈预算提示）。

`shared tile` → 栈上数组，`__attribute__((aligned(16)))`。

---

## dtype 映射

| btile | C |
|-------|---|
| i8/i16/i32/i64 | int8_t/int16_t/int32_t/int64_t |
| u8/u16/u32/u64 | uint8_t/.../uint64_t |
| f16 | \_\_fp16（GCC/Clang ARM 扩展） |
| f32 | float |
| f64 | double |

---

## reg tile 布局

| dtype | C 类型 | 列对齐 | 示例声明 |
|-------|--------|--------|---------|
| f32   | `float32x4_t name[M][N/4]` | N % 4 == 0 | `reg tile<f32, 8, 32> acc` |
| f16   | `float16x8_t name[M][N/8]` | N % 8 == 0 | `reg tile<f16, 4, 32> acc`（ARMv8.2-FP16） |
| i32   | `int32x4_t   name[M][N/4]` | N % 4 == 0 | `reg tile<i32, 4, 16> acc`（int8 SDOT 累加） |

**Spill warning**：`R × (N / simd_w) > 28` 时编译期打印 stderr 警告（NEON 有 32 个 V 寄存器，留 4 个给临时值）。

---

## MmaRule（`mma(acc, A, B)` 支持的 dtype 组合）

| acc  | A    | B    | 要求 | 指令 | 平台 |
|------|------|------|------|------|------|
| f32  | f32  | f32  | N % 4 == 0 | `vdupq_n_f32` + `vfmaq_f32` | baseline |
| f16  | f16  | f16  | N % 8 == 0 | `vdupq_n_f16` + `vfmaq_f16` | ARMv8.2-FP16，M1+ |
| f32  | f16  | f16  | N % 8 == 0，K 任意 | `vfmlalq_low/high_f16`，8-lane B 提升 | ARMv8.2-FHM，M1+ |
| i32  | i8   | i8   | M%2==0，K%8==0，N%4==0 | `vmmlaq_s32` 2×8×2 块，B 8×2 转置 | ARMv8-I8MM，M1+ |
| f32  | bf16 | bf16 | M%2==0，K%4==0，N%4==0 | `vbfmmlaq_f32` 2×4×2 块，B 4×2 转置 | ARMv8.6-BF16，M2+ |

**SMMLA/BFMMLA 布局说明**：这两者输出 2×2 int32/f32 块存入单个向量（`[r00,r01,r10,r11]`）。
emitter 将每个 acc 向量（覆盖 4 列）拆成两次调用（列 0,1 和列 2,3），用 `vcombine(vget_low(r0),vget_low(r1))` 重组回行主序。
`#pragma clang attribute` 在 preamble 中自动启用 `fp16fml,i8mm,bf16`，不需要手动加 `__attribute__((target(...)))`。

展开模式（f32/f16 outer-product，B 在 ki 外层 hoist）：

```c
for (ki) {
    T __b[nV];
    for (ni) __b[ni] = vld1q_*(B[ki] + ni*simd_w);   // once per ki
    for (mi) {
        T _a = vdupq_n_*(A[mi][ki]);
        for (ni) acc[mi][ni] = vfmaq_*( acc[mi][ni], _a, __b[ni] );
    }
}
```

---

## Statement 原语

| 原语 | 签名 | 生成 | 状态 |
|------|------|------|------|
| `mma` | `(acc, A, B)` | dtype dispatch：f32/f16 outer-product；i32 SDOT | ✓ |
| `barrier` | `()` | 空（单线程 per block） | ✓ |
| `fence` | `()` | `__dmb(sy)` | ✓ |
| `store` | `(ptr, stride, tile)` | `vst1q_*` 循环（dtype-aware） | ✓ |
| `load` | `(tile, ptr, stride)` | `vld1q_*` 循环（dtype-aware） | ✓ |
| `prefetch` | `(ptr)` | `__builtin_prefetch(ptr, 0, 3)` | ✓ |
| `pool` | `(op, axis, result[], tile)` | NEON 向量累加 + `vaddvq_f32`/`vmaxvq_f32`/`vminvq_f32` | ✓ f32 only |
| `gather` | `(tile, ptr, indices, stride)` | 标量索引循环 | ✓ |
| `scatter` | `(ptr, indices, stride, tile)` | 标量索引循环 | ✓ |
| `transpose` | `(dst, src)` | f32 4×4 NEON 块（`vtrnq_f32` + `vcombine`）；非 f32 或非 4 倍数走标量 fallback | ✓ |
| `dequant` | `(dst_f32, src_i8, scale)` | 标量循环 | ✓ |
| `dequant4` | `(dst_f32, src_u8, scale)` | 标量循环 | ✓ |
| `conv_mma` | `(acc, patch, wt, sh, sw)` | 标量循环 | ✓ |
| `async_copy` | — | 不支持（CPU backend 无需异步） | ✗ |
| `reduce_block` | — | 不支持 | ✗ |

### pool 水平规约（cols 轴，ARMv8.1+ 原语）

```c
float32x4_t vacc = vdupq_n_f32(0.0f);
for (v) vacc = vaddq_f32(vacc, vld1q_f32(&tile[r][v*4]));
result[r] = vaddvq_f32(vacc);   // 4 lanes → 1 scalar
```

`vaddvq_f32` / `vmaxvq_f32` / `vminvq_f32` 均要求 ARMv8.1+（Apple M1/M2/M3 均支持）。

---

## Expression 原语

| btile | C |
|-------|---|
| `block_x/y/z` | `_bx/_by/_bz`（外层循环变量） |
| `thread_x/y/z` | `0` |
| `simd_lane` | `0` |
| `simd_group` | `0` |

---

## 共享内存 pool 与 at offset

```btile
shared smem[8192];
shared tile<f32, 32, 32> sA at 0;
shared tile<f32, 32, 32> sB at 4096;
```

生成：

```c
__attribute__((aligned(16))) char smem[8192];
float (*sA)[32] = (float (*)[32])((char*)smem + 0);
float (*sB)[32] = (float (*)[32])((char*)smem + 4096);
```
