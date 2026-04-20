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

`reg tile<f32, M, N>` → `float32x4_t name[M][N/4]`

- N 须为 4 的倍数（NEON 128-bit / 4-byte = 4 lanes）
- 当前仅支持 f32

---

## MmaRule（`mma(acc, A, B)` 支持的 dtype 组合）

| acc | A | B | 展开方式 |
|-----|---|---|---------|
| f32 | f32 | f32 | `vdupq_n_f32` broadcast + `vfmaq_f32` 循环 |

展开模式（outer-product，B 在 ki 外层 hoist；vfmaq_f32 参数序：acc, a, b → acc + a×b）：

```c
for (ki) {
    float32x4_t __b[nV];
    for (ni) __b[ni] = vld1q_f32(&B[ki][ni*4]);   // once per ki
    for (mi) {
        float32x4_t _a = vdupq_n_f32(A[mi][ki]);
        for (ni)
            acc[mi][ni] = vfmaq_f32(acc[mi][ni], _a, __b[ni]);
    }
}
```

B 向量被 M 行 mi 复用，load 次数从 `M × K × nV` 降到 `K × nV`。小 nV 时 Clang 会把 `__b[]` 分配到 NEON 寄存器。

---

## Statement 原语

| 原语 | 签名 | 生成 |
|------|------|------|
| `mma` | `(acc, A, B)` | `vdupq_n_f32` broadcast + `vfmaq_f32` 循环 |
| `barrier` | `()` | 空（单线程 per block） |
| `fence` | `()` | `__dmb(sy)` |
| `store` | `(ptr, stride, tile)` | `vst1q_f32` 循环 |
| `load` | `(tile, ptr, stride)` | `vld1q_f32` 循环 |
| `pool` | `(op, axis, result[], tile)` | NEON 向量累加 + `vaddvq_f32`/`vmaxvq_f32`/`vminvq_f32` |
| `gather` | `(tile, ptr, indices, stride)` | 标量索引循环 |
| `scatter` | `(ptr, indices, stride, tile)` | 标量索引循环 |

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
