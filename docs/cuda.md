# CUDA 后端（backend_ptx.c）

目标：CUDA C（`.cu`），sm_89（RTX 4090 Ada Lovelace）。inline PTX tensor core，无 wmma API。

编译：`cc -O2 btile.c backend_msl.c backend_ptx.c -o btile`

使用：`./btile -b ptx foo.btile -o foo.cu`

生成文件 编译：`nvcc -arch=sm_89 -O3 --use_fast_math foo.cu -o foo.cubin`

---

## 共享内存预算

48 KB per block（`shared_bytes_limit = 49152`，sm_89 默认上限）。

独立 shared tile 自动加 `alignas(16)`，pool 加 `alignas(16)`。

---

## dtype 映射

| btile | CUDA |
|-------|------|
| i8/i16/i32/i64 | char/short/int/long long |
| u8/u16/u32/u64 | unsigned char/.../unsigned long long |
| f16 | half（`cuda_fp16.h`） |
| bf16 | nv_bfloat16（`cuda_bf16.h`） |
| f32 | float |
| f64 | double |

---

## MmaRule（`mma(acc, A, B)` 支持的 dtype 组合）

所有 tile 维度必须是 **16 的倍数**。内部使用 `mma.sync.aligned.m16n8k16` inline PTX。

| acc  | A    | B    | PTX 指令 |
|------|------|------|----------|
| f32  | f16  | f16  | `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` |
| f16  | f16  | f16  | `mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16` |
| f32  | bf16 | bf16 | `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` |

### 寄存器布局

reg tile 存为 `float name[nR][nC][2][4]`：
- `[nR][nC]`：逻辑 16×16 block 网格
- `[2]`：每个 16 列组的两个 m16n8 half-block
- `[4]`：每 lane 每个 m16n8k16 输出的 4 个 float 寄存器

Lane t 的 D 矩阵映射：
```
d[0] → D[mi*16 + t/4    ][ni*16 + nh*8 + (t%4)*2  ]
d[1] → D[mi*16 + t/4 + 8][ni*16 + nh*8 + (t%4)*2  ]
d[2] → D[mi*16 + t/4    ][ni*16 + nh*8 + (t%4)*2+1]
d[3] → D[mi*16 + t/4 + 8][ni*16 + nh*8 + (t%4)*2+1]
```

### ldmatrix 寻址

- A（16×16，x4）：lane l → `&sA[mi*16 + l%8 + (l/16)*8][ki*16 + (l/8)%2*8]`
- B（16×16，x4.trans，**单次加载**）：lane l → `&sB[ki*16 + l%8 + (l/8)%2*8][ni*16 + (l/16)*8]`
  - 四个 8×8 matrix 分别是 B 的左上/左下/右上/右下 quadrant（都在 .trans 后以 col-major 落到 `_b[0..3]`）
  - 每个 `__ki` 只发一条 `ldmatrix.x4.trans`，两次 `mma.sync.m16n8k16` 分别用 `{_b[0],_b[1]}` 和 `{_b[2],_b[3]}`
  - 旧版 `x2.trans × 2` 路径已废弃

---

## Statement 原语

| 原语 | 签名 | 生成 |
|------|------|------|
| `mma` | `(acc, A, B)` | ldmatrix + mma.sync inline PTX 嵌套循环 |
| `barrier` | `()` | `__syncthreads()` |
| `fence` | `()` | `__syncwarp()` |
| `store` | `(ptr, stride, tile)` | 按 lane 公式 scatter 到目标指针（reg tile），相邻两列打包成 `float2` → `st.global.v2` |
| `load` | `(tile, ptr, stride)` | 按 lane 公式 gather 自源指针（reg tile），用 `ld.global.v2` |
| `reduce_block` | `(op, scratch, val, out)` | warp reduce → shared scratch → warp 0 汇总 → 广播 |
| `pool` | `(op, axis, result[], tile)` | lane-stride 循环 + `__reduce_*_sync`，沿 rows 或 cols 轴 |
| `gather` | `(tile, ptr, indices, stride)` | `tile[r][c] = ptr[indices[r]*stride+c]`，lane-strided |
| `scatter` | `(ptr, indices, stride, tile)` | `ptr[indices[r]*stride+c] = tile[r][c]`，lane-strided |
| `async_copy` | `(dst, src, N)` | `cp.async.ca.shared.global`（fire-and-forget） |
| `async_commit` | `()` | `cp.async.commit_group`（关掉当前批次，进入队列） |
| `async_wait` | `()` / `(N)` | 无参 = `cp.async.wait_all`；有参 = `cp.async.wait_group N`（N 必须是编译期常量，用 `"n"` asm 约束） |

`reduce_block` 细节：
- `scratch`：`shared tile<f32, N, 1>`，N = warp 数（≤ 32，即 blockDim.x / 32）
- 两次 `__syncthreads()`，所有线程均获得结果
- 生成模式：warp reduce → lane 0 写 scratch → sync → warp 0 跨 warp 规约 → thread 0 写 scratch[0][0] → sync → 全员读

`pool` / `gather` / `scatter` 的 tile 参数必须是 **shared tile**。

op：`sum`、`max`、`min`。axis：`rows` 或 `cols`。

---

## Expression 原语

| btile | CUDA |
|-------|------|
| `block_x/y/z` | `(int)blockIdx.x/y/z` |
| `thread_x/y/z` | `(int)threadIdx.x/y/z` |
| `simd_lane` | `(int)(threadIdx.x%32)` |
| `simd_group` | `(int)(threadIdx.x/32)` |

---

## FuncPrim（函数调用重写）

`simd_*(x)` 自动插入 `__activemask()` 作为 mask（分歧代码也正确）。`simd_*_sync(mask, x)` 由用户显式传 mask。

| btile | CUDA |
|-------|------|
| `simd_max(x)` | `__reduce_max_sync(__activemask(), x)` |
| `simd_min(x)` | `__reduce_min_sync(__activemask(), x)` |
| `simd_sum(x)` | `__reduce_add_sync(__activemask(), x)` |
| `simd_broadcast(x, lane)` | `__shfl_sync(__activemask(), x, lane)` |
| `simd_shuffle_xor(x, m)` | `__shfl_xor_sync(__activemask(), x, m)` |
| `simd_shuffle_down(x, d)` | `__shfl_down_sync(__activemask(), x, d)` |
| `simd_shuffle_up(x, d)` | `__shfl_up_sync(__activemask(), x, d)` |
| `simd_max_sync(mask, x)` | `__reduce_max_sync(mask, x)` |
| …同理其他 `_sync` 变体 | |

---

## 共享内存 pool 与 at offset

```btile
shared smem[16384];                         // __shared__ alignas(16) char smem[16384]
shared tile<f16, 64, 64> sK at 0;          // half (*sK)[64] = (half (*)[64])(smem + 0)
shared tile<f16, 64, 64> sV at 0;          // 复用，同地址
shared tile<f16, 16, 64> sQ at 8192;       // half (*sQ)[64] = ... smem + 8192
```

---

## swizzle

`swizzle=N` 消除 bank conflict（32 banks × 4 bytes = 128 bytes/period）。写路径用 `swz()`，mma 内部 ldmatrix 由后端自动走同一公式——**只在 `emit_swz_col()`（btile.c）一处定义**。

```btile
shared tile<f16, 64, 64> sK at 0 swizzle=3;

// 写：显式用 swz()
for (i32 e = tx; e < 4096; e = e + 32) {
    i32 r = e / 64, c = e % 64;
    sK[r][swz(sK, r, c)] = K[r * stride + c];
}

// 读：mma 内部 ldmatrix 地址自动应用 swizzle_bits=3
mma(acc, sQ, sK);
```

生成的 `swz(sK, r, c)` 展开成 `((c) ^ (((r) & 7) << 3))`，ldmatrix 地址展开成 `&sK[_ar][((... ) ^ (((_ar) & 7) << 3))]`——公式一致。

公式：`col_phys = col ^ ((row & ((1<<N)-1)) << (log2(cols)-N))`

常用值：f16 64 列 → `swizzle=3`；f32 32 列 → `swizzle=2`。改 `swizzle=N` 一个数字，所有读写点同步更新。

`swz()` 对非 swizzle tile（`swizzle_bits=0`）退化成 `(col)`——用户写 `tile[r][swz(tile, r, c)]` 无条件安全。

---

## 异步流水线（async_copy / commit / wait(N)）

N-stage 软件流水线模板：

```btile
// prologue: 发 N-1 批次并 commit
for (stage = 0; stage < N-1; stage = stage + 1) {
    /* issue async_copy into buffer[stage] */
    async_commit();
}

// steady state: 每 k 发一批并等最老的
for (k = 0; k < K; k = k + 1) {
    if (k + N - 1 < K) {
        /* issue async_copy into buffer[(k+N-1) % N] */
        async_commit();
    }
    async_wait(N-1);    // 等直到 in-flight 批次数降到 N-1
    barrier();
    /* mma on buffer[k % N] */
}
```

`async_wait(N-1)` 的 `N-1` 必须是编译期常量（`asm` 用 `"n"` 约束）——用户手写常量，编译器不推。单批次场景照样用 `async_wait()`（无参，= `wait_all`）。
