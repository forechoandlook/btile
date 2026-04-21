# Metal 后端（backend_msl.c）

目标：MSL 3.x，`simdgroup_matrix<T, 8, 8>` tensor core，Apple 32-lane wavefront。

编译：`cc -O2 btile.c backend_msl.c backend_ptx.c -o btile`（默认后端）

生成文件：`.metal`，通过 `metal` / `xcrun` 编译。

---

## 共享内存预算

默认 64 KB（`shared_bytes_limit = 65536`，M3 最大值）。  
M1/M2 上限为 32 KB；超过 32 KB 时内核启动失败（runtime error），btile 编译阶段不检查。

---

## dtype 映射

| btile | MSL |
|-------|-----|
| i8/i16/i32/i64 | char/short/int/long |
| u8/u16/u32/u64 | uchar/ushort/uint/ulong |
| f16 | half |
| bf16 | bfloat（Metal 3.1+，M3+） |
| f32 | float |
| f64 | double |

---

## MmaRule（`mma(acc, A, B)` 支持的 dtype 组合）

所有 tile 维度必须是 8 的倍数。

| acc  | A    | B    | 备注 |
|------|------|------|------|
| f32  | f32  | f32  | |
| f16  | f16  | f16  | |
| bf16 | bf16 | bf16 | M3+ only |
| f32  | f16  | f16  | 混合精度，flash-attn / W4A16 |

内部展开为 `simdgroup_load` + `simdgroup_multiply_accumulate`，reg tile 存为 `simdgroup_<T>8x8 name[R/8][C/8]`。

---

## Statement 原语

| 原语 | 签名 | 生成 | 状态 |
|------|------|------|------|
| `mma` | `(acc, A, B)` | `ki×mi` 外层 + `ni` 内层；A 片段 hoist；B 用 `transpose_matrix=true` | ✓ |
| `barrier` | `()` | `threadgroup_barrier(mem_flags::mem_threadgroup)` | ✓ |
| `fence` | `()` | `simdgroup_barrier(mem_flags::mem_threadgroup)` | ✓ |
| `store` | `(ptr, stride, tile)` | `simdgroup_store` 循环（reg tile → memory） | ✓ |
| `load` | `(tile, ptr, stride)` | `simdgroup_load` 循环（memory → reg tile） | ✓ |
| `async_copy` | `(dst, src, N)` | `simdgroup_async_copy`（Metal 3+，M2/A16+） | ✓ |
| `async_commit` | `()` | 空（Metal 事件模型无需 commit） | ✓ |
| `async_wait` | `()` / `(N)` | `simdgroup_async_copy_wait(&__msl_ev, 1)` | ✓ |
| `reduce_block` | `(op, scratch, val, out)` | simd_* reduce → threadgroup scratch → 首 simdgroup 汇总 → 广播 | ✓ |
| `pool` | `(op, axis, result[], tile)` | lane-stride 循环 + `simd_sum/max/min`，沿 rows 或 cols 轴 | ✓ |
| `gather` | `(tile, ptr, indices, stride)` | `tile[r][c] = ptr[indices[r]*stride+c]`，lane-strided | ✓ |
| `scatter` | `(ptr, indices, stride, tile)` | `ptr[indices[r]*stride+c] = tile[r][c]`，lane-strided | ✓ |

**即将支持（计划中）**：

| 原语 | 计划 |
|------|------|
| 软件流水线 | 依赖 `async_copy`；用户在 `.btile` 里写 ping-pong 双缓冲循环 |

`reduce_block` 的 `scratch` 必须是 `shared tile<f32, N, 1>`，N = simdgroup 数量（threadgroup 线程数 / 32）。

`pool` / `gather` / `scatter` 的 tile 参数必须是 **shared tile**（reg tile 格式不透明，需先 `store` 到 shared）。

op 可选值：`sum`、`max`、`min`。axis 可选值：`rows`（沿行规约，结果一列）、`cols`（沿列规约，结果一行）。

---

## Expression 原语

| btile | MSL |
|-------|-----|
| `block_x/y/z` | `(int)_btile_tgid.x/y/z` |
| `thread_x/y/z` | `(int)_btile_tid.x/y/z` |
| `simd_lane` | `(int)_btile_lane` |
| `simd_group` | `(int)_btile_sgid` |

---

## FuncPrim（函数调用重写）

`simd_*` 系列直接透传到 MSL 原生函数。`simd_*_sync(mask, x)` 变体丢弃 mask 参数（Metal SIMD 始终作用于全活跃 lane）。

| btile | MSL |
|-------|-----|
| `simd_max(x)` | `simd_max(x)` |
| `simd_min(x)` | `simd_min(x)` |
| `simd_sum(x)` | `simd_sum(x)` |
| `simd_broadcast(x, lane)` | `simd_broadcast(x, lane)` |
| `simd_shuffle_xor(x, mask)` | `simd_shuffle_xor(x, mask)` |
| `simd_shuffle_down(x, d)` | `simd_shuffle_down(x, d)` |
| `simd_shuffle_up(x, d)` | `simd_shuffle_up(x, d)` |
| `simd_max_sync(mask, x)` | `simd_max(x)`（mask 丢弃） |
| …同理其他 `_sync` 变体 | |

---

## 共享内存 pool 与 at offset

```btile
shared smem[16384];                          // 声明 16KB pool
shared tile<f16, 64, 64> sK at 0;           // 指针视图，offset=0
shared tile<f16, 64, 64> sV at 0;           // 复用同一空间（barrier 隔开）
shared tile<f16, 16, 64> sQ at 8192;        // offset=8192
```

生成：
```metal
threadgroup char smem[16384];
threadgroup half (*sK)[64] = (threadgroup half (*)[64])((threadgroup char*)smem + 0);
threadgroup half (*sV)[64] = (threadgroup half (*)[64])((threadgroup char*)smem + 0);
threadgroup half (*sQ)[64] = (threadgroup half (*)[64])((threadgroup char*)smem + 8192);
```

---

## swizzle

MSL 后端**不支持 `mma()` 里用 swizzle tile**。`simdgroup_load` 的 lane→元素映射由 Apple intrinsic 固定，编译器无法注入 swizzle 表达式，因此 `mma(acc, sA, sB)` 若 `sA` 或 `sB` 声明了 `swizzle=N` 直接报错：

```
btile: error: mma: MSL backend does not support swizzled A tile 'sA'
```

非 mma 路径（用户自己写的 shared 访问循环）可用 `swz()` 做 bank-conflict 规避：

```btile
shared tile<f32, 32, 32> sT swizzle=2;
for (i32 e = tx; e < 1024; e = e + 32) {
    i32 r = e / 32, c = e % 32;
    sT[r][swz(sT, r, c)] = src[e];     // 写
    dst[e] = sT[r][swz(sT, r, c)];     // 读（同公式）
}
```

读写路径都走 btile.c 的 `emit_swz_col()`，公式唯一。要用 tensor-core 级自动 swizzle 去 PTX 后端。
