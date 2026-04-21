| 原语 | 后端 | 原因 |
|------|------|------|
| `mma(acc, A, B)` | 全部 | 查 MmaRule + 展开 fragment/FMA 循环；emit 时做 shape 约束检查（见下表） |
| `store(ptr, stride, tile)` | 全部 | reg tile 格式不透明，目标形式差异大 |
| `load(tile, ptr, stride)` | 全部 | 同上 |
| `barrier()` / `fence()` | 全部 | 名字→指令替换（CPU 后端为空/sfence/dmb） |
| `reduce_block(op, scratch, val, out)` | MSL/PTX/HIP | 多步 warp+shared+barrier，需查 scratch Sym 的 shape[0] |
| `pool(op, axis, result, tile)` | 全部 | 查 tile shape，展开 lane-stride/向量 循环 + simd reduce |
| `gather(tile, ptr, indices, stride)` | 全部 | 查 tile shape，展开索引行加载循环 |
| `scatter(ptr, indices, stride, tile)` | 全部 | 查 tile shape，展开索引行写回循环 |
| `async_copy(dst, src, N)` | PTX / MSL / HIP | PTX: cp.async；MSL: simdgroup_async_copy（Metal 3+）；HIP: wavefront-stride load |
| `async_commit()` | PTX | cp.async.commit_group；MSL/HIP 为空 |
| `async_wait()` / `async_wait(N)` | PTX / MSL / HIP | PTX: wait_all / wait_group N；MSL: simdgroup_async_copy_wait；HIP: __syncthreads |
| `transpose(dst, src)` | 全部 | dst[c][r]=src[r][c]；GPU lane-stride，CPU 嵌套循环；dst shape 须为 src 的转置 |
| `dequant(dst_f32, src_i8, scale)` | 全部 | element-wise int8→f32；GPU lane-stride，CPU 嵌套循环 |
| `dequant4(dst_f32, src_u8, scale)` | 全部 | 对称 signed int4（[-8,7]）→f32，dst cols = 2×src cols |
| `conv_mma(acc, in_patch, wt, stride_h, stride_w)` | 全部 | 标量 weight-stationary 循环；acc[oh][ow] += wt[khi][kwi] × patch[oh×sh+khi][ow×sw+kwi] |
| `prefetch(ptr)` | ARM / x86 | ARM: `__builtin_prefetch`；x86: `_mm_prefetch(..., _MM_HINT_T0)` |

---

## mma shape 约束（emit 时静态检查，违反直接 die）

| 后端 | dtype 组合 | 约束 |
|------|-----------|------|
| MSL | 任意 | M%8==0, K%8==0, N%8==0 |
| PTX | 任意 | M%16==0, K%16==0, N%16==0 |
| ARM f32×f32→f32 | outer-product | N%4==0 |
| ARM f16×f16→f16 | outer-product | N%8==0 |
| ARM f16×f16→f32 | FMLAL | N%8==0 |
| ARM i8×i8→i32 | SMMLA | M%2==0, K%8==0, N%4==0 |
| ARM bf16×bf16→f32 | BFMMLA | M%2==0, K%4==0, N%4==0 |
| x86 f32×f32→f32 | AVX2 | M≥1, N%8==0 |
| HIP | f16/bf16/i8 | acc M%32==0, N%32==0, K%8==0 |

所有后端还检查：A.rows==acc.rows, B.rows==A.cols, B.cols==acc.cols。

---

## #line 指令（错误定位）

btile 在每条 kernel body 语句前 emit `#line N "foo.btile"`。  
C/HIP/CUDA 编译器报错时直接指向 `.btile` 源文件和行号，无需对照生成代码。

```
/path/to/foo.btile:17:5: error: use of undeclared identifier 'x'
```

PTX 后端生成 `.cu` 文件，同样受益于 `#line`（nvcc 透传给 clang）。  
MSL 后端生成 `.metal`，Apple Metal 编译器同样支持 `#line`。
