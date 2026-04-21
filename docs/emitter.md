| 原语 | 后端 | 原因 |
|------|------|------|
| `mma(acc, A, B)` | 全部 | 查 MmaRule + 展开 fragment/FMA 循环 |
| `store(ptr, stride, tile)` | 全部 | reg tile 格式不透明，目标形式差异大 |
| `load(tile, ptr, stride)` | 全部 | 同上 |
| `barrier()` / `fence()` | 全部 | 名字→指令替换（CPU 后端为空/sfence/dmb） |
| `reduce_block(op, scratch, val, out)` | MSL/PTX | 多步 warp+shared+barrier，需查 scratch Sym 的 shape[0] |
| `pool(op, axis, result, tile)` | 全部 | 查 tile shape，展开 lane-stride/向量 循环 + simd reduce |
| `gather(tile, ptr, indices, stride)` | 全部 | 查 tile shape，展开索引行加载循环 |
| `scatter(ptr, indices, stride, tile)` | 全部 | 查 tile shape，展开索引行写回循环 |
| `async_copy(dst, src, N)` | PTX | cp.async.ca.shared.global |
| `async_commit()` | PTX | cp.async.commit_group（关掉当前批次） |
| `async_wait()` / `async_wait(N)` | PTX | wait_all / wait_group N（N 必须编译期常量） |
| `transpose(dst, src)` | 全部 | dst[c][r]=src[r][c]；GPU lane-stride，CPU 嵌套循环；dst shape 须为 src 的转置 |
| `dequant(dst_f32, src_i8, scale)` | 全部 | element-wise int8→f32；GPU lane-stride，CPU 嵌套循环 |
| `dequant4(dst_f32, src_u8, scale)` | 全部 | 对称 **signed** int4（[-8,7]）→f32，dst cols = 2×src cols。非对称（unsigned+zero）请在 .btile 里手写，参考 `examples/w4a16_gemm.btile`。 |
| `conv_mma(acc, in_patch, wt, stride_h, stride_w)` | 全部 | |