# btile — Bellard-style Tile DSL
使用中文回答. `cc -O2 *.c -o btile`，无依赖.
## 架构
**parse → emit**，没有 IR，没有 AST，没有 pass。看到 token，吐目标文本。
```
btile.c         共享前端：parser / 符号表 / 类型系统 / driver
btile_lex.c     输出缓冲（emit/out_buf/out_init）+ 词法器
btile_emit.c    后端 vtable 工具 + 共享 element-wise emitter
                (swizzle helper / gather·scatter·transpose·dequant·dequant4·conv_mma)
backend_msl.c   Metal 后端 (~390 行)
backend_ptx.c   CUDA/PTX 后端 (~560 行)
backend_x86.c   x86 AVX2 后端 (~370 行)
backend_arm.c   ARM NEON 后端 (~340 行)
backend_hip.c   AMD CDNA HIP 后端 (~290 行)
```
逐元素原语（gather/scatter/transpose/dequant/dequant4/conv_mma）只在 `btile_emit.c`
写一份实现，五个后端的 `StmtPrim` 表直接引用它们——通过 `Backend.lane_expr` /
`Backend.simd_w` 选择 GPU lane-stride 或 CPU 密集循环。新增这类原语就加一份
`emit_xxx()` 到 btile_emit.c + 每个后端 stmt_prims 表加一行。
## 代码风格：Bellard 立场
**数据表 = 架构，C 代码 = 分派器。**
新增功能时的优先顺序：
1. **加一行数据**（MmaRule、SimdMat、ExprPrim、StmtPrim、FuncPrim 表）
2. **加一个 emitter 函数**（仅当 DSL 无法直接表达时）
3. **不加 pass，不加 IR 节点，不加抽象层**
判断要不要加 emitter 的唯一标准：
> 用户能在 `.btile` 里直接写吗？
> — 能写 → 不加 emitter，让用户写。新指令出现 → 加原语 → 用户决定用不用。
> — 不能写（需要 tile 形状、dtype 查符号表；或目标侧表达形式和源侧完全不同）→ 加 emitter
**反例**：行级 softmax（`simd_max`/`simd_sum`/`exp` 都是 Metal 函数透传）不需要 emitter，直接在 `.btile` 里写 for 循环。
**正例**：`mma(acc, A, B)` 需要 emitter，因为它要查 MmaRule 表、展开成 fragment 嵌套循环 + `simdgroup_load` + `simdgroup_multiply_accumulate`，用户无法用 btile DSL 表达这个变换。
---
## 后端文件结构（backend_msl.c 为模板）
```
dtype 映射函数 (dtype_msl)
↓
查表：SimdMat[] / MmaRule[] / FuncPrim[] / ExprPrim[]
↓
emitter 函数（硬件相关的 statement 原语：mma/store/load/barrier/…）
↓
StmtPrim[] 表（名字 → 函数指针；element-wise 原语直接引 btile.c 的共享发射器）
↓
const Backend backend_msl = { ... vtable ... lane_expr=..., simd_w=... }
```
**加 dtype**：往 `msl_simd_mats[]` 加一行，往 `msl_mma_rules[]` 加一行，结束。
**加硬件原语**（mma/barrier/load/store 这类非 element-wise 的）：加 emitter
函数 + 往 `msl_stmt_prims[]` 加一行。
**加 element-wise 原语**（逐元素那种）：加到 `btile_emit.c` 的共享 emitter 区、每个
后端 `stmt_prims[]` 加一行引用；**不要**在某个后端里单独写。
**加函数重写**：往 `msl_func_prims[]` 加一行，结束。
**不改 parser**（除非加语法级新构造）。
---
## DSL 能力边界
### 用户可以直接写（无需新原语）
- for / if / while / break / continue
- 标量变量：`i32 x = 5;`，数组：`f32 m[8];`
- 共享/寄存器 tile 声明：`shared tile<f16, 64, 64> sK;`
- 共享内存 pool：`shared smem[N];`（声明裸 buffer）
- tile 复用 pool：`shared tile<f16, 64, 64> sK at 0;`（at 指定字节偏移）
- tile swizzle：`shared tile<...> sK swizzle=3;` + `swz(sK, row, col)` 表达式
- tile 元素读写：`sK[row][col]`、`&sK[0][0]`（得到 threadgroup/shared 指针）
- 目标语言函数透传：`simd_max(x)`、`simd_sum(x)`、`exp(x)`、`max(a,b)`、`half(x)`、`float(x)` 等
- warp 原语（跨后端可移植）：`simd_max/min/sum/broadcast/shuffle_*`（MSL 直接透传，PTX 插入 `__activemask()`）
- 显式 mask：`simd_max_sync(mask, x)`（MSL 丢弃 mask，PTX 透传 mask）
- 位运算：`pk & 0xF`、`pk >> 4` 等
- `store(&tg_tile[0][0], stride, reg_tile)` → reg 写入 threadgroup 共享内存
- `load(reg_tile, &tg_tile[0][0], stride)` → threadgroup 共享内存读入 reg
- `__inline` 辅助函数：在 kernel 外定义，内联展开
### 需要 emitter 的原语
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
---
## 共享内存 pool 与 tile 复用
```btile
shared smem[16384];                          // 声明 16KB 裸 buffer
shared tile<f16, 64, 64> sK at 0;           // 指针视图，offset 0
shared tile<f16, 64, 64> sV at 0;           // 复用同一空间（用户保证 barrier 隔开）
shared tile<f16, 16, 64> sQ at 8192;        // offset 8192 bytes
```
- pool 大小计入预算（`shared_bytes_limit`）
- `at`-tile 只检查不越出 pool，不额外占预算
- 越界报错：`tile 'X' at offset N overflows pool`
## swizzle
`swizzle=N` 是用户声明的布局策略，不自动推导。**单一公式源**：读写路径都走 `emit_swz_col()`（btile.c），保证一致。
```btile
shared tile<f16, 64, 64> sK at 0 swizzle=3;

// 写路径：用户显式调 swz()
for (i32 e = tx; e < 4096; e = e + 32) {
    i32 r = e / 64, c = e % 64;
    sK[r][swz(sK, r, c)] = K[r * stride + c];
}

// 读路径：mma(acc, sQ, sK) 内部自动调 emit_swz_col，与 swz() 同公式
mma(acc, sQ, sK);
```
公式（emit_swz_col 唯一定义处）：`col ^ ((row & ((1<<N)-1)) << (log2(cols)-N))`
常用值：f16 64 列 → `swizzle=3`；f32 32 列 → `swizzle=2`。
**后端支持**：
- PTX：mma ldmatrix 自动应用 swizzle_bits
- MSL / x86 / ARM：`mma()` 的 lane→元素映射由后端 intrinsic 固定，无法注入 swizzle。在这些后端用 swizzle tile 做 mma **直接报错**。`swz()` 在用户代码路径仍可用（bank-conflict-free shared 访问）。
**`swz()` 原语**：`swz(tile, row_expr, col_expr)` 展开成 `emit_swz_col(tile, row, col)` 的 XOR 公式。非 swizzle tile（swizzle_bits=0）退化为 `(col)`——用户代码可无条件包 `swz()` 而不必判断。
---
## FuncPrim 机制
`FuncPrim` 表实现跨后端可移植的函数调用重写：
```c
typedef struct {
    const char *name;      /* btile 中的名字 */
    const char *rewrite;   /* 目标函数名 */
    const char *first_arg; /* 前插参数（NULL = 不插） */
    int         drop_first;/* 1 = 丢弃调用侧第一个参数 */
} FuncPrim;
```
- MSL：`_sync` 变体用 `drop_first=1` 丢弃 mask
- PTX：无 mask 变体用 `first_arg="__activemask()"` 自动插入
---
## 当前后端能力
详见 `docs/metal.md`、`docs/cuda.md`、`docs/x86.md`、`docs/arm.md`。
**Metal**：mma 维度 8 的倍数，simdgroup_matrix 8×8，32KB smem。原语：mma / barrier / fence / store / load / reduce_block / pool / gather / scatter / transpose / dequant / dequant4 / conv_mma。
**CUDA**：mma 维度 16 的倍数，mma.sync.aligned.m16n8k16 + ldmatrix，48KB smem。B 用 `ldmatrix.x4.trans` 单次加载（每 k-iter 从 2 条 x2.trans 降到 1 条 x4.trans）；`store/load` 打包成 `float2` → `st.global.v2`/`ld.global.v2`。原语：同上 + async_copy / async_commit / async_wait(N) / conv_mma。
**x86**：AVX2 f32，reg tile N 须为 8 的倍数，tid/nthr 线程模型，4×4 super-block tile 排序（L2 重用）。micro-kernel outer-product 形。原语：mma / fence / store / load / pool / gather / scatter / transpose / dequant / dequant4 / conv_mma。
**ARM**：NEON f32，reg tile N 须为 4 的倍数，tid/nthr 线程模型，ARMv8.1+ 水平规约，同 x86 super-block 排序。原语：同 x86。
**AMD CDNA**（HIP）：mfma_f32_32x32x8f16 / mfma_f32_32x32x8bf16，64-lane wavefront，64KB LDS。acc tile 维度须为 32 倍数，K 须为 8 倍数；A/B 在 mma() 内部从 LDS inline 加载（无 ldmatrix 等价物）。原语：mma / barrier / fence / store / load / pool / gather / scatter / transpose / dequant / dequant4 / conv_mma。
---
## 示例参考
| 文件 | 后端 | 说明 |
|------|------|------|
| `examples/gemm.btile` | MSL | 最简 8×8 GEMM |
| `examples/gemm_big.btile` | MSL | 64×64 reg tile |
| `examples/gemm_f16.btile` | MSL | f16 dtype |
| `examples/gemm_bf16.btile` | MSL | bf16 dtype |
| `examples/w4a16_gemm.btile` | MSL | W4A16 量化 GEMM，nibble 解包 |
| `examples/flash_attn.btile` | MSL | Flash Attention v2，行级 softmax 透传 |
| `examples/gemm_ptx.btile` | PTX | 最简 16×16 GEMM |
| `examples/gemm_big_ptx.btile` | PTX | 32×64 reg tile |
| `examples/flash_attn_ptx.btile` | PTX | Flash Attention v2，f16 QKV |
| `examples/gemm_pingpong_ptx.btile` | PTX | ping-pong 双缓冲 GEMM，async_copy 重叠 |
| `examples/gemm_x86.btile` | x86 | AVX2 f32 GEMM，tid/nthr 线程模型 |
| `examples/gemm_arm.btile` | ARM | NEON f32 GEMM，tid/nthr 线程模型 |
| `examples/gemm_hip.btile` | HIP | AMD CDNA f16 GEMM，mfma_32x32x8 |
---
## 加新后端
1. 新建 `backend_xxx.c`，include `btile.h`
   参考 `backend_hip.c`（GPU）或 `backend_x86.c`（CPU）
2. 实现 vtable 中所有函数指针（含 `smem_pool_decl`、`kernel_sig`、`kernel_epilogue`）
3. 填 `lane_expr` + `simd_w`（GPU 后端给 lane 表达式 + 32；CPU 后端 `NULL` + 1，共享 element-wise 发射器会自动走密集循环让 `-O3` 自动向量化）
4. `const Backend backend_xxx = { ... };`
5. 在 `btile.h` 加 `extern const Backend backend_xxx;`
6. 在 `btile.c` 的 `backends[]` 加一行
7. Makefile 的 `BTILE_SRCS` 加 `backend_xxx.c`
**`kernel_sig` / `kernel_epilogue` 约定（统一后）**：`kernel_sig` 负责 emit 函数签名 **和** 开 `{`；CPU 后端再在里面多开一层 tid/nthr 分发 for-loop。parser 直接把 kernel body 内联进去（不再自己包一层 `{ }`），`kernel_epilogue` 关闭 `kernel_sig` 所有开过的括号。每个后端必须实现 `kernel_epilogue`（不再支持 `NULL`）。
详见 `docs/x86.md` / `docs/arm.md` 作为 CPU 后端参考实现。
