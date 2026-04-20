# Bellard 式 Tile DSL 编译器设计

> **注意（2026-04）**：本文档是初始设计草稿。§2 中的 tile 类型参数语法
> （`tile<dtype, M, N, memspace, layout>`）与当前实现不一致：
> memspace 是前缀关键字（`shared tile<...>`），swizzle 是后缀
> `swizzle=N`，layout 参数已去掉。**当前实际语法以 CLAUDE.md 为准。**

> 一个 Triton/TileLang 的替代设计：保留 tile 级抽象，砍掉所有"自动"分析。
> 编译器 ~3000 行单文件 C，每后端 ~500 行。不依赖 Python、LLVM、MLIR。

---

## 0. 设计哲学

**一句话**：编译器是查表机，不是优化器。所有决策显式写在源码里。

三条铁律：

1. **没有 IR**：parser 直接吐目标文本/机器码。拒绝 AST→HIR→MIR→LIR 分层。
2. **没有自动分析**：不做依赖图、不做活跃性、不做多面体、不做 pass 流水线。
3. **没有"portable 高性能"**：编译器共享，kernel 按硬件分写。

参考坐标：TCC、QEMU TCG、QuickJS、libnc。不参考 LLVM、MLIR、TVM、Triton。

---

## 1. 整体架构

```
 用户 .btile 源码
        │
        ▼
┌───────────────────────┐
│  btile.c  (~2000 行)  │   共享前端
│  - lexer              │   单遍扫描
│  - recursive parser   │   符号表
│  - tile 类型系统       │   parse 即 emit
└───────────────────────┘
        │
        ├──► backend_ptx.c   (~500 行)  → PTX 文本 → NVRTC
        ├──► backend_msl.c   (~500 行)  → MSL 文本 → MTLLibrary
        ├──► backend_hip.c   (~500 行)  → GCN/CDNA
        └──► backend_x86.c   (~500 行)  → 机器码直写 (libtcc 风格)
        │
        ▼
    CUfunction / MTLComputePipelineState / void(*)(...)
        │
        ▼
      bop_dispatch(kernel, grid, block, args...)
```

**编译时延**：毫秒级。在线 JIT 特化 shape 可行。

**运行时**：~200 行胶水，`dlsym` / `cuModuleLoad` / `newLibraryWithSource`。

---

## 2. DSL 语法（C 方言，不嵌入 Python）

### 核心类型：`tile<dtype, dim0, dim1, memspace, layout>`

```c
shared tile<f32, 128, 32, xor<8>>   sA[2];   // 2 块 ping-pong
shared tile<f32,  32,128, xor<16>>  sB[2];
reg    tile<f32, 128,128>           acc = 0;
```

类型参数承载**所有硬件信息**：
- `dtype`: `f32` `f16` `bf16` `i8` `fp8`...
- `shape`: 编译期常量，parse 时折叠
- `memspace`: `shared` `reg` `global`（隐含 `__shared__` / local / pointer）
- `layout`: swizzle 函数（类型参数，不是 pass）

### 核心原语（每个映射 1:1 到硬件指令）

| DSL 原语 | 目标指令（CUDA Hopper） |
|---------|-----------------------|
| `copy_async(dst, src)` | `cp.async` / `cp.async.bulk.tensor` |
| `tma_load(dst, desc, coord)` | `cp.async.bulk.tensor.2d` |
| `commit_async()` | `cp.async.commit_group` |
| `wait_async(N)` | `cp.async.wait_group N` |
| `mbarrier_init(m, n)` | `mbarrier.init` |
| `mbarrier_expect(m, bytes)` | `mbarrier.expect_tx` |
| `mbarrier_wait(m, phase)` | `mbarrier.try_wait.parity` |
| `mma(acc, a, b)` | `mma.sync` / `wmma` |
| `wgmma(acc, a, b)` | `wgmma.mma_async` |
| `wgmma_fence()` | `wgmma.fence` |
| `wgmma_commit()` | `wgmma.commit_group` |
| `wgmma_wait<N>()` | `wgmma.wait_group N` |
| `barrier()` | `bar.sync 0` |
| `fence()` | `membar.gl` / `fence.proxy` |

**没有高阶抽象**（如 `autotune`、`heuristic`、`@jit.persistent`）。

### 示例：Hopper async GEMM（核心循环）

```c
__kernel void gemm(f32 *A, f32 *B, f32 *C, int M, int N, int K) {
    int bm = block_x() * 128, bn = block_y() * 128;

    shared tile<f32, 128, 64, xor<8>>  sA[3];     // 3-stage pipeline
    shared tile<f32,  64,128, xor<8>>  sB[3];
    reg    tile<f32, 128,128>          acc = 0;
    mbarrier mbar[3];

    for (int i = 0; i < 3; i++) mbarrier_init(mbar[i], 1);

    // prologue: 先发两组异步加载
    tma_load(sA[0], desc_A, {bm, 0});   mbarrier_expect(mbar[0], 128*64*4);
    tma_load(sB[0], desc_B, {0, bn});   mbarrier_expect(mbar[0], 64*128*4);
    tma_load(sA[1], desc_A, {bm, 64});  mbarrier_expect(mbar[1], 128*64*4);
    tma_load(sB[1], desc_B, {64, bn});  mbarrier_expect(mbar[1], 64*128*4);

    for (int k = 0; k < K/64; k++) {
        int cur = k % 3, nxt = (k+2) % 3;

        if (k+2 < K/64) {
            tma_load(sA[nxt], desc_A, {bm, (k+2)*64});
            tma_load(sB[nxt], desc_B, {(k+2)*64, bn});
            mbarrier_expect(mbar[nxt], 128*64*4 + 64*128*4);
        }

        mbarrier_wait(mbar[cur], (k / 3) & 1);
        wgmma_fence();
        wgmma(acc, sA[cur], sB[cur]);
        wgmma_commit();
        wgmma_wait<2>();
    }

    store(C + bm*N + bn, acc);
}
```

**没有** `@triton.jit`、`tl.program_id`、自动 mask、pragma、autotune。双缓冲、commit/wait 深度、mbarrier phase 全是用户手写的。

---

## 3. 编译器结构（单文件 `btile.c`）

```
┌──────────────────────────────────────────────────────┐
│  btile.c  (~3000 行，cc btile.c -lcuda 即可自举)      │
├──────────────────────────────────────────────────────┤
│  § 1  lexer          ~200 行                          │
│        扫描时常量折叠（TILE_M=64 立即变 64）           │
│  § 2  parser         ~800 行                          │
│        递归下降，无 AST 结构体                         │
│        parse 到 `mma(...)` 立即调 backend->emit_mma() │
│  § 3  符号表         ~300 行                          │
│        tile 变量: name → (dtype,shape,memspace,off)   │
│        栈式分配 shared memory offset                  │
│  § 4  内建函数表     ~600 行                          │
│        { "mma.f32.16x16x16",                          │
│          emit_mma_f32_16x16x16 }                      │
│  § 5  backend 接口   ~100 行                          │
│        struct { emit_mma, emit_copy, emit_fence... }  │
│  § 6  cli / driver   ~200 行                          │
│        读文件 → 选 backend → 输出                      │
└──────────────────────────────────────────────────────┘
```

**parser 不建树**：看到 `copy_async(sA[nxt], ptr)` 直接 `backend->emit_copy_async(sA_info, ptr_reg)`，后端往 PTX 缓冲区 `fprintf` 一段文本。循环/分支用 label + `bra` 生成。

**寄存器分配**：目标是 GPU 时**完全甩给 ptxas**（PTX 本来就是虚拟寄存器）。目标是 CPU 时用线性扫描，溢出就报错。

---

## 4. 后端组织（TCC 模式）

```
btile.c           共享 parser
├── backend_ptx.c       CUDA H100/A100 (~500 行)
├── backend_msl.c       Apple M 系列 (~500 行)
├── backend_hip.c       AMD CDNA (~500 行)
└── backend_x86.c       x86 AVX-512 (~500 行, 机器码直写)
```

后端文件实现一个 vtable：

```c
struct backend {
    void (*emit_tile_alloc)(tile_info *t);
    void (*emit_copy_async)(tile_info *dst, expr *src);
    void (*emit_mma)(tile_info *acc, tile_info *a, tile_info *b);
    void (*emit_fence)(fence_kind k);
    void (*emit_barrier)(void);
    // ...
};
```

**加一个硬件 = 加一个文件**。不 fork 项目，不改 parser。

### Kernel 源码**不强求**跨硬件

- Hopper 的 128×256 wgmma + TMA ≠ Metal simdgroup 8×8 ≠ AMD mfma_32x32x8
- 想跨平台复用？只能用最小公分母，性能损失大
- Bellard 立场：**三份 kernel 加起来还没 Triton 一个 pass 长**，不装跨平台

---

## 5. 四个关键问题的处理

### 5.1 Shared Memory 地址分配

**栈式累加，零分析**：

```c
shared tile<f32, 128, 32> sA[2];   // offset 0,     size 32KB
shared tile<f32,  32,128> sB[2];   // offset 32KB,  size 32KB
```

超限直接报错：
```
error: shared memory overflow: 96KB > 48KB limit
       at gemm.btile:7 (tile `stg`)
```

**不做生命周期复用**（要活跃性分析）。想复用写显式别名：
```c
shared tile<f32,128,128> acc_spill alias_of(sA);
```

### 5.2 Bank Conflict / Swizzle

**Swizzle 是类型参数**：

```c
shared tile<f32, 128, 32, xor<8>>  sA;
```

后端生成 `ld.shared` 时对索引调用 swizzle 表达式：
```
real_offset = (row * 32 + col) ^ ((row & 7) << 2)
```

内置 ~5 种 swizzle（`xor<N>`, `identity`, `interleave<N>`, `tma<128B>`, `tma<64B>`），不够自己加。

**不自动挑最优**——用户选错 → `ncu` 看 bank conflict → 改类型。

### 5.3 地址优化 / 合并访问

**用户控制线程映射，编译器不事后修**：

```c
sA[ty][tx] = gmem[ty*stride + tx];   // 合并
sA[ty][tx] = gmem[tx*stride + ty];   // 不合并，用户背锅
```

**向量化加载**：看到 `copy_async` 且 tile 内连续维度能被 4 整除 + 指针 `__aligned(16)`，发射 `ld.global.v4`，否则 scalar。**就这一条规则**。

没有 warning，没有 hint。想验证读 PTX。

### 5.4 Engine Sync / Pipelining

**原语 1:1 映射硬件，用户自己排时序**：

```c
tma_load(sA[nxt], desc, coord);     // cp.async.bulk.tensor
mbarrier_expect(mbar, bytes);        // mbarrier.expect_tx
mbarrier_wait(mbar, phase);          // mbarrier.try_wait.parity
wgmma_fence();                       // wgmma.fence
wgmma(acc, sA[cur], sB[cur]);        // wgmma.mma_async
wgmma_commit();                      // wgmma.commit_group
wgmma_wait<2>();                     // wgmma.wait_group 2
```

**编译器不决定 fence 位置**，不推断生产者-消费者，不帮你调 pipeline 深度。

写错 → race → 结果错 → `compute-sanitizer` 自己查。

---

## 6. 与 Triton / TileLang 对比

| 维度 | Triton | TileLang | Bellard 版 |
|------|--------|----------|------------|
| 宿主语言 | Python + AST hack | Python-like | C 方言 |
| 编译器堆栈 | MLIR + LLVM | TVM + MLIR | **无 IR，parse→emit** |
| 代码量 | ~100K+ 行 | ~50K+ 行 | **~3K 行单文件** |
| 编译时间 | 秒级 | 秒级 | **毫秒级** |
| Layout 选择 | 自动 | 半自动 | 类型参数，手选 |
| Pipelining | 自动 sw-pipeline | 半自动 | 手写 ping-pong |
| Mask | 隐式 | 半显式 | 显式谓词 |
| Autotuning | 内置 | 内置 | **拒绝** |
| 寄存器分配 | 自己做 | 自己做 | **甩给 ptxas** |
| 可读生成代码 | 难（multi-pass） | 中 | **PTX 一一对应** |
| 性能上限 | ~85% peak | ~90% peak | ~98% peak（理论） |
| 学习曲线（懂 GPU） | 中 | 中 | 低 |
| 学习曲线（不懂 GPU） | 低 | 低 | **很高** |

---

## 7. 代价（诚实声明）

写一份正确的 Hopper async GEMM：

| 指标 | Triton | Bellard |
|------|--------|---------|
| kernel 行数 | ~40 | ~200 |
| 首次写出时间 | 1 天 | 3 天 |
| 调 perf 时间 | **1 周**（猜 pass 行为） | **1 天**（读 PTX 即懂） |
| 改 shape 重编译 | 秒级 | 毫秒级 |
| 编译器维护 | 需要大团队 | **一人可维护** |

**赌注**：把"写 kernel 的摩擦"变大，换"调 kernel + 维护编译器的摩擦"变小。

**适用人群**：
- ✓ 熟悉 PTX / SASS / MSL / GCN 的 kernel 工程师
- ✓ 需要极致性能、愿意按硬件分写 kernel 的团队
- ✗ 想"一份代码跑所有硬件"的用户
- ✗ 不想碰硬件细节的 ML 研究员

---

## 8. 实施路线图

**v0.1（2 周，单人）** — 概念验证
- [x] lexer + parser（~800 行）
- [x] 类型系统 + 栈式 shared 分配（~400 行）
- [x] backend_ptx.c，支持 `copy_async` / `mma` / `barrier`
- [x] 跑通 A100 non-async GEMM

**v0.2（1 月）** — Hopper 异步链路
- [ ] TMA descriptor 支持
- [ ] `mbarrier_*` 原语
- [ ] `wgmma_*` + commit/wait
- [ ] 跑通 H100 async GEMM，达到 ~95% CUTLASS 性能

**v0.3（1 月）** — 第二后端
- [ ] `backend_msl.c`，Apple M 系列
- [ ] 跑通 Metal simdgroup GEMM
- [ ] Attention kernel（FlashAttention-v2 形态）

**v1.0** — 规模化
- [ ] `backend_hip.c` (AMD MI300)
- [ ] `backend_x86.c`（libtcc 风格机器码直写）
- [ ] Python 绑定（100 行 ctypes）
- [ ] 样例 kernel 库：GEMM / Attention / RMSNorm / Conv

**不做**：
- autotuning
- polyhedral
- 自动 layout 选择
- debugger（用 `cuda-gdb` / `ncu`）
- IDE 插件
- Python DSL 前端

---

## 9. 为什么这才是 Bellard

1. **单文件可自举** — TCC / QuickJS / QEMU-TCG 共同特征
2. **无 IR** — Triton MLIR 堆栈是一切臃肿源头，直接绕开
3. **复用 ptxas / NVRTC / ptxas** — 不重复造轮子
4. **tile 是类型，不是 intrinsic 魔法** — 类型参数决定行为，不靠 pass 推导
5. **拒绝 autotuning** — 编译器不猜用户意图
6. **后端独立文件** — 加硬件不重构
7. **Python 绑定 100 行 ctypes** — 不用 pybind11 工程化
8. **kernel 按硬件分写** — 不装 portable

**终极立场**：`portable + high-performance + easy-to-write` 三选二是骗局。
Bellard 选 **performance + easy-to-write-for-experts**，放弃 portable 和 easy-for-beginners。
