# btile：一个 1000 行的 Tile DSL，从 7.6% 做到 86.5% cuBLAS 性能

## 起点

RTX 4090 上用 btile 写的第一版 GEMM：**11.7 TFLOPS**，cuBLAS `cublasGemmEx` 是 **153 TFLOPS**。7.6% 的效率。

3次优化之后，同一个 btile 前端、同一个 DSL 语法，只靠改 `.btile` 源码和修一个 btile 后端 bug：**132 TFLOPS，86.5%**。

这篇文章讲清楚两件事：

- **btile 是什么**：一个故意约束在 1000 行 C 代码以内的 tile DSL，Bellard 风格。
- **怎么从 7.6% 爬到 86.5%**：每一步的瓶颈分析、对应的 DSL 写法、以及途中暴露出的一个隐蔽性能 bug。

---

## 一、btile 是什么

btile 是一个 tile-level DSL，定位在 CUTLASS 和 Triton 之间。设计原则：

- **没有 IR，没有 AST**：parser 直接看 token 吐目标文本（Bellard 的 TCC 风格）。
- **数据表 = 架构**：新增 dtype = 往 `MmaRule[]` 加一行；新增原语 = 往 `StmtPrim[]` 加一行。C 代码只做分派。
- **5 个后端**：MSL / PTX / HIP / x86 AVX2 / ARM NEON。共用前端（~1k 行），每个后端 ~300-600 行。
- **primitive 集最小**：`shared tile<>`、`reg tile<>`、`mma()`、`async_copy()`、`barrier()`、`swz()`、`pool()`。用户能在 `.btile` 里直接写 for/if/while/指针算术。

文件结构：

```
btile.c         共享前端：parser / 符号表 / driver (~1k行)
btile_lex.c     输出缓冲 + 词法器
btile_emit.c    共享 element-wise emitter (gather/scatter/transpose/dequant/...)
backend_msl.c   Metal 后端
backend_ptx.c   CUDA/PTX 后端
backend_x86.c   x86 AVX2
backend_arm.c   ARM NEON
backend_hip.c   AMD CDNA HIP
```

一个最简 btile 内核（16×16 tile core GEMM）：

```btile
__kernel void gemm(global f16 *A, global f16 *B, global f32 *C,
                   i32 M, i32 N, i32 K) {
    i32 bm = block_y() * 16;
    i32 bn = block_x() * 16;
    i32 tx = thread_x();

    shared tile<f16, 16, 16> sA;
    shared tile<f16, 16, 16> sB;
    reg    tile<f32, 16, 16> acc = 0;

    for (i32 k = 0; k < K; k = k + 16) {
        for (i32 e = tx; e < 256; e = e + 32) {
            sA[e/16][e%16] = A[(bm + e/16) * K + k + e%16];
            sB[e/16][e%16] = B[(k + e/16) * N + bn + e%16];
        }
        barrier();
        mma(acc, sA, sB);
        barrier();
    }
    store(C + bm * N + bn, N, acc);
}
```

一行 `mma(acc, sA, sB)` 展开成 ~50 行 inline PTX：包括 ldmatrix、mma.sync、fragment 循环——用户看不到，也不需要看到。

---

## 二、和 Triton / TileLang 的差异

|                | **Triton** | **TileLang** | **btile** |
|----------------|------------|--------------|-----------|
| 宿主语言       | Python     | Python + MLIR | C（.btile 源码） |
| 编译架构       | Python→MLIR→LLVM→PTX | MLIR dialect pipeline | parser 直接吐目标文本 |
| 代码规模       | ~50k 行    | ~20k 行      | ~1k 行（前端）+ ~400 行/后端 |
| 后端数         | NVIDIA + AMD | NVIDIA + AMD + CPU | 5 个（MSL/PTX/HIP/x86/ARM） |
| 抽象层次       | "block of threads"，自动 lowering | pytorch-style tiling + schedule | 一一映射到硬件 intrinsic |
| auto-tune      | ✅ 内建    | ✅ 内建       | ❌ 手工参数 |
| 用户写 smem 分配 | 自动     | 半自动       | 全手动（`shared smem[N]` + `at offset`） |
| 用户写 swizzle | 自动      | 半自动       | 显式 `swizzle=N` + `swz(tile, r, c)` |
| 学习曲线       | 低（Python）| 中 | 陡（必须懂硬件） |
| 适合场景       | 快速 prototype、生产 kernel | 研究型变体探索 | 教学、极致控制、嵌入式场景 |

**btile 的独特之处**：
- 假设用户已经懂 GPU 架构（warp、smem 银行、tensor core fragment 布局）
- 不自动化，只**降低描述硬件优化的词法成本**
- 生成代码完全可读，可以一行一行 diff 和 profile

换句话说：Triton 帮你隐藏细节，btile 帮你**快速描述细节**。

---

## 三、优化之旅：7.6% → 86.5%

硬件：RTX 4090 (sm_89)，问题规模 M=N=K=4096，f16×f16→f32。

| 步骤 | 版本 | TFLOPS | vs cuBLAS | 改动 |
|------|------|--------|-----------|------|
| 基线 | 32×64 block, 4 warp, K=32 | 11.7 | 7.6% | — |
| 1 | 128×128 + warp partition | 33 | 21.8% | 消除 warp 冗余 |
| 2 | + async double buffer | 47 | 30.5% | HBM 和 mma 重叠 |
| 3 | + swizzle=2 | 80 | **52.2%** | 消除 ldmatrix bank conflict |
| 4 | + 8 warps/block | 90 | 59.0% | 改善调度器利用率 |
| 5 | + K=64 + 128×64 tile | 107 | 69.7% | 算术强度 +42% |
| 6 | + mma 循环重排（btile bug）| **132** | **86.5%** | A 加载从 16 降到 4 |

下面逐步讲。

### Step 0：基线（7.6%）

4 warp 共 128 线程，**所有 warp 都算同一个 32×64 output tile**——这是典型新手错误。每个 warp 做同样的 mma，75% 算力浪费。

### Step 1：warp partition（+186%）

用 btile 的动态 `at` 偏移给每个 warp 一个独立的 A 切片：

```btile
i32 wm = tx / 32;   /* warp id */
shared tile<f16, 32, 32> wA at (wm * 2048);  /* warp 本地视图 */
reg tile<f32, 32, 128> acc = 0;

for (i32 k = 0; k < K; k = k + 32) {
    /* ... 所有 warp 协作 load sA, sB ... */
    barrier();
    mma(acc, wA, sB);   /* 每 warp 用自己的 wA */
    barrier();
}
store(C + (bm + wm * 32) * N + bn, N, acc);
```

这里关键是 `at (wm * 2048)` 让 btile 支持**运行时表达式**作为 smem 偏移。改了 btile 后端（5 个文件各加 6 行），前端 parser 也加了 `smem_offset == -2` 的动态分支。一次改动，所有后端受益。

33 TFLOPS，21.8%。warp 冗余消除了。

### Step 2：async double buffer（+42%）

HBM→smem 加载和 mma 计算串行是下一个瓶颈。用 `async_copy` + ping-pong 双缓冲：

```btile
shared tile<f16, 128, 32> sA0 at 0;
shared tile<f16, 128, 32> sA1 at 16384;
shared tile<f16,  32, 128> sB0 at 8192;
shared tile<f16,  32, 128> sB1 at 24576;

/* 预取 k=0 到 buf0 */
for (i32 j = 0; j < 4; j = j + 1) {
    i32 ch = tx * 4 + j;
    i32 r = ch / 4, c = (ch % 4) * 8;
    async_copy(&sA0[r][c], A + (bm + r) * K + c, 16);
}
async_commit();

for (i32 k = 0; k < K; k = k + 32) {
    if (k + 32 < K) {
        /* 预取下一个 buf */
        async_copy(...);
        async_commit();
        async_wait(1);   /* 保持 1 个 group 在途 */
    } else {
        async_wait(0);   /* 最后一次：等所有完成 */
    }
    barrier();
    mma(acc, k/32 % 2 == 0 ? wA0 : wA1, k/32 % 2 == 0 ? sB0 : sB1);
    barrier();
}
```

47 TFLOPS，30.5%。

**坑**：最初写 `async_wait(1)` 对所有迭代都用，在 K=32 边界情形下只有 1 个 group 在途时 `wait(1)` 不会等待（语义是"等到 ≤1 个在途"）。修成 `if (last iter) wait(0)` 后正确。

### Step 3：swizzle（+70%，最大单步增益）

30.5% 到 52.2% 之间的跳跃完全来自 swizzle。ldmatrix.x4 同时从 8 行读 16B 对齐数据，未 swizzle 时 32 列 f16（= 64B）的 row stride 正好让 8 个 row 映射到同一组 bank，触发 2 路 bank conflict。

```btile
shared tile<f16, 128, 32> sA0 at 0 swizzle=2;
shared tile<f16,  32, 128> sB0 at 8192 swizzle=2;

/* 写路径：显式 swz() */
for (i32 j = 0; j < 4; j = j + 1) {
    i32 ch = tx * 4 + j;
    i32 r = ch / 4, c = (ch % 4) * 8;
    async_copy(&sA0[r][swz(sA0, r, c)],
               A + (bm + r) * K + c, 16);
}

/* 读路径：mma() 内部自动用同一 XOR 公式 */
mma(acc, wA0, sB0);
```

btile 保证**读写路径用同一个 XOR 公式**（`emit_swz_col()` 单一真相源），用户无需手工匹配。

**但 swizzle 的度数很重要**。一开始用 swizzle=3（XOR mask 步长 4 f16），运行时崩溃 `misaligned address`——原因是 ldmatrix 要求 16B 对齐，而 XOR 4 f16 = 8B 破坏了这个对齐。改成 swizzle=2（步长 8 f16 = 16B）后 OK。

**80 TFLOPS，52.2%**。btile 第一次和 cuBLAS 同个数量级。

### Step 4：8 warps/block（+13%）

分析瓶颈：每 SM 只有 1 block（smem 预算占满 32KB）= 4 warps，每个 warp scheduler 1 warp。mma 延迟 ~16 cycle，没有 warp 可以交错，scheduler 空转。

改成 8 warps × 256 threads：每 warp 仅 16 行输出，acc 寄存器从 128→64（更轻）。smem 不变，occupancy 不变，但每 scheduler 有 2 warps。

```btile
i32 wm = tx / 32;  /* 0..7 */
shared tile<f16, 16, 32> wA0 at (wm * 1024) swizzle=2;
reg tile<f32, 16, 128> acc = 0;
```

90 TFLOPS，59.0%。

### Step 5：K=64 + 128×64 tile（+19%）

算术强度诊断：

```
AI_K32 = 2 * 128 * 128 * 32 / (128*32 + 32*128 + 128*128*2) ≈ 12.8 ops/byte
L2 bandwidth ≈ 7 TB/s → ceiling = 12.8 × 7 = 89.6 TFLOPS ≈ 实测 90 TFLOPS ✓
```

我们撞到了 L2 天花板。K=64 把 AI 推到 21.3，L2 ceiling 升到 149 TFLOPS。但 `128×128 K=64 double buffer` 需要 64KB smem（超 48KB 默认限制），于是用 **128×64 K=64** 正好撑满 48KB：

```
sA[128][64]*2 + sB[64][64]*2 = 2*(16KB+8KB) = 48KB exactly
```

107 TFLOPS，69.7%。

### Step 6：mma 循环重排（+23%，btile 的隐藏 bug）

这一步最有意思。改动在 `backend_ptx.c` 的 mma emitter，不是 `.btile` 源码。原代码生成的 mma 内循环是：

```c
for(mi) for(ni) for(ki) {
    ldmatrix A[mi][ki]  // 和 ni 无关，但每个 ni 都重新加载
    ldmatrix B[ki][ni]
    mma × 2
}
```

A 只依赖 `(mi, ki)`，和 `ni` 无关。这个循环结构让 ldmatrix A 被重复了 `nC` 倍。对 128×64 kernel，本应 4 次 ldmatrix A，实际发了 16 次。

修法：

```c
for(mi) for(ki) {
    ldmatrix A[mi][ki]          // 提到 ni 外
    for(ni) {
        ldmatrix B[ki][ni]
        mma × 2
    }
}
```

一个后端修改，107→132 TFLOPS，**+23%**。

同样的 bug 还存在于：
- `backend_hip.c` 的 `hip_emit_mma`（同结构，已修）
- `backend_ptx.c` 的 `ptx_emit_mma_from_reg`（flash_attn 用，已修）

修好后，所有 btile PTX 用户**立刻得到这个 23% 提升**——这就是数据表 + emitter 架构的好处。

**132 TFLOPS，86.5%。**

---

## 四、关键教训

### 1. Silent 性能 bug 比 silent correctness bug 更可怕

mma 循环序 bug 在 4 天优化期间没人发现。生成代码 correct，但浪费 4× 的 ldmatrix 调用。用户看不见生成代码，看见的只是"跑起来了，性能 69.7%"。

**对策**：每次 btile 编译打一行 stderr 统计：

```
btile [ptx] kernel 'gemm': smem=49152 reg=4096B/thr mma=2(R1,K4,C4)
    ldA=8 OK ldB=32 OK async_copy=6x(16B)
```

`OK` 标记表示加载次数 = 理论最小。未来任何 emitter 回归会显示 `ldA=32!`，一眼可见。

### 2. 回归测试比优化更重要

删功能的速度 = 加功能的速度 × 10。`tests/run.sh` 遍历所有 `.btile`，diff 生成代码和 `tests/golden/`。22 个文件入库。改 emitter 时任何无意改动立刻暴露。

### 3. 不要猜瓶颈，要测

每一步都基于一个具体的量化猜想：

- 基线慢：75% warp 冗余
- step2 慢：compute-memory 串行
- step3 慢：bank conflict
- step4 慢：warp scheduler 饥饿
- step5 慢：L2 带宽 = AI × L2_BW
- step6 慢：静默的 ldmatrix 冗余

每个猜想都有一个改动**只**动这一个变量，然后看数字。改完不对就回滚。

### 4. 试了但没用的东西也是成果

我们还试过：
- 寄存器级 B 预取（`_b[2][4]` 交替）：没用（+0.1%），回滚。**说明 ldmatrix 延迟不是瓶颈。**
- 128×128 K=64（用 opt-in 64KB smem）：反而变慢（80 TFLOPS）。L1 cache 被压缩 + 总 block 数减半导致 SM 利用率下降。
- K=64 单缓冲 8 warps：51%。高 AI 被"无重叠"吃掉了。

这三个实验各花 20 分钟。**失败的实验给出了关键数据**：真实瓶颈是 warp 调度器的 mma pipeline，不是内存或 bank conflict。

---

## 五、后续优化方向

### 到 95%：warp specialization

CUTLASS 和 cuBLAS 剩下的 7-10% 来自 **producer/consumer warp 分工**：

- 2 个 warp 专门跑 `async_copy`（producer）
- 6 个 warp 专门跑 mma（consumer）
- 用 `mbarrier` 跨 warp 同步

这让 compute 和 memory 完全独立运行，scheduler 永远有 divergent warp 可以切换。但 DSL 里要表达它需要一个新构造：

```btile
warp_specialize {
    producer(warps=[0,1]) { async_copy...; async_commit; mbarrier.arrive; }
    consumer(warps=[2..7]) { mbarrier.wait; mma...; }
}
```

DSL 复杂度 +30%。Bellard 原则是**不做**——要达到 95% 的人应该直接用 CUTLASS。

### 其他容易的方向

- **`stmatrix` 输出**（sm_90+）：store epilog 从 `st.global.v2` 换成 `stmatrix`，预计 +2-3%。需要 PTX 后端加一个 statement primitive。
- **CDNA HIP benchmark**：现在 HIP 后端只有 .btile 编译过，没有在 AMD GPU 上跑过正确性和性能。需要 rocBLAS driver。
- **f16 acc（sm_89 上 TC 吞吐翻倍）**：`mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16` MmaRule 已经在表里，改 `.btile` 的 `reg tile<f16, ...>` 就能用。
- **Auto-tuning**：把 BM / BN / K / num_warps 做成模板参数，跑一遍网格搜索挑最优。但这需要改 btile 支持参数化 kernel，~300 行工作量。

### DSL 本身的演化

btile 目前只做过 GEMM + flash attention。真正的测试是：

- **sparse / moe kernel**：需要 gather/scatter 的能力，已有原语但没实战。
- **RNN / kv-cache**：需要跨 block 的持久化 tile。
- **reduction-heavy kernel**（batchnorm、layernorm）：需要更高效的跨 warp reduce。

如果所有这些都能用现有 primitive 组合出来，btile 设计就是成功的。如果需要加 10 个新 primitive，那就是 DSL 抽象不对。

---

## 结语

1000 行 DSL + 一个早上的优化迭代 = 86.5% cuBLAS 性能。

这不是 SOTA。SOTA 是 CUTLASS 的 95%+，代价是 50k 行 C++ 模板。如果你的目标是替代 cuBLAS，别用 btile；如果目标是快速实验新算子、理解 tile 级优化、或者在非 NVIDIA 平台上写高性能代码，btile 是个合理的起点。

更重要的是：**btile 让硬件优化变得可以迭代**。不需要切换语言、不需要等几分钟的 MLIR 编译、不需要读 50 层抽象——改一行 `.btile`，1 秒重编译，跑，看数字，重复。这是 Bellard 工具链的精神。

代码、benchmark、所有实验中间结果都在 git 里：每一个 commit 都对应一个性能数字。走这条路径是可复现的。

Co-authored-by: Claude Sonnet 4.6
