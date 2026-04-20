## 近期
- [x] 拆解 btile.c 并看是否有代码简化的可能
  → FuncPrim 集中表即是主要简化；btile.c 结构（§0-§6）合理，无需拆分。
- [x] `design.md` 与现状对齐
  → 顶部加注说明"本文是初始草稿，当前语法以 CLAUDE.md 为准"。
- [x] OUTCAP 动态化
  → 改为 malloc(64KB) + realloc（2× growth factor）。已删除 4MB 栈数组。
- [x] `block_x/y/z` 惯例文档化
  → 创建 `docs/conventions.md`，固定 grid.x↔N（列方向）。

## 中期

- [x] FuncPrim 跨后端集中表
  → `btile_func_prims_msl[]` / `btile_func_prims_ptx[]` 集中定义在
  `btile.c`，在 `btile.h` 声明。两后端删除各自定义，改为引用。
- [x] `vec_load<N>` / `vec_store<N>` 原语
  → 共享 emitter `emit_vec_store_load()` 在 btile.c。语法 `vec_store<4>(dst, off, src)`。
  GPU：float4 指针转型（编译器自动 v4 指令）；CPU：N 次标量移动。
- [x] reg-pressure 警告
  → reg tile 声明时输出警告到 stderr。PTX 255 regs / x86 16 YMM / ARM 32 NEON / MSL 128。
- [x] Flash Attention P-in-register 路径
  → PTX 后端新增 `mma_from_reg(acc, reg_a, smem_b)`。D-format f32 →
  A-format f16 直接在寄存器打包（D→A 映射公式见注释）。Metal 不支持。

## 长期

- [ ] `backend_hip.c` (AMD CDNA)
  mfma_32x32x8 f16/bf16 + LDS。HIP kernel 源码体量和 CUDA 接近，
  预期 ~500 行。share `emit_swz_col` + 共享 element-wise 原语。
- [ ] Persistent x86/ARM kernel 模板
  当前 `int gx, gy, gz, tid, nthr` 模型 OK 但 cache-aware block
  ordering 没做（naïve `_i = tid; _i < g; _i += nthr`）。对 GEMM，Z-
  order 或 block-cyclic 能提升 L2 命中 20%+。

---

## 另立项目

### `btile-h100` — Hopper 专用
- 不扩展本 repo，共享 `btile.h` 的 lexer/symtab via `#include`
- 新原语：`tma_load / tma_store / mbarrier_init / expect / arrive / wait
  / wgmma / wgmma_fence / wgmma_commit / wgmma_wait`
- 新 Sym kind：`SYM_MBARRIER` / `SYM_TMA_DESC`
- 新 memspace：`MS_TMEM`（Tensor Memory Accumulator, SM100 Blackwell）
- Host runtime C 库（~300 行）构造 `CUtensorMap`，launch helper
- 明确放弃：phase tracking / persistent scheduler / cluster / FP8
  scale-fusion / CUDA Graph 集成
- 目标：~70% CUTLASS 性能，~2500 行代码，单人可维护
- 见顶部"Bellard 式 Hopper"立场章节

### `btile-blackwell` — SM100（更远未来）
- wgmma 升级成 `tcgen05.mma`，TMEM 专用
- 先等 PTX 文档稳定 + 至少一代硬件普及再开工