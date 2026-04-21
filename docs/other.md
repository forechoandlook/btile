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