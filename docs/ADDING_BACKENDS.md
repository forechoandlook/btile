# 加一个后端

前提：你知道目标语言（PTX / HIP / SPIR-V / 机器码 / 甚至 C 源）里 tile、mma、barrier、shared memory 怎么写。编译器不帮你把概念翻译到目标——只帮你按数据表按顺序发射字符串。

---

## 步骤

### 1. 新建 `backend_<id>.c`

最小骨架（照着 `backend_msl.c` 改）：

```c
#include "btile.h"
#include <string.h>

/* scalar dtype → 目标类型字符串（parser 声明标量时用）*/
static const char *<id>_scalar_type(int dt) {
    switch (dt) {
    case DT_F32: return ".f32";     /* PTX 风格 */
    case DT_I32: return ".s32";
    /* ... */
    default: return "?";
    }
}

/* ---- tables ---- */
static const SimdMat  <id>_simd_mats[]  = {
    /* { DT_F32, 16, 8, "<PTX fragment type>" }, ... */
    { 0, 0, 0, NULL }
};

static const MmaRule  <id>_mma_rules[]  = {
    /* { DT_F32, DT_F16, DT_F16, 16, 16, 8, "mma.sync.aligned..." }, ... */
    { 0, 0, 0, 0, 0, 0, NULL }
};

static const ExprPrim <id>_expr_prims[] = {
    /* { "block_x", "%ctaid.x" }, ...  */
    { NULL, NULL }
};

/* ---- emitters ---- */
static void <id>_preamble(void) {
    /* PTX: ".version 7.5\n.target sm_80\n..." */
}

static void <id>_kernel_sig(const char *name, const ParamInfo *p, int npar) {
    /* 函数签名 + 加 builtin 参数（tid / ctaid / ...） */
}

static void <id>_tile_shared_decl(const Sym *s) {
    /* shared memory 分配；PTX 是 `.shared .align N .b8 name[bytes];` */
}

static void <id>_tile_reg_decl(const Sym *s, int has_init, const char *init_expr) {
    /* reg tile 声明。大 reg tile 展开成 fragment 数组 + init loop。
     * 参照 msl_tile_reg_decl 的 [nR][nC] 套路。 */
}

/* 一个 emitter 对应一条 statement 原语 —— 见 docs/ADDING_PRIMITIVES.md */
static void <id>_emit_mma(void)     { /* ... */ }
static void <id>_emit_barrier(void) { /* ... */ }
/* ... */

static const StmtPrim <id>_stmt_prims[] = {
    { "mma",     <id>_emit_mma     },
    { "barrier", <id>_emit_barrier },
    /* ... */
    { NULL, NULL }
};

/* ---- register ---- */
const Backend backend_<id> = {
    .id                 = "<id>",
    .shared_bytes_limit = 48 * 1024,   /* 按目标硬件设定 */
    .simd_mats          = <id>_simd_mats,
    .mma_rules          = <id>_mma_rules,
    .expr_prims         = <id>_expr_prims,
    .stmt_prims         = <id>_stmt_prims,
    .preamble           = <id>_preamble,
    .kernel_sig         = <id>_kernel_sig,
    .tile_shared_decl   = <id>_tile_shared_decl,
    .tile_reg_decl      = <id>_tile_reg_decl,
    .scalar_type        = <id>_scalar_type,
};
```

### 2. 在 `btile.h` 末尾声明导出

```c
extern const Backend backend_<id>;
```

### 3. 在 `btile.c` 的 `backends[]` 数组里加一行

```c
static const Backend *backends[] = {
    &backend_msl,
    &backend_<id>,    /* 新增 */
    NULL
};
```

### 4. `Makefile` 的 `BTILE_SRCS` 加源文件

```make
BTILE_SRCS := btile.c backend_msl.c backend_<id>.c
```

### 5. 调用

```
./btile -b <id> examples/gemm.btile -o gemm.<ext>
```

---

## 四张表的语义

| 表 | 键 | 值 |
|---|---|---|
| `SimdMat[]` | `(dtype, rows, cols)` | fragment 类型字符串 |
| `MmaRule[]` | `(dt_acc, dt_a, dt_b, r, k, c)` | mma 指令/函数名 |
| `ExprPrim[]` | 原语名 | 目标替换字符串（无参数） |
| `StmtPrim[]` | 原语名 | emitter 函数指针（前端会调） |

**所有表都以零/NULL 终止**。`find_simd_mat` / `find_mma_rule` 都是线性查。没匹配 → 上层 `die()`，明确拒绝，不装 portable。

---

## 四个函数指针

| 指针 | 调用时机 |
|---|---|
| `preamble()` | parse_unit 最前面；用于 `#include` / `.version` |
| `kernel_sig(name, params, npar)` | 进入 `__kernel` 函数时 |
| `tile_shared_decl(sym)` | `shared tile<...> name[...];` 时 |
| `tile_reg_decl(sym, has_init, init)` | `reg tile<...> name [= init];` 时 |
| `scalar_type(dt)` | `i32 x = ...;` 这种标量声明时 |

---

## 目标平台提示

### PTX（NVIDIA）
- `mma.sync.aligned.*` / `wgmma.mma_async` 指令族
- reg 是 `.b32` / `.f32` 虚拟寄存器；PTX 本身 SSA，**寄存器分配甩给 ptxas**
- shared memory：`.shared .align N .b8 buf[bytes];`
- kernel 签名：`.visible .entry foo(.param .u64 A, ...)` + `ld.param.u64`

### HIP/GCN（AMD CDNA）
- `v_mfma_*` 指令族
- reg 是 v 系列寄存器
- 类似 PTX，但 ISA 不同

### x86 AVX-512 / AMX
- 直写机器码（参考 libtcc）
- 没有 tile 硬件（AVX-512 的 16 ymm 只能软件展开）；AMX 有 tile 寄存器，Intel 专属
- 寄存器分配自己做（线性扫描，溢出 die）

### SME（Apple M4+ / ARMv9.2）
- 真 ZA tile 寄存器，是 tile DSL 最自然的对应
- 现阶段 Apple 在 Metal 里仍走 simdgroup_matrix 那条路，SME 暴露面有限

### MSL（Apple M 系列）
- 已实现，参考 `backend_msl.c` 当模板

---

## 为什么独立文件

- 加硬件 = 新文件 + 三处一行改动（header、数组、Makefile）
- 各后端独立编译单元，互不污染
- 一个后端坏了别人还能编
- 隔离诊断：`cc btile.c backend_ptx.c -o ptx_only` 单独测某后端
