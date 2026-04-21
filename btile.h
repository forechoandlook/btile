/* btile.h — declarations shared between the front-end and each backend.
 *
 * A backend is just a static-init-time `const Backend` instance plus
 * whatever static helpers it needs.  It includes this header and
 * exports its Backend struct; the front-end registers it by name
 * in the backend table at the bottom of btile.c.
 */
#ifndef BTILE_H
#define BTILE_H

#include <stdio.h>
#include <stdarg.h>

/* ---- output buffer (defined in btile.c) ------------------------- */
extern char *out_buf;
extern int   out_len;
extern int   indent_lvl;
void out_init(void);
void emit(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
void out_indent(void);

__attribute__((noreturn, format(printf, 1, 2)))
void die(const char *fmt, ...);

/* ---- lexer ------------------------------------------------------- */
enum {
    TK_EOF = 0,
    TK_INT = 256, TK_FLT, TK_ID, TK_STR,
    TK_LE, TK_GE, TK_EQ, TK_NE, TK_LAND, TK_LOR, TK_SHL, TK_SHR,
    TK_INC, TK_DEC, TK_PLUSEQ, TK_MINUSEQ, TK_MULEQ, TK_DIVEQ, TK_MODEQ,
    TK_ANDEQ, TK_OREQ, TK_XOREQ, TK_SHLEQ, TK_SHREQ,
    TK_KERNEL, TK_INLINE, TK_SHARED, TK_REG, TK_GLOBAL, TK_TILE,
    TK_IF, TK_ELSE, TK_FOR, TK_WHILE, TK_DO, TK_RETURN, TK_BREAK, TK_CONTINUE,
    TK_VOID, TK_CONST,
    TK_I8, TK_I16, TK_I32, TK_I64, TK_U8, TK_U16, TK_U32, TK_U64,
    TK_F16, TK_BF16, TK_F32, TK_F64
};

typedef struct {
    int  kind;
    long ival;
    double fval;
    char str[128];
    int  line, col;
} Token;

void lex_init(const char *text);
extern Token cur;
void advance(void);
int  peek_kind(void);
int  accept(int k);
void expect(int k, const char *what);
int  consume_gt(void);

/* ---- dtypes ------------------------------------------------------ */
enum {
    DT_NONE = 0, DT_VOID,
    DT_I8, DT_I16, DT_I32, DT_I64,
    DT_U8, DT_U16, DT_U32, DT_U64,
    DT_F16, DT_BF16, DT_F32, DT_F64
};

enum { MS_NONE = 0, MS_GLOBAL, MS_SHARED, MS_REG, MS_LOCAL };

const char *dtype_name(int dt);    /* canonical DSL name: "f32", "bf16"... */
int         dtype_size(int dt);    /* bytes */

/* ---- symbols ----------------------------------------------------- */
enum { SYM_VAR, SYM_PARAM, SYM_TILE };

typedef struct Sym {
    char name[64];
    int  kind;
    int  dtype;
    int  memspace;
    int  is_ptr;
    int  rank;
    int  shape[2];
    int  array_len;
    char layout[32];
    int  scope_depth;
    int  smem_offset;    /* -1 = own array; >=0 = static byte offset; -2 = dynamic expr */
    char smem_off_expr[128]; /* non-empty when smem_offset == -2 (dynamic at-offset) */
    int  swizzle_bits;   /* 0 = none; N: col ^= (row & ((1<<N)-1)) << (log2(cols)-N) */
} Sym;

Sym *sym_lookup(const char *name);

/* ---- parser hooks exposed to backends --------------------------- */
/* Parse a single expression, capture its emitted text into dst. */
void parse_expr_into(char *dst, int max);

/* ---- backend vtable --------------------------------------------- */
typedef struct {
    char name[64];
    int  dtype;
    int  memspace;
    int  is_ptr;
    int  buffer_idx;
} ParamInfo;

typedef struct { int dtype, rows, cols; const char *mat_type; } SimdMat;
typedef struct { int dt_acc, dt_a, dt_b; int r, k, c; const char *mma_fn; } MmaRule;
typedef struct { const char *name; const char *replacement; } ExprPrim;
typedef struct { const char *name; void (*fn)(void); } StmtPrim;
/* FuncPrim: rewrite name(args) → rewrite(first_arg, args).
 * first_arg: prepend this as first argument (NULL = no extra arg).
 * drop_first: if 1, drop the first argument from the original call.
 *   Use for Metal-side _sync variants that take a mask btile doesn't need. */
typedef struct {
    const char *name;
    const char *rewrite;
    const char *first_arg;
    int         drop_first;
} FuncPrim;

typedef struct Backend Backend;
struct Backend {
    const char *id;              /* "msl", "ptx", ... */
    int shared_bytes_limit;      /* per-kernel shared memory budget */

    /* lookup tables, NULL-terminated */
    const SimdMat  *simd_mats;
    const MmaRule  *mma_rules;
    const ExprPrim *expr_prims;
    const StmtPrim *stmt_prims;
    const FuncPrim *func_prims;   /* function-call rewrites: name(args) → rewrite(first_arg, args) */

    /* code emitters */
    void (*preamble)(void);
    /* Emits return-type/name/params AND the opening '{' of the kernel body.
     * CPU backends may also open an outer work-distribution for-loop. */
    void (*kernel_sig)(const char *name, const ParamInfo *params, int npar);
    void (*smem_pool_decl)(const char *name, int bytes);
    void (*tile_shared_decl)(const Sym *s);
    void (*tile_reg_decl)(const Sym *s, int has_init, const char *init_expr);
    /* Closes everything kernel_sig opened (always invoked — no NULL). */
    void (*kernel_epilogue)(void);

    /* per-backend scalar dtype -> target type spelling
     * (e.g. DT_F32 -> "float" on MSL, "f32" on PTX). */
    const char *(*scalar_type)(int dtype);

    /* Lane-stride iteration. GPU backends: lane_expr = "(int)_btile_lane"
     * (MSL) or "(int)(threadIdx.x%32)" (PTX); simd_w = 32.
     * CPU backends: lane_expr = NULL; simd_w = 1 — shared helpers emit a
     * dense inner loop and let -O3 autovectorise. */
    const char *lane_expr;
    int         simd_w;
};

extern const Backend *BE;

/* current kernel's smem pool (set by 'shared NAME[N]' declaration) */
extern char smem_pool_name[64];
extern int  smem_pool_size;

/* Stats counters — bumped by backend primitive emitters.  Printed to stderr
 * at end of parse by main().  Catches silent "wrong loop order" style bugs:
 * users read one line and see whether the generated code does redundant work. */
typedef struct {
    char kernel[64];
    int  smem_bytes;        /* 'shared smem[N]' pool size */
    int  smem_dynamic;      /* 1 if pool > 48KB on PTX (opt-in dynamic) */
    int  reg_tile_bytes;    /* sum of reg-tile sizes per thread (rough proxy) */
    int  mma_count;         /* number of mma() / mma_from_reg() calls */
    int  mma_nR, mma_nK, mma_nC;   /* last mma: loop extents (fragments) */
    int  ldmat_a;           /* effective ldmatrix-A calls per k-iter (nR*nK) */
    int  ldmat_b;           /* effective ldmatrix-B calls per k-iter (nK*nC) */
    int  async_copy_count;  /* number of async_copy calls (per-chunk, in loops) */
    int  async_copy_bytes;  /* sum of their nbytes literals (if int) */
} BtileStats;
extern BtileStats bt_stats;

const SimdMat *find_simd_mat(int dt, int r, int c);
const MmaRule *find_mma_rule(int acc, int a, int b, int r, int k, int c);

/* Swizzle: single source of truth for the XOR-swizzle address formula.
 * Emits a C expression `(col)` if s->swizzle_bits == 0, otherwise
 * `((col) ^ (((row) & MASK) << SHIFT))`, where
 *   MASK  = (1 << swizzle_bits) - 1
 *   SHIFT = log2(cols) - swizzle_bits
 * Called from both mma emitters (PTX ldmatrix) and the user-level `swz()`
 * expression primitive.  Callers should wrap this in '[' ']' themselves. */
void emit_swz_col(const Sym *s, const char *row_expr, const char *col_expr);

/* ---- emit dispatch (defined in btile.c) ------------------------- */
int emit_primitive_expr(void);   /* dispatches BE->expr_prims table */
int emit_primitive_stmt(void);   /* dispatches BE->stmt_prims table + vec_store/load */

/* ---- shared element-wise emitters (defined in btile_emit.c) ----- *
 * Registered by every backend through its stmt_prims table.
 * They use BE->lane_expr / BE->simd_w to choose GPU lane-stride or
 * CPU dense loop. */
void emit_gather(void);
void emit_scatter(void);
void emit_transpose(void);
void emit_dequant(void);
void emit_dequant4(void);
void emit_conv_mma(void);

/* ---- portable warp-primitive FuncPrim tables (defined in btile_emit.c) --- */
extern const FuncPrim btile_func_prims_msl[];
extern const FuncPrim btile_func_prims_ptx[];

/* ---- backend registry ------------------------------------------- */
extern const Backend backend_msl;
extern const Backend backend_ptx;
extern const Backend backend_x86;
extern const Backend backend_arm;
extern const Backend backend_hip;

#endif /* BTILE_H */
