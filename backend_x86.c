/* backend_x86.c — x86 AVX2 backend for btile.
 *
 * Emits C with AVX2 intrinsics.  Compile with: cc -O3 -march=native foo.c
 *
 * reg tile<f32, M, N>  →  __m256 name[M][N/8]   (N must be multiple of 8)
 * shared tile<f32,M,N> →  __attribute__((aligned(32))) float name[M][N]  (stack / caller buf)
 * mma(acc, A, B)       →  broadcast + _mm256_fmadd_ps loops
 *
 * Threading (tid/nthr model):
 *   The generated function takes (gx, gy, gz, tid, nthr) as extra parameters.
 *   block_x/y/z() resolve to _bx/_by/_bz from an outer work-distribution loop.
 *   The caller creates threads; each calls the same function with its own tid.
 *   No OpenMP or pthread dependency in the generated code.
 */
#include "btile.h"
#include <string.h>

#define X86_SIMD_W 8   /* AVX2: 256-bit / 4-byte float = 8 lanes */

/* ---- scalar dtype → C type ---- */
static const char *dtype_x86(int dt) {
    switch (dt) {
    case DT_VOID: return "void";
    case DT_I8:   return "char";           case DT_I16: return "short";
    case DT_I32:  return "int";            case DT_I64: return "long long";
    case DT_U8:   return "unsigned char";  case DT_U16: return "unsigned short";
    case DT_U32:  return "unsigned int";   case DT_U64: return "unsigned long long";
    case DT_F16:  return "_Float16";
    case DT_F32:  return "float";          case DT_F64: return "double";
    default: return "/*bad dtype*/";
    }
}

/* ---- tables ---- */

/* x86 has no hardware matrix fragments; simd_mats unused. */
static const SimdMat x86_simd_mats[] = { { 0, 0, 0, NULL } };

/* mma_fn field unused — emit_mma generates intrinsics directly. */
static const MmaRule x86_mma_rules[] = {
    { DT_F32, DT_F32, DT_F32, 0, 0, 0, "fmadd" },
    { 0, 0, 0, 0, 0, 0, NULL }
};

/* x86 has no GPU-style warp intrinsics — leave func_prims empty. */
static const FuncPrim x86_func_prims[] = { { NULL, NULL, NULL, 0 } };

static const ExprPrim x86_expr_prims[] = {
    { "block_x",    "_bx" },
    { "block_y",    "_by" },
    { "block_z",    "_bz" },
    { "thread_x",   "0"   },
    { "thread_y",   "0"   },
    { "thread_z",   "0"   },
    { "simd_lane",  "0"   },
    { "simd_group", "0"   },
    { NULL, NULL }
};

/* ---- emitters ---- */

static void x86_preamble(void) {
    emit("#include <immintrin.h>\n");
    emit("#include <math.h>\n\n");
}

/* Kernel signature + outer tid/nthr work-distribution loop.
 * kernel_sig opens { function { for-loop, kernel_epilogue closes both. */
static void x86_kernel_sig(const char *name, const ParamInfo *p, int npar) {
    emit("void %s(\n", name);
    for (int i = 0; i < npar; i++) {
        emit("    %s", dtype_x86(p[i].dtype));
        if (p[i].is_ptr) emit(" *");
        else              emit(" ");
        emit("%s,\n", p[i].name);
    }
    emit("    int gx, int gy, int gz,\n");
    emit("    int tid, int nthr)\n");
    emit("{\n");
    /* 4×4 super-block ordering: each thread owns SB_N consecutive super-blocks
     * (stride nthr), processing 4×4 tiles within each super-block before
     * moving on.  Tiles in a super-block share A rows and B columns → better
     * L2 reuse than naïve linear tile ordering. */
    emit("    int _sbx = (gx + 3) / 4, _sby = (gy + 3) / 4;\n");
    emit("    int _nsb = _sbx * _sby;\n");
    emit("    for (int _i = tid; _i < _nsb * gz; _i += nthr) {\n");
    emit("        int _bz = _i / _nsb;\n");
    emit("        int _sb = _i %% _nsb;\n");
    emit("        int _sbxi = _sb %% _sbx, _sbyi = _sb / _sbx;\n");
    emit("        for (int _dy = 0; _dy < 4; _dy++)\n");
    emit("        for (int _dx = 0; _dx < 4; _dx++) {\n");
    emit("            int _bx = _sbxi * 4 + _dx, _by = _sbyi * 4 + _dy;\n");
    emit("            if (_bx >= gx || _by >= gy) continue;\n");
}

static void x86_kernel_epilogue(void) {
    emit("        }\n");   /* close _dx/_dy loops */
    emit("    }\n");       /* close _i loop */
    emit("}\n");           /* close function */
}

static void x86_smem_pool_decl(const char *name, int bytes) {
    emit("__attribute__((aligned(32))) char %s[%d];\n", name, bytes);
}

static void x86_tile_shared_decl(const Sym *s) {
    out_indent();
    if (s->smem_offset >= 0) {
        emit("%s (*%s)[%d] = (%s (*)[%d])((char*)%s + %d);\n",
             dtype_x86(s->dtype), s->name, s->shape[1],
             dtype_x86(s->dtype), s->shape[1],
             smem_pool_name, s->smem_offset);
        return;
    }
    if (s->smem_offset == -2) {
        emit("%s (*%s)[%d] = (%s (*)[%d])((char*)%s + (%s));\n",
             dtype_x86(s->dtype), s->name, s->shape[1],
             dtype_x86(s->dtype), s->shape[1],
             smem_pool_name, s->smem_off_expr);
        return;
    }
    emit("__attribute__((aligned(32))) %s %s", dtype_x86(s->dtype), s->name);
    if (s->array_len) emit("[%d]", s->array_len);
    emit("[%d][%d];\n", s->shape[0], s->shape[1]);
}

/* reg tile<f32, M, N>  →  __m256 name[M][N/8]
 * Only f32 supported for now (AVX2 float); N must be multiple of 8. */
static void x86_tile_reg_decl(const Sym *s, int has_init, const char *init_expr) {
    if (s->array_len) die("reg tile pipeline arrays not supported on x86 (tile '%s')", s->name);
    int R = s->shape[0], C = s->shape[1];
    if (s->dtype != DT_F32) die("x86 reg tile: only f32 supported (tile '%s')", s->name);
    if (C % X86_SIMD_W) die("x86 reg tile: cols must be multiple of %d (tile '%s': %dx%d)",
                             X86_SIMD_W, s->name, R, C);
    int nV = C / X86_SIMD_W;

    /* AVX2 has 16 ymm registers; ≤14 keeps 2 free for broadcast + temps */
    if (R * nV > 14)
        fprintf(stderr, "btile warning: reg tile '%s': %d×%d = %d AVX2 regs > 14, may spill\n",
                s->name, R, nV, R * nV);

    out_indent();
    emit("__m256 %s[%d][%d];\n", s->name, R, nV);
    if (has_init) {
        /* init_expr is a scalar (e.g. "0"); broadcast to all lanes. */
        out_indent();
        emit("for (int __i = 0; __i < %d; __i++)"
             " for (int __j = 0; __j < %d; __j++)"
             " %s[__i][__j] = _mm256_set1_ps(%s);\n",
             R, nV, s->name, init_expr);
    }
}

/* mma(acc, A, B)
 * acc: reg tile<f32, M, N>  →  __m256 acc[M][N/8]
 * A:   shared tile<f32, M, K>
 * B:   shared tile<f32, K, N>
 * Inner loop: for each (mi, ki), broadcast A[mi][ki], FMA with each B row chunk. */
static void x86_emit_mma(void) {
    advance();
    expect('(', "(");
    char acc_n[64]; snprintf(acc_n, 64, "%s", cur.str); advance();
    expect(',', ",");
    char a_n[64];   snprintf(a_n, 64, "%s", cur.str); advance();
    expect(',', ",");
    char b_n[64];   snprintf(b_n, 64, "%s", cur.str); advance();
    expect(')', ")"); expect(';', ";");

    Sym *sacc = sym_lookup(acc_n);
    Sym *sa   = sym_lookup(a_n);
    Sym *sb   = sym_lookup(b_n);
    if (!sacc || sacc->kind != SYM_TILE || sacc->memspace != MS_REG)
        die("mma: '%s' is not a reg tile", acc_n);
    if (!sa || sa->kind != SYM_TILE || sa->memspace != MS_SHARED)
        die("mma: '%s' is not a shared tile", a_n);
    if (!sb || sb->kind != SYM_TILE || sb->memspace != MS_SHARED)
        die("mma: '%s' is not a shared tile", b_n);
    if (sa->swizzle_bits > 0) die("mma: x86 backend does not support swizzled A tile '%s'", a_n);
    if (sb->swizzle_bits > 0) die("mma: x86 backend does not support swizzled B tile '%s'", b_n);

    int M = sacc->shape[0], N = sacc->shape[1], K = sa->shape[1];
    if (sa->shape[0] != M)  die("mma: A.rows(%d) != acc.rows(%d)", sa->shape[0], M);
    if (sb->shape[0] != K)  die("mma: B.rows(%d) != A.cols(%d)", sb->shape[0], K);
    if (sb->shape[1] != N)  die("mma: B.cols(%d) != acc.cols(%d)", sb->shape[1], N);
    if (N % X86_SIMD_W) die("mma: N=%d must be multiple of %d", N, X86_SIMD_W);

    int nV = N / X86_SIMD_W;

    /* Outer-product micro-kernel: hoist B's vector loads out of the mi loop
     * so each B row-chunk is fetched once per ki and reused by all M rows.
     * Register pressure: nV B vectors + 1 A broadcast + accumulators.
     * GCC/Clang register-allocate __b[] into YMM when nV is small and the
     * array's address isn't taken. */
    out_indent(); emit("{\n"); indent_lvl++;
    out_indent();
    emit("for (int __ki = 0; __ki < %d; __ki++) {\n", K);
    indent_lvl++;
    out_indent(); emit("__m256 __b[%d];\n", nV);
    out_indent();
    emit("for (int __ni = 0; __ni < %d; __ni++)"
         " __b[__ni] = _mm256_loadu_ps(&%s[__ki][__ni*%d]);\n",
         nV, b_n, X86_SIMD_W);
    out_indent();
    emit("for (int __mi = 0; __mi < %d; __mi++) {\n", M);
    indent_lvl++;
    out_indent(); emit("__m256 _a = _mm256_set1_ps(%s[__mi][__ki]);\n", a_n);
    out_indent();
    emit("for (int __ni = 0; __ni < %d; __ni++)\n", nV);
    out_indent();
    emit("    %s[__mi][__ni] = _mm256_fmadd_ps(_a, __b[__ni], %s[__mi][__ni]);\n",
         acc_n, acc_n);
    indent_lvl--; out_indent(); emit("}\n"); /* mi */
    indent_lvl--; out_indent(); emit("}\n"); /* ki */
    indent_lvl--; out_indent(); emit("}\n");
}

static void x86_emit_barrier(void) {
    advance(); expect('(', "("); expect(')', ")"); expect(';', ";");
    /* single-threaded per block — no barrier needed */
}

static void x86_emit_fence(void) {
    advance(); expect('(', "("); expect(')', ")"); expect(';', ";");
    out_indent(); emit("_mm_sfence();\n");
}

/* store(ptr, stride, reg_tile) */
static void x86_emit_store(void) {
    advance();
    expect('(', "(");
    char ptr[512];    parse_expr_into(ptr, sizeof(ptr));
    expect(',', ",");
    char stride[256]; parse_expr_into(stride, sizeof(stride));
    expect(',', ",");
    char tname[64];   snprintf(tname, 64, "%s", cur.str); advance();
    expect(')', ")"); expect(';', ";");

    Sym *s = sym_lookup(tname);
    if (!s || s->kind != SYM_TILE || s->memspace != MS_REG)
        die("store: '%s' is not a reg tile", tname);
    int R = s->shape[0], nV = s->shape[1] / X86_SIMD_W;

    out_indent();
    emit("for (int __mi = 0; __mi < %d; __mi++)"
         " for (int __ni = 0; __ni < %d; __ni++)\n", R, nV);
    out_indent();
    emit("    _mm256_storeu_ps((%s) + __mi*(%s) + __ni*%d, %s[__mi][__ni]);\n",
         ptr, stride, X86_SIMD_W, tname);
}

/* load(reg_tile, ptr, stride) */
static void x86_emit_load(void) {
    advance();
    expect('(', "(");
    char tname[64]; snprintf(tname, 64, "%s", cur.str); advance();
    expect(',', ",");
    char ptr[512];    parse_expr_into(ptr, sizeof(ptr));
    expect(',', ",");
    char stride[256]; parse_expr_into(stride, sizeof(stride));
    expect(')', ")"); expect(';', ";");

    Sym *s = sym_lookup(tname);
    if (!s || s->kind != SYM_TILE || s->memspace != MS_REG)
        die("load: '%s' is not a reg tile", tname);
    int R = s->shape[0], nV = s->shape[1] / X86_SIMD_W;

    out_indent();
    emit("for (int __mi = 0; __mi < %d; __mi++)"
         " for (int __ni = 0; __ni < %d; __ni++)\n", R, nV);
    out_indent();
    emit("    %s[__mi][__ni] = _mm256_loadu_ps((%s) + __mi*(%s) + __ni*%d);\n",
         tname, ptr, stride, X86_SIMD_W);
}

/* Horizontal reduction of one __m256 to a scalar float using AVX2. */
static void emit_hreduce_avx2(const char *op) {
    /* Strategy: add upper/lower halves → 128-bit, then two haddps. */
    out_indent(); emit("__m128 _lo = _mm256_castps256_ps128(_vacc);\n");
    out_indent(); emit("__m128 _hi = _mm256_extractf128_ps(_vacc, 1);\n");
    if (!strcmp(op, "sum")) {
        out_indent(); emit("_lo = _mm_add_ps(_lo, _hi);\n");
        out_indent(); emit("_lo = _mm_hadd_ps(_lo, _lo);\n");
        out_indent(); emit("_lo = _mm_hadd_ps(_lo, _lo);\n");
    } else if (!strcmp(op, "max")) {
        out_indent(); emit("_lo = _mm_max_ps(_lo, _hi);\n");
        out_indent(); emit("_lo = _mm_max_ps(_lo, _mm_movehl_ps(_lo, _lo));\n");
        out_indent(); emit("_lo = _mm_max_ss(_lo, _mm_shuffle_ps(_lo,_lo,1));\n");
    } else {
        out_indent(); emit("_lo = _mm_min_ps(_lo, _hi);\n");
        out_indent(); emit("_lo = _mm_min_ps(_lo, _mm_movehl_ps(_lo, _lo));\n");
        out_indent(); emit("_lo = _mm_min_ss(_lo, _mm_shuffle_ps(_lo,_lo,1));\n");
    }
    out_indent(); emit("_vres = _mm_cvtss_f32(_lo);\n");
}

/* pool(sum|max|min, rows|cols, result[], shared_tile)
 * On x86 there are no SIMD lanes in the GPU sense — we process all elements
 * using AVX2 vector accumulators. */
static void x86_emit_pool(void) {
    advance();
    expect('(', "(");
    char op[16];   snprintf(op,   16, "%s", cur.str); advance();
    expect(',', ",");
    char axis[16]; snprintf(axis, 16, "%s", cur.str); advance();
    expect(',', ",");
    char rname[64]; snprintf(rname, 64, "%s", cur.str); advance();
    expect(',', ",");
    char tname[64]; snprintf(tname, 64, "%s", cur.str); advance();
    expect(')', ")"); expect(';', ";");

    Sym *s = sym_lookup(tname);
    if (!s || s->kind != SYM_TILE || s->memspace != MS_SHARED)
        die("pool: '%s' is not a shared tile", tname);
    int R = s->shape[0], C = s->shape[1];

    const char *vinit, *vop_fn;
    if      (!strcmp(op, "sum")) { vinit = "_mm256_setzero_ps()"; vop_fn = "_mm256_add_ps"; }
    else if (!strcmp(op, "max")) { vinit = "_mm256_set1_ps(-3.402823466e+38f)"; vop_fn = "_mm256_max_ps"; }
    else if (!strcmp(op, "min")) { vinit = "_mm256_set1_ps( 3.402823466e+38f)"; vop_fn = "_mm256_min_ps"; }
    else die("pool: unknown op '%s'", op);

    int along_cols = !strcmp(axis, "cols");   /* reduce cols → one value per row */
    out_indent(); emit("{\n"); indent_lvl++;
    out_indent(); emit("float _vres;\n");
    out_indent(); emit("__m256 _vacc;\n");

    if (along_cols) {
        if (C % X86_SIMD_W)
            die("pool cols: C=%d must be multiple of %d for x86 backend", C, X86_SIMD_W);
        int nV = C / X86_SIMD_W;
        out_indent(); emit("for (int __r = 0; __r < %d; __r++) {\n", R); indent_lvl++;
        out_indent(); emit("_vacc = %s;\n", vinit);
        out_indent(); emit("for (int __v = 0; __v < %d; __v++)\n", nV);
        out_indent(); emit("    _vacc = %s(_vacc, _mm256_loadu_ps(&%s[__r][__v*%d]));\n",
                           vop_fn, tname, X86_SIMD_W);
        emit_hreduce_avx2(op);
        out_indent(); emit("%s[__r] = _vres;\n", rname);
        indent_lvl--; out_indent(); emit("}\n");
    } else {
        /* reduce rows → one value per col */
        if (C % X86_SIMD_W)
            die("pool rows: C=%d must be multiple of %d for x86 backend", C, X86_SIMD_W);
        int nV = C / X86_SIMD_W;
        /* Use a vector accumulator per col-chunk, then store. */
        out_indent(); emit("__m256 _col_acc[%d];\n", nV);
        out_indent(); emit("for (int __v = 0; __v < %d; __v++) _col_acc[__v] = %s;\n", nV, vinit);
        out_indent(); emit("for (int __r = 0; __r < %d; __r++)\n", R);
        out_indent(); emit("    for (int __v = 0; __v < %d; __v++)\n", nV);
        out_indent(); emit("        _col_acc[__v] = %s(_col_acc[__v],"
                           " _mm256_loadu_ps(&%s[__r][__v*%d]));\n",
                           vop_fn, tname, X86_SIMD_W);
        /* store result: each col-chunk has 8 reduced values */
        out_indent(); emit("for (int __v = 0; __v < %d; __v++)\n", nV);
        out_indent(); emit("    _mm256_storeu_ps(&%s[__v*%d], _col_acc[__v]);\n",
                           rname, X86_SIMD_W);
    }
    indent_lvl--; out_indent(); emit("}\n");
}

/* prefetch(ptr) → _mm_prefetch with T0 hint (L1 cache). */
static void x86_emit_prefetch(void) {
    advance(); expect('(', "(");
    char ptr[512]; parse_expr_into(ptr, sizeof(ptr));
    expect(')', ")"); expect(';', ";");
    out_indent(); emit("_mm_prefetch((const char*)(%s), _MM_HINT_T0);\n", ptr);
}

static const StmtPrim x86_stmt_prims[] = {
    { "mma",      x86_emit_mma      },
    { "barrier",  x86_emit_barrier  },
    { "fence",    x86_emit_fence    },
    { "store",    x86_emit_store    },
    { "load",     x86_emit_load     },
    { "prefetch", x86_emit_prefetch },
    { "pool",       x86_emit_pool   },
    { "gather",     emit_gather     },  /* shared (btile.c) */
    { "scatter",    emit_scatter    },
    { "transpose",  emit_transpose  },
    { "dequant",    emit_dequant    },
    { "dequant4",   emit_dequant4   },
    { "conv_mma",   emit_conv_mma   },
    { NULL, NULL }
};

const Backend backend_x86 = {
    .id                 = "x86",
    .shared_bytes_limit = 512 * 1024,   /* L1 cache budget hint (~512KB) */
    .simd_mats          = x86_simd_mats,
    .mma_rules          = x86_mma_rules,
    .expr_prims         = x86_expr_prims,
    .stmt_prims         = x86_stmt_prims,
    .func_prims         = x86_func_prims,
    .preamble           = x86_preamble,
    .kernel_sig         = x86_kernel_sig,
    .kernel_epilogue    = x86_kernel_epilogue,
    .smem_pool_decl     = x86_smem_pool_decl,
    .tile_shared_decl   = x86_tile_shared_decl,
    .tile_reg_decl      = x86_tile_reg_decl,
    .scalar_type        = dtype_x86,
    .lane_expr          = NULL,   /* dense scalar loop, -O3 autovectorises */
    .simd_w             = 1,
};
