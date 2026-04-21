/* backend_arm.c — ARM NEON backend for btile.
 *
 * 生成带 NEON intrinsic 的 C 代码。编译：cc -O3 -march=native foo.c
 *
 * reg tile<f32, M, N>  →  float32x4_t name[M][N/4]   (N 须为 4 的倍数)
 * shared tile<f32,M,N> →  __attribute__((aligned(16))) float name[M][N]  (栈上)
 * mma(acc, A, B)       →  vdupq_n_f32 broadcast + vfmaq_f32 循环
 *
 * 线程模型（tid/nthr）：与 x86 后端相同。
 * 调用方建线程，每个线程以自己的 tid 调用同一函数。生成代码无线程依赖。
 */
#include "btile.h"
#include <string.h>

#define ARM_SIMD_W 4   /* NEON float32x4_t = 4 lanes */

/* ---- 标量 dtype → C 类型 ---- */
static const char *dtype_arm(int dt) {
    switch (dt) {
    case DT_VOID: return "void";
    case DT_I8:   return "int8_t";    case DT_I16: return "int16_t";
    case DT_I32:  return "int32_t";   case DT_I64: return "int64_t";
    case DT_U8:   return "uint8_t";   case DT_U16: return "uint16_t";
    case DT_U32:  return "uint32_t";  case DT_U64: return "uint64_t";
    case DT_F16:  return "__fp16";
    case DT_F32:  return "float";     case DT_F64: return "double";
    default: return "/*bad dtype*/";
    }
}

/* ---- 查找表 ---- */

static const SimdMat arm_simd_mats[] = { { 0, 0, 0, NULL } };

static const MmaRule arm_mma_rules[] = {
    { DT_F32, DT_F32, DT_F32, 0, 0, 0, "vfmaq_f32" },
    { 0, 0, 0, 0, 0, 0, NULL }
};

static const FuncPrim arm_func_prims[] = { { NULL, NULL, NULL, 0 } };

static const ExprPrim arm_expr_prims[] = {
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

static void arm_preamble(void) {
    emit("#include <arm_neon.h>\n");
    emit("#include <stdint.h>\n");
    emit("#include <math.h>\n\n");
}

static void arm_kernel_sig(const char *name, const ParamInfo *p, int npar) {
    emit("void %s(\n", name);
    for (int i = 0; i < npar; i++) {
        emit("    %s", dtype_arm(p[i].dtype));
        if (p[i].is_ptr) emit(" *");
        else              emit(" ");
        emit("%s,\n", p[i].name);
    }
    emit("    int gx, int gy, int gz,\n");
    emit("    int tid, int nthr)\n");
    emit("{\n");
    /* 4×4 super-block ordering — same as x86 backend. */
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

static void arm_kernel_epilogue(void) {
    emit("        }\n");   /* close _dx/_dy loops */
    emit("    }\n");       /* close _i loop */
    emit("}\n");           /* close function */
}

static void arm_smem_pool_decl(const char *name, int bytes) {
    emit("__attribute__((aligned(16))) char %s[%d];\n", name, bytes);
}

static void arm_tile_shared_decl(const Sym *s) {
    out_indent();
    if (s->smem_offset >= 0) {
        emit("%s (*%s)[%d] = (%s (*)[%d])((char*)%s + %d);\n",
             dtype_arm(s->dtype), s->name, s->shape[1],
             dtype_arm(s->dtype), s->shape[1],
             smem_pool_name, s->smem_offset);
        return;
    }
    emit("__attribute__((aligned(16))) %s %s", dtype_arm(s->dtype), s->name);
    if (s->array_len) emit("[%d]", s->array_len);
    emit("[%d][%d];\n", s->shape[0], s->shape[1]);
}

/* reg tile<f32, M, N>  →  float32x4_t name[M][N/4] */
static void arm_tile_reg_decl(const Sym *s, int has_init, const char *init_expr) {
    if (s->array_len) die("reg tile pipeline arrays not supported on ARM (tile '%s')", s->name);
    int R = s->shape[0], C = s->shape[1];
    if (s->dtype != DT_F32) die("ARM reg tile: only f32 supported (tile '%s')", s->name);
    if (C % ARM_SIMD_W) die("ARM reg tile: cols must be multiple of %d (tile '%s': %dx%d)",
                             ARM_SIMD_W, s->name, R, C);
    int nV = C / ARM_SIMD_W;

    out_indent();
    emit("float32x4_t %s[%d][%d];\n", s->name, R, nV);
    if (has_init) {
        out_indent();
        emit("for (int __i = 0; __i < %d; __i++)"
             " for (int __j = 0; __j < %d; __j++)"
             " %s[__i][__j] = vdupq_n_f32(%s);\n",
             R, nV, s->name, init_expr);
    }
}

/* mma(acc, A, B)
 * acc: reg tile<f32,M,N>  →  float32x4_t acc[M][N/4]
 * A:   shared tile<f32,M,K>
 * B:   shared tile<f32,K,N>
 * vfmaq_f32(a, b, c) = a + b*c */
static void arm_emit_mma(void) {
    advance();
    expect('(', "(");
    char acc_n[64]; snprintf(acc_n, 64, "%s", cur.str); advance();
    expect(',', ",");
    char a_n[64];   snprintf(a_n,   64, "%s", cur.str); advance();
    expect(',', ",");
    char b_n[64];   snprintf(b_n,   64, "%s", cur.str); advance();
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
    if (sa->swizzle_bits > 0) die("mma: ARM backend does not support swizzled A tile '%s'", a_n);
    if (sb->swizzle_bits > 0) die("mma: ARM backend does not support swizzled B tile '%s'", b_n);

    int M = sacc->shape[0], N = sacc->shape[1], K = sa->shape[1];
    if (sa->shape[0] != M)  die("mma: A.rows(%d) != acc.rows(%d)", sa->shape[0], M);
    if (sb->shape[0] != K)  die("mma: B.rows(%d) != A.cols(%d)", sb->shape[0], K);
    if (sb->shape[1] != N)  die("mma: B.cols(%d) != acc.cols(%d)", sb->shape[1], N);
    if (N % ARM_SIMD_W) die("mma: N=%d must be multiple of %d", N, ARM_SIMD_W);

    int nV = N / ARM_SIMD_W;

    /* Outer-product micro-kernel — hoist B loads out of the mi loop.
     * Same reuse pattern as x86 AVX2; each B vector is fetched once per ki. */
    out_indent(); emit("{\n"); indent_lvl++;
    out_indent();
    emit("for (int __ki = 0; __ki < %d; __ki++) {\n", K);
    indent_lvl++;
    out_indent(); emit("float32x4_t __b[%d];\n", nV);
    out_indent();
    emit("for (int __ni = 0; __ni < %d; __ni++)"
         " __b[__ni] = vld1q_f32(&%s[__ki][__ni*%d]);\n",
         nV, b_n, ARM_SIMD_W);
    out_indent();
    emit("for (int __mi = 0; __mi < %d; __mi++) {\n", M);
    indent_lvl++;
    out_indent(); emit("float32x4_t _a = vdupq_n_f32(%s[__mi][__ki]);\n", a_n);
    out_indent();
    emit("for (int __ni = 0; __ni < %d; __ni++)\n", nV);
    out_indent();
    emit("    %s[__mi][__ni] = vfmaq_f32(%s[__mi][__ni], _a, __b[__ni]);\n",
         acc_n, acc_n);
    indent_lvl--; out_indent(); emit("}\n"); /* mi */
    indent_lvl--; out_indent(); emit("}\n"); /* ki */
    indent_lvl--; out_indent(); emit("}\n");
}

static void arm_emit_barrier(void) {
    advance(); expect('(', "("); expect(')', ")"); expect(';', ";");
    /* 单线程 per block，无需 barrier */
}

static void arm_emit_fence(void) {
    advance(); expect('(', "("); expect(')', ")"); expect(';', ";");
    out_indent(); emit("__dmb(sy);\n");
}

/* store(ptr, stride, reg_tile) */
static void arm_emit_store(void) {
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
    int R = s->shape[0], nV = s->shape[1] / ARM_SIMD_W;

    out_indent();
    emit("for (int __mi = 0; __mi < %d; __mi++)"
         " for (int __ni = 0; __ni < %d; __ni++)\n", R, nV);
    out_indent();
    emit("    vst1q_f32((%s) + __mi*(%s) + __ni*%d, %s[__mi][__ni]);\n",
         ptr, stride, ARM_SIMD_W, tname);
}

/* load(reg_tile, ptr, stride) */
static void arm_emit_load(void) {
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
    int R = s->shape[0], nV = s->shape[1] / ARM_SIMD_W;

    out_indent();
    emit("for (int __mi = 0; __mi < %d; __mi++)"
         " for (int __ni = 0; __ni < %d; __ni++)\n", R, nV);
    out_indent();
    emit("    %s[__mi][__ni] = vld1q_f32((%s) + __mi*(%s) + __ni*%d);\n",
         tname, ptr, stride, ARM_SIMD_W);
}

/* pool(sum|max|min, rows|cols, result[], shared_tile)
 * 水平规约用 ARMv8.1+ 原语（Apple M1/M2/M3 均支持）：
 *   vaddvq_f32 / vmaxvq_f32 / vminvq_f32 */
static void arm_emit_pool(void) {
    advance();
    expect('(', "(");
    char op[16];    snprintf(op,   16, "%s", cur.str); advance();
    expect(',', ",");
    char axis[16];  snprintf(axis, 16, "%s", cur.str); advance();
    expect(',', ",");
    char rname[64]; snprintf(rname, 64, "%s", cur.str); advance();
    expect(',', ",");
    char tname[64]; snprintf(tname, 64, "%s", cur.str); advance();
    expect(')', ")"); expect(';', ";");

    Sym *s = sym_lookup(tname);
    if (!s || s->kind != SYM_TILE || s->memspace != MS_SHARED)
        die("pool: '%s' is not a shared tile", tname);
    int R = s->shape[0], C = s->shape[1];

    const char *vinit, *vop, *hvop;
    if (!strcmp(op, "sum")) {
        vinit = "vdupq_n_f32(0.0f)";
        vop   = "vaddq_f32";
        hvop  = "vaddvq_f32";
    } else if (!strcmp(op, "max")) {
        vinit = "vdupq_n_f32(-3.402823466e+38f)";
        vop   = "vmaxq_f32";
        hvop  = "vmaxvq_f32";
    } else if (!strcmp(op, "min")) {
        vinit = "vdupq_n_f32(3.402823466e+38f)";
        vop   = "vminq_f32";
        hvop  = "vminvq_f32";
    } else die("pool: unknown op '%s'", op);

    int along_cols = !strcmp(axis, "cols");
    out_indent(); emit("{\n"); indent_lvl++;
    out_indent(); emit("float32x4_t _vacc;\n");

    if (along_cols) {
        if (C % ARM_SIMD_W)
            die("pool cols: C=%d must be multiple of %d for ARM backend", C, ARM_SIMD_W);
        int nV = C / ARM_SIMD_W;
        out_indent(); emit("for (int __r = 0; __r < %d; __r++) {\n", R); indent_lvl++;
        out_indent(); emit("_vacc = %s;\n", vinit);
        out_indent(); emit("for (int __v = 0; __v < %d; __v++)\n", nV);
        out_indent(); emit("    _vacc = %s(_vacc, vld1q_f32(&%s[__r][__v*%d]));\n",
                           vop, tname, ARM_SIMD_W);
        out_indent(); emit("%s[__r] = %s(_vacc);\n", rname, hvop);
        indent_lvl--; out_indent(); emit("}\n");
    } else {
        /* reduce rows → 每列一个值，用向量累加器 */
        if (C % ARM_SIMD_W)
            die("pool rows: C=%d must be multiple of %d for ARM backend", C, ARM_SIMD_W);
        int nV = C / ARM_SIMD_W;
        out_indent(); emit("float32x4_t _col_acc[%d];\n", nV);
        out_indent(); emit("for (int __v = 0; __v < %d; __v++) _col_acc[__v] = %s;\n", nV, vinit);
        out_indent(); emit("for (int __r = 0; __r < %d; __r++)\n", R);
        out_indent(); emit("    for (int __v = 0; __v < %d; __v++)\n", nV);
        out_indent(); emit("        _col_acc[__v] = %s(_col_acc[__v],"
                           " vld1q_f32(&%s[__r][__v*%d]));\n",
                           vop, tname, ARM_SIMD_W);
        out_indent(); emit("for (int __v = 0; __v < %d; __v++)\n", nV);
        out_indent(); emit("    vst1q_f32(&%s[__v*%d], _col_acc[__v]);\n",
                           rname, ARM_SIMD_W);
    }
    indent_lvl--; out_indent(); emit("}\n");
}

static const StmtPrim arm_stmt_prims[] = {
    { "mma",     arm_emit_mma     },
    { "barrier", arm_emit_barrier },
    { "fence",   arm_emit_fence   },
    { "store",   arm_emit_store   },
    { "load",    arm_emit_load    },
    { "pool",      arm_emit_pool  },
    { "gather",    emit_gather    },  /* shared (btile.c) */
    { "scatter",   emit_scatter   },
    { "transpose", emit_transpose },
    { "dequant",   emit_dequant   },
    { "dequant4",  emit_dequant4  },
    { "conv_mma",  emit_conv_mma  },
    { NULL, NULL }
};

const Backend backend_arm = {
    .id                 = "arm",
    .shared_bytes_limit = 512 * 1024,
    .simd_mats          = arm_simd_mats,
    .mma_rules          = arm_mma_rules,
    .expr_prims         = arm_expr_prims,
    .stmt_prims         = arm_stmt_prims,
    .func_prims         = arm_func_prims,
    .preamble           = arm_preamble,
    .kernel_sig         = arm_kernel_sig,
    .kernel_epilogue    = arm_kernel_epilogue,
    .smem_pool_decl     = arm_smem_pool_decl,
    .tile_shared_decl   = arm_tile_shared_decl,
    .tile_reg_decl      = arm_tile_reg_decl,
    .scalar_type        = dtype_arm,
    .lane_expr          = NULL,   /* dense scalar loop, -O3 autovectorises */
    .simd_w             = 1,
};
