/* backend_arm.c — ARM NEON backend for btile.
 *
 * 生成带 NEON intrinsic 的 C 代码。编译：cc -O3 -march=native foo.c
 *
 * reg tile<f32, M, N>  →  float32x4_t name[M][N/4]   (N 须为 4 的倍数)
 * reg tile<f16, M, N>  →  float16x8_t name[M][N/8]   (N 须为 8 的倍数; ARMv8.2-FP16)
 * reg tile<i32, M, N>  →  int32x4_t   name[M][N/4]   (N 须为 4 的倍数; int8 SDOT 累加器)
 * shared tile<T,M,N>   →  __attribute__((aligned(16))) T name[M][N]  (栈上)
 * mma(acc, A, B)       →  dtype dispatch:
 *                           f32  → vdupq_n_f32 broadcast + vfmaq_f32
 *                           f16  → vdupq_n_f16 broadcast + vfmaq_f16  (ARMv8.2-FP16)
 *                           i32  → vdotq_s32 with 4×4 int8 block      (ARMv8.2-DotProd)
 * Spill warning: R × (N/simd_w) > 28 → stderr  (NEON has 32 V-regs total)
 * prefetch(ptr) → __builtin_prefetch
 *
 * 线程模型（tid/nthr）：与 x86 后端相同。
 */
#include "btile.h"
#include <string.h>
#include <stdio.h>

/* ---- dtype → SIMD width / vector type helpers ---- */

static int arm_simd_w(int dt) {
    switch (dt) {
    case DT_F16:
    case DT_BF16: return 8;   /* float16x8_t / bfloat16x8_t: 8 lanes */
    case DT_F32:
    case DT_I32:  return 4;   /* float32x4_t / int32x4_t: 4 lanes */
    default:      return 4;
    }
}

static const char *arm_vec_type(int dt) {
    switch (dt) {
    case DT_F16:  return "float16x8_t";
    case DT_BF16: return "bfloat16x8_t";
    case DT_F32:  return "float32x4_t";
    case DT_I32:  return "int32x4_t";
    default:      return "float32x4_t";
    }
}

static const char *arm_vdup_fn(int dt) {
    switch (dt) {
    case DT_F16:  return "vdupq_n_f16";
    case DT_BF16: return "vdupq_n_bf16";
    case DT_F32:  return "vdupq_n_f32";
    case DT_I32:  return "vdupq_n_s32";
    default:      return "vdupq_n_f32";
    }
}

static const char *arm_vld_fn(int dt) {
    switch (dt) {
    case DT_F16:  return "vld1q_f16";
    case DT_BF16: return "vld1q_bf16";
    case DT_F32:  return "vld1q_f32";
    case DT_I32:  return "vld1q_s32";
    default:      return "vld1q_f32";
    }
}

static const char *arm_vst_fn(int dt) {
    switch (dt) {
    case DT_F16:  return "vst1q_f16";
    case DT_BF16: return "vst1q_bf16";
    case DT_F32:  return "vst1q_f32";
    case DT_I32:  return "vst1q_s32";
    default:      return "vst1q_f32";
    }
}

/* ---- 标量 dtype → C 类型 ---- */
static const char *dtype_arm(int dt) {
    switch (dt) {
    case DT_VOID: return "void";
    case DT_I8:   return "int8_t";    case DT_I16: return "int16_t";
    case DT_I32:  return "int32_t";   case DT_I64: return "int64_t";
    case DT_U8:   return "uint8_t";   case DT_U16: return "uint16_t";
    case DT_U32:  return "uint32_t";  case DT_U64: return "uint64_t";
    case DT_F16:  return "__fp16";   case DT_BF16: return "__bf16";
    case DT_F32:  return "float";     case DT_F64: return "double";
    default: return "/*bad dtype*/";
    }
}

/* ---- 查找表 ---- */

static const SimdMat arm_simd_mats[] = { { 0, 0, 0, NULL } };

static const MmaRule arm_mma_rules[] = {
    /* f32 outer-product: vdupq_n_f32 + vfmaq_f32 */
    { DT_F32, DT_F32,  DT_F32,  0, 0, 0, "vfmaq_f32"    },
    /* f16 outer-product: vdupq_n_f16 + vfmaq_f16  (ARMv8.2-FP16) */
    { DT_F16, DT_F16,  DT_F16,  0, 0, 0, "vfmaq_f16"    },
    /* f16×f16→f32 mixed: vfmlalq_low/high_f32  (ARMv8.2-FHM, M1+) */
    { DT_F32, DT_F16,  DT_F16,  0, 0, 0, "vfmlal"       },
    /* int8 SMMLA → int32: vmmlaq_s32  (ARMv8-I8MM, M1+) */
    { DT_I32, DT_I8,   DT_I8,   0, 0, 0, "vmmlaq_s32"   },
    /* bf16×bf16→f32: vbfmmlaq_f32  (ARMv8.6-BF16, M2+) */
    { DT_F32, DT_BF16, DT_BF16, 0, 0, 0, "vbfmmlaq_f32" },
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
    emit("#include <math.h>\n");
    /* Enable optional NEON extensions used by btile emitters.
     * vfmlalq_low/high_f16 (FHM), vmmlaq_s32 (I8MM), vbfmmlaq_f32 (BF16).
     * These are no-ops on targets that expose the feature via -march=native. */
    emit("#pragma clang attribute push(__attribute__((target(\"fp16fml,i8mm,bf16\"))),"
         " apply_to=function)\n\n");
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
    emit("#pragma clang attribute pop\n");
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
    if (s->smem_offset == -2) {
        emit("%s (*%s)[%d] = (%s (*)[%d])((char*)%s + (%s));\n",
             dtype_arm(s->dtype), s->name, s->shape[1],
             dtype_arm(s->dtype), s->shape[1],
             smem_pool_name, s->smem_off_expr);
        return;
    }
    emit("__attribute__((aligned(16))) %s %s", dtype_arm(s->dtype), s->name);
    if (s->array_len) emit("[%d]", s->array_len);
    emit("[%d][%d];\n", s->shape[0], s->shape[1]);
}

/* reg tile declaration — supports f32, f16, i32 */
static void arm_tile_reg_decl(const Sym *s, int has_init, const char *init_expr) {
    if (s->array_len) die("reg tile pipeline arrays not supported on ARM (tile '%s')", s->name);
    int R = s->shape[0], C = s->shape[1];
    int dt = s->dtype;
    if (dt != DT_F32 && dt != DT_F16 && dt != DT_BF16 && dt != DT_I32)
        die("ARM reg tile: only f32/f16/bf16/i32 supported (tile '%s')", s->name);
    int sw = arm_simd_w(dt);
    if (C % sw) die("ARM reg tile: cols must be multiple of %d for %s (tile '%s': %dx%d)",
                    sw, dtype_name(dt), s->name, R, C);
    int nV = C / sw;

    /* NEON has 32 vector registers; ≤28 keeps 4 free for loads/temps */
    if (R * nV > 28)
        fprintf(stderr, "btile warning: reg tile '%s': %d×%d = %d NEON regs > 28, may spill\n",
                s->name, R, nV, R * nV);

    out_indent();
    emit("%s %s[%d][%d];\n", arm_vec_type(dt), s->name, R, nV);
    if (has_init) {
        out_indent();
        emit("for (int __i = 0; __i < %d; __i++)"
             " for (int __j = 0; __j < %d; __j++)"
             " %s[__i][__j] = %s(%s);\n",
             R, nV, s->name, arm_vdup_fn(dt), init_expr);
    }
}

/* mma(acc, A, B) — dtype dispatch:
 *   f32×f32→f32:   outer-product, vfmaq_f32
 *   f16×f16→f16:   outer-product, vfmaq_f16          (ARMv8.2-FP16)
 *   f16×f16→f32:   FMLAL,  vfmlalq_low/high_f32      (ARMv8.2-FHM, M1+)
 *   i8×i8→i32:     SMMLA,  vmmlaq_s32  2×8×2 blocks  (ARMv8-I8MM, M1+)
 *   bf16×bf16→f32: BFMMLA, vbfmmlaq_f32 2×4×2 blocks (ARMv8.6-BF16, M2+)
 */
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

    const MmaRule *rule = find_mma_rule(sacc->dtype, sa->dtype, sb->dtype, 0, 0, 0);
    if (!rule) die("no mma rule for acc=<%s> A=<%s> B=<%s> on ARM backend",
                   dtype_name(sacc->dtype), dtype_name(sa->dtype), dtype_name(sb->dtype));

    /* ---- f16×f16→f32 FMLAL path (ARMv8.2-FHM, M1+) ----
     * acc: float32x4_t[M][N/4]   A: shared f16[M][K]   B: shared f16[K][N]
     * Hoist B as float16x8_t chunks; for each chunk use vfmlalq_low/high_f32
     * to accumulate into two adjacent float32x4_t acc vectors. N must be ≥8. */
    if (sacc->dtype == DT_F32 && sa->dtype == DT_F16 && sb->dtype == DT_F16) {
        if (N % 8) die("mma (FMLAL f16→f32): N=%d must be multiple of 8", N);
        int nV8 = N / 8;   /* number of float16x8_t chunks per B row */
        out_indent(); emit("{\n"); indent_lvl++;
        out_indent(); emit("for (int __ki = 0; __ki < %d; __ki++) {\n", K); indent_lvl++;
        out_indent(); emit("float16x8_t __b[%d];\n", nV8);
        out_indent();
        emit("for (int __ni8 = 0; __ni8 < %d; __ni8++)"
             " __b[__ni8] = vld1q_f16((const __fp16*)%s[__ki] + __ni8*8);\n", nV8, b_n);
        out_indent(); emit("for (int __mi = 0; __mi < %d; __mi++) {\n", M); indent_lvl++;
        out_indent(); emit("float16x8_t _a = vdupq_n_f16(%s[__mi][__ki]);\n", a_n);
        out_indent(); emit("for (int __ni8 = 0; __ni8 < %d; __ni8++) {\n", nV8); indent_lvl++;
        out_indent();
        emit("%s[__mi][2*__ni8]   = vfmlalq_low_f16(%s[__mi][2*__ni8], _a, __b[__ni8]);\n",
             acc_n, acc_n);
        out_indent();
        emit("%s[__mi][2*__ni8+1] = vfmlalq_high_f16(%s[__mi][2*__ni8+1], _a, __b[__ni8]);\n",
             acc_n, acc_n);
        indent_lvl--; out_indent(); emit("}\n"); /* ni8 */
        indent_lvl--; out_indent(); emit("}\n"); /* mi */
        indent_lvl--; out_indent(); emit("}\n"); /* ki */
        indent_lvl--; out_indent(); emit("}\n");
        return;
    }

    /* ---- int8 SMMLA path (ARMv8-I8MM, M1+) ----
     * vmmlaq_s32: C[2×2] += A[2×8] * B[8×2]  (all int8, C int32)
     * acc: int32x4_t[M][N/4]   A: shared i8[M][K]   B: shared i8[K][N]
     * Each vmmlaq_s32 call produces a 2×2 int32 block in one int32x4_t.
     * Two calls per acc-vector: cols 0,1 then cols 2,3.
     * Combine:  acc[m0][v] = vcombine_s32(vget_low_s32(r0), vget_low_s32(r1))
     *           acc[m1][v] = vcombine_s32(vget_high_s32(r0), vget_high_s32(r1)) */
    if (sacc->dtype == DT_I32 && sa->dtype == DT_I8 && sb->dtype == DT_I8) {
        if (M % 2) die("mma (SMMLA): M=%d must be multiple of 2", M);
        if (K % 8) die("mma (SMMLA): K=%d must be multiple of 8", K);
        if (N % 4) die("mma (SMMLA): N=%d must be multiple of 4", N);
        int nM2 = M / 2, nK8 = K / 8, nN4 = N / 4;
        out_indent(); emit("{\n"); indent_lvl++;
        out_indent(); emit("int8_t __btmp0[16], __btmp1[16];\n");
        /* ki8 outer, mi2 inner so A fragment is hoisted over ni4 */
        out_indent(); emit("for (int __ki8 = 0; __ki8 < %d; __ki8++) {\n", nK8); indent_lvl++;
        out_indent(); emit("for (int __mi2 = 0; __mi2 < %d; __mi2++) {\n", nM2); indent_lvl++;
        /* A fragment: 2 rows × 8 int8 packed into int8x16_t */
        out_indent();
        emit("int8x16_t __av = vcombine_s8("
             "vld1_s8((const int8_t*)&%s[__mi2*2][__ki8*8]),"
             " vld1_s8((const int8_t*)&%s[__mi2*2+1][__ki8*8]));\n", a_n, a_n);
        out_indent(); emit("for (int __ni4 = 0; __ni4 < %d; __ni4++) {\n", nN4); indent_lvl++;
        /* B fragment for cols ni4*4+{0,1}: 8 rows × 2 cols, interleaved column-major */
        out_indent();
        emit("for(int __r=0;__r<8;__r++){"
             " __btmp0[2*__r]=%s[__ki8*8+__r][__ni4*4];"
             " __btmp0[2*__r+1]=%s[__ki8*8+__r][__ni4*4+1]; }\n", b_n, b_n);
        out_indent();
        emit("for(int __r=0;__r<8;__r++){"
             " __btmp1[2*__r]=%s[__ki8*8+__r][__ni4*4+2];"
             " __btmp1[2*__r+1]=%s[__ki8*8+__r][__ni4*4+3]; }\n", b_n, b_n);
        out_indent(); emit("int32x4_t _r0 = vmmlaq_s32(vdupq_n_s32(0), __av, vld1q_s8(__btmp0));\n");
        out_indent(); emit("int32x4_t _r1 = vmmlaq_s32(vdupq_n_s32(0), __av, vld1q_s8(__btmp1));\n");
        out_indent();
        emit("%s[__mi2*2][__ni4]   = vaddq_s32(%s[__mi2*2][__ni4],"
             " vcombine_s32(vget_low_s32(_r0), vget_low_s32(_r1)));\n", acc_n, acc_n);
        out_indent();
        emit("%s[__mi2*2+1][__ni4] = vaddq_s32(%s[__mi2*2+1][__ni4],"
             " vcombine_s32(vget_high_s32(_r0), vget_high_s32(_r1)));\n", acc_n, acc_n);
        indent_lvl--; out_indent(); emit("}\n"); /* ni4 */
        indent_lvl--; out_indent(); emit("}\n"); /* mi2 */
        indent_lvl--; out_indent(); emit("}\n"); /* ki8 */
        indent_lvl--; out_indent(); emit("}\n");
        return;
    }

    /* ---- bf16×bf16→f32 BFMMLA path (ARMv8.6-BF16, M2+) ----
     * vbfmmlaq_f32: C[2×2] += A[2×4] * B[4×2]  (bf16 A/B, f32 C)
     * acc: float32x4_t[M][N/4]   A: shared bf16[M][K]   B: shared bf16[K][N]
     * Same 2×2 block layout as SMMLA; K granularity is 4 (not 8).
     * A fragment: vcombine_bf16(vld1_bf16(row0), vld1_bf16(row1)) → bfloat16x8_t
     * B fragment: 4 rows × 2 cols, column-major in bfloat16x8_t
     *   lower4 = col0[0..3], upper4 = col1[0..3]
     * Combine same as SMMLA: vcombine_f32(get_low, get_low(r1)) etc. */
    if (sacc->dtype == DT_F32 && sa->dtype == DT_BF16 && sb->dtype == DT_BF16) {
        if (M % 2) die("mma (BFMMLA): M=%d must be multiple of 2", M);
        if (K % 4) die("mma (BFMMLA): K=%d must be multiple of 4", K);
        if (N % 4) die("mma (BFMMLA): N=%d must be multiple of 4", N);
        int nM2 = M / 2, nK4 = K / 4, nN4 = N / 4;
        out_indent(); emit("{\n"); indent_lvl++;
        out_indent(); emit("__bf16 __btmp0[8], __btmp1[8];\n");
        out_indent(); emit("for (int __ki4 = 0; __ki4 < %d; __ki4++) {\n", nK4); indent_lvl++;
        out_indent(); emit("for (int __mi2 = 0; __mi2 < %d; __mi2++) {\n", nM2); indent_lvl++;
        /* A fragment: 2 rows × 4 bf16 */
        out_indent();
        emit("bfloat16x8_t __av = vcombine_bf16("
             "vld1_bf16((const __bf16*)&%s[__mi2*2][__ki4*4]),"
             " vld1_bf16((const __bf16*)&%s[__mi2*2+1][__ki4*4]));\n", a_n, a_n);
        out_indent(); emit("for (int __ni4 = 0; __ni4 < %d; __ni4++) {\n", nN4); indent_lvl++;
        /* B fragment: 4 rows × 2 cols, column-major (lower4 = col0, upper4 = col1) */
        out_indent();
        emit("for(int __r=0;__r<4;__r++){"
             " __btmp0[__r]=(%s)%s[__ki4*4+__r][__ni4*4];"
             " __btmp0[4+__r]=(%s)%s[__ki4*4+__r][__ni4*4+1]; }\n",
             dtype_arm(DT_BF16), b_n, dtype_arm(DT_BF16), b_n);
        out_indent();
        emit("for(int __r=0;__r<4;__r++){"
             " __btmp1[__r]=(%s)%s[__ki4*4+__r][__ni4*4+2];"
             " __btmp1[4+__r]=(%s)%s[__ki4*4+__r][__ni4*4+3]; }\n",
             dtype_arm(DT_BF16), b_n, dtype_arm(DT_BF16), b_n);
        out_indent();
        emit("float32x4_t _r0 = vbfmmlaq_f32(vdupq_n_f32(0.0f), __av,"
             " vld1q_bf16(__btmp0));\n");
        out_indent();
        emit("float32x4_t _r1 = vbfmmlaq_f32(vdupq_n_f32(0.0f), __av,"
             " vld1q_bf16(__btmp1));\n");
        out_indent();
        emit("%s[__mi2*2][__ni4]   = vaddq_f32(%s[__mi2*2][__ni4],"
             " vcombine_f32(vget_low_f32(_r0), vget_low_f32(_r1)));\n", acc_n, acc_n);
        out_indent();
        emit("%s[__mi2*2+1][__ni4] = vaddq_f32(%s[__mi2*2+1][__ni4],"
             " vcombine_f32(vget_high_f32(_r0), vget_high_f32(_r1)));\n", acc_n, acc_n);
        indent_lvl--; out_indent(); emit("}\n"); /* ni4 */
        indent_lvl--; out_indent(); emit("}\n"); /* mi2 */
        indent_lvl--; out_indent(); emit("}\n"); /* ki4 */
        indent_lvl--; out_indent(); emit("}\n");
        return;
    }

    /* ---- f32 / f16 outer-product path ----
     * Hoist B vector loads out of the mi loop: each B row-chunk is fetched
     * once per ki and reused by all M accumulator rows. */
    int sw = arm_simd_w(sacc->dtype);
    if (N % sw) die("mma: N=%d must be multiple of %d for dtype %s", N, sw, dtype_name(sacc->dtype));
    int nV = N / sw;

    out_indent(); emit("{\n"); indent_lvl++;
    out_indent();
    emit("for (int __ki = 0; __ki < %d; __ki++) {\n", K);
    indent_lvl++;
    out_indent(); emit("%s __b[%d];\n", arm_vec_type(sacc->dtype), nV);
    out_indent();
    emit("for (int __ni = 0; __ni < %d; __ni++)"
         " __b[__ni] = %s(((%s*)%s[__ki]) + __ni*%d);\n",
         nV, arm_vld_fn(sa->dtype), dtype_arm(sa->dtype), b_n, sw);
    out_indent();
    emit("for (int __mi = 0; __mi < %d; __mi++) {\n", M);
    indent_lvl++;
    out_indent();
    emit("%s _a = %s((%s)%s[__mi][__ki]);\n",
         arm_vec_type(sacc->dtype), arm_vdup_fn(sacc->dtype),
         dtype_arm(sacc->dtype), a_n);
    out_indent();
    emit("for (int __ni = 0; __ni < %d; __ni++)\n", nV);
    out_indent();
    emit("    %s[__mi][__ni] = %s(%s[__mi][__ni], _a, __b[__ni]);\n",
         acc_n, rule->mma_fn, acc_n);
    indent_lvl--; out_indent(); emit("}\n"); /* mi */
    indent_lvl--; out_indent(); emit("}\n"); /* ki */
    indent_lvl--; out_indent(); emit("}\n");
}

/* transpose(dst, src) — NEON 4×4 f32 blocked accelerated path.
 * For f32 tiles with R and C both multiples of 4, use vtrnq_f32 + vcombine.
 * Otherwise falls back to scalar loop. dst shape must be [C][R] (transposed). */
static void arm_emit_transpose(void) {
    advance(); expect('(', "(");
    char dname[64]; snprintf(dname, 64, "%s", cur.str); advance();
    Sym *sd = sym_lookup(dname);
    if (!sd || sd->kind != SYM_TILE) die("transpose: '%s' is not a tile", dname);
    expect(',', ",");
    char sname[64]; snprintf(sname, 64, "%s", cur.str); advance();
    Sym *ss = sym_lookup(sname);
    if (!ss || ss->kind != SYM_TILE) die("transpose: '%s' is not a tile", sname);
    expect(')', ")"); expect(';', ";");

    int R = ss->shape[0], C = ss->shape[1];
    if (sd->shape[0] != C || sd->shape[1] != R)
        die("transpose: dst[%d][%d] must be [%d][%d]", sd->shape[0], sd->shape[1], C, R);

    /* NEON 4×4 f32 path: process the tile in 4×4 blocks using vtrnq_f32 */
    if (ss->dtype == DT_F32 && R % 4 == 0 && C % 4 == 0) {
        int nR = R / 4, nC = C / 4;
        out_indent(); emit("{\n"); indent_lvl++;
        out_indent(); emit("float32x4_t _r0,_r1,_r2,_r3; float32x4x2_t _t01,_t23;\n");
        out_indent();
        emit("for (int __br = 0; __br < %d; __br++)"
             " for (int __bc = 0; __bc < %d; __bc++) {\n", nR, nC);
        indent_lvl++;
        /* load 4 rows of src from (br*4, bc*4) */
        out_indent(); emit("_r0 = vld1q_f32(&%s[__br*4+0][__bc*4]);\n", ss->name);
        out_indent(); emit("_r1 = vld1q_f32(&%s[__br*4+1][__bc*4]);\n", ss->name);
        out_indent(); emit("_r2 = vld1q_f32(&%s[__br*4+2][__bc*4]);\n", ss->name);
        out_indent(); emit("_r3 = vld1q_f32(&%s[__br*4+3][__bc*4]);\n", ss->name);
        /* interleave pairs */
        out_indent(); emit("_t01 = vtrnq_f32(_r0, _r1);\n");
        out_indent(); emit("_t23 = vtrnq_f32(_r2, _r3);\n");
        /* combine into transposed 4 rows, store into dst at (bc*4, br*4) */
        out_indent();
        emit("vst1q_f32(&%s[__bc*4+0][__br*4],"
             " vcombine_f32(vget_low_f32(_t01.val[0]), vget_low_f32(_t23.val[0])));\n",
             sd->name);
        out_indent();
        emit("vst1q_f32(&%s[__bc*4+1][__br*4],"
             " vcombine_f32(vget_low_f32(_t01.val[1]), vget_low_f32(_t23.val[1])));\n",
             sd->name);
        out_indent();
        emit("vst1q_f32(&%s[__bc*4+2][__br*4],"
             " vcombine_f32(vget_high_f32(_t01.val[0]), vget_high_f32(_t23.val[0])));\n",
             sd->name);
        out_indent();
        emit("vst1q_f32(&%s[__bc*4+3][__br*4],"
             " vcombine_f32(vget_high_f32(_t01.val[1]), vget_high_f32(_t23.val[1])));\n",
             sd->name);
        indent_lvl--; out_indent(); emit("}\n");
        indent_lvl--; out_indent(); emit("}\n");
        return;
    }

    /* scalar fallback */
    out_indent();
    emit("for (int __r = 0; __r < %d; __r++)"
         " for (int __c = 0; __c < %d; __c++)"
         " %s[__c][__r] = %s[__r][__c];\n",
         R, C, sd->name, ss->name);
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
    int sw = arm_simd_w(s->dtype);
    int R = s->shape[0], nV = s->shape[1] / sw;

    out_indent();
    emit("for (int __mi = 0; __mi < %d; __mi++)"
         " for (int __ni = 0; __ni < %d; __ni++)\n", R, nV);
    out_indent();
    emit("    %s(((%s*)(%s)) + __mi*(%s) + __ni*%d, %s[__mi][__ni]);\n",
         arm_vst_fn(s->dtype), dtype_arm(s->dtype), ptr, stride, sw, tname);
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
    int sw = arm_simd_w(s->dtype);
    int R = s->shape[0], nV = s->shape[1] / sw;

    out_indent();
    emit("for (int __mi = 0; __mi < %d; __mi++)"
         " for (int __ni = 0; __ni < %d; __ni++)\n", R, nV);
    out_indent();
    emit("    %s[__mi][__ni] = %s(((%s*)(%s)) + __mi*(%s) + __ni*%d);\n",
         tname, arm_vld_fn(s->dtype), dtype_arm(s->dtype), ptr, stride, sw);
}

/* prefetch(ptr) → __builtin_prefetch — ARMv8 base, always available. */
static void arm_emit_prefetch(void) {
    advance(); expect('(', "(");
    char ptr[512]; parse_expr_into(ptr, sizeof(ptr));
    expect(')', ")"); expect(';', ";");
    out_indent(); emit("__builtin_prefetch((const void*)(%s), 0, 3);\n", ptr);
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
    if (s->dtype != DT_F32)
        die("pool: ARM backend only supports f32 shared tiles (tile '%s')", tname);
    int R = s->shape[0], C = s->shape[1];
    const int sw = 4;  /* f32 NEON */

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
        if (C % sw)
            die("pool cols: C=%d must be multiple of %d for ARM backend", C, sw);
        int nV = C / sw;
        out_indent(); emit("for (int __r = 0; __r < %d; __r++) {\n", R); indent_lvl++;
        out_indent(); emit("_vacc = %s;\n", vinit);
        out_indent(); emit("for (int __v = 0; __v < %d; __v++)\n", nV);
        out_indent(); emit("    _vacc = %s(_vacc, vld1q_f32(&%s[__r][__v*%d]));\n",
                           vop, tname, sw);
        out_indent(); emit("%s[__r] = %s(_vacc);\n", rname, hvop);
        indent_lvl--; out_indent(); emit("}\n");
    } else {
        /* reduce rows → 每列一个值，用向量累加器 */
        if (C % sw)
            die("pool rows: C=%d must be multiple of %d for ARM backend", C, sw);
        int nV = C / sw;
        out_indent(); emit("float32x4_t _col_acc[%d];\n", nV);
        out_indent(); emit("for (int __v = 0; __v < %d; __v++) _col_acc[__v] = %s;\n", nV, vinit);
        out_indent(); emit("for (int __r = 0; __r < %d; __r++)\n", R);
        out_indent(); emit("    for (int __v = 0; __v < %d; __v++)\n", nV);
        out_indent(); emit("        _col_acc[__v] = %s(_col_acc[__v],"
                           " vld1q_f32(&%s[__r][__v*%d]));\n",
                           vop, tname, sw);
        out_indent(); emit("for (int __v = 0; __v < %d; __v++)\n", nV);
        out_indent(); emit("    vst1q_f32(&%s[__v*%d], _col_acc[__v]);\n",
                           rname, sw);
    }
    indent_lvl--; out_indent(); emit("}\n");
}

static const StmtPrim arm_stmt_prims[] = {
    { "mma",      arm_emit_mma     },
    { "barrier",  arm_emit_barrier },
    { "fence",    arm_emit_fence   },
    { "store",    arm_emit_store   },
    { "load",     arm_emit_load    },
    { "prefetch", arm_emit_prefetch },
    { "pool",       arm_emit_pool  },
    { "gather",     emit_gather          },  /* shared (btile.c) */
    { "scatter",    emit_scatter         },
    { "transpose",  arm_emit_transpose   },  /* NEON 4×4 f32 blocks; scalar fallback */
    { "dequant",    emit_dequant         },
    { "dequant4",   emit_dequant4  },
    { "conv_mma",   emit_conv_mma  },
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
