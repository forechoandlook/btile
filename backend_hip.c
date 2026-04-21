/* backend_hip.c — AMD CDNA HIP backend for btile.
 *
 * Emits HIP C++ targeting AMD CDNA2 (MI200 / gfx90a) and later.
 * Compile output:  hipcc -O3 --offload-arch=gfx90a foo.hip -o foo
 *
 * MMA: v_mfma_f32_32x32x8_f16 / v_mfma_f32_32x32x8_bf16_1k
 *   A, B loaded from LDS inside the mma() emitter.
 *   acc tile dims: multiples of 32.  K: multiple of 8.
 *
 * Accumulator layout — v16f32 per 32×32 block, wavefront lane t (0..63):
 *   acc[mi][ni][r] → D[mi*32 + t%32][ni*32 + (t/32)*16 + r]
 *
 * A fragment layout — v4f16 per 32×8 block:
 *   holds A[mi*32 + t%32][ki*8 + (t/32)*4 + j]  for j = 0..3
 *
 * B fragment layout — v4f16 per 8×32 block:
 *   holds B[ki*8 + (t/32)*4 + j][ni*32 + t%32]  for j = 0..3
 */
#include "btile.h"
#include <string.h>
#include <stdio.h>

#define HIP_WAVE 64   /* AMD CDNA wavefront width */

/* ---- scalar dtype mapping ---- */
static const char *dtype_hip(int dt) {
    switch (dt) {
    case DT_VOID: return "void";
    case DT_I8:   return "char";          case DT_I16:  return "short";
    case DT_I32:  return "int";           case DT_I64:  return "long long";
    case DT_U8:   return "unsigned char"; case DT_U16:  return "unsigned short";
    case DT_U32:  return "unsigned int";  case DT_U64:  return "unsigned long long";
    case DT_F16:  return "_Float16";      case DT_BF16: return "__bf16";
    case DT_F32:  return "float";         case DT_F64:  return "double";
    default: return "/*bad dtype*/";
    }
}

/* ---- tables ---- */

static const SimdMat hip_simd_mats[] = { { 0, 0, 0, NULL } };

static const MmaRule hip_mma_rules[] = {
    { DT_F32, DT_F16,  DT_F16,  32, 8, 32,
      "__builtin_amdgcn_mfma_f32_32x32x8f16"      },
    { DT_F32, DT_BF16, DT_BF16, 32, 8, 32,
      "__builtin_amdgcn_mfma_f32_32x32x8bf16_1k"  },
    /* int8 SDOT → int32 accumulator (CDNA2+, K granularity = 8 int8) */
    { DT_I32, DT_I8,   DT_I8,   32, 8, 32,
      "__builtin_amdgcn_mfma_i32_32x32x8i8"       },
    { 0, 0, 0, 0, 0, 0, NULL }
};

/* HIP wavefront reductions use __shfl_xor without activemask.
 * No FuncPrim rewrites needed; users call HIP intrinsics directly. */
static const FuncPrim hip_func_prims[] = { { NULL, NULL, NULL, 0 } };

static const ExprPrim hip_expr_prims[] = {
    { "block_x",    "(int)blockIdx.x"       },
    { "block_y",    "(int)blockIdx.y"       },
    { "block_z",    "(int)blockIdx.z"       },
    { "thread_x",   "(int)threadIdx.x"      },
    { "thread_y",   "(int)threadIdx.y"      },
    { "thread_z",   "(int)threadIdx.z"      },
    { "simd_lane",  "(int)(threadIdx.x%64)" },
    { "simd_group", "(int)(threadIdx.x/64)" },
    { NULL, NULL }
};

/* ---- emitters ---- */

static void hip_preamble(void) {
    emit("#include <hip/hip_runtime.h>\n");
    emit("#include <hip/hip_fp16.h>\n");
    emit("typedef float    v16f32 __attribute__((ext_vector_type(16)));\n");
    emit("typedef _Float16 v4f16  __attribute__((ext_vector_type(4)));\n");
    emit("typedef __bf16   v4bf16 __attribute__((ext_vector_type(4)));\n\n");
}

static void hip_kernel_sig(const char *name, const ParamInfo *p, int npar) {
    emit("__global__ void %s(\n", name);
    for (int i = 0; i < npar; i++) {
        emit("    ");
        if (p[i].is_ptr) emit("%s *%s", dtype_hip(p[i].dtype), p[i].name);
        else             emit("%s %s",  dtype_hip(p[i].dtype), p[i].name);
        emit(i < npar - 1 ? ",\n" : "\n");
    }
    emit(")\n{\n");
}

static void hip_kernel_epilogue(void) { emit("}\n"); }

static void hip_smem_pool_decl(const char *name, int bytes) {
    emit("__shared__ __attribute__((aligned(16))) char %s[%d];\n", name, bytes);
}

static void hip_tile_shared_decl(const Sym *s) {
    out_indent();
    if (s->smem_offset >= 0) {
        emit("%s (*%s)[%d] = (%s (*)[%d])(%s + %d);\n",
             dtype_hip(s->dtype), s->name, s->shape[1],
             dtype_hip(s->dtype), s->shape[1],
             smem_pool_name, s->smem_offset);
        return;
    }
    if (s->smem_offset == -2) {
        emit("%s (*%s)[%d] = (%s (*)[%d])((char*)%s + (%s));\n",
             dtype_hip(s->dtype), s->name, s->shape[1],
             dtype_hip(s->dtype), s->shape[1],
             smem_pool_name, s->smem_off_expr);
        return;
    }
    emit("__shared__ __attribute__((aligned(16))) %s %s", dtype_hip(s->dtype), s->name);
    if (s->array_len) emit("[%d]", s->array_len);
    emit("[%d][%d];\n", s->shape[0], s->shape[1]);
}

/* reg tile<f32, M, N> → v16f32 name[M/32][N/32]
 * Thread t: acc[mi][ni][r] = D[mi*32 + t%32][ni*32 + (t/32)*16 + r]. */
static void hip_tile_reg_decl(const Sym *s, int has_init, const char *init_expr) {
    if (s->array_len) die("HIP reg tile arrays not supported (tile '%s')", s->name);
    if (s->dtype != DT_F32)
        die("HIP reg tile: only f32 supported (tile '%s')", s->name);
    int M = s->shape[0], N = s->shape[1];
    if (M % 32 || N % 32)
        die("HIP reg tile dims must be multiples of 32 (tile '%s': %dx%d)", s->name, M, N);
    int nM = M / 32, nN = N / 32;
    out_indent();
    emit("v16f32 %s[%d][%d];\n", s->name, nM, nN);
    out_indent();
    if (has_init) {
        emit("{ float __iv=(float)(%s);"
             " for(int __mi=0;__mi<%d;__mi++)"
             " for(int __ni=0;__ni<%d;__ni++)"
             " for(int __r=0;__r<16;__r++) %s[__mi][__ni][__r]=__iv; }\n",
             init_expr, nM, nN, s->name);
    } else {
        emit("for(int __mi=0;__mi<%d;__mi++)"
             " for(int __ni=0;__ni<%d;__ni++)"
             " %s[__mi][__ni]=(v16f32){0};\n",
             nM, nN, s->name);
    }
}

/* mma(acc, sA, sB)
 * acc: reg tile<f32, M, N>        — v16f32[M/32][N/32]
 * sA:  shared tile<f16|bf16, M, K>
 * sB:  shared tile<f16|bf16, K, N>  (row-major, K rows × N cols)
 * Loads A and B from LDS using the mfma lane mapping, then calls the
 * mfma intrinsic for each (mi, ni, ki) block triple. */
static void hip_emit_mma(void) {
    advance(); /* 'mma' */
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
    if (sa->swizzle_bits > 0 || sb->swizzle_bits > 0)
        die("mma: HIP backend does not support swizzled tiles");

    int M = sacc->shape[0], N = sacc->shape[1], K = sa->shape[1];
    if (sa->shape[0] != M)  die("mma: A.rows(%d) != acc.rows(%d)", sa->shape[0], M);
    if (sb->shape[0] != K)  die("mma: B.rows(%d) != A.cols(%d)", sb->shape[0], K);
    if (sb->shape[1] != N)  die("mma: B.cols(%d) != acc.cols(%d)", sb->shape[1], N);
    if (M % 32 || N % 32 || K % 8)
        die("mma: M,N must be multiples of 32 and K multiple of 8 (got %dx%dx%d)", M, K, N);

    const MmaRule *rule = find_mma_rule(sacc->dtype, sa->dtype, sb->dtype, 32, 8, 32);
    if (!rule) die("no mma rule for <%s,%s,%s> on HIP backend",
                   dtype_name(sacc->dtype), dtype_name(sa->dtype), dtype_name(sb->dtype));

    const char *vtype = (sa->dtype == DT_BF16) ? "v4bf16" : "v4f16";
    int nM = M / 32, nN = N / 32, nK = K / 8;

    out_indent(); emit("{\n"); indent_lvl++;
    out_indent(); emit("int _l = (int)(threadIdx.x %% %d);\n", HIP_WAVE);
    out_indent(); emit("int _lg = _l / 32, _ll = _l %% 32;\n");

    /* Loop order: for mi { for ki { load A once ; for ni { load B ; mfma } } }
     * A fragment depends on (mi, ki), hoisted out of ni to save nN-1 reloads. */
    out_indent();
    emit("for(int __mi=0;__mi<%d;__mi++)"
         " for(int __ki=0;__ki<%d;__ki++) {\n", nM, nK);
    indent_lvl++;

    /* A fragment: lane t holds A[mi*32 + t%32][ki*8 + (t/32)*4 + j] (hoisted) */
    out_indent();
    emit("%s _af = {(%s)%s[__mi*32+_ll][__ki*8+_lg*4],"
                   "(%s)%s[__mi*32+_ll][__ki*8+_lg*4+1],"
                   "(%s)%s[__mi*32+_ll][__ki*8+_lg*4+2],"
                   "(%s)%s[__mi*32+_ll][__ki*8+_lg*4+3]};\n",
         vtype,
         dtype_hip(sa->dtype), a_n,
         dtype_hip(sa->dtype), a_n,
         dtype_hip(sa->dtype), a_n,
         dtype_hip(sa->dtype), a_n);

    out_indent(); emit("for(int __ni=0;__ni<%d;__ni++) {\n", nN);
    indent_lvl++;

    /* B fragment: lane t holds B[ki*8 + (t/32)*4 + j][ni*32 + t%32] */
    out_indent();
    emit("%s _bf = {(%s)%s[__ki*8+_lg*4][__ni*32+_ll],"
                   "(%s)%s[__ki*8+_lg*4+1][__ni*32+_ll],"
                   "(%s)%s[__ki*8+_lg*4+2][__ni*32+_ll],"
                   "(%s)%s[__ki*8+_lg*4+3][__ni*32+_ll]};\n",
         vtype,
         dtype_hip(sb->dtype), b_n,
         dtype_hip(sb->dtype), b_n,
         dtype_hip(sb->dtype), b_n,
         dtype_hip(sb->dtype), b_n);

    /* mfma accumulate */
    out_indent();
    emit("%s[__mi][__ni] = %s(_af, _bf, %s[__mi][__ni], 0, 0, 0);\n",
         acc_n, rule->mma_fn, acc_n);

    indent_lvl--; out_indent(); emit("}\n"); /* __ni */
    indent_lvl--; out_indent(); emit("}\n"); /* __mi/__ki */
    indent_lvl--; out_indent(); emit("}\n"); /* outer block */
}

/* store(ptr, stride, reg_tile) — scatter acc fragments to global memory.
 * Thread t: acc[mi][ni][r] → ptr[(mi*32+t%32)*stride + ni*32+(t/32)*16+r] */
static void hip_emit_store(void) {
    advance();
    expect('(', "(");
    char ptr[512];    parse_expr_into(ptr, sizeof(ptr));
    expect(',', ",");
    char stride[256]; parse_expr_into(stride, sizeof(stride));
    expect(',', ",");
    if (cur.kind != TK_ID) die("line %d: store: expected tile", cur.line);
    char tname[64]; snprintf(tname, 64, "%s", cur.str); advance();
    expect(')', ")"); expect(';', ";");

    Sym *s = sym_lookup(tname);
    if (!s || s->kind != SYM_TILE || s->memspace != MS_REG)
        die("store: '%s' is not a reg tile", tname);
    int nM = s->shape[0] / 32, nN = s->shape[1] / 32;

    out_indent(); emit("{\n"); indent_lvl++;
    out_indent(); emit("int _l = (int)(threadIdx.x %% %d);\n", HIP_WAVE);
    out_indent(); emit("int _row_off = _l %% 32, _col_off = (_l / 32) * 16;\n");
    out_indent(); emit("auto *_base = (%s);\n", ptr);
    out_indent(); emit("int _stride = (int)(%s);\n", stride);
    out_indent();
    emit("for(int __mi=0;__mi<%d;__mi++)"
         " for(int __ni=0;__ni<%d;__ni++) {\n", nM, nN);
    indent_lvl++;
    out_indent(); emit("int _r = __mi*32 + _row_off;\n");
    out_indent(); emit("int _c = __ni*32 + _col_off;\n");
    out_indent();
    emit("for(int __r=0;__r<16;__r++)"
         " _base[_r*_stride+_c+__r] = (float)%s[__mi][__ni][__r];\n", tname);
    indent_lvl--; out_indent(); emit("}\n");
    indent_lvl--; out_indent(); emit("}\n");
}

/* load(reg_tile, ptr, stride) — gather fragments from global memory. */
static void hip_emit_load(void) {
    advance();
    expect('(', "(");
    if (cur.kind != TK_ID) die("line %d: load: expected tile", cur.line);
    char tname[64]; snprintf(tname, 64, "%s", cur.str); advance();
    expect(',', ",");
    char ptr[512];    parse_expr_into(ptr, sizeof(ptr));
    expect(',', ",");
    char stride[256]; parse_expr_into(stride, sizeof(stride));
    expect(')', ")"); expect(';', ";");

    Sym *s = sym_lookup(tname);
    if (!s || s->kind != SYM_TILE || s->memspace != MS_REG)
        die("load: '%s' is not a reg tile", tname);
    int nM = s->shape[0] / 32, nN = s->shape[1] / 32;

    out_indent(); emit("{\n"); indent_lvl++;
    out_indent(); emit("int _l = (int)(threadIdx.x %% %d);\n", HIP_WAVE);
    out_indent(); emit("int _row_off = _l %% 32, _col_off = (_l / 32) * 16;\n");
    out_indent(); emit("const auto *_base = (%s);\n", ptr);
    out_indent(); emit("int _stride = (int)(%s);\n", stride);
    out_indent();
    emit("for(int __mi=0;__mi<%d;__mi++)"
         " for(int __ni=0;__ni<%d;__ni++) {\n", nM, nN);
    indent_lvl++;
    out_indent(); emit("int _r = __mi*32 + _row_off;\n");
    out_indent(); emit("int _c = __ni*32 + _col_off;\n");
    out_indent();
    emit("for(int __r=0;__r<16;__r++)"
         " %s[__mi][__ni][__r] = (float)_base[_r*_stride+_c+__r];\n", tname);
    indent_lvl--; out_indent(); emit("}\n");
    indent_lvl--; out_indent(); emit("}\n");
}

static void hip_emit_barrier(void) {
    advance(); expect('(', "("); expect(')', ")"); expect(';', ";");
    out_indent(); emit("__syncthreads();\n");
}

static void hip_emit_fence(void) {
    advance(); expect('(', "("); expect(')', ")"); expect(';', ";");
    out_indent(); emit("__builtin_amdgcn_fence(__ATOMIC_SEQ_CST, \"wavefront\");\n");
}

/* pool(sum|max|min, rows|cols, result[], shared_tile)
 * Uses __shfl_xor for wavefront-level reduction (64-lane wavefront). */
static void hip_emit_pool(void) {
    advance();
    expect('(', "(");
    if (cur.kind != TK_ID) die("line %d: pool: expected op", cur.line);
    char op[16];    snprintf(op,    16, "%s", cur.str); advance();
    expect(',', ",");
    if (cur.kind != TK_ID) die("line %d: pool: expected axis", cur.line);
    char axis[16];  snprintf(axis,  16, "%s", cur.str); advance();
    expect(',', ",");
    if (cur.kind != TK_ID) die("line %d: pool: expected result array", cur.line);
    char rname[64]; snprintf(rname, 64, "%s", cur.str); advance();
    expect(',', ",");
    if (cur.kind != TK_ID) die("line %d: pool: expected tile name", cur.line);
    char tname[64]; snprintf(tname, 64, "%s", cur.str); advance();
    expect(')', ")"); expect(';', ";");

    Sym *s = sym_lookup(tname);
    if (!s || s->kind != SYM_TILE || s->memspace != MS_SHARED)
        die("pool: '%s' is not a shared tile", tname);
    int R = s->shape[0], C = s->shape[1];

    const char *id;
    const char *shfl_op;
    if      (!strcmp(op, "sum")) { id = "0.0f";               shfl_op = "__v+__shfl_xor(__v,__m)"; }
    else if (!strcmp(op, "max")) { id = "(-3.402823466e+38f)"; shfl_op = "fmaxf(__v,__shfl_xor(__v,__m))"; }
    else if (!strcmp(op, "min")) { id = "(3.402823466e+38f)";  shfl_op = "fminf(__v,__shfl_xor(__v,__m))"; }
    else die("pool: unknown op '%s' (sum/max/min)", op);

    int along_cols = !strcmp(axis, "cols");
    out_indent(); emit("{\n"); indent_lvl++;
    out_indent(); emit("int _l = (int)(threadIdx.x %% %d);\n", HIP_WAVE);

    if (along_cols) {
        out_indent(); emit("for (int __r = 0; __r < %d; __r++) {\n", R); indent_lvl++;
        out_indent(); emit("float __v = %s;\n", id);
        out_indent();
        if (!strcmp(op, "sum")) {
            emit("for (int __c = _l; __c < %d; __c += %d)"
                 " __v += (float)%s[__r][__c];\n", C, HIP_WAVE, tname);
        } else if (!strcmp(op, "max")) {
            emit("for (int __c = _l; __c < %d; __c += %d)"
                 " __v = fmaxf(__v,(float)%s[__r][__c]);\n", C, HIP_WAVE, tname);
        } else {
            emit("for (int __c = _l; __c < %d; __c += %d)"
                 " __v = fminf(__v,(float)%s[__r][__c]);\n", C, HIP_WAVE, tname);
        }
        /* wavefront reduction via __shfl_xor: 6 steps for 64-lane wave */
        out_indent();
        emit("for(int __m=32;__m>0;__m>>=1) __v = %s;\n", shfl_op);
        out_indent(); emit("%s[__r] = __v;\n", rname);
        indent_lvl--; out_indent(); emit("}\n");
    } else {
        /* reduce rows → result[col]; each lane owns its col lane stride */
        out_indent(); emit("for (int __c = _l; __c < %d; __c += %d) {\n", C, HIP_WAVE);
        indent_lvl++;
        out_indent(); emit("float __v = %s;\n", id);
        out_indent();
        if (!strcmp(op, "sum")) {
            emit("for (int __r = 0; __r < %d; __r++)"
                 " __v += (float)%s[__r][__c];\n", R, tname);
        } else if (!strcmp(op, "max")) {
            emit("for (int __r = 0; __r < %d; __r++)"
                 " __v = fmaxf(__v,(float)%s[__r][__c]);\n", R, tname);
        } else {
            emit("for (int __r = 0; __r < %d; __r++)"
                 " __v = fminf(__v,(float)%s[__r][__c]);\n", R, tname);
        }
        out_indent(); emit("%s[__c] = __v;\n", rname);
        indent_lvl--; out_indent(); emit("}\n");
    }
    indent_lvl--; out_indent(); emit("}\n");
}

/* async_copy(dst, src, N) — wavefront-strided copy from global to LDS.
 * HIP lacks cp.async; this issues a regular load+store loop that the
 * CDNA backend can pipeline via instruction scheduling. */
static void hip_emit_async_copy(void) {
    advance(); expect('(', "(");
    char dst[512]; parse_expr_into(dst, sizeof(dst));
    expect(',', ",");
    char src[512]; parse_expr_into(src, sizeof(src));
    expect(',', ",");
    char n[64]; parse_expr_into(n, sizeof(n));
    expect(')', ")"); expect(';', ";");

    out_indent(); emit("{\n"); indent_lvl++;
    out_indent(); emit("int _l = (int)(threadIdx.x %% %d);\n", HIP_WAVE);
    out_indent(); emit("for (int __i = _l; __i < (int)(%s); __i += %d)\n",
                       n, HIP_WAVE);
    out_indent(); emit("    (%s)[__i] = (%s)[__i];\n", dst, src);
    indent_lvl--; out_indent(); emit("}\n");
}

/* async_commit() — no-op on HIP (no cp.async batching). */
static void hip_emit_async_commit(void) {
    advance(); expect('(', "("); expect(')', ")"); expect(';', ";");
}

/* async_wait() / async_wait(N) — emit __syncthreads() to ensure prior
 * wavefront-strided copies are visible to all threads. */
static void hip_emit_async_wait(void) {
    advance(); expect('(', "(");
    if (cur.kind != ')') { char n[64]; parse_expr_into(n, sizeof(n)); (void)n; }
    expect(')', ")"); expect(';', ";");
    out_indent(); emit("__syncthreads();\n");
}

/* reduce_block(sum|max|min, scratch_tile, val, out)
 * scratch_tile: shared tile<f32, N, 1>, N = number of wavefronts (≤ nwaves).
 * Two-phase: wavefront-reduce via __shfl_xor, then cross-wavefront in smem. */
static void hip_emit_reduce_block(void) {
    advance(); expect('(', "(");
    char op[16]; snprintf(op, 16, "%s", cur.str); advance();
    expect(',', ",");
    char sname[64]; snprintf(sname, 64, "%s", cur.str); advance();
    Sym *ss = sym_lookup(sname);
    if (!ss || ss->kind != SYM_TILE || ss->memspace != MS_SHARED)
        die("reduce_block: '%s' is not a shared tile", sname);
    int nw = ss->shape[0];
    if (nw > 64) die("reduce_block: scratch rows must be ≤ 64 (got %d)", nw);
    expect(',', ",");
    char val[256]; parse_expr_into(val, sizeof(val));
    expect(',', ",");
    char out[64]; snprintf(out, 64, "%s", cur.str); advance();
    expect(')', ")"); expect(';', ";");

    const char *shfl_op, *id;
    if      (!strcmp(op, "sum")) { shfl_op = "__v+__shfl_xor(__v,__m)"; id = "0.0f"; }
    else if (!strcmp(op, "max")) { shfl_op = "fmaxf(__v,__shfl_xor(__v,__m))"; id = "(-3.402823466e+38f)"; }
    else if (!strcmp(op, "min")) { shfl_op = "fminf(__v,__shfl_xor(__v,__m))"; id = "(3.402823466e+38f)"; }
    else die("reduce_block: unknown op '%s' (sum/max/min)", op);

    out_indent(); emit("{\n"); indent_lvl++;
    out_indent(); emit("int _l = (int)(threadIdx.x %% %d);\n", HIP_WAVE);
    out_indent(); emit("float __v = (float)(%s);\n", val);
    /* Phase 1: within-wavefront reduce (64 lanes → 1) */
    out_indent(); emit("for(int __m=32;__m>0;__m>>=1) __v = %s;\n", shfl_op);
    /* Phase 2: lane-0 of each wavefront writes to scratch */
    out_indent(); emit("if (_l == 0) %s[threadIdx.x / %d][0] = __v;\n", sname, HIP_WAVE);
    out_indent(); emit("__syncthreads();\n");
    /* Phase 3: first wavefront reduces across wavefront results */
    out_indent(); emit("if (threadIdx.x < %d) {\n", nw); indent_lvl++;
    out_indent(); emit("__v = (float)%s[threadIdx.x][0];\n", sname);
    int half = 1; while (half < nw) half <<= 1; half >>= 1;
    out_indent(); emit("for(int __m=%d;__m>0;__m>>=1) __v = %s;\n", half, shfl_op);
    out_indent(); emit("if (threadIdx.x == 0) %s[0][0] = __v;\n", sname);
    indent_lvl--; out_indent(); emit("}\n");
    out_indent(); emit("__syncthreads();\n");
    out_indent(); emit("%s = %s[0][0];\n", out, sname);
    indent_lvl--; out_indent(); emit("}\n");
}

static const StmtPrim hip_stmt_prims[] = {
    { "mma",          hip_emit_mma          },
    { "barrier",      hip_emit_barrier      },
    { "fence",        hip_emit_fence        },
    { "store",        hip_emit_store        },
    { "load",         hip_emit_load         },
    { "async_copy",   hip_emit_async_copy   },
    { "async_commit", hip_emit_async_commit },
    { "async_wait",   hip_emit_async_wait   },
    { "reduce_block", hip_emit_reduce_block },
    { "pool",         hip_emit_pool         },
    { "gather",       emit_gather           },  /* shared (btile_emit.c) */
    { "scatter",      emit_scatter          },
    { "transpose",    emit_transpose        },
    { "dequant",      emit_dequant          },
    { "dequant4",     emit_dequant4         },
    { "conv_mma",     emit_conv_mma         },
    { NULL, NULL }
};

const Backend backend_hip = {
    .id                 = "hip",
    .shared_bytes_limit = 64 * 1024,   /* LDS per CU on CDNA2 */
    .simd_mats          = hip_simd_mats,
    .mma_rules          = hip_mma_rules,
    .expr_prims         = hip_expr_prims,
    .stmt_prims         = hip_stmt_prims,
    .func_prims         = hip_func_prims,
    .preamble           = hip_preamble,
    .kernel_sig         = hip_kernel_sig,
    .kernel_epilogue    = hip_kernel_epilogue,
    .smem_pool_decl     = hip_smem_pool_decl,
    .tile_shared_decl   = hip_tile_shared_decl,
    .tile_reg_decl      = hip_tile_reg_decl,
    .scalar_type        = dtype_hip,
    .lane_expr          = "(int)(threadIdx.x % 64)",
    .simd_w             = HIP_WAVE,
};
