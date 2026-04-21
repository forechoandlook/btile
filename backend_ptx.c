#include <stdlib.h>
#include <string.h>
/* backend_ptx.c — CUDA backend for btile.
 *
 * Emits CUDA C (.cu) targeting sm_89 (RTX 4090, Ada Lovelace).
 *
 * MMA path: mma.sync.aligned.m16n8k16 (tensor core) via inline PTX.
 *   A and B loaded from shared memory with ldmatrix.
 *   All tile dims in mma() must be multiples of 16.
 *
 * Accumulator layout (float acc[nR][nC][2][4]):
 *   [nR][nC]   — logical 16×16 block grid
 *   [2]        — two m16n8 half-blocks per 16-wide column group
 *   [4]        — 4 float registers per lane for one m16n8k16 output
 *
 * Lane-to-element mapping for m16n8k16 D (16×8 f32), lane t:
 *   d[0] → D[t/4    ][(t%4)*2  ]
 *   d[1] → D[t/4 + 8][(t%4)*2  ]
 *   d[2] → D[t/4    ][(t%4)*2+1]
 *   d[3] → D[t/4 + 8][(t%4)*2+1]
 *
 * ldmatrix addressing:
 *   A (16×16 f16, x4): lane l → &sA[mi*16 + l%8 + (l/16)*8][ki*16 + (l/8)%2*8]
 *   B (16×8  f16, x2.trans): lane l → &sB[ki*16 + l%16][ni*16 + nh*8]
 *     .trans transposes each 8×8 block so B row-major smem satisfies
 *     the mma .col B operand requirement.
 *
 * Compile output:
 *   nvcc -arch=sm_89 -O3 --use_fast_math foo.cu -o foo.cubin
 */
#include "btile.h"
#include <string.h>
#include <stdio.h>

/* ---- CUDA scalar type spelling ---- */
static const char *dtype_cuda(int dt) {
    switch (dt) {
    case DT_VOID: return "void";
    case DT_I8:   return "char";          case DT_I16:  return "short";
    case DT_I32:  return "int";           case DT_I64:  return "long long";
    case DT_U8:   return "unsigned char"; case DT_U16:  return "unsigned short";
    case DT_U32:  return "unsigned int";  case DT_U64:  return "unsigned long long";
    case DT_F16:  return "half";          case DT_BF16: return "nv_bfloat16";
    case DT_F32:  return "float";         case DT_F64:  return "double";
    default: return "/*bad dtype*/";
    }
}

/* ---- tables ---- */

/* SimdMat unused (wmma API dropped; mma.sync types built inline). */
static const SimdMat ptx_simd_mats[] = { { 0, 0, 0, NULL } };

/* mma.sync instruction strings, fragment shape 16×16×16 logical
 * (internally split into 2 × m16n8k16 calls). */
static const MmaRule ptx_mma_rules[] = {
    { DT_F32, DT_F16,  DT_F16,  16, 16, 16,
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32" },
    { DT_F16, DT_F16,  DT_F16,  16, 16, 16,
      "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16" },
    { DT_F32, DT_BF16, DT_BF16, 16, 16, 16,
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32" },
    { 0, 0, 0, 0, 0, 0, NULL }
};

/* Warp primitive rewrites — shared table defined in btile.c. */

static const ExprPrim ptx_expr_prims[] = {
    { "block_x",    "(int)blockIdx.x"       },
    { "block_y",    "(int)blockIdx.y"       },
    { "block_z",    "(int)blockIdx.z"       },
    { "thread_x",   "(int)threadIdx.x"      },
    { "thread_y",   "(int)threadIdx.y"      },
    { "thread_z",   "(int)threadIdx.z"      },
    { "simd_lane",  "(int)(threadIdx.x%32)" },
    { "simd_group", "(int)(threadIdx.x/32)" },
    { NULL, NULL }
};

/* ---- emitters ---- */

static void ptx_preamble(void) {
    emit("#include <cuda_fp16.h>\n");
    emit("#include <cuda_bf16.h>\n\n");
}

static void ptx_kernel_sig(const char *name, const ParamInfo *p, int npar) {
    emit("__global__ void %s(\n", name);
    for (int i = 0; i < npar; i++) {
        emit("    ");
        if (p[i].is_ptr) emit("%s *%s", dtype_cuda(p[i].dtype), p[i].name);
        else             emit("%s %s",  dtype_cuda(p[i].dtype), p[i].name);
        emit(i < npar - 1 ? ",\n" : "\n");
    }
    emit(")\n{\n");
}

static void ptx_kernel_epilogue(void) {
    emit("}\n");
}

static void ptx_smem_pool_decl(const char *name, int bytes) {
    if (bytes > 48 * 1024) {
        /* Opt-in dynamic smem for > 48 KB.  Driver must:
         *   cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, N);
         *   k<<<g, b, N>>>(...); */
        emit("/* BTILE_SMEM_BYTES=%d BTILE_SMEM_DYNAMIC=1 */\n", bytes);
        emit("extern __shared__ __align__(16) char %s[];\n", name);
    } else {
        emit("/* BTILE_SMEM_BYTES=%d BTILE_SMEM_DYNAMIC=0 */\n", bytes);
        emit("__shared__ alignas(16) char %s[%d];\n", name, bytes);
    }
}

static void ptx_tile_shared_decl(const Sym *s) {
    out_indent();
    if (s->smem_offset >= 0) {
        emit("%s (*%s)[%d] = (%s (*)[%d])(%s + %d);\n",
             dtype_cuda(s->dtype), s->name, s->shape[1],
             dtype_cuda(s->dtype), s->shape[1],
             smem_pool_name, s->smem_offset);
        return;
    }
    if (s->smem_offset == -2) {
        emit("%s (*%s)[%d] = (%s (*)[%d])((char*)%s + (%s));\n",
             dtype_cuda(s->dtype), s->name, s->shape[1],
             dtype_cuda(s->dtype), s->shape[1],
             smem_pool_name, s->smem_off_expr);
        return;
    }
    emit("__shared__ alignas(16) %s %s", dtype_cuda(s->dtype), s->name);
    if (s->array_len) emit("[%d]", s->array_len);
    emit("[%d][%d];\n", s->shape[0], s->shape[1]);
}

/* Accumulator: float name[nR][nC][2][4].
 * [2] = two m16n8 half-blocks per 16-wide column group.
 * [4] = 4 float regs per lane per m16n8k16 output.            */
static void ptx_tile_reg_decl(const Sym *s, int has_init, const char *init_expr) {
    if (s->array_len) die("reg tile pipeline arrays not supported (tile '%s')", s->name);
    int R = s->shape[0], C = s->shape[1];
    if (R % 16 || C % 16)
        die("reg tile dims must be multiples of 16 on PTX backend "
            "(tile '%s': %dx%d)", s->name, R, C);
    if (s->dtype != DT_F32 && s->dtype != DT_F16)
        die("reg tile dtype must be f32 or f16 on PTX backend");
    int nR = R / 16, nC = C / 16;
    out_indent();
    emit("float %s[%d][%d][2][4];\n", s->name, nR, nC);
    if (has_init) {
        out_indent();
        emit("for(int __i=0;__i<%d;__i++) for(int __j=0;__j<%d;__j++)"
             " for(int __h=0;__h<2;__h++) for(int __r=0;__r<4;__r++)"
             " %s[__i][__j][__h][__r]=(float)%s;\n",
             nR, nC, s->name, init_expr);
    }
}

/* Shared-memory address → 32-bit PTX address (required by ldmatrix / cp.async). */
#define SMEM_ADDR_EXPR(ptr_expr) \
    "({ unsigned _a; asm(\"{ .reg .u64 t; cvta.to.shared.u64 t,%1;" \
    " cvt.u32.u64 %0,t; }\" : \\\"=r\\\"(_a) : \\\"l\\\"((void*)(" ptr_expr "))); _a; })"

static void ptx_emit_mma(void) {
    advance(); /* 'mma' */
    expect('(', "(");
    if (cur.kind != TK_ID) die("line %d: mma: expected acc", cur.line);
    char acc_n[64]; snprintf(acc_n, 64, "%s", cur.str); advance();
    expect(',', ",");
    if (cur.kind != TK_ID) die("line %d: mma: expected A", cur.line);
    char a_n[64];   snprintf(a_n, 64, "%s", cur.str); advance();
    expect(',', ",");
    if (cur.kind != TK_ID) die("line %d: mma: expected B", cur.line);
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

    int R = sacc->shape[0], C = sacc->shape[1], Kd = sa->shape[1];
    if (sa->shape[0] != R)  die("mma: A.rows(%d) != acc.rows(%d)", sa->shape[0], R);
    if (sb->shape[0] != Kd) die("mma: B.rows(%d) != A.cols(%d)", sb->shape[0], Kd);
    if (sb->shape[1] != C)  die("mma: B.cols(%d) != acc.cols(%d)", sb->shape[1], C);
    if (R % 16 || C % 16 || Kd % 16)
        die("mma: all dims must be multiples of 16 (got %dx%dx%d)", R, Kd, C);

    const MmaRule *rule = find_mma_rule(sacc->dtype, sa->dtype, sb->dtype, 16, 16, 16);
    if (!rule) die("no mma rule for <%s,%s,%s> on PTX backend",
                   dtype_name(sacc->dtype), dtype_name(sa->dtype), dtype_name(sb->dtype));

    int nR = R / 16, nC = C / 16, nK = Kd / 16;
    (void)sa->shape[1]; (void)sb->shape[1]; /* strides handled inside ldmatrix addressing */

    bt_stats.mma_count++;
    bt_stats.mma_nR = nR; bt_stats.mma_nK = nK; bt_stats.mma_nC = nC;
    bt_stats.ldmat_a += nR * nK;         /* hoisted out of ni: min-optimal */
    bt_stats.ldmat_b += nR * nK * nC;    /* still inside ni */

    out_indent(); emit("{\n"); indent_lvl++;
    out_indent(); emit("int _lane = (int)(threadIdx.x %% 32);\n");
    out_indent(); emit("unsigned int _a[4], _b[4];\n");
    out_indent(); emit("(void)_lane;\n");  /* suppress unused warning when nK==0 */

    /* Loop order: for mi { for ki { LOAD A once ; for ni { LOAD B ; 2x mma } } }
     * A is hoisted out of the ni loop because A[mi][ki] doesn't depend on ni,
     * saving (nC - 1) × nK redundant ldmatrix A ops per warp per k-iter. */
    out_indent();
    emit("for(int __mi=0;__mi<%d;__mi++)"
         " for(int __ki=0;__ki<%d;__ki++) {\n", nR, nK);
    indent_lvl++;

    /* --- Load A (16×16 f16) with ldmatrix.x4 --- (hoisted; runs nR*nK times) */
    out_indent();
    emit("{\n"); indent_lvl++;
    out_indent(); emit("unsigned _sa;\n");
    out_indent();
    emit("int _ar = __mi*16 + _lane%%8 + ((_lane/8)%%2)*8;\n");
    out_indent();
    emit("const %s *_aptr = &%s[_ar][", dtype_cuda(sa->dtype), a_n);
    emit_swz_col(sa, "_ar", "(__ki*16 + (_lane/16)*8)");
    emit("];\n");
    out_indent();
    emit("asm(\"{ .reg .u64 t; cvta.to.shared.u64 t,%%1;"
         " cvt.u32.u64 %%0,t; }\" : \"=r\"(_sa) : \"l\"(_aptr));\n");
    out_indent();
    emit("asm volatile(\"ldmatrix.sync.aligned.m8n8.x4.shared.b16"
         " {%%0,%%1,%%2,%%3},[%%4];\"\n");
    out_indent();
    emit("    : \"=r\"(_a[0]),\"=r\"(_a[1]),\"=r\"(_a[2]),\"=r\"(_a[3])"
         " : \"r\"(_sa));\n");
    indent_lvl--; out_indent(); emit("}\n");

    /* inner ni loop: load B and do 2 mma instructions */
    out_indent();
    emit("for(int __ni=0;__ni<%d;__ni++) {\n", nC);
    indent_lvl++;

    /* --- Load B (16×16 f16) with ldmatrix.x4.trans --- */
    out_indent();
    emit("{\n"); indent_lvl++;
    out_indent(); emit("unsigned _sb;\n");
    out_indent();
    emit("int _br = __ki*16 + _lane%%8 + ((_lane/8)%%2)*8;\n");
    out_indent();
    emit("const %s *_bptr = &%s[_br][", dtype_cuda(sb->dtype), b_n);
    emit_swz_col(sb, "_br", "(__ni*16 + (_lane/16)*8)");
    emit("];\n");
    out_indent();
    emit("asm(\"{ .reg .u64 t; cvta.to.shared.u64 t,%%1;"
         " cvt.u32.u64 %%0,t; }\" : \"=r\"(_sb) : \"l\"(_bptr));\n");
    out_indent();
    emit("asm volatile(\"ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16"
         " {%%0,%%1,%%2,%%3},[%%4];\"\n");
    out_indent();
    emit("    : \"=r\"(_b[0]),\"=r\"(_b[1]),\"=r\"(_b[2]),\"=r\"(_b[3])"
         " : \"r\"(_sb));\n");
    indent_lvl--; out_indent(); emit("}\n");

    /* --- Two m16n8k16 mma.sync issues, sharing the x4 B load --- */
    for (int nh = 0; nh < 2; nh++) {
        out_indent();
        emit("asm volatile(\"%s \"\n", rule->mma_fn);
        out_indent();
        emit("    \"{%%0,%%1,%%2,%%3},{%%4,%%5,%%6,%%7},{%%8,%%9},{%%0,%%1,%%2,%%3};\"\n");
        out_indent();
        emit("    : \"+f\"(%s[__mi][__ni][%d][0]),"
                   "\"+f\"(%s[__mi][__ni][%d][1]),"
                   "\"+f\"(%s[__mi][__ni][%d][2]),"
                   "\"+f\"(%s[__mi][__ni][%d][3])\n",
             acc_n, nh, acc_n, nh, acc_n, nh, acc_n, nh);
        out_indent();
        emit("    : \"r\"(_a[0]),\"r\"(_a[1]),\"r\"(_a[2]),\"r\"(_a[3]),"
                   "\"r\"(_b[%d]),\"r\"(_b[%d]));\n", nh*2, nh*2+1);
    }

    indent_lvl--; out_indent(); emit("}\n"); /* __ni */
    indent_lvl--; out_indent(); emit("}\n"); /* __mi / __ki */
    indent_lvl--; out_indent(); emit("}\n"); /* outer block */
}

/* mma_from_reg(acc, reg_a, smem_b)
 *
 * Like mma(acc, smem_a, smem_b) but the A operand comes from a f32 reg tile
 * (the output format of a prior mma), skipping the store→load shared bounce.
 *
 * Layout conversion (D-format → A-format, lane t):
 *   _a[0] = {f16(reg_a[mi][ki][0][0]), f16(reg_a[mi][ki][0][2])}
 *   _a[1] = {f16(reg_a[mi][ki][0][1]), f16(reg_a[mi][ki][0][3])}
 *   _a[2] = {f16(reg_a[mi][ki][1][0]), f16(reg_a[mi][ki][1][2])}
 *   _a[3] = {f16(reg_a[mi][ki][1][1]), f16(reg_a[mi][ki][1][3])}
 * This satisfies the m16n8k16 A-operand layout (row-major f16, per-lane mapping).
 *
 * Metal cannot do this (simdgroup_load is opaque); MSL users must keep the
 * shared bounce.  PTX-only primitive. */
static void ptx_emit_mma_from_reg(void) {
    advance(); /* 'mma_from_reg' */
    expect('(', "(");
    char acc_n[64]; snprintf(acc_n, 64, "%s", cur.str); advance(); expect(',', ",");
    char a_n[64];   snprintf(a_n, 64, "%s", cur.str); advance(); expect(',', ",");
    char b_n[64];   snprintf(b_n, 64, "%s", cur.str); advance();
    expect(')', ")"); expect(';', ";");

    Sym *sacc = sym_lookup(acc_n);
    Sym *sa   = sym_lookup(a_n);
    Sym *sb   = sym_lookup(b_n);
    if (!sacc || sacc->kind != SYM_TILE || sacc->memspace != MS_REG)
        die("mma_from_reg: '%s' is not a reg tile", acc_n);
    if (!sa || sa->kind != SYM_TILE || sa->memspace != MS_REG)
        die("mma_from_reg: A '%s' must be a reg tile", a_n);
    if (!sb || sb->kind != SYM_TILE || sb->memspace != MS_SHARED)
        die("mma_from_reg: B '%s' must be a shared tile", b_n);

    int R = sacc->shape[0], C = sacc->shape[1], Kd = sa->shape[1];
    if (sa->shape[0] != R)  die("mma_from_reg: A.rows(%d) != acc.rows(%d)", sa->shape[0], R);
    if (sb->shape[0] != Kd) die("mma_from_reg: B.rows(%d) != A.cols(%d)", sb->shape[0], Kd);
    if (sb->shape[1] != C)  die("mma_from_reg: B.cols(%d) != acc.cols(%d)", sb->shape[1], C);
    if (R % 16 || C % 16 || Kd % 16)
        die("mma_from_reg: dims must be multiples of 16 (got %dx%dx%d)", R, Kd, C);

    /* Always uses f16 A: the reg tile (f32 D-format) is converted inline. */
    const MmaRule *rule = find_mma_rule(sacc->dtype, DT_F16, sb->dtype, 16, 16, 16);
    if (!rule) die("no mma rule for mma_from_reg<%s,f16,%s> on PTX backend",
                   dtype_name(sacc->dtype), dtype_name(sb->dtype));

    int nR = R / 16, nC = C / 16, nK = Kd / 16;

    out_indent(); emit("{\n"); indent_lvl++;
    out_indent(); emit("int _lane = (int)(threadIdx.x %% 32);\n");
    out_indent(); emit("unsigned int _a[4], _b[4];\n");
    out_indent(); emit("(void)_lane;\n");

    /* Loop order: for(mi) for(ki) { convert A once; for(ni) { load B; mma; } }
     * D→A conversion depends on (mi,ki), hoisted out of ni. */
    out_indent();
    emit("for(int __mi=0;__mi<%d;__mi++)"
         " for(int __ki=0;__ki<%d;__ki++) {\n", nR, nK);
    indent_lvl++;

    /* D-format → A-format: interleave rows/cols per-lane (hoisted) */
    out_indent();
    emit("_a[0] = (unsigned)__half_as_ushort(__float2half(%s[__mi][__ki][0][0]))"
         " | ((unsigned)__half_as_ushort(__float2half(%s[__mi][__ki][0][1])) << 16);\n",
         a_n, a_n);
    out_indent();
    emit("_a[1] = (unsigned)__half_as_ushort(__float2half(%s[__mi][__ki][0][2]))"
         " | ((unsigned)__half_as_ushort(__float2half(%s[__mi][__ki][0][3])) << 16);\n",
         a_n, a_n);
    out_indent();
    emit("_a[2] = (unsigned)__half_as_ushort(__float2half(%s[__mi][__ki][1][0]))"
         " | ((unsigned)__half_as_ushort(__float2half(%s[__mi][__ki][1][1])) << 16);\n",
         a_n, a_n);
    out_indent();
    emit("_a[3] = (unsigned)__half_as_ushort(__float2half(%s[__mi][__ki][1][2]))"
         " | ((unsigned)__half_as_ushort(__float2half(%s[__mi][__ki][1][3])) << 16);\n",
         a_n, a_n);

    /* inner ni loop: load B and do 2 mma */
    out_indent(); emit("for(int __ni=0;__ni<%d;__ni++) {\n", nC);
    indent_lvl++;

    /* Load B with ldmatrix.x4.trans (same as ptx_emit_mma) */
    out_indent(); emit("{\n"); indent_lvl++;
    out_indent(); emit("unsigned _sb;\n");
    out_indent(); emit("int _br = __ki*16 + _lane%%8 + ((_lane/8)%%2)*8;\n");
    out_indent(); emit("const %s *_bptr = &%s[_br][", dtype_cuda(sb->dtype), b_n);
    emit_swz_col(sb, "_br", "(__ni*16 + (_lane/16)*8)");
    emit("];\n");
    out_indent();
    emit("asm(\"{ .reg .u64 t; cvta.to.shared.u64 t,%%1;"
         " cvt.u32.u64 %%0,t; }\" : \"=r\"(_sb) : \"l\"(_bptr));\n");
    out_indent();
    emit("asm volatile(\"ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16"
         " {%%0,%%1,%%2,%%3},[%%4];\"\n");
    out_indent();
    emit("    : \"=r\"(_b[0]),\"=r\"(_b[1]),\"=r\"(_b[2]),\"=r\"(_b[3])"
         " : \"r\"(_sb));\n");
    indent_lvl--; out_indent(); emit("}\n");

    /* Two m16n8k16 mma.sync sharing the x4 B load */
    for (int nh = 0; nh < 2; nh++) {
        out_indent();
        emit("asm volatile(\"%s \"\n", rule->mma_fn);
        out_indent();
        emit("    \"{%%0,%%1,%%2,%%3},{%%4,%%5,%%6,%%7},{%%8,%%9},{%%0,%%1,%%2,%%3};\"\n");
        out_indent();
        emit("    : \"+f\"(%s[__mi][__ni][%d][0]),"
                   "\"+f\"(%s[__mi][__ni][%d][1]),"
                   "\"+f\"(%s[__mi][__ni][%d][2]),"
                   "\"+f\"(%s[__mi][__ni][%d][3])\n",
             acc_n, nh, acc_n, nh, acc_n, nh, acc_n, nh);
        out_indent();
        emit("    : \"r\"(_a[0]),\"r\"(_a[1]),\"r\"(_a[2]),\"r\"(_a[3]),"
                   "\"r\"(_b[%d]),\"r\"(_b[%d]));\n", nh*2, nh*2+1);
    }

    indent_lvl--; out_indent(); emit("}\n"); /* __ni */
    indent_lvl--; out_indent(); emit("}\n"); /* __mi/__ki */
    indent_lvl--; out_indent(); emit("}\n"); /* outer block */
}

/* Scatter accumulator regs to pointer (device or shared memory).
 * Lane t holds acc[mi][ni][nh][0..3] at matrix positions:
 *   [0]: D[mi*16 + t/4    ][ni*16 + nh*8 + (t%4)*2  ]
 *   [1]: D[mi*16 + t/4    ][ni*16 + nh*8 + (t%4)*2+1]
 *   [2]: D[mi*16 + t/4 + 8][ni*16 + nh*8 + (t%4)*2  ]
 *   [3]: D[mi*16 + t/4 + 8][ni*16 + nh*8 + (t%4)*2+1]  */
static void ptx_emit_store(void) {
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
    int nR = s->shape[0] / 16, nC = s->shape[1] / 16;

    out_indent(); emit("{\n"); indent_lvl++;
    out_indent(); emit("int _t = (int)(threadIdx.x %% 32);\n");
    out_indent(); emit("int _dr = _t / 4, _dc = (_t %% 4) * 2;\n");
    out_indent(); emit("auto *_base = (%s);\n", ptr);
    out_indent(); emit("int _stride = (int)(%s);\n", stride);
    out_indent();
    emit("for(int __mi=0;__mi<%d;__mi++)"
         " for(int __ni=0;__ni<%d;__ni++)"
         " for(int __nh=0;__nh<2;__nh++) {\n", nR, nC);
    indent_lvl++;
    out_indent(); emit("int _r = __mi*16 + _dr;\n");
    out_indent(); emit("int _c = __ni*16 + __nh*8 + _dc;\n");
    /* _c is even and _base is the user-supplied pointer; packing two adjacent
     * float stores into a single st.global.v2 halves the store count.
     * Falls back to 2×scalar if alignment prohibits; nvcc decides. */
    out_indent();
    emit("*(float2*)(&_base[ _r      * _stride + _c]) ="
         " make_float2(%s[__mi][__ni][__nh][0], %s[__mi][__ni][__nh][1]);\n",
         tname, tname);
    out_indent();
    emit("*(float2*)(&_base[(_r + 8) * _stride + _c]) ="
         " make_float2(%s[__mi][__ni][__nh][2], %s[__mi][__ni][__nh][3]);\n",
         tname, tname);
    indent_lvl--; out_indent(); emit("}\n");
    indent_lvl--; out_indent(); emit("}\n");
}

/* Gather accumulator regs from pointer (shared memory reload after softmax). */
static void ptx_emit_load(void) {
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
    int nR = s->shape[0] / 16, nC = s->shape[1] / 16;

    out_indent(); emit("{\n"); indent_lvl++;
    out_indent(); emit("int _t = (int)(threadIdx.x %% 32);\n");
    out_indent(); emit("int _dr = _t / 4, _dc = (_t %% 4) * 2;\n");
    out_indent(); emit("const auto *_base = (%s);\n", ptr);
    out_indent(); emit("int _stride = (int)(%s);\n", stride);
    out_indent();
    emit("for(int __mi=0;__mi<%d;__mi++)"
         " for(int __ni=0;__ni<%d;__ni++)"
         " for(int __nh=0;__nh<2;__nh++) {\n", nR, nC);
    indent_lvl++;
    out_indent(); emit("int _r = __mi*16 + _dr;\n");
    out_indent(); emit("int _c = __ni*16 + __nh*8 + _dc;\n");
    out_indent();
    emit("float2 _v0 = *(const float2*)(&_base[ _r      * _stride + _c]);\n");
    out_indent();
    emit("float2 _v1 = *(const float2*)(&_base[(_r + 8) * _stride + _c]);\n");
    out_indent(); emit("%s[__mi][__ni][__nh][0] = _v0.x;\n", tname);
    out_indent(); emit("%s[__mi][__ni][__nh][1] = _v0.y;\n", tname);
    out_indent(); emit("%s[__mi][__ni][__nh][2] = _v1.x;\n", tname);
    out_indent(); emit("%s[__mi][__ni][__nh][3] = _v1.y;\n", tname);
    indent_lvl--; out_indent(); emit("}\n");
    indent_lvl--; out_indent(); emit("}\n");
}

static void ptx_emit_barrier(void) {
    advance(); expect('(', "("); expect(')', ")"); expect(';', ";");
    out_indent(); emit("__syncthreads();\n");
}

static void ptx_emit_fence(void) {
    advance(); expect('(', "("); expect(')', ")"); expect(';', ";");
    out_indent(); emit("__syncwarp();\n");
}

/* async_copy(smem_dst, gmem_src, nbytes)
 * nbytes must be a compile-time constant (16, 32, or 64).
 * Emits cp.async.ca.shared.global — fire-and-forget, no stall. */
static void ptx_emit_async_copy(void) {
    advance(); expect('(', "(");
    char dst[512];  parse_expr_into(dst, sizeof(dst));
    expect(',', ",");
    char src[512];  parse_expr_into(src, sizeof(src));
    expect(',', ",");
    char nb[64];    parse_expr_into(nb, sizeof(nb));
    expect(')', ")"); expect(';', ";");
    bt_stats.async_copy_count++;
    bt_stats.async_copy_bytes += atoi(nb);  /* best-effort for literal ints */

    out_indent(); emit("{\n"); indent_lvl++;
    out_indent(); emit("unsigned _daddr;\n");
    out_indent();
    emit("asm(\"{ .reg .u64 t; cvta.to.shared.u64 t,%%1;"
         " cvt.u32.u64 %%0,t; }\" : \"=r\"(_daddr) : \"l\"((void*)(%s)));\n", dst);
    out_indent();
    emit("asm volatile(\"cp.async.ca.shared.global [%%0],[%%1],%s;\""
         " :: \"r\"(_daddr), \"l\"((const void*)(%s)));\n", nb, src);
    indent_lvl--; out_indent(); emit("}\n");
}

/* async_commit()
 * Closes the current async batch into a group that wait(N) can count. */
static void ptx_emit_async_commit(void) {
    advance(); expect('(', "("); expect(')', ")"); expect(';', ";");
    out_indent();
    emit("asm volatile(\"cp.async.commit_group;\" ::: \"memory\");\n");
}

/* async_wait()        → cp.async.wait_all           (legacy, 1-stage pipeline)
 * async_wait(N)       → cp.async.wait_group N       (N-stage pipeline)
 *   N must be a compile-time constant expression ≥ 0.  Emits an
 *   `n` asm constraint so nvcc refuses non-immediate args. */
static void ptx_emit_async_wait(void) {
    advance(); expect('(', "(");
    if (cur.kind == ')') {
        advance(); expect(';', ";");
        out_indent();
        emit("asm volatile(\"cp.async.wait_all;\" ::: \"memory\");\n");
        return;
    }
    char n[64]; parse_expr_into(n, sizeof(n));
    expect(')', ")"); expect(';', ";");
    out_indent();
    emit("asm volatile(\"cp.async.wait_group %%0;\""
         " :: \"n\"((int)(%s)) : \"memory\");\n", n);
}

/* reduce_block(sum|max|min, scratch_tile, val, out)
 * scratch_tile: shared tile<f32, N, 1>, N = number of warps (≤ 32).
 * All threads receive the result in `out` after two __syncthreads(). */
static void ptx_emit_reduce_block(void) {
    advance();
    expect('(', "(");
    if (cur.kind != TK_ID) die("line %d: reduce_block: expected op", cur.line);
    char op[16]; snprintf(op, 16, "%s", cur.str); advance();
    expect(',', ",");
    if (cur.kind != TK_ID) die("line %d: reduce_block: expected scratch tile", cur.line);
    char sname[64]; snprintf(sname, 64, "%s", cur.str); advance();
    Sym *ss = sym_lookup(sname);
    if (!ss || ss->kind != SYM_TILE || ss->memspace != MS_SHARED)
        die("reduce_block: '%s' is not a shared tile", sname);
    int nw = ss->shape[0];
    if (nw > 32) die("reduce_block: scratch rows must be ≤ 32 (got %d)", nw);
    expect(',', ",");
    char val[256]; parse_expr_into(val, sizeof(val));
    expect(',', ",");
    if (cur.kind != TK_ID) die("line %d: reduce_block: expected output var", cur.line);
    char out[64]; snprintf(out, 64, "%s", cur.str); advance();
    expect(')', ")"); expect(';', ";");

    const char *wfn, *id;
    if      (!strcmp(op, "sum")) { wfn = "__reduce_add_sync"; id = "0.0f"; }
    else if (!strcmp(op, "max")) { wfn = "__reduce_max_sync"; id = "(-3.402823466e+38f)"; }
    else if (!strcmp(op, "min")) { wfn = "__reduce_min_sync"; id = "(3.402823466e+38f)"; }
    else die("reduce_block: unknown op '%s' (sum/max/min)", op);

    out_indent(); emit("{\n"); indent_lvl++;
    out_indent(); emit("float _rb_w = %s(__activemask(), (float)(%s));\n", wfn, val);
    out_indent(); emit("if (threadIdx.x %% 32 == 0) %s[threadIdx.x / 32][0] = _rb_w;\n", sname);
    out_indent(); emit("__syncthreads();\n");
    out_indent(); emit("float _rb = (threadIdx.x < %d) ? (float)%s[threadIdx.x %% 32][0] : %s;\n",
                       nw, sname, id);
    out_indent(); emit("_rb = %s(0xffffffff, _rb);\n", wfn);
    out_indent(); emit("if (threadIdx.x == 0) %s[0][0] = _rb;\n", sname);
    out_indent(); emit("__syncthreads();\n");
    out_indent(); emit("%s = %s[0][0];\n", out, sname);
    indent_lvl--; out_indent(); emit("}\n");
}

/* pool(sum|max|min, rows|cols, result_array, shared_tile) */
static void ptx_emit_pool(void) {
    advance();
    expect('(', "(");
    if (cur.kind != TK_ID) die("line %d: pool: expected op", cur.line);
    char op[16]; snprintf(op, 16, "%s", cur.str); advance();
    expect(',', ",");
    if (cur.kind != TK_ID) die("line %d: pool: expected axis (rows/cols)", cur.line);
    char axis[16]; snprintf(axis, 16, "%s", cur.str); advance();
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

    /* CUDA __reduce_{add,max,min}_sync are int-only; for f32 emit a shfl_xor
     * butterfly (5 steps for a 32-lane warp). */
    const char *acc_op, *id;
    if      (!strcmp(op, "sum")) { acc_op = "+";      id = "0.0f"; }
    else if (!strcmp(op, "max")) { acc_op = "fmaxf";  id = "(-3.402823466e+38f)"; }
    else if (!strcmp(op, "min")) { acc_op = "fminf";  id = "(3.402823466e+38f)"; }
    else die("pool: unknown op '%s' (sum/max/min)", op);
    int is_max_min = strcmp(op, "sum") != 0;

    int along_cols = !strcmp(axis, "cols");
    out_indent(); emit("{\n"); indent_lvl++;
    if (along_cols) {
        out_indent(); emit("for (int __r = 0; __r < %d; __r++) {\n", R); indent_lvl++;
        out_indent(); emit("float __v = %s;\n", id);
        out_indent(); emit("for (int __c = threadIdx.x %% 32; __c < %d; __c += 32) ", C);
    } else {
        out_indent(); emit("for (int __c = 0; __c < %d; __c++) {\n", C); indent_lvl++;
        out_indent(); emit("float __v = %s;\n", id);
        out_indent(); emit("for (int __r = threadIdx.x %% 32; __r < %d; __r += 32) ", R);
    }
    if (is_max_min)
        emit("__v = %s(__v, (float)%s[__r][__c]);\n", acc_op, tname);
    else
        emit("__v += (float)%s[__r][__c];\n", tname);
    /* butterfly warp-reduce on float */
    for (int stride = 16; stride >= 1; stride /= 2) {
        out_indent();
        if (is_max_min)
            emit("__v = %s(__v, __shfl_xor_sync(0xffffffffu, __v, %d));\n",
                 acc_op, stride);
        else
            emit("__v %s= __shfl_xor_sync(0xffffffffu, __v, %d);\n",
                 acc_op, stride);
    }
    out_indent();
    emit("%s[%s] = __v;\n", rname, along_cols ? "__r" : "__c");
    indent_lvl--; out_indent(); emit("}\n");
    indent_lvl--; out_indent(); emit("}\n");
}

static const StmtPrim ptx_stmt_prims[] = {
    { "mma",          ptx_emit_mma          },
    { "mma_from_reg", ptx_emit_mma_from_reg },
    { "barrier",      ptx_emit_barrier      },
    { "fence",        ptx_emit_fence        },
    { "store",        ptx_emit_store        },
    { "load",         ptx_emit_load         },
    { "async_copy",   ptx_emit_async_copy   },
    { "async_commit", ptx_emit_async_commit },
    { "async_wait",   ptx_emit_async_wait   },
    { "reduce_block", ptx_emit_reduce_block },
    { "pool",         ptx_emit_pool         },
    { "gather",       emit_gather           },  /* shared (btile.c) */
    { "scatter",      emit_scatter          },
    { "transpose",    emit_transpose        },
    { "dequant",      emit_dequant          },
    { "dequant4",     emit_dequant4         },
    { "conv_mma",     emit_conv_mma         },
    { NULL, NULL }
};

const Backend backend_ptx = {
    .id                 = "ptx",
    .shared_bytes_limit = 99 * 1024,
    .simd_mats          = ptx_simd_mats,
    .mma_rules          = ptx_mma_rules,
    .expr_prims         = ptx_expr_prims,
    .stmt_prims         = ptx_stmt_prims,
    .func_prims         = btile_func_prims_ptx,
    .preamble           = ptx_preamble,
    .kernel_sig         = ptx_kernel_sig,
    .kernel_epilogue    = ptx_kernel_epilogue,
    .smem_pool_decl     = ptx_smem_pool_decl,
    .tile_shared_decl   = ptx_tile_shared_decl,
    .tile_reg_decl      = ptx_tile_reg_decl,
    .scalar_type        = dtype_cuda,
    .lane_expr          = "(int)(threadIdx.x % 32)",
    .simd_w             = 32,
};
