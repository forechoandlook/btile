/* backend_msl.c — Metal Shading Language backend for btile.
 *
 * Emits MSL 3.x source.  Relies on `simdgroup_matrix<T, 8, 8>` for
 * matrix-multiply-accumulate on Apple simdgroup (32-lane wavefront).
 *
 * Adding a new dtype that Apple exposes as `simdgroup_<T>8x8` =
 * one row in `msl_simd_mats` + one row in `msl_mma_rules`.
 */
#include "btile.h"
#include <string.h>

/* ---- MSL scalar type spelling -- */
static const char *dtype_msl(int dt) {
    switch (dt) {
    case DT_VOID: return "void";
    case DT_I8:   return "char";   case DT_I16:  return "short";
    case DT_I32:  return "int";    case DT_I64:  return "long";
    case DT_U8:   return "uchar";  case DT_U16:  return "ushort";
    case DT_U32:  return "uint";   case DT_U64:  return "ulong";
    case DT_F16:  return "half";   case DT_BF16: return "bfloat";
    case DT_F32:  return "float";  case DT_F64:  return "double";
    default: return "/*bad dtype*/";
    }
}

/* ---- tables ---- */

static const SimdMat msl_simd_mats[] = {
    { DT_F32,  8, 8, "simdgroup_float8x8"  },
    { DT_F16,  8, 8, "simdgroup_half8x8"   },
    { DT_BF16, 8, 8, "simdgroup_bfloat8x8" },  /* Metal 3.1+, M3+ */
    { 0, 0, 0, NULL }
};

static const MmaRule msl_mma_rules[] = {
    { DT_F32,  DT_F32,  DT_F32,  8, 8, 8, "simdgroup_multiply_accumulate" },
    { DT_F16,  DT_F16,  DT_F16,  8, 8, 8, "simdgroup_multiply_accumulate" },
    { DT_BF16, DT_BF16, DT_BF16, 8, 8, 8, "simdgroup_multiply_accumulate" },
    /* mixed precision: f16 inputs → f32 accumulator (flash-attn QK^T, W4A16) */
    { DT_F32,  DT_F16,  DT_F16,  8, 8, 8, "simdgroup_multiply_accumulate" },
    { 0, 0, 0, 0, 0, 0, NULL }
};

/* Warp primitive rewrites — shared table defined in btile.c. */

static const ExprPrim msl_expr_prims[] = {
    { "block_x",    "(int)_btile_tgid.x" },
    { "block_y",    "(int)_btile_tgid.y" },
    { "block_z",    "(int)_btile_tgid.z" },
    { "thread_x",   "(int)_btile_tid.x"  },
    { "thread_y",   "(int)_btile_tid.y"  },
    { "thread_z",   "(int)_btile_tid.z"  },
    { "simd_lane",  "(int)_btile_lane"   },
    { "simd_group", "(int)_btile_sgid"   },
    { NULL, NULL }
};

/* ---- emitters ---- */

static void msl_preamble(void) {
    emit("#include <metal_stdlib>\n");
    emit("#include <metal_simdgroup>\n");
    emit("#include <metal_simdgroup_matrix>\n");
    emit("using namespace metal;\n\n");
}

static void msl_kernel_sig(const char *name, const ParamInfo *p, int npar) {
    emit("kernel void %s(\n", name);
    for (int i = 0; i < npar; i++) {
        emit("    ");
        if (p[i].is_ptr) {
            emit("device %s *%s [[buffer(%d)]]",
                 dtype_msl(p[i].dtype), p[i].name, p[i].buffer_idx);
        } else {
            emit("constant %s &%s [[buffer(%d)]]",
                 dtype_msl(p[i].dtype), p[i].name, p[i].buffer_idx);
        }
        emit(",\n");
    }
    emit("    uint3 _btile_tgid [[threadgroup_position_in_grid]],\n");
    emit("    uint3 _btile_tid  [[thread_position_in_threadgroup]],\n");
    emit("    uint  _btile_sgid [[simdgroup_index_in_threadgroup]],\n");
    emit("    uint  _btile_lane [[thread_index_in_simdgroup]]\n");
    emit(")\n{\n");
}

static void msl_kernel_epilogue(void) {
    emit("}\n");
}

static void msl_smem_pool_decl(const char *name, int bytes) {
    emit("threadgroup char %s[%d];\n", name, bytes);
}

static void msl_tile_shared_decl(const Sym *s) {
    out_indent();
    if (s->smem_offset >= 0) {
        emit("threadgroup %s (*%s)[%d] ="
             " (threadgroup %s (*)[%d])((threadgroup char*)%s + %d);\n",
             dtype_msl(s->dtype), s->name, s->shape[1],
             dtype_msl(s->dtype), s->shape[1],
             smem_pool_name, s->smem_offset);
        return;
    }
    if (s->smem_offset == -2) {
        emit("threadgroup %s (*%s)[%d] ="
             " (threadgroup %s (*)[%d])((threadgroup char*)%s + (%s));\n",
             dtype_msl(s->dtype), s->name, s->shape[1],
             dtype_msl(s->dtype), s->shape[1],
             smem_pool_name, s->smem_off_expr);
        return;
    }
    emit("threadgroup %s %s", dtype_msl(s->dtype), s->name);
    if (s->array_len) emit("[%d]", s->array_len);
    emit("[%d][%d];\n", s->shape[0], s->shape[1]);
}

/* reg tile of logical shape R×C is emitted as a fragment grid of 8×8
 * simdgroup matrices: `simdgroup_<T>8x8 name[R/8][C/8]`.  R=C=8 reduces
 * to [1][1]; MSL folds the init/iteration loops. */
static void msl_tile_reg_decl(const Sym *s, int has_init, const char *init_expr) {
    if (s->array_len) die("reg tile pipeline arrays not supported (tile '%s')", s->name);
    int R = s->shape[0], C = s->shape[1];
    if (R % 8 || C % 8) die("reg tile dims must be multiples of 8 (tile '%s': %dx%d)", s->name, R, C);
    int nR = R / 8, nC = C / 8;
    const SimdMat *m = find_simd_mat(s->dtype, 8, 8);
    if (!m) die("no 8x8 simdgroup type for %s", dtype_name(s->dtype));

    out_indent();
    emit("%s %s[%d][%d];\n", m->mat_type, s->name, nR, nC);
    if (has_init) {
        out_indent();
        emit("for (int __i = 0; __i < %d; __i++) for (int __j = 0; __j < %d; __j++)"
             " %s[__i][__j] = %s(%s);\n",
             nR, nC, s->name, m->mat_type, init_expr);
    }
}

static void msl_emit_mma(void) {
    advance();  /* 'mma' */
    expect('(', "(");
    if (cur.kind != TK_ID) die("line %d: mma: expected acc identifier", cur.line);
    char acc_n[64]; snprintf(acc_n, 64, "%s", cur.str); advance();
    expect(',', ",");
    if (cur.kind != TK_ID) die("line %d: mma: expected A identifier", cur.line);
    char a_n[64];   snprintf(a_n, 64, "%s", cur.str); advance();
    expect(',', ",");
    if (cur.kind != TK_ID) die("line %d: mma: expected B identifier", cur.line);
    char b_n[64];   snprintf(b_n, 64, "%s", cur.str); advance();
    expect(')', ")");
    expect(';', ";");

    Sym *sacc = sym_lookup(acc_n);
    Sym *sa   = sym_lookup(a_n);
    Sym *sb   = sym_lookup(b_n);
    if (!sacc || sacc->kind != SYM_TILE || sacc->memspace != MS_REG)
        die("mma: '%s' is not a reg tile", acc_n);
    if (!sa || sa->kind != SYM_TILE || sa->memspace != MS_SHARED)
        die("mma: '%s' is not a shared tile", a_n);
    if (!sb || sb->kind != SYM_TILE || sb->memspace != MS_SHARED)
        die("mma: '%s' is not a shared tile", b_n);
    /* MSL's simdgroup_load owns the lane→element mapping; we can't inject a
     * swizzle into it.  Reject swizzled A/B so the user doesn't write a
     * swz()-aware store circuit that mma() then silently ignores. */
    if (sa->swizzle_bits > 0) die("mma: MSL backend does not support swizzled A tile '%s'", a_n);
    if (sb->swizzle_bits > 0) die("mma: MSL backend does not support swizzled B tile '%s'", b_n);

    int R = sacc->shape[0], C = sacc->shape[1], Kd = sa->shape[1];
    if (sa->shape[0] != R)  die("mma: A.rows(%d) != acc.rows(%d)", sa->shape[0], R);
    if (sb->shape[0] != Kd) die("mma: B.rows(%d) != A.cols(%d)", sb->shape[0], Kd);
    if (sb->shape[1] != C)  die("mma: B.cols(%d) != acc.cols(%d)", sb->shape[1], C);
    if (R % 8 || C % 8 || Kd % 8)
        die("mma: all dims must be multiples of 8 (got %dx%dx%d)", R, Kd, C);

    /* Rule is looked up at the fragment granularity (8x8x8 on Metal). */
    const MmaRule *rule = find_mma_rule(sacc->dtype, sa->dtype, sb->dtype, 8, 8, 8);
    if (!rule) die("no mma rule for <%s,%s,%s> fragment 8x8x8",
                   dtype_name(sacc->dtype), dtype_name(sa->dtype), dtype_name(sb->dtype));
    const SimdMat *ma = find_simd_mat(sa->dtype, 8, 8);
    const SimdMat *mb = find_simd_mat(sb->dtype, 8, 8);
    if (!ma || !mb) die("mma: no 8x8 simdgroup type for operands");

    int nR = R / 8, nC = C / 8, nK = Kd / 8;
    int sa_cols = sa->shape[1], sb_cols = sb->shape[1];

    /* Loop order: ki × mi outer (A fragment hoisted above ni inner loop).
     * Each A fragment is loaded once and reused for all nC B fragments,
     * reducing A loads from nR*nC*nK to nR*nK.
     * B is loaded with transpose_matrix=true so row-major shared memory
     * (K×N layout) is correctly interpreted as the column operand. */
    out_indent(); emit("{\n"); indent_lvl++;
    out_indent(); emit("%s _mma_a;\n", ma->mat_type);
    out_indent(); emit("%s _mma_b;\n", mb->mat_type);
    out_indent(); emit("for (int __ki = 0; __ki < %d; __ki++)"
                      " for (int __mi = 0; __mi < %d; __mi++) {\n", nK, nR);
    indent_lvl++;
    out_indent(); emit("simdgroup_load(_mma_a, &%s[__mi*8][__ki*8], %d);\n", a_n, sa_cols);
    out_indent(); emit("for (int __ni = 0; __ni < %d; __ni++) {\n", nC);
    indent_lvl++;
    out_indent(); emit("simdgroup_load(_mma_b, &%s[__ki*8][__ni*8], %d, ulong2(0), true);\n",
                      b_n, sb_cols);
    out_indent(); emit("%s(%s[__mi][__ni], _mma_a, _mma_b, %s[__mi][__ni]);\n",
                      rule->mma_fn, acc_n, acc_n);
    indent_lvl--;
    out_indent(); emit("}\n"); /* ni */
    indent_lvl--;
    out_indent(); emit("}\n"); /* ki × mi */
    indent_lvl--;
    out_indent(); emit("}\n");
}

static void msl_emit_barrier(void) {
    advance(); expect('(', "("); expect(')', ")"); expect(';', ";");
    out_indent(); emit("threadgroup_barrier(mem_flags::mem_threadgroup);\n");
}

static void msl_emit_fence(void) {
    advance(); expect('(', "("); expect(')', ")"); expect(';', ";");
    out_indent(); emit("simdgroup_barrier(mem_flags::mem_threadgroup);\n");
}

static void msl_emit_store(void) {
    advance();
    expect('(', "(");
    char ptr[512];    parse_expr_into(ptr, sizeof(ptr));
    expect(',', ",");
    char stride[256]; parse_expr_into(stride, sizeof(stride));
    expect(',', ",");
    if (cur.kind != TK_ID) die("line %d: store: expected tile identifier", cur.line);
    char tname[64]; snprintf(tname, 64, "%s", cur.str); advance();
    expect(')', ")"); expect(';', ";");

    Sym *s = sym_lookup(tname);
    if (!s || s->kind != SYM_TILE || s->memspace != MS_REG)
        die("store: '%s' is not a reg tile", tname);
    int nR = s->shape[0] / 8, nC = s->shape[1] / 8;
    out_indent(); emit("for (int __mi = 0; __mi < %d; __mi++)"
                      " for (int __ni = 0; __ni < %d; __ni++)\n", nR, nC);
    out_indent(); emit("    simdgroup_store(%s[__mi][__ni],"
                      " (%s) + __mi*8*(%s) + __ni*8, (%s));\n",
                      tname, ptr, stride, stride);
}

static void msl_emit_load(void) {
    advance();
    expect('(', "(");
    if (cur.kind != TK_ID) die("line %d: load: expected tile identifier", cur.line);
    char tname[64]; snprintf(tname, 64, "%s", cur.str); advance();
    expect(',', ",");
    char ptr[512];    parse_expr_into(ptr, sizeof(ptr));
    expect(',', ",");
    char stride[256]; parse_expr_into(stride, sizeof(stride));
    expect(')', ")"); expect(';', ";");

    Sym *s = sym_lookup(tname);
    if (!s || s->kind != SYM_TILE || s->memspace != MS_REG)
        die("load: '%s' is not a reg tile", tname);
    int nR = s->shape[0] / 8, nC = s->shape[1] / 8;
    out_indent(); emit("for (int __mi = 0; __mi < %d; __mi++)"
                      " for (int __ni = 0; __ni < %d; __ni++)\n", nR, nC);
    out_indent(); emit("    simdgroup_load(%s[__mi][__ni],"
                      " (%s) + __mi*8*(%s) + __ni*8, (%s));\n",
                      tname, ptr, stride, stride);
}

/* reduce_block(sum|max|min, scratch_tile, val, out)
 * Block-wide scalar reduction via simdgroup + threadgroup scratch.
 * scratch_tile: shared tile<f32, N, 1> where N = number of simdgroups. */
static void msl_emit_reduce_block(void) {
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
    expect(',', ",");
    char val[256]; parse_expr_into(val, sizeof(val));
    expect(',', ",");
    if (cur.kind != TK_ID) die("line %d: reduce_block: expected output var", cur.line);
    char out[64]; snprintf(out, 64, "%s", cur.str); advance();
    expect(')', ")"); expect(';', ";");

    const char *fn, *id;
    if      (!strcmp(op, "sum")) { fn = "simd_sum"; id = "0.0f"; }
    else if (!strcmp(op, "max")) { fn = "simd_max"; id = "(-3.402823466e+38f)"; }
    else if (!strcmp(op, "min")) { fn = "simd_min"; id = "(3.402823466e+38f)"; }
    else die("reduce_block: unknown op '%s' (sum/max/min)", op);

    out_indent(); emit("{\n"); indent_lvl++;
    out_indent(); emit("%s[_btile_sgid][0] = %s((float)(%s));\n", sname, fn, val);
    out_indent(); emit("threadgroup_barrier(mem_flags::mem_threadgroup);\n");
    out_indent(); emit("float _rb = (_btile_lane < %d) ? (float)%s[_btile_lane][0] : %s;\n",
                       nw, sname, id);
    out_indent(); emit("float _rb_res = %s(_rb);\n", fn);
    out_indent(); emit("if (_btile_sgid == 0 && _btile_lane == 0) %s[0][0] = _rb_res;\n", sname);
    out_indent(); emit("threadgroup_barrier(mem_flags::mem_threadgroup);\n");
    out_indent(); emit("%s = %s[0][0];\n", out, sname);
    indent_lvl--; out_indent(); emit("}\n");
}

/* pool(sum|max|min, rows|cols, result_array, shared_tile)
 * Reduce shared tile along one spatial axis; result_array gets one value per
 * surviving dimension.  Each lane strides by 32 over the reduced axis. */
static void msl_emit_pool(void) {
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

    const char *fn, *id;
    if      (!strcmp(op, "sum")) { fn = "simd_sum"; id = "0.0f"; }
    else if (!strcmp(op, "max")) { fn = "simd_max"; id = "(-3.402823466e+38f)"; }
    else if (!strcmp(op, "min")) { fn = "simd_min"; id = "(3.402823466e+38f)"; }
    else die("pool: unknown op '%s' (sum/max/min)", op);

    int along_cols = !strcmp(axis, "cols");
    out_indent(); emit("{\n"); indent_lvl++;
    if (along_cols) {
        out_indent(); emit("for (int __r = 0; __r < %d; __r++) {\n", R); indent_lvl++;
        out_indent(); emit("float __v = %s;\n", id);
        out_indent(); emit("for (int __c = (int)_btile_lane; __c < %d; __c += 32) ", C);
        if      (!strcmp(op, "sum")) emit("__v += (float)%s[__r][__c];\n", tname);
        else if (!strcmp(op, "max")) emit("__v = max(__v, (float)%s[__r][__c]);\n", tname);
        else                         emit("__v = min(__v, (float)%s[__r][__c]);\n", tname);
        out_indent(); emit("%s[__r] = %s(__v);\n", rname, fn);
        indent_lvl--; out_indent(); emit("}\n");
    } else {
        out_indent(); emit("for (int __c = 0; __c < %d; __c++) {\n", C); indent_lvl++;
        out_indent(); emit("float __v = %s;\n", id);
        out_indent(); emit("for (int __r = (int)_btile_lane; __r < %d; __r += 32) ", R);
        if      (!strcmp(op, "sum")) emit("__v += (float)%s[__r][__c];\n", tname);
        else if (!strcmp(op, "max")) emit("__v = max(__v, (float)%s[__r][__c]);\n", tname);
        else                         emit("__v = min(__v, (float)%s[__r][__c]);\n", tname);
        out_indent(); emit("%s[__c] = %s(__v);\n", rname, fn);
        indent_lvl--; out_indent(); emit("}\n");
    }
    indent_lvl--; out_indent(); emit("}\n");
}

/* async_copy(dst, src, N) — Metal 3+ (M2/A16+) threadgroup async load.
 * dst: threadgroup T*, src: const device T*, N: element count.
 * Requires #include <metal_simdgroup> (already in preamble).
 * Must be paired with async_wait() at the same scope level. */
static void msl_emit_async_copy(void) {
    advance(); expect('(', "(");
    char dst[512]; parse_expr_into(dst, sizeof(dst));
    expect(',', ",");
    char src[512]; parse_expr_into(src, sizeof(src));
    expect(',', ",");
    char n[64]; parse_expr_into(n, sizeof(n));
    expect(')', ")"); expect(';', ";");
    out_indent();
    emit("simdgroup_event __msl_ev = simdgroup_async_copy(%s, %s,"
         " ulong2(%s, 1), ulong2(%s, 1), long2(0, 0));\n",
         dst, src, n, n);
}

/* async_commit() — no-op on Metal (no commit batching; event tracks copy). */
static void msl_emit_async_commit(void) {
    advance(); expect('(', "("); expect(')', ")"); expect(';', ";");
}

/* async_wait()    → simdgroup_async_copy_wait(&__msl_ev, 1)
 * async_wait(N)   → same (N unused; Metal tracks single event per scope). */
static void msl_emit_async_wait(void) {
    advance(); expect('(', "(");
    if (cur.kind != ')') {
        char n[64]; parse_expr_into(n, sizeof(n));
        (void)n;
    }
    expect(')', ")"); expect(';', ";");
    out_indent(); emit("simdgroup_async_copy_wait(&__msl_ev, 1);\n");
}

static const StmtPrim msl_stmt_prims[] = {
    { "mma",          msl_emit_mma          },
    { "barrier",      msl_emit_barrier      },
    { "fence",        msl_emit_fence        },
    { "store",        msl_emit_store        },
    { "load",         msl_emit_load         },
    { "async_copy",   msl_emit_async_copy   },  /* Metal 3+ */
    { "async_commit", msl_emit_async_commit },
    { "async_wait",   msl_emit_async_wait   },
    { "reduce_block", msl_emit_reduce_block },
    { "pool",         msl_emit_pool         },
    { "gather",       emit_gather           },  /* shared (btile.c) */
    { "scatter",      emit_scatter          },
    { "transpose",    emit_transpose        },
    { "dequant",      emit_dequant          },
    { "dequant4",     emit_dequant4         },
    { "conv_mma",     emit_conv_mma         },
    { NULL, NULL }
};

const Backend backend_msl = {
    .id                 = "msl",
    .shared_bytes_limit = 64 * 1024,   /* M3 max; M1/M2 limited to 32KB at runtime */
    .simd_mats          = msl_simd_mats,
    .mma_rules          = msl_mma_rules,
    .expr_prims         = msl_expr_prims,
    .stmt_prims         = msl_stmt_prims,
    .func_prims         = btile_func_prims_msl,
    .preamble           = msl_preamble,
    .kernel_sig         = msl_kernel_sig,
    .kernel_epilogue    = msl_kernel_epilogue,
    .smem_pool_decl     = msl_smem_pool_decl,
    .tile_shared_decl   = msl_tile_shared_decl,
    .tile_reg_decl      = msl_tile_reg_decl,
    .scalar_type        = dtype_msl,
    .lane_expr          = "(int)_btile_lane",
    .simd_w             = 32,
};
