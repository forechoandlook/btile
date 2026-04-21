/* btile_emit.c — backend vtable lookup helpers and shared element-wise emitters.
 *
 * Provides: find_simd_mat(), find_mma_rule(),
 *           btile_func_prims_msl[], btile_func_prims_ptx[],
 *           emit_gather(), emit_scatter(), emit_transpose(),
 *           emit_dequant(), emit_dequant4(), emit_conv_mma().
 *
 * Internal: emit_elem_loop_open(), parse_tile_ident().
 *
 * Depends on btile.c for: emit(), out_indent(), BE, sym_lookup(),
 *   parse_expr_into().  Depends on btile_lex.c (via btile.h) for:
 *   cur, advance(), expect(), die().
 *
 * Stmt dispatch (emit_primitive_stmt) and expr dispatch
 * (emit_primitive_expr) live in btile.c — this keeps the dependency
 * arrow one-way: btile_emit.c → btile.c, never the reverse.
 */

#include "btile.h"
#include <string.h>
#include <stdio.h>

/* =============================================================== *
 *  § 4a  Backend vtable lookup helpers
 * =============================================================== */

const SimdMat *find_simd_mat(int dt, int r, int c) {
    for (const SimdMat *m = BE->simd_mats; m->mat_type; m++)
        if (m->dtype == dt && m->rows == r && m->cols == c) return m;
    return NULL;
}

const MmaRule *find_mma_rule(int acc, int a, int b, int r, int k, int c) {
    for (const MmaRule *m = BE->mma_rules; m->mma_fn; m++)
        if (m->dt_acc == acc && m->dt_a == a && m->dt_b == b &&
            m->r == r && m->k == k && m->c == c) return m;
    return NULL;
}

/* ---- Portable warp-primitive function rewrites (single source of truth) --
 *
 * GPU backends reference these arrays rather than each defining their own.
 *
 * MSL:  _sync variants drop the mask (Metal SIMD always acts on active lanes).
 * PTX:  non-_sync variants prepend __activemask(); _sync variants pass the
 *       caller-supplied mask straight through.
 */
const FuncPrim btile_func_prims_msl[] = {
    { "simd_max_sync",          "simd_max",          NULL, 1 },
    { "simd_min_sync",          "simd_min",          NULL, 1 },
    { "simd_sum_sync",          "simd_sum",          NULL, 1 },
    { "simd_broadcast_sync",    "simd_broadcast",    NULL, 1 },
    { "simd_shuffle_xor_sync",  "simd_shuffle_xor",  NULL, 1 },
    { "simd_shuffle_down_sync", "simd_shuffle_down", NULL, 1 },
    { "simd_shuffle_up_sync",   "simd_shuffle_up",   NULL, 1 },
    { NULL, NULL, NULL, 0 }
};

const FuncPrim btile_func_prims_ptx[] = {
    /* simd_*(x): full-warp shorthand, mask = __activemask() */
    { "simd_max",          "__reduce_max_sync",  "__activemask()", 0 },
    { "simd_min",          "__reduce_min_sync",  "__activemask()", 0 },
    { "simd_sum",          "__reduce_add_sync",  "__activemask()", 0 },
    { "simd_and",          "__reduce_and_sync",  "__activemask()", 0 },
    { "simd_or",           "__reduce_or_sync",   "__activemask()", 0 },
    { "simd_broadcast",    "__shfl_sync",        "__activemask()", 0 },
    { "simd_shuffle_xor",  "__shfl_xor_sync",    "__activemask()", 0 },
    { "simd_shuffle_down", "__shfl_down_sync",   "__activemask()", 0 },
    { "simd_shuffle_up",   "__shfl_up_sync",     "__activemask()", 0 },
    /* simd_*_sync(mask, x): caller supplies mask explicitly */
    { "simd_max_sync",          "__reduce_max_sync",   NULL, 0 },
    { "simd_min_sync",          "__reduce_min_sync",   NULL, 0 },
    { "simd_sum_sync",          "__reduce_add_sync",   NULL, 0 },
    { "simd_broadcast_sync",    "__shfl_sync",         NULL, 0 },
    { "simd_shuffle_xor_sync",  "__shfl_xor_sync",     NULL, 0 },
    { "simd_shuffle_down_sync", "__shfl_down_sync",    NULL, 0 },
    { "simd_shuffle_up_sync",   "__shfl_up_sync",      NULL, 0 },
    { NULL, NULL, NULL, 0 }
};

/* =============================================================== *
 *  § 4b  Shared element-wise emitters
 * =============================================================== */

/* Shared lane-stride element iterator skeleton:
 *
 *     for (int __r = 0; __r < R; __r++)
 *       for (int __c = lane; __c < C; __c += simd_w)
 *           BODY(__r, __c);
 *
 * GPU: lane = BE->lane_expr, simd_w = 32.
 * CPU: lane = 0, simd_w = 1 → dense loop, auto-vectorised by -O3. */
static void emit_elem_loop_open(int R, int C) {
    out_indent();
    emit("for (int __r = 0; __r < %d; __r++)\n", R);
    out_indent();
    if (BE->lane_expr && BE->simd_w > 1)
        emit("    for (int __c = %s; __c < %d; __c += %d)\n",
             BE->lane_expr, C, BE->simd_w);
    else
        emit("    for (int __c = 0; __c < %d; __c++)\n", C);
}

/* Read a bare shared-tile identifier from the token stream. */
static Sym *parse_tile_ident(const char *what) {
    if (cur.kind != TK_ID) die("line %d: %s: expected tile name", cur.line, what);
    Sym *s = sym_lookup(cur.str);
    if (!s || s->kind != SYM_TILE || s->memspace != MS_SHARED)
        die("line %d: %s: '%s' is not a shared tile", cur.line, what, cur.str);
    advance();
    return s;
}

/* gather(tile, ptr, indices, col_stride)
 *   tile[r][c] = ptr[indices[r] * col_stride + c] */
void emit_gather(void) {
    advance(); expect('(', "(");
    Sym *s = parse_tile_ident("gather");
    expect(',', ",");
    char ptr[512];    parse_expr_into(ptr,    sizeof(ptr));    expect(',', ",");
    char idx[256];    parse_expr_into(idx,    sizeof(idx));    expect(',', ",");
    char stride[256]; parse_expr_into(stride, sizeof(stride));
    expect(')', ")"); expect(';', ";");

    emit_elem_loop_open(s->shape[0], s->shape[1]);
    out_indent();
    emit("        %s[__r][__c] = (%s)[(%s)[__r] * (%s) + __c];\n",
         s->name, ptr, idx, stride);
}

/* scatter(ptr, indices, col_stride, tile)
 *   ptr[indices[r] * col_stride + c] = tile[r][c] */
void emit_scatter(void) {
    advance(); expect('(', "(");
    char ptr[512];    parse_expr_into(ptr,    sizeof(ptr));    expect(',', ",");
    char idx[256];    parse_expr_into(idx,    sizeof(idx));    expect(',', ",");
    char stride[256]; parse_expr_into(stride, sizeof(stride)); expect(',', ",");
    Sym *s = parse_tile_ident("scatter");
    expect(')', ")"); expect(';', ";");

    emit_elem_loop_open(s->shape[0], s->shape[1]);
    out_indent();
    emit("        (%s)[(%s)[__r] * (%s) + __c] = %s[__r][__c];\n",
         ptr, idx, stride, s->name);
}

/* transpose(dst, src): dst[c][r] = src[r][c] */
void emit_transpose(void) {
    advance(); expect('(', "(");
    Sym *sd = parse_tile_ident("transpose");
    expect(',', ",");
    Sym *ss = parse_tile_ident("transpose");
    expect(')', ")"); expect(';', ";");

    int M = ss->shape[0], N = ss->shape[1];
    if (sd->shape[0] != N || sd->shape[1] != M)
        die("transpose: dst[%d][%d] must be [%d][%d]",
            sd->shape[0], sd->shape[1], N, M);

    emit_elem_loop_open(M, N);
    out_indent();
    emit("        %s[__c][__r] = %s[__r][__c];\n", sd->name, ss->name);
}

/* dequant(dst_f32, src_intN, scale): element-wise float(src) * scale */
void emit_dequant(void) {
    advance(); expect('(', "(");
    Sym *sd = parse_tile_ident("dequant");
    expect(',', ",");
    Sym *ss = parse_tile_ident("dequant");
    expect(',', ",");
    char scale[256]; parse_expr_into(scale, sizeof(scale));
    expect(')', ")"); expect(';', ";");

    (void)sd;
    emit_elem_loop_open(ss->shape[0], ss->shape[1]);
    out_indent();
    emit("        %s[__r][__c] = (float)%s[__r][__c] * (%s);\n",
         sd->name, ss->name, scale);
}

/* dequant4(dst_f32, src_u8, scale): two signed int4 per byte.
 * Low nibble = first (col 2p), high nibble = second (col 2p+1).
 * Nibbles are sign-extended from [-8, 7]; dst cols = 2 × src cols.
 * Counterpart for UNSIGNED nibble + zero-point (W4A16 style) should be
 * written inline in the .btile — this primitive is symmetric only. */
void emit_dequant4(void) {
    advance(); expect('(', "(");
    Sym *sd = parse_tile_ident("dequant4");
    expect(',', ",");
    Sym *ss = parse_tile_ident("dequant4");
    expect(',', ",");
    char scale[256]; parse_expr_into(scale, sizeof(scale));
    expect(')', ")"); expect(';', ";");

    if (sd->shape[0] != ss->shape[0] || sd->shape[1] != ss->shape[1] * 2)
        die("dequant4: dst[%d][%d] must be [%d][%d] (cols = 2 × src cols)",
            sd->shape[0], sd->shape[1], ss->shape[0], ss->shape[1] * 2);
    int M = ss->shape[0], Np = ss->shape[1];

    out_indent();
    emit("for (int __r = 0; __r < %d; __r++)\n", M);
    out_indent();
    if (BE->lane_expr && BE->simd_w > 1)
        emit("    for (int __p = %s; __p < %d; __p += %d) {\n",
             BE->lane_expr, Np, BE->simd_w);
    else
        emit("    for (int __p = 0; __p < %d; __p++) {\n", Np);
    out_indent();
    emit("        int __pk = (int)(unsigned char)%s[__r][__p];\n", ss->name);
    out_indent();
    emit("        int __lo = (__pk & 0xF); if (__lo >= 8) __lo -= 16;\n");
    out_indent();
    emit("        int __hi = (__pk >> 4);  if (__hi >= 8) __hi -= 16;\n");
    out_indent();
    emit("        %s[__r][__p*2  ] = (float)__lo * (%s);\n", sd->name, scale);
    out_indent();
    emit("        %s[__r][__p*2+1] = (float)__hi * (%s);\n", sd->name, scale);
    out_indent(); emit("    }\n");
}

/* conv_mma(acc, in_patch, wt, stride_h, stride_w) */
void emit_conv_mma(void) {
    advance(); expect('(', "(");
    Sym *sa = parse_tile_ident("conv_mma");   /* acc  */
    expect(',', ",");
    Sym *si = parse_tile_ident("conv_mma");   /* in_patch */
    expect(',', ",");
    Sym *sw = parse_tile_ident("conv_mma");   /* wt   */
    expect(',', ",");
    char sh[128]; parse_expr_into(sh, sizeof(sh)); expect(',', ",");
    char sw_[128]; parse_expr_into(sw_, sizeof(sw_));
    expect(')', ")"); expect(';', ";");

    (void)si;
    int OH = sa->shape[0], OW = sa->shape[1];
    int KH = sw->shape[0], KW = sw->shape[1];

    out_indent(); emit("for (int _khi = 0; _khi < %d; _khi++)\n", KH);
    out_indent(); emit("  for (int _kwi = 0; _kwi < %d; _kwi++) {\n", KW);
    out_indent(); emit("    float _w = (float)%s[_khi][_kwi];\n", sw->name);
    out_indent(); emit("    for (int _oh = 0; _oh < %d; _oh++)\n", OH);
    out_indent();
    if (BE->lane_expr && BE->simd_w > 1)
        emit("      for (int _ow = %s; _ow < %d; _ow += %d)\n",
             BE->lane_expr, OW, BE->simd_w);
    else
        emit("      for (int _ow = 0; _ow < %d; _ow++)\n", OW);
    out_indent();
    emit("        %s[_oh][_ow] += _w * (float)%s[_oh*(%s)+_khi][_ow*(%s)+_kwi];\n",
         sa->name, si->name, sh, sw_);
    out_indent(); emit("  }\n");
}
