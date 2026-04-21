/* btile.c — Bellard-style Tile DSL compiler, shared front-end.
 *
 *   cc -O2 btile.c btile_lex.c btile_emit.c backend_msl.c ... -o btile
 *   ./btile [-b msl] examples/gemm.btile -o gemm.metal
 *
 * No IR, no AST, no passes. Parse -> emit.  Backends live in
 * backend_<id>.c and register through `const Backend backend_<id>`.
 *
 * This file: output buffer, emit dispatch, types, symbol table,
 *            recursive-descent parser, driver.
 * btile_lex.c:  die() + lexer (token scanner only).
 * btile_emit.c: backend vtable lookup + shared element-wise emitters.
 *               Depends on this file; this file has no direct calls into it.
 */

#include "btile.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdarg.h>

/* =============================================================== *
 *  § 1  Output buffer  (exported via btile.h for btile_emit.c)
 * =============================================================== */

char *out_buf    = NULL;
int   out_len    = 0;
static int out_cap = 0;
int   indent_lvl = 0;

const Backend *BE;
static const char *src_file = "<unknown>";

static void out_grow(int need) {
    if (out_len + need <= out_cap) return;
    int nc = out_cap ? out_cap * 2 : 65536;
    while (nc < out_len + need) nc *= 2;
    out_buf = realloc(out_buf, nc);
    if (!out_buf) die("oom: output buffer");
    out_cap = nc;
}

void out_init(void) {
    if (!out_buf) { out_buf = malloc(65536); out_cap = 65536; }
    out_len = 0;
}

void out_indent(void) {
    for (int i = 0; i < indent_lvl; i++) emit("    ");
}

void emit(const char *fmt, ...) {
    va_list ap;
    int n;
    for (;;) {
        va_start(ap, fmt);
        n = vsnprintf(out_buf + out_len, out_cap - out_len, fmt, ap);
        va_end(ap);
        if (n >= 0 && out_len + n < out_cap) break;
        out_grow(out_len + (n > 0 ? n : 1024) + 1);
    }
    out_len += n;
}

static char *slurp(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) die("cannot open '%s'", path);
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *buf = malloc(n + 1);
    if (!buf) die("oom");
    if (fread(buf, 1, n, f) != (size_t)n) die("read failed");
    buf[n] = 0;
    fclose(f);
    return buf;
}

/* =============================================================== *
 *  § 2  Types
 * =============================================================== */

static int tk_to_dtype(int tk) {
    switch (tk) {
    case TK_VOID: return DT_VOID;
    case TK_I8:   return DT_I8;   case TK_I16: return DT_I16;
    case TK_I32:  return DT_I32;  case TK_I64: return DT_I64;
    case TK_U8:   return DT_U8;   case TK_U16: return DT_U16;
    case TK_U32:  return DT_U32;  case TK_U64: return DT_U64;
    case TK_F16:  return DT_F16;  case TK_BF16:return DT_BF16;
    case TK_F32:  return DT_F32;  case TK_F64: return DT_F64;
    default: return DT_NONE;
    }
}

const char *dtype_name(int dt) {
    switch (dt) {
    case DT_VOID: return "void";
    case DT_I8:   return "i8";     case DT_I16:  return "i16";
    case DT_I32:  return "i32";    case DT_I64:  return "i64";
    case DT_U8:   return "u8";     case DT_U16:  return "u16";
    case DT_U32:  return "u32";    case DT_U64:  return "u64";
    case DT_F16:  return "f16";    case DT_BF16: return "bf16";
    case DT_F32:  return "f32";    case DT_F64:  return "f64";
    default: return "?";
    }
}

int dtype_size(int dt) {
    switch (dt) {
    case DT_I8: case DT_U8:                                    return 1;
    case DT_I16: case DT_U16: case DT_F16: case DT_BF16:      return 2;
    case DT_I32: case DT_U32: case DT_F32:                     return 4;
    case DT_I64: case DT_U64: case DT_F64:                     return 8;
    default: return 0;
    }
}

/* =============================================================== *
 *  § 3  Symbol table (flat, per-kernel)
 * =============================================================== */

#define MAX_SYMS 512
static Sym   syms[MAX_SYMS];
static int   n_syms = 0;
static int   scope_depth = 0;

static void scope_enter(void) { scope_depth++; }
static void scope_leave(void) {
    while (n_syms > 0 && syms[n_syms-1].scope_depth == scope_depth) n_syms--;
    scope_depth--;
}

static Sym *sym_add(const char *name) {
    if (n_syms >= MAX_SYMS) die("symbol table overflow");
    Sym *s = &syms[n_syms++];
    memset(s, 0, sizeof(*s));
    snprintf(s->name, sizeof(s->name), "%s", name);
    s->scope_depth = scope_depth;
    return s;
}

Sym *sym_lookup(const char *name) {
    for (int i = n_syms - 1; i >= 0; i--)
        if (!strcmp(syms[i].name, name)) return &syms[i];
    return NULL;
}

static int shared_bytes_used = 0;
char smem_pool_name[64] = "";
int  smem_pool_size     = 0;

BtileStats bt_stats = {0};

static void sym_reset_kernel(void) {
    n_syms = 0;
    scope_depth = 0;
    shared_bytes_used = 0;
    smem_pool_name[0] = 0;
    smem_pool_size    = 0;
}

/* =============================================================== *
 *  § 4  Emit dispatch: swizzle, ExprPrim, StmtPrim
 * =============================================================== */

static int log2i(int n) { int r = 0; while (n > 1) { n >>= 1; r++; } return r; }

/* Single source of truth for swizzle address math.  Used by the PTX mma
 * emitter (ldmatrix) and the user-level swz() expression primitive, so
 * writer and reader always agree on the XOR formula. */
void emit_swz_col(const Sym *s, const char *row, const char *col) {
    if (!s || s->swizzle_bits <= 0) { emit("(%s)", col); return; }
    int B     = s->swizzle_bits;
    int shift = log2i(s->shape[1]) - B;
    int mask  = (1 << B) - 1;
    if (shift < 0) die("swizzle: %d bits too many for %d-col tile '%s'",
                       B, s->shape[1], s->name);
    emit("((%s) ^ (((%s) & %d) << %d))", col, row, mask, shift);
}

/* Dispatch ExprPrim table: name() → replacement string */
int emit_primitive_expr(void) {
    if (cur.kind != TK_ID || peek_kind() != '(') return 0;
    for (const ExprPrim *p = BE->expr_prims; p->name; p++) {
        if (!strcmp(p->name, cur.str)) {
            advance(); expect('(', "("); expect(')', ")");
            emit("%s", p->replacement);
            return 1;
        }
    }
    return 0;
}

/* vec_store<N>(dst_ptr, offset_bytes, src_ptr)
 * vec_load<N>(dst_ptr, src_ptr, offset_bytes)
 *   GPU: float2/float4 pointer cast → compiler emits ld/st.global.v2/v4.
 *   CPU: N scalar moves → -O3 autovectorises. */
static void emit_vec_store_load(int is_store) {
    advance();
    if (cur.kind != '<') die("line %d: vec_%s: expected '<N>'", cur.line, is_store?"store":"load");
    advance();
    if (cur.kind != TK_INT) die("line %d: vec_%s: expected vector width", cur.line, is_store?"store":"load");
    int N = (int)cur.ival;
    if (N != 1 && N != 2 && N != 4)
        die("line %d: vec_%s: N must be 1, 2, or 4", cur.line, is_store?"store":"load");
    advance();
    if (!consume_gt()) die("line %d: vec_%s: expected '>'", cur.line, is_store?"store":"load");

    expect('(', "(");
    char dst[512]; parse_expr_into(dst, sizeof(dst)); expect(',', ",");
    char off[256]; parse_expr_into(off, sizeof(off)); expect(',', ",");
    char src[512]; parse_expr_into(src, sizeof(src));
    expect(')', ")"); expect(';', ";");

    const char *vtype = N == 4 ? "float4" : N == 2 ? "float2" : "float";

    out_indent();
    if (BE->lane_expr) {
        if (is_store) {
            if (!strcmp(BE->id, "msl"))
                emit("*((device %s*)((device char*)(%s) + (%s))) = *((%s*)(%s));\n",
                     vtype, dst, off, vtype, src);
            else
                emit("*((%s*)((char*)(%s) + (%s))) = *(const %s*)(%s);\n",
                     vtype, dst, off, vtype, src);
        } else {
            if (!strcmp(BE->id, "msl"))
                emit("*((%s*)(%s)) = *((const device %s*)((const device char*)(%s) + (%s)));\n",
                     vtype, dst, vtype, src, off);
            else
                emit("*((%s*)(%s)) = *(const %s*)((const char*)(%s) + (%s));\n",
                     vtype, dst, vtype, src, off);
        }
    } else {
        if (is_store) {
            emit("{ const float *_vs = (const float*)(%s);\n", src);
            out_indent(); emit("  float *_vd = (float*)((char*)(%s) + (%s));\n", dst, off);
            for (int i = 0; i < N; i++) { out_indent(); emit("  _vd[%d] = _vs[%d];\n", i, i); }
            out_indent(); emit("}\n");
        } else {
            emit("{ const float *_vs = (const float*)((const char*)(%s) + (%s));\n", src, off);
            out_indent(); emit("  float *_vd = (float*)(%s);\n", dst);
            for (int i = 0; i < N; i++) { out_indent(); emit("  _vd[%d] = _vs[%d];\n", i, i); }
            out_indent(); emit("}\n");
        }
    }
}

/* Dispatch StmtPrim table; also handles vec_store<N>/vec_load<N>. */
int emit_primitive_stmt(void) {
    if (cur.kind != TK_ID) return 0;
    if (peek_kind() == '<') {
        if (!strcmp(cur.str, "vec_store")) { emit_vec_store_load(1); return 1; }
        if (!strcmp(cur.str, "vec_load"))  { emit_vec_store_load(0); return 1; }
    }
    if (peek_kind() != '(') return 0;
    for (const StmtPrim *p = BE->stmt_prims; p->name; p++) {
        if (!strcmp(p->name, cur.str)) { p->fn(); return 1; }
    }
    return 0;
}

/* =============================================================== *
 *  § 5  Parser — recursive descent, emit-as-you-go
 * =============================================================== */

static void parse_assign(void);
static void parse_stmt(void);
static void parse_block(void);

/* swz(TILE, row, col) — parameterised expression primitive.
 * Emits the XOR-swizzle column index for TILE using emit_swz_col().
 * Read and write paths share this one formula; changing swizzle=N on the
 * tile declaration updates every access site automatically. */
static int emit_swz_prim(void) {
    if (cur.kind != TK_ID || strcmp(cur.str, "swz")) return 0;
    if (peek_kind() != '(') return 0;
    advance();               /* eat 'swz' */
    expect('(', "(");
    if (cur.kind != TK_ID) die("line %d: swz: expected tile name", cur.line);
    Sym *s = sym_lookup(cur.str);
    if (!s || s->kind != SYM_TILE)
        die("line %d: swz: '%s' is not a tile", cur.line, cur.str);
    advance();
    expect(',', ",");
    char row[256]; parse_expr_into(row, sizeof(row));
    expect(',', ",");
    char col[256]; parse_expr_into(col, sizeof(col));
    expect(')', ")");
    emit_swz_col(s, row, col);
    return 1;
}

/* FuncPrim: handle name(args) → rewrite(first_arg, args) entirely inside
 * parse_primary so parse_postfix never sees the '(' again. */
static int emit_func_prim(void) {
    if (cur.kind != TK_ID || peek_kind() != '(') return 0;
    if (!BE->func_prims) return 0;
    for (const FuncPrim *p = BE->func_prims; p->name; p++) {
        if (strcmp(p->name, cur.str)) continue;
        advance();               /* eat function name */
        expect('(', "(");
        emit("%s(", p->rewrite);
        /* prepend synthetic first argument */
        if (p->first_arg && p->first_arg[0]) {
            emit("%s", p->first_arg);
            if (cur.kind != ')') emit(", ");
        }
        /* drop_first: consume and discard the first user argument (e.g. mask on MSL) */
        if (p->drop_first && cur.kind != ')') {
            parse_assign();      /* parse & discard */
            if (cur.kind == ',') { advance(); } /* eat comma */
        }
        if (cur.kind != ')') {
            parse_assign();
            while (cur.kind == ',') { emit(", "); advance(); parse_assign(); }
        }
        expect(')', ")");
        emit(")");
        return 1;
    }
    return 0;
}

/* ---- expressions -------------------------------------------------- */

static void parse_primary(void) {
    switch (cur.kind) {
    case TK_INT: emit("%ld", cur.ival); advance(); return;
    case TK_FLT: {
        char _fb[48]; snprintf(_fb, sizeof(_fb), "%.9g", cur.fval);
        int _fd = 0; for (char *_p = _fb; *_p; _p++) if (*_p == '.' || *_p == 'e' || *_p == 'E') { _fd = 1; break; }
        emit(_fd ? "%sf" : "%s.0f", _fb); advance(); return;
    }
    case '(':
        emit("("); advance();
        parse_assign();
        if (cur.kind != ')') die("line %d: expected ')'", cur.line);
        emit(")"); advance();
        return;
    case TK_ID:
        if (emit_swz_prim())      return;
        if (emit_primitive_expr()) return;
        if (emit_func_prim())     return;
        emit("%s", cur.str); advance();
        return;
    default:
        die("line %d:%d: unexpected token in expression ('%s', kind=%d)",
            cur.line, cur.col, cur.str, cur.kind);
    }
}

static void parse_postfix(void) {
    parse_primary();
    for (;;) {
        if (cur.kind == '[') {
            emit("["); advance();
            parse_assign();
            if (cur.kind != ']') die("line %d: expected ']'", cur.line);
            emit("]"); advance();
        } else if (cur.kind == '(') {
            /* Regular function call. Primitives handled in parse_primary. */
            emit("("); advance();
            if (cur.kind != ')') {
                parse_assign();
                while (cur.kind == ',') { emit(", "); advance(); parse_assign(); }
            }
            if (cur.kind != ')') die("line %d: expected ')'", cur.line);
            emit(")"); advance();
        } else if (cur.kind == '.') {
            emit("."); advance();
            if (cur.kind != TK_ID) die("line %d: expected field name", cur.line);
            emit("%s", cur.str); advance();
        } else if (cur.kind == TK_INC) {
            emit("++"); advance();
        } else if (cur.kind == TK_DEC) {
            emit("--"); advance();
        } else {
            break;
        }
    }
}

static void parse_unary(void) {
    switch (cur.kind) {
    case '-': case '+': case '!': case '~':
    case '*': case '&': {
        char c = (char)cur.kind;
        emit("%c", c); advance();
        parse_unary();
        return;
    }
    case TK_INC: emit("++"); advance(); parse_unary(); return;
    case TK_DEC: emit("--"); advance(); parse_unary(); return;
    default:
        parse_postfix();
        return;
    }
}

/* precedence table: higher binds tighter */
static int bin_prec(int tk) {
    switch (tk) {
    case '*': case '/': case '%':        return 12;
    case '+': case '-':                  return 11;
    case TK_SHL: case TK_SHR:            return 10;
    case '<': case '>': case TK_LE: case TK_GE: return 9;
    case TK_EQ: case TK_NE:              return 8;
    case '&':                            return 7;
    case '^':                            return 6;
    case '|':                            return 5;
    case TK_LAND:                        return 4;
    case TK_LOR:                         return 3;
    default: return -1;
    }
}

static void emit_binop(int tk) {
    switch (tk) {
    case TK_SHL: emit(" << "); break;
    case TK_SHR: emit(" >> "); break;
    case TK_LE:  emit(" <= "); break;
    case TK_GE:  emit(" >= "); break;
    case TK_EQ:  emit(" == "); break;
    case TK_NE:  emit(" != "); break;
    case TK_LAND:emit(" && "); break;
    case TK_LOR: emit(" || "); break;
    default: emit(" %c ", tk); break;
    }
}

static void parse_binop(int min_prec) {
    parse_unary();
    for (;;) {
        int p = bin_prec(cur.kind);
        if (p < min_prec) return;
        int op = cur.kind;
        advance();
        emit_binop(op);
        parse_binop(p + 1);
    }
}

static void parse_ternary(void) {
    parse_binop(0);
    if (cur.kind == '?') {
        emit(" ? "); advance();
        parse_assign();
        if (cur.kind != ':') die("line %d: expected ':' in ternary", cur.line);
        emit(" : "); advance();
        parse_assign();
    }
}

static int is_assign_op(int tk) {
    return tk == '=' || tk == TK_PLUSEQ || tk == TK_MINUSEQ ||
           tk == TK_MULEQ || tk == TK_DIVEQ || tk == TK_MODEQ ||
           tk == TK_ANDEQ || tk == TK_OREQ  || tk == TK_XOREQ ||
           tk == TK_SHLEQ || tk == TK_SHREQ;
}

static void emit_assign_op(int tk) {
    switch (tk) {
    case '=':         emit(" = ");   break;
    case TK_PLUSEQ:   emit(" += ");  break;
    case TK_MINUSEQ:  emit(" -= ");  break;
    case TK_MULEQ:    emit(" *= ");  break;
    case TK_DIVEQ:    emit(" /= ");  break;
    case TK_MODEQ:    emit(" %%= "); break;
    case TK_ANDEQ:    emit(" &= ");  break;
    case TK_OREQ:     emit(" |= ");  break;
    case TK_XOREQ:    emit(" ^= ");  break;
    case TK_SHLEQ:    emit(" <<= "); break;
    case TK_SHREQ:    emit(" >>= "); break;
    }
}

static void parse_assign(void) {
    parse_ternary();
    if (is_assign_op(cur.kind)) {
        int op = cur.kind; advance();
        emit_assign_op(op);
        parse_assign();
    }
}

void parse_expr_into(char *dst, int max) {
    int save = out_len;
    parse_assign();
    int len = out_len - save;
    if (len >= max) die("captured expression too long (%d bytes)", len);
    memcpy(dst, out_buf + save, len);
    dst[len] = 0;
    out_len = save;
}

/* ---- declarations ------------------------------------------------- */

static int accept_dtype_kw(int *out) {
    int dt = tk_to_dtype(cur.kind);
    if (dt == DT_NONE) return 0;
    *out = dt;
    advance();
    return 1;
}

/* Parse `tile<DTYPE, D0, D1[, LAYOUT<N>]>` into sym fields */
static void parse_tile_type_params(Sym *s) {
    expect(TK_TILE, "'tile'");
    if (cur.kind != '<') die("line %d: expected '<' after 'tile'", cur.line);
    advance();
    int dt; if (!accept_dtype_kw(&dt)) die("line %d: expected dtype in tile<>", cur.line);
    s->dtype = dt;
    expect(',', ",");
    if (cur.kind != TK_INT) die("line %d: expected shape dim", cur.line);
    s->shape[0] = (int)cur.ival; advance();
    expect(',', ",");
    if (cur.kind != TK_INT) die("line %d: expected shape dim", cur.line);
    s->shape[1] = (int)cur.ival; advance();
    s->rank = 2;
    if (cur.kind == ',') {
        advance();
        /* layout: either a bare identifier or ident<N> */
        if (cur.kind != TK_ID) die("line %d: expected layout name", cur.line);
        char name[32]; snprintf(name, sizeof(name), "%s", cur.str); advance();
        if (cur.kind == '<') {
            advance();
            if (cur.kind != TK_INT) die("line %d: expected layout arg int", cur.line);
            snprintf(s->layout, sizeof(s->layout), "%s<%ld>", name, cur.ival);
            advance();
            if (!consume_gt()) die("line %d: expected '>' in layout", cur.line);
        } else {
            snprintf(s->layout, sizeof(s->layout), "%s", name);
        }
    }
    if (!consume_gt()) die("line %d: expected '>' to close tile<>", cur.line);
}

static int tile_bytes(const Sym *s) {
    int n = s->shape[0] * s->shape[1];
    int k = s->array_len > 0 ? s->array_len : 1;
    return n * k * dtype_size(s->dtype);
}

/* shared NAME[N]; — declare a raw shared memory pool for 'at' tiles */
static void parse_smem_pool(void) {
    advance(); /* eat 'shared' */
    if (cur.kind != TK_ID) die("line %d: expected pool name after 'shared'", cur.line);
    snprintf(smem_pool_name, sizeof(smem_pool_name), "%s", cur.str); advance();
    expect('[', "[");
    if (cur.kind != TK_INT) die("line %d: expected pool size", cur.line);
    smem_pool_size = (int)cur.ival; advance();
    expect(']', "]");
    expect(';', ";");
    shared_bytes_used += smem_pool_size;
    if (shared_bytes_used > BE->shared_bytes_limit)
        die("smem pool %d bytes exceeds limit %d", smem_pool_size, BE->shared_bytes_limit);
    bt_stats.smem_bytes = smem_pool_size;
    bt_stats.smem_dynamic = (smem_pool_size > 48 * 1024);
    out_indent();
    BE->smem_pool_decl(smem_pool_name, smem_pool_size);
}

/* shared tile<...> name[K];  | reg tile<...> name = 0; */
static void parse_tile_decl(int memspace) {
    advance();  /* eat 'shared' or 'reg' */
    Sym tmp; memset(&tmp, 0, sizeof(tmp));
    parse_tile_type_params(&tmp);
    if (cur.kind != TK_ID) die("line %d: expected tile name", cur.line);
    char name[64]; snprintf(name, 64, "%s", cur.str); advance();
    int arr = 0;
    if (cur.kind == '[') {
        advance();
        if (cur.kind != TK_INT) die("line %d: expected array size", cur.line);
        arr = (int)cur.ival; advance();
        if (cur.kind != ']') die("line %d: expected ']'", cur.line);
        advance();
    }

    Sym *s = sym_add(name);
    s->kind = SYM_TILE;
    s->dtype = tmp.dtype;
    s->memspace = memspace;
    s->rank = 2;
    s->shape[0] = tmp.shape[0]; s->shape[1] = tmp.shape[1];
    s->array_len = arr;
    snprintf(s->layout, sizeof(s->layout), "%s", tmp.layout);
    s->smem_offset  = -1;
    s->swizzle_bits = 0;

    /* optional 'at <offset>' — place tile in smem pool */
    if (cur.kind == TK_ID && !strcmp(cur.str, "at")) {
        advance();
        if (cur.kind == TK_INT) {
            s->smem_offset = (int)cur.ival;
            advance();
        } else {
            /* dynamic expression: capture into smem_off_expr, skip bounds check */
            s->smem_offset = -2;
            parse_expr_into(s->smem_off_expr, sizeof(s->smem_off_expr));
        }
    }
    /* optional 'swizzle=<bits>' */
    if (cur.kind == TK_ID && !strcmp(cur.str, "swizzle")) {
        advance();
        if (cur.kind != '=') die("line %d: expected '=' after 'swizzle'", cur.line);
        advance();
        if (cur.kind != TK_INT) die("line %d: expected integer after 'swizzle='", cur.line);
        s->swizzle_bits = (int)cur.ival; advance();
    }

    /* optional init */
    int has_init = 0;
    char init_expr[256]; init_expr[0] = 0;
    if (cur.kind == '=') {
        advance();
        parse_expr_into(init_expr, sizeof(init_expr));
        has_init = 1;
    }
    expect(';', ";");

    /* emit */
    if (memspace == MS_SHARED) {
        if (s->smem_offset >= 0) {
            if (!smem_pool_name[0])
                die("tile '%s': 'at' requires a prior 'shared NAME[N]' pool declaration", name);
            int end = s->smem_offset + tile_bytes(s);
            if (end > smem_pool_size)
                die("tile '%s' at offset %d overflows pool (%d bytes, tile needs %d)",
                    name, s->smem_offset, smem_pool_size, tile_bytes(s));
        } else if (s->smem_offset == -2) {
            if (!smem_pool_name[0])
                die("tile '%s': 'at' requires a prior 'shared NAME[N]' pool declaration", name);
            /* dynamic offset: bounds check skipped, user is responsible */
        } else {
            shared_bytes_used += tile_bytes(s);
            if (shared_bytes_used > BE->shared_bytes_limit)
                die("shared memory overflow: %d > %d bytes (tile `%s`)",
                    shared_bytes_used, BE->shared_bytes_limit, name);
        }
        if (has_init) die("shared tile '%s' cannot be initialised", name);
        BE->tile_shared_decl(s);
    } else if (memspace == MS_REG) {
        BE->tile_reg_decl(s, has_init, init_expr);
        bt_stats.reg_tile_bytes += s->shape[0] * s->shape[1] * dtype_size(s->dtype);
        /* reg-pressure heuristic: warn when estimated live registers exceed
         * hardware limits.  Does not block compilation (user may spill). */
        {
            int M = s->shape[0], N = s->shape[1];
            int est = 0, thresh = 0;
            const char *unit = "";
            if (!strcmp(BE->id, "ptx")) {
                est = (M / 16) * (N / 16) * 2 * 4;
                thresh = 255; unit = "PTX virtual regs";
            } else if (!strcmp(BE->id, "msl")) {
                est = (M / 8) * (N / 8) * 8;
                thresh = 128; unit = "MSL registers";
            } else if (!strcmp(BE->id, "hip")) {
                est = (M / 32) * (N / 32) * 16; thresh = 128; unit = "VGPRs";
            }
            /* arm/x86: dtype-aware warnings emitted by tile_reg_decl instead */
            if (thresh > 0 && est > thresh)
                fprintf(stderr, "btile: warning: reg tile '%s' [%d×%d] "
                        "~%d %s (limit %d) — spill likely\n",
                        name, M, N, est, unit, thresh);
        }
    } else {
        die("only 'shared' and 'reg' tile memspaces supported");
    }
}

/* Scalar variable declaration: [const] DTYPE [*] name [= expr], ... ; */
static void parse_var_decl(void) {
    int is_const = 0;
    if (accept(TK_CONST)) is_const = 1;
    int dt; if (!accept_dtype_kw(&dt)) die("line %d: expected dtype", cur.line);

    out_indent();
    if (is_const) emit("const ");
    emit("%s ", BE->scalar_type(dt));

    for (int first = 1;; first = 0) {
        if (!first) emit(", ");
        int is_ptr = 0;
        while (accept('*')) { emit("*"); is_ptr = 1; }
        if (cur.kind != TK_ID) die("line %d: expected identifier in decl", cur.line);
        char name[64]; snprintf(name, 64, "%s", cur.str);
        emit("%s", name); advance();
        Sym *s = sym_add(name);
        s->kind = SYM_VAR; s->dtype = dt; s->is_ptr = is_ptr;
        if (cur.kind == '[') {
            emit("["); advance();
            parse_assign();
            if (cur.kind != ']') die("line %d: expected ']'", cur.line);
            emit("]"); advance();
        }
        if (accept('=')) { emit(" = "); parse_assign(); }
        if (!accept(',')) break;
    }
    expect(';', ";");
    emit(";\n");
}

/* ---- statements --------------------------------------------------- */

static int looks_like_type_start(void) {
    if (cur.kind == TK_CONST) return 1;
    if (tk_to_dtype(cur.kind) != DT_NONE) return 1;
    return 0;
}

static void parse_if(void) {
    advance();
    out_indent(); emit("if (");
    expect('(', "(");
    parse_assign();
    expect(')', ")");
    emit(") ");
    parse_stmt();
    if (cur.kind == TK_ELSE) {
        advance();
        out_indent(); emit("else ");
        parse_stmt();
    }
}

static void parse_for(void) {
    advance();
    out_indent(); emit("for (");
    expect('(', "(");
    if (cur.kind == ';') {
        emit(";"); advance();
    } else if (looks_like_type_start()) {
        int saved_indent = indent_lvl; indent_lvl = 0;
        int save = out_len;
        parse_var_decl();
        if (out_len > save && out_buf[out_len-1] == '\n') out_len--;
        indent_lvl = saved_indent;
    } else {
        parse_assign();
        expect(';', ";"); emit(";");
    }
    emit(" ");
    if (cur.kind != ';') parse_assign();
    expect(';', ";"); emit("; ");
    if (cur.kind != ')') parse_assign();
    expect(')', ")"); emit(") ");
    parse_stmt();
}

static void parse_while(void) {
    advance();
    out_indent(); emit("while (");
    expect('(', "(");
    parse_assign();
    expect(')', ")");
    emit(") ");
    parse_stmt();
}

static void parse_return(void) {
    advance();
    out_indent(); emit("return");
    if (cur.kind != ';') { emit(" "); parse_assign(); }
    expect(';', ";");
    emit(";\n");
}

static void parse_stmt(void) {
    switch (cur.kind) {
    case '{': parse_block(); return;
    case TK_IF: parse_if(); return;
    case TK_FOR: parse_for(); return;
    case TK_WHILE: parse_while(); return;
    case TK_RETURN: parse_return(); return;
    case TK_BREAK: advance(); expect(';', ";"); out_indent(); emit("break;\n"); return;
    case TK_CONTINUE: advance(); expect(';', ";"); out_indent(); emit("continue;\n"); return;
    case TK_SHARED:
        if (peek_kind() == TK_TILE) parse_tile_decl(MS_SHARED);
        else                        parse_smem_pool();
        return;
    case TK_REG:    parse_tile_decl(MS_REG);    return;
    case ';': advance(); return;
    default: break;
    }
    if (looks_like_type_start()) { parse_var_decl(); return; }
    if (emit_primitive_stmt()) return;

    /* expression statement */
    out_indent();
    parse_assign();
    expect(';', ";");
    emit(";\n");
}

static void parse_block(void) {
    expect('{', "'{'");
    out_indent(); emit("{\n");
    indent_lvl++; scope_enter();
    while (cur.kind != '}' && cur.kind != TK_EOF) {
        if (cur.kind != TK_EOF)
            emit("#line %d \"%s\"\n", cur.line, src_file);
        parse_stmt();
    }
    if (cur.kind != '}') die("line %d: expected '}'", cur.line);
    advance();
    scope_leave(); indent_lvl--;
    out_indent(); emit("}\n");
}

/* ---- inline helper function --------------------------------------- */

static void parse_func(void) {
    advance();  /* __inline */
    int ret_dt = DT_VOID;
    int has_ret = 0;
    if (cur.kind == TK_VOID) { advance(); }
    else if (accept_dtype_kw(&ret_dt)) { has_ret = 1; }
    else die("line %d: __inline: expected return type", cur.line);

    if (cur.kind != TK_ID) die("line %d: __inline: expected function name", cur.line);
    char fname[64]; snprintf(fname, 64, "%s", cur.str); advance();

    emit("inline %s %s(",
         has_ret ? BE->scalar_type(ret_dt) : "void", fname);

    expect('(', "(");
    scope_enter();
    int first = 1;
    while (cur.kind != ')' && cur.kind != TK_EOF) {
        if (!first) emit(", ");
        first = 0;
        int dt; int is_ptr = 0;
        if (!accept_dtype_kw(&dt)) die("line %d: __inline param: expected dtype", cur.line);
        while (accept('*')) is_ptr = 1;
        if (cur.kind != TK_ID) die("line %d: __inline param: expected name", cur.line);
        char pname[64]; snprintf(pname, 64, "%s", cur.str); advance();
        if (is_ptr) emit("thread %s *%s", BE->scalar_type(dt), pname);
        else        emit("%s %s",          BE->scalar_type(dt), pname);
        Sym *s = sym_add(pname); s->kind = SYM_VAR; s->dtype = dt; s->is_ptr = is_ptr;
        if (!accept(',')) break;
    }
    expect(')', ")");
    emit(")\n");
    parse_block();
    scope_leave();
    emit("\n");
}

/* ---- kernel -------------------------------------------------------- */

static void dump_stats(void);

static void parse_kernel(void) {
    expect(TK_KERNEL, "'__kernel'");
    expect(TK_VOID,   "'void'");
    if (cur.kind != TK_ID) die("line %d: expected kernel name", cur.line);
    char fname[64]; snprintf(fname, 64, "%s", cur.str); advance();
    snprintf(bt_stats.kernel, sizeof(bt_stats.kernel), "%s", fname);
    expect('(', "(");

    sym_reset_kernel();
    scope_enter();

    ParamInfo params[32]; int npar = 0;
    while (cur.kind != ')') {
        if (npar >= 32) die("too many kernel params");
        ParamInfo *p = &params[npar];
        p->memspace = MS_LOCAL;
        if (accept(TK_GLOBAL)) p->memspace = MS_GLOBAL;
        if (!accept_dtype_kw(&p->dtype)) die("line %d: expected dtype in param", cur.line);
        p->is_ptr = 0;
        while (accept('*')) p->is_ptr = 1;
        if (cur.kind != TK_ID) die("line %d: expected param name", cur.line);
        snprintf(p->name, 64, "%s", cur.str); advance();
        p->buffer_idx = npar;

        Sym *s = sym_add(p->name);
        s->kind = SYM_PARAM; s->dtype = p->dtype;
        s->memspace = p->memspace; s->is_ptr = p->is_ptr;
        npar++;
        if (!accept(',')) break;
    }
    expect(')', ")");

    BE->kernel_sig(fname, params, npar);

    if (cur.kind != '{') die("line %d: expected '{' for kernel body", cur.line);
    advance();
    indent_lvl++;
    while (cur.kind != '}' && cur.kind != TK_EOF) {
        if (cur.kind != TK_EOF)
            emit("#line %d \"%s\"\n", cur.line, src_file);
        parse_stmt();
    }
    if (cur.kind != '}') die("line %d: expected '}' to close kernel body", cur.line);
    advance();
    indent_lvl--;
    BE->kernel_epilogue();
    scope_leave();
    emit("\n");
    dump_stats();
    /* reset per-kernel counters for next kernel in same unit */
    BtileStats zero = {0}; bt_stats = zero;
}

static void dump_stats(void) {
    if (!bt_stats.kernel[0]) return;
    fprintf(stderr, "btile [%s] kernel '%s': smem=%d%s",
            BE->id, bt_stats.kernel, bt_stats.smem_bytes,
            bt_stats.smem_dynamic ? "(dyn)" : "");
    if (bt_stats.reg_tile_bytes)
        fprintf(stderr, " reg=%dB/thr", bt_stats.reg_tile_bytes);
    if (bt_stats.mma_count) {
        int mn_a = bt_stats.mma_count * bt_stats.mma_nR * bt_stats.mma_nK;
        int mn_b = bt_stats.mma_count * bt_stats.mma_nR * bt_stats.mma_nK * bt_stats.mma_nC;
        fprintf(stderr, " mma=%d(R%d,K%d,C%d) ldA=%d%s ldB=%d%s",
                bt_stats.mma_count, bt_stats.mma_nR, bt_stats.mma_nK, bt_stats.mma_nC,
                bt_stats.ldmat_a, bt_stats.ldmat_a == mn_a ? " OK" : "!",
                bt_stats.ldmat_b, bt_stats.ldmat_b == mn_b ? " OK" : "!");
    }
    if (bt_stats.async_copy_count)
        fprintf(stderr, " async_copy=%dx(%dB)",
                bt_stats.async_copy_count,
                bt_stats.async_copy_count ? bt_stats.async_copy_bytes / bt_stats.async_copy_count : 0);
    fprintf(stderr, "\n");
}

static void parse_unit(void) {
    BE->preamble();
    while (cur.kind != TK_EOF) {
        if (cur.kind == TK_KERNEL) { parse_kernel(); continue; }
        if (cur.kind == TK_INLINE) { parse_func();  continue; }
        die("line %d: top-level: expected '__kernel' or '__inline', got '%s'", cur.line, cur.str);
    }
}

/* =============================================================== *
 *  § 6  Driver
 * =============================================================== */

static const Backend *backends[] = {
    &backend_msl,
    &backend_ptx,
    &backend_x86,
    &backend_arm,
    &backend_hip,
    NULL
};

static const Backend *pick_backend(const char *id) {
    for (int i = 0; backends[i]; i++)
        if (!strcmp(backends[i]->id, id)) return backends[i];
    return NULL;
}

int main(int argc, char **argv) {
    const char *in_path = NULL;
    const char *out_path = NULL;
    const char *be_id = "msl";
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-o") && i + 1 < argc) { out_path = argv[++i]; }
        else if (!strcmp(argv[i], "-b") && i + 1 < argc) { be_id = argv[++i]; }
        else if (argv[i][0] == '-')
            die("unknown flag: %s", argv[i]);
        else in_path = argv[i];
    }
    if (!in_path) die("usage: btile [-b msl] <input.btile> [-o output.metal]");

    BE = pick_backend(be_id);
    if (!BE) die("unknown backend: %s", be_id);

    src_file = in_path;
    out_init();
    lex_init(slurp(in_path));
    advance();
    parse_unit();

    FILE *out = out_path ? fopen(out_path, "wb") : stdout;
    if (!out) die("cannot open output '%s'", out_path);
    fwrite(out_buf, 1, out_len, out);
    if (out != stdout) fclose(out);
    return 0;
}
