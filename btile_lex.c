/* btile_lex.c — output buffer, error handling, and lexer.
 *
 * Provides: die(), emit(), out_indent(), out_init(), lex_init(),
 *           advance(), peek_kind(), accept(), expect(), consume_gt().
 * All are declared in btile.h and called from btile.c / btile_emit.c.
 */

#include "btile.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <stdarg.h>

/* =============================================================== *
 *  § 0  Utilities — error + output buffer
 * =============================================================== */

void die(const char *fmt, ...) {
    va_list ap; va_start(ap, fmt);
    fputs("btile: error: ", stderr);
    vfprintf(stderr, fmt, ap);
    fputc('\n', stderr);
    va_end(ap);
    exit(1);
}

char *out_buf = NULL;
int   out_len = 0;
int  indent_lvl = 0;
static int out_cap = 0;

static void out_grow(int need) {
    if (out_len + need <= out_cap) return;
    int newcap = out_cap ? out_cap * 2 : 65536;
    while (newcap < out_len + need) newcap *= 2;
    char *nb = realloc(out_buf, newcap);
    if (!nb) die("oom");
    out_buf = nb; out_cap = newcap;
}

void out_init(void) {
    out_buf = malloc(65536);
    if (!out_buf) die("oom");
    out_cap = 65536; out_len = 0;
}

void out_indent(void) {
    int spaces = indent_lvl * 4;
    out_grow(spaces + 1);
    for (int i = 0; i < spaces; i++)
        out_buf[out_len++] = ' ';
}

void emit(const char *fmt, ...) {
    for (;;) {
        va_list ap; va_start(ap, fmt);
        int n = vsnprintf(out_buf + out_len, out_cap - out_len, fmt, ap);
        va_end(ap);
        if (n < 0) die("vsnprintf error");
        if (out_len + n < out_cap) { out_len += n; return; }
        out_grow(n + 1);
    }
}

/* =============================================================== *
 *  § 1  Lexer
 * =============================================================== */

typedef struct { const char *s; int tk; } Kw;
static const Kw keywords[] = {
    { "__kernel", TK_KERNEL }, { "__inline", TK_INLINE },
    { "shared", TK_SHARED }, { "reg", TK_REG },
    { "global",   TK_GLOBAL }, { "tile",   TK_TILE   },
    { "if", TK_IF }, { "else", TK_ELSE }, { "for", TK_FOR }, { "while", TK_WHILE },
    { "do", TK_DO }, { "return", TK_RETURN }, { "break", TK_BREAK }, { "continue", TK_CONTINUE },
    { "void", TK_VOID }, { "const", TK_CONST },
    { "i8",  TK_I8  }, { "i16", TK_I16 }, { "i32", TK_I32 }, { "i64", TK_I64 },
    { "u8",  TK_U8  }, { "u16", TK_U16 }, { "u32", TK_U32 }, { "u64", TK_U64 },
    { "f16", TK_F16 }, { "bf16", TK_BF16 }, { "f32", TK_F32 }, { "f64", TK_F64 },
    { "int", TK_I32 }, { "char", TK_I8 }, { "uint", TK_U32 },
    { 0, 0 }
};

static const char *src;
static int  src_line = 1, src_col = 1;
Token  cur;
static Token peek_tok;
static int   have_peek = 0;

void lex_init(const char *text) {
    src = text;
    src_line = 1; src_col = 1;
    have_peek = 0;
}

static int sgetc(void) {
    int c = (unsigned char)*src;
    if (!c) return 0;
    src++;
    if (c == '\n') { src_line++; src_col = 1; } else src_col++;
    return c;
}

static void skip_ws(void) {
    for (;;) {
        while (*src && isspace((unsigned char)*src)) sgetc();
        if (src[0] == '/' && src[1] == '/') {
            while (*src && *src != '\n') sgetc();
        } else if (src[0] == '/' && src[1] == '*') {
            sgetc(); sgetc();
            while (*src && !(src[0] == '*' && src[1] == '/')) sgetc();
            if (*src) { sgetc(); sgetc(); }
        } else break;
    }
}

static int kw_of(const char *s) {
    for (int i = 0; keywords[i].s; i++)
        if (!strcmp(keywords[i].s, s)) return keywords[i].tk;
    return TK_ID;
}

static void lex_one(Token *t) {
    skip_ws();
    t->line = src_line; t->col = src_col;
    int c = (unsigned char)*src;
    if (!c) { t->kind = TK_EOF; t->str[0] = 0; return; }

    /* identifier / keyword */
    if (isalpha(c) || c == '_') {
        int n = 0;
        while (isalnum((unsigned char)*src) || *src == '_') {
            if (n < 127) t->str[n++] = *src;
            sgetc();
        }
        t->str[n] = 0;
        t->kind = kw_of(t->str);
        return;
    }
    /* number */
    if (isdigit(c)) {
        long v = 0; int is_hex = 0;
        if (src[0] == '0' && (src[1] == 'x' || src[1] == 'X')) {
            sgetc(); sgetc(); is_hex = 1;
            while (isxdigit((unsigned char)*src)) {
                int d = *src;
                d = (d <= '9') ? d - '0' : (tolower(d) - 'a' + 10);
                v = v * 16 + d;
                sgetc();
            }
        } else {
            while (isdigit((unsigned char)*src)) { v = v * 10 + (*src - '0'); sgetc(); }
        }
        if (!is_hex && *src == '.') {
            double f = v, scale = 0.1; sgetc();
            while (isdigit((unsigned char)*src)) { f += (*src - '0') * scale; scale *= 0.1; sgetc(); }
            if (*src == 'e' || *src == 'E') {
                sgetc(); int esign = 1, exp = 0;
                if (*src == '+') sgetc(); else if (*src == '-') { esign = -1; sgetc(); }
                while (isdigit((unsigned char)*src)) { exp = exp * 10 + (*src - '0'); sgetc(); }
                double base = 1.0; for (int i = 0; i < exp; i++) base *= 10.0;
                f = esign > 0 ? f * base : f / base;
            }
            if (*src == 'f' || *src == 'F') sgetc();
            t->kind = TK_FLT; t->fval = f; return;
        }
        if (!is_hex && (*src == 'e' || *src == 'E')) {
            double f = v; sgetc(); int esign = 1, exp = 0;
            if (*src == '+') sgetc(); else if (*src == '-') { esign = -1; sgetc(); }
            while (isdigit((unsigned char)*src)) { exp = exp * 10 + (*src - '0'); sgetc(); }
            double base = 1.0; for (int i = 0; i < exp; i++) base *= 10.0;
            f = esign > 0 ? f * base : f / base;
            if (*src == 'f' || *src == 'F') sgetc();
            t->kind = TK_FLT; t->fval = f; return;
        }
        if (*src == 'f' || *src == 'F') { sgetc(); t->kind = TK_FLT; t->fval = (double)v; return; }
        t->kind = TK_INT; t->ival = v;
        return;
    }
    /* string */
    if (c == '"') {
        sgetc(); int n = 0;
        while (*src && *src != '"') {
            if (n < 127) t->str[n++] = *src;
            sgetc();
        }
        if (*src == '"') sgetc();
        t->str[n] = 0; t->kind = TK_STR; return;
    }

    /* punctuation */
#define THREE(a,b,d,tk) if (src[0]==a && src[1]==b && src[2]==d) { sgetc();sgetc();sgetc(); t->kind=tk; return; }
#define TWO(a,b,tk)     if (src[0]==a && src[1]==b)              { sgetc();sgetc();         t->kind=tk; return; }
    THREE('<','<','=', TK_SHLEQ)
    THREE('>','>','=', TK_SHREQ)
    TWO('<','=', TK_LE)    TWO('>','=', TK_GE)
    TWO('=','=', TK_EQ)    TWO('!','=', TK_NE)
    TWO('&','&', TK_LAND)  TWO('|','|', TK_LOR)
    TWO('<','<', TK_SHL)   TWO('>','>', TK_SHR)
    TWO('+','+', TK_INC)   TWO('-','-', TK_DEC)
    TWO('+','=', TK_PLUSEQ)  TWO('-','=', TK_MINUSEQ)
    TWO('*','=', TK_MULEQ)   TWO('/','=', TK_DIVEQ)  TWO('%','=', TK_MODEQ)
    TWO('&','=', TK_ANDEQ)   TWO('|','=', TK_OREQ)   TWO('^','=', TK_XOREQ)
#undef TWO
#undef THREE
    t->kind = c; t->str[0] = (char)c; t->str[1] = 0; sgetc();
}

void advance(void) {
    if (have_peek) { cur = peek_tok; have_peek = 0; return; }
    lex_one(&cur);
}

int peek_kind(void) {
    if (!have_peek) { lex_one(&peek_tok); have_peek = 1; }
    return peek_tok.kind;
}

int accept(int k) { if (cur.kind == k) { advance(); return 1; } return 0; }

void expect(int k, const char *what) {
    if (cur.kind != k)
        die("line %d:%d: expected %s, got '%s' (kind=%d)",
            cur.line, cur.col, what, cur.str, cur.kind);
    advance();
}

/* Consume one '>' in template-close context. Splits a TK_SHR in place. */
int consume_gt(void) {
    if (cur.kind == '>') { advance(); return 1; }
    if (cur.kind == TK_SHR) {
        cur.kind = '>';
        cur.str[0] = '>'; cur.str[1] = 0;
        return 1;
    }
    return 0;
}
