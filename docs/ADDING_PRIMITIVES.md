# 加一个原语

原语分两类：

- **expression 原语**：`x = block_x()` 这种，返回一个值，出现在表达式里
- **statement 原语**：`mma(acc, A, B);` 这种，独立语句，无返回值

两类加法完全不同。

---

## expression 原语（最简：纯字符串替换）

打开 `backend_msl.c`，往 `msl_expr_prims[]` 表里加一行：

```c
static const ExprPrim msl_expr_prims[] = {
    { "block_x",    "(int)_btile_tgid.x" },
    ...
    { "my_builtin", "(int)some_msl_var * 2" },   /* 新增 */
    { NULL, NULL }
};
```

用户写 `i32 x = my_builtin();`，parser 原地把 `my_builtin()` 换成表里那个字符串。

适用：**返回单值的内置变量或纯算数常量**。不接受参数。

> 如果只是想调目标语言已有的函数（`max(a, b)`、`sqrt(x)`），**什么都不用做**——parser 无匹配时按普通函数调用透传，MSL 编译器负责解析。只在需要「在 btile 源里写一个名字、在目标源里变成另一种写法」时才加表。

---

## statement 原语（要真逻辑）

### 步骤

**1. 在后端文件里写 emitter**（位置：`backend_msl.c`）：

```c
static void msl_emit_my_op(void) {
    /* cur 指向原语名。按原语形状 parse 参数。 */
    advance();                      /* 吃掉 "my_op" */
    expect('(', "(");

    /* 参数有两种：
       - tile 名：parse 成 ident 字符串
       - 通用表达式：parse_expr_into() 把 emit 结果捕获进 buffer */
    if (cur.kind != TK_ID) die("line %d: my_op: expected tile name", cur.line);
    char tname[64]; snprintf(tname, 64, "%s", cur.str); advance();
    expect(',', ",");
    char expr[512]; parse_expr_into(expr, sizeof(expr));
    expect(')', ")"); expect(';', ";");

    /* 查符号 + 校验类型/形状/memspace */
    Sym *s = sym_lookup(tname);
    if (!s || s->kind != SYM_TILE || s->memspace != MS_REG)
        die("my_op: '%s' is not a reg tile", tname);

    /* 发射目标代码 */
    int nR = s->shape[0] / 8, nC = s->shape[1] / 8;
    out_indent(); emit("for (int __mi = 0; __mi < %d; __mi++)"
                      " for (int __ni = 0; __ni < %d; __ni++)\n", nR, nC);
    out_indent(); emit("    /* use %s[__mi][__ni] and (%s) */\n", tname, expr);
}
```

**2. 在同文件的 `msl_stmt_prims[]` 表里加一行**：

```c
static const StmtPrim msl_stmt_prims[] = {
    { "mma",     msl_emit_mma     },
    ...
    { "my_op",   msl_emit_my_op   },   /* 新增 */
    { NULL, NULL }
};
```

**3. `make`**。parser 自动分派，用户在 `.btile` 里直接 `my_op(...)`。

### 前端暴露给后端的 API

只有这些（全在 `btile.h` 里），别多想。

| API | 用途 |
|---|---|
| `advance()`, `cur` | 吃当前 token / 读 |
| `expect(k, "...")`, `accept(k)`, `peek_kind()` | 语法断言 / 可选匹配 / 前瞻 |
| `consume_gt()` | 把 `>>` 拆成两个 `>`（tile<...> 嵌套闭合） |
| `parse_expr_into(dst, max)` | parse 一个表达式，把它发射的文本吞进 `dst` |
| `sym_lookup(name)` | 按名查符号；NULL = 未定义 |
| `emit(fmt, ...)`, `out_indent()`, `indent_lvl` | 发射文本到输出缓冲 |
| `die(fmt, ...)` | 带行号的终止错误 |
| `find_simd_mat(dt,r,c)`, `find_mma_rule(...)` | 查当前后端的 simd/mma 表 |
| `dtype_name(dt)`, `dtype_size(dt)` | 诊断/大小计算 |

---

## 需要按 dtype 特化？加表，别用 switch

例：给 `exp_tile` 加一张数学函数表。

```c
typedef struct { int dtype; const char *msl_fn; } MathFn;
static const MathFn msl_exp_rules[] = {
    { DT_F32, "fast::exp" },
    { DT_F16, "half::exp" },
    { 0, NULL }
};
```

emitter 线性查：

```c
const char *fn = NULL;
for (const MathFn *m = msl_exp_rules; m->msl_fn; m++)
    if (m->dtype == s->dtype) { fn = m->msl_fn; break; }
if (!fn) die("exp_tile: no rule for %s", dtype_name(s->dtype));
```

新 dtype = 加一行数据，无需改 emitter 代码。参照现有 `msl_simd_mats[]` / `msl_mma_rules[]`。

---

## 为什么不用 switch？

switch 每加一条 dtype 就改一块 C 代码；表驱动只改数据。Bellard 立场：**数据表 = 架构**，C 代码 = 数据驱动分派器。TCC 的 op→机器码表、QEMU TCG 的 IR→host 指令表都是这个形态。

---

## 参考实现

所有现存 statement 原语都在 `backend_msl.c`，挨个看：

- `msl_emit_mma` — 最复杂，三重 fragment 循环 + 查 MmaRule 表
- `msl_emit_store` / `msl_emit_load` — 纯 fragment 循环 + 地址算术
- `msl_emit_barrier` / `msl_emit_fence` — 最简：`expect(`)`);` + 一行 emit
