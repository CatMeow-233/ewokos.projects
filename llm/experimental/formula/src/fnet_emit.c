/*
 * fnet_emit.c - C code generator: one model -> one self-contained header
 * with straight-line code (fnet.h, fnet_emit_c).
 *
 * The generated body performs, statement by statement, exactly the
 * operations of fnet_eval (fnet.h section 2): every product of the separate
 * mode is its own statement "p = A * x[i];" followed by "s = s + p;", so a
 * compiler that only contracts within an expression (clang's default) can
 * never fuse them; gcc in its GNU modes needs -ffp-contract=off.  Buckets
 * of tables with D > 0 are rows of a static const array indexed by k; the
 * constants of D = 0 tables are written inline.  Constants are printed with
 * 9 significant digits ("%.8e"), which round-trips every float exactly
 * through a correctly rounding compiler; hexadecimal literals are avoided
 * because C++ before C++17 has none.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "fnet.h"
#include "fnet_int.h"

/* Decimal literal of v with suffix f, independent of the locale's decimal
 * point: "%.8e" and then the decimal point is rewritten as '.'. */
static void lit(float v, char *out)
{
    char tmp[64];
    int i, o = 0, dot = 0;

    snprintf(tmp, sizeof tmp, "%.8e", (double)v);
    for (i = 0; tmp[i] && o < 40; i++) {
        char c = tmp[i];

        if ((c >= '0' && c <= '9') || c == '-' || c == '+' || c == 'e')
            out[o++] = c;
        else if (!dot) {
            out[o++] = '.';
            dot = 1;
        }
    }
    out[o++] = 'f';
    out[o] = 0;
}

/* Keywords of C99, C11, C23 and C++11..C++20 (also alternative operator
 * spellings), "main", and the identifiers compilers predefine as macros in
 * GNU dialects: none of them can name a static inline function in both
 * languages under the default compiler settings. */
static const char *const reserved_names[] = {
    "alignas", "alignof", "and", "and_eq", "asm", "auto", "bitand", "bitor", "bool", "break",
    "case", "catch", "char", "char8_t", "char16_t", "char32_t", "class", "co_await", "co_return",
    "co_yield", "compl", "concept", "const", "const_cast", "consteval", "constexpr", "constinit",
    "continue", "decltype", "default", "delete", "do", "double", "dynamic_cast", "else", "enum",
    "explicit", "export", "extern", "false", "float", "for", "friend", "goto", "if", "inline",
    "int", "long", "main", "mutable", "namespace", "new", "noexcept", "not", "not_eq", "nullptr",
    "operator", "or", "or_eq", "private", "protected", "public", "register", "reinterpret_cast",
    "requires", "restrict", "return", "short", "signed", "sizeof", "static", "static_assert",
    "static_cast", "struct", "switch", "template", "this", "thread_local", "throw", "true", "try",
    "typedef", "typeid", "typename", "typeof", "typeof_unqual", "union", "unsigned", "using",
    "virtual", "void", "volatile", "wchar_t", "while", "xor", "xor_eq",
    /* object-like macros that gcc, g++ and clang predefine in their default
     * GNU dialects on common targets (linux=1, unix=1, i386=1, ...): such a
     * NAME would expand to a number in the emitted header */
    "linux", "unix", "i386", "sun", "sparc", "mips", "vax", NULL};

/* NAME rules of fnet.h (fnet_emit_c): an identifier of at most 64
 * characters that is not reserved to the implementation (no leading "__"
 * or "_" + uppercase letter, which also excludes _Bool and the other
 * C11 keywords), not a keyword and not a predefined macro name. */
static int name_ok(const char *s)
{
    size_t i, n;

    if (!s)
        return 0;
    n = strlen(s);
    if (n < 1 || n > 64 || (s[0] == '_' && (s[1] == '_' || (s[1] >= 'A' && s[1] <= 'Z'))))
        return 0;
    for (i = 0; i < n; i++) {
        char c = s[i];
        int alpha = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';

        if (!alpha && !(i > 0 && c >= '0' && c <= '9'))
            return 0;
    }
    for (i = 0; reserved_names[i]; i++)
        if (!strcmp(s, reserved_names[i]))
            return 0;
    return 1;
}

/* mul_add(A, X, s) of fnet.h section 2 as statements; A is a literal or
 * an array element expression, X an x[] element. */
static void mul_add(fnet_sb_ *b, const char *name, int mode, const char *A,
                    int xi, const char *s)
{
    if (mode == FNET_MODE_FMA)
        fnet_sb_printf_(b, "    %s = %s_FMA_(%s, x[%d], %s);\n", s, name, A, xi, s);
    else
        fnet_sb_printf_(b, "    p = %s * x[%d];\n    %s = %s + p;\n", A, xi, s, s);
}

static void body(fnet_sb_ *b, const fnet_model *m, const char *name, int mode,
                 int scalar)
{
    int K = m->n_out, any_gate = 0, any_k = 0, any_b = 0, any_prod = 0;
    int t, d, e, o, j;
    char A[96], L[48];

    for (t = 0; t < m->n_tables; t++) {
        const fnet_table *tb = &m->tables[t];

        any_gate |= tb->depth > 0;
        any_k |= tb->depth > 0;
        any_b |= tb->depth > 1;
        any_prod |= tb->n_support > 0;
        for (d = 0; d < tb->depth; d++)
            any_prod |= tb->gate_nnz[d] > 0;
    }
    fnet_sb_puts_(b, "{\n");
    if (mode != FNET_MODE_FMA && any_prod)
        fnet_sb_puts_(b, "    float p;\n");
    if (any_gate)
        fnet_sb_puts_(b, "    float g;\n");
    if (any_k)
        fnet_sb_puts_(b, "    int k;\n");
    if (any_b)
        fnet_sb_puts_(b, "    int b;\n");
    if (m->n_tables > 0) {
        fnet_sb_puts_(b, "    float t;\n");
        for (o = 0; o < K; o++)
            fnet_sb_printf_(b, "    float a%d;\n", o);
    }
    fnet_sb_puts_(b, "    (void)x;\n");
    for (t = 0; t < m->n_tables; t++) {
        const fnet_table *tb = &m->tables[t];
        const int *gi = tb->gate_idx;
        const float *ga = tb->gate_a;
        int S = tb->n_support, R = K * (1 + S);

        for (d = 0; d < tb->depth; d++) {
            lit(tb->gate_c[d], L);
            fnet_sb_printf_(b, "    g = %s;\n", L);
            for (e = 0; e < tb->gate_nnz[d]; e++) {
                lit(ga[e], A);
                mul_add(b, name, mode, A, gi[e], "g");
            }
            /* The comparison is its own statement: gcc at -O0 / -Og turns
             * "k | ((g > 0.0f) << d)" into a conditional jump, while a
             * plain "b = (g > 0.0f);" becomes a set-on-condition
             * instruction at every level. */
            if (d == 0)
                fnet_sb_puts_(b, "    k = (g > 0.0f);\n");
            else
                fnet_sb_printf_(b, "    b = (g > 0.0f);\n    k = k | (b << %d);\n", d);
            gi += tb->gate_nnz[d];
            ga += tb->gate_nnz[d];
        }
        for (o = 0; o < K; o++) {
            if (tb->depth > 0)
                fnet_sb_printf_(b, "    t = %s_r%d[k * %d + %d];\n", name, t, R, o);
            else {
                lit(tb->bias[o], L);
                fnet_sb_printf_(b, "    t = %s;\n", L);
            }
            for (j = 0; j < S; j++) {
                if (tb->depth > 0)
                    snprintf(A, sizeof A, "%s_r%d[k * %d + %d]", name, t, R, K + o * S + j);
                else
                    lit(tb->weight[(size_t)o * S + j], A);
                mul_add(b, name, mode, A, tb->support[j], "t");
            }
            if (t == 0)
                fnet_sb_printf_(b, "    a%d = t;\n", o);
            else
                fnet_sb_printf_(b, "    a%d = a%d + t;\n", o, o);
        }
    }
    if (scalar)
        fnet_sb_puts_(b, m->n_tables > 0 ? "    return a0;\n" : "    return 0.0f;\n");
    else {
        for (o = 0; o < K; o++) {
            if (m->n_tables > 0)
                fnet_sb_printf_(b, "    y[%d] = a%d;\n", o, o);
            else
                fnet_sb_printf_(b, "    y[%d] = 0.0f;\n", o);
        }
    }
    fnet_sb_puts_(b, "}\n");
}

int fnet_emit_c(const fnet_model *m, const char *name, int mode,
                char **out, size_t *len, fnet_error *err)
{
    fnet_sb_ b;
    char L[48];
    int t;
    size_t e, nv;

    if (!out || fnet_model_validate(m, err))
        return -1;
    if (!name_ok(name)) {
        fnet_seterr_(err, 0, "函式名稱「%.80s」不合用（規則見 fnet.h 的 fnet_emit_c：英數字與底線、不以數字開頭、最多 64 個字元，不是保留名稱、C/C++ 關鍵字或 main）",
                     name ? name : "(null)");
        return -1;
    }
    if (mode != FNET_MODE_SEPARATE && mode != FNET_MODE_FMA) {
        fnet_seterr_(err, 0, "不認得的算術模式 %d", mode);
        return -1;
    }
    fnet_sb_init_(&b);
    fnet_sb_printf_(&b,
        "/*\n"
        " * %s - generated by fnet_emit_c (fnet API %d); do not edit.\n"
        " * Model: inputs %d, outputs %d, tables %d, coefficients %ld.\n"
        " * Arithmetic: %s.\n"
        " * Performs exactly the operations of fnet_eval in this mode (fnet.h\n"
        " * section 2): compile with -ffp-contract=off for bit-identical results.\n",
        name, FNET_API_VERSION, m->n_in, m->n_out, m->n_tables, m->n_coefs,
        mode == FNET_MODE_FMA ? "fused multiply-add" : "separate multiply and add");
    if (mode == FNET_MODE_FMA)
        fnet_sb_puts_(&b,
            " * The FMA mode needs a target with an FMA instruction (e.g. AArch64,\n"
            " * x86-64 with -mfma); otherwise the compiler calls the fmaf library\n"
            " * function (same result, but not straight-line code).\n");
    fnet_sb_printf_(&b, " */\n#ifndef FNET_GEN_%s_H\n#define FNET_GEN_%s_H\n\n", name, name);
    if (mode == FNET_MODE_FMA)
        fnet_sb_printf_(&b,
            "#if defined(__GNUC__) || defined(__clang__)\n"
            "#define %s_FMA_(a, b, c) __builtin_fmaf((a), (b), (c))\n"
            "#else\n"
            "#include <math.h>\n"
            "#define %s_FMA_(a, b, c) fmaf((a), (b), (c))\n"
            "#endif\n\n", name, name);
    for (t = 0; t < m->n_tables && !b.oom; t++) {
        const fnet_table *tb = &m->tables[t];
        size_t K = (size_t)m->n_out, S = (size_t)tb->n_support, R = K * (1 + S), k;

        if (tb->depth == 0)
            continue;
        nv = ((size_t)1 << tb->depth) * R;
        fnet_sb_printf_(&b, "/* table %d: %lu rows of %lu biases and %lu weights */\n",
                        t, (unsigned long)((size_t)1 << tb->depth), (unsigned long)K,
                        (unsigned long)(K * S));
        fnet_sb_printf_(&b, "static const float %s_r%d[%lu] = {\n", name, t, (unsigned long)nv);
        for (k = 0, e = 0; k < ((size_t)1 << tb->depth); k++) {
            const float *w = tb->weight + k * K * S;
            size_t c;

            for (c = 0; c < R; c++, e++) {
                lit(c < K ? tb->bias[k * K + c] : w[c - K], L);
                fnet_sb_printf_(&b, "%s%s%s", e % 6 == 0 ? "    " : " ", L,
                                e + 1 == nv ? "\n" : (e % 6 == 5 ? ",\n" : ","));
            }
        }
        fnet_sb_puts_(&b, "};\n\n");
    }
    fnet_sb_printf_(&b, "static inline void %s(const float *x, float *y)\n", name);
    body(&b, m, name, mode, 0);
    if (m->n_out == 1) {
        fnet_sb_printf_(&b, "\nstatic inline float %s_scalar(const float *x)\n", name);
        body(&b, m, name, mode, 1);
    }
    if (mode == FNET_MODE_FMA)
        fnet_sb_printf_(&b, "\n#undef %s_FMA_\n", name);
    fnet_sb_printf_(&b, "\n#endif /* FNET_GEN_%s_H */\n", name);
    if (b.oom) {
        fnet_sb_free_(&b);
        fnet_seterr_(err, 0, "記憶體不足");
        return -1;
    }
    *out = b.p;
    if (len)
        *len = b.n;
    return 0;
}
