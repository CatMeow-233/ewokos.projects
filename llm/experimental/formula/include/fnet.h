/*
 * fnet.h - oblivious piecewise sparse formula networks ("formula" module).
 *
 * Self-contained C99: depends only on the C standard library (no llm engine,
 * no KUDA), so include/fnet.h and src/fnet_*.c can be dropped into another
 * project as they are.  No global mutable state; every function is
 * reentrant.
 *
 * ---------------------------------------------------------------------------
 * 1. The function
 *
 * A model maps x[0..n-1] to y[0..K-1] as a sum of M sub-tables:
 *
 *   f_o(x) = sum_{m=0}^{M-1} ( b[m][k_m(x)][o]
 *                              + sum_{j<|S_m|} w[m][k_m(x)][o][j] * x[S_m[j]] )
 *   k_m(x) = sum_{d=0}^{D_m-1} 2^d * [ c[m][d] + <a[m][d], x> > 0 ]
 *
 * Sub-table m has D_m "gates" (sparse hyperplanes, all of them always
 * evaluated: oblivious), a sparse support S_m (sorted, unique input
 * indices, possibly empty) and 2^D_m buckets; bucket k holds K affine
 * functions on the support.  All K outputs of a sub-table share the bucket
 * index.  D_m = 0 is a plain affine term (one bucket).
 *
 * ---------------------------------------------------------------------------
 * 2. NORMATIVE float operation order (fnet_eval and fnet_emit_c)
 *
 * All arithmetic is IEEE-754 binary32 with round-to-nearest-even; every
 * intermediate is rounded to float (FLT_EVAL_METHOD == 0, as on x86-64 SSE
 * and AArch64).  "mul_add(a, x, s)" is, by mode:
 *   FNET_MODE_SEPARATE: p = a * x (rounded); s = s + p (rounded)
 *   FNET_MODE_FMA:      s = fmaf(a, x, s)   (one rounding)
 *
 *   for m = 0 .. M-1 (table order):
 *     k = 0
 *     for d = 0 .. D_m-1:
 *       g = c[m][d]
 *       for each listed (i, a) of gate d, in the listed order:
 *         g = mul_add(a, x[i], g)
 *       k = k | ((g > 0.0f) << d)       -- bit is 1 only for g > +0:
 *                                           +0, -0 and NaN give bit 0
 *     for o = 0 .. K-1:
 *       t = b[m][k][o]
 *       for j = 0 .. |S_m|-1 (support order, ascending input index):
 *         t = mul_add(w[m][k][o][j], x[S_m[j]], t)
 *       y[o] = (m == 0) ? t : y[o] + t   -- plain float add in both modes
 *   if M == 0: y[o] = +0.0f
 *
 * Every listed term is evaluated, also those with a zero coefficient (so
 * 0 * Inf gives NaN exactly as written).  Non-finite inputs never produce
 * an out-of-range bucket: each gate contributes one bit that is 0 or 1.
 * The data path has no data-dependent branch in the C source (no if, ?:,
 * && or || depends on x; fnet_eval's loops run over the model's shape
 * only), no division and no math-library call (the FMA mode calls C99
 * fmaf(): a single instruction when the target has FMA and the compiler is
 * told so, e.g. AArch64 or x86-64 with -mfma; otherwise a correctly
 * rounded libm call with the same result).  Whether the machine code is
 * free of conditional branches is up to the compiler: tests/test_formula.c
 * checks the assembly of generated headers (fnet_emit_c) for conditional
 * branches, calls, indirect jumps and divisions with the test's C compiler
 * at -O0, -Og and -O2, and with clang for AArch64 at -O2.
 *
 * The library source pins FP contraction off (see src/fnet_eval.c), so
 * the separate mode is never fused by the compiler.  Generated headers
 * (fnet_emit_c) write each product and each sum as separate statements;
 * compile them with -ffp-contract=off (gcc's GNU modes default to "fast"
 * and would fuse across statements on an FMA target).
 *
 * ---------------------------------------------------------------------------
 * 3. The ".fnet" text format, version 1
 *
 * Line oriented, ASCII.  Tokens are separated by spaces or tabs; a line
 * ends with LF (a CR before it is ignored).  Blank lines and lines whose
 * first non-blank character is '#' are comments and may appear anywhere.
 * The non-comment lines are, in this order:
 *
 *   fnet 1                                 format and version
 *   inputs <n>                             1 .. FNET_MAX_INPUTS
 *   outputs <K>                            1 .. FNET_MAX_OUTPUTS
 *   tables <M>                             0 .. FNET_MAX_TABLES
 *   then for m = 0 .. M-1:
 *     table <m> depth <D> support <s>      m in order; D 0..FNET_MAX_DEPTH;
 *                                          s 0..n
 *     gate <d> <c> <nnz> <i> <a> ...       D lines, d = 0..D-1 in order;
 *                                          nnz 0..n pairs; indices in [0,n),
 *                                          unique within the gate, any order
 *                                          (the order is the summation order)
 *     support <i_0> ... <i_{s-1}>          s indices in [0,n), strictly
 *                                          increasing (the line is present
 *                                          also when s = 0)
 *     row <k> <b_0..b_{K-1}> <w_0[0..s-1]> ... <w_{K-1}[0..s-1]>
 *                                          2^D lines, k = 0..2^D-1 in order,
 *                                          K + K*s numbers
 *   end
 *
 * Nothing but comments may follow "end".  Integers (the version, the
 * counts, indices, d, k) are 1 to 10 ASCII digits without a sign; leading
 * zeros are allowed ("007" is 7).  Numbers are finite floats in one of two
 * forms, each with an optional sign '+' or '-' in front:
 *   hexadecimal  0x<h>[.<h>]p[+-]<digits> ("0X", 'P' also accepted): at
 *                least one hex digit before or after the point (so "0x.8p1"
 *                and "0x1.p0" are valid); the value must be exactly a finite
 *                float;
 *   decimal      <d>[.<d>][e[+-]<digits>] ('E' also accepted): at least
 *                one digit before or after the point (so ".5" and "1." are
 *                valid), at most 64 characters after the sign; rounded to
 *                the nearest float by strtof (a value below the float range
 *                rounds to a subnormal or zero, one above it is refused);
 *                the decimal point is always '.'.
 * The writer uses the hexadecimal form, so write -> load is bit exact
 * (including -0).
 *
 * Limits (checked with overflow-safe arithmetic): FNET_MAX_INPUTS,
 * FNET_MAX_OUTPUTS, FNET_MAX_TABLES, FNET_MAX_DEPTH, and FNET_MAX_COEFS for
 * the total number of stored floats (gate constants + gate coefficients +
 * biases + weights).  Files above FNET_MAX_FILE_BYTES are refused.
 * ---------------------------------------------------------------------------
 */
#ifndef FNET_H
#define FNET_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define FNET_API_VERSION 1

#define FNET_MAX_INPUTS 65536
#define FNET_MAX_OUTPUTS 1024
#define FNET_MAX_TABLES 65536
#define FNET_MAX_DEPTH 16
#define FNET_MAX_COEFS 16777216L          /* 2^24 stored floats */
#define FNET_MAX_FILE_BYTES 1073741824L   /* 1 GiB */

/* Arithmetic modes (section 2). */
#define FNET_MODE_SEPARATE 0
#define FNET_MODE_FMA 1

/* Error report: line is the 1-based line of the first error in a loaded
 * text (0 when not about a line); msg is a zh-TW message. */
typedef struct {
    int line;
    char msg[320];
} fnet_error;

/* One sub-table.  All arrays point into the model's pool. */
typedef struct {
    int depth;        /* D: 0 .. FNET_MAX_DEPTH */
    int n_support;    /* |S| */
    int *support;     /* [n_support], strictly increasing input indices */
    float *gate_c;    /* [depth] gate constants */
    int *gate_nnz;    /* [depth] number of (index, coefficient) pairs */
    int *gate_idx;    /* concatenation of the gates' index lists */
    float *gate_a;    /* concatenation of the gates' coefficient lists */
    float *bias;      /* [2^depth][n_out] */
    float *weight;    /* [2^depth][n_out][n_support] */
} fnet_table;

typedef struct {
    int n_in;             /* n */
    int n_out;            /* K */
    int n_tables;         /* M */
    long n_coefs;         /* stored floats (section 3), <= FNET_MAX_COEFS */
    fnet_table *tables;   /* [n_tables] */
    void *pool_;          /* private */
} fnet_model;

/* Shape of a random model (fnet_model_random): every table has the same
 * depth, support size and gate size. */
typedef struct {
    int n_in, n_out, n_tables;
    int depth;            /* D of every table */
    int support;          /* |S| of every table (0 .. n_in) */
    int gate_nnz;         /* pairs per gate (0 .. n_in) */
} fnet_shape;

int fnet_api_version(void);   /* returns FNET_API_VERSION */

/* Allocates a model of the given shape with every index and value zero
 * (not yet valid unless supports have size <= 1).  depth[], n_support[]
 * have n_tables entries; gate_nnz[] has sum(depth) entries (table by
 * table, gate by gate).  Returns NULL (and fills err) on a limit or
 * allocation failure.  err may be NULL everywhere. */
fnet_model *fnet_model_new(int n_in, int n_out, int n_tables,
                           const int *depth, const int *n_support,
                           const int *gate_nnz, fnet_error *err);
void fnet_model_free(fnet_model *m);   /* NULL is allowed */

/* Checks every rule of section 3 on a filled-in model.  0 ok, -1 error. */
int fnet_model_validate(const fnet_model *m, fnet_error *err);

/* Deterministic random model (splitmix64 of seed; independent of rand()):
 * gate constants in [-1/2, 1/2), all other values in [-1, 1), gate indices
 * distinct in random order, supports sorted.  NULL on a bad shape. */
fnet_model *fnet_model_random(const fnet_shape *shape,
                              unsigned long long seed, fnet_error *err);

/* Loader: validates everything; never reads outside buf[0..len).  NULL on
 * error with err->line and err->msg set. */
fnet_model *fnet_load_mem(const char *buf, size_t len, fnet_error *err);
fnet_model *fnet_load_file(const char *path, fnet_error *err);

/* Writer: *out is a malloc'ed, NUL-terminated text of *len bytes (free()
 * it).  Hexadecimal floats: loading it gives a bit-identical model. */
int fnet_write_mem(const fnet_model *m, char **out, size_t *len,
                   fnet_error *err);
int fnet_save_file(const fnet_model *m, const char *path, fnet_error *err);

/* Number syntax of section 3 (whole string).  0 ok, -1 not a finite float
 * in the accepted syntax. */
int fnet_parse_float(const char *s, float *out);
/* Exact hexadecimal form of v, e.g. "-0x1.8p+1", "0x0p+0"; buf >= 32. */
void fnet_format_hex(float v, char *buf);

/* Float evaluator with the normative order of section 2.  x[n_in] and
 * y[n_out] must not overlap.  mode: FNET_MODE_SEPARATE or FNET_MODE_FMA
 * (any other value means SEPARATE). */
void fnet_eval(const fnet_model *m, const float *x, float *y, int mode);
/* Bucket index of table t under fnet_eval's arithmetic: 0 .. 2^D-1. */
int fnet_bucket(const fnet_model *m, int t, const float *x, int mode);

/* Double reference (the mathematical definition evaluated in double). */
void fnet_eval_ref(const fnet_model *m, const double *x, double *y);

/* C code generator: writes a self-contained header that defines
 *   static inline void NAME(const float *x, float *y)
 * and, when n_out == 1, also
 *   static inline float NAME_scalar(const float *x)
 * with all constants baked in, performing exactly the operations of
 * fnet_eval in the given mode (bit-identical results when compiled with
 * -ffp-contract=off on an FLT_EVAL_METHOD == 0 target).  The function body
 * has no if, ?:, &&, ||, loop, division or function call.  The FMA mode
 * uses __builtin_fmaf (fmaf from <math.h> for other compilers) through a
 * macro: it needs a target with an FMA instruction (AArch64, x86-64 with
 * -mfma), otherwise the compiler emits a library call.  The header compiles
 * as C99 and C++11.  NAME: [A-Za-z_][A-Za-z0-9_]*, at most 64 characters,
 * not starting with "__" or with '_' and an uppercase letter, and not a
 * keyword of C99/C11/C23 or C++11..C++20 nor "main", nor a name gcc or
 * clang predefine as a macro in GNU dialects (linux, unix, i386, sun,
 * sparc, mips, vax).  The include guard is
 * FNET_GEN_<NAME>_H with NAME as given (case kept), so headers of distinct
 * names can be included together; NAME, NAME_scalar and NAME_r<t> must not
 * clash with other identifiers of the including translation unit.  *out as
 * in fnet_write_mem. */
int fnet_emit_c(const fnet_model *m, const char *name, int mode,
                char **out, size_t *len, fnet_error *err);

#ifdef __cplusplus
}
#endif

#endif /* FNET_H */
