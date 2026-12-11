/*
 * fnet_io.c - the ".fnet" text format (fnet.h section 3): number syntax,
 * loader (two passes over the text: the first validates everything and
 * collects the shape, the second fills the allocated model), writer.
 *
 * The loader never reads outside buf[0..len): every scan is bounded by the
 * end of the current line, which is bounded by len.
 */
#include <limits.h>
#include <locale.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "fnet.h"
#include "fnet_int.h"

/* ---------------- numbers ---------------- */

static int hexval(char c)
{
    if (c >= '0' && c <= '9')
        return c - '0';
    if (c >= 'a' && c <= 'f')
        return c - 'a' + 10;
    if (c >= 'A' && c <= 'F')
        return c - 'A' + 10;
    return -1;
}

/* Exact hexadecimal float; 0 ok, -1 bad syntax or not exactly a finite
 * float. */
static int parse_hex(const char *p, size_t n, int neg, float *out)
{
    unsigned long long mant = 0;
    long long ex = 0, pe = 0;
    size_t i = 0;
    int digits = 0, frac = 0, esign = 1, edig = 0, bits;
    double d;

    for (; i < n; i++) {
        int v = hexval(p[i]);

        if (p[i] == '.' && !frac) {
            frac = 1;
            continue;
        }
        if (v < 0)
            break;
        digits++;
        if (mant < (1ULL << 56)) {
            mant = mant * 16 + (unsigned)v;
            if (frac)
                ex -= 4;
        } else {
            if (v != 0)
                return -1;              /* more than 56 significant bits */
            if (!frac)
                ex += 4;
        }
    }
    if (!digits || i >= n || (p[i] != 'p' && p[i] != 'P'))
        return -1;
    i++;
    if (i < n && (p[i] == '+' || p[i] == '-')) {
        esign = p[i] == '-' ? -1 : 1;
        i++;
    }
    for (; i < n; i++) {
        if (p[i] < '0' || p[i] > '9')
            return -1;
        edig++;
        if (pe < 100000000LL)
            pe = pe * 10 + (p[i] - '0');
    }
    if (!edig)
        return -1;
    if (mant == 0) {
        *out = neg ? -0.0f : 0.0f;
        return 0;
    }
    ex += esign * pe;
    while (!(mant & 1)) {
        mant >>= 1;
        ex++;
    }
    for (bits = 0; bits < 64 && (mant >> bits); bits++)
        ;
    if (bits > 24 || ex < -149 || ex + bits - 1 > 127)
        return -1;
    d = (double)mant;                   /* exact: < 2^24 */
    for (; ex > 0; ex--)
        d *= 2.0;
    for (; ex < 0; ex++)
        d *= 0.5;                       /* exact down to 2^-149 */
    *out = (float)(neg ? -d : d);
    return 0;
}

/* Decimal float through strtof with the '.' mapped to the locale's
 * decimal point.  0 ok, -1 bad syntax or out of float range, -2 longer
 * than 64 characters (fnet.h section 3). */
static int parse_dec(const char *p, size_t n, int neg, float *out)
{
    char buf[96];
    const char *dp = localeconv()->decimal_point;
    size_t i = 0, o = 0, dpl = dp ? strlen(dp) : 0;
    int md = 0;
    char *end;
    float v;

    if (n > 64)
        return -2;
    if (neg)
        buf[o++] = '-';
    for (; i < n && p[i] >= '0' && p[i] <= '9'; i++, md++)
        buf[o++] = p[i];
    if (i < n && p[i] == '.') {
        i++;
        if (dpl == 0 || dpl > 8)
            return -1;
        memcpy(buf + o, dp, dpl);
        o += dpl;
        for (; i < n && p[i] >= '0' && p[i] <= '9'; i++, md++)
            buf[o++] = p[i];
    }
    if (!md)
        return -1;
    if (i < n && (p[i] == 'e' || p[i] == 'E')) {
        int ed = 0;

        buf[o++] = 'e';
        i++;
        if (i < n && (p[i] == '+' || p[i] == '-'))
            buf[o++] = p[i++];
        for (; i < n && p[i] >= '0' && p[i] <= '9'; i++, ed++)
            buf[o++] = p[i];
        if (!ed)
            return -1;
    }
    if (i != n)
        return -1;
    buf[o] = 0;
    v = strtof(buf, &end);
    if (*end || !fnet_isfinite_(v))
        return -1;
    *out = v;
    return 0;
}

static int parse_num(const char *p, size_t n, float *out)
{
    int neg = 0;

    if (n && (p[0] == '-' || p[0] == '+')) {
        neg = p[0] == '-';
        p++;
        n--;
    }
    if (n >= 2 && p[0] == '0' && (p[1] == 'x' || p[1] == 'X'))
        return parse_hex(p + 2, n - 2, neg, out);
    return parse_dec(p, n, neg, out);
}

int fnet_parse_float(const char *s, float *out)
{
    if (!s || !out)
        return -1;
    return parse_num(s, strlen(s), out) ? -1 : 0;
}

void fnet_format_hex(float v, char *buf)
{
    uint32_t bits, frac;
    int sign, e, i, nd;
    char digs[8];
    static const char hx[] = "0123456789abcdef";

    memcpy(&bits, &v, sizeof bits);
    sign = (int)((bits >> 31) & 1);
    e = (int)((bits >> 23) & 0xff);
    frac = bits & 0x7fffffu;
    if (e == 0xff) {
        strcpy(buf, frac ? "nan" : (sign ? "-inf" : "inf"));
        return;
    }
    if (e == 0 && frac == 0) {
        strcpy(buf, sign ? "-0x0p+0" : "0x0p+0");
        return;
    }
    if (e == 0) {                       /* subnormal: normalise */
        e = -126;
        while (!(frac & 0x800000u)) {
            frac <<= 1;
            e--;
        }
        frac &= 0x7fffffu;
    } else {
        e -= 127;
    }
    frac <<= 1;                         /* 24 bits = 6 hex digits */
    for (i = 0; i < 6; i++)
        digs[i] = hx[(frac >> (20 - 4 * i)) & 0xf];
    nd = 6;
    while (nd > 0 && digs[nd - 1] == '0')
        nd--;
    digs[nd] = 0;
    sprintf(buf, "%s0x1%s%sp%c%d", sign ? "-" : "", nd ? "." : "", digs,
            e < 0 ? '-' : '+', e < 0 ? -e : e);
}

/* ---------------- loader ---------------- */

typedef struct {
    const char *buf;
    size_t len, pos;        /* pos: start of the next line */
    int line;               /* number of the current line */
    const char *lp;         /* current line */
    size_t ll, lc;          /* its length (without LF/CR) and cursor */
    fnet_error *err;
    int failed;
} psr;

typedef struct {
    int n, K, M;
    int *depth, *sup, *nnz, *mark;
    int stamp;
    long long n_gates;
} shp;

static void perr(psr *P, const char *fmt, ...)
#if defined(__GNUC__)
    __attribute__((format(printf, 2, 3)))
#endif
    ;

static void perr(psr *P, const char *fmt, ...)
{
    char tmp[256];
    va_list ap;

    if (P->failed)
        return;
    P->failed = 1;
    va_start(ap, fmt);
    vsnprintf(tmp, sizeof tmp, fmt, ap);
    va_end(ap);
    /* line 0: no line was read (an empty text); the message names none */
    if (P->line > 0)
        fnet_seterr_(P->err, P->line, "第 %d 行：%s", P->line, tmp);
    else
        fnet_seterr_(P->err, 0, "%s", tmp);
}

/* Printable excerpt of a token for messages. */
static void excerpt(const char *s, size_t n, char *out, size_t cap)
{
    size_t i, o = 0;

    for (i = 0; i < n && o + 4 < cap; i++)
        out[o++] = (s[i] >= 0x20 && s[i] < 0x7f) ? s[i] : '?';
    if (i < n) {
        out[o++] = '.';
        out[o++] = '.';
        out[o++] = '.';
    }
    out[o] = 0;
}

/* Advances to the next non-comment line.  1: a line is current; 0: end of
 * text (or an error, see P->failed). */
static int next_line(psr *P)
{
    while (P->pos < P->len) {
        const char *s = P->buf + P->pos;
        size_t rem = P->len - P->pos, n = 0, i;
        const char *nl = (const char *)memchr(s, '\n', rem);

        n = nl ? (size_t)(nl - s) : rem;
        P->pos += nl ? n + 1 : n;
        P->line++;
        if (memchr(s, '\0', n)) {
            perr(P, "含有 NUL 字元");
            return 0;
        }
        if (n && s[n - 1] == '\r')
            n--;
        for (i = 0; i < n && (s[i] == ' ' || s[i] == '\t'); i++)
            ;
        if (i == n || s[i] == '#')
            continue;
        P->lp = s;
        P->ll = n;
        P->lc = 0;
        return 1;
    }
    return 0;
}

static int tok(psr *P, const char **s, size_t *n)
{
    size_t i = P->lc, st;

    while (i < P->ll && (P->lp[i] == ' ' || P->lp[i] == '\t'))
        i++;
    if (i >= P->ll) {
        P->lc = i;
        return 0;
    }
    st = i;
    while (i < P->ll && P->lp[i] != ' ' && P->lp[i] != '\t')
        i++;
    *s = P->lp + st;
    *n = i - st;
    P->lc = i;
    return 1;
}

/* Starts the next line, which must begin with the keyword w. */
static int want_line(psr *P, const char *w)
{
    const char *s = "";
    size_t n = 0;
    char ex[40];

    if (P->failed)
        return -1;
    if (!next_line(P)) {
        if (!P->failed)
            perr(P, "檔案提前結束：應該還有以「%s」開頭的一行", w);
        return -1;
    }
    if (!tok(P, &s, &n) || n != strlen(w) || memcmp(s, w, n) != 0) {
        excerpt(s, n, ex, sizeof ex);
        perr(P, "應該是以「%s」開頭的一行，卻是「%s」", w, ex);
        return -1;
    }
    return 0;
}

static int want_word(psr *P, const char *w)
{
    const char *s = "";
    size_t n = 0;
    char ex[40];

    if (P->failed)
        return -1;
    if (!tok(P, &s, &n)) {
        perr(P, "這一行少了「%s」", w);
        return -1;
    }
    if (n != strlen(w) || memcmp(s, w, n) != 0) {
        excerpt(s, n, ex, sizeof ex);
        perr(P, "應該是「%s」，卻是「%s」", w, ex);
        return -1;
    }
    return 0;
}

static int get_int(psr *P, int *v, int lo, int hi, const char *what)
{
    const char *s;
    size_t n, i;
    long long x = 0;
    char ex[40];

    if (P->failed)
        return -1;
    if (!tok(P, &s, &n)) {
        perr(P, "這一行少了%s", what);
        return -1;
    }
    for (i = 0; i < n; i++) {
        if (s[i] < '0' || s[i] > '9' || i >= 10) {
            excerpt(s, n, ex, sizeof ex);
            perr(P, "%s「%s」不是 0 到 %d 的十進位整數", what, ex, INT_MAX);
            return -1;
        }
        x = x * 10 + (s[i] - '0');
    }
    if (x < lo || x > hi) {
        perr(P, "%s %lld 超出範圍（%d 到 %d）", what, x, lo, hi);
        return -1;
    }
    *v = (int)x;
    return 0;
}

static int get_float(psr *P, float *v, const char *what)
{
    const char *s;
    size_t n;
    char ex[40];

    if (P->failed)
        return -1;
    if (!tok(P, &s, &n)) {
        perr(P, "這一行少了%s", what);
        return -1;
    }
    switch (parse_num(s, n, v)) {
    case 0:
        break;
    case -2:
        excerpt(s, n, ex, sizeof ex);
        perr(P, "%s「%s」太長：十進位數字（正負號之後）最多 64 個字元", what, ex);
        return -1;
    default:
        excerpt(s, n, ex, sizeof ex);
        perr(P, "%s「%s」不是有限的 float（十六進位浮點數必須剛好是一個 float；十進位用「.」）", what, ex);
        return -1;
    }
    return 0;
}

static int end_line(psr *P)
{
    const char *s;
    size_t n;
    char ex[40];

    if (P->failed)
        return -1;
    if (tok(P, &s, &n)) {
        excerpt(s, n, ex, sizeof ex);
        perr(P, "這一行有多餘的內容「%s」", ex);
        return -1;
    }
    return 0;
}

/* One pass.  m == NULL: validate and record the shape in S.  m != NULL:
 * fill m (allocated from S); the text was validated by the first pass. */
static int parse(psr *P, shp *S, fnet_model *m)
{
    long long coefs = 0, gpos = 0;
    int ver, n, K, M, t, d, k, j, e;

    if (!next_line(P)) {
        if (!P->failed)
            perr(P, "檔案是空的（第一行應該是「fnet 1」）");
        return -1;
    }
    if (want_word(P, "fnet") || get_int(P, &ver, 0, INT_MAX, "版本") || end_line(P))
        return -1;
    if (ver != 1) {
        perr(P, "不支援的格式版本 %d（只支援 1）", ver);
        return -1;
    }
    if (want_line(P, "inputs") || get_int(P, &n, 1, FNET_MAX_INPUTS, "inputs") || end_line(P) ||
        want_line(P, "outputs") || get_int(P, &K, 1, FNET_MAX_OUTPUTS, "outputs") || end_line(P) ||
        want_line(P, "tables") || get_int(P, &M, 0, FNET_MAX_TABLES, "tables") || end_line(P))
        return -1;
    if (!m) {
        S->n = n;
        S->K = K;
        S->M = M;
        S->depth = (int *)malloc((size_t)(M ? M : 1) * sizeof(int));
        S->sup = (int *)malloc((size_t)(M ? M : 1) * sizeof(int));
        S->nnz = (int *)malloc((size_t)(M ? M : 1) * FNET_MAX_DEPTH * sizeof(int));
        S->mark = (int *)calloc((size_t)n, sizeof(int));
        if (!S->depth || !S->sup || !S->nnz || !S->mark) {
            perr(P, "記憶體不足");
            return -1;
        }
    }
    for (t = 0; t < M; t++) {
        fnet_table *tb = m ? &m->tables[t] : NULL;
        int D, s, rows, prev = -1, *gi = tb ? tb->gate_idx : NULL;
        float *ga = tb ? tb->gate_a : NULL;
        float *bw;

        if (want_line(P, "table") || get_int(P, &k, 0, INT_MAX, "子表編號"))
            return -1;
        if (k != t) {
            perr(P, "子表編號應該是 %d，卻是 %d", t, k);
            return -1;
        }
        if (want_word(P, "depth") || get_int(P, &D, 0, FNET_MAX_DEPTH, "depth") ||
            want_word(P, "support") || get_int(P, &s, 0, n, "support 大小") || end_line(P))
            return -1;
        coefs += fnet_table_coefs_(D, K, s);
        if (coefs > FNET_MAX_COEFS) {
            perr(P, "係數總數超過上限 %ld", (long)FNET_MAX_COEFS);
            return -1;
        }
        if (!m) {
            S->depth[t] = D;
            S->sup[t] = s;
        } else if (tb->depth != D || tb->n_support != s) {
            perr(P, "內部錯誤：兩次讀取的形狀不同");
            return -1;
        }
        for (d = 0; d < D; d++) {
            int nnz;
            float c;

            if (want_line(P, "gate") || get_int(P, &k, 0, INT_MAX, "閘編號"))
                return -1;
            if (k != d) {
                perr(P, "閘編號應該是 %d，卻是 %d", d, k);
                return -1;
            }
            if (get_float(P, &c, "閘常數") || get_int(P, &nnz, 0, n, "閘的項數"))
                return -1;
            coefs += nnz;
            if (coefs > FNET_MAX_COEFS) {
                perr(P, "係數總數超過上限 %ld", (long)FNET_MAX_COEFS);
                return -1;
            }
            if (!m) {
                S->nnz[gpos] = nnz;
                S->stamp++;
            } else {
                if (tb->gate_nnz[d] != nnz) {
                    perr(P, "內部錯誤：兩次讀取的閘項數不同");
                    return -1;
                }
                tb->gate_c[d] = c;
            }
            gpos++;
            for (e = 0; e < nnz; e++) {
                int idx;
                float a;

                if (get_int(P, &idx, 0, n - 1, "閘的輸入索引") || get_float(P, &a, "閘係數"))
                    return -1;
                if (!m) {
                    if (S->mark[idx] == S->stamp) {
                        perr(P, "閘 %d 的輸入索引 %d 重複", d, idx);
                        return -1;
                    }
                    S->mark[idx] = S->stamp;
                } else {
                    gi[e] = idx;
                    ga[e] = a;
                }
            }
            if (end_line(P))
                return -1;
            if (m) {
                gi += nnz;
                ga += nnz;
            }
        }
        if (want_line(P, "support"))
            return -1;
        for (j = 0; j < s; j++) {
            int idx;

            if (get_int(P, &idx, 0, n - 1, "support 的索引"))
                return -1;
            if (idx <= prev) {
                perr(P, "support 的索引必須嚴格遞增（%d 之後是 %d）", prev, idx);
                return -1;
            }
            prev = idx;
            if (m)
                tb->support[j] = idx;
        }
        if (P->failed)
            return -1;
        {
            const char *ts;
            size_t tn;

            if (tok(P, &ts, &tn)) {
                perr(P, "support 的索引多於宣告的 %d 個", s);
                return -1;
            }
        }
        rows = 1 << D;
        for (k = 0; k < rows; k++) {
            int r, o, nv = K * (1 + s);

            if (want_line(P, "row") || get_int(P, &r, 0, INT_MAX, "列編號"))
                return -1;
            if (r != k) {
                perr(P, "列編號應該是 %d，卻是 %d", k, r);
                return -1;
            }
            for (o = 0; o < nv; o++) {
                float v;

                if (get_float(P, &v, o < K ? "偏差項" : "權重"))
                    return -1;
                if (m) {
                    if (o < K)
                        tb->bias[(size_t)k * K + o] = v;
                    else {
                        bw = tb->weight + ((size_t)k * K) * (size_t)s;
                        bw[o - K] = v;
                    }
                }
            }
            if (end_line(P))
                return -1;
        }
    }
    if (want_line(P, "end") || end_line(P))
        return -1;
    if (next_line(P)) {
        perr(P, "「end」之後還有內容");
        return -1;
    }
    if (P->failed)
        return -1;
    if (!m)
        S->n_gates = gpos;
    return 0;
}

fnet_model *fnet_load_mem(const char *buf, size_t len, fnet_error *err)
{
    psr P;
    shp S;
    fnet_model *m = NULL;

    memset(&S, 0, sizeof S);
    if (err) {
        err->line = 0;
        err->msg[0] = 0;
    }
    if (!buf && len) {
        fnet_seterr_(err, 0, "輸入是空指標");
        return NULL;
    }
    if (len > (size_t)FNET_MAX_FILE_BYTES) {
        fnet_seterr_(err, 0, "檔案超過 %ld 位元組的上限", (long)FNET_MAX_FILE_BYTES);
        return NULL;
    }
    memset(&P, 0, sizeof P);
    P.buf = buf ? buf : "";
    P.len = len;
    P.err = err;
    if (parse(&P, &S, NULL) == 0) {
        m = fnet_model_new(S.n, S.K, S.M, S.depth, S.sup, S.nnz, err);
        if (m) {
            memset(&P, 0, sizeof P);
            P.buf = buf;
            P.len = len;
            P.err = err;
            if (parse(&P, &S, m) != 0 || fnet_model_validate(m, err) != 0) {
                fnet_model_free(m);
                m = NULL;
            }
        }
    }
    free(S.depth);
    free(S.sup);
    free(S.nnz);
    free(S.mark);
    return m;
}

fnet_model *fnet_load_file(const char *path, fnet_error *err)
{
    FILE *f;
    char *buf = NULL, *nb;
    size_t n = 0, cap = 0, r;
    fnet_model *m;

    f = fopen(path, "rb");
    if (!f) {
        fnet_seterr_(err, 0, "無法開啟檔案 %s", path);
        return NULL;
    }
    for (;;) {
        if (n == cap) {
            if (cap > (size_t)FNET_MAX_FILE_BYTES) {
                fclose(f);
                free(buf);
                fnet_seterr_(err, 0, "檔案 %s 超過 %ld 位元組的上限", path, (long)FNET_MAX_FILE_BYTES);
                return NULL;
            }
            cap = cap ? cap * 2 : 65536;
            nb = (char *)realloc(buf, cap);
            if (!nb) {
                fclose(f);
                free(buf);
                fnet_seterr_(err, 0, "記憶體不足");
                return NULL;
            }
            buf = nb;
        }
        r = fread(buf + n, 1, cap - n, f);
        n += r;
        if (r == 0)
            break;
    }
    if (ferror(f)) {
        fclose(f);
        free(buf);
        fnet_seterr_(err, 0, "讀取 %s 失敗", path);
        return NULL;
    }
    fclose(f);
    m = fnet_load_mem(buf, n, err);
    free(buf);
    return m;
}

/* ---------------- writer ---------------- */

static void put_f(fnet_sb_ *b, float v)
{
    char tmp[40];

    fnet_format_hex(v, tmp);
    fnet_sb_puts_(b, " ");
    fnet_sb_puts_(b, tmp);
}

int fnet_write_mem(const fnet_model *m, char **out, size_t *len, fnet_error *err)
{
    fnet_sb_ b;
    int t, d, e, j, k, o;

    if (!out || fnet_model_validate(m, err))
        return -1;
    fnet_sb_init_(&b);
    fnet_sb_printf_(&b, "fnet 1\ninputs %d\noutputs %d\ntables %d\n", m->n_in, m->n_out, m->n_tables);
    for (t = 0; t < m->n_tables && !b.oom; t++) {
        const fnet_table *tb = &m->tables[t];
        const int *gi = tb->gate_idx;
        const float *ga = tb->gate_a;
        int S = tb->n_support, K = m->n_out;

        fnet_sb_printf_(&b, "table %d depth %d support %d\n", t, tb->depth, S);
        for (d = 0; d < tb->depth; d++) {
            fnet_sb_printf_(&b, "gate %d", d);
            put_f(&b, tb->gate_c[d]);
            fnet_sb_printf_(&b, " %d", tb->gate_nnz[d]);
            for (e = 0; e < tb->gate_nnz[d]; e++) {
                fnet_sb_printf_(&b, " %d", gi[e]);
                put_f(&b, ga[e]);
            }
            fnet_sb_puts_(&b, "\n");
            gi += tb->gate_nnz[d];
            ga += tb->gate_nnz[d];
        }
        fnet_sb_puts_(&b, "support");
        for (j = 0; j < S; j++)
            fnet_sb_printf_(&b, " %d", tb->support[j]);
        fnet_sb_puts_(&b, "\n");
        for (k = 0; k < (1 << tb->depth); k++) {
            const float *w = tb->weight + (size_t)k * K * S;

            fnet_sb_printf_(&b, "row %d", k);
            for (o = 0; o < K; o++)
                put_f(&b, tb->bias[(size_t)k * K + o]);
            for (j = 0; j < K * S; j++)
                put_f(&b, w[j]);
            fnet_sb_puts_(&b, "\n");
        }
    }
    fnet_sb_puts_(&b, "end\n");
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

int fnet_save_file(const fnet_model *m, const char *path, fnet_error *err)
{
    char *txt;
    size_t n;
    FILE *f;
    int bad;

    if (fnet_write_mem(m, &txt, &n, err))
        return -1;
    f = fopen(path, "wb");
    if (!f) {
        free(txt);
        fnet_seterr_(err, 0, "無法寫入檔案 %s", path);
        return -1;
    }
    bad = fwrite(txt, 1, n, f) != n;
    bad |= fclose(f) != 0;
    free(txt);
    if (bad) {
        fnet_seterr_(err, 0, "寫入檔案 %s 失敗", path);
        return -1;
    }
    return 0;
}
