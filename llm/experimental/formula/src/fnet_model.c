/*
 * fnet_model.c - model container: allocation with overflow-checked limits,
 * validation, the deterministic random generator, shared helpers.
 */
#include <float.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "fnet.h"
#include "fnet_int.h"

int fnet_api_version(void)
{
    return FNET_API_VERSION;
}

void fnet_seterr_(fnet_error *err, int line, const char *fmt, ...)
{
    va_list ap;

    if (!err)
        return;
    err->line = line;
    va_start(ap, fmt);
    vsnprintf(err->msg, sizeof err->msg, fmt, ap);
    va_end(ap);
}

/* ---------------- text buffer ---------------- */

void fnet_sb_init_(fnet_sb_ *b)
{
    b->p = NULL;
    b->n = b->cap = 0;
    b->oom = 0;
}

static int sb_reserve(fnet_sb_ *b, size_t extra)
{
    size_t need, nc;
    char *np;

    if (b->oom)
        return -1;
    if (extra > (size_t)-1 - b->n - 1) {
        b->oom = 1;
        return -1;
    }
    need = b->n + extra + 1;
    if (need <= b->cap)
        return 0;
    nc = b->cap ? b->cap : 256;
    while (nc < need) {
        if (nc > (size_t)-1 / 2) {
            nc = need;
            break;
        }
        nc *= 2;
    }
    np = (char *)realloc(b->p, nc);
    if (!np) {
        b->oom = 1;
        return -1;
    }
    b->p = np;
    b->cap = nc;
    return 0;
}

void fnet_sb_puts_(fnet_sb_ *b, const char *s)
{
    size_t l = strlen(s);

    if (sb_reserve(b, l))
        return;
    memcpy(b->p + b->n, s, l + 1);
    b->n += l;
}

void fnet_sb_printf_(fnet_sb_ *b, const char *fmt, ...)
{
    char tmp[256];
    va_list ap;
    int l;

    va_start(ap, fmt);
    l = vsnprintf(tmp, sizeof tmp, fmt, ap);
    va_end(ap);
    if (l < 0) {
        b->oom = 1;
        return;
    }
    if ((size_t)l < sizeof tmp) {
        fnet_sb_puts_(b, tmp);
        return;
    }
    if (sb_reserve(b, (size_t)l))
        return;
    va_start(ap, fmt);
    vsnprintf(b->p + b->n, (size_t)l + 1, fmt, ap);
    va_end(ap);
    b->n += (size_t)l;
}

void fnet_sb_free_(fnet_sb_ *b)
{
    free(b->p);
    fnet_sb_init_(b);
}

/* ---------------- helpers ---------------- */

long long fnet_table_coefs_(int depth, int n_out, int n_support)
{
    long long rows = 1LL << depth;

    return (long long)depth + rows * (long long)n_out * (1LL + n_support);
}

int fnet_isfinite_(float v)
{
    return v == v && v <= FLT_MAX && v >= -FLT_MAX;
}

/* ---------------- allocation ---------------- */

fnet_model *fnet_model_new(int n_in, int n_out, int n_tables,
                           const int *depth, const int *n_support,
                           const int *gate_nnz, fnet_error *err)
{
    long long coefs = 0, n_int = 0, n_gates = 0, gi = 0;
    size_t foff, bytes;
    fnet_model *m;
    unsigned char *pool;
    float *fp;
    int *ip;
    int t, d;

    if (n_in < 1 || n_in > FNET_MAX_INPUTS) {
        fnet_seterr_(err, 0, "inputs = %d 超出範圍（1 到 %d）", n_in, FNET_MAX_INPUTS);
        return NULL;
    }
    if (n_out < 1 || n_out > FNET_MAX_OUTPUTS) {
        fnet_seterr_(err, 0, "outputs = %d 超出範圍（1 到 %d）", n_out, FNET_MAX_OUTPUTS);
        return NULL;
    }
    if (n_tables < 0 || n_tables > FNET_MAX_TABLES) {
        fnet_seterr_(err, 0, "tables = %d 超出範圍（0 到 %d）", n_tables, FNET_MAX_TABLES);
        return NULL;
    }
    if (n_tables > 0 && (!depth || !n_support)) {
        fnet_seterr_(err, 0, "fnet_model_new：depth 或 n_support 是空指標");
        return NULL;
    }
    /* Pass 1: shape checks and sizes.  Every partial sum is compared with
     * the limit right after it grows, so nothing can overflow. */
    for (t = 0; t < n_tables; t++) {
        if (depth[t] < 0 || depth[t] > FNET_MAX_DEPTH) {
            fnet_seterr_(err, 0, "第 %d 個子表的 depth = %d 超出範圍（0 到 %d）", t, depth[t], FNET_MAX_DEPTH);
            return NULL;
        }
        if (n_support[t] < 0 || n_support[t] > n_in) {
            fnet_seterr_(err, 0, "第 %d 個子表的 support 大小 %d 超出範圍（0 到 inputs = %d）", t, n_support[t], n_in);
            return NULL;
        }
        coefs += fnet_table_coefs_(depth[t], n_out, n_support[t]);
        if (coefs > FNET_MAX_COEFS) {
            fnet_seterr_(err, 0, "係數總數超過上限 %ld（到第 %d 個子表為止）", (long)FNET_MAX_COEFS, t);
            return NULL;
        }
        n_int += n_support[t] + depth[t];
        n_gates += depth[t];
    }
    if (n_gates > 0 && !gate_nnz) {
        fnet_seterr_(err, 0, "fnet_model_new：gate_nnz 是空指標");
        return NULL;
    }
    for (gi = 0; gi < n_gates; gi++) {
        if (gate_nnz[gi] < 0 || gate_nnz[gi] > n_in) {
            fnet_seterr_(err, 0, "第 %lld 個閘的項數 %d 超出範圍（0 到 inputs = %d）", gi, gate_nnz[gi], n_in);
            return NULL;
        }
        coefs += gate_nnz[gi];
        n_int += gate_nnz[gi];
        if (coefs > FNET_MAX_COEFS) {
            fnet_seterr_(err, 0, "係數總數超過上限 %ld", (long)FNET_MAX_COEFS);
            return NULL;
        }
    }
    /* n_int <= coefs + n_gates (each support entry implies >= 1 weight),
     * so both counts are far below SIZE_MAX / sizeof(float). */
    foff = (size_t)coefs * sizeof(float);
    foff = (foff + sizeof(int) - 1) / sizeof(int) * sizeof(int);
    bytes = foff + (size_t)n_int * sizeof(int);
    m = (fnet_model *)calloc(1, sizeof *m);
    pool = (unsigned char *)calloc(bytes ? bytes : 1, 1);
    if (!m || !pool) {
        free(m);
        free(pool);
        fnet_seterr_(err, 0, "記憶體不足（需要 %lu 位元組）", (unsigned long)bytes);
        return NULL;
    }
    m->tables = (fnet_table *)calloc(n_tables ? (size_t)n_tables : 1, sizeof(fnet_table));
    if (!m->tables) {
        free(pool);
        free(m);
        fnet_seterr_(err, 0, "記憶體不足");
        return NULL;
    }
    m->n_in = n_in;
    m->n_out = n_out;
    m->n_tables = n_tables;
    m->n_coefs = (long)coefs;
    m->pool_ = pool;
    fp = (float *)(void *)pool;
    ip = (int *)(void *)(pool + foff);
    gi = 0;
    for (t = 0; t < n_tables; t++) {
        fnet_table *tb = &m->tables[t];
        long long nnz = 0;
        size_t rows = (size_t)1 << depth[t];

        tb->depth = depth[t];
        tb->n_support = n_support[t];
        tb->support = ip;
        ip += n_support[t];
        tb->gate_nnz = ip;
        ip += depth[t];
        for (d = 0; d < depth[t]; d++) {
            tb->gate_nnz[d] = gate_nnz[gi + d];
            nnz += gate_nnz[gi + d];
        }
        gi += depth[t];
        tb->gate_idx = ip;
        ip += nnz;
        tb->gate_c = fp;
        fp += depth[t];
        tb->gate_a = fp;
        fp += nnz;
        tb->bias = fp;
        fp += rows * (size_t)n_out;
        tb->weight = fp;
        fp += rows * (size_t)n_out * (size_t)n_support[t];
    }
    return m;
}

void fnet_model_free(fnet_model *m)
{
    if (!m)
        return;
    free(m->pool_);
    free(m->tables);
    free(m);
}

/* ---------------- validation ---------------- */

int fnet_model_validate(const fnet_model *m, fnet_error *err)
{
    long long coefs = 0;
    int *mark = NULL;
    int t, d, j, o, stamp = 0;

    if (!m || !m->tables) {
        fnet_seterr_(err, 0, "模型是空指標");
        return -1;
    }
    if (m->n_in < 1 || m->n_in > FNET_MAX_INPUTS || m->n_out < 1 ||
        m->n_out > FNET_MAX_OUTPUTS || m->n_tables < 0 || m->n_tables > FNET_MAX_TABLES) {
        fnet_seterr_(err, 0, "模型的 inputs／outputs／tables 超出範圍");
        return -1;
    }
    mark = (int *)calloc((size_t)m->n_in, sizeof(int));
    if (!mark) {
        fnet_seterr_(err, 0, "記憶體不足");
        return -1;
    }
    for (t = 0; t < m->n_tables; t++) {
        const fnet_table *tb = &m->tables[t];
        const int *gidx = tb->gate_idx;
        const float *ga = tb->gate_a;
        long long rows, nv;

        if (tb->depth < 0 || tb->depth > FNET_MAX_DEPTH || tb->n_support < 0 ||
            tb->n_support > m->n_in) {
            fnet_seterr_(err, 0, "第 %d 個子表的 depth 或 support 大小超出範圍", t);
            goto bad;
        }
        coefs += fnet_table_coefs_(tb->depth, m->n_out, tb->n_support);
        if (coefs > FNET_MAX_COEFS) {
            fnet_seterr_(err, 0, "係數總數超過上限 %ld", (long)FNET_MAX_COEFS);
            goto bad;
        }
        for (j = 0; j < tb->n_support; j++) {
            if (tb->support[j] < 0 || tb->support[j] >= m->n_in) {
                fnet_seterr_(err, 0, "第 %d 個子表：support 的索引 %d 超出範圍（inputs = %d）", t, tb->support[j], m->n_in);
                goto bad;
            }
            if (j > 0 && tb->support[j] <= tb->support[j - 1]) {
                fnet_seterr_(err, 0, "第 %d 個子表：support 必須嚴格遞增（%d 之後是 %d）", t, tb->support[j - 1], tb->support[j]);
                goto bad;
            }
        }
        for (d = 0; d < tb->depth; d++) {
            int nnz = tb->gate_nnz[d], e;

            if (nnz < 0 || nnz > m->n_in) {
                fnet_seterr_(err, 0, "第 %d 個子表第 %d 個閘：項數 %d 超出範圍", t, d, nnz);
                goto bad;
            }
            coefs += nnz;
            if (coefs > FNET_MAX_COEFS) {
                fnet_seterr_(err, 0, "係數總數超過上限 %ld", (long)FNET_MAX_COEFS);
                goto bad;
            }
            if (!fnet_isfinite_(tb->gate_c[d])) {
                fnet_seterr_(err, 0, "第 %d 個子表第 %d 個閘：常數不是有限值", t, d);
                goto bad;
            }
            stamp++;
            for (e = 0; e < nnz; e++) {
                if (gidx[e] < 0 || gidx[e] >= m->n_in) {
                    fnet_seterr_(err, 0, "第 %d 個子表第 %d 個閘：輸入索引 %d 超出範圍（inputs = %d）", t, d, gidx[e], m->n_in);
                    goto bad;
                }
                if (mark[gidx[e]] == stamp) {
                    fnet_seterr_(err, 0, "第 %d 個子表第 %d 個閘：輸入索引 %d 重複", t, d, gidx[e]);
                    goto bad;
                }
                mark[gidx[e]] = stamp;
                if (!fnet_isfinite_(ga[e])) {
                    fnet_seterr_(err, 0, "第 %d 個子表第 %d 個閘：係數不是有限值", t, d);
                    goto bad;
                }
            }
            gidx += nnz;
            ga += nnz;
        }
        rows = 1LL << tb->depth;
        nv = rows * m->n_out;
        for (o = 0; o < nv; o++) {
            if (!fnet_isfinite_(tb->bias[o])) {
                fnet_seterr_(err, 0, "第 %d 個子表：偏差項不是有限值", t);
                goto bad;
            }
        }
        nv *= tb->n_support;
        for (o = 0; o < nv; o++) {
            if (!fnet_isfinite_(tb->weight[o])) {
                fnet_seterr_(err, 0, "第 %d 個子表：權重不是有限值", t);
                goto bad;
            }
        }
    }
    if (coefs != m->n_coefs) {
        fnet_seterr_(err, 0, "模型的係數計數 n_coefs = %ld 和形狀不符（應為 %lld）", m->n_coefs, coefs);
        goto bad;
    }
    free(mark);
    return 0;
bad:
    free(mark);
    return -1;
}

/* ---------------- deterministic random models ---------------- */

static unsigned long long sm64(unsigned long long *s)
{
    unsigned long long z = (*s += 0x9e3779b97f4a7c15ULL);

    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

/* Uniform in [-1, 1) on a 2^-23 grid (exact in float). */
static float rnd_unit(unsigned long long *s)
{
    long u = (long)(sm64(s) >> 40) - 8388608L;

    return (float)u * (1.0f / 8388608.0f);
}

/* Uniform integer in [0, n), n >= 1 (multiply-shift; the tiny bias is
 * irrelevant for test models). */
static int rnd_below(unsigned long long *s, int n)
{
    return (int)(((sm64(s) >> 32) * (unsigned long long)n) >> 32);
}

/* Picks k distinct indices of [0, n) into out[] in random order (partial
 * Fisher-Yates over perm[], which must hold 0..n-1 in some order). */
static void pick(unsigned long long *s, int *perm, int n, int k, int *out)
{
    int i;

    for (i = 0; i < k; i++) {
        int r = i + rnd_below(s, n - i), tmp = perm[i];

        perm[i] = perm[r];
        perm[r] = tmp;
        out[i] = perm[i];
    }
}

fnet_model *fnet_model_random(const fnet_shape *sh, unsigned long long seed,
                              fnet_error *err)
{
    int *depth = NULL, *sup = NULL, *nnz = NULL, *perm = NULL, *mark = NULL;
    fnet_model *m = NULL;
    unsigned long long st = seed;
    int t, i, d;

    if (!sh) {
        fnet_seterr_(err, 0, "形狀是空指標");
        return NULL;
    }
    if (sh->n_in < 1 || sh->n_in > FNET_MAX_INPUTS || sh->n_tables < 0 ||
        sh->n_tables > FNET_MAX_TABLES || sh->depth < 0 || sh->depth > FNET_MAX_DEPTH ||
        sh->support < 0 || sh->support > sh->n_in || sh->gate_nnz < 0 ||
        sh->gate_nnz > sh->n_in) {
        fnet_seterr_(err, 0, "隨機模型的形狀超出範圍（inputs %d、tables %d、depth %d、support %d、閘項數 %d）",
                     sh->n_in, sh->n_tables, sh->depth, sh->support, sh->gate_nnz);
        return NULL;
    }
    i = sh->n_tables ? sh->n_tables : 1;
    depth = (int *)malloc((size_t)i * sizeof(int));
    sup = (int *)malloc((size_t)i * sizeof(int));
    nnz = (int *)malloc((size_t)i * (FNET_MAX_DEPTH + 1) * sizeof(int));
    perm = (int *)malloc((size_t)sh->n_in * sizeof(int));
    mark = (int *)malloc((size_t)sh->n_in * sizeof(int));
    if (!depth || !sup || !nnz || !perm || !mark) {
        fnet_seterr_(err, 0, "記憶體不足");
        goto out;
    }
    for (t = 0; t < sh->n_tables; t++) {
        depth[t] = sh->depth;
        sup[t] = sh->support;
        for (d = 0; d < sh->depth; d++)
            nnz[t * sh->depth + d] = sh->gate_nnz;
    }
    m = fnet_model_new(sh->n_in, sh->n_out, sh->n_tables, depth, sup, nnz, err);
    if (!m)
        goto out;
    for (i = 0; i < sh->n_in; i++)
        perm[i] = i;
    for (t = 0; t < m->n_tables; t++) {
        fnet_table *tb = &m->tables[t];
        long long nv, e;
        int k;

        for (d = 0; d < tb->depth; d++) {
            tb->gate_c[d] = 0.5f * rnd_unit(&st);
            pick(&st, perm, m->n_in, tb->gate_nnz[d], tb->gate_idx + (size_t)d * sh->gate_nnz);
            for (i = 0; i < tb->gate_nnz[d]; i++)
                tb->gate_a[(size_t)d * sh->gate_nnz + i] = rnd_unit(&st);
        }
        /* Support: k distinct indices, then sorted by a mark scan. */
        pick(&st, perm, m->n_in, tb->n_support, tb->support);
        for (i = 0; i < m->n_in; i++)
            mark[i] = 0;
        for (i = 0; i < tb->n_support; i++)
            mark[tb->support[i]] = 1;
        for (i = 0, k = 0; i < m->n_in; i++) {
            if (mark[i])
                tb->support[k++] = i;
        }
        nv = (1LL << tb->depth) * m->n_out;
        for (e = 0; e < nv; e++)
            tb->bias[e] = rnd_unit(&st);
        nv *= tb->n_support;
        for (e = 0; e < nv; e++)
            tb->weight[e] = rnd_unit(&st);
    }
out:
    free(depth);
    free(sup);
    free(nnz);
    free(perm);
    free(mark);
    return m;
}
