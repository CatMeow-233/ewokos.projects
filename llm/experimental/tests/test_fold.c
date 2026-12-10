/*
 * test_fold.c - tests of the GGUF RMSNorm fold tool llmx_fold_gguf
 * (llm/experimental/speed/src/llmx_fold.c, DESIGN 3.1).
 *
 * Writes small GGUF files itself (minimal GGUF v3 writer below, tensor
 * names/shapes as bound by libs/engine/src/llm.c), folds them, reads the
 * result back through gguf.h and checks: folded consumer weights are the
 * correctly rounded f32 products W[r][j] * g[j] (bit-exact, asserted),
 * folded norms are 1.0, every other byte of the file is unchanged
 * (metadata, tensor directory, padding, unfolded tensors, trailing bytes),
 * report counters, refusals (no output file), error paths, idempotence,
 * overlapping tensor payloads (refused unless no folded tensor is involved).
 * One line per check, final "fold: N passed, M failed", exit 1 on failure.
 *
 * Usage: test_fold [workdir]   (temporary GGUFs are created in workdir,
 * default ".", and removed at the end: run it from a scratch directory)
 *
 * Build and run (from the projects root, scratch output; gcc or clang,
 * any of -O0/-O2, optionally -fsanitize=address,undefined):
 *   P=$PWD; O=$P/llm/build/x_tests; mkdir -p $O/fold_work
 *   cc -std=gnu99 -Wall -Wextra -O2 -I$P/kuda/include -I$P/llm/include \
 *      -I$P/llm/experimental/speed/include \
 *      $P/llm/experimental/tests/test_fold.c $P/llm/experimental/speed/src/llmx_fold.c \
 *      $P/llm/experimental/speed/src/llmx_ref.c $P/llm/libs/gguf/src/gguf.c \
 *      -lm -o $O/test_fold && (cd $O/fold_work && $O/test_fold .)
 */
#include <dirent.h>
#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include <gguf.h>
#include <llmx_speed.h>

static int n_pass, n_fail;
static const char *workdir = ".";

static void check(int ok, const char *fmt, ...)
{
    va_list ap;

    printf("%s ", ok ? "ok  " : "FAIL");
    va_start(ap, fmt);
    vprintf(fmt, ap);
    va_end(ap);
    printf("\n");
    if (ok)
        n_pass++;
    else
        n_fail++;
}

/* ---------------- PRNG (splitmix64) ---------------- */

static uint64_t rng_state = 1;

static uint64_t rng_u64(void)
{
    uint64_t z = (rng_state += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

static double rng_u(void)
{
    return (double)(rng_u64() >> 11) * (1.0 / 9007199254740992.0);
}

static double rng_n(void)
{
    double u = rng_u(), v = rng_u();
    if (u < 1e-300)
        u = 1e-300;
    return sqrt(-2.0 * log(u)) * cos(6.283185307179586 * v);
}

/* ---------------- in-memory model + minimal GGUF writer ---------------- */

#define MAXT 160

typedef struct {
    char name[64];
    uint32_t type;
    uint32_t nd;
    uint64_t d0, d1, d2;        /* d2: third dimension when nd == 3 */
    uint8_t *data;
    uint64_t nbytes;
    uint64_t off;               /* data offset, only with model.explicit_off */
} tdef;

typedef struct {
    char arch[32];
    int has_arch, has_blocks;
    uint32_t L, E;
    tdef t[MAXT];
    int n;
    uint32_t trailer;           /* extra bytes after the last payload */
    int explicit_off;           /* 1: tensors at t[].off (may overlap), not packed */
} model;

static uint64_t t_nbytes(uint32_t type, uint64_t ne)
{
    return ne / ggml_block_size(type) * ggml_type_size(type);
}

enum { K_W, K_NORM, K_BIAS, K_ONES };

static tdef *add_t(model *m, const char *name, uint32_t type, uint32_t nd, uint64_t d0, uint64_t d1,
                   int kind)
{
    tdef *t = &m->t[m->n++];
    uint64_t ne = d0 * (nd > 1 ? d1 : 1), i;

    snprintf(t->name, sizeof(t->name), "%s", name);
    t->type = type;
    t->nd = nd;
    t->d0 = d0;
    t->d1 = d1;
    t->d2 = 1;
    t->off = 0;
    t->nbytes = t_nbytes(type, ne);
    t->data = (uint8_t *)malloc(t->nbytes ? t->nbytes : 1);
    if (type == GGML_TYPE_F32) {
        float *f = (float *)t->data;
        for (i = 0; i < ne; i++) {
            if (kind == K_NORM)
                f[i] = (float)(1.0 + 0.2 * rng_n());
            else if (kind == K_ONES)
                f[i] = 1.0f;
            else if (kind == K_BIAS)
                f[i] = (float)(0.05 * rng_n());
            else
                f[i] = (float)(0.1 * rng_n());
        }
    } else {
        for (i = 0; i < t->nbytes; i++)
            t->data[i] = (uint8_t)(rng_u64() >> 56);
        if (type == GGML_TYPE_F16 || type == GGML_TYPE_BF16)
            for (i = 0; i + 1 < t->nbytes; i += 2)
                t->data[i + 1] &= 0x3f;            /* finite, small */
    }
    return t;
}

static tdef *find_t(model *m, const char *name)
{
    int i;
    for (i = 0; i < m->n; i++)
        if (strcmp(m->t[i].name, name) == 0)
            return &m->t[i];
    return NULL;
}

/* replace tensor `name` by a fresh one of another type (and dims[0] when
 * d0 != 0), same rows; the tensor moves to the end of the directory */
static void retype(model *m, const char *name, uint32_t type, uint64_t d0)
{
    tdef *t = find_t(m, name);
    char nm[64];
    uint64_t a = t->d0, b = t->d1;
    uint32_t nd = t->nd;

    snprintf(nm, sizeof(nm), "%s", name);
    free(t->data);
    *t = m->t[--m->n];
    add_t(m, nm, type, nd, d0 ? d0 : a, b, K_W);
}

static void free_model(model *m)
{
    int i;
    for (i = 0; i < m->n; i++)
        free(m->t[i].data);
    m->n = 0;
}

static void w_u32(FILE *f, uint32_t v) { fwrite(&v, 4, 1, f); }
static void w_u64(FILE *f, uint64_t v) { fwrite(&v, 8, 1, f); }
static void w_str(FILE *f, const char *s)
{
    w_u64(f, strlen(s));
    fwrite(s, 1, strlen(s), f);
}

static int write_gguf(const model *m, const char *path)
{
    FILE *f = fopen(path, "wb");
    char key[96];
    uint64_t off = 0, offs[MAXT];
    int i, nkv = 4 + (m->has_arch ? 1 : 0) + (m->has_blocks ? 1 : 0);
    long pos;

    if (!f)
        return -1;
    w_u32(f, GGUF_MAGIC);
    w_u32(f, 3);
    w_u64(f, (uint64_t)m->n);
    w_u64(f, (uint64_t)nkv);
    if (m->has_arch) {
        w_str(f, "general.architecture");
        w_u32(f, GGUF_TYPE_STRING);
        w_str(f, m->arch);
    }
    w_str(f, "general.name");
    w_u32(f, GGUF_TYPE_STRING);
    w_str(f, "fold-test");
    if (m->has_blocks) {
        snprintf(key, sizeof(key), "%s.block_count", m->arch);
        w_str(f, key);
        w_u32(f, GGUF_TYPE_UINT32);
        w_u32(f, m->L);
    }
    snprintf(key, sizeof(key), "%s.embedding_length", m->arch);
    w_str(f, key);
    w_u32(f, GGUF_TYPE_UINT32);
    w_u32(f, m->E);
    snprintf(key, sizeof(key), "%s.attention.layer_norm_rms_epsilon", m->arch);
    w_str(f, key);
    w_u32(f, GGUF_TYPE_FLOAT32);
    {
        float eps = 1e-5f;
        fwrite(&eps, 4, 1, f);
    }
    w_str(f, "tokenizer.ggml.tokens");
    w_u32(f, GGUF_TYPE_ARRAY);
    w_u32(f, GGUF_TYPE_STRING);
    w_u64(f, 3);
    w_str(f, "a");
    w_str(f, "\xe4\xbd\xa0\xe5\xa5\xbd");
    w_str(f, "<eos>");
    for (i = 0; i < m->n; i++) {
        if (m->explicit_off) {
            offs[i] = m->t[i].off;
            if (m->t[i].off + m->t[i].nbytes > off)
                off = m->t[i].off + m->t[i].nbytes;
            continue;
        }
        offs[i] = off;
        off += (m->t[i].nbytes + 31) & ~(uint64_t)31;
    }
    for (i = 0; i < m->n; i++) {
        w_str(f, m->t[i].name);
        w_u32(f, m->t[i].nd);
        w_u64(f, m->t[i].d0);
        if (m->t[i].nd > 1)
            w_u64(f, m->t[i].d1);
        if (m->t[i].nd > 2)
            w_u64(f, m->t[i].d2);
        w_u32(f, m->t[i].type);
        w_u64(f, offs[i]);
    }
    /* non-zero padding: a tool that rewrites padding would be caught */
    pos = ftell(f);
    while (pos % 32) {
        fputc(0xA5, f);
        pos++;
    }
    if (m->explicit_off) {
        /* data section of `off` bytes (0x5A filler), payloads copied in
         * directory order, so a later tensor wins where they overlap */
        uint8_t *sec = (uint8_t *)malloc(off ? off : 1);
        memset(sec, 0x5A, off);
        for (i = 0; i < m->n; i++)
            memcpy(sec + offs[i], m->t[i].data, m->t[i].nbytes);
        fwrite(sec, 1, off, f);
        free(sec);
    }
    for (i = 0; i < m->n && !m->explicit_off; i++) {
        uint64_t k, pad = ((m->t[i].nbytes + 31) & ~(uint64_t)31) - m->t[i].nbytes;
        fwrite(m->t[i].data, 1, m->t[i].nbytes, f);
        for (k = 0; k < pad; k++)
            fputc(0x5A, f);
    }
    {
        uint32_t k;
        for (k = 0; k < m->trailer; k++)
            fputc((int)(0xC0 + k % 7), f);
    }
    return fclose(f) ? -1 : 0;
}

/* ---------------- model layouts (llm.c weights_bind) ---------------- */

typedef struct {
    const char *arch;
    uint32_t L, E, QD, KD, FF, V;
    int fused;      /* phi3: attn_qkv + fused gate/up in ffn_up */
    int bias;       /* qwen2 qkv biases */
    int qk_norm;    /* qwen3 */
    int post;       /* gemma2 post norms */
    int untied;     /* output.weight present */
    uint32_t wtype; /* type of every linear (F32 for a foldable model) */
} layout;

static void build(model *m, const layout *ly)
{
    char nm[64];
    uint32_t l, wt = ly->wtype;

    memset(m, 0, sizeof(*m));
    snprintf(m->arch, sizeof(m->arch), "%s", ly->arch);
    m->has_arch = m->has_blocks = 1;
    m->L = ly->L;
    m->E = ly->E;
    m->trailer = 13;
    add_t(m, "token_embd.weight", wt, 2, ly->E, ly->V, K_W);
    add_t(m, "output_norm.weight", GGML_TYPE_F32, 1, ly->E, 0, K_NORM);
    if (ly->untied)
        add_t(m, "output.weight", wt, 2, ly->E, ly->V, K_W);
    for (l = 0; l < ly->L; l++) {
#define T(suf, type, nd, a, b, kind) do { \
        snprintf(nm, sizeof(nm), "blk.%u.%s", l, suf); \
        add_t(m, nm, type, nd, a, b, kind); \
    } while (0)
        T("attn_norm.weight", GGML_TYPE_F32, 1, ly->E, 0, K_NORM);
        if (ly->fused) {
            T("attn_qkv.weight", wt, 2, ly->E, ly->QD + 2 * ly->KD, K_W);
        } else {
            T("attn_q.weight", wt, 2, ly->E, ly->QD, K_W);
            T("attn_k.weight", wt, 2, ly->E, ly->KD, K_W);
            T("attn_v.weight", wt, 2, ly->E, ly->KD, K_W);
        }
        T("attn_output.weight", wt, 2, ly->QD, ly->E, K_W);
        if (ly->bias) {
            T("attn_q.bias", GGML_TYPE_F32, 1, ly->QD, 0, K_BIAS);
            T("attn_k.bias", GGML_TYPE_F32, 1, ly->KD, 0, K_BIAS);
            T("attn_v.bias", GGML_TYPE_F32, 1, ly->KD, 0, K_BIAS);
        }
        if (ly->qk_norm) {
            T("attn_q_norm.weight", GGML_TYPE_F32, 1, ly->QD / 2, 0, K_NORM);
            T("attn_k_norm.weight", GGML_TYPE_F32, 1, ly->QD / 2, 0, K_NORM);
        }
        T("ffn_norm.weight", GGML_TYPE_F32, 1, ly->E, 0, K_NORM);
        if (ly->fused) {
            T("ffn_up.weight", wt, 2, ly->E, 2 * ly->FF, K_W);
        } else {
            T("ffn_gate.weight", wt, 2, ly->E, ly->FF, K_W);
            T("ffn_up.weight", wt, 2, ly->E, ly->FF, K_W);
        }
        T("ffn_down.weight", wt, 2, ly->FF, ly->E, K_W);
        if (ly->post) {
            T("attn_post_norm.weight", GGML_TYPE_F32, 1, ly->E, 0, K_NORM);
            T("ffn_post_norm.weight", GGML_TYPE_F32, 1, ly->E, 0, K_NORM);
        }
#undef T
    }
}

/* ---------------- expected plan (independent of the tool) ---------------- */

typedef struct {
    char norm[64];
    char cons[3][64];
    int nc;
} eplan;

/* fill the expected folded norms; returns their count */
static int expected(model *m, eplan *ep, int *n_linear)
{
    int fused = strcmp(m->arch, "phi3") == 0, np = 0;
    uint32_t l;
    eplan cand[2 * 64 + 1];
    int nc = 0, i, j;

    for (l = 0; l < m->L; l++) {
        eplan *a = &cand[nc++], *f = &cand[nc++];
        memset(a, 0, sizeof(*a));
        memset(f, 0, sizeof(*f));
        snprintf(a->norm, 64, "blk.%u.attn_norm.weight", l);
        snprintf(f->norm, 64, "blk.%u.ffn_norm.weight", l);
        if (fused) {
            a->nc = 1;
            snprintf(a->cons[0], 64, "blk.%u.attn_qkv.weight", l);
            f->nc = 1;
            snprintf(f->cons[0], 64, "blk.%u.ffn_up.weight", l);
        } else {
            a->nc = 3;
            snprintf(a->cons[0], 64, "blk.%u.attn_q.weight", l);
            snprintf(a->cons[1], 64, "blk.%u.attn_k.weight", l);
            snprintf(a->cons[2], 64, "blk.%u.attn_v.weight", l);
            f->nc = 2;
            snprintf(f->cons[0], 64, "blk.%u.ffn_gate.weight", l);
            snprintf(f->cons[1], 64, "blk.%u.ffn_up.weight", l);
        }
    }
    if (find_t(m, "output.weight")) {
        eplan *o = &cand[nc++];
        memset(o, 0, sizeof(*o));
        snprintf(o->norm, 64, "output_norm.weight");
        o->nc = 1;
        snprintf(o->cons[0], 64, "output.weight");
    }
    *n_linear = 0;
    for (i = 0; i < nc; i++) {
        tdef *tn = find_t(m, cand[i].norm);
        int ok = tn && tn->type == GGML_TYPE_F32 && tn->nd == 1 && tn->d0 == m->E, ones = 1;
        char amb[64] = "";
        uint64_t k;
        if (ok) {
            const float *g = (const float *)tn->data;
            for (k = 0; k < tn->d0; k++) {
                if (!isfinite(g[k]))
                    ok = 0;
                if (g[k] != 1.0f)
                    ones = 0;
            }
            if (ones)
                ok = 0;
        }
        for (j = 0; ok && j < cand[i].nc; j++) {
            tdef *tc = find_t(m, cand[i].cons[j]);
            if (!tc || tc->type != GGML_TYPE_F32 || tc->nd != 2 || tc->d0 != m->E)
                ok = 0;
        }
        /* ambiguous layouts */
        if (strstr(cand[i].norm, "attn_norm")) {
            unsigned ll;
            sscanf(cand[i].norm, "blk.%u.", &ll);
            snprintf(amb, 64, fused ? "blk.%u.attn_q.weight" : "blk.%u.attn_qkv.weight", ll);
        } else if (fused && strstr(cand[i].norm, "ffn_norm")) {
            unsigned ll;
            sscanf(cand[i].norm, "blk.%u.", &ll);
            snprintf(amb, 64, "blk.%u.ffn_gate.weight", ll);
        }
        if (amb[0] && find_t(m, amb))
            ok = 0;
        if (ok) {
            ep[np++] = cand[i];
            *n_linear += cand[i].nc;
        }
    }
    return np;
}

/* ---------------- fold + verification ---------------- */

static int log_lines, log_bad;
static int log_echo;

static void log_cb(void *user, const char *line)
{
    (void)user;
    log_lines++;
    if (!line || !*line || strchr(line, '\n'))
        log_bad++;
    if (log_echo)
        printf("     | %s\n", line);
}

static char *path_in(const char *name)
{
    static char buf[4][512];
    static int k;
    k = (k + 1) & 3;
    snprintf(buf[k], sizeof(buf[k]), "%s/%s", workdir, name);
    return buf[k];
}

static uint8_t *slurp(const char *path, uint64_t *size)
{
    FILE *f = fopen(path, "rb");
    uint8_t *b;
    long n;

    if (!f)
        return NULL;
    fseek(f, 0, SEEK_END);
    n = ftell(f);
    fseek(f, 0, SEEK_SET);
    b = (uint8_t *)malloc((size_t)n + 1);
    if (fread(b, 1, (size_t)n, f) != (size_t)n) {
        free(b);
        fclose(f);
        return NULL;
    }
    fclose(f);
    *size = (uint64_t)n;
    return b;
}

static int file_exists(const char *path)
{
    struct stat st;
    return stat(path, &st) == 0;
}

/* no temporary file of the tool may remain in the work directory */
static int no_temp_left(void)
{
    DIR *d = opendir(workdir);
    struct dirent *e;
    int ok = 1;

    if (!d)
        return 0;
    while ((e = readdir(d)) != NULL)
        if (strstr(e->d_name, ".tmp."))
            ok = 0;
    closedir(d);
    return ok;
}

typedef struct {
    uint64_t bit_exact, ulp1, worse;    /* folded weights vs double products */
    int ones_ok, rest_ok, consumers_ok;
} vres;

/* Compare out against in: folded consumers == rounded double products, folded
 * norms == 1.0, all other bytes identical. */
static vres verify(const char *in, const char *out, const eplan *ep, int np)
{
    vres r;
    uint64_t sin = 0, sout = 0, i;
    uint8_t *a = slurp(in, &sin), *b = slurp(out, &sout), *mask;
    gguf_context *g = gguf_open(in);
    int p, c;

    memset(&r, 0, sizeof(r));
    r.ones_ok = r.consumers_ok = 1;
    if (!a || !b || !g || sin != sout) {
        free(a);
        free(b);
        gguf_close(g);
        return r;
    }
    mask = (uint8_t *)calloc((size_t)sin, 1);
    for (p = 0; p < np; p++) {
        const gguf_tensor_info *tn = gguf_tensor_find(g, ep[p].norm);
        const float *gv = (const float *)(a + g->data_offset + tn->offset);
        uint64_t n = tn->dims[0];
        const float *on = (const float *)(b + g->data_offset + tn->offset);
        memset(mask + g->data_offset + tn->offset, 1, n * 4);
        for (i = 0; i < n; i++)
            if (on[i] != 1.0f)
                r.ones_ok = 0;
        for (c = 0; c < ep[p].nc; c++) {
            const gguf_tensor_info *tc = gguf_tensor_find(g, ep[p].cons[c]);
            const float *w = (const float *)(a + g->data_offset + tc->offset);
            const float *wo = (const float *)(b + g->data_offset + tc->offset);
            uint64_t ne = gguf_n_elements(tc);
            memset(mask + g->data_offset + tc->offset, 1, ne * 4);
            for (i = 0; i < ne; i++) {
                float want = (float)((double)w[i] * (double)gv[i % n]);
                uint32_t x, y;
                memcpy(&x, &want, 4);
                memcpy(&y, &wo[i], 4);
                if (x == y)
                    r.bit_exact++;
                else if (x - y == 1 || y - x == 1)
                    r.ulp1++;
                else
                    r.worse++;
            }
        }
    }
    r.rest_ok = 1;
    for (i = 0; i < sin; i++)
        if (!mask[i] && a[i] != b[i])
            r.rest_ok = 0;
    r.consumers_ok = r.ulp1 == 0 && r.worse == 0;
    free(mask);
    free(a);
    free(b);
    gguf_close(g);
    return r;
}

/* fold m (written to <tag>.in.gguf) and check everything; exp_* < 0: skip */
static void run_case(const char *tag, model *m, int exp_folded, int exp_linear, int exp_skipped)
{
    char in[512], out[512];
    llmx_fold_report rep;
    eplan ep[2 * 64 + 1];
    int np, nlin, rc;
    vres v;

    snprintf(in, sizeof(in), "%s", path_in(tag));
    strcat(in, ".in.gguf");
    snprintf(out, sizeof(out), "%s", path_in(tag));
    strcat(out, ".out.gguf");
    remove(out);
    write_gguf(m, in);
    np = expected(m, ep, &nlin);
    log_lines = log_bad = 0;
    rc = llmx_fold_gguf(in, out, &rep, log_cb, NULL);
    check(rc == 0 && file_exists(out) && !rep.refused && strcmp(rep.arch, m->arch) == 0 &&
          rep.n_layers == (int)m->L,
          "%s: fold rc %d, arch %s, %d layers", tag, rc, rep.arch, rep.n_layers);
    check(rep.norms_folded == np && rep.linears_folded == nlin &&
          (exp_folded < 0 || rep.norms_folded == exp_folded) &&
          (exp_linear < 0 || rep.linears_folded == exp_linear) &&
          (exp_skipped < 0 || rep.norms_skipped == exp_skipped),
          "%s: report norms_folded %d linears_folded %d norms_skipped %d (expected %d/%d/%d)", tag,
          rep.norms_folded, rep.linears_folded, rep.norms_skipped, exp_folded, exp_linear, exp_skipped);
    {
        int k, nn = 0;
        size_t ln;
        for (k = 0; k < m->n; k++) {
            ln = strlen(m->t[k].name);
            if (ln >= 12 && strcmp(m->t[k].name + ln - 12, "_norm.weight") == 0)
                nn++;
        }
        check(rep.norms_folded + rep.norms_skipped == nn,
              "%s: norms_folded + norms_skipped == %d *_norm.weight tensors in the file", tag, nn);
    }
    v = verify(in, out, ep, np);
    check(v.consumers_ok && v.ones_ok && v.rest_ok,
          "%s: W' == (float)(W*g) bit-exact for %llu weights (1-ulp %llu, worse %llu), norms 1.0, other bytes identical",
          tag, (unsigned long long)v.bit_exact, (unsigned long long)v.ulp1, (unsigned long long)v.worse);
    check(log_lines > 0 && log_bad == 0 && no_temp_left(), "%s: %d log lines, no temporary file left", tag,
          log_lines);
    remove(in);
    remove(out);
}

static const layout L_llama = { "llama", 3, 96, 96, 32, 160, 50, 0, 0, 0, 0, 0, GGML_TYPE_F32 };

static void test_archs(void)
{
    model m;
    layout ly;

    printf("== supported architectures, all-F32 ==\n");
    rng_state = 11;
    ly = L_llama;
    build(&m, &ly);
    log_echo = 1;
    run_case("llama_tied", &m, 6, 15, 1);
    log_echo = 0;
    free_model(&m);

    ly.arch = "mistral";
    ly.untied = 1;
    build(&m, &ly);
    run_case("mistral_untied", &m, 7, 16, 0);
    free_model(&m);

    ly.arch = "qwen2";
    ly.bias = 1;
    ly.L = 2;
    build(&m, &ly);
    run_case("qwen2_bias_untied", &m, 5, 11, 0);
    free_model(&m);

    ly = L_llama;
    ly.arch = "qwen3";
    ly.qk_norm = 1;
    ly.L = 2;
    build(&m, &ly);
    run_case("qwen3_qknorm", &m, 4, 10, 1 + 4);
    free_model(&m);

    ly = L_llama;
    ly.arch = "phi3";
    ly.fused = 1;
    ly.L = 2;
    build(&m, &ly);
    log_echo = 1;
    run_case("phi3_fused", &m, 4, 4, 1);
    log_echo = 0;
    free_model(&m);

    ly.untied = 1;
    build(&m, &ly);
    run_case("phi3_fused_untied", &m, 5, 5, 0);
    free_model(&m);

    /* E not a multiple of anything nice, one layer, big head streamed in
     * several 1 MiB blocks (4099 rows x 77 floats = 1.26 MB) */
    ly = L_llama;
    ly.E = 77;
    ly.QD = 77;
    ly.KD = 11;
    ly.FF = 33;
    ly.V = 4099;
    ly.L = 1;
    ly.untied = 1;
    build(&m, &ly);
    run_case("llama_E77_bighead", &m, 3, 6, 0);
    free_model(&m);

    /* L = 0 (degenerate but legal): only the head */
    ly = L_llama;
    ly.L = 0;
    ly.untied = 1;
    build(&m, &ly);
    run_case("llama_L0", &m, 1, 1, 0);
    free_model(&m);
}

static void test_mixed(void)
{
    model m;
    layout ly = L_llama;
    tdef *t;

    printf("== mixed types / shapes: all-or-nothing per norm ==\n");
    rng_state = 12;
    /* layer 0: attn_k is F16 -> attn_norm.0 skipped, attn_q/v untouched;
     * layer 1: ffn_up is BF16 -> ffn_norm.1 skipped, ffn_gate untouched */
    ly.untied = 1;
    build(&m, &ly);
    retype(&m, "blk.0.attn_k.weight", GGML_TYPE_F16, 0);
    retype(&m, "blk.1.ffn_up.weight", GGML_TYPE_BF16, 0);
    log_echo = 1;
    run_case("llama_mixed_f16_bf16", &m, 5, 11, 2);
    log_echo = 0;
    free_model(&m);

    /* quantised consumers (Q4_K, E = 256): nothing eligible -> plain copy */
    ly = L_llama;
    ly.E = 256;
    ly.QD = 256;
    ly.KD = 256;
    ly.FF = 256;
    ly.L = 2;
    ly.untied = 1;
    ly.wtype = GGML_TYPE_Q4_K;
    build(&m, &ly);
    run_case("llama_q4k_plain_copy", &m, 0, 0, 5);
    free_model(&m);

    /* F32 model whose output.weight alone is Q6_K: head norm skipped only */
    ly.wtype = GGML_TYPE_F32;
    build(&m, &ly);
    retype(&m, "output.weight", GGML_TYPE_Q6_K, 0);
    run_case("llama_q6k_head", &m, 4, 10, 1);
    free_model(&m);

    /* wrong shapes: attn_norm.0 of length E-1, attn_q.1 with dims[0] = E+1,
     * ffn_norm.1 2-D; norm with a NaN (ffn_norm.0); all-ones norm (attn_norm.2) */
    ly = L_llama;
    build(&m, &ly);
    t = find_t(&m, "blk.0.attn_norm.weight");
    t->d0 = ly.E - 1;
    t->nbytes = (ly.E - 1) * 4;
    retype(&m, "blk.1.attn_q.weight", GGML_TYPE_F32, ly.E + 1);
    t = find_t(&m, "blk.1.ffn_norm.weight");
    t->nd = 2;
    t->d0 = ly.E;
    t->d1 = 1;
    ((float *)find_t(&m, "blk.0.ffn_norm.weight")->data)[5] = NAN;
    {
        float *g = (float *)find_t(&m, "blk.2.attn_norm.weight")->data;
        uint32_t k;
        for (k = 0; k < ly.E; k++)
            g[k] = 1.0f;
    }
    log_echo = 1;
    run_case("llama_bad_shapes", &m, 1, 2, 6);
    log_echo = 0;
    free_model(&m);

    /* missing consumer (no attn_v.0) and ambiguous extra fused tensor (layer 1) */
    build(&m, &ly);
    t = find_t(&m, "blk.0.attn_v.weight");
    free(t->data);
    *t = m.t[--m.n];
    add_t(&m, "blk.1.attn_qkv.weight", GGML_TYPE_F32, 2, ly.E, 3 * ly.QD, K_W);
    run_case("llama_missing_ambiguous", &m, 4, 9, 3);
    free_model(&m);

    /* F16 norm tensor is never folded */
    build(&m, &ly);
    retype(&m, "blk.2.ffn_norm.weight", GGML_TYPE_F16, 0);
    run_case("llama_f16_norm", &m, 5, 13, 2);
    free_model(&m);

    /* 3-D consumer [E, KD, 1] (same bytes as the 2-D matrix): not a plain
     * matrix, so attn_norm.1 and all its consumers stay untouched */
    build(&m, &ly);
    t = find_t(&m, "blk.1.attn_k.weight");
    t->nd = 3;
    t->d2 = 1;
    log_echo = 1;
    run_case("llama_3d_consumer", &m, 5, 12, 2);
    log_echo = 0;
    free_model(&m);
}

/* Tensor payloads at explicit offsets (overlap checks).  A minimal llama
 * without layers: output_norm.weight [E] folds into output.weight [E, 4];
 * token_embd.weight [E, 4]; E = 8 (32-byte norm, 128-byte matrices). */
static void ov_model(model *m)
{
    memset(m, 0, sizeof(*m));
    snprintf(m->arch, sizeof(m->arch), "llama");
    m->has_arch = m->has_blocks = 1;
    m->L = 0;
    m->E = 8;
    m->explicit_off = 1;
}

static tdef *ov_add(model *m, const char *name, uint32_t type, uint32_t nd, uint64_t d0, uint64_t d1,
                    int kind, uint64_t off)
{
    tdef *t = add_t(m, name, type, nd, d0, d1, kind);
    t->off = off;
    return t;
}

/* fold must refuse: rc -1, not refused as an architecture, no output file,
 * no temporary file, input unchanged */
static void ov_refused(const char *what, model *m)
{
    char in[512], out[512];
    llmx_fold_report rep;
    uint64_t s0 = 0, s1 = 0;
    uint8_t *x0, *x1;
    int rc;

    snprintf(in, sizeof(in), "%s", path_in("ov.in.gguf"));
    snprintf(out, sizeof(out), "%s", path_in("ov.out.gguf"));
    remove(out);
    write_gguf(m, in);
    x0 = slurp(in, &s0);
    log_lines = log_bad = 0;
    log_echo = 1;
    rc = llmx_fold_gguf(in, out, &rep, log_cb, NULL);
    log_echo = 0;
    x1 = slurp(in, &s1);
    check(rc == -1 && !rep.refused && !file_exists(out) && no_temp_left() && x0 && x1 && s0 == s1 &&
          memcmp(x0, x1, (size_t)s0) == 0,
          "%s -> rc %d, no output file, input unchanged", what, rc);
    free(x0);
    free(x1);
    remove(in);
    remove(out);
}

static void test_overlap(void)
{
    model m;

    printf("== overlapping tensor payloads ==\n");
    rng_state = 16;
    /* (a) a long unpatched tensor [0,512) covers a short one [32,64) and
     * then the folded norm [96,128) and its consumer [128,256): the short
     * span in between ends before the norm starts */
    ov_model(&m);
    ov_add(&m, "alias.view", GGML_TYPE_F32, 1, 128, 0, K_W, 0);
    ov_add(&m, "small.t", GGML_TYPE_F32, 1, 8, 0, K_W, 32);
    ov_add(&m, "output_norm.weight", GGML_TYPE_F32, 1, 8, 0, K_NORM, 96);
    ov_add(&m, "output.weight", GGML_TYPE_F32, 2, 8, 4, K_W, 128);
    ov_add(&m, "token_embd.weight", GGML_TYPE_F32, 2, 8, 4, K_W, 512);
    ov_refused("unpatched tensor covering a short tensor and the folded norm + consumer", &m);
    free_model(&m);

    /* (b) the same with a zero-length tensor (Q4_K of 8 elements = 0 bytes)
     * in between instead of the short one */
    ov_model(&m);
    ov_add(&m, "alias.view", GGML_TYPE_F32, 1, 128, 0, K_W, 0);
    ov_add(&m, "empty.q4k", GGML_TYPE_Q4_K, 1, 8, 0, K_W, 64);
    ov_add(&m, "output_norm.weight", GGML_TYPE_F32, 1, 8, 0, K_NORM, 96);
    ov_add(&m, "output.weight", GGML_TYPE_F32, 2, 8, 4, K_W, 128);
    ov_add(&m, "token_embd.weight", GGML_TYPE_F32, 2, 8, 4, K_W, 512);
    ov_refused("unpatched tensor covering a zero-length tensor and the folded norm + consumer", &m);
    free_model(&m);

    /* (c) token_embd.weight [0,128) aliases the folded norm [0,32) */
    ov_model(&m);
    ov_add(&m, "token_embd.weight", GGML_TYPE_F32, 2, 8, 4, K_W, 0);
    ov_add(&m, "output_norm.weight", GGML_TYPE_F32, 1, 8, 0, K_NORM, 0);
    ov_add(&m, "output.weight", GGML_TYPE_F32, 2, 8, 4, K_W, 128);
    ov_refused("token_embd aliasing the folded norm", &m);
    free_model(&m);

    /* (d) the consumer starts inside the norm (two patched spans overlap) */
    ov_model(&m);
    ov_add(&m, "output_norm.weight", GGML_TYPE_F32, 1, 8, 0, K_NORM, 0);
    ov_add(&m, "output.weight", GGML_TYPE_F32, 2, 8, 4, K_W, 16);
    ov_add(&m, "token_embd.weight", GGML_TYPE_F32, 2, 8, 4, K_W, 160);
    ov_refused("folded norm and its consumer overlapping", &m);
    free_model(&m);

    /* (e) an unpatched tensor starts inside the folded norm: token_embd.weight
     * at 16 against the norm [0,32) (the later-starting span is the unpatched
     * one, so only the "unpatched span starts before the largest patched
     * end" condition of the sweep sees it) */
    ov_model(&m);
    ov_add(&m, "output_norm.weight", GGML_TYPE_F32, 1, 8, 0, K_NORM, 0);
    ov_add(&m, "token_embd.weight", GGML_TYPE_F32, 2, 8, 4, K_W, 16);
    ov_add(&m, "output.weight", GGML_TYPE_F32, 2, 8, 4, K_W, 160);
    ov_refused("unpatched tensor starting inside the folded norm", &m);
    free_model(&m);

    /* (f) an unpatched tensor lies wholly inside the consumer: small.t
     * [160,192) inside output.weight [128,256) */
    ov_model(&m);
    ov_add(&m, "output_norm.weight", GGML_TYPE_F32, 1, 8, 0, K_NORM, 96);
    ov_add(&m, "output.weight", GGML_TYPE_F32, 2, 8, 4, K_W, 128);
    ov_add(&m, "small.t", GGML_TYPE_F32, 1, 8, 0, K_W, 160);
    ov_add(&m, "token_embd.weight", GGML_TYPE_F32, 2, 8, 4, K_W, 512);
    ov_refused("unpatched tensor wholly inside the folded consumer", &m);
    free_model(&m);

    /* positive: adjacent spans without gaps (end == next start), a
     * zero-length tensor at a patched boundary and inside the consumer,
     * and two unpatched tensors overlapping each other: all foldable */
    ov_model(&m);
    ov_add(&m, "output_norm.weight", GGML_TYPE_F32, 1, 8, 0, K_NORM, 0);
    ov_add(&m, "output.weight", GGML_TYPE_F32, 2, 8, 4, K_W, 32);
    ov_add(&m, "token_embd.weight", GGML_TYPE_F32, 2, 8, 4, K_W, 160);
    ov_add(&m, "empty.a", GGML_TYPE_Q4_K, 1, 8, 0, K_W, 32);
    ov_add(&m, "empty.b", GGML_TYPE_Q4_K, 1, 8, 0, K_W, 64);
    ov_add(&m, "alias.a", GGML_TYPE_F32, 1, 32, 0, K_W, 288);
    ov_add(&m, "alias.b", GGML_TYPE_F32, 1, 8, 0, K_W, 320);
    run_case("ov_adjacent", &m, 1, 1, 0);
    free_model(&m);
}

static void test_idempotent(void)
{
    model m;
    layout ly = L_llama;
    llmx_fold_report r1, r2;
    char *a = path_in("idem.a.gguf"), *b = path_in("idem.b.gguf"), *c = path_in("idem.c.gguf");
    uint64_t sb = 0, sc = 0;
    uint8_t *xb, *xc;
    int rc1, rc2;

    printf("== idempotence ==\n");
    rng_state = 13;
    ly.untied = 1;
    build(&m, &ly);
    write_gguf(&m, a);
    rc1 = llmx_fold_gguf(a, b, &r1, log_cb, NULL);
    rc2 = llmx_fold_gguf(b, c, &r2, log_cb, NULL);
    xb = slurp(b, &sb);
    xc = slurp(c, &sc);
    check(rc1 == 0 && rc2 == 0 && r1.norms_folded == 7 && r2.norms_folded == 0 && r2.linears_folded == 0 &&
          r2.norms_skipped == 7 && xb && xc && sb == sc && memcmp(xb, xc, (size_t)sb) == 0,
          "folding an already folded file: report %d/%d/%d, output byte-identical to its input",
          r2.norms_folded, r2.linears_folded, r2.norms_skipped);
    free(xb);
    free(xc);
    remove(a);
    remove(b);
    remove(c);
    free_model(&m);
}

static void test_refused(void)
{
    static const char *archs[] = { "gemma", "gemma2", "gemma4", "qwen35", "bert" };
    model m;
    layout ly = L_llama;
    llmx_fold_report rep;
    char *in = path_in("ref.in.gguf"), *out = path_in("ref.out.gguf");
    size_t i;

    printf("== refused architectures ==\n");
    rng_state = 14;
    for (i = 0; i < sizeof(archs) / sizeof(archs[0]); i++) {
        int rc;
        ly.arch = archs[i];
        ly.post = strcmp(archs[i], "gemma2") == 0;
        build(&m, &ly);
        write_gguf(&m, in);
        remove(out);
        log_lines = 0;
        log_echo = i == 0;
        rc = llmx_fold_gguf(in, out, &rep, log_cb, NULL);
        log_echo = 0;
        check(rc == -1 && rep.refused == 1 && strcmp(rep.arch, archs[i]) == 0 && !file_exists(out) &&
              rep.norms_folded == 0 && log_lines == 1 && no_temp_left(),
              "%s refused: rc %d, refused %d, no output file", archs[i], rc, rep.refused);
        free_model(&m);
    }
    /* missing general.architecture */
    ly = L_llama;
    build(&m, &ly);
    m.has_arch = 0;
    write_gguf(&m, in);
    check(llmx_fold_gguf(in, out, &rep, log_cb, NULL) == -1 && rep.refused == 1 && rep.arch[0] == 0 &&
          !file_exists(out), "missing general.architecture refused, no output file");
    free_model(&m);
    /* refused does not clobber an existing out_path */
    {
        FILE *f = fopen(out, "wb");
        uint64_t n = 0;
        uint8_t *x;
        fputs("old", f);
        fclose(f);
        ly.arch = "gemma";
        build(&m, &ly);
        write_gguf(&m, in);
        llmx_fold_gguf(in, out, &rep, NULL, NULL);
        x = slurp(out, &n);
        check(x && n == 3 && memcmp(x, "old", 3) == 0, "refusal leaves an existing out_path untouched");
        free(x);
        free_model(&m);
    }
    remove(in);
    remove(out);
}

static void test_errors(void)
{
    model m;
    layout ly = L_llama;
    llmx_fold_report rep;
    char in[512], out[512], lnk[512];
    uint64_t s0 = 0, s1 = 0;
    uint8_t *x0, *x1;
    int rc;

    printf("== error paths ==\n");
    snprintf(in, sizeof(in), "%s", path_in("err.in.gguf"));
    snprintf(out, sizeof(out), "%s", path_in("err.out.gguf"));
    snprintf(lnk, sizeof(lnk), "%s", path_in("err.link.gguf"));
    rng_state = 15;
    build(&m, &ly);
    write_gguf(&m, in);
    x0 = slurp(in, &s0);
    remove(out);

    check(llmx_fold_gguf(in, in, &rep, log_cb, NULL) == -1 && !rep.refused, "in_path == out_path -> -1");
    remove(lnk);
    rc = link(in, lnk);
    check(rc == 0 && llmx_fold_gguf(in, lnk, &rep, log_cb, NULL) == -1, "out_path hard link to in_path -> -1");
    remove(lnk);
    /* relative target: resolved from the link's directory (= workdir), so
     * this holds for any workdir, relative or absolute */
    rc = symlink("err.in.gguf", lnk);
    check(rc == 0 && llmx_fold_gguf(in, lnk, &rep, log_cb, NULL) == -1, "out_path symlink to in_path -> -1");
    remove(lnk);
    {
        char rel[600];
        snprintf(rel, sizeof(rel), "%s/./err.in.gguf", workdir);
        check(llmx_fold_gguf(in, rel, &rep, log_cb, NULL) == -1, "same file through another spelling -> -1");
    }
    x1 = slurp(in, &s1);
    check(x0 && x1 && s0 == s1 && memcmp(x0, x1, (size_t)s0) == 0 && no_temp_left(),
          "input unchanged after the refusals");
    free(x1);
    check(llmx_fold_gguf(NULL, out, &rep, log_cb, NULL) == -1 && llmx_fold_gguf(in, NULL, &rep, log_cb, NULL) == -1 &&
          llmx_fold_gguf("", out, &rep, log_cb, NULL) == -1, "NULL / empty paths -> -1");
    check(llmx_fold_gguf(path_in("does_not_exist.gguf"), out, &rep, log_cb, NULL) == -1 && !file_exists(out),
          "missing input -> -1, no output");
    /* not writable destination directory */
    check(llmx_fold_gguf(in, path_in("no_such_dir/x.gguf"), &rep, log_cb, NULL) == -1 && no_temp_left(),
          "output directory missing -> -1");
    /* NULL report and NULL log are accepted */
    rc = llmx_fold_gguf(in, out, NULL, NULL, NULL);
    check(rc == 0 && file_exists(out), "NULL report / NULL log accepted");
    remove(out);

    /* truncated file: gguf_open succeeds (header intact) but payloads are cut */
    {
        FILE *f = fopen(in, "wb");
        fwrite(x0, 1, (size_t)(s0 - 1000), f);
        fclose(f);
        rc = llmx_fold_gguf(in, out, &rep, log_cb, NULL);
        check(rc == -1 && !file_exists(out) && no_temp_left(), "truncated GGUF -> -1, no output");
        f = fopen(in, "wb");
        fwrite(x0, 1, 100, f);
        fclose(f);
        rc = llmx_fold_gguf(in, out, &rep, log_cb, NULL);
        check(rc == -1 && !file_exists(out), "corrupt header -> -1, no output");
    }
    free(x0);
    /* missing block_count */
    m.has_blocks = 0;
    write_gguf(&m, in);
    check(llmx_fold_gguf(in, out, &rep, log_cb, NULL) == -1 && !file_exists(out) && !rep.refused,
          "missing <arch>.block_count -> -1");
    m.has_blocks = 1;
    /* block_count that cannot be real: above the fixed bound, or more
     * layers than tensors in the file (crafted headers; bounded work) */
    {
        static const uint32_t bad_l[3] = { 4097, 65536, 30 };
        int k;
        check(m.n == 29, "error model has %d tensors (want 29)", m.n);
        for (k = 0; k < 3; k++) {
            m.L = bad_l[k];
            write_gguf(&m, in);
            log_echo = k == 0;
            check(llmx_fold_gguf(in, out, &rep, log_cb, NULL) == -1 && !file_exists(out) && !rep.refused,
                  "block_count %u (file has %d tensors) -> -1, no output", bad_l[k], m.n);
            log_echo = 0;
            remove(out);
        }
        m.L = ly.L;
    }
    /* duplicate tensor name */
    {
        tdef *t = find_t(&m, "blk.0.attn_q.weight");
        add_t(&m, "blk.0.attn_q.weight", GGML_TYPE_F32, 2, t->d0, t->d1, K_W);
        write_gguf(&m, in);
        check(llmx_fold_gguf(in, out, &rep, log_cb, NULL) == -1 && !file_exists(out),
              "duplicate tensor name -> -1");
        free(m.t[--m.n].data);
    }
    /* product overflowing f32: all-or-nothing violated -> error, old out kept */
    {
        FILE *f;
        uint64_t n = 0;
        uint8_t *x;
        ((float *)find_t(&m, "blk.2.ffn_up.weight")->data)[7] = 3e38f;
        {
            float *g = (float *)find_t(&m, "blk.2.ffn_norm.weight")->data;
            g[7] = 4.0f;
        }
        write_gguf(&m, in);
        f = fopen(out, "wb");
        fputs("previous", f);
        fclose(f);
        rc = llmx_fold_gguf(in, out, &rep, log_cb, NULL);
        x = slurp(out, &n);
        check(rc == -1 && x && n == 8 && memcmp(x, "previous", 8) == 0 && no_temp_left(),
              "f32 overflow of W*g -> -1, partial output removed, existing out_path kept");
        free(x);
    }
    /* success replaces an existing out_path */
    ((float *)find_t(&m, "blk.2.ffn_up.weight")->data)[7] = 0.5f;
    write_gguf(&m, in);
    rc = llmx_fold_gguf(in, out, &rep, log_cb, NULL);
    {
        uint64_t n = 0;
        uint8_t *x = slurp(out, &n), *y = slurp(in, &s0);
        check(rc == 0 && x && n == s0 && n > 8, "successful fold replaces an existing out_path");
        free(x);
        free(y);
    }
    remove(in);
    remove(out);
    free_model(&m);
}

int main(int argc, char **argv)
{
    setvbuf(stdout, NULL, _IOLBF, 0);
    if (argc > 1)
        workdir = argv[1];
    test_archs();
    test_mixed();
    test_idempotent();
    test_refused();
    test_errors();
    test_overlap();
    check(no_temp_left(), "work directory has no temporary file of the tool");
    printf("fold: %d passed, %d failed\n", n_pass, n_fail);
    return n_fail ? 1 : 0;
}
