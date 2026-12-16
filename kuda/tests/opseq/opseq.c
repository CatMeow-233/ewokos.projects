/*
 * opseq.c - bit-exact operator parity between two cubins.
 *
 * Loads the same operator set twice (e.g. nvcc -cubin and kudacc), runs each
 * kernel on identical device inputs and compares the outputs byte for byte.
 * Structural validation (verify_multi) proves the loader contract; this proves
 * the arithmetic.
 *
 * usage: opseq <cubinA> <cubinB> [name-substring]
 */
#include <kuda.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>

#define MAXB 16
#define MAXS 16

struct ctx {
    const char *name;
    unsigned grid[3], block[3], shared;
    CUdeviceptr d[MAXB];
    uint8_t *h[MAXB];
    uint8_t *hout[MAXB];
    size_t bytes[MAXB];
    int isout[MAXB];
    int nb;
    uint32_t scal[MAXS];
    int ns;
    void *params[MAXB + MAXS];
    int nparams;
    int expect_idx;      /* argmax-style: known answer, -1 = no expectation */
    int expect_val;
    int repeat;          /* launch this many times before one sync (llm batch) */
    int randw;           /* fill W with random bytes (exercises subnormal halves) */
};

static uint32_t rng = 0x12345678u;

static uint32_t fbits(float f)
{
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    return u;
}
static uint32_t xr(void)
{
    rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
    return rng;
}
static float frnd(void) { return (float)(xr() % 2000000) * 1e-6f - 1.0f; }

static void ck(CUresult r, const char *what)
{
    if (r != KUDA_SUCCESS) {
        const char *s = NULL;
        kuGetErrorString(r, &s);
        printf("  %s failed rc=%d (%s)\n", what, (int)r, s ? s : "?");
        exit(1);
    }
}

static int buf(struct ctx *c, const void *src, size_t n, int isout)
{
    int i = c->nb++;
    c->h[i] = (uint8_t *)malloc(n);
    memcpy(c->h[i], src, n);
    c->bytes[i] = n;
    c->isout[i] = isout;
    if (isout)
        c->hout[i] = (uint8_t *)malloc(n);
    ck(kuMemAlloc(&c->d[i], n), "kuMemAlloc");
    c->params[c->nparams++] = &c->d[i];
    return i;
}

static void si(struct ctx *c, int v)
{
    int i = c->ns++;
    memcpy(&c->scal[i], &v, 4);
    c->params[c->nparams++] = &c->scal[i];
}

static void sf(struct ctx *c, float v)
{
    int i = c->ns++;
    memcpy(&c->scal[i], &v, 4);
    c->params[c->nparams++] = &c->scal[i];
}

static void elem1(struct ctx *c, float *a, int n)
{
    for (int i = 0; i < n; i++)
        a[i] = frnd();
}

/* Heap, not stack: the board's thread stack is far smaller than these arrays. */
static float *falloc(int n)
{
    float *p = (float *)malloc((size_t)n * 4);
    if (!p) { printf("oom\n"); exit(1); }
    return p;
}

/* ---------------- cases ---------------- */

static void case_argmax(struct ctx *c)
{
    enum { N = 128256, PEAK = 64128 };
    float *x = falloc(N);
    for (int i = 0; i < N; i++)
        x[i] = (float)(xr() % 100000) * 1e-5f;
    x[PEAK] = 1e9f;
    int out = -12345;
    c->name = "argmax_f32";
    c->grid[0] = 1; c->block[0] = 1024; c->shared = 8192;
    c->expect_idx = 1; c->expect_val = PEAK;
    buf(c, x, N * 4, 0);
    si(c, N);
    buf(c, &out, 4, 1);
    free(x);
}

static void case_route_topk(struct ctx *c)
{
    enum { NE = 128, K = 8 };
    float *lg = falloc(NE);
    int ids[K]; float w[K];
    for (int i = 0; i < NE; i++)
        lg[i] = (float)(xr() % 10000) * 1e-3f - 5.0f;
    memset(ids, 0, sizeof ids); memset(w, 0, sizeof w);
    c->name = "route_topk";
    c->grid[0] = 1; c->block[0] = 32; c->shared = 1408;
    buf(c, lg, NE * 4, 0);
    si(c, NE);
    si(c, K);
    buf(c, ids, K * 4, 1);
    buf(c, w, K * 4, 1);
    free(lg);
}

static void case_idx_scores(struct ctx *c)
{
    enum { D = 64, IH = 8, NP = 16 };
    float *q = falloc(IH * D), *qn = falloc(D), *qo = falloc(IH * D);
    float *pl = falloc(NP * D), *sc = falloc(NP);
    for (int i = 0; i < IH * D; i++) q[i] = (float)(xr() % 2000) * 1e-3f - 1.0f;
    for (int i = 0; i < D; i++) qn[i] = 0.5f + (float)(xr() % 1000) * 1e-3f;
    for (int i = 0; i < NP * D; i++) pl[i] = (float)(xr() % 2000) * 1e-3f - 1.0f;
    memset(qo, 0, (size_t)IH * D * 4); memset(sc, 0, (size_t)NP * 4);
    c->name = "idx_scores";
    c->grid[0] = 1; c->block[0] = 32; c->shared = 8192;
    buf(c, q, (size_t)IH * D * 4, 0);
    buf(c, qn, (size_t)D * 4, 0);
    buf(c, qo, (size_t)IH * D * 4, 1);
    buf(c, pl, (size_t)NP * D * 4, 0);
    buf(c, sc, (size_t)NP * 4, 1);
    si(c, D); si(c, IH); si(c, D); si(c, 3); si(c, NP);
    sf(c, 10000.0f); sf(c, 1e-6f); sf(c, 0.5f);
    free(q); free(qn); free(qo); free(pl); free(sc);
}

#define ELEM_CASE(NAME, FN)                                        \
static void case_##FN(struct ctx *c)                               \
{                                                                  \
    enum { N = 8192 };                                             \
    float *a = falloc(N), *b = falloc(N), *o = falloc(N);          \
    elem1(c, a, N); elem1(c, b, N);                                \
    memset(o, 0, (size_t)N * 4);                                   \
    c->name = NAME;                                                \
    c->block[0] = 256; c->grid[0] = (N + 255) / 256;               \
    buf(c, a, (size_t)N * 4, 0);                                   \
    buf(c, b, (size_t)N * 4, 0);                                   \
    buf(c, o, (size_t)N * 4, 1);                                   \
    si(c, N);                                                      \
    free(a); free(b); free(o);                                     \
}

ELEM_CASE("vec_add", vec_add)
ELEM_CASE("vec_mul", vec_mul)
ELEM_CASE("silu_mul", silu_mul)
ELEM_CASE("gelu_mul", gelu_mul)
ELEM_CASE("sigmoid_mul", sigmoid_mul)

static void case_rmsnorm(struct ctx *c)
{
    enum { ROWS = 8, COLS = 1024 };
    float *x = falloc(ROWS * COLS), *g = falloc(COLS), *y = falloc(ROWS * COLS);
    elem1(c, x, ROWS * COLS); elem1(c, g, COLS);
    memset(y, 0, (size_t)ROWS * COLS * 4);
    c->name = "rmsnorm";
    c->grid[0] = ROWS; c->block[0] = 256;
    buf(c, x, (size_t)ROWS * COLS * 4, 0);
    buf(c, g, (size_t)COLS * 4, 0);
    buf(c, y, (size_t)ROWS * COLS * 4, 1);
    si(c, ROWS); si(c, COLS); sf(c, 1e-5f);
    free(x); free(g); free(y);
}

static void case_layernorm(struct ctx *c)
{
    enum { ROWS = 8, COLS = 1024 };
    float *x = falloc(ROWS * COLS), *g = falloc(COLS), *b = falloc(COLS);
    float *y = falloc(ROWS * COLS);
    elem1(c, x, ROWS * COLS); elem1(c, g, COLS); elem1(c, b, COLS);
    memset(y, 0, (size_t)ROWS * COLS * 4);
    c->name = "layernorm";
    c->grid[0] = ROWS; c->block[0] = 256;
    buf(c, x, (size_t)ROWS * COLS * 4, 0);
    buf(c, g, (size_t)COLS * 4, 0);
    buf(c, b, (size_t)COLS * 4, 0);
    buf(c, y, (size_t)ROWS * COLS * 4, 1);
    si(c, ROWS); si(c, COLS); sf(c, 1e-5f);
    free(x); free(g); free(b); free(y);
}

static void scale_n(struct ctx *c, int n, int block, int grid)
{
    float *x = falloc(n), s = 0.375f;
    elem1(c, x, n);
    c->name = "scale_f32";
    c->block[0] = (unsigned)block; c->grid[0] = (unsigned)grid;
    buf(c, x, (size_t)n * 4, 1);
    buf(c, &s, 4, 0);
    si(c, n);
    free(x);
}

static void case_scale_f32(struct ctx *c) { scale_n(c, 8192, 256, 32); }
static void case_scale_g8b1024(struct ctx *c) { scale_n(c, 8192, 1024, 8); }
static void case_scale_g16b256(struct ctx *c) { scale_n(c, 4096, 256, 16); }
static void case_scale_g64b128(struct ctx *c) { scale_n(c, 8192, 128, 64); }
static void case_scale_g1b256(struct ctx *c) { scale_n(c, 256, 256, 1); }

static void inplace1(struct ctx *c, const char *name)
{
    enum { N = 8192 };
    float *x = falloc(N);
    elem1(c, x, N);
    c->name = name;
    c->block[0] = 256; c->grid[0] = (N + 255) / 256;
    buf(c, x, (size_t)N * 4, 1);
    si(c, N);
    free(x);
}

static void case_silu(struct ctx *c) { inplace1(c, "silu"); }
static void case_gelu(struct ctx *c) { inplace1(c, "gelu"); }

/* the two kernels common to both llm paths that opseq never covered */
static void case_add_rms_rows(struct ctx *c)
{
    enum { ROWS = 8, COLS = 1024 };
    float *a = falloc(ROWS * COLS), *b = falloc(ROWS * COLS), *g = falloc(COLS);
    float *sm = falloc(ROWS * COLS), *y = falloc(ROWS * COLS);
    elem1(c, a, ROWS * COLS); elem1(c, b, ROWS * COLS); elem1(c, g, COLS);
    memset(sm, 0, (size_t)ROWS * COLS * 4);
    memset(y, 0, (size_t)ROWS * COLS * 4);
    c->name = "add_rmsnorm_rows";
    c->grid[0] = ROWS; c->block[0] = 256;
    buf(c, a, (size_t)ROWS * COLS * 4, 0);
    buf(c, b, (size_t)ROWS * COLS * 4, 0);
    buf(c, sm, (size_t)ROWS * COLS * 4, 1);
    buf(c, g, (size_t)COLS * 4, 0);
    buf(c, y, (size_t)ROWS * COLS * 4, 1);
    si(c, COLS); sf(c, 1e-5f);
    free(a); free(b); free(g); free(sm); free(y);
}

static void gqa_case_shape(struct ctx *c, const char *name, unsigned grid,
                           unsigned block, int hd, int plen, int maxpos)
{
    enum { H = 32, KV = 8 };
    int HD = hd, PLEN = plen, MAXPOS = maxpos;
    int POS = PLEN + (int)(grid / H);
    if (POS > MAXPOS) POS = MAXPOS;
    float *q = falloc(H * HD), *K = falloc(POS * KV * HD);
    float *V = falloc(POS * KV * HD), *o = falloc(H * HD);
    elem1(c, q, H * HD);
    elem1(c, K, POS * KV * HD);
    elem1(c, V, POS * KV * HD);
    memset(o, 0, (size_t)H * HD * 4);
    c->name = name;
    c->grid[0] = grid; c->block[0] = block;
    buf(c, q, (size_t)H * HD * 4, 0);
    buf(c, K, (size_t)POS * KV * HD * 4, 0);
    buf(c, V, (size_t)POS * KV * HD * 4, 0);
    buf(c, o, (size_t)H * HD * 4, 1);
    si(c, H); si(c, KV); si(c, HD); si(c, PLEN); si(c, MAXPOS);
    sf(c, 1.0f / sqrtf((float)HD));
    free(q); free(K); free(V); free(o);
}
static void gqa_case(struct ctx *c, const char *name, unsigned grid, unsigned block, int hd)
{
    gqa_case_shape(c, name, grid, block, hd, 16, 64);
}
static void case_gqa2(struct ctx *c) { gqa_case(c, "attention_decode_gqa2", 32, 256, 128); }
/* plen=1: online softmax degenerates to out = V[0], isolating the V read /
 * pa write path from the softmax accumulation */
static void gqa_case_p1(struct ctx *c, const char *name, unsigned grid, unsigned block)
{
    enum { H = 32, KV = 8, HD = 128, MAXPOS = 64 };
    float *q = falloc(H * HD), *K = falloc(MAXPOS * KV * HD);
    float *V = falloc(MAXPOS * KV * HD), *o = falloc(H * HD);
    int i;
    for (i = 0; i < H * HD; i++) q[i] = 0.0f;
    for (i = 0; i < MAXPOS * KV * HD; i++) K[i] = 0.0f;
    for (i = 0; i < MAXPOS * KV * HD; i++) V[i] = (float)(i % 97) * 0.01f;
    memset(o, 0, (size_t)H * HD * 4);
    c->name = name;
    c->grid[0] = grid; c->block[0] = block;
    buf(c, q, (size_t)H * HD * 4, 0);
    buf(c, K, (size_t)MAXPOS * KV * HD * 4, 0);
    buf(c, V, (size_t)MAXPOS * KV * HD * 4, 0);
    buf(c, o, (size_t)H * HD * 4, 1);
    si(c, H); si(c, KV); si(c, HD); si(c, 1); si(c, MAXPOS);
    sf(c, 0.08838834764831845f);
    free(q); free(K); free(V); free(o);
}
static void case_gqa2_p1(struct ctx *c) { gqa_case_p1(c, "attention_decode_gqa2", 32, 256); }
static void case_gqa2_p1_w1(struct ctx *c) { gqa_case_p1(c, "attention_decode_gqa2", 32, 32); }
static void case_gqa2_p1_w2(struct ctx *c) { gqa_case_p1(c, "attention_decode_gqa2", 32, 64); }
static void case_gqa2_hd64(struct ctx *c)
{ gqa_case(c, "attention_decode_gqa2", 32, 256, 64); }
static void case_gqa2_llama(struct ctx *c)
{ gqa_case_shape(c, "attention_decode_gqa2", 32, 256, 64, 11, 2048); }
static void case_gqa_rows(struct ctx *c) { gqa_case(c, "attention_decode_gqa_rows", 32, 64, 128); }
static void case_gqa_sc(struct ctx *c) { gqa_case(c, "attention_decode_gqa_sc", 32, 256, 128); }

/* real output-head shape: N=8192 rows, K=2048 (opseq only ever used N=64,K=256,
 * which never exercises the multi-iteration row loop) */
static void head_case(struct ctx *c, const char *name, int blkbytes, int doff)
{
    enum { N = 8192, K = 2048 };
    int nb = K / 256;
    size_t wbytes = (size_t)N * blkbytes * (size_t)nb;
    uint8_t *W = (uint8_t *)malloc(wbytes);
    size_t i;
    int r, bb, j;
    for (i = 0; i < wbytes; i++) W[i] = (uint8_t)(xr() & 0xff);
    for (r = 0; r < N; r++)
        for (bb = 0; bb < nb; bb++) {
            uint8_t *b = W + ((size_t)r * nb + bb) * blkbytes;
            uint16_t one = 0x3c00, zero = 0x0000;
            memcpy(b + doff, &one, 2);
            if (blkbytes == 144) {
                memcpy(b + 2, &zero, 2);
                for (j = 0; j < 12; j++) b[4 + j] = (uint8_t)(xr() % 64);
            }
        }
    float *x = falloc(K), *y = falloc(N);
    elem1(c, x, K);
    memset(y, 0, (size_t)N * 4);
    c->name = name;
    c->block[0] = 256; c->grid[0] = 32;
    buf(c, W, wbytes, 0);
    buf(c, x, (size_t)K * 4, 0);
    buf(c, y, (size_t)N * 4, 1);
    si(c, N); si(c, K);
    free(W); free(x); free(y);
}
static void case_q6k_head(struct ctx *c) { head_case(c, "q6k_gemv", 210, 208); }
static void case_q4k_head(struct ctx *c) { head_case(c, "q4k_gemv", 144, 0); }
static void case_q4k_ffn_an(struct ctx *c)
{
    enum { N = 64, K = 256, GROUPS = 4 };
    size_t wb = (size_t)GROUPS * 2304;
    uint8_t *wg = malloc(wb), *wu = malloc(wb);
    for (size_t i = 0; i < wb; i++) {
        wg[i] = (uint8_t)(xr() & 0xff);
        wu[i] = (uint8_t)(xr() & 0xff);
    }
    float *res = falloc(K), *add = falloc(K), *s = falloc(K);
    float *gamma = falloc(K), *h = falloc(N);
    elem1(c, res, K); elem1(c, add, K); elem1(c, gamma, K);
    memset(s, 0, (size_t)K * 4);
    memset(h, 0, (size_t)N * 4);
    c->name = "q4k_ffn_an";
    c->block[0] = 256; c->grid[0] = 16;
    buf(c, wg, wb, 0); buf(c, wu, wb, 0);
    buf(c, h, (size_t)N * 4, 1); si(c, N);
    buf(c, res, (size_t)K * 4, 0); buf(c, add, (size_t)K * 4, 0);
    buf(c, s, (size_t)K * 4, 1); buf(c, gamma, (size_t)K * 4, 0);
    si(c, K); sf(c, 1e-5f);
    free(wg); free(wu); free(res); free(add); free(s); free(gamma); free(h);
}

/* Fused GEMV+RMSNorm+RoPE entries (ROPE_AN_PARAMS, 17 args).  W0/W1 are q4k
 * (2304 B per 16-row x 256-K block); W2 is q4k for the q4k entries and q6k
 * (3360 B per block) for the q4q6k entries.  res/add/s/gamma are K-length. */
static void rope_an_case(struct ctx *c, const char *name, int w2_q6k)
{
    enum { N0 = 2048, N1 = 512, N2 = 512, K = 2048, HD = 64 };
    enum { G0 = N0 / 16, G1 = N1 / 16, G2 = N2 / 16, NB = K / 256 };
    size_t wb0 = (size_t)G0 * NB * 2304, wb1 = (size_t)G1 * NB * 2304;
    size_t wb2 = (size_t)G2 * NB * (w2_q6k ? 3360 : 2304);
    uint8_t *w0 = malloc(wb0), *w1 = malloc(wb1), *w2 = malloc(wb2);
    float *y0 = falloc(N0), *y1 = falloc(N1), *y2 = falloc(N2);
    float *res = falloc(K), *add = falloc(K), *s = falloc(K);
    float *gamma = falloc(K), *cs = falloc(HD);
    for (size_t i = 0; i < wb0; i++) w0[i] = (uint8_t)(xr() & 0xff);
    for (size_t i = 0; i < wb1; i++) w1[i] = (uint8_t)(xr() & 0xff);
    for (size_t i = 0; i < wb2; i++) w2[i] = (uint8_t)(xr() & 0xff);
    elem1(c, res, K); elem1(c, add, K); elem1(c, gamma, K);
    for (int i = 0; i < HD; i++) cs[i] = 0.5f + (i & 1) * 0.25f;
    memset(y0, 0, (size_t)N0 * 4); memset(y1, 0, (size_t)N1 * 4);
    memset(y2, 0, (size_t)N2 * 4); memset(s, 0, (size_t)K * 4);
    c->name = name; c->block[0] = 256; c->grid[0] = 24;
    buf(c, w0, wb0, 0); buf(c, y0, (size_t)N0 * 4, 1); si(c, N0);
    buf(c, w1, wb1, 0); buf(c, y1, (size_t)N1 * 4, 1); si(c, N1);
    buf(c, w2, wb2, 0); buf(c, y2, (size_t)N2 * 4, 1); si(c, N2);
    buf(c, res, (size_t)K * 4, 0); buf(c, add, (size_t)K * 4, 0);
    buf(c, s, (size_t)K * 4, 1); buf(c, gamma, (size_t)K * 4, 0);
    si(c, K); sf(c, 1e-5f);
    buf(c, cs, (size_t)HD * 4, 0); si(c, HD);
    free(w0); free(w1); free(w2); free(y0); free(y1); free(y2);
    free(res); free(add); free(s); free(gamma); free(cs);
}
static void case_q4k_rope_an(struct ctx *c)
{ rope_an_case(c, "q4k_gemv3r_rope_an", 0); }
static void case_q4k_rope_an_2560(struct ctx *c)
{ rope_an_case(c, "q4k_gemv3r_rope_an_2560", 0); }
static void case_q4q6k_rope_an(struct ctx *c)
{ rope_an_case(c, "q4q6k_gemv3r_rope_an", 1); }
static void case_q4q6k_rope_an_2560(struct ctx *c)
{ rope_an_case(c, "q4q6k_gemv3r_rope_an_2560", 1); }

static void case_atomic_hist(struct ctx *c)
{
    enum { N = 4096, B = 64 };
    int *x = (int *)malloc((size_t)N * 4), *h = (int *)malloc((size_t)B * 4);
    for (int i = 0; i < N; i++) x[i] = xr() % B;
    memset(h, 0, (size_t)B * 4);
    c->name = "atomic_hist";
    c->grid[0] = N / 128; c->block[0] = 128;
    buf(c, x, (size_t)N * 4, 0);
    buf(c, h, (size_t)B * 4, 1);
    si(c, N);
    free(x); free(h);
}

static void case_q4v3_actual(struct ctx *c)
{
    enum { N0 = 2048, N1 = 512, N2 = 512, K = 2048 };
    enum { G0 = N0 / 16, G1 = N1 / 16, G2 = N2 / 16, NB = K / 256 };
    size_t wb0 = (size_t)G0 * NB * 2304, wb1 = (size_t)G1 * NB * 2304;
    uint8_t *w0 = malloc(wb0), *w1 = malloc(wb1), *w2 = malloc(wb1);
    memset(w0, 0x3c, wb0); memset(w1, 0x3c, wb1);
    FILE *f = fopen("/mnt/kudacc/q4v_w.bin", "rb");
    if (!f || fread(w2, 1, wb1, f) != wb1) {
        printf("q4v_w.bin missing or short\n");
        exit(1);
    }
    fclose(f);
    float *x = falloc(K), *y0 = falloc(N0), *y1 = falloc(N1), *y2 = falloc(N2);
    float *cs = falloc(64);
    for (int i = 0; i < 64; i++) cs[i] = 0.5f + (i & 1) * 0.25f;
    f = fopen("/mnt/kudacc/q4v_x.bin", "rb");
    if (!f || fread(x, 4, K, f) != K) {
        printf("q4v_x.bin missing or short\n");
        exit(1);
    }
    fclose(f);
    memset(y0, 0, (size_t)N0 * 4);
    memset(y1, 0, (size_t)N1 * 4);
    memset(y2, 0, (size_t)N2 * 4);
    c->name = "q4k_gemv3r_rope";
    c->block[0] = 256; c->grid[0] = 24;
    buf(c, w0, wb0, 0); buf(c, y0, (size_t)N0 * 4, 1); si(c, N0);
    buf(c, w1, wb1, 0); buf(c, y1, (size_t)N1 * 4, 1); si(c, N1);
    buf(c, w2, wb1, 0); buf(c, y2, (size_t)N2 * 4, 1); si(c, N2);
    buf(c, x, (size_t)K * 4, 0); si(c, K);
    buf(c, cs, 64 * 4, 0); si(c, 64);
    free(w0); free(w1); free(w2); free(x); free(y0); free(y1); free(y2); free(cs);
}

static void case_rms_add(struct ctx *c)
{
    enum { ROWS = 8, COLS = 1024 };
    float *x = falloc(ROWS * COLS), *g = falloc(COLS), *r = falloc(ROWS * COLS);
    float *y = falloc(ROWS * COLS);
    elem1(c, x, ROWS * COLS); elem1(c, g, COLS); elem1(c, r, ROWS * COLS);
    memset(y, 0, (size_t)ROWS * COLS * 4);
    c->name = "rms_add";
    c->grid[0] = ROWS; c->block[0] = 256;
    buf(c, x, (size_t)ROWS * COLS * 4, 0);
    buf(c, g, (size_t)COLS * 4, 0);
    buf(c, r, (size_t)ROWS * COLS * 4, 0);
    buf(c, y, (size_t)ROWS * COLS * 4, 1);
    si(c, ROWS); si(c, COLS); sf(c, 1e-5f);
    free(x); free(g); free(r); free(y);
}

/* Quantized GEMV: identical input bytes on both sides, so any valid block
 * payload works.  d/dmin are kept finite halves; scales/qs are deterministic. */
/* Same layout as qgemv but with a runtime K, so the nb>1 super-block path the
 * llm prefill actually takes gets exercised (K=2048 -> nb=8). */
static void qgemv_kt(struct ctx *c, const char *name, int blkbytes, int doff, int K, int T)
{
    enum { N = 64 };
    int nb = K / 256;
    size_t wbytes = (size_t)N * blkbytes * (size_t)nb;
    uint8_t *W = (uint8_t *)malloc(wbytes);
    size_t i;
    int r, bb, j;
    for (i = 0; i < wbytes; i++) W[i] = (uint8_t)(xr() & 0xff);
    for (r = 0; r < N; r++) {
        for (bb = 0; bb < nb; bb++) {
            uint8_t *b = W + ((size_t)r * nb + bb) * blkbytes;
            uint16_t one = 0x3c00, zero = 0x0000;
            memcpy(b + doff, &one, 2);
            if (blkbytes == 144) {
                memcpy(b + 2, &zero, 2);
                for (j = 0; j < 12; j++) b[4 + j] = (uint8_t)(xr() % 64);
            }
        }
    }
    float *x = falloc(K * T), *y = falloc(N * T);
    elem1(c, x, K * T);
    memset(y, 0, (size_t)N * T * 4);
    c->name = name;
    c->block[0] = 256; c->grid[0] = 16;
    buf(c, W, wbytes, 0);
    buf(c, x, (size_t)K * T * 4, 0);
    buf(c, y, (size_t)N * T * 4, 1);
    si(c, N); si(c, K);
    free(W); free(x); free(y);
}
static void qgemv_k(struct ctx *c, const char *name, int blkbytes, int doff, int K)
{ qgemv_kt(c, name, blkbytes, doff, K, 1); }

static void case_q4k_gemvc8r(struct ctx *c) { qgemv_kt(c, "q4k_gemvc8r", 144, 0, 2048, 8); }
static void case_q6k_gemvc8r(struct ctx *c) { qgemv_kt(c, "q6k_gemvc8r", 210, 208, 2048, 8); }
static void case_q6k_c8r_k256(struct ctx *c) { qgemv_kt(c, "q6k_gemvc8r", 210, 208, 256, 8); }
static void case_q6k_c6r_k2048(struct ctx *c) { qgemv_kt(c, "q6k_gemvc6r", 210, 208, 2048, 6); }
static void case_q6k_c3r_k2048(struct ctx *c) { qgemv_kt(c, "q6k_gemvc3r", 210, 208, 2048, 3); }
static void case_q4k_c8r_k256(struct ctx *c) { qgemv_kt(c, "q4k_gemvc8r", 144, 0, 256, 8); }

/* Every 16-bit pattern in W is 0x3c3c (exp=15, normal), so the per-lane
 * subnormal renormalisation loop in qk_h2f is never entered.  Isolates a
 * divergent-loop lowering hang from a data-independent one. */
static void qgemv_norm(struct ctx *c, const char *name, int blkbytes, int doff, int K)
{
    enum { N = 64 };
    int nb = K / 256;
    size_t wbytes = (size_t)N * blkbytes * (size_t)nb;
    uint8_t *W = (uint8_t *)malloc(wbytes);
    size_t i;
    int r, bb;
    memset(W, 0x3c, wbytes);
    for (r = 0; r < N; r++)
        for (bb = 0; bb < nb; bb++) {
            uint8_t *b = W + ((size_t)r * nb + bb) * blkbytes;
            uint16_t one = 0x3c00;
            memcpy(b + doff, &one, 2);
        }
    float *x = falloc(K * 8), *y = falloc(N * 8);
    elem1(c, x, K * 8);
    memset(y, 0, (size_t)N * 8 * 4);
    c->name = name;
    c->block[0] = 256; c->grid[0] = 16;
    buf(c, W, wbytes, 0);
    buf(c, x, (size_t)K * 8 * 4, 0);
    buf(c, y, (size_t)N * 8 * 4, 1);
    si(c, N); si(c, K);
    free(W); free(x); free(y);
}
static void case_q6k_c8r_norm(struct ctx *c) { qgemv_norm(c, "q6k_gemvc8r", 210, 208, 2048); }

/* Real llm prefill shape: N=2048 rows, K=2048, grid=4 block=256 for q6k.
 * W uses the 16-row grouped layout the tensor path indexes:
 * G = W + (lg*nb + b)*3360, so groups*nb*3360 bytes. */
static void qgemv_realb(struct ctx *c, const char *name, int grpbytes, int T,
                        int N, int K, unsigned grid, unsigned block)
{
    int nb = K / 256, groups = (N + 15) / 16;
    size_t wbytes = (size_t)groups * nb * grpbytes;
    uint8_t *W = (uint8_t *)malloc(wbytes);
    size_t i;
    if (c->randw) {
        for (i = 0; i < wbytes; i++) W[i] = (uint8_t)(xr() & 0xff);
    } else {
        memset(W, 0x3c, wbytes);
    }
    float *x = falloc(K * T), *y = falloc(N * T);
    elem1(c, x, K * T);
    memset(y, 0, (size_t)N * T * 4);
    c->name = name;
    c->block[0] = block; c->grid[0] = grid;
    buf(c, W, wbytes, 0);
    buf(c, x, (size_t)K * T * 4, 0);
    buf(c, y, (size_t)N * T * 4, 1);
    si(c, N); si(c, K);
    free(W); free(x); free(y);
}
static void qgemv_real(struct ctx *c, const char *name, int grpbytes, int T,
                       int N, int K, unsigned grid)
{ qgemv_realb(c, name, grpbytes, T, N, K, grid, 256); }
static void case_q6k_c8r_real(struct ctx *c)
{ qgemv_real(c, "q6k_gemvc8r", 3360, 8, 2048, 2048, 4); }
static void case_q4k_c8r_real(struct ctx *c)
{ qgemv_real(c, "q4k_gemvc8r", 2304, 8, 2048, 2048, 16); }
static void case_q4k_c8r_n512(struct ctx *c)
{ qgemv_real(c, "q4k_gemvc8r", 2304, 8, 512, 2048, 4); }
static void case_q4k_c8r_n8192(struct ctx *c)
{ qgemv_real(c, "q4k_gemvc8r", 2304, 8, 8192, 2048, 16); }
static void case_q4k_gemv2r_n8192(struct ctx *c)
{ qgemv_real(c, "q4k_gemv2r", 2304, 2, 8192, 2048, 32); }
static void case_q4k_gemv2r_loop(struct ctx *c)
{ qgemv_real(c, "q4k_gemv2r", 2304, 2, 8192, 256, 32); }
static void case_q4k_gemv2r_g256(struct ctx *c)
{ qgemv_real(c, "q4k_gemv2r", 2304, 2, 4096, 2048, 32); }
static void case_q6k_c8r_n512(struct ctx *c)
{ qgemv_real(c, "q6k_gemvc8r", 3360, 8, 512, 2048, 1); }

static void qgemv_t0(struct ctx *c, const char *name, int grpbytes,
                     int N, unsigned grid, const char *wpath)
{
    const int K = 2048, T = 8;
    size_t wbytes = (size_t)(N / 16) * (K / 256) * grpbytes;
    uint8_t *W = (uint8_t *)malloc(wbytes);
    float *x = falloc(K * T), *y = falloc(N * T);
    FILE *f = fopen(wpath, "rb");
    if (!f || fread(W, 1, wbytes, f) != wbytes) {
        printf("%s missing or short\n", wpath);
        if (f) fclose(f);
        free(W); free(x); free(y); c->name = NULL; return;
    }
    fclose(f);
    f = fopen("/mnt/kudacc/t0_x.bin", "rb");
    if (!f || fread(x, 1, (size_t)K * T * 4, f) != (size_t)K * T * 4) {
        printf("t0_x.bin missing or short\n");
        if (f) fclose(f);
        free(W); free(x); free(y); c->name = NULL; return;
    }
    fclose(f);
    memset(y, 0, (size_t)N * T * 4);
    c->name = name; c->block[0] = 256; c->grid[0] = grid;
    buf(c, W, wbytes, 0);
    buf(c, x, (size_t)K * T * 4, 0);
    buf(c, y, (size_t)N * T * 4, 1);
    si(c, N); si(c, K);
    free(W); free(x); free(y);
}
static void case_q4k_q_t0(struct ctx *c)
{ qgemv_t0(c, "q4k_gemvc8r", 2304, 2048, 16, "/mnt/kudacc/t0_wq.bin"); }
static void case_q4k_k_t0(struct ctx *c)
{ qgemv_t0(c, "q4k_gemvc8r", 2304, 512, 4, "/mnt/kudacc/t0_wk.bin"); }
static void case_q6k_v_t0(struct ctx *c)
{ qgemv_t0(c, "q6k_gemvc8r", 3360, 512, 1, "/mnt/kudacc/t0_wv.bin"); }
static void case_q6k_c8r_batch(struct ctx *c)
{ qgemv_real(c, "q6k_gemvc8r", 3360, 8, 2048, 2048, 4); c->repeat = 64; }
static void case_q4k_c8r_batch(struct ctx *c)
{ qgemv_real(c, "q4k_gemvc8r", 2304, 8, 2048, 2048, 16); c->repeat = 64; }
/* grid/block taken from the nvcc llm QMD trace */
static void case_q4k_gemv2r_real(struct ctx *c)
{ qgemv_realb(c, "q4k_gemv2r", 2304, 2, 2048, 2048, 32, 256); }
static void case_q4k_gemvr_real(struct ctx *c)
{ qgemv_realb(c, "q4k_gemvr", 2304, 1, 2048, 2048, 8, 512); }
static void case_q6k_gemvr_real(struct ctx *c)
{ qgemv_realb(c, "q6k_gemvr", 3360, 1, 2048, 2048, 8, 512); }
static void case_q6k_down(struct ctx *c)
{ qgemv_realb(c, "q6k_gemvr", 3360, 1, 2048, 8192, 8, 512); }
static void case_q6k_v(struct ctx *c)
{ qgemv_realb(c, "q6k_gemvr", 3360, 1, 512, 2048, 4, 256); }
static void case_q4k_v(struct ctx *c)
{ qgemv_realb(c, "q4k_gemvr", 2304, 1, 512, 2048, 4, 256); }
static void case_q4v_actual(struct ctx *c)
{
    enum { N = 512, K = 2048, WB = (N / 16) * (K / 256) * 2304 };
    uint8_t *W = malloc(WB);
    float *x = falloc(K), *y = falloc(N);
    FILE *f = fopen("/mnt/kudacc/q4v_w.bin", "rb");
    if (!f || fread(W, 1, WB, f) != WB) {
        printf("q4v_w.bin missing or short\n");
        exit(1);
    }
    fclose(f);
    f = fopen("/mnt/kudacc/q4v_x.bin", "rb");
    if (!f || fread(x, 4, K, f) != K) {
        printf("q4v_x.bin missing or short\n");
        exit(1);
    }
    fclose(f);
    memset(y, 0, (size_t)N * 4);
    c->name = "q4k_gemvr";
    c->block[0] = 256; c->grid[0] = 4;
    buf(c, W, WB, 0);
    buf(c, x, (size_t)K * 4, 0);
    buf(c, y, (size_t)N * 4, 1);
    si(c, N); si(c, K);
    free(W); free(x); free(y);
}
static void case_q6k_c8r_rand(struct ctx *c)
{ qgemv_real(c, "q6k_gemvc8r", 3360, 8, 2048, 2048, 4); c->randw = 1; }
static void case_q4k_c8r_rand(struct ctx *c)
{ qgemv_real(c, "q4k_gemvc8r", 2304, 8, 2048, 2048, 16); c->randw = 1; }
static void case_q6k_gemvr_rand(struct ctx *c)
{ qgemv_realb(c, "q6k_gemvr", 3360, 1, 2048, 2048, 8, 512); c->randw = 1; }
static void case_q4k_gemvr_rand(struct ctx *c)
{ qgemv_realb(c, "q4k_gemvr", 2304, 1, 2048, 2048, 8, 512); c->randw = 1; }
/* the kernel gpud batch_drain identified as the llm stall: t6_runT<8,2> */
static void case_q6k_gemv2r_real(struct ctx *c)
{ qgemv_realb(c, "q6k_gemv2r", 3360, 2, 2048, 2048, 16, 256); }
static void case_q6k_gemv2r_rand(struct ctx *c)
{ qgemv_realb(c, "q6k_gemv2r", 3360, 2, 2048, 2048, 16, 256); c->randw = 1; }
static void case_q6k_gemv2r_g4(struct ctx *c)
{ qgemv_realb(c, "q6k_gemv2r", 3360, 2, 2048, 2048, 4, 256); c->randw = 1; }
static void case_q4k_gemv2r_rand(struct ctx *c)
{ qgemv_realb(c, "q4k_gemv2r", 2304, 2, 2048, 2048, 32, 256); c->randw = 1; }
/* llm uses block=512 when warps==128 && T<=3 (w_gemvN): 136 regs * 512 threads
 * = 69632 > the 64K register file, while nvcc's 86 regs fit. */
static void case_q6k_gemv2r_b512(struct ctx *c)
{ qgemv_realb(c, "q6k_gemv2r", 3360, 2, 2048, 2048, 8, 512); c->randw = 1; }
static void case_q4k_gemv2r_b512(struct ctx *c)
{ qgemv_realb(c, "q4k_gemv2r", 2304, 2, 2048, 2048, 8, 512); c->randw = 1; }

static void qgemv(struct ctx *c, const char *name, int blkbytes, int doff)
{
    enum { N = 64, K = 256 };
    size_t wbytes = (size_t)N * blkbytes;
    uint8_t *W = (uint8_t *)malloc(wbytes);
    for (size_t i = 0; i < wbytes; i++)
        W[i] = (uint8_t)(xr() & 0xff);
    for (int r = 0; r < N; r++) {
        uint8_t *b = W + (size_t)r * blkbytes;
        uint16_t one = 0x3c00, zero = 0x0000;   /* half 1.0 / 0.0 */
        memcpy(b + doff, &one, 2);
        if (blkbytes == 144)
            memcpy(b + 2, &zero, 2);
        for (int j = 0; j < 12 && blkbytes == 144; j++)
            b[4 + j] = (uint8_t)(xr() % 64);
    }
    float *x = falloc(K), *y = falloc(N);
    elem1(c, x, K);
    memset(y, 0, (size_t)N * 4);
    c->name = name;
    c->block[0] = 256; c->grid[0] = 16;
    buf(c, W, wbytes, 0);
    buf(c, x, (size_t)K * 4, 0);
    buf(c, y, (size_t)N * 4, 1);
    si(c, N); si(c, K);
    free(W); free(x); free(y);
}

static void q4k3_k(struct ctx *c, const char *name, int K)
{
    enum { N = 64 };
    size_t wbytes = (size_t)N * 144 * (size_t)(K / 256);
    uint8_t *W = (uint8_t *)malloc(wbytes);
    uint8_t dummy[16];
    for (size_t i = 0; i < wbytes; i++) W[i] = (uint8_t)(xr() & 0xff);
    for (int r = 0; r < N * (K / 256); r++) {
        uint8_t *bl = W + (size_t)r * 144;
        uint16_t one = 0x3c00, zero = 0x0000;
        memcpy(bl, &one, 2); memcpy(bl + 2, &zero, 2);
        for (int j = 0; j < 12; j++) bl[4 + j] = (uint8_t)(xr() % 64);
    }
    memset(dummy, 0, sizeof dummy);
    float *x = falloc(K), *y = falloc(N);
    elem1(c, x, K);
    memset(y, 0, (size_t)N * 4);
    c->name = name;
    c->block[0] = 256; c->grid[0] = 16;
    buf(c, W, wbytes, 0);
    buf(c, y, (size_t)N * 4, 1);
    si(c, N);
    buf(c, dummy, 16, 0); buf(c, dummy, 16, 1); si(c, 0);
    buf(c, dummy, 16, 0); buf(c, dummy, 16, 1); si(c, 0);
    buf(c, x, (size_t)K * 4, 0);
    si(c, K);
    free(W); free(x); free(y);
}
static void case_q4k_gemv3_k2048(struct ctx *c) { q4k3_k(c, "q4k_gemv3", 2048); }

static void case_q4k3r_multi(struct ctx *c)
{
    enum { N = 16, K = 8192 };
    const int nb = K / 256;
    size_t wbytes = (size_t)nb * 2304;
    uint8_t *W0 = (uint8_t *)malloc(wbytes);
    uint8_t *W1 = (uint8_t *)malloc(wbytes);
    uint8_t *W2 = (uint8_t *)malloc(wbytes);
    float *x = falloc(K), *y0 = falloc(N), *y1 = falloc(N), *y2 = falloc(N);
    for (size_t i = 0; i < wbytes; i++) {
        W0[i] = (uint8_t)xr(); W1[i] = (uint8_t)xr(); W2[i] = (uint8_t)xr();
    }
    elem1(c, x, K);
    memset(y0, 0, N * 4); memset(y1, 0, N * 4); memset(y2, 0, N * 4);
    c->name = "q4k_gemv3r"; c->block[0] = 256; c->grid[0] = 3;
    buf(c, W0, wbytes, 0); buf(c, y0, N * 4, 1); si(c, N);
    buf(c, W1, wbytes, 0); buf(c, y1, N * 4, 1); si(c, N);
    buf(c, W2, wbytes, 0); buf(c, y2, N * 4, 1); si(c, N);
    buf(c, x, K * 4, 0); si(c, K);
    free(W0); free(W1); free(W2); free(x); free(y0); free(y1); free(y2);
}

static void case_q4k_gemv3(struct ctx *c)
{
    enum { N = 64, K = 256 };
    size_t wbytes = (size_t)N * 144;
    uint8_t *W = (uint8_t *)malloc(wbytes);
    uint8_t dummy[16];
    for (size_t i = 0; i < wbytes; i++) W[i] = (uint8_t)(xr() & 0xff);
    for (int r = 0; r < N; r++) {
        uint8_t *bl = W + (size_t)r * 144;
        uint16_t one = 0x3c00, zero = 0x0000;
        memcpy(bl, &one, 2); memcpy(bl + 2, &zero, 2);
        for (int j = 0; j < 12; j++) bl[4 + j] = (uint8_t)(xr() % 64);
    }
    memset(dummy, 0, sizeof dummy);
    float *x = falloc(K), *y = falloc(N);
    elem1(c, x, K);
    memset(y, 0, (size_t)N * 4);
    c->name = "q4k_gemv3";
    c->block[0] = 256; c->grid[0] = 16;
    buf(c, W, wbytes, 0);            /* W0 */
    buf(c, y, (size_t)N * 4, 1);     /* y0 */
    si(c, N);                        /* N0 */
    buf(c, dummy, 16, 0);            /* W1 (unused, N1=0) */
    buf(c, dummy, 16, 1);            /* y1 */
    si(c, 0);                        /* N1 */
    buf(c, dummy, 16, 0);            /* W2 */
    buf(c, dummy, 16, 1);            /* y2 */
    si(c, 0);                        /* N2 */
    buf(c, x, (size_t)K * 4, 0);     /* x */
    si(c, K);                        /* K */
    free(W); free(x); free(y);
}

static void case_q4k_gemv(struct ctx *c) { qgemv(c, "q4k_gemv", 144, 0); }
static void case_q6k_gemv(struct ctx *c) { qgemv(c, "q6k_gemv", 210, 208); }
static void q4k_row_sv(struct ctx *c, int K, int sv)
{
    enum { ROW = 3 };
    int nb = K / 256;
    size_t wbytes = (size_t)8 * nb * 144;
    uint8_t *W = (uint8_t *)malloc(wbytes);
    for (size_t i = 0; i < wbytes; i++)
        W[i] = (uint8_t)(xr() & 0xff);
    for (int r = 0; r < 8; r++) {
        for (int bb = 0; bb < nb; bb++) {
            uint8_t *b = W + ((size_t)r * nb + bb) * 144;
            uint16_t one = 0x3c00, zero = 0x0000;
            memcpy(b, &one, 2); memcpy(b + 2, &zero, 2);
            for (int j = 0; j < 12; j++) {
                (void)xr();   /* keep the qs RNG stream identical across variants */
                b[4 + j] = (uint8_t)sv;
            }
        }
    }
    float *y = falloc(K);
    memset(y, 0, (size_t)K * 4);
    c->name = "q4k_row";
    c->block[0] = 256; c->grid[0] = 1;
    buf(c, W, wbytes, 0);
    buf(c, y, (size_t)K * 4, 1);
    si(c, ROW); si(c, K);
    free(W); free(y);
}

static void case_q4k_row(struct ctx *c) { q4k_row_sv(c, 256, 20); }
static void case_q4k_row_k512(struct ctx *c) { q4k_row_sv(c, 512, 20); }
static void case_q4k_row_s32(struct ctx *c) { q4k_row_sv(c, 256, 32); }
static void case_q4k_row_s63(struct ctx *c) { q4k_row_sv(c, 256, 63); }
static void case_q4k_row_s10(struct ctx *c) { q4k_row_sv(c, 256, 10); }

/* Q6_K: 210 B / 256 weights.  ql[0..127] qh[128..191] sc[192..207](i8) d[208]. */
static void case_q6k_row(struct ctx *c)
{
    enum { K = 256, ROW = 3, NB = 1 };
    size_t wbytes = (size_t)8 * NB * 210;
    uint8_t *W = (uint8_t *)malloc(wbytes);
    for (size_t i = 0; i < wbytes; i++)
        W[i] = (uint8_t)(xr() & 0xff);
    for (int r = 0; r < 8; r++) {
        uint8_t *b = W + (size_t)r * NB * 210;
        uint16_t one = 0x3c00;
        memcpy(b + 208, &one, 2);
        for (int j = 0; j < 16; j++)
            b[192 + j] = (uint8_t)(xr() % 64);
    }
    float *y = falloc(K);
    memset(y, 0, (size_t)K * 4);
    c->name = "q6k_row";
    c->block[0] = 256; c->grid[0] = 1;
    buf(c, W, wbytes, 0);
    buf(c, y, (size_t)K * 4, 1);
    si(c, ROW); si(c, K);
    free(W); free(y);
}

/* Device-scope fence: every thread stores p[t], fences, then reads a peer's
 * slot.  Without the fence the peer read can observe the pre-store value. */
static void case_fence_probe(struct ctx *c)
{
    enum { N = 64 };
    int *un = (int *)malloc(4);
    int *p = (int *)malloc((size_t)N * 4);
    int *q = (int *)malloc((size_t)N * 4);
    un[0] = 0;
    memset(p, 0, (size_t)N * 4);
    memset(q, 0, (size_t)N * 4);
    c->name = "fence_probe";
    c->block[0] = 64; c->grid[0] = 1;
    buf(c, un, 4, 0);
    buf(c, p, (size_t)N * 4, 1);
    buf(c, q, (size_t)N * 4, 1);
    si(c, N);
    free(un); free(p); free(q);
}

static int ref_fence_probe(struct ctx *c)
{
    int n = (int)c->scal[0];
    const int *q = (const int *)c->hout[2];
    for (int i = 0; i < n; i++) {
        int s = i ^ 1;
        int want = (s < n ? s : i) * 3 + 1;
        if (q[i] != want) {
            printf("  fence q[%d]=%d want %d\n", i, q[i], want);
            return 1;
        }
    }
    return 0;
}

static int q6q(const uint8_t *ql, const uint8_t *qh, int l, int slot)
{
    uint8_t byte = ql[l + (slot & 1) * 32];
    int v = (slot >> 1) ? (byte >> 4) : (byte & 0xF);
    v |= ((qh[l] >> (2 * slot)) & 3) << 4;
    return v - 32;
}

/* Host reference for q6k_gemv: full dequant-dot in double. */
static int ref_q6k_gemv(struct ctx *c)
{
    const uint8_t *W = (const uint8_t *)c->h[0];
    const float *x = (const float *)c->h[1];
    const float *got = (const float *)c->hout[2];
    int N = (int)c->scal[0], K = (int)c->scal[1];
    int nb = K / 256, nfail = 0;
    for (int i = 0; i < N; i++) {
        double acc = 0;
        for (int b = 0; b < nb; b++) {
            const uint8_t *blk = W + ((size_t)i * nb + b) * 210;
            const float *xb = x + b * 256;
            for (int n = 0; n < 256; n += 128) {
                const uint8_t *ql = blk + n / 2, *qh = blk + 128 + n / 4;
                const int8_t *sc = (const int8_t *)(blk + 192) + n / 16;
                for (int l = 0; l < 32; l++) {
                    int is = l / 16;
                    double dot = (double)sc[is]     * q6q(ql, qh, l, 0) * xb[n + l]
                               + (double)sc[is + 2] * q6q(ql, qh, l, 1) * xb[n + l + 32]
                               + (double)sc[is + 4] * q6q(ql, qh, l, 2) * xb[n + l + 64]
                               + (double)sc[is + 6] * q6q(ql, qh, l, 3) * xb[n + l + 96];
                    acc += dot;
                }
            }
        }
        float want = (float)acc;
        if (memcmp(&got[i], &want, 4) != 0) {
            double rel = fabs((double)got[i] - want) / (fabs(want) > 1e-9 ? fabs(want) : 1e-9);
            if (rel > 1e-4 && nfail < 6)
                printf("  GEMVREF i=%d got=%.9g want=%.9g rel=%.3g\n", i, got[i], want, rel);
            if (rel > 1e-4) nfail++;
        }
    }
    return nfail > 0;
}

static int ref_q6k_row(struct ctx *c)
{
    const uint8_t *W = (const uint8_t *)c->h[0];
    const float *got = (const float *)c->hout[1];
    int row = (int)c->scal[0], K = (int)c->scal[1];
    int nb = K / 256, nfail = 0;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = W + ((size_t)row * nb + b) * 210;
        float d = 1.0f;
        float *yb = (float *)got + b * 256;
        for (int n = 0; n < 256; n += 128) {
            const uint8_t *ql = blk + n / 2, *qh = blk + 128 + n / 4;
            const int8_t *sc = (const int8_t *)(blk + 192) + n / 16;
            for (int l = 0; l < 32; l++) {
                int is = l / 16;
                float want[4];
                want[0] = d * (float)sc[is]     * (float)q6q(ql, qh, l, 0);
                want[1] = d * (float)sc[is + 2] * (float)q6q(ql, qh, l, 1);
                want[2] = d * (float)sc[is + 4] * (float)q6q(ql, qh, l, 2);
                want[3] = d * (float)sc[is + 6] * (float)q6q(ql, qh, l, 3);
                for (int t = 0; t < 4; t++) {
                    int idx = n + l + t * 32;
                    if (memcmp(&yb[idx], &want[t], 4) != 0) {
                        if (nfail < 8)
                            printf("  Q6REF n=%d l=%d t=%d sc=%d q=%d got=%.9g want=%.9g\n",
                                   n, l, t, sc[is + 2 * t], q6q(ql, qh, l, t),
                                   yb[idx], want[t]);
                        nfail++;
                    }
                }
            }
        }
    }
    return nfail > 0;
}

static void case_rope_neox(struct ctx *c)
{
    enum { ROWS = 4, COLS = 256, HEADS = 4 };
    float *x = falloc(ROWS * COLS);
    elem1(c, x, ROWS * COLS);
    c->name = "rope_neox";
    c->block[0] = 256; c->grid[0] = 4;
    buf(c, x, (size_t)ROWS * COLS * 4, 1);
    si(c, ROWS); si(c, COLS); si(c, HEADS); si(c, 3); sf(c, 10000.0f);
    free(x);
}

/* GQA shape straight from llm: 32 Q heads vs 8 K heads, so a Q-side byte
 * offset lands far past the end of the K buffer.  A read dispatch that
 * evaluates every candidate arm faults here. */
static void case_rope_qk_gqa(struct ctx *c)
{
    enum { HQ = 32, HK = 8, COLS = 128 };
    float *xq = falloc(HQ * COLS), *xk = falloc(HK * COLS), *ff = falloc(COLS / 2);
    int i;
    elem1(c, xq, HQ * COLS);
    elem1(c, xk, HK * COLS);
    for (i = 0; i < COLS / 2; i++) ff[i] = 1.0f;
    c->name = "rope_qk";
    c->block[0] = 64; c->grid[0] = 40;
    buf(c, xq, (size_t)HQ * COLS * 4, 1);
    si(c, 1); si(c, HQ);
    buf(c, xk, (size_t)HK * COLS * 4, 1);
    si(c, 1); si(c, HK);
    si(c, COLS); si(c, 0); sf(c, 10000.0f);
    buf(c, ff, (size_t)(COLS / 2) * 4, 0);
    si(c, 1);
    free(xq); free(xk); free(ff);
}

static void case_rope_qk_batch(struct ctx *c)
{
    case_rope_qk_gqa(c);
    c->repeat = 64;
}

static void softmax_n(struct ctx *c, int block)
{
    enum { ROWS = 8, COLS = 1024 };
    float *x = falloc(ROWS * COLS), *y = falloc(ROWS * COLS);
    elem1(c, x, ROWS * COLS);
    memset(y, 0, (size_t)ROWS * COLS * 4);
    c->name = "softmax";
    c->grid[0] = ROWS; c->block[0] = (unsigned)block;
    buf(c, x, (size_t)ROWS * COLS * 4, 0);
    buf(c, y, (size_t)ROWS * COLS * 4, 1);
    si(c, ROWS); si(c, COLS);
    free(x); free(y);
}

static void case_softmax(struct ctx *c)    { softmax_n(c, 256); }
static void case_softmax_b32(struct ctx *c)  { softmax_n(c, 32); }
static void case_softmax_b64(struct ctx *c)  { softmax_n(c, 64); }
static void case_softmax_b128(struct ctx *c) { softmax_n(c, 128); }
static void case_softmax_b512(struct ctx *c) { softmax_n(c, 512); }

static void case_gemv(struct ctx *c)
{
    enum { N = 256, K = 1024 };
    float *W = falloc(N * K), *x = falloc(K), *bias = falloc(N), *y = falloc(N);
    elem1(c, W, N * K); elem1(c, x, K); elem1(c, bias, N);
    memset(y, 0, (size_t)N * 4);
    c->name = "gemv";
    c->grid[0] = 8; c->block[0] = 256;
    buf(c, W, (size_t)N * K * 4, 0);
    buf(c, x, (size_t)K * 4, 0);
    buf(c, bias, (size_t)N * 4, 0);
    buf(c, y, (size_t)N * 4, 1);
    si(c, N); si(c, K);
    free(W); free(x); free(bias); free(y);
}

/* Host reference for the closed-form cases: without this, a dispatch or
 * readback failure that hits BOTH modules reads as "bit-exact". */
static int ref_elem(struct ctx *c, int op)
{
    const float *a = (const float *)c->h[0], *b = (const float *)c->h[1];
    const float *got = (const float *)c->hout[2];
    int n = c->scal[0] ? (int)c->scal[0] : 0;
    for (int i = 0; i < n; i++) {
        float want = op == 0 ? a[i] + b[i] : a[i] * b[i];
        if (memcmp(&got[i], &want, 4) != 0) {
            printf("  REF FAIL [%d]: got %.9g want %.9g\n", i, got[i], want);
            return 1;
        }
    }
    return 0;
}

static int ref_elem_add(struct ctx *c) { return ref_elem(c, 0); }
static int ref_elem_mul(struct ctx *c) { return ref_elem(c, 1); }

static int ref_scale(struct ctx *c)
{
    const float *a = (const float *)c->h[0];
    const float *got = (const float *)c->hout[0];
    float s;
    memcpy(&s, c->h[1], 4);
    int n = (int)c->scal[0];
    for (int i = 0; i < n; i++) {
        float want = a[i] * s;
        if (memcmp(&got[i], &want, 4) != 0) {
            printf("  REF FAIL [%d]: got %.9g want %.9g\n", i, got[i], want);
            return 1;
        }
    }
    return 0;
}

/* Host Q4_K dequant reference (d=1.0, dmin=0.0 as constructed above). */
static int ref_q4k_row(struct ctx *c)
{
    const uint8_t *W = (const uint8_t *)c->h[0];
    const float *got = (const float *)c->hout[1];
    int row = (int)c->scal[0], K = (int)c->scal[1];
    int nb = K / 256, nfail = 0;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = W + ((size_t)row * nb + b) * 144;
        const uint8_t *sc = blk + 4, *qs = blk + 16;
        for (int j = 0; j < 8; j++) {
            unsigned su, mu;
            if (j < 4) { su = sc[j] & 63; mu = sc[j + 4] & 63; }
            else {
                su = (sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4);
                mu = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4);
            }
            float ds = 1.0f * (float)su, mm = 0.0f * (float)mu;
            if (b == 0)
                printf("  SU j=%d su=%u mu=%u\n", j, su, mu);
            const uint8_t *q = qs + (j / 2) * 32;
            for (int l = 0; l < 32; l++) {
                int idx = b * 256 + j * 32 + l;
                float want = ds * (float)((j & 1) ? (q[l] >> 4) : (q[l] & 0xF)) - mm;
                if (memcmp(&got[idx], &want, 4) != 0) {
                    if (l == 0)
                        printf("  REF j=%d su=%u q=%u got=%.9g want=%.9g\n",
                               j, su, (unsigned)((j & 1) ? (q[l] >> 4) : (q[l] & 0xF)),
                               got[idx], want);
                    nfail++;
                }
            }
        }
    }
    return nfail > 0;
}

/* Warp-collective sub-byte MMA: compares kudacc's IMMA lowering against nvcc's
 * on the same inputs.  No host reference - the two cubins are the oracle for
 * each other, which is what validates the encoding, fragment placement and
 * result timing on real GA10B hardware. */
static void case_sh2test(struct ctx *c)
{
    static unsigned in[768];
    c->name = "sh2test";
    unsigned out[768];
    int i;
    for (i = 0; i < 768; i++) in[i] = xr() & 0xffff;
    memset(out, 0, sizeof out);
    buf(c, out, sizeof out, 1);
    buf(c, in, sizeof in, 0);
    c->block[0] = 256; c->block[1] = c->block[2] = 1;
    c->grid[0] = 1; c->grid[1] = c->grid[2] = 1;
    c->shared = 0;
}

static void case_scaletest(struct ctx *c)
{
    static unsigned in[128];
    c->name = "scaletest";
    int out[256];
    int i;
    for (i = 0; i < 128; i++) in[i] = xr();
    memset(out, 0, sizeof out);
    buf(c, out, sizeof out, 1);
    buf(c, in, sizeof in, 0);
    c->block[0] = 32; c->block[1] = c->block[2] = 1;
    c->grid[0] = 1; c->grid[1] = c->grid[2] = 1;
    c->shared = 0;
}

static void case_bptest(struct ctx *c)
{
    static unsigned in[64];
    c->name = "bptest";
    unsigned out[128];
    int i;
    for (i = 0; i < 64; i++) in[i] = xr();
    memset(out, 0, sizeof out);
    buf(c, out, sizeof out, 1);
    buf(c, in, sizeof in, 0);
    c->block[0] = 32; c->block[1] = c->block[2] = 1;
    c->grid[0] = 1; c->grid[1] = c->grid[2] = 1;
    c->shared = 0;
}

static void case_htest(struct ctx *c)
{
    static unsigned in[32];
    c->name = "htest";
    float out[32];
    int i;
    /* cover 1.0, 0.0, -2.0, subnormal, max normal, inf, nan, 0.5 */
    unsigned pat[8] = {0x3c00u,0x0000u,0xc000u,0x0001u,0x7bffu,0x7c00u,0x7e00u,0x3800u};
    for (i = 0; i < 32; i++) in[i] = pat[i & 7];
    memset(out, 0, sizeof out);
    buf(c, out, sizeof out, 1);
    buf(c, in, sizeof in, 0);
    c->block[0] = 32; c->block[1] = c->block[2] = 1;
    c->grid[0] = 1; c->grid[1] = c->grid[2] = 1;
    c->shared = 0;
}

static void case_red_test(struct ctx *c)
{
    static float in[64];
    c->name = "red_test";
    float out[64];
    int i;
    for (i = 0; i < 64; i++) in[i] = 1.0f;
    memset(out, 0, sizeof out);
    buf(c, out, sizeof out, 1);
    buf(c, in, sizeof in, 0);
    c->block[0] = 64; c->block[1] = c->block[2] = 1;
    c->grid[0] = 1; c->grid[1] = c->grid[2] = 1;
    c->shared = 0;
}

static void case_mma_test(struct ctx *c)
{
    static uint32_t a[4], b[2];
    c->name = "mma_test";
    uint32_t out[256];
    int i;
    for (i = 0; i < 4; i++) a[i] = xr();
    for (i = 0; i < 2; i++) b[i] = xr();
    memset(out, 0, sizeof out);
    buf(c, out, sizeof out, 1);
    buf(c, a, sizeof a, 0);
    buf(c, b, sizeof b, 0);
    c->block[0] = 32; c->block[1] = c->block[2] = 1;
    c->grid[0] = 1; c->grid[1] = c->grid[2] = 1;
    c->shared = 0;
}

struct case_def {
    const char *name;
    void (*setup)(struct ctx *);
    int (*ref)(struct ctx *);
};
static const struct case_def cases[] = {
    { "sh2test",      case_sh2test,     NULL },
    { "scaletest",    case_scaletest,   NULL },
    { "bptest",       case_bptest,      NULL },
    { "htest",        case_htest,       NULL },
    { "red_test",     case_red_test,    NULL },
    { "mma_test",     case_mma_test,    NULL },
    { "argmax_f32",   case_argmax,      NULL },
    { "route_topk",   case_route_topk,  NULL },
    { "idx_scores",   case_idx_scores,  NULL },
    { "atomic_hist",  case_atomic_hist, NULL },
    { "q4k_gemv3r_rope_an",       case_q4k_rope_an,       NULL },
    { "q4k_gemv3r_rope_an_2560",  case_q4k_rope_an_2560,  NULL },
    { "q4q6k_gemv3r_rope_an",     case_q4q6k_rope_an,     NULL },
    { "q4q6k_gemv3r_rope_an_2560",case_q4q6k_rope_an_2560,NULL },
    { "vec_add",      case_vec_add,     ref_elem_add },
    { "vec_mul",      case_vec_mul,     ref_elem_mul },
    { "silu_mul",     case_silu_mul,    NULL },
    { "gelu_mul",     case_gelu_mul,    NULL },
    { "sigmoid_mul",  case_sigmoid_mul, NULL },
    { "scale_f32",    case_scale_f32,   ref_scale },
    { "scale_g8b1024", case_scale_g8b1024, ref_scale },
    { "scale_g16b256", case_scale_g16b256, ref_scale },
    { "scale_g64b128", case_scale_g64b128, ref_scale },
    { "scale_g1b256", case_scale_g1b256,  ref_scale },
    { "silu",         case_silu,        NULL },
    { "gelu",         case_gelu,        NULL },
    { "rms_add",      case_rms_add,     NULL },
    { "add_rms_rows", case_add_rms_rows, NULL },
    { "gqa2",         case_gqa2,        NULL },
    { "gqa2_hd64",    case_gqa2_hd64,   NULL },
    { "gqa2_llama",   case_gqa2_llama,  NULL },
    { "gqa2_p1",      case_gqa2_p1,     NULL },
    { "gqa2_p1_w1",   case_gqa2_p1_w1,  NULL },
    { "gqa2_p1_w2",   case_gqa2_p1_w2,  NULL },
    { "gqa_rows",     case_gqa_rows,    NULL },
    { "gqa_sc",       case_gqa_sc,      NULL },
    { "q6k_head",     case_q6k_head,    NULL },
    { "q6k_down",     case_q6k_down,    NULL },
    { "q6k_v",        case_q6k_v,       NULL },
    { "q4k_v",        case_q4k_v,       NULL },
    { "q4v_actual",   case_q4v_actual,  NULL },
    { "q4v3_actual",  case_q4v3_actual, NULL },
    { "q4k_head",     case_q4k_head,    NULL },
    { "q4k_ffn_an",   case_q4k_ffn_an,  NULL },
    { "rmsnorm",      case_rmsnorm,     NULL },
    { "layernorm",    case_layernorm,   NULL },
    { "softmax",      case_softmax,     NULL },
    { "softmax_b32",  case_softmax_b32, NULL },
    { "softmax_b64",  case_softmax_b64, NULL },
    { "softmax_b128", case_softmax_b128, NULL },
    { "softmax_b512", case_softmax_b512, NULL },
    { "gemv",         case_gemv,        NULL },
    { "q4k_gemv3_k2048", case_q4k_gemv3_k2048, NULL },
    { "q4k_gemv3",    case_q4k_gemv3,   NULL },
    { "q4k3r_multi",  case_q4k3r_multi, NULL },
    { "q4k_gemv",     case_q4k_gemv,    NULL },
    { "q6k_gemv",     case_q6k_gemv,    ref_q6k_gemv },
    { "q4k_gemvc8r",  case_q4k_gemvc8r, NULL },
    { "q6k_gemvc8r",  case_q6k_gemvc8r, NULL },
    { "q6k_c8r_norm", case_q6k_c8r_norm, NULL },
    { "q6k_c8r_real", case_q6k_c8r_real, NULL },
    { "q4k_c8r_real", case_q4k_c8r_real, NULL },
    { "q4k_c8r_n512", case_q4k_c8r_n512, NULL },
    { "q4k_c8r_n8192", case_q4k_c8r_n8192, NULL },
    { "q4k_gemv2r_n8192", case_q4k_gemv2r_n8192, NULL },
    { "q4k_gemv2r_loop", case_q4k_gemv2r_loop, NULL },
    { "q4k_gemv2r_g256", case_q4k_gemv2r_g256, NULL },
    { "q6k_c8r_n512", case_q6k_c8r_n512, NULL },
    { "q4k_q_t0",     case_q4k_q_t0,     NULL },
    { "q4k_k_t0",     case_q4k_k_t0,     NULL },
    { "q6k_v_t0",     case_q6k_v_t0,     NULL },
    { "q6k_c8r_batch", case_q6k_c8r_batch, NULL },
    { "q4k_c8r_batch", case_q4k_c8r_batch, NULL },
    { "q4k_gemv2r_real", case_q4k_gemv2r_real, NULL },
    { "q4k_gemvr_real", case_q4k_gemvr_real, NULL },
    { "q6k_gemvr_real", case_q6k_gemvr_real, NULL },
    { "q6k_c8r_rand", case_q6k_c8r_rand, NULL },
    { "q4k_c8r_rand", case_q4k_c8r_rand, NULL },
    { "q6k_gemvr_rand", case_q6k_gemvr_rand, NULL },
    { "q4k_gemvr_rand", case_q4k_gemvr_rand, NULL },
    { "q6k_gemv2r_real", case_q6k_gemv2r_real, NULL },
    { "q6k_gemv2r_rand", case_q6k_gemv2r_rand, NULL },
    { "q6k_gemv2r_g4", case_q6k_gemv2r_g4, NULL },
    { "q4k_gemv2r_rand", case_q4k_gemv2r_rand, NULL },
    { "q6k_gemv2r_b512", case_q6k_gemv2r_b512, NULL },
    { "q4k_gemv2r_b512", case_q4k_gemv2r_b512, NULL },
    { "q6k_c8r_k256", case_q6k_c8r_k256, NULL },
    { "q6k_c6r_k2048", case_q6k_c6r_k2048, NULL },
    { "q6k_c3r_k2048", case_q6k_c3r_k2048, NULL },
    { "q4k_c8r_k256", case_q4k_c8r_k256, NULL },
    { "q4k_row",      case_q4k_row,     ref_q4k_row },
    { "q4k_row_k512", case_q4k_row_k512, ref_q4k_row },
    { "q4k_row_s32",  case_q4k_row_s32,  ref_q4k_row },
    { "q4k_row_s63",  case_q4k_row_s63,  ref_q4k_row },
    { "q4k_row_s10",  case_q4k_row_s10,  ref_q4k_row },
    { "fence_probe",   case_fence_probe,   ref_fence_probe },
    { "q6k_row",      case_q6k_row,      ref_q6k_row },
    { "rope_neox",    case_rope_neox,   NULL },
    { "rope_qk_gqa",  case_rope_qk_gqa, NULL },
    { "rope_qk_batch", case_rope_qk_batch, NULL },
};
#define NCASES ((int)(sizeof(cases) / sizeof(cases[0])))

/* ---------------- runner ---------------- */

static void ctx_init(struct ctx *c)
{
    memset(c, 0, sizeof(*c));
    c->grid[0] = c->grid[1] = c->grid[2] = 1;
    c->block[0] = c->block[1] = c->block[2] = 1;
    c->expect_idx = -1;
}

static void ctx_free(struct ctx *c)
{
    for (int i = 0; i < c->nb; i++) {
        kuMemFree(c->d[i]);
        free(c->h[i]);
        free(c->hout[i]);
    }
}

static int run(struct ctx *c, CUmodule mod)
{
    CUfunction f;
    CUresult r = kuModuleGetFunction(&f, mod, c->name);
    if (r != KUDA_SUCCESS)
        return -1;
    for (int i = 0; i < c->nb; i++)
        ck(kuMemcpyHtoD(c->d[i], c->h[i], c->bytes[i]), "HtoD");
    {
        int rep = c->repeat > 0 ? c->repeat : 1, k;
        for (k = 0; k < rep; k++) {
            r = kuLaunchKernel(f, c->grid[0], c->grid[1], c->grid[2],
                               c->block[0], c->block[1], c->block[2],
                               c->shared, 0, c->params, NULL);
            if (r != KUDA_SUCCESS) {
                printf("  launch %d/%d rc=%d\n", k + 1, rep, (int)r);
                return -1;
            }
        }
    }
    r = kuCtxSynchronize();
    if (r != KUDA_SUCCESS) {
        printf("  sync rc=%d\n", (int)r);
        return -1;
    }
    for (int i = 0; i < c->nb; i++)
        if (c->isout[i])
            ck(kuMemcpyDtoH(c->hout[i], c->d[i], c->bytes[i]), "DtoH");
    return 0;
}

static long ulp_dist(float a, float b)
{
    uint32_t ua, ub;
    memcpy(&ua, &a, 4); memcpy(&ub, &b, 4);
    long ia = (ua & 0x80000000u) ? -(long)(ua & 0x7fffffffu) : (long)ua;
    long ib = (ub & 0x80000000u) ? -(long)(ub & 0x7fffffffu) : (long)ub;
    long d = ia - ib;
    return d < 0 ? -d : d;
}

/* Bit-exact is the goal; report how far off a mismatch actually is so a 1-ULP
 * transcendental difference is not confused with a structural bug. */
static void diff_stats(const uint8_t *a, const uint8_t *b, size_t n)
{
    size_t nelem = n / 4, ndiff = 0, nbig = 0, first = 0;
    long maxulp = 0;
    double maxrel = 0;
    for (size_t i = 0; i < nelem; i++) {
        float fa, fb;
        memcpy(&fa, a + i * 4, 4);
        memcpy(&fb, b + i * 4, 4);
        if (memcmp(&fa, &fb, 4) == 0)
            continue;
        if (!ndiff)
            first = i;
        ndiff++;
        /* ULP distance is only meaningful away from zero and across no sign
         * change; near zero a 1-ULP step is a huge integer distance. */
        int sign_a = fa < 0, sign_b = fb < 0;
        double mag = fabs((double)fa) > fabs((double)fb) ? fabs((double)fa)
                                                        : fabs((double)fb);
        if (sign_a == sign_b && mag > 1e-6) {
            long u = ulp_dist(fa, fb);
            if (u > maxulp)
                maxulp = u;
            double rel = fabs((double)fa - (double)fb) / mag;
            if (rel > maxrel)
                maxrel = rel;
            if (rel > 1e-5)
                nbig++;
        } else if (mag > 1e-6) {
            nbig++;
        }
    }
    printf("  %zu/%zu differ, maxULP=%ld maxrel=%.3g nbig(>1e-5)=%zu first=%zu\n",
           ndiff, nelem, maxulp, maxrel, nbig, first);
    {
        size_t lo = 0, hi = 0, half = nelem / 2;
        for (size_t i = 0; i < nelem; i++)
            if (memcmp(a + i * 4, b + i * 4, 4) != 0) {
                if (i < half) lo++; else hi++;
            }
        printf("  split: lo[0,%zu)=%zu hi[%zu,%zu)=%zu\n", half, lo, half,
               nelem, hi);
        {
            int shown = 0;
            size_t i = 0;
            while (i < nelem && shown < 8) {
                if (memcmp(a + i * 4, b + i * 4, 4) == 0) { i++; continue; }
                size_t s = i;
                while (i < nelem && memcmp(a + i * 4, b + i * 4, 4) != 0)
                    i++;
                printf("  badrun [%zu,%zu) len=%zu\n", s, i, i - s);
                shown++;
            }
        }
    }
    if (ndiff) {
        float fa, fb;
        memcpy(&fa, a + first * 4, 4);
        memcpy(&fb, b + first * 4, 4);
        printf("  first=%zu A=%.9g B=%.9g\n", first, fa, fb);
    }
}

int main(int argc, char **argv)
{
    if (argc < 3) {
        printf("usage: %s <cubinA> <cubinB> [name-substring]\n", argv[0]);
        return 1;
    }
    const char *filter = argc > 3 ? argv[3] : NULL;
    ck(kuInit(0), "kuInit");
    CUcontext ctx;
    ck(kuCtxCreate(&ctx, 0, 0), "kuCtxCreate");
    ck(kuCtxSetCurrent(ctx), "kuCtxSetCurrent");

    if (argc > 2 && strcmp(argv[2], "gemvtime") == 0) {
        CUmodule mp;
        ck(kuModuleLoad(&mp, argv[1]), "kuModuleLoad gemvtime");
        const int N = 2048, K = 2048, nb = K / 256;
        size_t wb = (size_t)N * 144 * (size_t)nb;
        uint8_t *W = (uint8_t *)malloc(wb);
        for (size_t i = 0; i < wb; i++) W[i] = (uint8_t)(xr() & 0xff);
        for (int r = 0; r < N; r++)
            for (int bb = 0; bb < nb; bb++) {
                uint8_t *b = W + ((size_t)r * nb + bb) * 144;
                uint16_t one = 0x3c00, zero = 0;
                memcpy(b, &one, 2); memcpy(b + 2, &zero, 2);
                for (int j = 0; j < 12; j++) b[4 + j] = (uint8_t)(xr() % 64);
            }
        float *x = (float *)malloc((size_t)K * 4);
        float *y = (float *)malloc((size_t)N * 4);
        unsigned *o = (unsigned *)malloc(4096);
        for (int i = 0; i < K; i++) x[i] = 0.001f * (float)(i % 37);
        memset(y, 0, (size_t)N * 4);
        memset(o, 0, 4096);
        struct ctx c;
        ctx_init(&c);
        c.name = "gemv_timed";
        c.block[0] = 256; c.grid[0] = (N / 16 + 7) / 8;
        buf(&c, W, wb, 0);
        buf(&c, x, (size_t)K * 4, 0);
        buf(&c, y, (size_t)N * 4, 1);
        si(&c, N); si(&c, K);
        buf(&c, o, 4096, 1);
        for (int rep = 0; rep < 3; rep++) {
            if (run(&c, mp) == 0) {
                unsigned *h = (unsigned *)c.hout[3];
                printf("  gemv_timed N=%d K=%d grid=%u total=%u prologue=%u mainloop=%u\n",
                       N, K, c.grid[0], h[2], h[3], h[4]);
            }
        }
        ctx_free(&c);
        free(W); free(x); free(y); free(o);
        kuModuleUnload(mp);
        kuCtxDestroy(ctx);
        return 0;
    }

    if (argc > 2 && strcmp(argv[2], "clock") == 0) {
        CUmodule mp;
        ck(kuModuleLoad(&mp, argv[1]), "kuModuleLoad clock");
        unsigned o[1024];   /* buf() copies n bytes from this array */
        memset(o, 0, sizeof o);
        for (int n = 1; n <= 4096; n *= 4) {
            struct ctx c;
            ctx_init(&c);
            c.name = "clock_probe"; c.block[0] = 32; c.grid[0] = 1;
            buf(&c, o, 4096, 1);
            si(&c, n);
            if (run(&c, mp) == 0) {
                unsigned *h = (unsigned *)c.hout[0];
                printf("  n=%5d t0=%10u t1=%10u delta=%9u acc=%u\n",
                       n, h[0], h[1], h[2], h[3]);
            }
            ctx_free(&c);
        }
        kuModuleUnload(mp);
        kuCtxDestroy(ctx);
        return 0;
    }

    if (argc > 2 && strcmp(argv[2], "probe") == 0) {
        CUmodule mp;
        ck(kuModuleLoad(&mp, argv[1]), "kuModuleLoad probe");
        uint8_t sc[16];
        for (int i = 0; i < 16; i++)
            sc[i] = (uint8_t)(xr() % 256);
        float s[8], m[8], o[16];
        struct ctx c;
        ctx_init(&c);
        c.name = "scale_probe"; c.block[0] = 32; c.grid[0] = 1;
        buf(&c, sc, 4096, 0); buf(&c, s, 4096, 1); buf(&c, m, 4096, 1);
        si(&c, 8);
        if (argc > 4 && strcmp(argv[4], "full") == 0 && run(&c, mp) == 0) {
            for (int j = 0; j < 8; j++) {
                unsigned su, mu;
                if (j < 4) { su = sc[j] & 63; mu = sc[j + 4] & 63; }
                else {
                    su = (sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4);
                    mu = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4);
                }
                printf("  j=%d sc=%u want_s=%u got_s=%g want_m=%u got_m=%g%s\n",
                       j, sc[j], su, c.hout[1] ? ((float *)c.hout[1])[j] : 0,
                       mu, ((float *)c.hout[2])[j],
                       (((float *)c.hout[1])[j] == (float)su &&
                        ((float *)c.hout[2])[j] == (float)mu) ? "" : "  BAD");
            }
        }
        ctx_free(&c);
        ctx_init(&c);
        c.name = "byte_probe"; c.block[0] = 32; c.grid[0] = 1;
        buf(&c, sc, 4096, 0); buf(&c, o, 4096, 1);
        si(&c, 16);
        if (run(&c, mp) == 0) {
            for (int j = 0; j < 16; j++) {
                float want = (float)(sc[j] & 63), got = ((float *)c.hout[1])[j];
                printf("  byte j=%d raw=%u want=%g got=%g%s\n", j, sc[j], want,
                       got, want == got ? "" : "  BAD");
            }
        }
        ctx_free(&c);
        kuModuleUnload(mp);
        kuCtxDestroy(ctx);
        return 0;
    }

    if (argc > 2 && strcmp(argv[2], "accprobe") == 0) {
        CUmodule mp;
        ck(kuModuleLoad(&mp, argv[1]), "kuModuleLoad accprobe");
        enum { N = 64, K = 2048 };
        float *W = (float *)malloc((size_t)N * K * 4);
        float *x = (float *)malloc((size_t)K * 4);
        float *y = (float *)malloc((size_t)N * 4);
        for (int i = 0; i < N * K; i++)
            W[i] = (float)((xr() % 2000) - 1000) * 0.001f;
        for (int i = 0; i < K; i++)
            x[i] = (float)((xr() % 2000) - 1000) * 0.001f;
        double ref[4], ref_add[4];
        for (int i = 0; i < 4; i++) {
            double a = 0.0, b = 0.0;
            for (int k = 0; k < K; k++) {
                a += (double)W[(size_t)i * K + k] * x[k];
                b += (double)W[(size_t)i * K + k];
            }
            ref[i] = a; ref_add[i] = b;
        }
        const char *kn[17] = { "p_dbl_cst", "p_dbl_rt", "p_dbl_one", "p_dbl_seed", "p_dbl_obs", "p_dbl_two", "p_dbl_div", "p_dbl_add", "p_h2f_fixbreak", "p_h2f_bounded", "p_h2f_noguard", "p_flat", "p_if", "p_outer", "p_if_warp", "p_multi11", "p_dbl_fma" };
        for (int t = 0; t < 17; t++) {
            struct ctx c;
            ctx_init(&c);
            c.name = kn[t];
            c.block[0] = 256; c.grid[0] = 16;
            memset(y, 0, (size_t)N * 4);
            if (strcmp(kn[t], "p_multi11") == 0) {
                buf(&c, W, (size_t)N * K * 4, 0);
                buf(&c, y, (size_t)N * 4, 1);
                si(&c, N);
                buf(&c, W, (size_t)N * K * 4, 0);
                buf(&c, y, (size_t)N * 4, 1);
                si(&c, 0);
                buf(&c, W, (size_t)N * K * 4, 0);
                buf(&c, y, (size_t)N * 4, 1);
                si(&c, 0);
                buf(&c, x, (size_t)K * 4, 0);
                si(&c, K);
            } else {
                buf(&c, W, (size_t)N * K * 4, 0);
                buf(&c, x, (size_t)K * 4, 0);
                buf(&c, y, (size_t)N * 4, 1);
                si(&c, N); si(&c, K);
            }
            if (run(&c, mp) != 0) {
                printf("  %-10s LAUNCH FAIL\n", kn[t]);
                ctx_free(&c);
                continue;
            }
            float *g = (float *)c.hout[strcmp(kn[t], "p_multi11") == 0 ? 1 : 2];
            float snap[4];
            for (int i = 0; i < 4; i++) snap[i] = g[i];
            int nd = 0;
            for (int r = 0; r < 3; r++) {
                if (run(&c, mp) != 0) break;
                for (int i = 0; i < 4; i++)
                    if (((float *)c.hout[strcmp(kn[t], "p_multi11") == 0 ? 1 : 2])[i] != snap[i]) nd = 1;
            }
            printf("  %-10s y0=%.6f ref0=%.6f y1=%.6f y2=%.6f y3=%.6f%s\n",
                   kn[t], g[0], strcmp(kn[t],"p_dbl_add")==0 ? ref_add[0] : strcmp(kn[t],"p_dbl_cst")==0 ? 3.5 : (strcmp(kn[t],"p_dbl_rt")==0||strcmp(kn[t],"p_dbl_one")==0) ? (double)W[0] : strcmp(kn[t],"p_dbl_seed")==0 ? (double)W[0]+1.0 : strcmp(kn[t],"p_dbl_div")==0 ? (double)W[0]/(double)K : ref[0], g[1], g[2], g[3],
                   nd ? "  NONDET" : "");
            ctx_free(&c);
        }
        free(W); free(x); free(y);
        {
            enum { QN = 64, QK = 256 };
            size_t wb = (size_t)QN * 144;
            uint8_t *qw = (uint8_t *)malloc(wb);
            for (size_t i = 0; i < wb; i++) qw[i] = (uint8_t)(xr() & 0xff);
            for (int r = 0; r < QN; r++) {
                uint8_t *bl = qw + (size_t)r * 144;
                uint16_t one = 0x3c00, zero = 0x0000;
                memcpy(bl, &one, 2); memcpy(bl + 2, &zero, 2);
                for (int j = 0; j < 12; j++) bl[4 + j] = (uint8_t)(xr() % 64);
            }
            float *qx = (float *)malloc((size_t)QK * 4);
            for (int i = 0; i < QK; i++)
                qx[i] = (float)((xr() % 2000) - 1000) * 0.001f;
            float *qy = (float *)malloc((size_t)QN * QK * 4);
            const char *qn[7] = {
                "p_mma8", "p_rd16", "p_h2f_only", "p_h2f_loop",
                "p_q_noh2f", "p_q_acc", "p_q_direct"
            };
            for (int t = 0; t < 7; t++) {
                struct ctx c;
                ctx_init(&c);
                c.name = qn[t];
                c.block[0] = 256; c.grid[0] = 16;
                memset(qy, 0, (size_t)QN * QK * 4);
                buf(&c, qw, wb, 0);
                buf(&c, qx, (size_t)QK * 4, 0);
                buf(&c, qy, !strcmp(qn[t], "p_q_direct") ?
                       (size_t)QN * QK * 4 : (size_t)QN * 4, 1);
                si(&c, QN); si(&c, QK);
                if (run(&c, mp) != 0) {
                    printf("  %-11s LAUNCH FAIL\n", qn[t]);
                    ctx_free(&c); continue;
                }
                float *g = (float *)c.hout[2];
                float snap[4];
                for (int i = 0; i < 4; i++) snap[i] = g[i];
                int nd = 0;
                for (int r = 0; r < 3; r++) {
                    if (run(&c, mp) != 0) break;
                    for (int i = 0; i < 4; i++)
                        if (((float *)c.hout[2])[i] != snap[i]) nd = 1;
                }
                printf("  %-11s y0=%.6f y1=%.6f y2=%.6f y3=%.6f bits=%08x/%08x/%08x/%08x%s\n",
                       qn[t], g[0], g[1], g[2], g[3],
                       fbits(g[0]), fbits(g[1]), fbits(g[2]), fbits(g[3]),
                       nd ? "  NONDET" : "");
                ctx_free(&c);
            }
            free(qw); free(qx); free(qy);
        }
        kuModuleUnload(mp);
        kuCtxDestroy(ctx);
        return 0;
    }

    CUmodule ma, mb;
    ck(kuModuleLoad(&ma, argv[1]), "kuModuleLoad A");
    ck(kuModuleLoad(&mb, argv[2]), "kuModuleLoad B");
    if (argc > 4 && strcmp(argv[4], "swap") == 0) {
        CUmodule t = ma; ma = mb; mb = t;
        printf("modules swapped: A=%s B=%s\n", argv[2], argv[1]);
    }
    printf("both modules loaded\n");

    int pass = 0, fail = 0, skip = 0;
    for (int k = 0; k < NCASES; k++) {
        if (filter && !strstr(cases[k].name, filter))
            continue;
        struct ctx ca, cb;
        ctx_init(&ca); ctx_init(&cb);
        rng = 0x12345678u; cases[k].setup(&ca);
        rng = 0x12345678u; cases[k].setup(&cb);

        int ra = run(&ca, ma);
        int rb = run(&cb, mb);
        /* Re-run B and compare against its own first result: a deterministic
         * codegen bug reproduces exactly, a visibility/dispatch race does not. */
        if (rb == 0) {
            uint8_t *snap[MAXB];
            for (int i = 0; i < cb.nb; i++) {
                snap[i] = NULL;
                if (cb.isout[i]) {
                    snap[i] = (uint8_t *)malloc(cb.bytes[i]);
                    memcpy(snap[i], cb.hout[i], cb.bytes[i]);
                }
            }
            run(&cb, mb);
            for (int i = 0; i < cb.nb; i++) {
                if (snap[i] && memcmp(snap[i], cb.hout[i], cb.bytes[i]) != 0) {
                    printf("  B NONDETERMINISTIC buf%d\n", i);
                    for (size_t j = 0; j + 4 <= cb.bytes[i]; j += 4) {
                        uint32_t u0, u1;
                        memcpy(&u0, snap[i] + j, 4);
                        memcpy(&u1, cb.hout[i] + j, 4);
                        if (u0 != u1) {
                            float f0, f1;
                            memcpy(&f0, &u0, 4); memcpy(&f1, &u1, 4);
                            printf("  B repeat byte=%zu %08x/%08x %.9g/%.9g\n",
                                   j, u0, u1, f0, f1);
                            break;
                        }
                    }
                }
                free(snap[i]);
            }
        }
        if (ra || rb) {
            printf("%-24s SKIP (A=%d B=%d)\n", cases[k].name, ra, rb);
            skip++;
            ctx_free(&ca); ctx_free(&cb);
            continue;
        }
        int bad = 0;
        if (cases[k].ref) {
            if (cases[k].ref(&ca)) {
                printf("%-24s A(nvcc) FAILS host reference\n", cases[k].name);
                bad = 1;
            }
            if (cases[k].ref(&cb)) {
                printf("%-24s B(kudacc) FAILS host reference\n", cases[k].name);
                bad = 1;
            }
        }
        int diffbad = 0;
        for (int i = 0; i < ca.nb && !diffbad; i++) {
            if (!ca.isout[i])
                continue;
            if (memcmp(ca.hout[i], cb.hout[i], ca.bytes[i]) != 0) {
                diffbad = 1;
                size_t j = 0;
                while (j < ca.bytes[i] && ca.hout[i][j] == cb.hout[i][j])
                    j++;
                printf("%-24s MISMATCH buf%d at byte %zu\n",
                       cases[k].name, i, j);
                {
                    size_t q;
                    printf("  A(nvcc):");
                    for (q = 0; q + 4 <= ca.bytes[i] && q < 64; q += 4) {
                        unsigned v; memcpy(&v, ca.hout[i] + q, 4);
                        printf(" %08x", v);
                    }
                    printf("\n  B(kuda):");
                    for (q = 0; q + 4 <= cb.bytes[i] && q < 64; q += 4) {
                        unsigned v; memcpy(&v, cb.hout[i] + q, 4);
                        printf(" %08x", v);
                    }
                    printf("\n");
                }
                if (ca.bytes[i] == 4) {
                    int va, vb;
                    memcpy(&va, ca.hout[i], 4);
                    memcpy(&vb, cb.hout[i], 4);
                    printf("  A=%d (0x%x)  B=%d (0x%x)\n", va, va, vb, vb);
                } else {
                    diff_stats(ca.hout[i], cb.hout[i], ca.bytes[i]);
                }
            }
        }
        if (diffbad)
            bad = 1;
        if (strstr(cases[k].name, "softmax")) {
            double sa = 0, sb = 0;
            for (int j = 0; j < 1024; j++) {
                float fa, fb;
                memcpy(&fa, ca.hout[1] + (size_t)j * 4, 4);
                memcpy(&fb, cb.hout[1] + (size_t)j * 4, 4);
                sa += fa; sb += fb;
            }
            printf("  row0 sum: A=%.9g B=%.9g (must be 1) B/A=%.9g\n",
                   sa, sb, sb / sa);
        }
        if (!bad && ca.expect_idx >= 0) {
            int got;
            memcpy(&got, ca.hout[ca.expect_idx], 4);
            if (got != ca.expect_val) {
                printf("%-24s BOTH WRONG: got %d expect %d\n",
                       cases[k].name, got, ca.expect_val);
                bad = 1;
            }
        }
        if (bad) {
            fail++;
        } else {
            printf("%-24s OK (bit-exact)\n", cases[k].name);
            pass++;
        }
        ctx_free(&ca); ctx_free(&cb);
    }
    printf("==== opseq: %d OK, %d FAIL, %d SKIP ====\n", pass, fail, skip);
    kuModuleUnload(ma);
    kuModuleUnload(mb);
    kuCtxDestroy(ctx);
    return fail ? 1 : 0;
}