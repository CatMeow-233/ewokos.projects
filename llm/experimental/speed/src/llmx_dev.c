/*
 * llmx_dev.c - device paths of the "speed" primitives (see llmx_speed.h):
 * chunked linear cross-entropy (llmx_dev_ce) and top-K + tail-bucket KL
 * (llmx_dev_kl_tail), in f32 on a libkuda device with the EXPERIMENTAL
 * kernel module ops_x (kuda/experimental/ops/x_*.cu).
 *
 * Module loading: CPU-sim builds (KUDA_SIM) always load the built-in
 * descriptor module kuda_sim_module_ops_x with kuModuleLoadData (an image
 * module on the sim can only bind the stable twins); real-CUDA builds load
 * module_path (ops_x.cubin) with kuModuleLoad as a second module in the
 * borrowed context.
 *
 * Only the ku* functions of DESIGN C6 are called (the 24 the Route B1 shim
 * implements, plus kuModuleLoadData under KUDA_SIM).  The context and the
 * stream are borrowed: this file never creates or destroys either.
 *
 * Schedule (DESIGN 3.2 / 3.3), C = min(chunk, V) rows of W per chunk,
 * Z = the ONLY logits buffer on the device, N x C floats:
 *
 *   CE pass 1, per chunk:  x_gemm_nt(H, Wb -> Z); [finite check];
 *                          x_lse_acc(Z -> mx, s); x_gather(Z, y -> zy)
 *   host:                  lse = mx + log(s) in double, loss, lse/coef = 1/N
 *   CE pass 2, per chunk:  x_gemm_nt; x_softmax_scale(Z, lse, coef);
 *                          x_scatter_add(Z, y, -1/N); x_gemm_nn_acc(Z, Wb -> gH);
 *                          cb: x_gemm_tn(Z, H -> gWb); sync; cb(row0, c, gWb)
 *
 *   KL pass 1, per chunk:  x_gemm_nt; [finite check]; x_lse_acc (full state);
 *                          x_gather(Z, ids -> zS); x_scatter_set(Z, ids, -inf);
 *                          x_lse_acc (tail state)
 *   host:                  llmx_kl_row_host per row (llmx_host.h, double)
 *   KL pass 2, per chunk:  x_gemm_nt; x_softmax_scale(Z, lse_eff, coef);
 *                          x_scatter_set(Z, ids, val); x_gemm_nn_acc -> gH;
 *                          cb: x_gemm_tn -> gWb; sync; cb
 *
 * [finite check] is the one addition to the DESIGN schedule: an
 * x_gemm_nn_acc of the logits chunk with a column of ones, accumulating the
 * row sums of ALL logits into fin[N].  fin[n] is finite iff every logit of
 * row n is finite (NaN and +-inf propagate through the sum; the sum itself
 * only overflows for |z| ~ FLT_MAX / V, which is reported the same way).
 * Without it a chunk of NaN logits would be skipped silently by x_lse_acc
 * (it ignores chunks whose max is -inf, and NaN never compares greater), so
 * non-finite H / W would give a plausible loss instead of the error the host
 * reference returns.  Every non-finite element of H or W makes at least one
 * logit non-finite (inf * x = +-inf, inf * 0 = NaN, NaN * x = NaN), so this
 * check rejects exactly the inputs the reference rejects, without reading
 * H or W back to the host.
 *
 * Tiled GEMMs (opt-in, DESIGN 3.2): with LLMX_DEV_TILED=1 (or, when that
 * variable is unset, LLM_X5090=1) the three large GEMMs of both passes --
 * the logits x_gemm_nt, the gH x_gemm_nn_acc and the gWb x_gemm_tn -- run
 * as x_gemm_nt_tile / x_gemm_nn_acc_tile / x_gemm_tn_tile, one 256-thread
 * CTA per output tile.  Same parameters, same result rule per output (one
 * accumulator, fmaf over k ascending; x_gemm_tile.h), so on the card the
 * results are meant to be bit-identical to the untiled kernels (not
 * verified on an RTX 5090); in the sim both run the same scalar twin.  The
 * finite check (N = 1 column) stays on x_gemm_nn_acc.  The schedule, the
 * buffers and the launch count do not change.  LLMX_DEV_TILED=0 forces the
 * untiled kernels (so does an empty LLMX_DEV_TILED).  The switch is read once,
 * in llmx_dev_open; llmx_dev_tiled reports the mode.
 *
 * Device buffers are allocated per call and freed on every path; the stream
 * is synchronised before every read-back, before every callback, before any
 * buffer is freed and before returning.
 */
#include <limits.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <kuda.h>
#include <llmx_speed.h>
#include "llmx_host.h"

#ifdef KUDA_SIM
#include <kuda_sim.h>
#include "xkernels.h"
#endif

/* ------------------------------------------------------------------ */
/* handle                                                              */
/* ------------------------------------------------------------------ */

enum {
    F_GEMM_NT,
    F_GEMM_NN_ACC,
    F_GEMM_TN,
    F_LSE_ACC,
    F_GATHER,
    F_SOFTMAX_SCALE,
    F_SCATTER_ADD,
    F_SCATTER_SET,
    F_COUNT,
    /* tiled GEMMs: looked up only when the tiled mode is on */
    F_GEMM_NT_TILE = F_COUNT,
    F_GEMM_NN_ACC_TILE,
    F_GEMM_TN_TILE,
    F_ALL
};

static const char *const fn_names[F_ALL] = {
    "x_gemm_nt",
    "x_gemm_nn_acc",
    "x_gemm_tn",
    "x_lse_acc",
    "x_gather",
    "x_softmax_scale",
    "x_scatter_add",
    "x_scatter_set",
    "x_gemm_nt_tile",
    "x_gemm_nn_acc_tile",
    "x_gemm_tn_tile",
};

/* output tile of each tiled GEMM (x_gemm_*_tile.cu), rows x columns */
static const int tile_bm[3] = { 64, 32, 64 }, tile_bn[3] = { 32, 32, 64 };

#define BLOCK      256
#define MAX_BLOCKS 0x7fffffffLL

/* f32 bit patterns for kuMemsetD32 */
#define F32_ONE      0x3f800000u
#define F32_NEG_INF  0xff800000u
#define F32_NAN      0x7fc00000u

struct llmx_dev {
    CUcontext ctx;              /* borrowed */
    CUstream stream;            /* borrowed */
    CUmodule mod;               /* ops_x, owned */
    CUfunction fn[F_ALL];
    int tiled;                  /* 1: large GEMMs use the _tile kernels */
    size_t launches;            /* launches of the current call */
    char err[320];
};

/* Per-call device buffers; 0 = not allocated. */
typedef struct {
    CUdeviceptr Z;      /* logits chunk [N*C] */
    CUdeviceptr mx, s;  /* full online LSE state [N] */
    CUdeviceptr mt, st; /* tail online LSE state [N] (KL) */
    CUdeviceptr fin;    /* row sums of all logits [N] (finite check) */
    CUdeviceptr ones;   /* [C] of 1.0f (finite check) */
    CUdeviceptr gat;    /* gathered logits [N*K] (zy for CE, zS for KL) */
    CUdeviceptr idx;    /* ids [N*K] int (y for CE) */
    CUdeviceptr val;    /* scatter values [N*K] */
    CUdeviceptr lse;    /* per-row lse / lse_eff [N] */
    CUdeviceptr coef;   /* per-row coef [N] */
    CUdeviceptr gWb;    /* weight-gradient chunk [C*E] (only with cb) */
} dbufs;

static void set_err(llmx_dev *d, const char *fmt, ...)
{
    va_list ap;

    va_start(ap, fmt);
    vsnprintf(d->err, sizeof(d->err), fmt, ap);
    va_end(ap);
}

static const char *ku_str(CUresult r)
{
    const char *s = NULL;

    if (kuGetErrorString(r, &s) != KUDA_SUCCESS || !s)
        s = "unknown error";
    return s;
}

static int ku_fail(llmx_dev *d, const char *what, CUresult r)
{
    set_err(d, "%s 失敗：%s（錯誤碼 %d）", what, ku_str(r), (int)r);
    return -1;
}

#define KU(call, what)                              \
    do {                                            \
        CUresult ku_r_ = (call);                    \
        if (ku_r_ != KUDA_SUCCESS) {                \
            ku_fail(d, (what), ku_r_);              \
            goto fail;                              \
        }                                           \
    } while (0)

#define TRY(expr)               \
    do {                        \
        if ((expr) != 0)        \
            goto fail;          \
    } while (0)

/* Tiled-GEMM switch: LLMX_DEV_TILED wins when set ("1" on, "0" or the empty
 * string off, like the other LLM_X5090 part variables); else LLM_X5090=1
 * turns it on.  Returns 1 / 0, or 2 when LLMX_DEV_TILED holds another value;
 * *explicit_on is 1 when LLMX_DEV_TILED=1 asked for it. */
static int tiled_switch(int *explicit_on)
{
    const char *v = getenv("LLMX_DEV_TILED");

    *explicit_on = 0;
    if (v) {
        if (strcmp(v, "1") == 0) {
            *explicit_on = 1;
            return 1;
        }
        return (*v == '\0' || strcmp(v, "0") == 0) ? 0 : 2;
    }
    v = getenv("LLM_X5090");
    return v && strcmp(v, "1") == 0;
}

llmx_dev *llmx_dev_open(CUcontext ctx, CUstream stream, const char *module_path)
{
    int tiled, tiled_explicit;
    llmx_dev *d;
    CUresult r;
    int i;

    if (!ctx) {
        printf("llmx_dev_open：沒有 context（ctx 為 NULL）\n");
        return NULL;
    }
    tiled = tiled_switch(&tiled_explicit);
    if (tiled == 2) {
        printf("llmx_dev_open：LLMX_DEV_TILED 只能是 0 或 1（現在是「%s」）\n",
               getenv("LLMX_DEV_TILED"));
        return NULL;
    }
    d = (llmx_dev *)calloc(1, sizeof(*d));
    if (!d) {
        printf("llmx_dev_open：記憶體不足\n");
        return NULL;
    }
    d->ctx = ctx;
    d->stream = stream;
#ifdef KUDA_SIM
    /* The sim binds the twins through the descriptor module; module_path
     * names a real cubin and is ignored here. */
    (void)module_path;
    r = kuModuleLoadData(&d->mod, &kuda_sim_module_ops_x);
    if (r != KUDA_SUCCESS) {
        printf("llmx_dev_open：載入模擬器實驗核心模組 ops_x 失敗：%s（錯誤碼 %d）\n",
               ku_str(r), (int)r);
        free(d);
        return NULL;
    }
#else
    if (!module_path || !*module_path) {
        printf("llmx_dev_open：沒有指定實驗核心模組 ops_x.cubin 的路徑\n");
        free(d);
        return NULL;
    }
    r = kuModuleLoad(&d->mod, module_path);
    if (r != KUDA_SUCCESS) {
        printf("llmx_dev_open：載入實驗核心模組 %s 失敗：%s（錯誤碼 %d）\n",
               module_path, ku_str(r), (int)r);
        free(d);
        return NULL;
    }
#endif
    for (i = 0; i < F_COUNT; i++) {
        r = kuModuleGetFunction(&d->fn[i], d->mod, fn_names[i]);
        if (r != KUDA_SUCCESS) {
            printf("llmx_dev_open：實驗核心模組裡找不到 %s：%s（錯誤碼 %d）\n",
                   fn_names[i], ku_str(r), (int)r);
            (void)kuModuleUnload(d->mod);
            free(d);
            return NULL;
        }
    }
    for (i = F_COUNT; tiled && i < F_ALL; i++) {
        r = kuModuleGetFunction(&d->fn[i], d->mod, fn_names[i]);
        if (r == KUDA_SUCCESS)
            continue;
        if (tiled_explicit) {
            printf("llmx_dev_open：LLMX_DEV_TILED=1，但實驗核心模組裡找不到 %s：%s（錯誤碼 %d）；"
                   "請用 kuda/scripts/build_cubins_sm120.sh 重新產生 ops_x.cubin\n",
                   fn_names[i], ku_str(r), (int)r);
            (void)kuModuleUnload(d->mod);
            free(d);
            return NULL;
        }
        printf("llmx_dev_open：實驗核心模組裡沒有 %s，分塊 GEMM 不啟用（LLM_X5090=1 的這一部分改回未分塊的核心）\n",
               fn_names[i]);
        tiled = 0;
    }
    d->tiled = tiled;
    return d;
}

void llmx_dev_close(llmx_dev *d)
{
    if (!d)
        return;
    /* Work queued on the borrowed stream may still use the module. */
    (void)kuStreamSynchronize(d->stream);
    (void)kuModuleUnload(d->mod);
    free(d);
}

const char *llmx_dev_error(const llmx_dev *d)
{
    return d ? d->err : "";
}

int llmx_dev_tiled(const llmx_dev *d)
{
    return d ? d->tiled : 0;
}

/* ------------------------------------------------------------------ */
/* launches: every kernelParams element points at a local of EXACTLY  */
/* the kernel parameter's type (CUdeviceptr for pointers, int)        */
/* ------------------------------------------------------------------ */

static int launch(llmx_dev *d, int f, long long count, void **params)
{
    long long blocks;
    CUresult r;

    if (count <= 0)
        return 0;
    blocks = (count + BLOCK - 1) / BLOCK;
    if (blocks > MAX_BLOCKS) {
        set_err(d, "%s：發射的 block 數 %lld 超過上限 %lld", fn_names[f], blocks, MAX_BLOCKS);
        return -1;
    }
    r = kuLaunchKernel(d->fn[f], (unsigned int)blocks, 1, 1, BLOCK, 1, 1, 0, d->stream,
                       params, NULL);
    if (r != KUDA_SUCCESS)
        return ku_fail(d, fn_names[f], r);
    d->launches++;
    return 0;
}

/* x_gemm_nt / x_gemm_nn_acc / x_gemm_tn (A, B, C, M, N, K), thread per (m,n) */
static int k_gemm(llmx_dev *d, int f, CUdeviceptr A, CUdeviceptr B, CUdeviceptr C,
                  int M, int N, int K)
{
    void *p[] = { &A, &B, &C, &M, &N, &K };

    return launch(d, f, (long long)M * N, p);
}

/* A large GEMM of the schedule: the untiled kernel f, or in the tiled mode
 * its _tile form with one 256-thread CTA per output tile (grid capped at
 * MAX_BLOCKS; the kernel strides over the tiles, so the cap is safe). */
static int k_gemm_big(llmx_dev *d, int f, CUdeviceptr A, CUdeviceptr B, CUdeviceptr C,
                      int M, int N, int K)
{
    void *p[] = { &A, &B, &C, &M, &N, &K };
    int t = f - F_GEMM_NT, ft = F_GEMM_NT_TILE + t;
    long long tiles;
    CUresult r;

    if (!d->tiled)
        return k_gemm(d, f, A, B, C, M, N, K);
    if (M <= 0 || N <= 0)
        return 0;
    tiles = (((long long)M + tile_bm[t] - 1) / tile_bm[t]) *
            (((long long)N + tile_bn[t] - 1) / tile_bn[t]);
    if (tiles > MAX_BLOCKS)
        tiles = MAX_BLOCKS;
    r = kuLaunchKernel(d->fn[ft], (unsigned int)tiles, 1, 1, BLOCK, 1, 1, 0, d->stream, p,
                       NULL);
    if (r != KUDA_SUCCESS)
        return ku_fail(d, fn_names[ft], r);
    d->launches++;
    return 0;
}

/* x_lse_acc (Z, rows, cols, mx, s), thread per row */
static int k_lse(llmx_dev *d, CUdeviceptr Z, int rows, int cols, CUdeviceptr mx, CUdeviceptr s)
{
    void *p[] = { &Z, &rows, &cols, &mx, &s };

    return launch(d, F_LSE_ACC, rows, p);
}

/* x_gather (Z, rows, cols, idx, k, off, out), thread per (r,i) */
static int k_gather(llmx_dev *d, CUdeviceptr Z, int rows, int cols, CUdeviceptr idx, int k,
                    int off, CUdeviceptr out)
{
    void *p[] = { &Z, &rows, &cols, &idx, &k, &off, &out };

    return launch(d, F_GATHER, (long long)rows * k, p);
}

/* x_softmax_scale (Z, rows, cols, lse, coef), thread per (r,c) */
static int k_softmax(llmx_dev *d, CUdeviceptr Z, int rows, int cols, CUdeviceptr lse,
                     CUdeviceptr coef)
{
    void *p[] = { &Z, &rows, &cols, &lse, &coef };

    return launch(d, F_SOFTMAX_SCALE, (long long)rows * cols, p);
}

/* x_scatter_add / x_scatter_set (Z, rows, cols, idx, k, off, val), thread per row */
static int k_scatter(llmx_dev *d, int f, CUdeviceptr Z, int rows, int cols, CUdeviceptr idx,
                     int k, int off, CUdeviceptr val)
{
    void *p[] = { &Z, &rows, &cols, &idx, &k, &off, &val };

    return launch(d, f, rows, p);
}

/* ------------------------------------------------------------------ */
/* buffers and shared checks                                           */
/* ------------------------------------------------------------------ */

static int mul_ok(size_t a, size_t b, size_t *out)
{
    if (b && a > SIZE_MAX / b)
        return 0;
    *out = a * b;
    return 1;
}

static int dalloc(llmx_dev *d, CUdeviceptr *p, size_t bytes, const char *what)
{
    CUresult r = kuMemAlloc(p, bytes);

    if (r != KUDA_SUCCESS) {
        *p = 0;
        set_err(d, "配置裝置記憶體 %s（%zu 位元組）失敗：%s（錯誤碼 %d）",
                what, bytes, ku_str(r), (int)r);
        return -1;
    }
    return 0;
}

/* Synchronise (results ignored: this runs on error paths too), then free
 * every buffer that was allocated. */
static void dbufs_free(llmx_dev *d, dbufs *b)
{
    CUdeviceptr *p[] = { &b->Z, &b->mx, &b->s, &b->mt, &b->st, &b->fin, &b->ones,
                         &b->gat, &b->idx, &b->val, &b->lse, &b->coef, &b->gWb };
    size_t i;

    (void)kuStreamSynchronize(d->stream);
    for (i = 0; i < sizeof(p) / sizeof(p[0]); i++)
        if (*p[i]) {
            (void)kuMemFree(*p[i]);
            *p[i] = 0;
        }
}

static int sync_stream(llmx_dev *d)
{
    CUresult r = kuStreamSynchronize(d->stream);

    return r == KUDA_SUCCESS ? 0 : ku_fail(d, "kuStreamSynchronize", r);
}

static int ranges_overlap(CUdeviceptr a, size_t an, CUdeviceptr b, size_t bn)
{
    return a < b + bn && b < a + an;
}

/* Problem shape after validation; all sizes fit int (and their products
 * fit size_t in bytes). */
typedef struct {
    size_t N, V, E, C, K;   /* K = 1 for CE */
    size_t nchunks;
} shape;

/*
 * Arguments shared by CE and KL: device pointers non-zero and 4-aligned,
 * N, V, E >= 1 and <= INT_MAX, chunk >= 1 (clamped to V), every buffer size
 * representable, every launch within the block limit, and gH not overlapping
 * H or W (gH is zeroed before pass 2 and accumulated into).
 */
static int check_shape(llmx_dev *d, const char *fn, CUdeviceptr H, CUdeviceptr W,
                       size_t N, size_t V, size_t E, size_t K, size_t chunk,
                       CUdeviceptr gH, shape *sh)
{
    size_t ne, ve, nc, ce, nv, nk, C;
    long long cnt[4];
    int i;

    if (!H || !W) {
        set_err(d, "%s：H 或 W 是空指標", fn);
        return -1;
    }
    if ((H & 3) || (W & 3) || (gH & 3)) {
        set_err(d, "%s：H、W、gH 必須 4 位元組對齊", fn);
        return -1;
    }
    if (N == 0 || V == 0 || E == 0 || chunk == 0) {
        set_err(d, "%s：N、V、E、chunk 都必須至少為 1（N=%zu V=%zu E=%zu chunk=%zu）",
                fn, N, V, E, chunk);
        return -1;
    }
    if (N > INT_MAX || V > INT_MAX || E > INT_MAX || K > INT_MAX) {
        set_err(d, "%s：維度超過 int 範圍（N=%zu V=%zu E=%zu K=%zu）", fn, N, V, E, K);
        return -1;
    }
    C = chunk < V ? chunk : V;
    if (!mul_ok(N, E, &ne) || !mul_ok(ne, 4, &ne) || !mul_ok(V, E, &ve) ||
        !mul_ok(ve, 4, &ve) || !mul_ok(N, C, &nc) || !mul_ok(nc, 4, &nc) ||
        !mul_ok(C, E, &ce) || !mul_ok(ce, 4, &ce) || !mul_ok(N, V, &nv) ||
        !mul_ok(nv, 4, &nv) || !mul_ok(N, K, &nk) || !mul_ok(nk, 4, &nk)) {
        set_err(d, "%s：緩衝區大小溢位（N=%zu V=%zu E=%zu K=%zu）", fn, N, V, E, K);
        return -1;
    }
    /* Largest launches: N*C (gemm_nt, softmax_scale), N*E (gemm_nn_acc),
     * C*E (gemm_tn), N*K (gather).  Refuse up front rather than after the
     * callback has already seen some chunks. */
    cnt[0] = (long long)N * (long long)C;
    cnt[1] = (long long)N * (long long)E;
    cnt[2] = (long long)C * (long long)E;
    cnt[3] = (long long)N * (long long)K;
    for (i = 0; i < 4; i++)
        if ((cnt[i] + BLOCK - 1) / BLOCK > MAX_BLOCKS) {
            set_err(d, "%s：問題太大，單次發射超過 %lld 個 block", fn, MAX_BLOCKS);
            return -1;
        }
    if (gH && (ranges_overlap(gH, ne, H, ne) || ranges_overlap(gH, ne, W, ve))) {
        set_err(d, "%s：gH 與 H 或 W 重疊", fn);
        return -1;
    }
    sh->N = N;
    sh->V = V;
    sh->E = E;
    sh->C = C;
    sh->K = K;
    sh->nchunks = (V + C - 1) / C;
    return 0;
}

static void fill_stats(llmx_dev_stats *st, const shape *sh, size_t passes, size_t launches)
{
    if (!st)
        return;
    st->chunks = sh->nchunks;
    st->passes = passes;
    st->launches = launches;
    st->peak_logit_bytes = sh->N * sh->C * 4;
    st->full_logit_bytes = sh->N * sh->V * 4;
}

/* Allocations shared by CE and KL (K = 1 for CE). */
static int alloc_common(llmx_dev *d, dbufs *b, const shape *sh, int want_tail, int want_cb)
{
    size_t N = sh->N, C = sh->C, E = sh->E, K = sh->K;

    TRY(dalloc(d, &b->Z, N * C * 4, "Z"));
    TRY(dalloc(d, &b->mx, N * 4, "mx"));
    TRY(dalloc(d, &b->s, N * 4, "s"));
    if (want_tail) {
        TRY(dalloc(d, &b->mt, N * 4, "mt"));
        TRY(dalloc(d, &b->st, N * 4, "st"));
    }
    TRY(dalloc(d, &b->fin, N * 4, "fin"));
    TRY(dalloc(d, &b->ones, C * 4, "ones"));
    TRY(dalloc(d, &b->gat, N * K * 4, "gather"));
    TRY(dalloc(d, &b->idx, N * K * 4, "ids"));
    TRY(dalloc(d, &b->val, N * K * 4, "val"));
    TRY(dalloc(d, &b->lse, N * 4, "lse"));
    TRY(dalloc(d, &b->coef, N * 4, "coef"));
    if (want_cb)
        TRY(dalloc(d, &b->gWb, C * E * 4, "gWb"));
    return 0;
fail:
    return -1;
}

/* Host copies of the per-row state read back after pass 1. */
typedef struct {
    float *mx, *s, *mt, *st, *fin, *gat, *lse, *coef, *val;
} hbufs;

static void hbufs_free(hbufs *h)
{
    free(h->mx);
    free(h->s);
    free(h->mt);
    free(h->st);
    free(h->fin);
    free(h->gat);
    free(h->lse);
    free(h->coef);
    free(h->val);
    memset(h, 0, sizeof(*h));
}

static int hbufs_alloc(llmx_dev *d, hbufs *h, size_t N, size_t K, int want_tail)
{
    memset(h, 0, sizeof(*h));
    h->mx = (float *)malloc(N * sizeof(float));
    h->s = (float *)malloc(N * sizeof(float));
    h->fin = (float *)malloc(N * sizeof(float));
    h->gat = (float *)malloc(N * K * sizeof(float));
    h->lse = (float *)malloc(N * sizeof(float));
    h->coef = (float *)malloc(N * sizeof(float));
    h->val = (float *)malloc(N * K * sizeof(float));
    if (want_tail) {
        h->mt = (float *)malloc(N * sizeof(float));
        h->st = (float *)malloc(N * sizeof(float));
    }
    if (!h->mx || !h->s || !h->fin || !h->gat || !h->lse || !h->coef || !h->val ||
        (want_tail && (!h->mt || !h->st))) {
        set_err(d, "主機記憶體不足");
        return -1;
    }
    return 0;
}

static int read_back(llmx_dev *d, float *dst, CUdeviceptr src, size_t n, const char *what)
{
    CUresult r = kuMemcpyDtoH(dst, src, n * sizeof(float));

    return r == KUDA_SUCCESS ? 0 : ku_fail(d, what, r);
}

/* Pass 1 per-row finite check: fin[n] = sum of all logits of row n. */
static int check_finite_rows(llmx_dev *d, const char *fn, const float *fin, size_t N)
{
    size_t n;

    for (n = 0; n < N; n++)
        if (!isfinite(fin[n])) {
            set_err(d, "%s：第 %zu 列的 logits 含非有限值（H 或 W 含 NaN/Inf，或 f32 溢位）",
                    fn, n);
            return -1;
        }
    return 0;
}

/* Pass 2 for both losses: per chunk logits -> gradient G in place ->
 * gH += G Wb, gWb = G^T H -> cb.  scatter_f/scatter_val: x_scatter_add with
 * -1/N (CE) or x_scatter_set with the per-id values (KL). */
static int pass2(llmx_dev *d, const char *fn, const shape *sh, dbufs *b, CUdeviceptr H,
                 CUdeviceptr W, CUdeviceptr gH, int scatter_f, llmx_chunk_cb cb, void *user)
{
    size_t v0;
    int N = (int)sh->N, E = (int)sh->E, K = (int)sh->K;

    if (gH)
        KU(kuMemsetD32(gH, 0, sh->N * sh->E), "kuMemsetD32(gH)");
    for (v0 = 0; v0 < sh->V; v0 += sh->C) {
        int c = (int)(sh->V - v0 < sh->C ? sh->V - v0 : sh->C);
        CUdeviceptr Wb = W + (CUdeviceptr)(v0 * sh->E * 4);

        TRY(k_gemm_big(d, F_GEMM_NT, H, Wb, b->Z, N, c, E));
        TRY(k_softmax(d, b->Z, N, c, b->lse, b->coef));
        TRY(k_scatter(d, scatter_f, b->Z, N, c, b->idx, K, (int)v0, b->val));
        if (gH)
            TRY(k_gemm_big(d, F_GEMM_NN_ACC, b->Z, Wb, gH, N, E, c));
        if (cb) {
            TRY(k_gemm_big(d, F_GEMM_TN, b->Z, H, b->gWb, c, E, N));
            TRY(sync_stream(d));
            if (cb(user, v0, (size_t)c, b->gWb) != 0) {
                set_err(d, "%s：回呼函式在第 %zu 列中止", fn, v0);
                goto fail;
            }
        }
    }
    return sync_stream(d);
fail:
    return -1;
}

/* ------------------------------------------------------------------ */
/* chunked cross-entropy                                               */
/* ------------------------------------------------------------------ */

int llmx_dev_ce(llmx_dev *d, CUdeviceptr H, CUdeviceptr W, const int *y,
                size_t N, size_t V, size_t E, size_t chunk,
                double *loss, CUdeviceptr gH, llmx_chunk_cb cb, void *user,
                llmx_dev_stats *stats)
{
    static const char fn[] = "llmx_dev_ce";
    dbufs b;
    hbufs h;
    shape sh;
    size_t n, v0;
    double L = 0.0;
    int two = gH != 0 || cb != NULL;
    int rc = -1;

    if (!d)
        return -1;
    d->err[0] = '\0';
    d->launches = 0;
    memset(&b, 0, sizeof(b));
    memset(&h, 0, sizeof(h));
    if (check_shape(d, fn, H, W, N, V, E, 1, chunk, gH, &sh))
        return -1;
    if (!y) {
        set_err(d, "%s：目標 y 是空指標", fn);
        return -1;
    }
    for (n = 0; n < N; n++)
        if (y[n] < 0 || (size_t)y[n] >= V) {
            set_err(d, "%s：目標 y[%zu] = %d 超出範圍 [0, %zu)", fn, n, y[n], V);
            return -1;
        }
    TRY(hbufs_alloc(d, &h, N, 1, 0));
    TRY(alloc_common(d, &b, &sh, 0, cb != NULL));

    KU(kuMemsetD32(b.mx, F32_NEG_INF, N), "kuMemsetD32(mx)");
    KU(kuMemsetD32(b.s, 0, N), "kuMemsetD32(s)");
    KU(kuMemsetD32(b.fin, 0, N), "kuMemsetD32(fin)");
    KU(kuMemsetD32(b.ones, F32_ONE, sh.C), "kuMemsetD32(ones)");
    KU(kuMemsetD32(b.gat, F32_NAN, N), "kuMemsetD32(zy)");   /* gather sentinel */
    KU(kuMemcpyHtoD(b.idx, y, N * sizeof(int)), "kuMemcpyHtoD(y)");

    /* pass 1: online LSE + target gather */
    for (v0 = 0; v0 < V; v0 += sh.C) {
        int c = (int)(V - v0 < sh.C ? V - v0 : sh.C);
        CUdeviceptr Wb = W + (CUdeviceptr)(v0 * E * 4);

        TRY(k_gemm_big(d, F_GEMM_NT, H, Wb, b.Z, (int)N, c, (int)E));
        TRY(k_gemm(d, F_GEMM_NN_ACC, b.Z, b.ones, b.fin, (int)N, 1, c));
        TRY(k_lse(d, b.Z, (int)N, c, b.mx, b.s));
        TRY(k_gather(d, b.Z, (int)N, c, b.idx, 1, (int)v0, b.gat));
    }
    TRY(sync_stream(d));
    TRY(read_back(d, h.mx, b.mx, N, "kuMemcpyDtoH(mx)"));
    TRY(read_back(d, h.s, b.s, N, "kuMemcpyDtoH(s)"));
    TRY(read_back(d, h.fin, b.fin, N, "kuMemcpyDtoH(fin)"));
    TRY(read_back(d, h.gat, b.gat, N, "kuMemcpyDtoH(zy)"));
    TRY(check_finite_rows(d, fn, h.fin, N));

    /* host step in double */
    for (n = 0; n < N; n++) {
        double lse = llmx_lse_final((double)h.mx[n], (double)h.s[n]), ln;
        if (llmx_ce_row_host(lse, (double)h.gat[n], N, &ln) || !isfinite((float)lse)) {
            set_err(d, "%s：第 %zu 列的 LSE 或目標 logit 不是有限值（lse=%g zy=%g）",
                    fn, n, lse, (double)h.gat[n]);
            goto fail;
        }
        L += ln;
        h.lse[n] = (float)lse;
        h.coef[n] = (float)(1.0 / (double)N);
        h.val[n] = (float)(-1.0 / (double)N);
    }

    if (two) {
        KU(kuMemcpyHtoD(b.lse, h.lse, N * sizeof(float)), "kuMemcpyHtoD(lse)");
        KU(kuMemcpyHtoD(b.coef, h.coef, N * sizeof(float)), "kuMemcpyHtoD(coef)");
        KU(kuMemcpyHtoD(b.val, h.val, N * sizeof(float)), "kuMemcpyHtoD(val)");
        TRY(pass2(d, fn, &sh, &b, H, W, gH, F_SCATTER_ADD, cb, user));
    }
    if (loss)
        *loss = L;
    fill_stats(stats, &sh, two ? 2 : 1, d->launches);
    rc = 0;
fail:
    dbufs_free(d, &b);
    hbufs_free(&h);
    return rc;
}

/* ------------------------------------------------------------------ */
/* top-K + tail-bucket KL                                              */
/* ------------------------------------------------------------------ */

/*
 * DEVICE-SIDE CHOICE OF log q_tail (workaround in this file; llmx_host.h is
 * unchanged and the double reference is unaffected).
 *
 * llmx_kl_row_host forms log q_tail = lse_tail - lse.  On the device both
 * are f32-derived values of magnitude ~|z|, so that difference carries an
 * absolute error of a few ulp(|lse|) (~5e-7 at |lse| ~ 7, ~4e-6 at 50), i.e.
 * a RELATIVE error of q_tail of that size whatever q_tail is.  The masked
 * tail LSE is the only accurate source when q_tail is small (the reason
 * DESIGN 3.3 forbids 1 - sum p_S there).  But the tail gradient factor
 * (1 - r), r = p_T(tail) / q_tail, has condition number r / |1 - r| with
 * respect to q_tail: when the teacher and the student put similar mass on S
 * (r close to 1; typical for small K, large V), a 5e-7 relative error of
 * q_tail becomes a 5e-2 relative error of the tail gradient (measured on
 * the sim: up to 4e-3 norm-wise for V = 1000, K = 1).
 *
 * When P_S(S) = sum_i exp(zS_i - lse) <= 1/2, log q_tail = log1p(-P_S(S))
 * is well conditioned: each gathered p_S(i) = exp(zS_i - lse) uses the same
 * f32-derived lse, so it still carries the absolute error of zS_i - lse (a
 * few ulp(|lse|)), but that error reaches log q_tail multiplied by
 * P_S / q_tail <= 1, against about 2 ulp(|lse|) at full weight for
 * lse_tail - lse in the masked form (the gain is this conditioning factor,
 * not a smaller per-term error).  So the device passes
 *     lse_tail' = lse + log1p(-P_S(S))   if P_S(S) <= 1/2 and the tail is
 *                                        not empty,
 *     lse_tail' = lse_tail (masked)      otherwise,
 * to llmx_kl_row_host.  Both are exact expressions of the same quantity;
 * the masked LSE is still computed (pass 1) and used whenever q_tail < 1/2,
 * which includes every small-tail case of DESIGN 3.3.
 */
static double tail_lse_for_host(double lse, double lse_tail, const double *zS, size_t K)
{
    double ps = 0.0;
    size_t i;

    if (lse_tail == -INFINITY || !isfinite(lse))
        return lse_tail;
    for (i = 0; i < K; i++)
        ps += exp(zS[i] - lse);
    if (!(ps <= 0.5))
        return lse_tail;            /* small tail (or NaN): masked LSE */
    return lse + log1p(-ps);
}

int llmx_dev_kl_tail(llmx_dev *d, CUdeviceptr H, CUdeviceptr W, const llmx_topk *t,
                     size_t N, size_t V, size_t E, size_t chunk,
                     double *loss, CUdeviceptr gH, llmx_chunk_cb cb, void *user,
                     llmx_dev_stats *stats)
{
    static const char fn[] = "llmx_dev_kl_tail";
    dbufs b;
    hbufs h;
    shape sh;
    size_t n, i, K, v0;
    double L = 0.0, *zS = NULL, *val = NULL;
    int two = gH != 0 || cb != NULL;
    int rc = -1;

    if (!d)
        return -1;
    d->err[0] = '\0';
    d->launches = 0;
    memset(&b, 0, sizeof(b));
    memset(&h, 0, sizeof(h));
    if (!t) {
        set_err(d, "%s：老師資料 t 是空指標", fn);
        return -1;
    }
    K = t->K;
    if (check_shape(d, fn, H, W, N, V, E, K == 0 ? 1 : K, chunk, gH, &sh))
        return -1;
    {
        char why[256];
        if (llmx_topk_validate(t, N, V, why, sizeof(why))) {
            set_err(d, "%s：老師資料不合法：%s", fn, why);
            return -1;
        }
    }
    TRY(hbufs_alloc(d, &h, N, K, 1));
    zS = (double *)malloc(K * sizeof(double));
    val = (double *)malloc(K * sizeof(double));
    if (!zS || !val) {
        set_err(d, "主機記憶體不足");
        goto fail;
    }
    TRY(alloc_common(d, &b, &sh, 1, cb != NULL));

    KU(kuMemsetD32(b.mx, F32_NEG_INF, N), "kuMemsetD32(mx)");
    KU(kuMemsetD32(b.s, 0, N), "kuMemsetD32(s)");
    KU(kuMemsetD32(b.mt, F32_NEG_INF, N), "kuMemsetD32(mt)");
    KU(kuMemsetD32(b.st, 0, N), "kuMemsetD32(st)");
    KU(kuMemsetD32(b.fin, 0, N), "kuMemsetD32(fin)");
    KU(kuMemsetD32(b.ones, F32_ONE, sh.C), "kuMemsetD32(ones)");
    KU(kuMemsetD32(b.gat, F32_NAN, N * K), "kuMemsetD32(zS)");     /* gather sentinel */
    KU(kuMemsetD32(b.val, F32_NEG_INF, N * K), "kuMemsetD32(mask)"); /* pass-1 mask */
    KU(kuMemcpyHtoD(b.idx, t->ids, N * K * sizeof(int)), "kuMemcpyHtoD(ids)");

    /* pass 1: full LSE, gather zS, mask S with -inf, tail LSE */
    for (v0 = 0; v0 < V; v0 += sh.C) {
        int c = (int)(V - v0 < sh.C ? V - v0 : sh.C);
        CUdeviceptr Wb = W + (CUdeviceptr)(v0 * E * 4);

        TRY(k_gemm_big(d, F_GEMM_NT, H, Wb, b.Z, (int)N, c, (int)E));
        TRY(k_gemm(d, F_GEMM_NN_ACC, b.Z, b.ones, b.fin, (int)N, 1, c));
        TRY(k_lse(d, b.Z, (int)N, c, b.mx, b.s));
        TRY(k_gather(d, b.Z, (int)N, c, b.idx, (int)K, (int)v0, b.gat));
        TRY(k_scatter(d, F_SCATTER_SET, b.Z, (int)N, c, b.idx, (int)K, (int)v0, b.val));
        TRY(k_lse(d, b.Z, (int)N, c, b.mt, b.st));
    }
    TRY(sync_stream(d));
    TRY(read_back(d, h.mx, b.mx, N, "kuMemcpyDtoH(mx)"));
    TRY(read_back(d, h.s, b.s, N, "kuMemcpyDtoH(s)"));
    TRY(read_back(d, h.mt, b.mt, N, "kuMemcpyDtoH(mt)"));
    TRY(read_back(d, h.st, b.st, N, "kuMemcpyDtoH(st)"));
    TRY(read_back(d, h.fin, b.fin, N, "kuMemcpyDtoH(fin)"));
    TRY(read_back(d, h.gat, b.gat, N * K, "kuMemcpyDtoH(zS)"));
    TRY(check_finite_rows(d, fn, h.fin, N));

    /* host step per row, in double (llmx_host.h, shared with the reference) */
    for (n = 0; n < N; n++) {
        double lse = llmx_lse_final((double)h.mx[n], (double)h.s[n]);
        double lse_tail = llmx_lse_final((double)h.mt[n], (double)h.st[n]);
        double ln, lse_eff, coef;

        for (i = 0; i < K; i++)
            zS[i] = (double)h.gat[n * K + i];
        lse_tail = tail_lse_for_host(lse, lse_tail, zS, K);
        if (llmx_kl_row_host(lse, lse_tail, zS, t, n, N, &ln, &lse_eff, &coef, val) ||
            !isfinite((float)lse_eff)) {
            if (!isfinite(lse))
                set_err(d, "%s：第 %zu 列的學生 LSE 不是有限值（%g）", fn, n, lse);
            else
                set_err(d, "%s：第 %zu 列的數值不是有限值（學生 logit 或 lse_eff 溢位）", fn, n);
            goto fail;
        }
        L += ln;
        h.lse[n] = (float)lse_eff;
        h.coef[n] = (float)coef;
        for (i = 0; i < K; i++)
            h.val[n * K + i] = (float)val[i];
    }

    if (two) {
        KU(kuMemcpyHtoD(b.lse, h.lse, N * sizeof(float)), "kuMemcpyHtoD(lse_eff)");
        KU(kuMemcpyHtoD(b.coef, h.coef, N * sizeof(float)), "kuMemcpyHtoD(coef)");
        KU(kuMemcpyHtoD(b.val, h.val, N * K * sizeof(float)), "kuMemcpyHtoD(val)");
        TRY(pass2(d, fn, &sh, &b, H, W, gH, F_SCATTER_SET, cb, user));
    }
    if (loss)
        *loss = L;
    fill_stats(stats, &sh, two ? 2 : 1, d->launches);
    rc = 0;
fail:
    dbufs_free(d, &b);
    hbufs_free(&h);
    free(zS);
    free(val);
    return rc;
}
