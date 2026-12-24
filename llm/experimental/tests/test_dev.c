/*
 * test_dev.c - CPU-sim test of the device paths llmx_dev_ce and
 * llmx_dev_kl_tail (llm/experimental/speed/src/llmx_dev.c) against the FP64
 * host references llmx_ref_ce_full / llmx_ref_kl_tail (llmx_ref.c).
 *
 * The program creates its own context and stream with the public API and
 * destroys them at the end (never run it in a process that also loads an
 * engine).  H and W are f32 on the device; the references get the SAME f32
 * values widened to double, so the comparison measures only the device
 * algorithm (f32 kernels + host steps), not input rounding.
 *
 * Coverage
 *   - matrix N {1,3,64} x V {1,2,53,257,1000} x E {1,8,256} x logit scale
 *     {small (max|z| ~ 1), large (max|z| ~ 50)} x chunk {1,7,64,V-1,V,V+5,
 *     4096} (deduplicated, chunk >= 1): CE with gH and gW (from the callback)
 *     and KL for every K in {1,2,8,32,V} (K <= V), with and without
 *     log_ptail (K == V only in its valid configuration: empty teacher tail);
 *     teacher ids shuffled (unsorted) so they straddle chunk boundaries;
 *   - targets / ids exactly at chunk boundaries;
 *   - teacher == student (zero gradient), tiny student tail (q_tail < 1e-7,
 *     built deliberately), tail factor r = p_T(tail)/q_tail close to 1
 *     (strict DESIGN metric), worked example V=3 K=2 of DESIGN 3.3;
 *   - modes: loss only (1 pass), gH only, cb only, both; the callback sees
 *     every row range exactly once and in order; gW assembled from the
 *     callback; callback abort; stats fields and launch counts;
 *   - every error path: bad arguments, y out of range, bad payloads
 *     (duplicate ids, ids out of range, NaN/+inf teacher values, bad logZ /
 *     log_ptail, K out of range), K == V with a teacher tail mass above
 *     LLMX_TEACHER_TOL (a smaller one is dropped: same results as NULL),
 *     non-finite H / W and f32 overflow of the logits; after an
 *     error the handle keeps working and llmx_dev_error is cleared.
 *
 * Tolerances (DESIGN 3.2): |dL| <= 1e-5 * max(1, |L|); gradients norm-wise,
 * max|dev - ref| / max|ref| <= 3e-5.  When the reference gradient is zero
 * (teacher == student) the device gradient is compared with the CE gradient
 * of the same problem as the scale (documented at that check).  A gradient
 * that misses the max|ref| metric is accepted through one of two explicit,
 * COUNTED fallbacks (printed in the summary, never silent; their counts and
 * worst values are bounded by FB_* checks at the end, see main):
 *   - cancellation scale (cancel_scale): any gradient that misses the
 *     max|ref| metric may be measured against sum |G| |W| (gH) or
 *     sum |G| |H| (gW) instead, still at 3e-5.  Sound for every shape: an
 *     f32 dot product has |err| <= ~u * sum |terms|, whatever the result.
 *     It matters where an entry is a cancelling sum (rows of G sum to 0):
 *     E == 1 with few rows, but also near-converged runs (observed: E = 256
 *     with N = 1, and N = 64 with E = 1);
 *   - f32 resolution floor (res_floor): lse is passed to the kernels as an
 *     f32 by design, so every gradient entry carries an absolute error of
 *     ~2^-24 * max(1, |lse|) / N; nearly converged rows (p ~ 1 - 1e-7)
 *     have gradients of that size.  Accepted if within 4 x that floor.
 * and gradients entirely below FLT_MIN use FLT_MIN as the denominator.
 *
 * Device-memory accounting (optional, needs GNU ld --wrap): when built with
 * -DLLMX_TEST_WRAP and the --wrap flags below, the test interposes the ku*
 * calls of llmx_dev.c to (a) count live device bytes: no leak on any path,
 * peak bytes of a call within the documented bound, no allocation as large
 * as the full N x V logits when chunk < V; (b) inject a failure into the
 * k-th ku* call for every k of a run: each must return -1 (except the final
 * clean-up synchronisation, whose result is ignored by design) with a
 * message and without leaking.  Without the flags those checks are skipped
 * (略過) and everything else still runs.
 *
 * Build and run (POSIX sh; outputs only under llm/build/ or a scratch dir):
 *
 *   P=/path/to/ewokos/projects; K=$P/kuda; X=$K/experimental/ops
 *   S=$P/llm/experimental/speed; OUT=$P/llm/build/x_tests; mkdir -p "$OUT"
 *   KSRC=$(ls "$K"/libs/kuda/src/[a-z]*.c |
 *          grep -v -e '/backend_ga10b\.c$' -e '/backend_orin\.c$' -e '/ga10b\.c$')
 *   WRAP="-DLLMX_TEST_WRAP -Wl,--wrap=kuMemAlloc_v2,--wrap=kuMemFree_v2"
 *   WRAP="$WRAP,--wrap=kuMemsetD32_v2,--wrap=kuMemcpyHtoD_v2,--wrap=kuMemcpyDtoH_v2"
 *   WRAP="$WRAP,--wrap=kuLaunchKernel,--wrap=kuStreamSynchronize,--wrap=kuModuleGetFunction"
 *   cc -std=gnu99 -Wall -Wextra -O2 -DKUDA_SIM $WRAP \
 *      -I"$K/include" -I"$K/libs/kuda/src" -I"$X" -I"$S/include" -I"$S/src" \
 *      -x c "$X"/x_*.cu -x none $KSRC "$X"/sim_xkernels.c \
 *      "$S/src/llmx_dev.c" "$S/src/llmx_ref.c" \
 *      "$P/llm/experimental/tests/test_dev.c" -lm -lpthread -o "$OUT/test_dev"
 *   "$OUT/test_dev"            # add -q to print only failures and the summary
 *
 * (Drop $WRAP for a build without the accounting checks.)  Output: one line
 * per check group ("ok" / "FAIL"), a measurement block, and the final line
 * "dev: N passed, M failed"; exit status 1 on any failure.
 */
#include <kuda.h>
#include <llmx_speed.h>
#include <float.h>
#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TOL_LOSS 1e-5
#define TOL_GRAD 3e-5

static int g_pass, g_fail, g_quiet;
static CUstream g_st;

static void check(int ok, const char *fmt, ...)
{
    va_list ap;

    if (ok)
        g_pass++;
    else
        g_fail++;
    if (ok && g_quiet)
        return;
    printf("%s ", ok ? "ok  " : "FAIL");
    va_start(ap, fmt);
    vprintf(fmt, ap);
    va_end(ap);
    printf("\n");
}

#define CK(x)                                                               \
    do {                                                                    \
        CUresult ck_r_ = (x);                                               \
        if (ck_r_ != KUDA_SUCCESS) {                                        \
            printf("FAIL %s -> %d (line %d)\n", #x, (int)ck_r_, __LINE__);  \
            exit(1);                                                        \
        }                                                                   \
    } while (0)

static void *xmalloc(size_t n)
{
    void *p = malloc(n ? n : 1);

    if (!p) {
        printf("FAIL out of host memory\n");
        exit(1);
    }
    return p;
}

/* ------------------------------------------------------------------ */
/* PRNG (xorshift64*), fixed seed                                      */
/* ------------------------------------------------------------------ */

static uint64_t g_rng = 0x9e3779b97f4a7c15ull;

static uint64_t rnd64(void)
{
    g_rng ^= g_rng >> 12;
    g_rng ^= g_rng << 25;
    g_rng ^= g_rng >> 27;
    return g_rng * 0x2545f4914f6cdd1dull;
}

/* uniform in [-1, 1) */
static double urand(void)
{
    return (double)(rnd64() >> 11) * (2.0 / 9007199254740992.0) - 1.0;
}

/* Every test section starts from its own fixed seed, so the draws do not
 * depend on which sections ran before (e.g. with or without the --wrap
 * checks). */
static void reseed(uint64_t s)
{
    g_rng = 0x9e3779b97f4a7c15ull ^ (s * 0xbf58476d1ce4e5b9ull);
    if (!g_rng)
        g_rng = 1;
}

static size_t rndn(size_t n)
{
    return (size_t)(rnd64() % n);
}

/* ------------------------------------------------------------------ */
/* device-memory accounting and fault injection (GNU ld --wrap)        */
/* ------------------------------------------------------------------ */

#ifdef LLMX_TEST_WRAP
CUresult __real_kuMemAlloc_v2(CUdeviceptr *p, size_t n);
CUresult __real_kuMemFree_v2(CUdeviceptr p);
CUresult __real_kuMemsetD32_v2(CUdeviceptr p, unsigned int v, size_t n);
CUresult __real_kuMemcpyHtoD_v2(CUdeviceptr dst, const void *src, size_t n);
CUresult __real_kuMemcpyDtoH_v2(void *dst, CUdeviceptr src, size_t n);
CUresult __real_kuLaunchKernel(CUfunction f, unsigned int gx, unsigned int gy, unsigned int gz,
                               unsigned int bx, unsigned int by, unsigned int bz,
                               unsigned int shm, CUstream s, void **params, void **extra);
CUresult __real_kuStreamSynchronize(CUstream s);
CUresult __real_kuModuleGetFunction(CUfunction *hfunc, CUmodule hmod, const char *name);

CUresult __wrap_kuMemAlloc_v2(CUdeviceptr *p, size_t n);
CUresult __wrap_kuMemFree_v2(CUdeviceptr p);
CUresult __wrap_kuMemsetD32_v2(CUdeviceptr p, unsigned int v, size_t n);
CUresult __wrap_kuMemcpyHtoD_v2(CUdeviceptr dst, const void *src, size_t n);
CUresult __wrap_kuMemcpyDtoH_v2(void *dst, CUdeviceptr src, size_t n);
CUresult __wrap_kuLaunchKernel(CUfunction f, unsigned int gx, unsigned int gy, unsigned int gz,
                               unsigned int bx, unsigned int by, unsigned int bz,
                               unsigned int shm, CUstream s, void **params, void **extra);
CUresult __wrap_kuStreamSynchronize(CUstream s);
CUresult __wrap_kuModuleGetFunction(CUfunction *hfunc, CUmodule hmod, const char *name);

#define MAXALLOC 512
static struct {
    CUdeviceptr p;
    size_t n;
} g_al[MAXALLOC];
static size_t g_live, g_peak, g_big, g_nlive;
static unsigned long g_ops, g_fail_at;   /* fail the g_fail_at-th op (0 = never) */
static unsigned long g_nalloc;           /* successful kuMemAlloc calls */

static int inject(void)
{
    return ++g_ops == g_fail_at;
}

CUresult __wrap_kuMemAlloc_v2(CUdeviceptr *p, size_t n)
{
    CUresult r;
    size_t i;

    if (inject())
        return KUDA_ERROR_OUT_OF_MEMORY;
    r = __real_kuMemAlloc_v2(p, n);
    if (r != KUDA_SUCCESS)
        return r;
    for (i = 0; i < MAXALLOC && g_al[i].p; i++)
        ;
    if (i == MAXALLOC) {
        printf("FAIL allocation table full\n");
        exit(1);
    }
    g_al[i].p = *p;
    g_al[i].n = n;
    g_nalloc++;
    g_live += n;
    g_nlive++;
    if (g_live > g_peak)
        g_peak = g_live;
    if (n > g_big)
        g_big = n;
    return r;
}

CUresult __wrap_kuMemFree_v2(CUdeviceptr p)
{
    size_t i;

    for (i = 0; i < MAXALLOC; i++)
        if (p && g_al[i].p == p) {
            g_live -= g_al[i].n;
            g_nlive--;
            g_al[i].p = 0;
            break;
        }
    return __real_kuMemFree_v2(p);
}

CUresult __wrap_kuMemsetD32_v2(CUdeviceptr p, unsigned int v, size_t n)
{
    return inject() ? KUDA_ERROR_INVALID_VALUE : __real_kuMemsetD32_v2(p, v, n);
}

CUresult __wrap_kuMemcpyHtoD_v2(CUdeviceptr dst, const void *src, size_t n)
{
    return inject() ? KUDA_ERROR_INVALID_VALUE : __real_kuMemcpyHtoD_v2(dst, src, n);
}

CUresult __wrap_kuMemcpyDtoH_v2(void *dst, CUdeviceptr src, size_t n)
{
    return inject() ? KUDA_ERROR_INVALID_VALUE : __real_kuMemcpyDtoH_v2(dst, src, n);
}

/* Kernel name of every function handle looked up (no fault injection:
 * the op counter covers the calls of llmx_dev_ce / _kl_tail only). */
#define MAXFN 256
static struct {
    CUfunction f;
    const char *name;   /* fn_names[] of llmx_dev.c: static strings */
} g_fn[MAXFN];
static size_t g_nfn;

CUresult __wrap_kuModuleGetFunction(CUfunction *hfunc, CUmodule hmod, const char *name)
{
    CUresult r = __real_kuModuleGetFunction(hfunc, hmod, name);

    if (r == KUDA_SUCCESS && g_nfn < MAXFN) {
        g_fn[g_nfn].f = *hfunc;
        g_fn[g_nfn].name = name;
        g_nfn++;
    }
    return r;
}

static const char *fn_name(CUfunction f)
{
    size_t i;

    for (i = g_nfn; i-- > 0;)
        if (g_fn[i].f == f)
            return g_fn[i].name;
    return "?";
}

/* Every successful-or-not launch, in order (tiled_mode checks it): grid,
 * kernel name and, for the x_gemm_* kernels (A, B, C, M, N, K), C/M/N/K. */
#define MAXGX 4096
typedef struct {
    unsigned gx;
    const char *name;
    CUdeviceptr C;
    int M, N, K;
} launch_rec;
static launch_rec g_lr[MAXGX];
static size_t g_ngx;

CUresult __wrap_kuLaunchKernel(CUfunction f, unsigned int gx, unsigned int gy, unsigned int gz,
                               unsigned int bx, unsigned int by, unsigned int bz,
                               unsigned int shm, CUstream s, void **params, void **extra)
{
    if (g_ngx < MAXGX) {
        launch_rec *l = &g_lr[g_ngx];

        memset(l, 0, sizeof(*l));
        l->gx = gx;
        l->name = fn_name(f);
        if (params && strncmp(l->name, "x_gemm_", 7) == 0) {
            l->C = *(CUdeviceptr *)params[2];
            l->M = *(int *)params[3];
            l->N = *(int *)params[4];
            l->K = *(int *)params[5];
        }
    }
    g_ngx++;
    if (inject())
        return KUDA_ERROR_LAUNCH_FAILED;
    return __real_kuLaunchKernel(f, gx, gy, gz, bx, by, bz, shm, s, params, extra);
}

CUresult __wrap_kuStreamSynchronize(CUstream s)
{
    return inject() ? KUDA_ERROR_LAUNCH_FAILED : __real_kuStreamSynchronize(s);
}

#define HAVE_WRAP 1
#else
#define HAVE_WRAP 0
#define MAXGX 1
typedef struct {
    unsigned gx;
    const char *name;
    CUdeviceptr C;
    int M, N, K;
} launch_rec;
static launch_rec g_lr[MAXGX];
static size_t g_ngx;
static size_t g_live, g_peak, g_big, g_nlive;
static unsigned long g_ops, g_fail_at;
static unsigned long g_nalloc;
#endif

/* Snapshot before a device call; mem_after() checks for leaks and returns
 * the extra peak / largest allocation of the call. */
typedef struct {
    size_t live, nlive;
} memsnap;

static memsnap mem_before(void)
{
    memsnap m;

    m.live = g_live;
    m.nlive = g_nlive;
    g_peak = g_live;
    g_big = 0;
    return m;
}

static int mem_leak_free(memsnap m)
{
    return g_live == m.live && g_nlive == m.nlive;
}

/* ------------------------------------------------------------------ */
/* problems                                                            */
/* ------------------------------------------------------------------ */

typedef struct {
    size_t N, V, E;
    float *Hf, *Wf;        /* host f32 */
    double *Hd, *Wd;       /* the same values in double */
    double *z;             /* double logits [N*V] of the f32 inputs */
    CUdeviceptr H, W;      /* device copies */
} problem;

static void logits_of(problem *p)
{
    size_t n, v, k;

    for (n = 0; n < p->N; n++)
        for (v = 0; v < p->V; v++) {
            double a = 0.0;
            for (k = 0; k < p->E; k++)
                a += p->Hd[n * p->E + k] * p->Wd[v * p->E + k];
            p->z[n * p->V + v] = a;
        }
}

static void problem_upload(problem *p)
{
    CK(kuMemAlloc(&p->H, p->N * p->E * 4));
    CK(kuMemAlloc(&p->W, p->V * p->E * 4));
    CK(kuMemcpyHtoD(p->H, p->Hf, p->N * p->E * 4));
    CK(kuMemcpyHtoD(p->W, p->Wf, p->V * p->E * 4));
}

/* Refresh the double copies and logits from Hf/Wf and re-upload. */
static void problem_sync(problem *p)
{
    size_t i;

    for (i = 0; i < p->N * p->E; i++)
        p->Hd[i] = p->Hf[i];
    for (i = 0; i < p->V * p->E; i++)
        p->Wd[i] = p->Wf[i];
    logits_of(p);
    CK(kuMemcpyHtoD(p->H, p->Hf, p->N * p->E * 4));
    CK(kuMemcpyHtoD(p->W, p->Wf, p->V * p->E * 4));
}

/* Random H, W in [-1,1), then W scaled so that max|z| == zmax (computed in
 * double on the f32 values, then rounded to f32 again). */
static void problem_init(problem *p, size_t N, size_t V, size_t E, double zmax)
{
    size_t i;
    double m = 0.0, f;

    memset(p, 0, sizeof(*p));
    p->N = N;
    p->V = V;
    p->E = E;
    p->Hf = (float *)xmalloc(N * E * 4);
    p->Wf = (float *)xmalloc(V * E * 4);
    p->Hd = (double *)xmalloc(N * E * 8);
    p->Wd = (double *)xmalloc(V * E * 8);
    p->z = (double *)xmalloc(N * V * 8);
    for (i = 0; i < N * E; i++)
        p->Hf[i] = (float)urand();
    for (i = 0; i < V * E; i++)
        p->Wf[i] = (float)urand();
    for (i = 0; i < N * E; i++)
        p->Hd[i] = p->Hf[i];
    for (i = 0; i < V * E; i++)
        p->Wd[i] = p->Wf[i];
    logits_of(p);
    for (i = 0; i < N * V; i++)
        if (fabs(p->z[i]) > m)
            m = fabs(p->z[i]);
    f = m > 0.0 ? zmax / m : 1.0;
    for (i = 0; i < V * E; i++)
        p->Wf[i] = (float)(p->Wf[i] * f);
    problem_upload(p);
    problem_sync(p);
}

static void problem_free(problem *p)
{
    CK(kuMemFree(p->H));
    CK(kuMemFree(p->W));
    free(p->Hf);
    free(p->Wf);
    free(p->Hd);
    free(p->Wd);
    free(p->z);
    memset(p, 0, sizeof(*p));
}

/* ------------------------------------------------------------------ */
/* teacher payloads                                                    */
/* ------------------------------------------------------------------ */

typedef struct {
    llmx_topk t;
    int *ids;
    double *logit, *logZ, *lpt;
} payload;

static double lse_d(const double *z, size_t n, const unsigned char *skip)
{
    double m = -INFINITY, s = 0.0;
    size_t i;

    for (i = 0; i < n; i++)
        if ((!skip || !skip[i]) && z[i] > m)
            m = z[i];
    if (m == -INFINITY)
        return -INFINITY;
    for (i = 0; i < n; i++)
        if (!skip || !skip[i])
            s += exp(z[i] - m);
    return m + log(s);
}

/* Payload over teacher logits zT[N*V].  ids_in == NULL: top-K through
 * llmx_topk_from_logits, then shuffled per row (unsorted ids).  Otherwise
 * the given ids[N*K]; logit/logZ/log_ptail computed here (masked LSE). */
static void payload_make(payload *pl, const double *zT, size_t N, size_t V, size_t K,
                         const int *ids_in, int with_lpt)
{
    size_t n, i;
    unsigned char *mask = (unsigned char *)xmalloc(V);

    memset(pl, 0, sizeof(*pl));
    pl->ids = (int *)xmalloc(N * K * sizeof(int));
    pl->logit = (double *)xmalloc(N * K * 8);
    pl->logZ = (double *)xmalloc(N * 8);
    pl->lpt = (double *)xmalloc(N * 8);
    if (!ids_in) {
        if (llmx_topk_from_logits(zT, N, V, K, pl->ids, pl->logit, pl->logZ, pl->lpt)) {
            printf("FAIL llmx_topk_from_logits\n");
            exit(1);
        }
        for (n = 0; n < N; n++)
            for (i = K; i > 1; i--) {
                size_t j = rndn(i);
                int ti = pl->ids[n * K + i - 1];
                double tz = pl->logit[n * K + i - 1];
                pl->ids[n * K + i - 1] = pl->ids[n * K + j];
                pl->logit[n * K + i - 1] = pl->logit[n * K + j];
                pl->ids[n * K + j] = ti;
                pl->logit[n * K + j] = tz;
            }
    } else {
        memcpy(pl->ids, ids_in, N * K * sizeof(int));
        for (n = 0; n < N; n++) {
            memset(mask, 0, V);
            for (i = 0; i < K; i++) {
                int id = pl->ids[n * K + i];
                pl->logit[n * K + i] = zT[n * V + id];
                mask[id] = 1;
            }
            pl->logZ[n] = lse_d(zT + n * V, V, NULL);
            pl->lpt[n] = lse_d(zT + n * V, V, mask) - pl->logZ[n];
        }
    }
    free(mask);
    pl->t.K = K;
    pl->t.ids = pl->ids;
    pl->t.logit = pl->logit;
    pl->t.logZ = pl->logZ;
    pl->t.log_ptail = with_lpt ? pl->lpt : NULL;
}

static void payload_free(payload *pl)
{
    free(pl->ids);
    free(pl->logit);
    free(pl->logZ);
    free(pl->lpt);
    memset(pl, 0, sizeof(*pl));
}

/* ------------------------------------------------------------------ */
/* callback: gW assembled from the per-chunk sink                      */
/* ------------------------------------------------------------------ */

typedef struct {
    float *gW;          /* host [V*E] */
    size_t V, E, C;
    size_t next;        /* next expected row0 */
    int calls, bad, abort_at;
} cbctx;

static int sink(void *user, size_t row0, size_t nrows, CUdeviceptr gWb)
{
    cbctx *c = (cbctx *)user;
    size_t want = c->V - c->next < c->C ? c->V - c->next : c->C;

    c->calls++;
    if (row0 != c->next || nrows != want || nrows == 0 || !gWb) {
        c->bad++;
        return 1;
    }
    if (kuMemcpyDtoH(c->gW + row0 * c->E, gWb, nrows * c->E * 4) != KUDA_SUCCESS) {
        c->bad++;
        return 1;
    }
    c->next += nrows;
    return c->abort_at && c->calls == c->abort_at;
}

static void cb_reset(cbctx *c, float *gW, size_t V, size_t E, size_t chunk)
{
    c->gW = gW;
    c->V = V;
    c->E = E;
    c->C = chunk < V ? chunk : V;
    c->next = 0;
    c->calls = 0;
    c->bad = 0;
    c->abort_at = 0;
    memset(gW, 0, V * E * 4);
}

/* ------------------------------------------------------------------ */
/* comparisons                                                         */
/* ------------------------------------------------------------------ */

static double maxabs_d(const double *r, size_t n)
{
    double m = 0.0;
    size_t i;

    for (i = 0; i < n; i++)
        if (fabs(r[i]) > m)
            m = fabs(r[i]);
    return m;
}

/* max|dev - ref| / scale; NaN anywhere -> +inf.  scale 0: exact match
 * required (0 or +inf). */
static double normwise(const float *dev, const double *ref, size_t n, double scale)
{
    double m = 0.0;
    size_t i;

    for (i = 0; i < n; i++) {
        double e = fabs((double)dev[i] - ref[i]);
        if (!(e <= m))
            m = isnan(e) ? INFINITY : e;
    }
    if (scale > 0.0)
        return m / scale;
    return m == 0.0 ? 0.0 : INFINITY;
}

static double loss_err(double dev, double ref)
{
    double e = fabs(dev - ref) / (fabs(ref) > 1.0 ? fabs(ref) : 1.0);

    return isnan(e) ? INFINITY : e;
}

/* global worst errors for the measurement block */
static double w_ce_loss, w_ce_gh, w_ce_gw, w_kl_loss, w_kl_gh, w_kl_gw;

static void upd(double *w, double e)
{
    if (e > *w || isnan(e))
        *w = isnan(e) ? INFINITY : e;
}

/* ------------------------------------------------------------------ */
/* one device run vs reference                                         */
/* ------------------------------------------------------------------ */

typedef struct {
    double dl, egh, egw;     /* errors (DESIGN metric: max|dev-ref| / max|ref|) */
    int ok;
    int cancel_h, cancel_w;  /* gH / gW accepted through the cancellation scale */
    int res_h, res_w;        /* gH / gW accepted through the resolution floor */
    double eres;             /* worst error / (RES_MULT * floor) */
    double ecan;             /* worst error against the cancellation scale */
} runres;

/* Runs accepted through the cancellation scale, and their worst error. */
static int g_cancel_runs;
static double g_cancel_worst, g_cancel_primary;
/* Runs whose reference gradient lies entirely below the normal f32 range
 * (max|ref| < FLT_MIN = 1.18e-38: e.g. N=1, V=2, |z| ~ 50, where teacher and
 * student agree up to probabilities ~1e-20 and the gradient is ~1e-43).  No
 * f32 computation can carry it with relative accuracy (f32 subnormals have
 * at most 23 bits, ~1e-3 relative at 1e-42), so the norm-wise error uses
 * FLT_MIN as the denominator for them. */
static int g_subnormal_runs;
/*
 * Resolution floor of the f32 device path.  DESIGN 3.2/3.3 pass the per-row
 * lse (lse_eff) to x_softmax_scale as an f32, and lse = mx + log(s) with an
 * f32 sum s; both carry an absolute error of order u * max(1, |lse|),
 * u = 2^-24, which becomes the same ABSOLUTE error in every probability and
 * hence ~u * max(1, |lse|) / N in every entry of G = d loss / d z, however
 * small G is (e.g. a nearly converged row: p ~ 1 - 5e-8, gradient ~1e-7).
 * Propagated: F_gH = F_G * max|W|, F_gW = F_G * max_k sum_n |H[n,k]|.  A
 * gradient that misses both metrics above is accepted when its max error is
 * <= 4 * F (four such roundings); every such run is counted and printed.
 */
#define RES_MULT 4.0
/* upper bounds on the counted fallbacks (measured values: see main) */
#define FB_CANCEL_RUNS_MAX 130
#define FB_CANCEL_PRIMARY_MAX 1e-3
#define FB_RES_RUNS_MAX 45
#define FB_RES_RATIO_MAX 0.40
#define FB_RES_PRIMARY_MAX 8e-3
static int g_strict;         /* 1: no fallback metrics (DESIGN metric only) */
static int g_res_runs;
static double g_res_worst, g_res_primary;

static double res_floor(const problem *p, int which)
{
    size_t N = p->N, V = p->V, E = p->E, n, v, k;
    double lmax = 1.0, fg, m = 0.0;

    for (n = 0; n < N; n++) {
        double mx = -INFINITY, sum = 0.0, lse;
        for (v = 0; v < V; v++)
            if (p->z[n * V + v] > mx)
                mx = p->z[n * V + v];
        for (v = 0; v < V; v++)
            sum += exp(p->z[n * V + v] - mx);
        lse = fabs(mx + log(sum));
        if (lse > lmax)
            lmax = lse;
    }
    fg = ldexp(1.0, -24) * lmax / (double)N;
    if (which == 0) {
        for (v = 0; v < V * E; v++)
            if (fabs(p->Wd[v]) > m)
                m = fabs(p->Wd[v]);
    } else {
        for (k = 0; k < E; k++) {
            double a = 0.0;
            for (n = 0; n < N; n++)
                a += fabs(p->Hd[n * E + k]);
            if (a > m)
                m = a;
        }
    }
    return fg * m;
}

/*
 * Cancellation scale of a gradient that is a dot product over a cancelling
 * sum.  gH[n,k] = sum_v G[n,v] W[v,k] and gW[v,k] = sum_n G[n,v] H[n,k],
 * with G = d loss / d z (rows of G sum to 0 for both losses).  The result
 * can be a small fraction of its terms (observed 0.2 % .. 5 % with E == 1
 * and few rows; also in near-converged runs of other shapes), and an f32
 * sum of L terms has an error of order sqrt(L) * 2^-24 * sum |terms|, NOT
 * of the result.  run_dev therefore tries this scale for ANY gradient that
 * misses the max|ref| metric (every such run is counted and bounded).  The scale returned is
 * max over entries of sum |G| |W| (which = 0) or sum |G| |H| (which = 1),
 * computed in double from the reference logit gradient.
 */
static double cancel_scale(const problem *p, const int *y, const llmx_topk *t, int which)
{
    size_t N = p->N, V = p->V, E = p->E, n, v, k;
    double *G = (double *)xmalloc(N * V * 8), L, m = 0.0;

    if (t) {
        if (llmx_ref_kl_tail_logits(p->z, t, N, V, &L, G)) {
            free(G);
            return 0.0;
        }
    } else {
        for (n = 0; n < N; n++) {
            double mx = -INFINITY, sum = 0.0, lse;
            for (v = 0; v < V; v++)
                if (p->z[n * V + v] > mx)
                    mx = p->z[n * V + v];
            for (v = 0; v < V; v++)
                sum += exp(p->z[n * V + v] - mx);
            lse = mx + log(sum);
            for (v = 0; v < V; v++)
                G[n * V + v] = (exp(p->z[n * V + v] - lse) - (v == (size_t)y[n])) / (double)N;
        }
    }
    if (which == 0) {
        for (n = 0; n < N; n++)
            for (k = 0; k < E; k++) {
                double a = 0.0;
                for (v = 0; v < V; v++)
                    a += fabs(G[n * V + v]) * fabs(p->Wd[v * E + k]);
                if (a > m)
                    m = a;
            }
    } else {
        for (v = 0; v < V; v++)
            for (k = 0; k < E; k++) {
                double a = 0.0;
                for (n = 0; n < N; n++)
                    a += fabs(G[n * V + v]) * fabs(p->Hd[n * E + k]);
                if (a > m)
                    m = a;
            }
    }
    free(G);
    return m;
}

enum { MODE_LOSS = 0, MODE_GH = 1, MODE_CB = 2, MODE_BOTH = 3 };

/* Expected launches for a successful run (schedule of llmx_dev.c); fused:
 * LLMX_DEV_FUSED_P1 (CE pass 1 is 2 launches per chunk), stored: the
 * logits were kept (pass 2 runs no x_gemm_nt). */
static size_t expected_launches(int kl, size_t chunks, int mode, int fused, int stored)
{
    size_t p1 = kl ? 6 : fused ? 2 : 4, p2 = stored ? 2 : 3;

    if (mode & MODE_GH)
        p2++;
    if (mode & MODE_CB)
        p2++;
    return chunks * p1 + (mode ? chunks * p2 : 0);
}

/* LLMX_DEV_STORE_Z_MB the tests open their handles with (MiB) */
static size_t g_store_cap_mb = 1024;

/*
 * Run CE (t == NULL) or KL on problem p with the given chunk and mode and
 * compare with the reference (refL, refgH[N*E], refgW[V*E]; gscale_h/w: the
 * denominators of the norm-wise errors).  Also checks callback ordering,
 * stats, launch counts and device-memory accounting.
 */
static runres run_dev(llmx_dev *d, problem *p, const int *y, const llmx_topk *t, size_t chunk,
                      int mode, double refL, const double *refgH, const double *refgW,
                      double gscale_h, double gscale_w, char *why, size_t whylen)
{
    size_t N = p->N, V = p->V, E = p->E, C = chunk < V ? chunk : V;
    size_t chunks = (V + C - 1) / C;
    CUdeviceptr gH = 0;
    float *gHh = NULL, *gW = NULL;
    double L = NAN;
    llmx_dev_stats st;
    cbctx cbc;
    memsnap ms;
    runres res;
    int rc;

    unsigned modes = llmx_dev_modes(d);
    int fused = !t && (modes & LLMX_DEV_MODE_FUSED_P1);
    int stored = mode && (modes & LLMX_DEV_MODE_STORE_Z) &&
                 (chunks == 1 || N * V * 4 <= (g_store_cap_mb << 20));

    memset(&res, 0, sizeof(res));
    memset(&st, 0xa5, sizeof(st));
    why[0] = '\0';
    gHh = (float *)xmalloc(N * E * 4);
    gW = (float *)xmalloc(V * E * 4);
    cb_reset(&cbc, gW, V, E, chunk);
    if (mode & MODE_GH) {
        CK(kuMemAlloc(&gH, N * E * 4));
        CK(kuMemsetD32(gH, 0x7fc00000u, N * E));   /* NaN: must be overwritten */
    }
    if (gscale_h < FLT_MIN || gscale_w < FLT_MIN) {
        /* exactly zero (V == 1) is not counted: the device must give 0 too */
        if (((mode & MODE_GH) && gscale_h > 0.0 && gscale_h < FLT_MIN) ||
            ((mode & MODE_CB) && gscale_w > 0.0 && gscale_w < FLT_MIN))
            g_subnormal_runs++;
        if (gscale_h < FLT_MIN)
            gscale_h = FLT_MIN;
        if (gscale_w < FLT_MIN)
            gscale_w = FLT_MIN;
    }
    ms = mem_before();
    if (t)
        rc = llmx_dev_kl_tail(d, p->H, p->W, t, N, V, E, chunk, &L, gH,
                              (mode & MODE_CB) ? sink : NULL, &cbc, &st);
    else
        rc = llmx_dev_ce(d, p->H, p->W, y, N, V, E, chunk, &L, gH,
                         (mode & MODE_CB) ? sink : NULL, &cbc, &st);
    res.ok = 1;
    if (rc != 0) {
        snprintf(why, whylen, "rc=%d (%s)", rc, llmx_dev_error(d));
        res.ok = 0;
        goto out;
    }
    if (llmx_dev_error(d)[0]) {
        snprintf(why, whylen, "error text after success: %s", llmx_dev_error(d));
        res.ok = 0;
    }
    res.dl = loss_err(L, refL);
    if (!(res.dl <= TOL_LOSS)) {
        snprintf(why, whylen, "loss %.9g vs ref %.9g", L, refL);
        res.ok = 0;
    }
    if (mode & MODE_GH) {
        CK(kuMemcpyDtoH(gHh, gH, N * E * 4));
        res.egh = normwise(gHh, refgH, N * E, gscale_h);
        if (!(res.egh <= TOL_GRAD) && g_strict) {
            snprintf(why, whylen, "gH norm-wise err %.3g (strict)", res.egh);
            res.ok = 0;
        } else if (!(res.egh <= TOL_GRAD)) {
            double sc = cancel_scale(p, y, t, 0), e2 = normwise(gHh, refgH, N * E, sc);
            double e3 = normwise(gHh, refgH, N * E, RES_MULT * res_floor(p, 0));
            if (e2 <= TOL_GRAD) {
                res.cancel_h = 1;
                upd(&res.ecan, e2);
            } else if (e3 <= 1.0) {
                res.res_h = 1;
                upd(&res.eres, e3);
            } else {
                snprintf(why, whylen, "gH norm-wise err %.3g (max|ref| %.3g, vs cancellation "
                         "scale %.3g: %.3g, vs %g x resolution floor: %.3g)", res.egh, gscale_h, sc, e2,
                         RES_MULT, e3);
                res.ok = 0;
            }
        }
    }
    if (mode & MODE_CB) {
        if (cbc.bad || cbc.next != V || cbc.calls != (int)chunks) {
            snprintf(why, whylen, "callback order: bad=%d next=%zu calls=%d chunks=%zu",
                     cbc.bad, cbc.next, cbc.calls, chunks);
            res.ok = 0;
        }
        res.egw = normwise(gW, refgW, V * E, gscale_w);
        if (!(res.egw <= TOL_GRAD) && g_strict) {
            snprintf(why, whylen, "gW norm-wise err %.3g (strict)", res.egw);
            res.ok = 0;
        } else if (!(res.egw <= TOL_GRAD)) {
            double sc = cancel_scale(p, y, t, 1), e2 = normwise(gW, refgW, V * E, sc);
            double e3 = normwise(gW, refgW, V * E, RES_MULT * res_floor(p, 1));
            if (e2 <= TOL_GRAD) {
                res.cancel_w = 1;
                upd(&res.ecan, e2);
            } else if (e3 <= 1.0) {
                res.res_w = 1;
                upd(&res.eres, e3);
            } else {
                snprintf(why, whylen, "gW norm-wise err %.3g (max|ref| %.3g, vs cancellation "
                         "scale %.3g: %.3g, vs %g x resolution floor: %.3g)", res.egw, gscale_w, sc, e2,
                         RES_MULT, e3);
                res.ok = 0;
            }
        }
    } else if (cbc.calls) {
        snprintf(why, whylen, "callback called without cb");
        res.ok = 0;
    }
    if (st.chunks != chunks || st.passes != (mode ? 2u : 1u) ||
        st.peak_logit_bytes != N * (stored ? V : C) * 4 || st.full_logit_bytes != N * V * 4 ||
        st.stored_logits != (size_t)stored ||
        st.launches != expected_launches(t != NULL, chunks, mode, fused, stored)) {
        snprintf(why, whylen, "stats: chunks=%zu passes=%zu launches=%zu (want %zu) peak=%zu "
                 "full=%zu stored=%zu (want %d)", st.chunks, st.passes, st.launches,
                 expected_launches(t != NULL, chunks, mode, fused, stored), st.peak_logit_bytes,
                 st.full_logit_bytes, st.stored_logits, stored);
        res.ok = 0;
    }
    if (HAVE_WRAP) {
        size_t K = t ? t->K : 1;
        size_t pt = fused ? 3 * N * ((C + 31) / 32) : 0;   /* fused partial table */
        size_t zf = N * (stored ? V : C), ones = fused ? 0 : C, pf = 0;
        size_t bound, big;

        if (fused && !stored && zf < pt)
            zf = pt;             /* the table lives in the logits buffer */
        else if (fused)
            pf = pt;             /* its own buffer next to the stored logits */
        bound = 4 * (zf + 8 * N + ones + 3 * N * K + ((mode & MODE_CB) ? C * E : 0) + pf);
        big = zf;
        if (big < N * K)
            big = N * K;
        if (big < ones)
            big = ones;
        if ((mode & MODE_CB) && big < C * E)
            big = C * E;
        if (big < pf)
            big = pf;
        /* No buffer larger than the largest of: logits chunk N*C (N*V when
         * the logits are stored), per-id buffers N*K, ones[C], gWb[C*E], the
         * fused partial table; in particular never N*V logits when chunk < V
         * unless LLMX_DEV_STORE_Z stored them (or an id or gWb buffer is that
         * large anyway). */
        if (!mem_leak_free(ms) || g_peak - ms.live > bound || g_big > 4 * big) {
            snprintf(why, whylen, "device memory: leak=%d peak=%zu (bound %zu) largest=%zu "
                     "(bound %zu)", !mem_leak_free(ms), g_peak - ms.live, bound, g_big, 4 * big);
            res.ok = 0;
        }
    }
out:
    if (res.ok && (res.cancel_h || res.cancel_w)) {
        g_cancel_runs++;
        upd(&g_cancel_worst, res.ecan);
        if (res.cancel_h)
            upd(&g_cancel_primary, res.egh);
        if (res.cancel_w)
            upd(&g_cancel_primary, res.egw);
    }
    if (res.ok && (res.res_h || res.res_w)) {
        g_res_runs++;
        upd(&g_res_worst, res.eres);
        if (res.res_h)
            upd(&g_res_primary, res.egh);
        if (res.res_w)
            upd(&g_res_primary, res.egw);
    }
    /* the worst-error tables only collect values that met the DESIGN metric
     * directly; the others are reported through g_cancel_* / g_res_* */
    if (res.cancel_h || res.res_h)
        res.egh = 0.0;
    if (res.cancel_w || res.res_w)
        res.egw = 0.0;
    if (gH)
        CK(kuMemFree(gH));
    free(gHh);
    free(gW);
    return res;
}

/* ------------------------------------------------------------------ */
/* the matrix                                                          */
/* ------------------------------------------------------------------ */

static size_t chunk_list(size_t V, size_t *out)
{
    size_t cand[7], n = 0, i, j;

    cand[0] = 1;
    cand[1] = 7;
    cand[2] = 64;
    cand[3] = V - 1;
    cand[4] = V;
    cand[5] = V + 5;
    cand[6] = 4096;
    for (i = 0; i < 7; i++) {
        int dup = 0;
        if (cand[i] == 0)
            continue;
        for (j = 0; j < n; j++)
            dup |= out[j] == cand[i];
        if (!dup)
            out[n++] = cand[i];
    }
    return n;
}

static void matrix(llmx_dev *d)
{
    static const size_t Ns[] = { 1, 3, 64 }, Vs[] = { 1, 2, 53, 257, 1000 },
                        Es[] = { 1, 8, 256 }, Ks[] = { 1, 2, 8, 32, 0 /* = V */ };
    static const double scales[] = { 1.0, 50.0 };
    size_t a, b, c, s, ci, ki, n, i;
    char why[400];

    for (a = 0; a < 3; a++)
        for (b = 0; b < 5; b++)
            for (c = 0; c < 3; c++)
                for (s = 0; s < 2; s++) {
                    size_t N = Ns[a], V = Vs[b], E = Es[c], chunks[7], nch;
                    problem p;
                    int *y = (int *)xmalloc(N * sizeof(int));
                    double *gH = (double *)xmalloc(N * E * 8), *gW = (double *)xmalloc(V * E * 8);
                    double *zT = (double *)xmalloc(N * V * 8);
                    double L, wl = 0, wh = 0, ww = 0;
                    int runs = 0, bad = 0, can0 = g_cancel_runs + g_res_runs;

                    problem_init(&p, N, V, E, scales[s]);
                    nch = chunk_list(V, chunks);

                    /* CE: targets random, a few at chunk boundaries */
                    for (n = 0; n < N; n++)
                        y[n] = (int)rndn(V);
                    if (V > 7)
                        y[0] = 7;               /* first row of chunk 1 for chunk=7 */
                    if (N > 1)
                        y[1] = (int)(V - 1);    /* last row of the last chunk */
                    if (N > 2 && V > 64)
                        y[2] = 63;              /* last row of chunk 0 for chunk=64 */
                    if (llmx_ref_ce_full(p.Hd, p.Wd, y, N, V, E, &L, gH, gW)) {
                        check(0, "ref ce N=%zu V=%zu E=%zu", N, V, E);
                        goto next;
                    }
                    for (ci = 0; ci < nch; ci++) {
                        runres r = run_dev(d, &p, y, NULL, chunks[ci], MODE_BOTH, L, gH, gW,
                                           maxabs_d(gH, N * E), maxabs_d(gW, V * E),
                                           why, sizeof(why));
                        runs++;
                        if (!r.ok) {
                            bad++;
                            check(0, "ce N=%zu V=%zu E=%zu zmax=%g chunk=%zu: %s",
                                  N, V, E, scales[s], chunks[ci], why);
                        } else {
                            g_pass++;
                        }
                        upd(&wl, r.dl);
                        upd(&wh, r.egh);
                        upd(&ww, r.egw);
                    }
                    upd(&w_ce_loss, wl);
                    upd(&w_ce_gh, wh);
                    upd(&w_ce_gw, ww);
                    if (!g_quiet || bad)
                        printf("%s ce  N=%-2zu V=%-4zu E=%-3zu zmax=%-2g %d chunks: max dL=%.2e "
                               "gH=%.2e gW=%.2e%s\n", bad ? "FAIL" : "ok  ", N, V, E, scales[s],
                               runs, wl, wh, ww,
                               g_cancel_runs + g_res_runs > can0 ? " [relaxed metric used in some runs]" : "");
                    can0 = g_cancel_runs + g_res_runs;

                    /* KL: teacher = 0.5 * student + independent noise of the same scale */
                    for (i = 0; i < N * V; i++)
                        zT[i] = 0.5 * p.z[i] + 0.5 * scales[s] * urand();
                    wl = wh = ww = 0;
                    runs = bad = 0;
                    for (ki = 0; ki < 5; ki++) {
                        size_t K = Ks[ki] ? Ks[ki] : V;
                        int lpt;
                        if (K > V || (ki < 4 && Ks[ki] == V && V != 1))
                            continue;           /* K == V handled once, by the 0 entry */
                        if (ki < 4 && Ks[ki] == V)
                            continue;
                        for (lpt = 0; lpt < 2; lpt++) {
                            payload pl;
                            payload_make(&pl, zT, N, V, K, NULL, lpt);
                            if (llmx_ref_kl_tail(p.Hd, p.Wd, &pl.t, N, V, E, V, &L, gH, gW)) {
                                check(0, "ref kl N=%zu V=%zu E=%zu K=%zu lpt=%d", N, V, E, K, lpt);
                                payload_free(&pl);
                                continue;
                            }
                            for (ci = 0; ci < nch; ci++) {
                                runres r = run_dev(d, &p, NULL, &pl.t, chunks[ci], MODE_BOTH, L,
                                                   gH, gW, maxabs_d(gH, N * E),
                                                   maxabs_d(gW, V * E), why, sizeof(why));
                                runs++;
                                if (!r.ok) {
                                    bad++;
                                    check(0, "kl N=%zu V=%zu E=%zu zmax=%g K=%zu lpt=%d "
                                          "chunk=%zu: %s", N, V, E, scales[s], K, lpt,
                                          chunks[ci], why);
                                } else {
                                    g_pass++;
                                }
                                upd(&wl, r.dl);
                                upd(&wh, r.egh);
                                upd(&ww, r.egw);
                            }
                            payload_free(&pl);
                        }
                    }
                    upd(&w_kl_loss, wl);
                    upd(&w_kl_gh, wh);
                    upd(&w_kl_gw, ww);
                    if (!g_quiet || bad)
                        printf("%s kl  N=%-2zu V=%-4zu E=%-3zu zmax=%-2g %d runs (K x log_ptail x "
                               "chunk): max dL=%.2e gH=%.2e gW=%.2e%s\n", bad ? "FAIL" : "ok  ",
                               N, V, E, scales[s], runs, wl, wh, ww,
                               g_cancel_runs + g_res_runs > can0 ? " [relaxed metric used in some runs]" : "");
next:
                    problem_free(&p);
                    free(y);
                    free(gH);
                    free(gW);
                    free(zT);
                }
}

/* ------------------------------------------------------------------ */
/* dedicated cases                                                     */
/* ------------------------------------------------------------------ */

/* Ids / targets exactly at the chunk boundaries of chunk = 7 (rows 6|7,
 * 13|14, ..., first and last vocabulary rows), unsorted within each row. */
static void boundaries(llmx_dev *d)
{
    size_t N = 4, V = 53, E = 8, K = 6, i;
    problem p;
    payload pl;
    int y[4] = { 0, 6, 7, 52 };
    static const int ids[4 * 6] = {
        7, 6, 14, 13, 52, 0,
        49, 48, 21, 20, 28, 27,
        0, 13, 7, 41, 42, 35,
        52, 34, 6, 49, 14, 28,
    };
    double *zT, L, *gH, *gW;
    char why[400];
    runres r;

    problem_init(&p, N, V, E, 20.0);
    zT = (double *)xmalloc(N * V * 8);
    gH = (double *)xmalloc(N * E * 8);
    gW = (double *)xmalloc(V * E * 8);
    for (i = 0; i < N * V; i++)
        zT[i] = 10.0 * urand();
    llmx_ref_ce_full(p.Hd, p.Wd, y, N, V, E, &L, gH, gW);
    r = run_dev(d, &p, y, NULL, 7, MODE_BOTH, L, gH, gW, maxabs_d(gH, N * E),
                maxabs_d(gW, V * E), why, sizeof(why));
    check(r.ok, "ce targets at chunk boundaries (chunk=7): dL=%.2e gH=%.2e gW=%.2e %s",
          r.dl, r.egh, r.egw, why);
    payload_make(&pl, zT, N, V, K, ids, 1);
    llmx_ref_kl_tail(p.Hd, p.Wd, &pl.t, N, V, E, 7, &L, gH, gW);
    r = run_dev(d, &p, NULL, &pl.t, 7, MODE_BOTH, L, gH, gW, maxabs_d(gH, N * E),
                maxabs_d(gW, V * E), why, sizeof(why));
    check(r.ok, "kl ids at chunk boundaries, unsorted (chunk=7, K=6): dL=%.2e gH=%.2e gW=%.2e %s",
          r.dl, r.egh, r.egw, why);
    payload_free(&pl);
    problem_free(&p);
    free(zT);
    free(gH);
    free(gW);
}

/* Teacher == student: zero loss and zero gradient up to f32 noise.  The
 * reference gradient is ~1e-17, so the norm-wise error is measured against
 * the CE gradient of the same problem (a typical gradient size). */
static void teacher_is_student(llmx_dev *d)
{
    static const size_t cfg[][4] = { { 3, 257, 8, 8 }, { 64, 1000, 256, 32 }, { 3, 53, 8, 53 } };
    size_t ci;
    char why[400];

    for (ci = 0; ci < 3; ci++) {
        size_t N = cfg[ci][0], V = cfg[ci][1], E = cfg[ci][2], K = cfg[ci][3];
        problem p;
        payload pl;
        int *y = (int *)xmalloc(N * sizeof(int));
        double *gH = (double *)xmalloc(N * E * 8), *gW = (double *)xmalloc(V * E * 8);
        double *cH = (double *)xmalloc(N * E * 8), *cW = (double *)xmalloc(V * E * 8);
        double L, Lce, sh, sw;
        size_t n;
        runres r;

        problem_init(&p, N, V, E, 20.0);
        for (n = 0; n < N; n++)
            y[n] = (int)rndn(V);
        llmx_ref_ce_full(p.Hd, p.Wd, y, N, V, E, &Lce, cH, cW);
        sh = maxabs_d(cH, N * E);
        sw = maxabs_d(cW, V * E);
        payload_make(&pl, p.z, N, V, K, NULL, 1);
        llmx_ref_kl_tail(p.Hd, p.Wd, &pl.t, N, V, E, V, &L, gH, gW);
        check(fabs(L) <= 1e-14 && maxabs_d(gH, N * E) <= 1e-14 * sh &&
              maxabs_d(gW, V * E) <= 1e-14 * sw,
              "teacher == student reference: |L|=%.2e max|gH|=%.2e max|gW|=%.2e", fabs(L),
              maxabs_d(gH, N * E), maxabs_d(gW, V * E));
        r = run_dev(d, &p, NULL, &pl.t, 64, MODE_BOTH, L, gH, gW, sh, sw, why, sizeof(why));
        check(r.ok, "teacher == student N=%zu V=%zu E=%zu K=%zu: |dL|=%.2e gH=%.2e gW=%.2e "
              "(relative to the CE gradient scale) %s", N, V, E, K, r.dl, r.egh, r.egw, why);
        upd(&w_kl_loss, r.dl);
        upd(&w_kl_gh, r.egh);
        upd(&w_kl_gw, r.egw);
        payload_free(&pl);
        problem_free(&p);
        free(y);
        free(gH);
        free(gW);
        free(cH);
        free(cW);
    }
}

/* Tiny student tail: the student puts almost all mass on S (feature 0 of
 * H is 1, W[S,0] = +shift), the teacher keeps a large tail.  q_tail is
 * checked in double to be < 1e-7 so the case really exercises the masked
 * tail LSE and the shifted lse_eff (r = pT(tail)/q_tail ~ 1e10). */
static void tiny_tail(llmx_dev *d)
{
    static const size_t cfg[][4] = { { 3, 1000, 8, 8 }, { 5, 257, 8, 2 }, { 2, 53, 8, 32 } };
    static const size_t chunks[] = { 1, 7, 64, 4096 };
    size_t ci, cj;
    char why[400];

    for (ci = 0; ci < 3; ci++) {
        size_t N = cfg[ci][0], V = cfg[ci][1], E = cfg[ci][2], K = cfg[ci][3], n, i, k;
        problem p;
        payload pl;
        int *ids = (int *)xmalloc(N * K * sizeof(int));
        unsigned char *inS = (unsigned char *)xmalloc(V);
        double *gH = (double *)xmalloc(N * E * 8), *gW = (double *)xmalloc(V * E * 8);
        double *zT = (double *)xmalloc(N * V * 8), L, qmax = 0.0;

        problem_init(&p, N, V, E, 1.0);
        memset(inS, 0, V);
        for (i = 0; i < K; i++) {           /* same id set in every row */
            size_t id;
            do
                id = rndn(V);
            while (inS[id]);
            inS[id] = 1;
            for (n = 0; n < N; n++)
                ids[n * K + (n + i) % K] = (int)id;   /* rotated: unsorted per row */
        }
        for (n = 0; n < N; n++)
            p.Hf[n * E] = 1.0f;
        for (i = 0; i < V; i++) {
            p.Wf[i * E] = inS[i] ? 30.0f : 0.0f;
            for (k = 1; k < E; k++)
                p.Wf[i * E + k] *= 0.5f;
        }
        problem_sync(&p);
        for (n = 0; n < N; n++) {
            double q = exp(lse_d(p.z + n * V, V, inS) - lse_d(p.z + n * V, V, NULL));
            if (q > qmax)
                qmax = q;
        }
        check(qmax < 1e-7, "tiny tail N=%zu V=%zu K=%zu: max q_tail = %.3g < 1e-7", N, V, K, qmax);
        for (i = 0; i < N * V; i++)
            zT[i] = 2.0 * urand();
        for (i = 0; i < 2; i++) {
            payload_make(&pl, zT, N, V, K, ids, (int)i);
            llmx_ref_kl_tail(p.Hd, p.Wd, &pl.t, N, V, E, V, &L, gH, gW);
            for (cj = 0; cj < 4; cj++) {
                runres r = run_dev(d, &p, NULL, &pl.t, chunks[cj], MODE_BOTH, L, gH, gW,
                                   maxabs_d(gH, N * E), maxabs_d(gW, V * E), why, sizeof(why));
                check(r.ok, "tiny tail N=%zu V=%zu K=%zu lpt=%d chunk=%zu: L=%.6g dL=%.2e "
                      "gH=%.2e gW=%.2e %s", N, V, K, (int)i, chunks[cj], L, r.dl, r.egh, r.egw,
                      why);
                upd(&w_kl_loss, r.dl);
                upd(&w_kl_gh, r.egh);
                upd(&w_kl_gw, r.egw);
            }
            payload_free(&pl);
        }
        problem_free(&p);
        free(ids);
        free(inS);
        free(gH);
        free(gW);
        free(zT);
    }
}

/*
 * Tail factor r = p_T(tail) / q_tail close to 1 (teacher and student put
 * nearly the same mass on S; small K, large V, near-uniform logits).  The
 * tail gradient p_S(u)(1 - r)/N is then ill-conditioned in q_tail; the
 * device takes log q_tail = log1p(-P_S(S)) when P_S(S) <= 1/2 (see
 * tail_lse_for_host in llmx_dev.c).  Checked with the DESIGN metric only
 * (no fallback).  Teacher = student logits + 0.05 * U(-1,1), |log r| ~
 * 1e-3.  Measured on the sim: worst 2.0e-5 here; with log q_tail always
 * taken as LSE_tail - LSE of the f32 states, 9 of these 12 checks fail.
 */
static void tail_ratio_near_one(llmx_dev *d)
{
    static const size_t cfg[][4] = { { 1, 1000, 8, 1 }, { 4, 1000, 64, 2 }, { 3, 1000, 256, 1 },
                                     { 2, 257, 8, 1 } };
    size_t ci, rep, i;
    char why[400];

    g_strict = 1;
    for (ci = 0; ci < 4; ci++)
        for (rep = 0; rep < 3; rep++) {
            size_t N = cfg[ci][0], V = cfg[ci][1], E = cfg[ci][2], K = cfg[ci][3];
            problem p;
            payload pl;
            double *gH = (double *)xmalloc(N * E * 8), *gW = (double *)xmalloc(V * E * 8);
            double *zT = (double *)xmalloc(N * V * 8), L, rmax = 0.0;
            runres r;

            problem_init(&p, N, V, E, 1.0);
            for (i = 0; i < N * V; i++)
                zT[i] = p.z[i] + 0.05 * urand();
            payload_make(&pl, zT, N, V, K, NULL, (int)(rep & 1));
            for (i = 0; i < N; i++) {
                unsigned char *m = (unsigned char *)xmalloc(V);
                size_t j;
                double lq, lr;
                memset(m, 0, V);
                for (j = 0; j < K; j++)
                    m[pl.ids[i * K + j]] = 1;
                lq = lse_d(p.z + i * V, V, m) - lse_d(p.z + i * V, V, NULL);
                lr = fabs(pl.lpt[i] - lq);
                if (lr > rmax)
                    rmax = lr;
                free(m);
            }
            llmx_ref_kl_tail(p.Hd, p.Wd, &pl.t, N, V, E, V, &L, gH, gW);
            r = run_dev(d, &p, NULL, &pl.t, 64, MODE_BOTH, L, gH, gW, maxabs_d(gH, N * E),
                        maxabs_d(gW, V * E), why, sizeof(why));
            check(r.ok, "kl r ~ 1 (max |log r| = %.1e) N=%zu V=%zu E=%zu K=%zu lpt=%d, DESIGN "
                  "metric only: dL=%.2e gH=%.2e gW=%.2e %s", rmax, N, V, E, K, (int)(rep & 1),
                  r.dl, r.egh, r.egw, why);
            upd(&w_kl_loss, r.dl);
            upd(&w_kl_gh, r.egh);
            upd(&w_kl_gw, r.egw);
            payload_free(&pl);
            problem_free(&p);
            free(gH);
            free(gW);
            free(zT);
        }
    g_strict = 0;
}

/* DESIGN 3.3 worked example: V=3, K=2, teacher logits (0,0,0), student
 * (0,0,-5): KL_tail = 1.2645648698, gradient (0.164988, 0.164988, -0.329976).
 * Student logits through E=1: H = 1, W = (0, 0, -5). */
static void worked_example(llmx_dev *d)
{
    problem p;
    payload pl;
    double zT[3] = { 0, 0, 0 }, L, gH[1], gW[3];
    int ids[2] = { 1, 0 };
    float gz[3];
    char why[400];
    runres r;
    size_t i;

    problem_init(&p, 1, 3, 1, 1.0);
    p.Hf[0] = 1.0f;
    p.Wf[0] = 0.0f;
    p.Wf[1] = 0.0f;
    p.Wf[2] = -5.0f;
    problem_sync(&p);
    payload_make(&pl, zT, 1, 3, 2, ids, 0);
    llmx_ref_kl_tail(p.Hd, p.Wd, &pl.t, 1, 3, 1, 1, &L, gH, gW);
    r = run_dev(d, &p, NULL, &pl.t, 1, MODE_BOTH, L, gH, gW, maxabs_d(gH, 1), maxabs_d(gW, 3),
                why, sizeof(why));
    check(r.ok && fabs(L - 1.2645648698) < 1e-9, "worked example V=3 K=2: ref L=%.10f dL=%.2e %s",
          L, r.dl, why);
    /* with H = 1 the weight gradient IS the logit gradient */
    {
        cbctx cbc;
        float gWf[3];
        double Ld;
        cb_reset(&cbc, gWf, 3, 1, 2);
        if (llmx_dev_kl_tail(d, p.H, p.W, &pl.t, 1, 3, 1, 2, &Ld, 0, sink, &cbc, NULL) == 0) {
            for (i = 0; i < 3; i++)
                gz[i] = gWf[i];
            check(fabs(gz[0] - 0.164988) < 2e-6 && fabs(gz[1] - 0.164988) < 2e-6 &&
                  fabs(gz[2] + 0.329976) < 2e-6 && fabs(Ld - 1.2645648698) < 1e-5,
                  "worked example device gradient (%.6f, %.6f, %.6f), L=%.8f", gz[0], gz[1],
                  gz[2], Ld);
        } else {
            check(0, "worked example device run: %s", llmx_dev_error(d));
        }
    }
    payload_free(&pl);
    problem_free(&p);
}

/* Modes: loss only, gH only, cb only, both; callback abort. */
static void modes(llmx_dev *d)
{
    size_t N = 3, V = 257, E = 8, n;
    problem p;
    payload pl;
    int y[3];
    double L, gH[3 * 8], *gW = (double *)xmalloc(257 * 8 * 8), *zT;
    char why[400];
    int m, kl;
    static const char *const names[] = { "loss only", "gH only", "cb only", "gH + cb" };

    problem_init(&p, N, V, E, 10.0);
    zT = (double *)xmalloc(N * V * 8);
    for (n = 0; n < N * V; n++)
        zT[n] = 5.0 * urand();
    for (n = 0; n < N; n++)
        y[n] = (int)rndn(V);
    payload_make(&pl, zT, N, V, 8, NULL, 1);
    for (kl = 0; kl < 2; kl++) {
        if (kl)
            llmx_ref_kl_tail(p.Hd, p.Wd, &pl.t, N, V, E, V, &L, gH, gW);
        else
            llmx_ref_ce_full(p.Hd, p.Wd, y, N, V, E, &L, gH, gW);
        for (m = 0; m < 4; m++) {
            runres r = run_dev(d, &p, y, kl ? &pl.t : NULL, 64, m, L, gH, gW,
                               maxabs_d(gH, N * E), maxabs_d(gW, V * E), why, sizeof(why));
            check(r.ok, "%s mode %s (passes, launches, callback order, values): dL=%.2e gH=%.2e "
                  "gW=%.2e %s", kl ? "kl" : "ce", names[m], r.dl, r.egh, r.egw, why);
        }
        /* callback abort on the 2nd chunk: -1, exactly 2 calls, message */
        {
            cbctx cbc;
            float *gWf = (float *)xmalloc(V * E * 4);
            memsnap ms;
            int rc;
            cb_reset(&cbc, gWf, V, E, 64);
            cbc.abort_at = 2;
            ms = mem_before();
            rc = kl ? llmx_dev_kl_tail(d, p.H, p.W, &pl.t, N, V, E, 64, &L, 0, sink, &cbc, NULL)
                    : llmx_dev_ce(d, p.H, p.W, y, N, V, E, 64, &L, 0, sink, &cbc, NULL);
            check(rc == -1 && cbc.calls == 2 && llmx_dev_error(d)[0] && mem_leak_free(ms),
                  "%s callback abort: rc=%d calls=%d msg=\"%s\"", kl ? "kl" : "ce", rc,
                  cbc.calls, llmx_dev_error(d));
            free(gWf);
        }
    }
    payload_free(&pl);
    problem_free(&p);
    free(gW);
    free(zT);
}

/* ------------------------------------------------------------------ */
/* tiled GEMMs (LLMX_DEV_TILED)                                        */
/* ------------------------------------------------------------------ */

static llmx_dev *open_with(CUcontext ctx, const char *tiled, const char *x5090)
{
    llmx_dev *t;

    if (tiled)
        setenv("LLMX_DEV_TILED", tiled, 1);
    else
        unsetenv("LLMX_DEV_TILED");
    if (x5090)
        setenv("LLM_X5090", x5090, 1);
    else
        unsetenv("LLM_X5090");
    t = llmx_dev_open(ctx, g_st, NULL);
    unsetenv("LLMX_DEV_TILED");
    unsetenv("LLM_X5090");
    return t;
}

/* One full run (gH + cb); loss, gH, gW and the launch records returned
 * (*nl launches, at most MAXGX of them in lr). */
static int tiled_run(llmx_dev *h, problem *p, const int *y, const llmx_topk *t, size_t chunk,
                     double *L, float *gHh, float *gW, CUdeviceptr gH, launch_rec *lr,
                     size_t *nl, llmx_dev_stats *st)
{
    cbctx cbc;
    int rc;

    cb_reset(&cbc, gW, p->V, p->E, chunk);
    CK(kuMemsetD32(gH, 0x7fc00000u, p->N * p->E));
    g_ngx = 0;
    rc = t ? llmx_dev_kl_tail(h, p->H, p->W, t, p->N, p->V, p->E, chunk, L, gH, sink, &cbc, st)
           : llmx_dev_ce(h, p->H, p->W, y, p->N, p->V, p->E, chunk, L, gH, sink, &cbc, st);
    *nl = g_ngx;
    memcpy(lr, g_lr, (g_ngx < MAXGX ? g_ngx : MAXGX) * sizeof(*lr));
    CK(kuMemcpyDtoH(gHh, gH, p->N * p->E * 4));
    return rc != 0 || cbc.bad;
}

/*
 * Launch census of a run against the default run (--wrap build only): the
 * same launches in the same order, every x_gemm_* with the same M, N, K and
 * the same target (gH or a per-call buffer);
 * with tiled set, every big GEMM -- the logits x_gemm_nt, the gH
 * x_gemm_nn_acc (C == gH) and the gWb x_gemm_tn, of pass 1 and pass 2 --
 * runs as its _tile form with the tile-count grid, while the finite-check
 * x_gemm_nn_acc (C != gH, N = 1) stays untiled.  Without tiled the names
 * must equal the default's.  Returns 1 when it holds; *why says what broke.
 */
static int gemm_census(const launch_rec *d0, size_t n0, const launch_rec *d1, size_t n1,
                       CUdeviceptr gH, int tiled, const char **why)
{
    static const char *const base[3] = { "x_gemm_nt", "x_gemm_nn_acc", "x_gemm_tn" };
    static const char *const tile[3] = { "x_gemm_nt_tile", "x_gemm_nn_acc_tile",
                                         "x_gemm_tn_tile" };
    static const int bm[3] = { 64, 32, 64 }, bn[3] = { 32, 32, 64 };
    size_t i, seen[3] = { 0, 0, 0 }, fin = 0;

    *why = "";
    if (n0 != n1 || n0 > MAXGX) {
        *why = n0 > MAXGX ? "too many launches to record" : "launch count differs";
        return 0;
    }
    for (i = 0; i < n0; i++) {
        const launch_rec *a = &d0[i], *b = &d1[i];
        const char *want = a->name;
        int k;

        for (k = 0; k < 3 && strcmp(a->name, base[k]) != 0; k++)
            ;
        if (k < 3) {
            int big = k != 1 || a->C == gH;

            /* per-call buffers move between calls; only gH is the caller's */
            if ((a->C == gH) != (b->C == gH) || a->M != b->M || a->N != b->N || a->K != b->K) {
                *why = "a GEMM's M, N, K or target (gH or not) differs";
                return 0;
            }
            if (big)
                seen[k]++;
            else if (a->N != 1) {
                *why = "an x_gemm_nn_acc into a buffer other than gH has N != 1";
                return 0;
            } else
                fin++;
            if (tiled && big) {
                long long tiles = (((long long)a->M + bm[k] - 1) / bm[k]) *
                                  (((long long)a->N + bn[k] - 1) / bn[k]);

                want = tile[k];
                if (strcmp(b->name, want) == 0 && (long long)b->gx != tiles) {
                    *why = "a _tile launch does not have the tile-count grid";
                    return 0;
                }
            }
        }
        if (strcmp(b->name, want) != 0) {
            *why = tiled ? "a launch is not the expected (tiled or untiled) kernel"
                         : "a launch differs from the default kernel";
            return 0;
        }
    }
    if (!seen[0] || !seen[1] || !seen[2] || !fin) {
        *why = "the default run lacks a logits, gH, gWb or finite-check GEMM";
        return 0;
    }
    return 1;
}

/*
 * The tiled mode must not change a single bit in the sim (the _tile twins
 * are the untiled scalar loops; on the card the claim rests on the shared
 * rounding rule, see x_gemm_tile.h, not verified on an RTX 5090): loss, gH,
 * every gW chunk and the launch count are compared with the default handle.
 * With the --wrap build gemm_census checks every launch of both passes, so
 * the switch is seen to act on each big GEMM and on nothing else.
 */
static void tiled_mode(CUcontext ctx, llmx_dev *d)
{
    static const size_t shapes[][4] = {   /* N, V, E, chunk */
        { 67, 1000, 37, 333 }, { 1, 5, 1, 7 }, { 64, 300, 70, 64 }, { 3, 129, 16, 1000 },
        { 130, 97, 33, 40 },
    };
    llmx_dev *t = open_with(ctx, "1", NULL), *x = open_with(ctx, NULL, "1");
    llmx_dev *off = open_with(ctx, "0", "1"), *bad = open_with(ctx, "2", NULL);
    llmx_dev *emp = open_with(ctx, "", "1");
    static launch_rec lr0[MAXGX], lr1[MAXGX];
    size_t s, n;

    check(t && x && off && emp, "tiled: LLMX_DEV_TILED=1, LLM_X5090=1, LLMX_DEV_TILED=0 and "
          "LLMX_DEV_TILED= (empty) open");
    check(llmx_dev_tiled(d) == 0 && (!t || llmx_dev_tiled(t) == 1) &&
              (!x || llmx_dev_tiled(x) == 1) && (!off || llmx_dev_tiled(off) == 0) &&
              (!emp || llmx_dev_tiled(emp) == 0),
          "tiled: llmx_dev_tiled reports default 0, LLMX_DEV_TILED=1 1, LLM_X5090=1 1, "
          "LLMX_DEV_TILED=0 0, empty LLMX_DEV_TILED with LLM_X5090=1 0");
    check(!bad, "tiled: LLMX_DEV_TILED=2 is refused (llmx_dev_open -> NULL)");
    if (bad)
        llmx_dev_close(bad);
    if (!t || !x || !off || !emp)
        goto out;
    for (s = 0; s < sizeof(shapes) / sizeof(shapes[0]); s++) {
        size_t N = shapes[s][0], V = shapes[s][1], E = shapes[s][2], chunk = shapes[s][3];
        size_t K = V < 4 ? V : 4;
        problem p;
        payload pl;
        int *y = (int *)xmalloc(N * sizeof(int)), kl;
        double *zT = (double *)xmalloc(N * V * 8);
        float *gH0 = (float *)xmalloc(N * E * 4), *gH1 = (float *)xmalloc(N * E * 4);
        float *gW0 = (float *)xmalloc(V * E * 4), *gW1 = (float *)xmalloc(V * E * 4);
        CUdeviceptr gH;

        problem_init(&p, N, V, E, 12.0);
        for (n = 0; n < N; n++)
            y[n] = (int)rndn(V);
        for (n = 0; n < N * V; n++)
            zT[n] = 6.0 * urand();
        payload_make(&pl, zT, N, V, K, NULL, 1);
        CK(kuMemAlloc(&gH, N * E * 4));
        for (kl = 0; kl < 2; kl++) {
            llmx_dev *hs[4];
            int h;
            double L0 = NAN, L1 = NAN;
            size_t n0, n1;
            llmx_dev_stats st0, st1;
            int e0 = tiled_run(d, &p, y, kl ? &pl.t : NULL, chunk, &L0, gH0, gW0, gH, lr0, &n0,
                               &st0);
            hs[0] = t;
            hs[1] = x;
            hs[2] = off;
            hs[3] = emp;
            for (h = 0; h < 4; h++) {
                static const char *const hn[] = { "LLMX_DEV_TILED=1", "LLM_X5090=1",
                                                  "LLMX_DEV_TILED=0 LLM_X5090=1",
                                                  "LLMX_DEV_TILED= LLM_X5090=1" };
                const char *why;
                int e1 = tiled_run(hs[h], &p, y, kl ? &pl.t : NULL, chunk, &L1, gH1, gW1, gH,
                                   lr1, &n1, &st1);
                int same = !e0 && !e1 && memcmp(&L0, &L1, sizeof(L0)) == 0 &&
                           memcmp(gH0, gH1, N * E * 4) == 0 && memcmp(gW0, gW1, V * E * 4) == 0 &&
                           st0.launches == st1.launches && st0.chunks == st1.chunks;
                check(same, "tiled %s %s N=%zu V=%zu E=%zu chunk=%zu: loss, gH, gW bit-identical "
                      "to the default, launches %zu = %zu", hn[h], kl ? "kl" : "ce", N, V, E,
                      chunk, st1.launches, st0.launches);
                if (HAVE_WRAP) {
                    int ok = gemm_census(lr0, n0, lr1, n1, gH, h < 2, &why);

                    check(ok, "tiled %s %s N=%zu V=%zu E=%zu chunk=%zu: launch census (%s GEMMs "
                          "of both passes)%s%s", hn[h], kl ? "kl" : "ce", N, V, E, chunk,
                          h < 2 ? "tiled big" : "untiled", ok ? "" : ": ", why);
                }
            }
        }
        CK(kuMemFree(gH));
        payload_free(&pl);
        problem_free(&p);
        free(y);
        free(zT);
        free(gH0);
        free(gH1);
        free(gW0);
        free(gW1);
    }
out:
    if (t)
        llmx_dev_close(t);
    if (x)
        llmx_dev_close(x);
    if (off)
        llmx_dev_close(off);
    if (emp)
        llmx_dev_close(emp);
}

/* ------------------------------------------------------------------ */
/* LLMX_DEV_KEEP / LLMX_DEV_STORE_Z / LLMX_DEV_FUSED_P1                */
/* ------------------------------------------------------------------ */

static const char *const g_part_vars[] = { "LLMX_DEV_KEEP", "LLMX_DEV_STORE_Z",
                                           "LLMX_DEV_STORE_Z_MB", "LLMX_DEV_FUSED_P1",
                                           "LLMX_DEV_TILED", "LLM_X5090" };
#define NPARTVARS (sizeof(g_part_vars) / sizeof(g_part_vars[0]))

static void parts_clear(void)
{
    size_t i;

    for (i = 0; i < NPARTVARS; i++)
        unsetenv(g_part_vars[i]);
}

/* Open a handle with the given "NAME=value" settings (NULL-terminated);
 * every part variable not named is unset. */
static llmx_dev *open_parts(CUcontext ctx, const char *const *set)
{
    char buf[96];
    llmx_dev *h;

    parts_clear();
    for (; set && *set; set++) {
        const char *eq = strchr(*set, '=');
        size_t n = eq ? (size_t)(eq - *set) : 0;

        if (!eq || n >= sizeof(buf))
            return NULL;
        memcpy(buf, *set, n);
        buf[n] = '\0';
        setenv(buf, eq + 1, 1);
    }
    h = llmx_dev_open(ctx, g_st, NULL);
    parts_clear();
    return h;
}

/* One full run (gH + cb) of CE or KL; 0 on success. */
static int full_run(llmx_dev *h, problem *p, const int *y, const llmx_topk *t, size_t chunk,
                    double *L, float *gHh, float *gW, CUdeviceptr gH, llmx_dev_stats *st)
{
    static launch_rec lr[MAXGX];
    size_t nl;

    return tiled_run(h, p, y, t, chunk, L, gHh, gW, gH, lr, &nl, st);
}

/*
 * The switches: values accepted and refused, llmx_dev_modes; LLMX_DEV_KEEP
 * and LLMX_DEV_STORE_Z bit-identical to the default handle (loss, gH, every
 * gW chunk) over growing and shrinking shapes, with their own stats and
 * device-memory behaviour; LLMX_DEV_FUSED_P1 against FP64 in matrix_parts
 * and here on its finite-flag behaviour.
 */
static void parts_mode(CUcontext ctx, llmx_dev *d)
{
    static const size_t shapes[][4] = {   /* N, V, E, chunk: grows, shrinks, grows again */
        { 3, 129, 16, 40 }, { 67, 1000, 37, 333 }, { 1, 5, 1, 7 }, { 64, 300, 70, 64 },
        { 130, 97, 33, 40 }, { 67, 1000, 37, 333 },
    };
    static const char *const s_keep[] = { "LLMX_DEV_KEEP=1", NULL };
    static const char *const s_store[] = { "LLMX_DEV_STORE_Z=1", NULL };
    static const char *const s_store1[] = { "LLMX_DEV_STORE_Z=1", "LLMX_DEV_STORE_Z_MB=1", NULL };
    static const char *const s_fused[] = { "LLMX_DEV_FUSED_P1=1", NULL };
    static const char *const s_all[] = { "LLMX_DEV_KEEP=1", "LLMX_DEV_STORE_Z=1",
                                         "LLMX_DEV_FUSED_P1=1", "LLMX_DEV_TILED=1", NULL };
    static const char *const s_off[] = { "LLMX_DEV_KEEP=0", "LLMX_DEV_STORE_Z=",
                                         "LLMX_DEV_FUSED_P1=0", "LLM_X5090=1", NULL };
    static const char *const bad[][3] = {
        { "LLMX_DEV_KEEP=2", NULL, NULL },      { "LLMX_DEV_STORE_Z=yes", NULL, NULL },
        { "LLMX_DEV_FUSED_P1=on", NULL, NULL }, { "LLMX_DEV_STORE_Z_MB=0", NULL, NULL },
        { "LLMX_DEV_STORE_Z_MB=", NULL, NULL }, { "LLMX_DEV_STORE_Z_MB=12x", NULL, NULL },
        { "LLMX_DEV_STORE_Z_MB=99999999999", NULL, NULL },
    };
    llmx_dev *hk = open_parts(ctx, s_keep), *hs = open_parts(ctx, s_store);
    llmx_dev *hs1 = open_parts(ctx, s_store1), *hf = open_parts(ctx, s_fused);
    llmx_dev *ha = open_parts(ctx, s_all), *ho = open_parts(ctx, s_off);
    size_t i, s, n;
    int nbad = 0;

    for (i = 0; i < sizeof(bad) / sizeof(bad[0]); i++) {
        llmx_dev *b = open_parts(ctx, bad[i]);

        if (b) {
            nbad++;
            llmx_dev_close(b);
        }
    }
    check(nbad == 0, "parts: invalid LLMX_DEV_KEEP / _STORE_Z / _FUSED_P1 / _STORE_Z_MB values "
          "are refused (llmx_dev_open -> NULL), %d accepted", nbad);
    check(hk && hs && hs1 && hf && ha && ho, "parts: every valid switch combination opens");
    if (!hk || !hs || !hs1 || !hf || !ha || !ho)
        goto out;
    check(llmx_dev_modes(d) == 0 && llmx_dev_modes(hk) == LLMX_DEV_MODE_KEEP &&
              llmx_dev_modes(hs) == LLMX_DEV_MODE_STORE_Z &&
              llmx_dev_modes(hf) == LLMX_DEV_MODE_FUSED_P1 &&
              llmx_dev_modes(ha) == (LLMX_DEV_MODE_KEEP | LLMX_DEV_MODE_STORE_Z |
                                     LLMX_DEV_MODE_FUSED_P1 | LLMX_DEV_MODE_TILED) &&
              llmx_dev_modes(ho) == LLMX_DEV_MODE_TILED,
          "parts: llmx_dev_modes reports each switch; LLM_X5090=1 turns on only the tiled GEMMs "
          "(modes %#x %#x %#x %#x %#x %#x)", llmx_dev_modes(d), llmx_dev_modes(hk),
          llmx_dev_modes(hs), llmx_dev_modes(hf), llmx_dev_modes(ha), llmx_dev_modes(ho));
    check(llmx_dev_trim(d) == 0 && llmx_dev_trim(hk) == 0,
          "parts: llmx_dev_trim on a handle without a cache releases 0 bytes");

    for (s = 0; s < sizeof(shapes) / sizeof(shapes[0]); s++) {
        size_t N = shapes[s][0], V = shapes[s][1], E = shapes[s][2], chunk = shapes[s][3];
        size_t K = V < 4 ? V : 4, chunks = (V + (chunk < V ? chunk : V) - 1) / (chunk < V ? chunk : V);
        problem p;
        payload pl;
        int *y = (int *)xmalloc(N * sizeof(int)), kl;
        double *zT = (double *)xmalloc(N * V * 8);
        float *gH0 = (float *)xmalloc(N * E * 4), *gH1 = (float *)xmalloc(N * E * 4);
        float *gW0 = (float *)xmalloc(V * E * 4), *gW1 = (float *)xmalloc(V * E * 4);
        CUdeviceptr gH;

        problem_init(&p, N, V, E, 12.0);
        for (n = 0; n < N; n++)
            y[n] = (int)rndn(V);
        for (n = 0; n < N * V; n++)
            zT[n] = 6.0 * urand();
        payload_make(&pl, zT, N, V, K, NULL, 1);
        CK(kuMemAlloc(&gH, N * E * 4));
        for (kl = 0; kl < 2; kl++) {
            const llmx_topk *t = kl ? &pl.t : NULL;
            const char *what = kl ? "kl" : "ce";
            double L0 = NAN, L1 = NAN;
            llmx_dev_stats st0, st1;
            unsigned long a0;
            size_t live0;
            int e0 = full_run(d, &p, y, t, chunk, &L0, gH0, gW0, gH, &st0), e1, same, h;

            /* KEEP: bit-identical; a repeated call of the same shape
             * allocates nothing; trim gives every byte back */
            live0 = g_live;
            e1 = full_run(hk, &p, y, t, chunk, &L1, gH1, gW1, gH, &st1);
            a0 = g_nalloc;
            e1 |= full_run(hk, &p, y, t, chunk, &L1, gH1, gW1, gH, &st1);
            same = !e0 && !e1 && memcmp(&L0, &L1, sizeof(L0)) == 0 &&
                   memcmp(gH0, gH1, N * E * 4) == 0 && memcmp(gW0, gW1, V * E * 4) == 0 &&
                   st0.launches == st1.launches && st1.stored_logits == 0;
            check(same, "parts KEEP %s N=%zu V=%zu E=%zu chunk=%zu: loss, gH, gW bit-identical "
                  "to the default", what, N, V, E, chunk);
            if (HAVE_WRAP)
                check(g_nalloc == a0 && g_live >= live0,
                      "parts KEEP %s N=%zu V=%zu E=%zu: the repeated call allocates nothing "
                      "(%lu allocations), the cache stays resident (%zu bytes)", what, N, V, E,
                      g_nalloc - a0, g_live - live0);

            /* STORE_Z (default cap): bit-identical, logits stored, one launch
             * less per chunk; with a 1 MiB cap a larger problem falls back */
            for (h = 0; h < 2; h++) {
                llmx_dev *hh = h ? hs1 : hs;
                int want = !h || chunks == 1 || N * V * 4 <= (1u << 20);
                size_t big0 = 0;

                if (HAVE_WRAP)
                    (void)mem_before();
                e1 = full_run(hh, &p, y, t, chunk, &L1, gH1, gW1, gH, &st1);
                big0 = g_big;
                same = !e0 && !e1 && memcmp(&L0, &L1, sizeof(L0)) == 0 &&
                       memcmp(gH0, gH1, N * E * 4) == 0 && memcmp(gW0, gW1, V * E * 4) == 0;
                check(same && st1.stored_logits == (size_t)want &&
                          st1.launches == st0.launches - (want ? chunks : 0) &&
                          st1.peak_logit_bytes == N * (want ? V : (chunk < V ? chunk : V)) * 4 &&
                          (!HAVE_WRAP || !want || big0 >= N * V * 4),
                      "parts STORE_Z%s %s N=%zu V=%zu E=%zu chunk=%zu: loss, gH, gW bit-identical "
                      "to the default; stored %zu (want %d), launches %zu = %zu - %zu, logits "
                      "buffer %zu B", h ? " (cap 1 MiB)" : "", what, N, V, E, chunk,
                      st1.stored_logits, want, st1.launches, st0.launches, want ? chunks : 0,
                      st1.peak_logit_bytes);
            }

            /* all four together: KL stays bit-identical (FUSED_P1 is CE only) */
            if (kl) {
                e1 = full_run(ha, &p, y, t, chunk, &L1, gH1, gW1, gH, &st1);
                same = !e0 && !e1 && memcmp(&L0, &L1, sizeof(L0)) == 0 &&
                       memcmp(gH0, gH1, N * E * 4) == 0 && memcmp(gW0, gW1, V * E * 4) == 0;
                check(same, "parts KEEP+STORE_Z+FUSED_P1+TILED kl N=%zu V=%zu E=%zu chunk=%zu: "
                      "bit-identical to the default (the fused pass 1 is CE only)", N, V, E, chunk);
            }
        }
        CK(kuMemFree(gH));
        payload_free(&pl);
        problem_free(&p);
        free(y);
        free(zT);
        free(gH0);
        free(gH1);
        free(gW0);
        free(gW1);
    }
    if (HAVE_WRAP) {
        size_t live = g_live, nl = g_nlive, fr = llmx_dev_trim(hk);

        check(fr > 0 && live - g_live == fr && nl > g_nlive && llmx_dev_trim(hk) == 0,
              "parts KEEP: llmx_dev_trim releases the cache (%zu bytes, %zu buffers), a second "
              "trim releases 0", fr, nl - g_nlive);
    }

    /* FUSED_P1: the finite flag.  Equal logits of 1.96e38 (finite) whose
     * row sum overflows: the unfused check rejects them, the flag accepts
     * them (loss = log V).  An inf in H is rejected by both. */
    {
        size_t N = 2, V = 4, E = 1;
        float Hh[2] = { 1.4e19f, 1.4e19f }, Wh[4] = { 1.4e19f, 1.4e19f, 1.4e19f, 1.4e19f };
        int y[2] = { 1, 3 };
        CUdeviceptr dH, dW;
        double L0 = NAN, L1 = NAN;
        int r0, r1;

        CK(kuMemAlloc(&dH, N * E * 4));
        CK(kuMemAlloc(&dW, V * E * 4));
        CK(kuMemcpyHtoD(dH, Hh, sizeof(Hh)));
        CK(kuMemcpyHtoD(dW, Wh, sizeof(Wh)));
        r0 = llmx_dev_ce(d, dH, dW, y, N, V, E, 3, &L0, 0, NULL, NULL, NULL);
        r1 = llmx_dev_ce(hf, dH, dW, y, N, V, E, 3, &L1, 0, NULL, NULL, NULL);
        {
            double Hd[2] = { Hh[0], Hh[1] }, Wd[4] = { Wh[0], Wh[1], Wh[2], Wh[3] }, Lr = NAN;
            int rr = llmx_ref_ce_full(Hd, Wd, y, N, V, E, &Lr, NULL, NULL);

            /* (lse - z[y] is 0 in double at |z| ~ 2e38: log 4 is below its ulp) */
            check(r0 == -1 && strstr(llmx_dev_error(d), "非有限值") != NULL && r1 == 0 &&
                      rr == 0 && loss_err(L1, Lr) <= TOL_LOSS,
                  "parts FUSED_P1: finite logits whose row sum overflows f32 -- default rejects "
                  "(rc %d), fused accepts (rc %d) with the FP64 reference's loss %.9g (%.9g)",
                  r0, r1, L1, Lr);
        }
        Hh[1] = INFINITY;
        CK(kuMemcpyHtoD(dH, Hh, sizeof(Hh)));
        r0 = llmx_dev_ce(d, dH, dW, y, N, V, E, 3, &L0, 0, NULL, NULL, NULL);
        r1 = llmx_dev_ce(hf, dH, dW, y, N, V, E, 3, &L1, 0, NULL, NULL, NULL);
        check(r0 == -1 && r1 == -1 && strstr(llmx_dev_error(hf), "第 1 列") != NULL &&
                  strstr(llmx_dev_error(hf), "非有限值") != NULL,
              "parts FUSED_P1: +inf in H row 1 is rejected with the same message (%s)",
              llmx_dev_error(hf));
        CK(kuMemFree(dH));
        CK(kuMemFree(dW));
    }
out:
    if (hk)
        llmx_dev_close(hk);
    if (hs)
        llmx_dev_close(hs);
    if (hs1)
        llmx_dev_close(hs1);
    if (hf)
        llmx_dev_close(hf);
    if (ha)
        llmx_dev_close(ha);
    if (ho)
        llmx_dev_close(ho);
}

/*
 * The FP64 matrix again on a handle with LLMX_DEV_STORE_Z, LLMX_DEV_FUSED_P1
 * and LLMX_DEV_TILED (run_dev follows llmx_dev_modes: launches, stats and
 * device-memory bounds of the fused / stored schedule).  The fused CE pass 1
 * changes fp32 rounding, so this is where its accuracy is checked (same
 * DESIGN tolerances).  Its fallback counts and worst values are reported on
 * their own line and kept out of the bounds of the default matrix.
 */
static void matrix_parts(CUcontext ctx)
{
    static const char *const s_all[] = { "LLMX_DEV_STORE_Z=1", "LLMX_DEV_FUSED_P1=1",
                                         "LLMX_DEV_TILED=1", NULL };
    llmx_dev *h = open_parts(ctx, s_all);
    int c0 = g_cancel_runs, r0 = g_res_runs, s0 = g_subnormal_runs;
    double cw = g_cancel_worst, cp = g_cancel_primary, rw = g_res_worst, rp = g_res_primary;
    double w[6];

    w[0] = w_ce_loss;
    w[1] = w_ce_gh;
    w[2] = w_ce_gw;
    w[3] = w_kl_loss;
    w[4] = w_kl_gh;
    w[5] = w_kl_gw;
    w_ce_loss = w_ce_gh = w_ce_gw = w_kl_loss = w_kl_gh = w_kl_gw = 0.0;
    check(h != NULL, "matrix STORE_Z+FUSED_P1+TILED: handle opens");
    if (!h)
        return;
    reseed(8);
    matrix(h);
    printf("     STORE_Z+FUSED_P1+TILED matrix, worst device-vs-FP64 errors: ce loss %.2e gH %.2e "
           "gW %.2e, kl loss %.2e gH %.2e gW %.2e; relaxed-metric runs %d + %d\n",
           w_ce_loss, w_ce_gh, w_ce_gw, w_kl_loss, w_kl_gh, w_kl_gw, g_cancel_runs - c0,
           g_res_runs - r0);
    llmx_dev_close(h);
    w_ce_loss = w[0];
    w_ce_gh = w[1];
    w_ce_gw = w[2];
    w_kl_loss = w[3];
    w_kl_gh = w[4];
    w_kl_gw = w[5];
    g_cancel_runs = c0;
    g_res_runs = r0;
    g_subnormal_runs = s0;
    g_cancel_worst = cw;
    g_cancel_primary = cp;
    g_res_worst = rw;
    g_res_primary = rp;
}

/* Fault injection on the switches: the k-th ku* call of a run fails, for
 * every k.  STORE_Z + FUSED_P1: no leak per call.  KEEP: the cache may stay
 * (that is its purpose), but the call still returns -1 with a message, the
 * next clean call succeeds bit-identically, and llmx_dev_trim then gives
 * every byte back. */
static void parts_inject(CUcontext ctx)
{
    static const char *const s_sf[] = { "LLMX_DEV_STORE_Z=1", "LLMX_DEV_FUSED_P1=1", NULL };
    static const char *const s_keep[] = { "LLMX_DEV_KEEP=1", "LLMX_DEV_STORE_Z=1",
                                          "LLMX_DEV_FUSED_P1=1", NULL };
    size_t N = 3, V = 53, E = 8, K = 4, n;
    llmx_dev *hv[2];
    problem p;
    payload pl;
    int y[3], kl, hi;
    double L, *zT;
    CUdeviceptr gHd;
    float *gWf;

    if (!HAVE_WRAP)
        return;
    hv[0] = open_parts(ctx, s_sf);
    hv[1] = open_parts(ctx, s_keep);
    check(hv[0] && hv[1], "parts injection: handles open");
    if (!hv[0] || !hv[1])
        goto out;
    problem_init(&p, N, V, E, 5.0);
    CK(kuMemAlloc(&gHd, N * E * 4));
    gWf = (float *)xmalloc(V * E * 4);
    zT = (double *)xmalloc(N * V * 8);
    for (n = 0; n < N * V; n++)
        zT[n] = 3.0 * urand();
    for (n = 0; n < N; n++)
        y[n] = (int)rndn(V);
    payload_make(&pl, zT, N, V, K, NULL, 1);
    for (hi = 0; hi < 2; hi++)
        for (kl = 0; kl < 2; kl++) {
            llmx_dev *h = hv[hi];
            unsigned long T, k, base;
            int bad = 0, rc;
            double L0;
            cbctx cbc;
            memsnap ms;

#define RUN_P()                                                                          \
    (cb_reset(&cbc, gWf, V, E, 7),                                                       \
     kl ? llmx_dev_kl_tail(h, p.H, p.W, &pl.t, N, V, E, 7, &L, gHd, sink, &cbc, NULL)    \
        : llmx_dev_ce(h, p.H, p.W, y, N, V, E, 7, &L, gHd, sink, &cbc, NULL))
            (void)llmx_dev_trim(h);
            ms = mem_before();
            g_fail_at = 0;
            base = g_ops;
            rc = RUN_P();
            T = g_ops - base;
            L0 = L;
            if (rc != 0) {
                check(0, "parts %s injection baseline run failed: %s", kl ? "kl" : "ce",
                      llmx_dev_error(h));
                continue;
            }
            (void)llmx_dev_trim(h);
            for (k = 1; k <= T; k++) {
                int ok;

                ms = mem_before();
                g_fail_at = g_ops + k;
                rc = RUN_P();
                g_fail_at = 0;
                if (hi == 0) {
                    ok = mem_leak_free(ms) &&
                         (k < T ? rc == -1 && llmx_dev_error(h)[0] != '\0' : rc == 0);
                } else {
                    /* the clean-up sync is the last counted call only without
                     * the cache; with it the last call is the final sync */
                    int rc2;
                    ok = k < T ? rc == -1 && llmx_dev_error(h)[0] != '\0' : rc == 0;
                    rc2 = RUN_P();
                    ok = ok && rc2 == 0 && memcmp(&L, &L0, sizeof(L)) == 0;
                    (void)llmx_dev_trim(h);
                    ok = ok && mem_leak_free(ms);
                }
                if (!ok) {
                    bad++;
                    printf("FAIL parts %s %s: injected failure at ku call %lu/%lu -> rc=%d "
                           "leak=%d \"%s\"\n", hi ? "KEEP+STORE_Z+FUSED_P1" : "STORE_Z+FUSED_P1",
                           kl ? "kl" : "ce", k, T, rc, !mem_leak_free(ms), llmx_dev_error(h));
                }
            }
#undef RUN_P
            check(bad == 0, "parts %s %s gH+cb: failure injected into each of the %lu ku calls -> "
                  "-1 with message%s", hi ? "KEEP+STORE_Z+FUSED_P1" : "STORE_Z+FUSED_P1",
                  kl ? "kl" : "ce", T,
                  hi ? ", next clean call bit-identical, trim leaves no device memory"
                     : ", no device leak");
        }
    payload_free(&pl);
    problem_free(&p);
    CK(kuMemFree(gHd));
    free(gWf);
    free(zT);
out:
    if (hv[0])
        llmx_dev_close(hv[0]);
    if (hv[1])
        llmx_dev_close(hv[1]);
}

/* ------------------------------------------------------------------ */
/* error paths                                                         */
/* ------------------------------------------------------------------ */

/* rc must be -1, the message non-empty, no device memory leaked. */
static void expect_err(llmx_dev *d, int rc, memsnap ms, const char *what)
{
    int ok = rc == -1 && llmx_dev_error(d)[0] != '\0' && mem_leak_free(ms);

    check(ok, "error: %s -> rc=%d \"%s\"", what, rc, llmx_dev_error(d));
}

#define ERR_CE(what, H_, W_, y_, N_, V_, E_, ch_, gH_)                              \
    do {                                                                            \
        memsnap ms_ = mem_before();                                                 \
        int rc_ = llmx_dev_ce(d, H_, W_, y_, N_, V_, E_, ch_, &L, gH_, NULL, NULL, NULL); \
        expect_err(d, rc_, ms_, what);                                              \
    } while (0)

#define ERR_KL(what, t_, N_, V_, ch_)                                               \
    do {                                                                            \
        memsnap ms_ = mem_before();                                                 \
        int rc_ = llmx_dev_kl_tail(d, p.H, p.W, t_, N_, V_, E, ch_, &L, gHd, NULL, NULL, \
                                   NULL);                                           \
        expect_err(d, rc_, ms_, what);                                              \
    } while (0)

/* One payload-consistency case (llmx_speed.h, llmx_topk, LLMX_TEACHER_TOL)
 * on the device: rejected (-1, message naming row 1, no leak, like the
 * reference) or accepted (loss equal to the reference's). */
static void tv_dev(llmx_dev *d, const problem *p, const llmx_topk *t, size_t N, size_t V, size_t E,
                   CUdeviceptr gHd, int want_ok, const char *what)
{
    memsnap ms = mem_before();
    double Ld = 0.0, Lr = 0.0;
    int rc = llmx_dev_kl_tail(d, p->H, p->W, t, N, V, E, 7, &Ld, gHd, NULL, NULL, NULL);
    int rr = llmx_ref_kl_tail(p->Hd, p->Wd, t, N, V, E, 7, &Lr, NULL, NULL);
    const char *msg = llmx_dev_error(d);

    if (want_ok)
        check(rc == 0 && rr == 0 && msg[0] == '\0' && loss_err(Ld, Lr) <= TOL_LOSS && mem_leak_free(ms),
              "kl payload %s: accepted like the reference (rc=%d ref=%d dL=%.2e)", what, rc, rr,
              loss_err(Ld, Lr));
    else
        check(rc == -1 && rr == -1 && strstr(msg, "第 1 列") != NULL && mem_leak_free(ms),
              "kl payload %s: rejected like the reference (rc=%d ref=%d) \"%s\"", what, rc, rr, msg);
}

/* Each consistency rule just outside (rejected) and just inside (accepted)
 * the tolerance, all on row 1 of a valid payload pl. */
static void payload_consistency(llmx_dev *d, const problem *p, const payload *pl, CUdeviceptr gHd)
{
    size_t N = p->N, V = p->V, E = p->E, K = pl->t.K, i, j;
    const double tol = LLMX_TEACHER_TOL;
    double *lg = (double *)xmalloc(N * K * 8), *lz = (double *)xmalloc(N * 8);
    double *lp = (double *)xmalloc(N * 8), pS = 0.0, pt = exp(pl->lpt[1]);
    llmx_topk t;
    char what[96];

    for (j = 0; j < K; j++)
        pS += exp(pl->logit[K + j] - pl->logZ[1]);
    check(fabs(pS + pt - 1.0) <= 1e-12 && pt > 0.05 && pt < 0.95,
          "kl payload: base row 1 sums to 1 (ids %.4f + tail %.4f)", pS, pt);
    for (i = 0; i < 10; i++) {
        int ok = 0;
        memcpy(lg, pl->logit, N * K * 8);
        memcpy(lz, pl->logZ, N * 8);
        memcpy(lp, pl->lpt, N * 8);
        t = pl->t;
        t.logit = lg;
        t.logZ = lz;
        t.log_ptail = lp;
        if (i < 4) {
            /* rule 1: one bucket above 1 (other ids and the tail at 0);
             * i = 2, 3 with log_ptail NULL */
            double dd = (i & 1) ? 1.5 * tol : 0.9 * tol;
            for (j = 0; j < K; j++)
                lg[K + j] = -INFINITY;
            lg[K] = lz[1] + dd;
            lp[1] = -INFINITY;
            if (i >= 2)
                t.log_ptail = NULL;
            ok = !(i & 1);
            snprintf(what, sizeof(what), "logit - logZ = %.2g tol%s", dd / tol, i >= 2 ? ", log_ptail NULL" : "");
        } else if (i < 6) {
            /* rule 2: log_ptail above 0, every id at probability 0 */
            for (j = 0; j < K; j++)
                lg[K + j] = -INFINITY;
            lp[1] = i == 5 ? 1.5 * tol : 0.9 * tol;
            ok = i == 4;
            snprintf(what, sizeof(what), "log_ptail = %.2g tol", lp[1] / tol);
        } else if (i < 8) {
            /* rule 3: buckets sum to 1 -/+ (1.05 or 0.95) tol */
            double dd = (i == 6 ? -1.05 : 0.95) * tol;
            lp[1] = log(pt + dd);
            ok = i == 7;
            snprintf(what, sizeof(what), "buckets sum to 1 %+.4f", dd);
        } else {
            /* rule 4: log_ptail NULL and sum_S p_T above 1 (logZ too small) */
            double f = 1.0 + (i == 8 ? 1.05 : 0.95) * tol;
            lz[1] = pl->logZ[1] + log(pS) - log(f);
            t.log_ptail = NULL;
            ok = i == 9;
            snprintf(what, sizeof(what), "log_ptail NULL, sum_S p_T = 1 + %.2f tol", (f - 1.0) / tol);
        }
        tv_dev(d, p, &t, N, V, E, gHd, ok, what);
    }
    free(lg);
    free(lz);
    free(lp);
}

static void errors(llmx_dev *d)
{
    size_t N = 3, V = 53, E = 8, K = 4, n, i;
    problem p;
    payload pl, pv;
    llmx_topk tb;
    int y[3], ybad[3];
    double L, *zT, *logit_bad, logZ_bad[3], lpt_bad[3];
    int *ids_bad;
    CUdeviceptr gHd;
    memsnap ms;
    int rc;

    problem_init(&p, N, V, E, 5.0);
    CK(kuMemAlloc(&gHd, N * E * 4));
    zT = (double *)xmalloc(N * V * 8);
    for (n = 0; n < N * V; n++)
        zT[n] = 3.0 * urand();
    for (n = 0; n < N; n++)
        y[n] = (int)rndn(V);
    payload_make(&pl, zT, N, V, K, NULL, 1);

    check(llmx_dev_ce(NULL, p.H, p.W, y, N, V, E, 7, &L, 0, NULL, NULL, NULL) == -1 &&
          llmx_dev_kl_tail(NULL, p.H, p.W, &pl.t, N, V, E, 7, &L, 0, NULL, NULL, NULL) == -1 &&
          llmx_dev_error(NULL)[0] == '\0',
          "error: NULL handle -> -1, llmx_dev_error(NULL) == \"\"");
    check(llmx_dev_open(NULL, g_st, NULL) == NULL, "error: llmx_dev_open(ctx NULL) -> NULL");

    /* ---- shapes and pointers (CE) ---- */
    ERR_CE("ce H == 0", 0, p.W, y, N, V, E, 7, 0);
    ERR_CE("ce W == 0", p.H, 0, y, N, V, E, 7, 0);
    ERR_CE("ce H not 4-aligned", p.H + 2, p.W, y, N, V, E, 7, 0);
    ERR_CE("ce gH not 4-aligned", p.H, p.W, y, N, V, E, 7, gHd + 1);
    ERR_CE("ce N == 0", p.H, p.W, y, 0, V, E, 7, 0);
    ERR_CE("ce V == 0", p.H, p.W, y, N, 0, E, 7, 0);
    ERR_CE("ce E == 0", p.H, p.W, y, N, V, 0, 7, 0);
    ERR_CE("ce chunk == 0", p.H, p.W, y, N, V, E, 0, 0);
    ERR_CE("ce N > INT_MAX", p.H, p.W, y, (size_t)1 << 31, V, E, 7, 0);
    ERR_CE("ce V > INT_MAX", p.H, p.W, y, N, (size_t)1 << 31, E, 7, 0);
    ERR_CE("ce E > INT_MAX", p.H, p.W, y, N, V, (size_t)1 << 31, 7, 0);
    ERR_CE("ce launch > 2^31-1 blocks", p.H, p.W, y, (size_t)1 << 30, V, (size_t)1 << 30, 7, 0);
    ERR_CE("ce y == NULL", p.H, p.W, NULL, N, V, E, 7, 0);
    memcpy(ybad, y, sizeof(y));
    ybad[2] = -1;
    ERR_CE("ce y = -1", p.H, p.W, ybad, N, V, E, 7, 0);
    ybad[2] = (int)V;
    ERR_CE("ce y = V", p.H, p.W, ybad, N, V, E, 7, 0);
    /* caught by the host range check itself, not only by the NaN gather
     * sentinel behind it */
    check(strstr(llmx_dev_error(d), "y[2] = 53") != NULL,
          "ce y = V rejected by the range check (message names y[2])");
    ERR_CE("ce gH overlaps H", p.H, p.W, y, N, V, E, 7, p.H);
    ERR_CE("ce gH overlaps W", p.H, p.W, y, N, V, E, 7, p.W + 4 * E);

    /* ---- payloads (KL) ---- */
    ERR_KL("kl t == NULL", NULL, N, V, 7);
    ERR_KL("kl chunk == 0", &pl.t, N, V, 0);
    ERR_KL("kl N == 0", &pl.t, 0, V, 7);
    tb = pl.t;
    tb.K = 0;
    ERR_KL("kl K == 0", &tb, N, V, 7);
    tb.K = V + 1;
    ERR_KL("kl K > V", &tb, N, V, 7);
    tb = pl.t;
    tb.ids = NULL;
    ERR_KL("kl ids == NULL", &tb, N, V, 7);
    tb = pl.t;
    tb.logit = NULL;
    ERR_KL("kl logit == NULL", &tb, N, V, 7);
    tb = pl.t;
    tb.logZ = NULL;
    ERR_KL("kl logZ == NULL", &tb, N, V, 7);

    ids_bad = (int *)xmalloc(N * K * sizeof(int));
    logit_bad = (double *)xmalloc(N * K * 8);
    for (i = 0; i < 5; i++) {
        static const char *const what[] = { "kl duplicate id in a row", "kl id = -1",
                                             "kl id = V", "kl teacher logit NaN",
                                             "kl teacher logit +inf" };
        memcpy(ids_bad, pl.ids, N * K * sizeof(int));
        memcpy(logit_bad, pl.logit, N * K * 8);
        if (i == 0)
            ids_bad[1 * K + 3] = ids_bad[1 * K + 0];
        else if (i == 1)
            ids_bad[2 * K + 1] = -1;
        else if (i == 2)
            ids_bad[0 * K + 2] = (int)V;
        else
            logit_bad[1 * K + 1] = i == 3 ? NAN : INFINITY;
        tb = pl.t;
        tb.ids = ids_bad;
        tb.logit = logit_bad;
        ERR_KL(what[i], &tb, N, V, 7);
    }
    for (i = 0; i < 4; i++) {
        static const char *const what[] = { "kl logZ NaN", "kl logZ +inf", "kl log_ptail NaN",
                                             "kl log_ptail +inf" };
        memcpy(logZ_bad, pl.logZ, sizeof(logZ_bad));
        memcpy(lpt_bad, pl.lpt, sizeof(lpt_bad));
        if (i < 2)
            logZ_bad[1] = i == 0 ? NAN : INFINITY;
        else
            lpt_bad[2] = i == 2 ? NAN : INFINITY;
        tb = pl.t;
        tb.logZ = logZ_bad;
        tb.log_ptail = lpt_bad;
        ERR_KL(what[i], &tb, N, V, 7);
    }
    {
        memsnap ms_ = mem_before();
        int rc_ = llmx_dev_kl_tail(d, 0, p.W, &pl.t, N, V, E, 7, &L, 0, NULL, NULL, NULL);
        expect_err(d, rc_, ms_, "kl H == 0");
        ms_ = mem_before();
        rc_ = llmx_dev_kl_tail(d, p.H, p.W, &pl.t, N, V, E, 7, &L, p.H, NULL, NULL, NULL);
        expect_err(d, rc_, ms_, "kl gH overlaps H");
    }

    /* K == V: valid with an empty teacher tail (log_ptail NULL or -inf).  A
     * given log_ptail of mass <= LLMX_TEACHER_TOL is dropped (llmx_speed.h,
     * llmx_topk): device and reference give exactly the results of NULL; a
     * larger tail mass is rejected by validation */
    payload_make(&pv, zT, N, V, V, NULL, 1);
    ms = mem_before();
    rc = llmx_dev_kl_tail(d, p.H, p.W, &pv.t, N, V, E, 7, &L, gHd, NULL, NULL, NULL);
    check(rc == 0 && pv.lpt[0] == -INFINITY && mem_leak_free(ms),
          "kl K == V with log_ptail = -inf is valid (rc=%d)", rc);
    pv.t.log_ptail = NULL;
    rc = llmx_dev_kl_tail(d, p.H, p.W, &pv.t, N, V, E, 7, &L, gHd, NULL, NULL, NULL);
    check(rc == 0, "kl K == V with log_ptail NULL is valid (rc=%d)", rc);
    {
        double *gH0 = (double *)xmalloc(N * E * 8), *gW0 = (double *)xmalloc(V * E * 8);
        double *gH1 = (double *)xmalloc(N * E * 8), *gW1 = (double *)xmalloc(V * E * 8);
        float *d0 = (float *)xmalloc(N * E * 4), *d1 = (float *)xmalloc(N * E * 4);
        double L0, L1, Ld0, Ld1;
        int rr, k;
        char why[400];
        runres r;

        rr = llmx_ref_kl_tail(p.Hd, p.Wd, &pv.t, N, V, E, 7, &L0, gH0, gW0);
        rc = llmx_dev_kl_tail(d, p.H, p.W, &pv.t, N, V, E, 7, &Ld0, gHd, NULL, NULL, NULL);
        CK(kuMemcpyDtoH(d0, gHd, N * E * 4));
        check(rr == 0 && rc == 0, "kl K == V, log_ptail NULL: reference and device (rr=%d rc=%d)", rr, rc);
        for (k = 0; k < 3; k++) {
            static const char *const nm[3] = { "log(1.1e-16)", "log(5e-3)", "log(1e-3)" };

            for (n = 0; n < N; n++)
                lpt_bad[n] = n != 1 ? -INFINITY
                             : k == 0 ? log(1.1102230246251565e-16) : k == 1 ? log(5e-3) : log(1e-3);
            pv.t.log_ptail = lpt_bad;
            rr = llmx_ref_kl_tail(p.Hd, p.Wd, &pv.t, N, V, E, 7, &L1, gH1, gW1);
            r = run_dev(d, &p, NULL, &pv.t, 7, MODE_BOTH, L1, gH1, gW1, maxabs_d(gH1, N * E),
                        maxabs_d(gW1, V * E), why, sizeof(why));
            rc = llmx_dev_kl_tail(d, p.H, p.W, &pv.t, N, V, E, 7, &Ld1, gHd, NULL, NULL, NULL);
            CK(kuMemcpyDtoH(d1, gHd, N * E * 4));
            check(rr == 0 && L1 == L0 && memcmp(gH1, gH0, N * E * 8) == 0 &&
                      memcmp(gW1, gW0, V * E * 8) == 0 && r.ok && rc == 0 && Ld1 == Ld0 &&
                      memcmp(d1, d0, N * E * 4) == 0,
                  "kl K == V, log_ptail = %s in row 1: accepted, tail dropped; reference and device "
                  "identical to NULL, device vs reference ok (rr=%d rc=%d %s)", nm[k], rr, rc, why);
        }
        for (n = 0; n < N; n++)
            lpt_bad[n] = n == 1 ? log(0.5) : -INFINITY;
        ms = mem_before();
        rc = llmx_dev_kl_tail(d, p.H, p.W, &pv.t, N, V, E, 7, &L, gHd, NULL, NULL, NULL);
        check(rc == -1 && strstr(llmx_dev_error(d), "K == V") != NULL &&
                  strstr(llmx_dev_error(d), "第 1 列") != NULL && mem_leak_free(ms),
              "error: kl K == V, log_ptail = log(0.5): rejected by validation -> rc=%d \"%s\"", rc,
              llmx_dev_error(d));
        rr = llmx_ref_kl_tail(p.Hd, p.Wd, &pv.t, N, V, E, 7, &L, NULL, NULL);
        check(rr == -1, "reference agrees: K == V, log_ptail = log(0.5) -> -1");
        free(gH0);
        free(gW0);
        free(gH1);
        free(gW1);
        free(d0);
        free(d1);
    }
    payload_free(&pv);

    /* teacher logit -inf (p_T = 0) is valid, as in the reference; its mass
     * moves to the tail so that the buckets still sum to 1 (LLMX_TEACHER_TOL) */
    memcpy(logit_bad, pl.logit, N * K * 8);
    memcpy(lpt_bad, pl.lpt, sizeof(lpt_bad));
    lpt_bad[1] = log(exp(pl.lpt[1]) + exp(pl.logit[K + 2] - pl.logZ[1]));
    logit_bad[K + 2] = -INFINITY;
    tb = pl.t;
    tb.logit = logit_bad;
    tb.log_ptail = lpt_bad;
    {
        double Lr, Ld;
        int rr = llmx_ref_kl_tail(p.Hd, p.Wd, &tb, N, V, E, 7, &Lr, NULL, NULL);
        rc = llmx_dev_kl_tail(d, p.H, p.W, &tb, N, V, E, 7, &Ld, 0, NULL, NULL, NULL);
        check(rr == 0 && rc == 0 && loss_err(Ld, Lr) <= TOL_LOSS,
              "kl teacher logit -inf is valid like the reference (rc=%d ref=%d dL=%.2e)", rc, rr,
              loss_err(Ld, Lr));
    }
    payload_consistency(d, &p, &pl, gHd);
    free(ids_bad);
    free(logit_bad);

    /* ---- non-finite inputs and f32 overflow -> error, never a loss ---- */
    for (i = 0; i < 5; i++) {
        static const char *const what[] = {
            "W NaN in a whole chunk (chunk=1, row not a target / not in S)",
            "H +inf", "W -inf", "H NaN", "f32 logit overflow (finite H, W)" };
        size_t row = 17, pos = 0;
        float *arr = (i == 1 || i == 3) ? p.Hf : p.Wf;
        int yy[3] = { 3, 30, 40 };
        int idsk[3 * 4] = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };
        payload pk;
        char msg[200];
        float save;

        pos = arr == p.Hf ? 1 * E + 3 : row * E + 2;
        save = arr[pos];
        arr[pos] = i == 0 || i == 3 ? NAN : i == 1 ? INFINITY : i == 2 ? -INFINITY : 3e38f;
        if (i == 4)
            for (n = 0; n < N; n++)
                p.Hf[n * E + 2] = 1e10f;
        CK(kuMemcpyHtoD(p.H, p.Hf, N * E * 4));
        CK(kuMemcpyHtoD(p.W, p.Wf, V * E * 4));
        ms = mem_before();
        rc = llmx_dev_ce(d, p.H, p.W, yy, N, V, E, 1, &L, gHd, NULL, NULL, NULL);
        snprintf(msg, sizeof(msg), "ce %s", what[i]);
        expect_err(d, rc, ms, msg);
        payload_make(&pk, zT, N, V, K, idsk, 1);
        ms = mem_before();
        rc = llmx_dev_kl_tail(d, p.H, p.W, &pk.t, N, V, E, 1, &L, 0, NULL, NULL, NULL);
        snprintf(msg, sizeof(msg), "kl %s", what[i]);
        expect_err(d, rc, ms, msg);
        payload_free(&pk);
        arr[pos] = save;
        if (i == 4)
            for (n = 0; n < N; n++)
                p.Hf[n * E + 2] = (float)p.Hd[n * E + 2];
        problem_sync(&p);
    }

    /* the handle keeps working and the error text is cleared */
    rc = llmx_dev_ce(d, p.H, p.W, y, N, V, E, 7, &L, gHd, NULL, NULL, NULL);
    check(rc == 0 && llmx_dev_error(d)[0] == '\0',
          "handle usable after errors, llmx_dev_error cleared (rc=%d \"%s\")", rc,
          llmx_dev_error(d));

    payload_free(&pl);
    problem_free(&p);
    CK(kuMemFree(gHd));
    free(zT);
}

/* Fault injection: the k-th ku* call of a run fails, for every k. */
static void inject_all(llmx_dev *d)
{
    size_t N = 3, V = 53, E = 8, K = 4, n;
    problem p;
    payload pl;
    int y[3], kl, mode;
    double L, *zT;
    CUdeviceptr gHd;
    float *gWf;

    if (!HAVE_WRAP) {
        printf("略過 fault injection / device-memory accounting（未用 -DLLMX_TEST_WRAP 與 "
               "-Wl,--wrap 建置）\n");
        return;
    }
    problem_init(&p, N, V, E, 5.0);
    CK(kuMemAlloc(&gHd, N * E * 4));
    gWf = (float *)xmalloc(V * E * 4);
    zT = (double *)xmalloc(N * V * 8);
    for (n = 0; n < N * V; n++)
        zT[n] = 3.0 * urand();
    for (n = 0; n < N; n++)
        y[n] = (int)rndn(V);
    payload_make(&pl, zT, N, V, K, NULL, 1);
    for (kl = 0; kl < 2; kl++)
        for (mode = 0; mode < 4; mode += 3) {
            unsigned long T, k, base;
            int bad = 0, rc;
            cbctx cbc;
            memsnap ms;

#define RUN_ONCE()                                                                       \
    (cb_reset(&cbc, gWf, V, E, 7),                                                       \
     kl ? llmx_dev_kl_tail(d, p.H, p.W, &pl.t, N, V, E, 7, &L, mode ? gHd : 0,           \
                           mode ? sink : NULL, &cbc, NULL)                               \
        : llmx_dev_ce(d, p.H, p.W, y, N, V, E, 7, &L, mode ? gHd : 0,                    \
                      mode ? sink : NULL, &cbc, NULL))
            g_fail_at = 0;
            base = g_ops;
            rc = RUN_ONCE();
            T = g_ops - base;
            if (rc != 0) {
                check(0, "%s injection baseline run failed: %s", kl ? "kl" : "ce",
                      llmx_dev_error(d));
                continue;
            }
            for (k = 1; k <= T; k++) {
                int ok;
                ms = mem_before();
                g_fail_at = g_ops + k;
                rc = RUN_ONCE();
                g_fail_at = 0;
                /* the last counted call is the clean-up synchronisation,
                 * whose result is ignored by design */
                ok = mem_leak_free(ms) &&
                     (k < T ? rc == -1 && llmx_dev_error(d)[0] != '\0' : rc == 0);
                if (!ok) {
                    bad++;
                    printf("FAIL %s %s: injected failure at ku call %lu/%lu -> rc=%d leak=%d "
                           "\"%s\"\n", kl ? "kl" : "ce", mode ? "gH+cb" : "loss only", k, T, rc,
                           !mem_leak_free(ms), llmx_dev_error(d));
                }
            }
#undef RUN_ONCE
            check(bad == 0, "%s %s: failure injected into each of the %lu ku calls -> -1 with "
                  "message, no device leak", kl ? "kl" : "ce", mode ? "gH+cb" : "loss only", T);
        }
    payload_free(&pl);
    problem_free(&p);
    CK(kuMemFree(gHd));
    free(gWf);
    free(zT);
}

/* Measurement for the docs: N=64, V=1000, E=256, chunk=64. */
static void measure(llmx_dev *d)
{
    problem p;
    int y[64];
    size_t n;
    double L;
    llmx_dev_stats st;
    CUdeviceptr gHd;
    cbctx cbc;
    float *gWf = (float *)xmalloc(1000 * 256 * 4);
    memsnap ms;
    int rc;

    problem_init(&p, 64, 1000, 256, 20.0);
    CK(kuMemAlloc(&gHd, 64 * 256 * 4));
    for (n = 0; n < 64; n++)
        y[n] = (int)rndn(1000);
    cb_reset(&cbc, gWf, 1000, 256, 64);
    ms = mem_before();
    rc = llmx_dev_ce(d, p.H, p.W, y, 64, 1000, 256, 64, &L, gHd, sink, &cbc, &st);
    check(rc == 0 && st.peak_logit_bytes == 64 * 64 * 4 && st.full_logit_bytes == 64 * 1000 * 4,
          "measure N=64 V=1000 E=256 chunk=64: logits buffer %zu B vs full %zu B (%.1fx smaller)",
          st.peak_logit_bytes, st.full_logit_bytes,
          (double)st.full_logit_bytes / (double)st.peak_logit_bytes);
    if (HAVE_WRAP)
        printf("     device bytes allocated by llmx_dev_ce (gH + cb): peak %zu B, largest "
               "buffer %zu B (gWb = chunk*E*4 = %d B), %zu chunks, %zu launches\n",
               g_peak - ms.live, g_big, 64 * 256 * 4, st.chunks, st.launches);
    problem_free(&p);
    CK(kuMemFree(gHd));
    free(gWf);
}

int main(int argc, char **argv)
{
    CUdevice dev;
    CUcontext ctx;
    llmx_dev *d;

    if (argc > 1 && strcmp(argv[1], "-q") == 0)
        g_quiet = 1;
    /* the default handle runs the default schedule whatever the caller's
     * environment says (the tiled GEMMs are bit-identical in the sim, so
     * LLMX_DEV_TILED / LLM_X5090 are left as they are) */
    unsetenv("LLMX_DEV_KEEP");
    unsetenv("LLMX_DEV_STORE_Z");
    unsetenv("LLMX_DEV_STORE_Z_MB");
    unsetenv("LLMX_DEV_FUSED_P1");
    CK(kuInit(0));
    CK(kuDeviceGet(&dev, 0));
    CK(kuCtxCreate(&ctx, 0, dev));
    CK(kuStreamCreate(&g_st, 0));
    d = llmx_dev_open(ctx, g_st, NULL);
    if (!d) {
        printf("FAIL llmx_dev_open\n");
        return 1;
    }
    reseed(1);
    errors(d);
    reseed(2);
    inject_all(d);
    reseed(3);
    modes(d);
    reseed(4);
    worked_example(d);
    reseed(5);
    boundaries(d);
    reseed(6);
    teacher_is_student(d);
    reseed(7);
    tiny_tail(d);
    reseed(10);
    tail_ratio_near_one(d);
    reseed(11);
    tiled_mode(ctx, d);
    reseed(12);
    parts_mode(ctx, d);
    reseed(13);
    parts_inject(ctx);
    reseed(8);
    matrix(d);
    matrix_parts(ctx);
    reseed(9);
    measure(d);
    printf("worst device-vs-FP64 errors over all runs (tolerance loss %.0e, gradients %.0e):\n"
           "     ce: loss %.2e  gH %.2e  gW %.2e\n"
           "     kl: loss %.2e  gH %.2e  gW %.2e\n", TOL_LOSS, TOL_GRAD,
           w_ce_loss, w_ce_gh, w_ce_gw, w_kl_loss, w_kl_gh, w_kl_gw);
    printf("     (gradient columns: runs that met the max|ref| metric directly)\n"
           "     runs whose gradient missed the max|ref| metric but met %.0e against the\n"
           "     cancellation scale sum|G||W| / sum|G||H| (see cancel_scale): %d, worst %.2e\n"
           "     (their max|ref|-metric value, worst: %.2e)\n",
           TOL_GRAD, g_cancel_runs, g_cancel_worst, g_cancel_primary);
    printf("     runs accepted only through %g x the f32 resolution floor (see res_floor): %d,\n"
           "     worst error / floor %.2f, their max|ref|-metric value, worst: %.2e\n",
           RES_MULT, g_res_runs, g_res_worst * RES_MULT, g_res_primary);
    printf("     runs whose reference gradient is below the normal f32 range (max|ref| < "
           "FLT_MIN,\n     compared against FLT_MIN): %d\n", g_subnormal_runs);
    /*
     * Bounds on the counted fallbacks.  The data come from fixed seeds, so
     * the counts and worst values are deterministic for a given build; a
     * real accuracy regression shows up here as more fallback runs or larger
     * errors (e.g. always using the masked tail LSE in tail_lse_for_host:
     * 228 cancellation-scale and 155 resolution-floor runs).  Measured on the
     * CPU sim, gcc 13 and clang 18 at -O0, -O2, -O3 and -O3 -march=native
     * (with and without the --wrap accounting build):
     *   cancellation-scale runs   120 (114 gcc -O3 -march=native), worst
     *                             2.77e-05 (2.42e-05 clang -march=native),
     *                             their max|ref|-metric worst 7.05e-04;
     *   resolution-floor runs     39 (37 clang -march=native), worst error /
     *                             floor 0.32, max|ref|-metric worst 6.04e-03.
     * The limits below leave a modest margin above the largest measured value.
     */
    check(g_cancel_runs <= FB_CANCEL_RUNS_MAX && g_cancel_primary <= FB_CANCEL_PRIMARY_MAX,
          "fallback bound: cancellation-scale runs %d <= %d, their max|ref|-metric worst %.2e <= %.0e",
          g_cancel_runs, FB_CANCEL_RUNS_MAX, g_cancel_primary, FB_CANCEL_PRIMARY_MAX);
    check(g_res_runs <= FB_RES_RUNS_MAX && g_res_worst * RES_MULT <= FB_RES_RATIO_MAX &&
          g_res_primary <= FB_RES_PRIMARY_MAX,
          "fallback bound: resolution-floor runs %d <= %d, worst error / floor %.3f <= %.2f, "
          "max|ref|-metric worst %.2e <= %.0e", g_res_runs, FB_RES_RUNS_MAX, g_res_worst * RES_MULT,
          FB_RES_RATIO_MAX, g_res_primary, FB_RES_PRIMARY_MAX);
    llmx_dev_close(d);
    CK(kuStreamDestroy(g_st));
    CK(kuCtxDestroy(ctx));
    printf("dev: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
