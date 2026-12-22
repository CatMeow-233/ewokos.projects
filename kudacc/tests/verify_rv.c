/*
 * verify_rv.c - RISC-V RV64+RVV runtime loader and numerical verifier for
 * kudacc-rv (.rvk / .kfatbin) artifacts.
 *
 * Cross-compiled to RV64 and executed under qemu-riscv64 (VLEN=1024, Zvfh)
 * or directly on K3 Linux.  Loads the compiled PIC code blob into executable
 * memory, binds kuda_rv_rt_t math helpers, invokes real compiled CUDA kernels
 * across 1D/2D grids, and checks element-wise numerical parity against
 * independent reference implementations.
 *
 * SPDX-License-Identifier: MIT
 */
#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

#include "kfatbin.h"
#include "rvk_image.h"

static uint32_t read_vlenb(void)
{
#ifdef __riscv_vector
    unsigned long v = 0;
    __asm__ volatile("csrr %0, vlenb" : "=r"(v));
    return (uint32_t)v;
#else
    return 0;
#endif
}

static uint8_t *slurp(const char *path, size_t *out_n)
{
    FILE *f = fopen(path, "rb");
    long sz;
    uint8_t *buf;
    if (!f) { fprintf(stderr, "verify_rv: cannot open %s: %s\n", path, strerror(errno)); return NULL; }
    fseek(f, 0, SEEK_END);
    sz = ftell(f);
    rewind(f);
    if (sz <= 0) { fclose(f); return NULL; }
    buf = (uint8_t *)malloc((size_t)sz);
    if (!buf) { fclose(f); return NULL; }
    if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) { free(buf); fclose(f); return NULL; }
    fclose(f);
    *out_n = (size_t)sz;
    return buf;
}

typedef struct {
    uint8_t                  *exec_base;
    size_t                    exec_map_sz;
    uint32_t                  nkernels;
    struct rvk_kernel_record *recs;
    kuda_rv_rt_t              rt;
    uint32_t                  vlenb;
    uint8_t                  *smem;
} rv_mod;

static void init_rt(kuda_rv_rt_t *rt)
{
    memset(rt, 0, sizeof(*rt));
    rt->version     = KUDA_RV_RT_VERSION;
    rt->expf_fn     = expf;
    rt->exp2f_fn    = exp2f;
    rt->logf_fn     = logf;
    rt->log2f_fn    = log2f;
    rt->log10f_fn   = log10f;
    rt->sinf_fn     = sinf;
    rt->cosf_fn     = cosf;
    rt->tanf_fn     = tanf;
    rt->asinf_fn    = asinf;
    rt->acosf_fn    = acosf;
    rt->atanf_fn    = atanf;
    rt->atan2f_fn   = atan2f;
    rt->sinhf_fn    = sinhf;
    rt->coshf_fn    = coshf;
    rt->tanhf_fn    = tanhf;
    rt->powf_fn     = powf;
    rt->erff_fn     = erff;
    rt->cbrtf_fn    = cbrtf;
    rt->hypotf_fn   = hypotf;
    rt->floorf_fn   = floorf;
    rt->ceilf_fn    = ceilf;
    rt->roundf_fn   = roundf;
    rt->truncf_fn   = truncf;
    rt->rintf_fn    = rintf;
    rt->fmodf_fn    = fmodf;
    rt->copysignf_fn = copysignf;
    rt->hw_caps     = RVK_CAP_RVV10 | RVK_CAP_ZVFH;
}

static int rv_mod_load(rv_mod *m, const uint8_t *img, size_t sz)
{
    struct rvk_header h;
    size_t map_sz;
    memset(m, 0, sizeof(*m));
    if (kfatbin_probe(img, sz < 12 ? sz : 12)) {
        const uint8_t *payload = NULL;
        size_t psz = 0;
        int rc = kfatbin_select(img, sz, (int)KUDA_ARCH_RV64, &payload, &psz);
        if (rc != KFATBIN_OK) {
            fprintf(stderr, "verify_rv: kfatbin_select(arch=%u) failed: %d\n",
                    KUDA_ARCH_RV64, rc);
            return -1;
        }
        printf("  ok: kfatbin selected arch=%u RVK payload (%zu bytes)\n",
               KUDA_ARCH_RV64, psz);
        img = payload;
        sz = psz;
    }
    if (sz < sizeof(h)) { fprintf(stderr, "verify_rv: truncated RVK header\n"); return -1; }
    memcpy(&h, img, sizeof(h));
    if (h.magic != RVK_MAGIC || h.version != RVK_VERSION ||
        h.header_bytes != sizeof(h) || h.total_bytes > sz ||
        h.kernel_count == 0 || h.kernel_count > RVK_MAX_KERNELS ||
        h.code_offset < sizeof(h) + (size_t)h.kernel_count * sizeof(struct rvk_kernel_record) ||
        (uint64_t)h.code_offset + h.code_size > h.total_bytes) {
        fprintf(stderr, "verify_rv: malformed RVK image\n");
        return -1;
    }
    m->recs = (struct rvk_kernel_record *)malloc((size_t)h.kernel_count * sizeof(*m->recs));
    if (!m->recs) return -1;
    memcpy(m->recs, img + sizeof(h), (size_t)h.kernel_count * sizeof(*m->recs));
    m->nkernels = h.kernel_count;

    map_sz = ((size_t)h.code_size + 4095u) & ~(size_t)4095u;
    m->exec_base = (uint8_t *)mmap(NULL, map_sz, PROT_READ | PROT_WRITE,
                                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (m->exec_base == MAP_FAILED) {
        fprintf(stderr, "verify_rv: mmap failed: %s\n", strerror(errno));
        free(m->recs);
        return -1;
    }
    m->exec_map_sz = map_sz;
    memcpy(m->exec_base, img + h.code_offset, h.code_size);
    if (mprotect(m->exec_base, map_sz, PROT_READ | PROT_EXEC) != 0) {
        fprintf(stderr, "verify_rv: mprotect(RX) failed: %s\n", strerror(errno));
        munmap(m->exec_base, map_sz);
        free(m->recs);
        return -1;
    }
    __builtin___clear_cache((char *)m->exec_base, (char *)m->exec_base + h.code_size);
    init_rt(&m->rt);
    m->vlenb = read_vlenb();
    m->smem = (uint8_t *)aligned_alloc(64, 1024u * 1024u);
    if (!m->smem) {
        munmap(m->exec_base, map_sz);
        free(m->recs);
        return -1;
    }
    printf("  ok: loaded RVK (%u kernels, %u bytes PIC code, isa=0x%x, runtime vlenb=%u)\n",
           h.kernel_count, h.code_size, h.isa_flags, m->vlenb);
    return 0;
}

static void rv_mod_unload(rv_mod *m)
{
    if (m->exec_base) munmap(m->exec_base, m->exec_map_sz);
    free(m->smem);
    free(m->recs);
}

static const struct rvk_kernel_record *find_kernel(const rv_mod *m, const char *name)
{
    for (uint32_t i = 0; i < m->nkernels; i++)
        if (!strcmp(m->recs[i].name, name))
            return &m->recs[i];
    return NULL;
}

static int launch_kernel_smem(rv_mod *m, const char *name,
                              uint32_t gx, uint32_t gy, uint32_t gz,
                              uint32_t bx, uint32_t by, uint32_t bz,
                              uint32_t dyn_smem_bytes,
                              void *const *args, uint16_t nargs)
{
    const struct rvk_kernel_record *rec = find_kernel(m, name);
    __attribute__((aligned(16))) uint8_t pbuf[512];
    kuda_rv_dim_t dim;
    kuda_rv_block_fn fn;

    if (!rec) {
        fprintf(stderr, "  FAIL: kernel '%s' not found in RVK\n", name);
        return -1;
    }
    if (rec->nparams != nargs || rec->param_total > sizeof(pbuf)) {
        fprintf(stderr, "  FAIL: kernel '%s' param mismatch (got %u, expect %u)\n",
                name, nargs, rec->nparams);
        return -1;
    }
    memset(pbuf, 0, sizeof(pbuf));
    for (uint16_t i = 0; i < rec->nparams; i++)
        memcpy(pbuf + rec->params[i].offset, args[i], rec->params[i].size);

    dim.grid[0] = gx; dim.grid[1] = gy; dim.grid[2] = gz;
    dim.block[0] = bx; dim.block[1] = by; dim.block[2] = bz;
    dim.dyn_smem_bytes = dyn_smem_bytes;
    dim.vlenb = m->vlenb;

    fn = (kuda_rv_block_fn)(uintptr_t)(m->exec_base + rec->entry_offset);
    for (uint32_t z = 0; z < gz; z++)
        for (uint32_t y = 0; y < gy; y++)
            for (uint32_t x = 0; x < gx; x++)
                fn(pbuf, &dim, x, y, z, m->smem, &m->rt);
    return 0;
}

static int launch_kernel(rv_mod *m, const char *name,
                         uint32_t gx, uint32_t gy, uint32_t gz,
                         uint32_t bx, uint32_t by, uint32_t bz,
                         void *const *args, uint16_t nargs)
{
    return launch_kernel_smem(m, name, gx, gy, gz, bx, by, bz, 0, args, nargs);
}

static float max_err(const float *got, const float *ref, int n)
{
    float mx = 0.0f;
    for (int i = 0; i < n; i++) {
        float d = fabsf(got[i] - ref[i]);
        if (isnan(d) || d > mx) mx = d;
    }
    return mx;
}

static int check_vec_add(rv_mod *m, int n, int unalign)
{
    float *a = (float *)aligned_alloc(64, (size_t)(n + 4) * sizeof(float));
    float *b = (float *)aligned_alloc(64, (size_t)(n + 4) * sizeof(float));
    float *c = (float *)aligned_alloc(64, (size_t)(n + 4) * sizeof(float));
    float *ref = (float *)malloc((size_t)n * sizeof(float));
    float *ap = a + unalign, *bp = b + unalign, *cp = c + unalign;
    for (int i = 0; i < n; i++) {
        ap[i] = sinf((float)i * 0.13f);
        bp[i] = cosf((float)i * 0.07f);
        cp[i] = -999.0f;
        ref[i] = ap[i] + bp[i];
    }
    void *args[4] = { &ap, &bp, &cp, &n };
    int rc = launch_kernel(m, "vec_add", 4, 1, 1, 64, 1, 1, args, 4);
    float err = rc == 0 ? max_err(cp, ref, n) : 1e9f;
    printf("  %s: vec_add(n=%d, unalign=%d) max_err=%.3e\n",
           err < 1e-6f ? "ok" : "FAIL", n, unalign, err);
    free(a); free(b); free(c); free(ref);
    return err < 1e-6f ? 0 : -1;
}

static int check_elemwise(rv_mod *m)
{
    const int n = 523;
    float a[523], b[523], y[523], ref[523];
    float *ap = a, *bp = b, *yp = y;
    int nn = n;
    int fails = 0;
    for (int i = 0; i < n; i++) {
        a[i] = ((float)(i % 41) - 20.0f) * 0.15f;
        b[i] = ((float)(i % 29) - 14.0f) * 0.2f;
    }

    /* vec_mul */
    {
        for (int i = 0; i < n; i++) ref[i] = a[i] * b[i];
        void *args[4] = { &ap, &bp, &yp, &nn };
        launch_kernel(m, "vec_mul", 5, 1, 1, 128, 1, 1, args, 4);
        float e = max_err(y, ref, n);
        printf("  %s: vec_mul max_err=%.3e\n", e < 1e-6f ? "ok" : "FAIL", e);
        if (e >= 1e-6f) fails++;
    }
    /* scale_f32: in-place x[i] *= *scale */
    {
        float s = 0.375f, *sp = &s;
        memcpy(y, a, sizeof(a));
        for (int i = 0; i < n; i++) ref[i] = a[i] * s;
        void *args[3] = { &yp, &sp, &nn };
        launch_kernel(m, "scale_f32", 5, 1, 1, 128, 1, 1, args, 3);
        float e = max_err(y, ref, n);
        printf("  %s: scale_f32 max_err=%.3e\n", e < 1e-6f ? "ok" : "FAIL", e);
        if (e >= 1e-6f) fails++;
    }
    /* silu: in-place */
    {
        memcpy(y, a, sizeof(a));
        for (int i = 0; i < n; i++) ref[i] = a[i] / (1.0f + expf(-a[i]));
        void *args[2] = { &yp, &nn };
        launch_kernel(m, "silu", 5, 1, 1, 128, 1, 1, args, 2);
        float e = max_err(y, ref, n);
        printf("  %s: silu max_err=%.3e\n", e < 1e-5f ? "ok" : "FAIL", e);
        if (e >= 1e-5f) fails++;
    }
    /* silu_mul */
    {
        for (int i = 0; i < n; i++) ref[i] = (a[i] / (1.0f + expf(-a[i]))) * b[i];
        void *args[4] = { &ap, &bp, &yp, &nn };
        launch_kernel(m, "silu_mul", 5, 1, 1, 128, 1, 1, args, 4);
        float e = max_err(y, ref, n);
        printf("  %s: silu_mul max_err=%.3e\n", e < 1e-5f ? "ok" : "FAIL", e);
        if (e >= 1e-5f) fails++;
    }
    /* gelu: in-place */
    {
        const float k = 0.7978845608f;
        memcpy(y, a, sizeof(a));
        for (int i = 0; i < n; i++) {
            float x = a[i];
            ref[i] = 0.5f * x * (1.0f + tanhf(k * (x + 0.044715f * x * x * x)));
        }
        void *args[2] = { &yp, &nn };
        launch_kernel(m, "gelu", 5, 1, 1, 128, 1, 1, args, 2);
        float e = max_err(y, ref, n);
        printf("  %s: gelu max_err=%.3e\n", e < 1e-5f ? "ok" : "FAIL", e);
        if (e >= 1e-5f) fails++;
    }
    /* sigmoid_mul: y[i] = x[i] * sigmoid(g[i]) */
    {
        for (int i = 0; i < n; i++) ref[i] = a[i] / (1.0f + expf(-b[i]));
        void *args[4] = { &ap, &bp, &yp, &nn };
        launch_kernel(m, "sigmoid_mul", 5, 1, 1, 128, 1, 1, args, 4);
        float e = max_err(y, ref, n);
        printf("  %s: sigmoid_mul max_err=%.3e\n", e < 1e-5f ? "ok" : "FAIL", e);
        if (e >= 1e-5f) fails++;
    }
    return fails ? -1 : 0;
}

static int check_gemm_gemv(rv_mod *m)
{
    int M = 19, N = 23, K = 37;
    float A[19 * 37], B[37 * 23], bias[23], C[19 * 23], ref[19 * 23];
    const float *Ap = A, *Bp = B, *biasp = bias, *nullp = NULL;
    float *Cp = C;
    int fails = 0;
    for (int i = 0; i < M * K; i++) A[i] = sinf((float)i * 0.11f) * 0.5f;
    for (int i = 0; i < K * N; i++) B[i] = cosf((float)i * 0.09f) * 0.5f;
    for (int i = 0; i < N; i++) bias[i] = (float)i * 0.03f - 0.2f;

    /* With bias */
    for (int r = 0; r < M; r++) {
        for (int c = 0; c < N; c++) {
            float s = 0.0f;
            for (int k = 0; k < K; k++) s += A[r * K + k] * B[k * N + c];
            ref[r * N + c] = s + bias[c];
        }
    }
    {
        void *args[7] = { &Ap, &Bp, &biasp, &Cp, &M, &N, &K };
        launch_kernel(m, "gemm", (uint32_t)((M * N + 63) / 64), 1, 1, 64, 1, 1, args, 7);
        float e = max_err(C, ref, M * N);
        printf("  %s: gemm(19x23x37, bias) max_err=%.3e\n", e < 1e-5f ? "ok" : "FAIL", e);
        if (e >= 1e-5f) fails++;
    }
    /* With NULL bias (tests native 64-bit NULL pointer check) */
    for (int r = 0; r < M; r++)
        for (int c = 0; c < N; c++)
            ref[r * N + c] -= bias[c];
    {
        void *args[7] = { &Ap, &Bp, &nullp, &Cp, &M, &N, &K };
        launch_kernel(m, "gemm", (uint32_t)((M * N + 63) / 64), 1, 1, 64, 1, 1, args, 7);
        float e = max_err(C, ref, M * N);
        printf("  %s: gemm(19x23x37, NULL bias) max_err=%.3e\n", e < 1e-5f ? "ok" : "FAIL", e);
        if (e >= 1e-5f) fails++;
    }
    return fails ? -1 : 0;
}

static int check_rope(rv_mod *m)
{
    int rows = 8, cols = 64, heads = 4, pos0 = 7;
    float base = 10000.0f;
    float x[8 * 64], ref[8 * 64];
    float *xp = x;
    for (int i = 0; i < rows * cols; i++) {
        x[i] = sinf((float)i * 0.17f);
        ref[i] = x[i];
    }
    for (int r = 0; r < rows; r++) {
        int pos = pos0 + r / heads;
        float *xr = ref + r * cols;
        for (int i = 0; i < cols; i += 2) {
            float theta = (float)pos * powf(base, -(float)i / (float)cols);
            float c = cosf(theta), s = sinf(theta);
            float a = xr[i], b = xr[i + 1];
            xr[i] = a * c - b * s;
            xr[i + 1] = a * s + b * c;
        }
    }
    void *args[6] = { &xp, &rows, &cols, &heads, &pos0, &base };
    launch_kernel(m, "rope", (uint32_t)((rows * (cols / 2) + 63) / 64), 1, 1, 64, 1, 1, args, 6);
    float e = max_err(x, ref, rows * cols);
    printf("  %s: rope(rows=%d, cols=%d) max_err=%.3e\n", e < 1e-5f ? "ok" : "FAIL", rows, cols, e);
    return e < 1e-5f ? 0 : -1;
}

static int check_q4k_gemv(rv_mod *m)
{
    /* 4 rows, K=256 (1 super-block per row, 144 bytes each) */
    int N = 4, K = 256;
    uint8_t W[4 * 144];
    float x[256], y[4], ref[4];
    const uint8_t *Wp = W;
    const float *xp = x;
    float *yp = y;

    memset(W, 0, sizeof(W));
    for (int r = 0; r < N; r++) {
        uint8_t *blk = W + r * 144;
        /* d = 0.5 (fp16 0x3800), dmin = 0.25 (fp16 0x3400) */
        blk[0] = 0x00; blk[1] = 0x38;
        blk[2] = 0x00; blk[3] = 0x34;
        for (int i = 0; i < 12; i++) blk[4 + i] = (uint8_t)((r + i + 1) & 0x3F);
        for (int i = 0; i < 128; i++) blk[16 + i] = (uint8_t)((r * 37 + i * 13) & 0xFF);
    }
    for (int i = 0; i < K; i++) x[i] = sinf((float)i * 0.05f);

    /* Compute reference via q4k_row + dot, or direct */
    for (int r = 0; r < N; r++) {
        const uint8_t *blk = W + r * 144;
        float d = 0.5f, dmin = 0.25f;
        const uint8_t *sc = blk + 4, *qs = blk + 16;
        float acc = 0.0f;
        for (int j = 0; j < 8; j++) {
            uint8_t sv, mv;
            if (j < 4) { sv = sc[j] & 63; mv = sc[j + 4] & 63; }
            else {
                sv = (uint8_t)((sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4));
                mv = (uint8_t)((sc[j + 4] >> 4)  | ((sc[j]     >> 6) << 4));
            }
            float ds = d * (float)sv, mm = dmin * (float)mv;
            const uint8_t *q = qs + (j / 2) * 32;
            const float *xj = x + j * 32;
            for (int l = 0; l < 32; l++) {
                int v = (j & 1) ? (q[l] >> 4) : (q[l] & 0xF);
                acc += (ds * (float)v - mm) * xj[l];
            }
        }
        ref[r] = acc;
    }

    void *args[5] = { &Wp, &xp, &yp, &N, &K };
    launch_kernel(m, "q4k_gemv", 1, 1, 1, 32, 1, 1, args, 5);
    float e = max_err(y, ref, N);
    float max_ref = 1.0f;
    for (int i = 0; i < N; i++) if (fabsf(ref[i]) > max_ref) max_ref = fabsf(ref[i]);
    float rel = e / max_ref;
    printf("  %s: q4k_gemv(4x256, Zfh+helper) max_err=%.3e (rel=%.3e)\n",
           rel < 1e-5f ? "ok" : "FAIL", e, rel);
    return rel < 1e-5f ? 0 : -1;
}

static int check_iq4nl_gemv(rv_mod *m)
{
    static const int8_t lut[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10,
           1,   13,  25,  38,  53,  69,  89, 113
    };
    int N = 4, K = 32; /* 1 block_iq4_nl per row: 2B fp16 d + 16B qs = 18B */
    uint8_t W[4 * 18];
    float x[32], y[4], ref[4];
    const uint8_t *Wp = W;
    const float *xp = x;
    float *yp = y;
    const uint8_t *kvp = (const uint8_t *)lut;
    for (int r = 0; r < N; r++) {
        uint8_t *b = W + r * 18;
        b[0] = 0x00; b[1] = 0x38; /* d = 0.5 */
        for (int i = 0; i < 16; i++) b[2 + i] = (uint8_t)((r * 19 + i * 7) & 0xFF);
    }
    for (int i = 0; i < K; i++) x[i] = cosf((float)i * 0.21f);
    for (int r = 0; r < N; r++) {
        const uint8_t *b = W + r * 18;
        float s = 0.0f;
        for (int j = 0; j < 16; j++) {
            s += (float)lut[b[2 + j] & 0xF] * x[j];
            s += (float)lut[b[2 + j] >> 4]  * x[j + 16];
        }
        ref[r] = 0.5f * s;
    }
    void *args[6] = { &Wp, &xp, &yp, &N, &K, &kvp };
    launch_kernel(m, "iq4nl_gemv", 1, 1, 1, 32, 1, 1, args, 6);
    float e = max_err(y, ref, N);
    float max_ref = 1.0f;
    for (int i = 0; i < N; i++) if (fabsf(ref[i]) > max_ref) max_ref = fabsf(ref[i]);
    float rel = e / max_ref;
    printf("  %s: iq4nl_gemv(4x32, helper+LUT) max_err=%.3e (rel=%.3e)\n",
           rel < 1e-5f ? "ok" : "FAIL", e, rel);
    return rel < 1e-5f ? 0 : -1;
}

/* ---- M1 barrier / shared / warp-shuffle kernel checks -------------------- */

static int check_rmsnorm_suite(rv_mod *m)
{
    int rows = 4, cols = 256;
    float eps = 1e-5f;
    float *x = (float *)aligned_alloc(64, (size_t)rows * cols * 4);
    float *g = (float *)aligned_alloc(64, (size_t)cols * 4);
    float *b = (float *)aligned_alloc(64, (size_t)rows * cols * 4);
    float *s = (float *)aligned_alloc(64, (size_t)rows * cols * 4);
    float *y = (float *)aligned_alloc(64, (size_t)rows * cols * 4);
    float *ref = (float *)malloc((size_t)rows * cols * 4);
    int fails = 0;

    for (int i = 0; i < rows * cols; i++) {
        x[i] = sinf((float)i * 0.09f) * 1.3f;
        b[i] = cosf((float)i * 0.13f) * 0.7f;
    }
    for (int j = 0; j < cols; j++) g[j] = 0.8f + 0.4f * sinf((float)j * 0.11f);

    /* rmsnorm (block-per-row GPU path: gridDim.x == rows, blockDim.x == 128) */
    for (int r = 0; r < rows; r++) {
        float ss = 0.0f;
        for (int j = 0; j < cols; j++) ss += x[r * cols + j] * x[r * cols + j];
        float inv = 1.0f / sqrtf(ss / (float)cols + eps);
        for (int j = 0; j < cols; j++) ref[r * cols + j] = g[j] * x[r * cols + j] * inv;
    }
    {
        const float *xp = x, *gp = g;
        float *yp = y;
        void *args[6] = { &xp, &gp, &yp, &rows, &cols, &eps };
        launch_kernel(m, "rmsnorm", (uint32_t)rows, 1, 1, 128, 1, 1, args, 6);
        float e = max_err(y, ref, rows * cols);
        printf("  %s: rmsnorm(block-per-row 4x256, shfl+barrier) max_err=%.3e\n",
               e < 1e-5f ? "ok" : "FAIL", e);
        if (e >= 1e-5f) fails++;
    }

    /* add_rmsnorm_rows (4 blocks x 128 threads) */
    for (int r = 0; r < rows; r++) {
        float ss = 0.0f;
        for (int j = 0; j < cols; j++) {
            float w = x[r * cols + j] + b[r * cols + j];
            ss += w * w;
        }
        float inv = 1.0f / sqrtf(ss / (float)cols + eps);
        for (int j = 0; j < cols; j++)
            ref[r * cols + j] = g[j] * (x[r * cols + j] + b[r * cols + j]) * inv;
    }
    {
        const float *ap = x, *bp = b, *gp = g;
        float *sp = s, *yp = y;
        void *args[7] = { &ap, &bp, &sp, &gp, &yp, &cols, &eps };
        launch_kernel(m, "add_rmsnorm_rows", (uint32_t)rows, 1, 1, 128, 1, 1, args, 7);
        float e = max_err(y, ref, rows * cols);
        printf("  %s: add_rmsnorm_rows(4x256, shfl+barrier) max_err=%.3e\n",
               e < 1e-5f ? "ok" : "FAIL", e);
        if (e >= 1e-5f) fails++;
    }
    /* In-place s == a alias check for add_rmsnorm and add_rmsnorm_rows (used by Qwen3.5) */
    {
        float *xa = (float *)aligned_alloc(64, (size_t)rows * cols * 4);
        memcpy(xa, x, (size_t)rows * cols * 4);
        const float *ap = xa, *bp = b, *gp = g;
        float *sp = xa, *yp = y;
        void *args[7] = { &ap, &bp, &sp, &gp, &yp, &cols, &eps };
        launch_kernel(m, "add_rmsnorm", 1, 1, 1, 128, 1, 1, args, 7);
        float ey = max_err(y, ref, cols);
        float es = max_err(xa, s, cols);
        float e = ey > es ? ey : es;
        printf("  %s: add_rmsnorm(in-place s==a, 1x256) max_err=%.3e\n",
               e < 1e-5f ? "ok" : "FAIL", e);
        if (e >= 1e-5f) fails++;

        memcpy(xa, x, (size_t)rows * cols * 4);
        launch_kernel(m, "add_rmsnorm_rows", (uint32_t)rows, 1, 1, 128, 1, 1, args, 7);
        ey = max_err(y, ref, rows * cols);
        es = max_err(xa, s, rows * cols);
        e = ey > es ? ey : es;
        printf("  %s: add_rmsnorm_rows(in-place s==a, 4x256) max_err=%.3e\n",
               e < 1e-5f ? "ok" : "FAIL", e);
        if (e >= 1e-5f) fails++;
        free(xa);
    }

    /* layernorm (block-per-row, two ln_block_sum calls per kernel!) */
    {
        float *beta = (float *)aligned_alloc(64, (size_t)cols * 4);
        for (int j = 0; j < cols; j++) beta[j] = 0.1f * cosf((float)j * 0.05f);
        for (int r = 0; r < rows; r++) {
            float mean = 0.0f, var = 0.0f;
            for (int j = 0; j < cols; j++) mean += x[r * cols + j];
            mean /= (float)cols;
            for (int j = 0; j < cols; j++) {
                float d = x[r * cols + j] - mean;
                var += d * d;
            }
            var /= (float)cols;
            float inv = 1.0f / sqrtf(var + eps);
            for (int j = 0; j < cols; j++)
                ref[r * cols + j] = g[j] * (x[r * cols + j] - mean) * inv + beta[j];
        }
        const float *xp = x, *gp = g, *betap = beta;
        float *yp = y;
        void *args[7] = { &xp, &gp, &betap, &yp, &rows, &cols, &eps };
        launch_kernel(m, "layernorm", (uint32_t)rows, 1, 1, 128, 1, 1, args, 7);
        float e = max_err(y, ref, rows * cols);
        printf("  %s: layernorm(4x256, 2x block_sum) max_err=%.3e\n",
               e < 1e-5f ? "ok" : "FAIL", e);
        if (e >= 1e-5f) fails++;
        free(beta);
    }

    /* softmax (block-per-row, max + sum reductions + expf) */
    for (int r = 0; r < rows; r++) {
        float mx = x[r * cols];
        for (int j = 1; j < cols; j++) if (x[r * cols + j] > mx) mx = x[r * cols + j];
        float sum = 0.0f;
        for (int j = 0; j < cols; j++) { ref[r * cols + j] = expf(x[r * cols + j] - mx); sum += ref[r * cols + j]; }
        for (int j = 0; j < cols; j++) ref[r * cols + j] /= sum;
    }
    {
        const float *xp = x;
        float *yp = y;
        void *args[4] = { &xp, &yp, &rows, &cols };
        launch_kernel(m, "softmax", (uint32_t)rows, 1, 1, 128, 1, 1, args, 4);
        float e = max_err(y, ref, rows * cols);
        printf("  %s: softmax(4x256, max+sum shfl+barrier) max_err=%.3e\n",
               e < 1e-5f ? "ok" : "FAIL", e);
        if (e >= 1e-5f) fails++;
    }

    /* rms_add_scale_norm (10 params, 2 block reductions) */
    {
        float sc_val = 0.5f;
        float *y2 = (float *)aligned_alloc(64, (size_t)rows * cols * 4);
        float *ref2 = (float *)malloc((size_t)rows * cols * 4);
        for (int r = 0; r < rows; r++) {
            float ss = 0.0f;
            for (int j = 0; j < cols; j++) ss += x[r * cols + j] * x[r * cols + j];
            float inv = 1.0f / sqrtf(ss / (float)cols + eps);
            float ss2 = 0.0f;
            for (int j = 0; j < cols; j++) {
                float w = (b[r * cols + j] + g[j] * x[r * cols + j] * inv) * sc_val;
                ref[r * cols + j] = w;
                ss2 += w * w;
            }
            float inv2 = 1.0f / sqrtf(ss2 / (float)cols + eps);
            for (int j = 0; j < cols; j++)
                ref2[r * cols + j] = g[j] * ref[r * cols + j] * inv2;
        }
        const float *xp = x, *gp = g, *rp = b, *sp = &sc_val, *g2p = g;
        float *yp = y, *y2p = y2;
        void *args[10] = { &xp, &gp, &rp, &sp, &yp, &g2p, &y2p, &rows, &cols, &eps };
        launch_kernel(m, "rms_add_scale_norm", (uint32_t)rows, 1, 1, 128, 1, 1, args, 10);
        float e1 = max_err(y, ref, rows * cols);
        float e2 = max_err(y2, ref2, rows * cols);
        float e = e1 > e2 ? e1 : e2;
        printf("  %s: rms_add_scale_norm(4x256, 10-arg) max_err=%.3e\n",
               e < 1e-5f ? "ok" : "FAIL", e);
        if (e >= 1e-5f) fails++;
        free(y2); free(ref2);
    }

    free(x); free(g); free(b); free(s); free(y); free(ref);
    return fails ? -1 : 0;
}

static int check_gemv_warp(rv_mod *m)
{
    /* N=37 across 2 blocks x 4 warps = 8 warps -> unequal warp loop trip counts! */
    int N = 37, K = 128;
    float *W = (float *)aligned_alloc(64, (size_t)N * K * 4);
    float *x = (float *)aligned_alloc(64, (size_t)K * 4);
    float *bias = (float *)aligned_alloc(64, (size_t)N * 4);
    float *y = (float *)aligned_alloc(64, (size_t)N * 4);
    float *ref = (float *)malloc((size_t)N * 4);
    for (int i = 0; i < N * K; i++) W[i] = sinf((float)i * 0.07f) * 0.5f;
    for (int i = 0; i < K; i++) x[i] = cosf((float)i * 0.11f) * 0.5f;
    for (int i = 0; i < N; i++) {
        bias[i] = (float)i * 0.02f;
        float s = bias[i];
        for (int k = 0; k < K; k++) s += W[i * K + k] * x[k];
        ref[i] = s;
    }
    const float *Wp = W, *xp = x, *bp = bias;
    float *yp = y;
    void *args[6] = { &Wp, &xp, &bp, &yp, &N, &K };
    launch_kernel(m, "gemv", 2, 1, 1, 128, 1, 1, args, 6);
    float e = max_err(y, ref, N);
    printf("  %s: gemv(37x128, unequal-warp shfl) max_err=%.3e\n",
           e < 1e-5f ? "ok" : "FAIL", e);
    free(W); free(x); free(bias); free(y); free(ref);
    return e < 1e-5f ? 0 : -1;
}

static int check_argmax(rv_mod *m)
{
    /* 1024-thread tree reduction with __syncthreads() inside a loop */
    int n = 4103;
    float *x = (float *)aligned_alloc(64, (size_t)n * 4);
    int out = -1, expect = 2719;
    for (int i = 0; i < n; i++) x[i] = sinf((float)i * 0.03f);
    x[expect] = 9.5f;
    x[expect + 500] = 9.5f; /* tie: lowest index must win */
    const float *xp = x;
    int *outp = &out;
    void *args[3] = { &xp, &n, &outp };
    launch_kernel(m, "argmax_f32", 1, 1, 1, 1024, 1, 1, args, 3);
    int ok = (out == expect);
    printf("  %s: argmax_f32(n=%d, 1024-thr loop-barrier) got=%d expect=%d\n",
           ok ? "ok" : "FAIL", n, out, expect);
    free(x);
    return ok ? 0 : -1;
}

static int check_attention_suite(rv_mod *m)
{
    int heads = 8, kv_heads = 2, hd = 64, plen = 37, maxpos = 64;
    float scale = 1.0f / sqrtf((float)hd);
    float cap = 30.0f;
    float *q = (float *)aligned_alloc(64, (size_t)heads * hd * 4);
    float *K = (float *)aligned_alloc(64, (size_t)plen * heads * hd * 4);
    float *V = (float *)aligned_alloc(64, (size_t)plen * heads * hd * 4);
    float *out = (float *)aligned_alloc(64, (size_t)heads * hd * 4);
    float *ref = (float *)malloc((size_t)heads * hd * 4);
    int fails = 0;

    for (int i = 0; i < heads * hd; i++) q[i] = sinf((float)i * 0.13f) * 0.5f;
    for (int i = 0; i < plen * heads * hd; i++) {
        K[i] = cosf((float)i * 0.07f) * 0.4f;
        V[i] = sinf((float)i * 0.05f) * 0.4f;
    }

    /* 1. attention_decode (MHA: block-per-head, gridDim=8, blockDim=128) */
    for (int h = 0; h < heads; h++) {
        float sc[64], mx = -1e30f;
        for (int p = 0; p < plen; p++) {
            float s = 0.0f;
            for (int d = 0; d < hd; d++) s += K[(p * heads + h) * hd + d] * q[h * hd + d];
            sc[p] = s * scale;
            if (sc[p] > mx) mx = sc[p];
        }
        float sum = 0.0f;
        for (int p = 0; p < plen; p++) { sc[p] = expf(sc[p] - mx); sum += sc[p]; }
        for (int d = 0; d < hd; d++) {
            float acc = 0.0f;
            for (int p = 0; p < plen; p++) acc += (sc[p] / sum) * V[(p * heads + h) * hd + d];
            ref[h * hd + d] = acc;
        }
    }
    {
        const float *qp = q, *Kp = K, *Vp = V;
        float *op = out;
        void *args[9] = { &qp, &Kp, &Vp, &op, &heads, &hd, &plen, &maxpos, &scale };
        launch_kernel(m, "attention_decode", (uint32_t)heads, 1, 1, 128, 1, 1, args, 9);
        float e = max_err(out, ref, heads * hd);
        printf("  %s: attention_decode(8x64, plen=%d) max_err=%.3e\n",
               e < 1e-5f ? "ok" : "FAIL", plen, e);
        if (e >= 1e-5f) fails++;
    }

    /* 2. attention_decode_gqa (GQA: 8 query heads, 2 kv heads) */
    for (int h = 0; h < heads; h++) {
        int kvh = h * kv_heads / heads;
        float sc[64], mx = -1e30f;
        for (int p = 0; p < plen; p++) {
            float s = 0.0f;
            for (int d = 0; d < hd; d++) s += K[(p * kv_heads + kvh) * hd + d] * q[h * hd + d];
            sc[p] = s * scale;
            if (sc[p] > mx) mx = sc[p];
        }
        float sum = 0.0f;
        for (int p = 0; p < plen; p++) { sc[p] = expf(sc[p] - mx); sum += sc[p]; }
        for (int d = 0; d < hd; d++) {
            float acc = 0.0f;
            for (int p = 0; p < plen; p++) acc += (sc[p] / sum) * V[(p * kv_heads + kvh) * hd + d];
            ref[h * hd + d] = acc;
        }
    }
    {
        const float *qp = q, *Kp = K, *Vp = V;
        float *op = out;
        void *args[10] = { &qp, &Kp, &Vp, &op, &heads, &kv_heads, &hd, &plen, &maxpos, &scale };
        launch_kernel(m, "attention_decode_gqa", (uint32_t)heads, 1, 1, 128, 1, 1, args, 10);
        float e = max_err(out, ref, heads * hd);
        printf("  %s: attention_decode_gqa(8/2x64, plen=%d) max_err=%.3e\n",
               e < 1e-5f ? "ok" : "FAIL", plen, e);
        if (e >= 1e-5f) fails++;
    }

    /* 3. attention_decode_gqa3 (kv_heads blocks, template G=4 + lowered switch + shfl_xor) */
    {
        const float *qp = q, *Kp = K, *Vp = V;
        float *op = out;
        void *args[10] = { &qp, &Kp, &Vp, &op, &heads, &kv_heads, &hd, &plen, &maxpos, &scale };
        launch_kernel(m, "attention_decode_gqa3", (uint32_t)kv_heads, 1, 1, 128, 1, 1, args, 10);
        float e = max_err(out, ref, heads * hd);
        printf("  %s: attention_decode_gqa3(G=4, switch+shfl_xor) max_err=%.3e\n",
               e < 1e-5f ? "ok" : "FAIL", e);
        if (e >= 1e-5f) fails++;
    }

    /* 4. attention_decode_gqa_sc (with softcap = 30.0) */
    for (int h = 0; h < heads; h++) {
        int kvh = h * kv_heads / heads;
        float sc[64], mx = -1e30f;
        for (int p = 0; p < plen; p++) {
            float s = 0.0f;
            for (int d = 0; d < hd; d++) s += K[(p * kv_heads + kvh) * hd + d] * q[h * hd + d];
            sc[p] = cap * tanhf((s * scale) / cap);
            if (sc[p] > mx) mx = sc[p];
        }
        float sum = 0.0f;
        for (int p = 0; p < plen; p++) { sc[p] = expf(sc[p] - mx); sum += sc[p]; }
        for (int d = 0; d < hd; d++) {
            float acc = 0.0f;
            for (int p = 0; p < plen; p++) acc += (sc[p] / sum) * V[(p * kv_heads + kvh) * hd + d];
            ref[h * hd + d] = acc;
        }
    }
    {
        const float *qp = q, *Kp = K, *Vp = V;
        float *op = out;
        void *args[11] = { &qp, &Kp, &Vp, &op, &heads, &kv_heads, &hd, &plen, &maxpos, &scale, &cap };
        launch_kernel(m, "attention_decode_gqa_sc", (uint32_t)heads, 1, 1, 128, 1, 1, args, 11);
        float e = max_err(out, ref, heads * hd);
        printf("  %s: attention_decode_gqa_sc(cap=30) max_err=%.3e\n",
               e < 1e-5f ? "ok" : "FAIL", e);
        if (e >= 1e-5f) fails++;
    }

    /* 5. attention_decode M0 fallback path (gridDim.x=1, blockDim.x=16 != 128) */
    {
        float *K1 = (float *)aligned_alloc(64, (size_t)maxpos * heads * hd * sizeof(float));
        float *V1 = (float *)aligned_alloc(64, (size_t)maxpos * heads * hd * sizeof(float));
        for (int i = 0; i < maxpos * heads * hd; i++) {
            K1[i] = sinf((float)i * 0.03f) * 0.4f;
            V1[i] = cosf((float)i * 0.05f) * 0.5f;
        }
        for (int h = 0; h < heads; h++) {
            float sc[64], mx = -1e30f;
            for (int p = 0; p < plen; p++) {
                float s = 0.0f;
                for (int d = 0; d < hd; d++) s += K1[(p * heads + h) * hd + d] * q[h * hd + d];
                sc[p] = s * scale;
                if (sc[p] > mx) mx = sc[p];
            }
            float sum = 0.0f;
            for (int p = 0; p < plen; p++) { sc[p] = expf(sc[p] - mx); sum += sc[p]; }
            for (int d = 0; d < hd; d++) {
                float acc = 0.0f;
                for (int p = 0; p < plen; p++) acc += (sc[p] / sum) * V1[(p * heads + h) * hd + d];
                ref[h * hd + d] = acc;
            }
        }
        const float *qp = q, *Kp = K1, *Vp = V1;
        float *op = out;
        void *args[9] = { &qp, &Kp, &Vp, &op, &heads, &hd, &plen, &maxpos, &scale };
        launch_kernel(m, "attention_decode", 1, 1, 1, 16, 1, 1, args, 9);
        float e = max_err(out, ref, heads * hd);
        printf("  %s: attention_decode(fallback M0 tail, gx=1, bx=16) max_err=%.3e\n",
               e < 1e-5f ? "ok" : "FAIL", e);
        if (e >= 1e-5f) fails++;
        free(K1); free(V1);
    }

    /* 6. attention_decode_gqa_rows (flat M3 SPMD, T=3 causal rows) */
    {
        int T = 3;
        float *qr = (float *)aligned_alloc(64, (size_t)T * heads * hd * sizeof(float));
        float *or_ = (float *)aligned_alloc(64, (size_t)T * heads * hd * sizeof(float));
        float *refr = (float *)malloc((size_t)T * heads * hd * sizeof(float));
        for (int i = 0; i < T * heads * hd; i++) qr[i] = sinf((float)i * 0.07f + 0.3f) * 0.5f;
        for (int r = 0; r < T; r++) {
            int pr = plen + r;
            for (int h = 0; h < heads; h++) {
                int kvh = h * kv_heads / heads;
                float sc[64], mx = -1e30f;
                for (int p = 0; p < pr; p++) {
                    float s = 0.0f;
                    for (int d = 0; d < hd; d++)
                        s += K[(p * kv_heads + kvh) * hd + d] * qr[(r * heads + h) * hd + d];
                    sc[p] = s * scale;
                    if (sc[p] > mx) mx = sc[p];
                }
                float sum = 0.0f;
                for (int p = 0; p < pr; p++) { sc[p] = expf(sc[p] - mx); sum += sc[p]; }
                for (int d = 0; d < hd; d++) {
                    float acc = 0.0f;
                    for (int p = 0; p < pr; p++)
                        acc += (sc[p] / sum) * V[(p * kv_heads + kvh) * hd + d];
                    refr[(r * heads + h) * hd + d] = acc;
                }
            }
        }
        const float *qp = qr, *Kp = K, *Vp = V;
        float *op = or_;
        void *args[10] = { &qp, &Kp, &Vp, &op, &heads, &kv_heads, &hd, &plen, &maxpos, &scale };
        launch_kernel(m, "attention_decode_gqa_rows", (uint32_t)(T * heads), 1, 1, 128, 1, 1, args, 10);
        float e = max_err(or_, refr, T * heads * hd);
        printf("  %s: attention_decode_gqa_rows(T=3, SPMD) max_err=%.3e\n",
               e < 1e-5f ? "ok" : "FAIL", e);
        if (e >= 1e-5f) fails++;
        free(qr); free(or_); free(refr);
    }

    /* 7. attention_decode_gqa2 */
    {
        for (int h = 0; h < heads; h++) {
            int kvh = h * kv_heads / heads;
            float sc[64], mx = -1e30f;
            for (int p = 0; p < plen; p++) {
                float s = 0.0f;
                for (int d = 0; d < hd; d++) s += K[(p * kv_heads + kvh) * hd + d] * q[h * hd + d];
                sc[p] = s * scale;
                if (sc[p] > mx) mx = sc[p];
            }
            float sum = 0.0f;
            for (int p = 0; p < plen; p++) { sc[p] = expf(sc[p] - mx); sum += sc[p]; }
            for (int d = 0; d < hd; d++) {
                float acc = 0.0f;
                for (int p = 0; p < plen; p++) acc += (sc[p] / sum) * V[(p * kv_heads + kvh) * hd + d];
                ref[h * hd + d] = acc;
            }
        }
        const float *qp = q, *Kp = K, *Vp = V;
        float *op = out;
        void *args[10] = { &qp, &Kp, &Vp, &op, &heads, &kv_heads, &hd, &plen, &maxpos, &scale };
        launch_kernel(m, "attention_decode_gqa2", (uint32_t)heads, 1, 1, 128, 1, 1, args, 10);
        float e = max_err(out, ref, heads * hd);
        printf("  %s: attention_decode_gqa2(8/2x64, plen=37) max_err=%.3e\n",
               e < 1e-5f ? "ok" : "FAIL", e);
        if (e >= 1e-5f) fails++;
    }

    free(q); free(K); free(V); free(out); free(ref);
    return fails ? -1 : 0;
}

static int check_extra_ops(rv_mod *m)
{
    int fails = 0;
    /* 1. rope_neox (M4 vectorized) */
    {
        int rows = 8, cols = 64, heads = 4, pos0 = 5;
        float base = 10000.0f;
        float *x = (float *)aligned_alloc(64, (size_t)rows * cols * 4);
        float *ref = (float *)malloc((size_t)rows * cols * 4);
        for (int i = 0; i < rows * cols; i++) x[i] = ref[i] = sinf((float)i * 0.13f);
        int half = cols / 2;
        for (int r = 0; r < rows; r++) {
            int pos = pos0 + r / heads;
            for (int j = 0; j < half; j++) {
                float ang = (float)pos * powf(base, -(float)(2 * j) / (float)cols);
                float c = cosf(ang), s = sinf(ang);
                float x0 = ref[r * cols + j], x1 = ref[r * cols + j + half];
                ref[r * cols + j] = x0 * c - x1 * s;
                ref[r * cols + j + half] = x0 * s + x1 * c;
            }
        }
        float *xp = x;
        void *args[6] = { &xp, &rows, &cols, &heads, &pos0, &base };
        launch_kernel(m, "rope_neox", (uint32_t)((rows * half + 127) / 128), 1, 1, 128, 1, 1, args, 6);
        float e = max_err(x, ref, rows * cols);
        printf("  %s: rope_neox(8x64, M4 RVV) max_err=%.3e\n", e < 1e-5f ? "ok" : "FAIL", e);
        if (e >= 1e-5f) fails++;
        free(x); free(ref);
    }
    /* 2. rope_qk (M4 vectorized, both neox=0 and neox=1 with ff scale) */
    {
        int rq = 8, hq = 4, rk = 4, hk = 2, cols = 64, pos0 = 7, neox = 1;
        float base = 10000.0f;
        int half = cols / 2;
        float *xq = (float *)aligned_alloc(64, (size_t)rq * cols * 4);
        float *xk = (float *)aligned_alloc(64, (size_t)rk * cols * 4);
        float *ff = (float *)aligned_alloc(64, (size_t)half * 4);
        float *refq = (float *)malloc((size_t)rq * cols * 4);
        float *refk = (float *)malloc((size_t)rk * cols * 4);
        for (int i = 0; i < rq * cols; i++) xq[i] = refq[i] = sinf((float)i * 0.11f);
        for (int i = 0; i < rk * cols; i++) xk[i] = refk[i] = cosf((float)i * 0.09f);
        for (int j = 0; j < half; j++) ff[j] = 1.0f + 0.05f * (float)j;
        for (int r = 0; r < rq; r++) {
            int pos = pos0 + r / hq;
            for (int j = 0; j < half; j++) {
                float ang = (float)pos * powf(base, -(float)(2 * j) / (float)cols) / ff[j];
                float c = cosf(ang), s = sinf(ang);
                float a = refq[r * cols + j], b = refq[r * cols + j + half];
                refq[r * cols + j] = a * c - b * s;
                refq[r * cols + j + half] = a * s + b * c;
            }
        }
        for (int r = 0; r < rk; r++) {
            int pos = pos0 + r / hk;
            for (int j = 0; j < half; j++) {
                float ang = (float)pos * powf(base, -(float)(2 * j) / (float)cols) / ff[j];
                float c = cosf(ang), s = sinf(ang);
                float a = refk[r * cols + j], b = refk[r * cols + j + half];
                refk[r * cols + j] = a * c - b * s;
                refk[r * cols + j + half] = a * s + b * c;
            }
        }
        float *xqp = xq, *xkp = xk;
        const float *ffp = ff;
        void *args[11] = { &xqp, &rq, &hq, &xkp, &rk, &hk, &cols, &pos0, &base, &ffp, &neox };
        launch_kernel(m, "rope_qk", (uint32_t)(((rq + rk) * half + 127) / 128), 1, 1, 128, 1, 1, args, 11);
        float eq = max_err(xq, refq, rq * cols);
        float ek = max_err(xk, refk, rk * cols);
        float e = eq > ek ? eq : ek;
        printf("  %s: rope_qk(q=8,k=4,neox=1, M4 RVV) max_err=%.3e\n", e < 1e-5f ? "ok" : "FAIL", e);
        if (e >= 1e-5f) fails++;
        free(xq); free(xk); free(ff); free(refq); free(refk);
    }
    /* 3. add_rmsnorm (single-row float4 linearized!) */
    {
        int cols = 512;
        float eps = 1e-5f;
        float *a = (float *)aligned_alloc(64, (size_t)cols * 4);
        float *b = (float *)aligned_alloc(64, (size_t)cols * 4);
        float *s = (float *)aligned_alloc(64, (size_t)cols * 4);
        float *g = (float *)aligned_alloc(64, (size_t)cols * 4);
        float *y = (float *)aligned_alloc(64, (size_t)cols * 4);
        float *refs = (float *)malloc((size_t)cols * 4);
        float *refy = (float *)malloc((size_t)cols * 4);
        double ss = 0.0;
        for (int i = 0; i < cols; i++) {
            a[i] = sinf((float)i * 0.13f);
            b[i] = cosf((float)i * 0.07f);
            g[i] = 0.5f + 0.002f * (float)i;
            refs[i] = a[i] + b[i];
            ss += (double)refs[i] * (double)refs[i];
        }
        float inv = 1.0f / sqrtf((float)(ss / cols) + eps);
        for (int i = 0; i < cols; i++) refy[i] = refs[i] * inv * g[i];
        const float *ap = a, *bp = b, *gp = g;
        float *sp = s, *yp = y;
        void *args[7] = { &ap, &bp, &sp, &gp, &yp, &cols, &eps };
        launch_kernel(m, "add_rmsnorm", 1, 1, 1, 256, 1, 1, args, 7);
        float es = max_err(s, refs, cols);
        float ey = max_err(y, refy, cols);
        float e = es > ey ? es : ey;
        printf("  %s: add_rmsnorm(cols=512, f4-linear) max_err=%.3e\n", e < 1e-5f ? "ok" : "FAIL", e);
        if (e >= 1e-5f) fails++;
        free(a); free(b); free(s); free(g); free(y); free(refs); free(refy);
    }
    /* 4. softmax edge case: extreme logits (+/-80) + -INFINITY masked entries */
    {
        int rows = 2, cols = 128;
        float *x = (float *)aligned_alloc(64, (size_t)rows * cols * 4);
        float *y = (float *)aligned_alloc(64, (size_t)rows * cols * 4);
        float *ref = (float *)malloc((size_t)rows * cols * 4);
        for (int r = 0; r < rows; r++) {
            float mx = -INFINITY;
            for (int c = 0; c < cols; c++) {
                float v = (c > 96) ? -INFINITY : (r == 0 ? 80.0f - (float)c * 0.3f : -80.0f + (float)c * 0.25f);
                x[r * cols + c] = v;
                if (v > mx) mx = v;
            }
            float sum = 0.0f;
            for (int c = 0; c < cols; c++) {
                ref[r * cols + c] = expf(x[r * cols + c] - mx);
                sum += ref[r * cols + c];
            }
            for (int c = 0; c < cols; c++) ref[r * cols + c] /= sum;
        }
        const float *xp = x; float *yp = y;
        void *args[4] = { &xp, &yp, &rows, &cols };
        launch_kernel(m, "softmax", (uint32_t)rows, 1, 1, 128, 1, 1, args, 4);
        float e = max_err(y, ref, rows * cols);
        printf("  %s: softmax(extreme +/-80 + -INF mask) max_err=%.3e\n", e < 1e-5f ? "ok" : "FAIL", e);
        if (e >= 1e-5f) fails++;
        free(x); free(y); free(ref);
    }
    /* 5. Qwen3.5 gdn_step (T=3, Hk=2, Hv=4, S=32, with snap rollback buffer) */
    if (find_kernel(m, "gdn_step")) {
        int T = 3, Hk = 2, Hv = 4, S = 32;
        int C = (2 * Hk + Hv) * S;
        float eps = 1e-6f;
        float *qkv = (float *)aligned_alloc(64, (size_t)T * C * 4);
        float *alpha = (float *)aligned_alloc(64, (size_t)T * Hv * 4);
        float *beta = (float *)aligned_alloc(64, (size_t)T * Hv * 4);
        float *dt = (float *)aligned_alloc(64, (size_t)Hv * 4);
        float *a = (float *)aligned_alloc(64, (size_t)Hv * 4);
        float *st = (float *)aligned_alloc(64, (size_t)Hv * S * S * 4);
        float *st_ref = (float *)malloc((size_t)Hv * S * S * 4);
        float *out = (float *)aligned_alloc(64, (size_t)T * Hv * S * 4);
        float *out_ref = (float *)malloc((size_t)T * Hv * S * 4);
        float *snap = (float *)aligned_alloc(64, (size_t)(T - 1) * Hv * S * S * 4);
        float *snap_ref = (float *)malloc((size_t)(T - 1) * Hv * S * S * 4);
        for (int i = 0; i < T * C; i++) qkv[i] = sinf((float)i * 0.05f) * 0.5f;
        for (int i = 0; i < T * Hv; i++) { alpha[i] = -0.3f + 0.1f * (float)i; beta[i] = 0.2f * (float)(i - 4); }
        for (int i = 0; i < Hv; i++) { dt[i] = 0.1f * (float)(i + 1); a[i] = -0.2f - 0.05f * (float)i; }
        for (int i = 0; i < Hv * S * S; i++) st[i] = st_ref[i] = cosf((float)i * 0.03f) * 0.1f;
        float scale = 1.0f / sqrtf((float)S);
        for (int id = 0; id < Hv * S; id++) {
            int h = id / S, j = id % S, hk = h % Hk;
            float *col = st_ref + (size_t)id * S;
            for (int t = 0; t < T; t++) {
                const float *q = qkv + (size_t)t * C + hk * S;
                const float *k = q + Hk * S;
                float v = qkv[(size_t)t * C + 2 * Hk * S + h * S + j];
                float qq = 0.0f, kk = 0.0f;
                for (int i = 0; i < S; i++) { qq += q[i] * q[i]; kk += k[i] * k[i]; }
                float qn = 1.0f / sqrtf(qq + eps), kn = 1.0f / sqrtf(kk + eps);
                float x = alpha[t * Hv + h] + dt[h];
                float sp = x > 20.0f ? x : logf(1.0f + expf(x));
                float decay = expf(sp * a[h]);
                float b = 1.0f / (1.0f + expf(-beta[t * Hv + h]));
                float sk = 0.0f;
                for (int i = 0; i < S; i++) { col[i] *= decay; sk += col[i] * (k[i] * kn); }
                float d = (v - sk) * b, o = 0.0f;
                for (int i = 0; i < S; i++) { col[i] += (k[i] * kn) * d; o += col[i] * (q[i] * qn); }
                out_ref[(size_t)t * Hv * S + id] = o * scale;
                if (t + 1 < T)
                    for (int i = 0; i < S; i++) snap_ref[((size_t)t * Hv * S + id) * S + i] = col[i];
            }
        }
        const float *qp = qkv, *alp = alpha, *bep = beta, *dtp = dt, *ap = a;
        float *stp = st, *op = out, *snp = snap;
        void *args[13] = { &qp, &alp, &bep, &dtp, &ap, &stp, &op, &snp, &T, &Hk, &Hv, &S, &eps };
        launch_kernel(m, "gdn_step", 2, 1, 1, 64, 1, 1, args, 13);
        float eo = max_err(out, out_ref, T * Hv * S);
        float es = max_err(st, st_ref, Hv * S * S);
        float en = max_err(snap, snap_ref, (T - 1) * Hv * S * S);
        float e = fmaxf(eo, fmaxf(es, en));
        printf("  %s: gdn_step(T=3,2/4x32+snap, Qwen3.5) max_err=%.3e\n", e < 1e-5f ? "ok" : "FAIL", e);
        if (e >= 1e-5f) fails++;
        free(qkv); free(alpha); free(beta); free(dt); free(a);
        free(st); free(st_ref); free(out); free(out_ref); free(snap); free(snap_ref);
    }
    /* 6. Qwen3.5 ssm_conv_silu (T=3, C=64, K=4) */
    if (find_kernel(m, "ssm_conv_silu")) {
        int T = 3, C = 64, K = 4;
        float *x = (float *)aligned_alloc(64, (size_t)T * C * 4);
        float *st = (float *)aligned_alloc(64, (size_t)(K - 1) * C * 4);
        float *st_ref = (float *)malloc((size_t)(K - 1) * C * 4);
        float *w = (float *)aligned_alloc(64, (size_t)C * K * 4);
        float *y = (float *)aligned_alloc(64, (size_t)T * C * 4);
        float *y_ref = (float *)malloc((size_t)T * C * 4);
        float *snap = NULL;
        for (int i = 0; i < T * C; i++) x[i] = sinf((float)i * 0.11f);
        for (int i = 0; i < (K - 1) * C; i++) st[i] = st_ref[i] = cosf((float)i * 0.07f) * 0.3f;
        for (int i = 0; i < C * K; i++) w[i] = 0.25f * sinf((float)i * 0.19f);
        for (int c = 0; c < C; c++) {
            float win[16];
            int km = K - 1;
            for (int k = 0; k < km; k++) win[k] = st_ref[c * km + k];
            for (int t = 0; t < T; t++) win[km + t] = x[t * C + c];
            for (int t = 0; t < T; t++) {
                float acc = 0.0f;
                for (int k = 0; k < K; k++) acc += win[t + k] * w[c * K + k];
                y_ref[t * C + c] = acc / (1.0f + expf(-acc));
            }
            for (int k = 0; k < km; k++) st_ref[c * km + k] = win[T + k];
        }
        const float *xp = x, *wp = w; float *stp = st, *yp = y, *snp = snap;
        void *args[8] = { &xp, &stp, &wp, &yp, &snp, &T, &C, &K };
        launch_kernel(m, "ssm_conv_silu", 1, 1, 1, 128, 1, 1, args, 8);
        float e = fmaxf(max_err(y, y_ref, T * C), max_err(st, st_ref, (K - 1) * C));
        printf("  %s: ssm_conv_silu(T=3,C=64,K=4, Qwen3.5) max_err=%.3e\n", e < 1e-5f ? "ok" : "FAIL", e);
        if (e >= 1e-5f) fails++;
        free(x); free(st); free(st_ref); free(w); free(y); free(y_ref);
    }
    /* 7. Qwen3.5 rope_neox_part + attention_decode_gqa(hd=256) */
    if (find_kernel(m, "rope_neox_part")) {
        int rows = 4, cols = 256, heads = 2, pos0 = 7, n_rot = 64;
        float base = 10000000.0f;
        float *x = (float *)aligned_alloc(64, (size_t)rows * cols * 4);
        float *ref = (float *)malloc((size_t)rows * cols * 4);
        for (int i = 0; i < rows * cols; i++) x[i] = ref[i] = sinf((float)i * 0.03f);
        int half = n_rot / 2;
        for (int r = 0; r < rows; r++) {
            float pos = (float)(pos0 + r / heads);
            float *p = ref + (size_t)r * cols;
            for (int j = 0; j < half; j++) {
                float ang = pos * powf(base, -2.0f * (float)j / (float)n_rot);
                float cs = cosf(ang), sn = sinf(ang);
                float a = p[j], b = p[j + half];
                p[j] = a * cs - b * sn;
                p[j + half] = a * sn + b * cs;
            }
        }
        float *xp = x;
        void *args[7] = { &xp, &rows, &cols, &heads, &pos0, &base, &n_rot };
        launch_kernel(m, "rope_neox_part", 2, 1, 1, 64, 1, 1, args, 7);
        float e = max_err(x, ref, rows * cols);
        printf("  %s: rope_neox_part(hd=256,n_rot=64, Qwen3.5) max_err=%.3e\n", e < 1e-5f ? "ok" : "FAIL", e);
        if (e >= 1e-5f) fails++;
        free(x); free(ref);
    }
    if (find_kernel(m, "attention_decode_gqa")) {
        int heads = 4, kv_heads = 2, hd = 256, plen = 19, maxpos = 32;
        float scale = 1.0f / sqrtf((float)hd);
        float *q = (float *)aligned_alloc(64, (size_t)heads * hd * 4);
        float *K = (float *)aligned_alloc(64, (size_t)maxpos * kv_heads * hd * 4);
        float *V = (float *)aligned_alloc(64, (size_t)maxpos * kv_heads * hd * 4);
        float *out = (float *)aligned_alloc(64, (size_t)heads * hd * 4);
        float *ref = (float *)malloc((size_t)heads * hd * 4);
        for (int i = 0; i < heads * hd; i++) q[i] = sinf((float)i * 0.05f) * 0.4f;
        for (int i = 0; i < maxpos * kv_heads * hd; i++) {
            K[i] = cosf((float)i * 0.03f) * 0.3f;
            V[i] = sinf((float)i * 0.07f) * 0.5f;
        }
        for (int h = 0; h < heads; h++) {
            int kvh = h * kv_heads / heads;
            float sc[32], mx = -1e30f;
            for (int p = 0; p < plen; p++) {
                float s = 0.0f;
                for (int d = 0; d < hd; d++) s += q[h * hd + d] * K[(p * kv_heads + kvh) * hd + d];
                sc[p] = s * scale;
                if (sc[p] > mx) mx = sc[p];
            }
            float sum = 0.0f;
            for (int p = 0; p < plen; p++) { sc[p] = expf(sc[p] - mx); sum += sc[p]; }
            for (int d = 0; d < hd; d++) {
                float acc = 0.0f;
                for (int p = 0; p < plen; p++) acc += (sc[p] / sum) * V[(p * kv_heads + kvh) * hd + d];
                ref[h * hd + d] = acc;
            }
        }
        const float *qp = q, *Kp = K, *Vp = V; float *op = out;
        void *args[10] = { &qp, &Kp, &Vp, &op, &heads, &kv_heads, &hd, &plen, &maxpos, &scale };
        launch_kernel(m, "attention_decode_gqa", (uint32_t)heads, 1, 1, 128, 1, 1, args, 10);
        float e = max_err(out, ref, heads * hd);
        printf("  %s: attention_decode_gqa(4/2x256, Qwen3.5 hd=256) max_err=%.3e\n", e < 1e-5f ? "ok" : "FAIL", e);
        if (e >= 1e-5f) fails++;
        free(q); free(K); free(V); free(out); free(ref);
    }
    return fails ? -1 : 0;
}

static uint16_t f32_to_f16(float f)
{
    _Float16 h = (_Float16)f;
    uint16_t u;
    memcpy(&u, &h, 2);
    return u;
}

static float f16_to_f32(uint16_t u)
{
    _Float16 h;
    memcpy(&h, &u, 2);
    return (float)h;
}

static int check_custom_suite(rv_mod *m)
{
    int fails = 0;
    /* 1. custom_axpby_silu */
    {
        int n = 1031;
        float a = 0.7f, b = -0.35f;
        float *x = (float *)aligned_alloc(64, (size_t)((n + 15) & ~15) * 4);
        float *y = (float *)aligned_alloc(64, (size_t)((n + 15) & ~15) * 4);
        float *out = (float *)aligned_alloc(64, (size_t)((n + 15) & ~15) * 4);
        float *ref = (float *)malloc((size_t)n * 4);
        for (int i = 0; i < n; i++) {
            x[i] = sinf((float)i * 0.17f) * 2.0f;
            y[i] = cosf((float)i * 0.11f) * 1.5f;
            float v = a * x[i] + b * y[i];
            ref[i] = v / (1.0f + expf(-v));
        }
        const float *xp = x, *yp = y;
        float *op = out;
        void *args[6] = { &xp, &yp, &op, &a, &b, &n };
        launch_kernel(m, "custom_axpby_silu", (uint32_t)((n + 127) / 128), 1, 1, 128, 1, 1, args, 6);
        float e = max_err(out, ref, n);
        printf("  %s: custom_axpby_silu(n=%d, RVV expf) max_err=%.3e\n", e < 1e-5f ? "ok" : "FAIL", n, e);
        if (e >= 1e-5f) fails++;
        free(x); free(y); free(out); free(ref);
    }
    /* 2. custom_block_dot (M1 shared + shfl_down RVV vfredusum + syncthreads) */
    {
        int n = 4099;
        uint32_t nblk = 8;
        float *a = (float *)aligned_alloc(64, (size_t)((n + 15) & ~15) * 4);
        float *b = (float *)aligned_alloc(64, (size_t)((n + 15) & ~15) * 4);
        float partial[8] = {0};
        double ref = 0.0;
        for (int i = 0; i < n; i++) {
            a[i] = sinf((float)i * 0.09f) * 0.5f;
            b[i] = cosf((float)i * 0.05f) * 0.5f;
            ref += (double)a[i] * (double)b[i];
        }
        const float *ap = a, *bp = b;
        float *pp = partial;
        void *args[4] = { &ap, &bp, &pp, &n };
        launch_kernel(m, "custom_block_dot", nblk, 1, 1, 256, 1, 1, args, 4);
        double got = 0.0;
        for (uint32_t k = 0; k < nblk; k++) got += partial[k];
        float e = fabsf((float)(got - ref));
        printf("  %s: custom_block_dot(n=%d, 8x256, RVV vfredusum) err=%.3e\n", e < 1e-4f ? "ok" : "FAIL", n, e);
        if (e >= 1e-4f) fails++;
        free(a); free(b);
    }
    /* 3. custom_hist_u32 (RV64A atomicAdd) */
    {
        int n = 2048, bins = 32;
        int *idx = (int *)malloc((size_t)n * sizeof(int));
        uint32_t hist[32] = {0}, ref[32] = {0};
        for (int i = 0; i < n; i++) {
            idx[i] = (i * 7 + 3) % bins;
            ref[idx[i]]++;
        }
        const int *ip = idx;
        uint32_t *hp = hist;
        void *args[4] = { &ip, &hp, &n, &bins };
        launch_kernel(m, "custom_hist_u32", 16, 1, 1, 128, 1, 1, args, 4);
        int bad = 0;
        for (int b = 0; b < bins; b++) if (hist[b] != ref[b]) bad++;
        printf("  %s: custom_hist_u32(n=%d, bins=%d, atomicAdd) bad=%d\n", bad == 0 ? "ok" : "FAIL", n, bins, bad);
        if (bad) fails++;
        free(idx);
    }
    /* 4. custom_fp16_scale (Zfh/Zvfh) */
    {
        int n = 512;
        float s = 1.5f;
        uint16_t *in = (uint16_t *)malloc((size_t)n * 2);
        uint16_t *out = (uint16_t *)malloc((size_t)n * 2);
        float *got = (float *)malloc((size_t)n * 4);
        float *ref = (float *)malloc((size_t)n * 4);
        for (int i = 0; i < n; i++) {
            float v = ((float)(i % 65) - 32.0f) * 0.125f;
            in[i] = f32_to_f16(v);
            ref[i] = f16_to_f32(f32_to_f16(f16_to_f32(in[i]) * s + 0.25f));
        }
        const uint16_t *ip = in;
        uint16_t *op = out;
        void *args[4] = { &ip, &op, &s, &n };
        launch_kernel(m, "custom_fp16_scale", 4, 1, 1, 128, 1, 1, args, 4);
        for (int i = 0; i < n; i++) got[i] = f16_to_f32(out[i]);
        float e = max_err(got, ref, n);
        printf("  %s: custom_fp16_scale(n=%d, Zfh/Zvfh) max_err=%.3e\n", e < 1e-4f ? "ok" : "FAIL", n, e);
        if (e >= 1e-4f) fails++;
        free(in); free(out); free(got); free(ref);
    }
    /* 5. custom_dyn_smem_rev (kernel-scope extern __shared__ + warpSize) */
    {
        int n = 300, bdim = 128;
        float *in = (float *)aligned_alloc(64, (size_t)512 * 4);
        float *out = (float *)aligned_alloc(64, (size_t)512 * 4);
        float *ref = (float *)malloc((size_t)n * 4);
        for (int i = 0; i < n; i++) in[i] = (float)i * 0.5f - 10.0f;
        for (int base = 0; base < n; base += bdim) {
            int len = n - base; if (len > bdim) len = bdim;
            for (int t = 0; t < len; t++) ref[base + t] = in[base + len - 1 - t] + 32.0f;
        }
        const float *ip = in; float *op = out;
        void *args[3] = { &ip, &op, &n };
        launch_kernel_smem(m, "custom_dyn_smem_rev", (uint32_t)((n + bdim - 1) / bdim), 1, 1,
                           (uint32_t)bdim, 1, 1, (uint32_t)bdim * 4u, args, 3);
        float e = max_err(out, ref, n);
        printf("  %s: custom_dyn_smem_rev(extern __shared__, n=%d) max_err=%.3e\n", e < 1e-6f ? "ok" : "FAIL", n, e);
        if (e >= 1e-6f) fails++;
        free(in); free(out); free(ref);
    }
    /* 6. custom_file_dyn_smem (file-scope extern __shared__ + non-mul-32 blockDim=50) */
    {
        int n = 137, bdim = 50;
        int *in = (int *)malloc((size_t)n * 4);
        int *out = (int *)malloc((size_t)n * 4);
        int *ref = (int *)malloc((size_t)n * 4);
        for (int i = 0; i < n; i++) in[i] = i * 5 - 100;
        for (int base = 0; base < n; base += bdim) {
            int len = n - base; if (len > bdim) len = bdim;
            for (int t = 0; t < len; t++) ref[base + t] = in[base + (t + 1) % len] * 3 + 32;
        }
        const int *ip = in; int *op = out;
        void *args[3] = { &ip, &op, &n };
        launch_kernel_smem(m, "custom_file_dyn_smem", (uint32_t)((n + bdim - 1) / bdim), 1, 1,
                           (uint32_t)bdim, 1, 1, (uint32_t)bdim * 4u, args, 3);
        int bad = 0;
        for (int i = 0; i < n; i++) if (out[i] != ref[i]) bad++;
        printf("  %s: custom_file_dyn_smem(file-scope extern __shared__, bx=50) bad=%d\n", bad == 0 ? "ok" : "FAIL", bad);
        if (bad) fails++;
        free(in); free(out); free(ref);
    }
    /* 7. custom_tiled_transpose_2d (2D __shared__ tile[16][17], 2D blocks 16x16) */
    {
        int rows = 37, cols = 53;
        float *in = (float *)aligned_alloc(64, (size_t)((rows * cols + 15) & ~15) * 4);
        float *out = (float *)aligned_alloc(64, (size_t)((rows * cols + 15) & ~15) * 4);
        float *ref = (float *)malloc((size_t)rows * cols * 4);
        for (int r = 0; r < rows; r++)
            for (int c = 0; c < cols; c++) {
                in[r * cols + c] = (float)(r * 100 + c) * 0.25f;
                ref[c * rows + r] = in[r * cols + c];
            }
        const float *ip = in; float *op = out;
        void *args[4] = { &ip, &op, &rows, &cols };
        launch_kernel(m, "custom_tiled_transpose_2d",
                      (uint32_t)((cols + 15) / 16), (uint32_t)((rows + 15) / 16), 1,
                      16, 16, 1, args, 4);
        float e = max_err(out, ref, rows * cols);
        printf("  %s: custom_tiled_transpose_2d(37x53, 16x16 2D shared) max_err=%.3e\n", e < 1e-6f ? "ok" : "FAIL", e);
        if (e >= 1e-6f) fails++;
        free(in); free(out); free(ref);
    }
    /* 8. custom_tiled_gemm_2d (2D __shared__ As[16][16], Bs[16][16] + uniform barrier loop) */
    {
        int M = 25, N = 37, K = 29;
        float *A = (float *)aligned_alloc(64, (size_t)((M * K + 15) & ~15) * 4);
        float *B = (float *)aligned_alloc(64, (size_t)((K * N + 15) & ~15) * 4);
        float *C = (float *)aligned_alloc(64, (size_t)((M * N + 15) & ~15) * 4);
        float *ref = (float *)malloc((size_t)M * N * 4);
        for (int i = 0; i < M * K; i++) A[i] = sinf((float)i * 0.17f) * 0.5f;
        for (int i = 0; i < K * N; i++) B[i] = cosf((float)i * 0.13f) * 0.5f;
        for (int r = 0; r < M; r++)
            for (int c = 0; c < N; c++) {
                float acc = 0.0f;
                for (int k = 0; k < K; k++) acc += A[r * K + k] * B[k * N + c];
                ref[r * N + c] = acc;
            }
        const float *Ap = A, *Bp = B; float *Cp = C;
        void *args[6] = { &Ap, &Bp, &Cp, &M, &N, &K };
        launch_kernel(m, "custom_tiled_gemm_2d",
                      (uint32_t)((N + 15) / 16), (uint32_t)((M + 15) / 16), 1,
                      16, 16, 1, args, 6);
        float e = max_err(C, ref, M * N);
        printf("  %s: custom_tiled_gemm_2d(25x37x29, 2D shared+loop barrier) max_err=%.3e\n", e < 1e-5f ? "ok" : "FAIL", e);
        if (e >= 1e-5f) fails++;
        free(A); free(B); free(C); free(ref);
    }
    /* 9. custom_warp_vote: test bx=17 (<32), bx=50 (non-mul-32), bx=64 (full warps) */
    {
        const int bdims[3] = { 17, 50, 64 };
        for (int tc = 0; tc < 3; tc++) {
            int bdim = bdims[tc], n = bdim;
            int in[64], out_any[64], out_all[64], out_up[64];
            uint32_t out_bal[64], out_am[64];
            for (int i = 0; i < n; i++) {
                /* Warp 0: mixed signs; Warp 1 (if any): all positive */
                in[i] = (i < 32) ? ((i % 3 == 0) ? (i + 1) : -(i + 1)) : (i + 1);
            }
            const int *ip = in;
            uint32_t *bp = out_bal, *amp = out_am;
            int *anp = out_any, *alp = out_all, *upp = out_up;
            void *args[7] = { &ip, &bp, &anp, &alp, &amp, &upp, &n };
            launch_kernel(m, "custom_warp_vote", 1, 1, 1, (uint32_t)bdim, 1, 1, args, 7);
            int bad = 0;
            for (int i = 0; i < n; i++) {
                int wb = i & ~31;
                int wl = (wb + 32 <= bdim) ? 32 : (bdim - wb);
                uint32_t exp_am = (wl == 32) ? 0xffffffffu : ((1u << wl) - 1u);
                uint32_t exp_bal = 0u;
                for (int l = 0; l < wl; l++)
                    if (in[wb + l] > 0) exp_bal |= (1u << l);
                int exp_any = (exp_bal != 0u) ? 1 : 0;
                int exp_all = (exp_bal == exp_am) ? 1 : 0;
                int lane = i & 31;
                int exp_up = (lane >= 1) ? in[i - 1] : in[i];
                if (out_am[i] != exp_am || out_bal[i] != exp_bal ||
                    out_any[i] != exp_any || out_all[i] != exp_all ||
                    out_up[i] != exp_up) bad++;
            }
            printf("  %s: custom_warp_vote(bx=%d, ballot/any/all/activemask/shfl_up) bad=%d\n",
                   bad == 0 ? "ok" : "FAIL", bdim, bad);
            if (bad) fails++;
        }
    }
    /* 10. custom_atomics_all (full RV64A atomic family) */
    {
        int n = 100;
        int *vals = (int *)malloc((size_t)n * 4);
        int out_i32[5] = { 0, 10000, 999999, -999999, 0 };
        uint32_t out_u32[7] = { 0, 999999u, 0u, 0xffffffffu, 0u, 0u, 0u };
        uint64_t out_u64[2] = { 0, 0 };
        float out_f32[2] = { 0.0f, 0.0f };
        double out_f64[1] = { 0.0 };
        int ref_sum = 0, ref_min = 999999, ref_max = -999999;
        uint32_t ref_usum = 0, ref_umin = 999999u, ref_umax = 0, ref_uand = 0xffffffffu, ref_uor = 0, ref_uxor = 0;
        uint64_t ref_u64 = 0;
        for (int i = 0; i < n; i++) {
            int v = (i * 17) % 97 - 48;
            uint32_t u = (uint32_t)(i + 1);
            vals[i] = v;
            ref_sum += v;
            if (v < ref_min) ref_min = v;
            if (v > ref_max) ref_max = v;
            ref_usum += u;
            if (u < ref_umin) ref_umin = u;
            if (u > ref_umax) ref_umax = u;
            ref_uand &= ~(1u << (i & 15));
            ref_uor  |= (1u << (i & 31));
            ref_uxor ^= u;
            ref_u64  += (uint64_t)u;
        }
        const int *vp = vals;
        int *oi = out_i32; uint32_t *ou = out_u32; uint64_t *o64 = out_u64;
        float *of32 = out_f32; double *of64 = out_f64;
        void *args[7] = { &vp, &oi, &ou, &o64, &of32, &of64, &n };
        launch_kernel(m, "custom_atomics_all", 4, 1, 1, 32, 1, 1, args, 7);
        int bad = 0;
        if (out_i32[0] != ref_sum) bad++;
        if (out_i32[1] != 10000 - ref_sum) bad++;
        if (out_i32[2] != ref_min) bad++;
        if (out_i32[3] != ref_max) bad++;
        if (out_i32[4] != ref_sum) bad++;
        if (out_u32[0] != ref_usum) bad++;
        if (out_u32[1] != ref_umin) bad++;
        if (out_u32[2] != ref_umax) bad++;
        if (out_u32[3] != ref_uand) bad++;
        if (out_u32[4] != ref_uor) bad++;
        if (out_u32[5] != ref_uxor) bad++;
        if (out_u32[6] != 0xCAFEBABEu) bad++;
        if (out_u64[0] != ref_u64 || out_u64[1] != ref_u64) bad++;
        if (fabsf(out_f32[0] - (float)ref_sum * 0.25f) > 1e-4f) bad++;
        if (out_f32[1] != 42.5f) bad++;
        if (fabs(out_f64[0] - (double)ref_sum * 0.125) > 1e-9) bad++;
        printf("  %s: custom_atomics_all(17 RV64A atomic checks) bad=%d\n", bad == 0 ? "ok" : "FAIL", bad);
        if (bad) fails++;
        free(vals);
    }
    /* 11. custom_bits_and_half2 (bitcasts, brev/ffs/popc/clz, half2 ops) */
    {
        int n = 64;
        float *fa = (float *)aligned_alloc(64, (size_t)(2 * n) * 4);
        float *fb = (float *)aligned_alloc(64, (size_t)(2 * n) * 4);
        uint32_t *uin = (uint32_t *)aligned_alloc(64, (size_t)n * 4);
        uint64_t *ullin = (uint64_t *)aligned_alloc(64, (size_t)n * 8);
        float *out_h2 = (float *)aligned_alloc(64, (size_t)(2 * n) * 4);
        uint32_t *out_bits = (uint32_t *)aligned_alloc(64, (size_t)(4 * n) * 4);
        float *ref_h2 = (float *)malloc((size_t)(2 * n) * 4);
        for (int i = 0; i < 2 * n; i++) {
            fa[i] = ((float)((i % 17) - 8)) * 0.25f;
            fb[i] = ((float)((i % 13) - 6)) * 0.25f;
        }
        for (int i = 0; i < n; i++) {
            uin[i] = (i == 0) ? 0u : (0x80000001u ^ ((uint32_t)i * 0x01030507u));
            ullin[i] = (i == 0) ? 0ULL : (((uint64_t)i << 37) | (uint64_t)(i * 19 + 3));
            /* Reference half2 math */
            _Float16 ha0 = (_Float16)fa[2 * i], ha1 = (_Float16)fa[2 * i + 1];
            _Float16 hb0 = (_Float16)fb[2 * i], hb1 = (_Float16)fb[2 * i + 1];
            _Float16 d0 = ha0 - hb0, d1 = ha1 - hb1;
            _Float16 p0 = ha0 * hb0, p1 = ha1 * hb1;
            _Float16 r0 = ha0 * hb0 + (d0 + (-p0));
            _Float16 r1 = ha1 * hb1 + (d1 + (-p1));
            _Float16 hs = ha0 + hb1;
            ref_h2[2 * i]     = (float)r0 + (float)hs;
            ref_h2[2 * i + 1] = (float)r1 + (float)r1 * 0.5f;
        }
        const float *fap = fa, *fbp = fb;
        const uint32_t *up = uin; const uint64_t *ullp = ullin;
        float *oh2 = out_h2; uint32_t *ob = out_bits;
        void *args[7] = { &fap, &fbp, &up, &ullp, &oh2, &ob, &n };
        launch_kernel(m, "custom_bits_and_half2", 2, 1, 1, 32, 1, 1, args, 7);
        float eh2 = max_err(out_h2, ref_h2, 2 * n);
        int bad_bits = 0;
        for (int i = 0; i < n; i++) {
            uint32_t u = uin[i], br = 0;
            uint64_t ull = ullin[i];
            for (int b = 0; b < 32; b++) if (u & (1u << b)) br |= (1u << (31 - b));
            int ff = __builtin_ffs((int)u);
            int pc = __builtin_popcount(u) + __builtin_popcountll(ull);
            int cz = (u ? __builtin_clz(u) : 32) + (ull ? __builtin_clzll(ull) : 64);
            uint32_t fbits; memcpy(&fbits, &fa[2 * i], 4);
            if (out_bits[4 * i + 0] != br) bad_bits++;
            if (out_bits[4 * i + 1] != (uint32_t)(ff * 1000 + pc * 100 + cz)) bad_bits++;
            if (out_bits[4 * i + 2] != fbits) bad_bits++;
            if (out_bits[4 * i + 3] != 32u) bad_bits++;
        }
        printf("  %s: custom_bits_and_half2(half2 max_err=%.3e, bitops bad=%d)\n",
               (eh2 < 1e-3f && bad_bits == 0) ? "ok" : "FAIL", eh2, bad_bits);
        if (eh2 >= 1e-3f || bad_bits) fails++;
        free(fa); free(fb); free(uin); free(ullin); free(out_h2); free(out_bits); free(ref_h2);
    }
    /* 12. custom_warp_online_attn (arbitrary user-named warp-packetized online softmax) */
    if (find_kernel(m, "custom_warp_online_attn")) {
        int heads = 4, hd = 64, plen = 37;
        float scale = 1.0f / sqrtf((float)hd);
        float *q = (float *)aligned_alloc(64, (size_t)heads * hd * 4);
        float *K = (float *)aligned_alloc(64, (size_t)plen * heads * hd * 4);
        float *V = (float *)aligned_alloc(64, (size_t)plen * heads * hd * 4);
        float *out = (float *)aligned_alloc(64, (size_t)heads * hd * 4);
        float *ref = (float *)malloc((size_t)heads * hd * 4);
        for (int i = 0; i < heads * hd; i++) q[i] = sinf((float)i * 0.11f) * 0.5f;
        for (int i = 0; i < plen * heads * hd; i++) {
            K[i] = cosf((float)i * 0.07f) * 0.4f;
            V[i] = sinf((float)i * 0.09f) * 0.6f;
        }
        for (int h = 0; h < heads; h++) {
            float sc[64], mx = -1e30f;
            for (int p = 0; p < plen; p++) {
                float s = 0.0f;
                for (int d = 0; d < hd; d++) s += q[h * hd + d] * K[(p * heads + h) * hd + d];
                sc[p] = s * scale;
                if (sc[p] > mx) mx = sc[p];
            }
            float sum = 0.0f;
            for (int p = 0; p < plen; p++) { sc[p] = expf(sc[p] - mx); sum += sc[p]; }
            for (int d = 0; d < hd; d++) {
                float acc = 0.0f;
                for (int p = 0; p < plen; p++) acc += (sc[p] / sum) * V[(p * heads + h) * hd + d];
                ref[h * hd + d] = acc;
            }
        }
        const float *qp = q, *Kp = K, *Vp = V; float *op = out;
        void *args[8] = { &qp, &Kp, &Vp, &op, &heads, &hd, &plen, &scale };
        launch_kernel(m, "custom_warp_online_attn", (uint32_t)heads, 1, 1, 128, 1, 1, args, 8);
        float e = max_err(out, ref, heads * hd);
        printf("  %s: custom_warp_online_attn(4x64, plen=37, SPMD warp-pkt) max_err=%.3e\n",
               e < 1e-5f ? "ok" : "FAIL", e);
        if (e >= 1e-5f) fails++;
        free(q); free(K); free(V); free(out); free(ref);
    }
    /* 13. custom_strided_qdot (arbitrary user-named grid-stride dot + vsum[32]) */
    if (find_kernel(m, "custom_strided_qdot")) {
        int N = 64, K = 512, nb = K / 32;
        int8_t *W = (int8_t *)aligned_alloc(64, (size_t)N * K);
        float *S = (float *)aligned_alloc(64, (size_t)N * nb * 4);
        float *x = (float *)aligned_alloc(64, (size_t)K * 4);
        float *y = (float *)aligned_alloc(64, (size_t)N * 4);
        float *ref = (float *)malloc((size_t)N * 4);
        for (int i = 0; i < K; i++) x[i] = sinf((float)i * 0.05f);
        for (int r = 0; r < N; r++) {
            float acc = 0.0f;
            for (int b = 0; b < nb; b++) {
                float sc = 0.02f + 0.005f * (float)((r + b) & 7);
                S[r * nb + b] = sc;
                for (int l = 0; l < 32; l++) {
                    int8_t qv = (int8_t)(((r * 13 + b * 29 + l * 7) % 241) - 120);
                    W[r * K + b * 32 + l] = qv;
                    acc += sc * (float)qv * x[b * 32 + l];
                }
            }
            ref[r] = acc;
        }
        const int8_t *Wp = W; const float *Sp = S, *xp = x; float *yp = y;
        void *args[6] = { &Wp, &Sp, &xp, &yp, &N, &K };
        launch_kernel(m, "custom_strided_qdot", 4, 1, 1, 64, 1, 1, args, 6);
        float e = max_err(y, ref, N);
        printf("  %s: custom_strided_qdot(64x512, generic unroll-jam) max_err=%.3e\n",
               e < 1e-3f ? "ok" : "FAIL", e);
        if (e >= 1e-3f) fails++;
        free(W); free(S); free(x); free(y); free(ref);
    }
    /* 14. custom_inline_i4_gemv (inline __global__, scalar acc, separate W/S, i4) */
    if (find_kernel(m, "custom_inline_i4_gemv")) {
        int N = 64, K = 512, nb = K / 32;
        uint8_t *W = (uint8_t *)aligned_alloc(64, (size_t)N * nb * 16u);
        float *S = (float *)aligned_alloc(64, (size_t)N * nb * 4u);
        float *x = (float *)aligned_alloc(64, (size_t)K * 4u);
        float *y = (float *)aligned_alloc(64, (size_t)N * 4u);
        float *ref = (float *)malloc((size_t)N * 4u);
        for (int i = 0; i < K; i++) x[i] = sinf((float)i * 0.043f);
        for (int r = 0; r < N; r++) {
            float acc = 0.0f;
            for (int b = 0; b < nb; b++) {
                float sc = 0.03f + 0.007f * (float)((r + b) & 7);
                S[r * nb + b] = sc;
                for (int l = 0; l < 16; l++) {
                    uint8_t lo = (uint8_t)((r * 7 + b * 13 + l * 3) & 0xFu);
                    uint8_t hi = (uint8_t)((r * 11 + b * 5 + l * 9) & 0xFu);
                    W[(r * nb + b) * 16 + l] = (uint8_t)(lo | (hi << 4));
                    acc += sc * (float)((int)lo - 8) * x[b * 32 + l];
                    acc += sc * (float)((int)hi - 8) * x[b * 32 + l + 16];
                }
            }
            ref[r] = acc;
        }
        const uint8_t *Wp = W; const float *Sp = S, *xp = x; float *yp = y;
        void *args[6] = { &Wp, &Sp, &xp, &yp, &N, &K };
        launch_kernel(m, "custom_inline_i4_gemv", 4, 1, 1, 64, 1, 1, args, 6);
        float e = max_err(y, ref, N);
        printf("  %s: custom_inline_i4_gemv(64x512, inline scalar i4) max_err=%.3e\n",
               e < 1e-3f ? "ok" : "FAIL", e);
        if (e >= 1e-3f) fails++;
        free(W); free(S); free(x); free(y); free(ref);
    }
    /* 15. custom_inline_i5_gemv (unseen 5-bit [-16,15], inline scalar, 16/blk) */
    if (find_kernel(m, "custom_inline_i5_gemv")) {
        int N = 64, K = 512, nb = K / 16;
        uint8_t *W = (uint8_t *)aligned_alloc(64, (size_t)N * nb * 16u);
        float *S = (float *)aligned_alloc(64, (size_t)N * nb * 4u);
        float *x = (float *)aligned_alloc(64, (size_t)K * 4u);
        float *y = (float *)aligned_alloc(64, (size_t)N * 4u);
        float *ref = (float *)malloc((size_t)N * 4u);
        for (int i = 0; i < K; i++) x[i] = cosf((float)i * 0.037f);
        for (int r = 0; r < N; r++) {
            float acc = 0.0f;
            for (int b = 0; b < nb; b++) {
                float sc = 0.025f + 0.004f * (float)((r * 3 + b) & 7);
                S[r * nb + b] = sc;
                for (int l = 0; l < 16; l++) {
                    uint8_t raw = (uint8_t)((r * 13 + b * 17 + l * 5) & 0xFFu);
                    W[(r * nb + b) * 16 + l] = raw;
                    acc += x[b * 16 + l] * (sc * (float)((int)(raw & 0x1Fu) - 16));
                }
            }
            ref[r] = acc;
        }
        const uint8_t *Wp = W; const float *Sp = S, *xp = x; float *yp = y;
        void *args[6] = { &Wp, &Sp, &xp, &yp, &N, &K };
        launch_kernel(m, "custom_inline_i5_gemv", 4, 1, 1, 64, 1, 1, args, 6);
        float e = max_err(y, ref, N);
        printf("  %s: custom_inline_i5_gemv(64x512, inline scalar i5) max_err=%.3e\n",
               e < 1e-3f ? "ok" : "FAIL", e);
        if (e >= 1e-3f) fails++;
        free(W); free(S); free(x); free(y); free(ref);
    }
    /* 16. custom_affine_awq_u4_gemv (affine unsigned 4-bit + runtime zero-point Z, 3 keys) */
    if (find_kernel(m, "custom_affine_awq_u4_gemv")) {
        int N = 64, K = 512, nb = K / 32;
        uint8_t *W = (uint8_t *)aligned_alloc(64, (size_t)N * nb * 16u);
        float *S = (float *)aligned_alloc(64, (size_t)N * nb * 4u);
        float *Z = (float *)aligned_alloc(64, (size_t)N * nb * 4u);
        float *x = (float *)aligned_alloc(64, (size_t)K * 4u);
        float *y = (float *)aligned_alloc(64, (size_t)N * 4u);
        float *ref = (float *)malloc((size_t)N * 4u);
        for (int i = 0; i < K; i++) x[i] = sinf((float)i * 0.041f) + 0.3f * cosf((float)i * 0.13f);
        uint32_t rng = 0x2468ace1u;
        for (int r = 0; r < N; r++) {
            float acc = 0.0f;
            for (int b = 0; b < nb; b++) {
                float sc = 0.02f + 0.005f * (float)((r + b) & 7);
                float zp = 5.5f + 0.5f * (float)((r * 3 + b) & 7);
                S[r * nb + b] = sc;
                Z[r * nb + b] = zp;
                for (int l = 0; l < 16; l++) {
                    rng = rng * 1664525u + 1013904223u;
                    uint8_t lo = (uint8_t)((rng >> 16) & 0xFu);
                    uint8_t hi = (uint8_t)((rng >> 20) & 0xFu);
                    W[(r * nb + b) * 16 + l] = (uint8_t)(lo | (hi << 4));
                    acc += sc * ((float)lo - zp) * x[b * 32 + l];
                    acc += sc * ((float)hi - zp) * x[b * 32 + l + 16];
                }
            }
            ref[r] = acc;
        }
        const uint8_t *Wp = W; const float *Sp = S, *Zp = Z, *xp = x; float *yp = y;
        void *args[7] = { &Wp, &Sp, &Zp, &xp, &yp, &N, &K };
        launch_kernel(m, "custom_affine_awq_u4_gemv", 4, 1, 1, 64, 1, 1, args, 7);
        float e = max_err(y, ref, N);
        printf("  %s: custom_affine_awq_u4_gemv(64x512, affine u4+zp) max_err=%.3e\n",
               e < 1e-3f ? "ok" : "FAIL", e);
        if (e >= 1e-3f) fails++;
        free(W); free(S); free(Z); free(x); free(y); free(ref);
    }
    /* 17. custom_argmin_offset (5-param argmin + input offset + out[out_idx]) */
    if (find_kernel(m, "custom_argmin_offset")) {
        int off = 17, n = 1031, out_idx = 3;
        float *x = (float *)aligned_alloc(64, (size_t)(off + n) * 4u);
        int out[8] = { -1, -1, -1, -1, -1, -1, -1, -1 };
        int exp_i = 0; float exp_v = 1e38f;
        for (int i = 0; i < off + n; i++) x[i] = sinf((float)i * 0.07f);
        x[off + 419] = -99.5f;
        x[off + 777] = -99.5f; /* tie: lowest index 419 must win */
        for (int i = 0; i < n; i++) {
            float v = x[off + i];
            if (v < exp_v || (v == exp_v && i < exp_i)) { exp_v = v; exp_i = i; }
        }
        const float *xp = x; int *op = out;
        void *args[5] = { &xp, &off, &n, &op, &out_idx };
        launch_kernel(m, "custom_argmin_offset", 1, 1, 1, 256, 1, 1, args, 5);
        int ok = (out[out_idx] == exp_i);
        printf("  %s: custom_argmin_offset(off=%d,n=%d,out[%d]) got=%d expect=%d\n",
               ok ? "ok" : "FAIL", off, n, out_idx, out[out_idx], exp_i);
        if (!ok) fails++;
        free(x);
    }
    /* 18. custom_col_first_gemm (col before row + helper decl -> m0_rowchunk) */
    if (find_kernel(m, "custom_col_first_gemm")) {
        int M = 19, N = 37, K = 29;
        float *A = (float *)aligned_alloc(64, (size_t)M * K * 4u);
        float *B = (float *)aligned_alloc(64, (size_t)K * N * 4u);
        float *C = (float *)aligned_alloc(64, (size_t)M * N * 4u);
        float *ref = (float *)calloc((size_t)M * N, 4u);
        for (int i = 0; i < M * K; i++) A[i] = sinf((float)i * 0.11f);
        for (int i = 0; i < K * N; i++) B[i] = cosf((float)i * 0.07f);
        for (int r = 0; r < M; r++)
            for (int c = 0; c < N; c++)
                for (int k = 0; k < K; k++)
                    ref[r * N + c] += A[r * K + k] * B[k * N + c];
        const float *Ap = A, *Bp = B; float *Cp = C;
        void *args[6] = { &Ap, &Bp, &Cp, &M, &N, &K };
        launch_kernel(m, "custom_col_first_gemm", (uint32_t)((M * N + 63) / 64), 1, 1, 64, 1, 1, args, 6);
        float e = max_err(C, ref, M * N);
        printf("  %s: custom_col_first_gemm(19x37x29, col-first rowchunk) max_err=%.3e\n",
               e < 1e-4f ? "ok" : "FAIL", e);
        if (e >= 1e-4f) fails++;
        free(A); free(B); free(C); free(ref);
    }
    /* 19. custom_warp_dot_bias (local x+xoff + lane-0 bias init -> warp_row_dot) */
    if (find_kernel(m, "custom_warp_dot_bias")) {
        int N = 41, K = 137, xoff = 13;
        float *W = (float *)aligned_alloc(64, (size_t)N * K * 4u);
        float *x = (float *)aligned_alloc(64, (size_t)(K + xoff) * 4u);
        float *bias = (float *)aligned_alloc(64, (size_t)N * 4u);
        float *y = (float *)aligned_alloc(64, (size_t)N * 4u);
        float *ref = (float *)malloc((size_t)N * 4u);
        for (int i = 0; i < K + xoff; i++) x[i] = sinf((float)i * 0.09f);
        for (int r = 0; r < N; r++) {
            bias[r] = 0.25f * (float)(r - 20);
            float acc = bias[r];
            for (int k = 0; k < K; k++) {
                W[r * K + k] = cosf((float)(r * 31 + k) * 0.05f);
                acc += W[r * K + k] * x[xoff + k];
            }
            ref[r] = acc;
        }
        const float *Wp = W, *xp = x, *bp = bias; float *yp = y;
        void *args[7] = { &Wp, &xp, &bp, &yp, &N, &K, &xoff };
        launch_kernel(m, "custom_warp_dot_bias", 4, 1, 1, 128, 1, 1, args, 7);
        float e = max_err(y, ref, N);
        printf("  %s: custom_warp_dot_bias(41x137, xoff+bias) max_err=%.3e\n",
               e < 1e-4f ? "ok" : "FAIL", e);
        if (e >= 1e-4f) fails++;
        free(W); free(x); free(bias); free(y); free(ref);
    }
    /* 20. custom_direct_warp_dot (direct W[i*K+k], no local w, o /= 2, 0 == lane) */
    if (find_kernel(m, "custom_direct_warp_dot")) {
        int N = 37, K = 129;
        float *W = (float *)aligned_alloc(64, (size_t)N * K * 4u);
        float *x = (float *)aligned_alloc(64, (size_t)K * 4u);
        float *y = (float *)aligned_alloc(64, (size_t)N * 4u);
        float *ref = (float *)malloc((size_t)N * 4u);
        for (int i = 0; i < K; i++) x[i] = cosf((float)i * 0.08f);
        for (int r = 0; r < N; r++) {
            float acc = 0.0f;
            for (int k = 0; k < K; k++) {
                W[r * K + k] = sinf((float)(r * 19 + k) * 0.06f);
                acc += W[r * K + k] * x[k];
            }
            ref[r] = acc;
        }
        const float *Wp = W, *xp = x; float *yp = y;
        void *args[5] = { &Wp, &xp, &yp, &N, &K };
        launch_kernel(m, "custom_direct_warp_dot", 4, 1, 1, 128, 1, 1, args, 5);
        float e = max_err(y, ref, N);
        printf("  %s: custom_direct_warp_dot(37x129, direct W[i*K+k]) max_err=%.3e\n",
               e < 1e-4f ? "ok" : "FAIL", e);
        if (e >= 1e-4f) fails++;
        free(W); free(x); free(y); free(ref);
    }
    /* 21. custom_guarded_gemm (positive if(idx<M*N) + acc=acc+... -> m0_rowchunk) */
    if (find_kernel(m, "custom_guarded_gemm")) {
        int M = 17, N = 31, K = 23;
        float *A = (float *)aligned_alloc(64, (size_t)M * K * 4u);
        float *B = (float *)aligned_alloc(64, (size_t)K * N * 4u);
        float *C = (float *)aligned_alloc(64, (size_t)M * N * 4u);
        float *ref = (float *)calloc((size_t)M * N, 4u);
        for (int i = 0; i < M * K; i++) A[i] = sinf((float)i * 0.13f);
        for (int i = 0; i < K * N; i++) B[i] = cosf((float)i * 0.09f);
        for (int r = 0; r < M; r++)
            for (int c = 0; c < N; c++)
                for (int k = 0; k < K; k++)
                    ref[r * N + c] += A[r * K + k] * B[k * N + c];
        const float *Ap = A, *Bp = B; float *Cp = C;
        void *args[6] = { &Ap, &Bp, &Cp, &M, &N, &K };
        launch_kernel(m, "custom_guarded_gemm", (uint32_t)((M * N + 63) / 64), 1, 1, 64, 1, 1, args, 6);
        float e = max_err(C, ref, M * N);
        printf("  %s: custom_guarded_gemm(17x31x23, positive-guard rowchunk) max_err=%.3e\n",
               e < 1e-4f ? "ok" : "FAIL", e);
        if (e >= 1e-4f) fails++;
        free(A); free(B); free(C); free(ref);
    }
    /* 22. custom_direct_argmax_1stmt (threadIdx.x directly + 1-stmt if(x[i]>bv)) */
    if (find_kernel(m, "custom_direct_argmax_1stmt")) {
        int n = 1031, out = -1;
        float *x = (float *)aligned_alloc(64, (size_t)n * 4u);
        for (int i = 0; i < n; i++) x[i] = sinf((float)i * 0.05f);
        x[613] = 77.25f;
        const float *xp = x; int *op = &out;
        void *args[3] = { &xp, &n, &op };
        launch_kernel(m, "custom_direct_argmax_1stmt", 1, 1, 1, 256, 1, 1, args, 3);
        int ok = (out == 613);
        printf("  %s: custom_direct_argmax_1stmt(n=%d, 1-stmt) got=%d expect=613\n",
               ok ? "ok" : "FAIL", n, out);
        if (!ok) fails++;
        free(x);
    }
    /* 23. S1: custom_argmax_pre_negate (must NOT drop preceding negate loop!) */
    if (find_kernel(m, "custom_argmax_pre_negate")) {
        int n = 517, out = -1;
        float *x = (float *)aligned_alloc(64, (size_t)n * 4u);
        float *y = (float *)aligned_alloc(64, (size_t)n * 4u);
        for (int i = 0; i < n; i++) { x[i] = 10.0f + sinf((float)i * 0.1f); y[i] = 0.0f; }
        x[123] = -55.5f; /* -x[123] = +55.5f is the true max of y */
        x[400] = +99.0f; /* would win if pre-loop were dropped! */
        const float *xp = x; float *yp = y; int *op = &out;
        void *args[4] = { &xp, &yp, &n, &op };
        launch_kernel(m, "custom_argmax_pre_negate", 1, 1, 1, 128, 1, 1, args, 4);
        int ok = (out == 123 && fabsf(y[123] - 55.5f) < 1e-5f);
        printf("  %s: S1 custom_argmax_pre_negate(n=%d) got=%d expect=123\n",
               ok ? "ok" : "FAIL", n, out);
        if (!ok) fails++;
        free(x); free(y);
    }
    /* 24. S2: custom_argmax_slice_base (scan [base, n) without preceding float4 loop!) */
    if (find_kernel(m, "custom_argmax_slice_base")) {
        int n = 517, base = 100, out = -1;
        float *x = (float *)aligned_alloc(64, (size_t)n * 4u);
        for (int i = 0; i < n; i++) x[i] = sinf((float)i * 0.07f);
        x[20]  = 999.0f; /* before base -> must be ignored! */
        x[345] = 42.5f;  /* true max in [100, 517) */
        const float *xp = x; int *op = &out;
        void *args[4] = { &xp, &base, &n, &op };
        launch_kernel(m, "custom_argmax_slice_base", 1, 1, 1, 128, 1, 1, args, 4);
        int ok = (out == 345);
        printf("  %s: S2 custom_argmax_slice_base([%d,%d)) got=%d expect=345\n",
               ok ? "ok" : "FAIL", base, n, out);
        if (!ok) fails++;
        free(x);
    }
    /* 25. S3: custom_argmax_rhs_expr (*out = (sv[0] > 0) ? (si[0] + add_off) : -1) */
    if (find_kernel(m, "custom_argmax_rhs_expr")) {
        int n = 517, add_off = 1000, out1 = -99, out2 = -99;
        float *x = (float *)aligned_alloc(64, (size_t)n * 4u);
        for (int i = 0; i < n; i++) x[i] = -5.0f - (float)(i & 15);
        const float *xp = x; int *op = &out1;
        void *args1[4] = { &xp, &n, &add_off, &op };
        launch_kernel(m, "custom_argmax_rhs_expr", 1, 1, 1, 128, 1, 1, args1, 4);
        x[271] = 3.25f;
        op = &out2;
        void *args2[4] = { &xp, &n, &add_off, &op };
        launch_kernel(m, "custom_argmax_rhs_expr", 1, 1, 1, 128, 1, 1, args2, 4);
        int ok = (out1 == -1 && out2 == 1271);
        printf("  %s: S3 custom_argmax_rhs_expr(neg=%d/-1, pos=%d/1271)\n",
               ok ? "ok" : "FAIL", out1, out2);
        if (!ok) fails++;
        free(x);
    }
    /* 26. S4: custom_warp_dot_non_equiv_f4 (float4 branch is 2x scalar branch -> must execute 2x!) */
    if (find_kernel(m, "custom_warp_dot_non_equiv_f4")) {
        int N = 16, K = 128;
        float *W = (float *)aligned_alloc(64, (size_t)N * K * 4u);
        float *x = (float *)aligned_alloc(64, (size_t)K * 4u);
        float *y = (float *)aligned_alloc(64, (size_t)N * 4u);
        float *ref = (float *)calloc((size_t)N, 4u);
        for (int i = 0; i < N * K; i++) W[i] = sinf((float)i * 0.05f);
        for (int k = 0; k < K; k++) x[k] = cosf((float)k * 0.09f);
        for (int r = 0; r < N; r++) {
            float acc = 0.0f;
            for (int k = 0; k < K; k++) acc += 2.0f * W[r * K + k] * x[k];
            ref[r] = acc;
        }
        const float *Wp = W, *xp = x; float *yp = y;
        void *args[5] = { &Wp, &xp, &yp, &N, &K };
        launch_kernel(m, "custom_warp_dot_non_equiv_f4", 2, 1, 1, 128, 1, 1, args, 5);
        float e = max_err(y, ref, N);
        printf("  %s: S4 custom_warp_dot_non_equiv_f4(16x128, 2x f4) max_err=%.3e\n",
               e < 1e-4f ? "ok" : "FAIL", e);
        if (e >= 1e-4f) fails++;
        free(W); free(x); free(y); free(ref);
    }
    /* 27. S5+gen: custom_warp_dot_post_scale (0==lane ternary init + post-shfl scale) */
    if (find_kernel(m, "custom_warp_dot_post_scale")) {
        int N = 37, K = 129; float scale = 0.375f;
        float *W = (float *)aligned_alloc(64, (size_t)N * K * 4u);
        float *x = (float *)aligned_alloc(64, (size_t)K * 4u);
        float *bias = (float *)aligned_alloc(64, (size_t)N * 4u);
        float *y = (float *)aligned_alloc(64, (size_t)N * 4u);
        float *ref = (float *)calloc((size_t)N, 4u);
        for (int i = 0; i < N * K; i++) W[i] = sinf((float)i * 0.04f);
        for (int k = 0; k < K; k++) x[k] = cosf((float)k * 0.06f);
        for (int r = 0; r < N; r++) {
            bias[r] = 0.5f * sinf((float)r);
            float acc = bias[r];
            for (int k = 0; k < K; k++) acc += W[r * K + k] * x[k];
            ref[r] = acc * scale;
        }
        const float *Wp = W, *xp = x, *bp = bias; float *yp = y;
        void *args[7] = { &Wp, &xp, &bp, &yp, &N, &K, &scale };
        launch_kernel(m, "custom_warp_dot_post_scale", 4, 1, 1, 128, 1, 1, args, 7);
        float e = max_err(y, ref, N);
        printf("  %s: S5 custom_warp_dot_post_scale(37x129, 0==lane+scale) max_err=%.3e\n",
               e < 1e-4f ? "ok" : "FAIL", e);
        if (e >= 1e-4f) fails++;
        free(W); free(x); free(bias); free(y); free(ref);
    }
    /* 28. S6: custom_f4_block_max (float4 loop -> block_max, NOT block_sum!) */
    if (find_kernel(m, "custom_f4_block_max")) {
        int cols = 512, bdim = 64;
        float *x = (float *)aligned_alloc(64, (size_t)cols * 4u);
        for (int i = 0; i < cols; i++) x[i] = 0.5f + 0.01f * (float)(i & 31);
        x[4 * 7] = 5.0f; /* thread 7 gets largest per-thread sum-of-squares */
        float ref = -1e38f;
        for (int t = 0; t < bdim; t++) {
            float ss = 0.0f;
            for (int j = t; j < cols / 4; j += bdim) {
                for (int c = 0; c < 4; c++) { float v = x[j * 4 + c]; ss += v * v; }
            }
            if (ss > ref) ref = ss;
        }
        float out = 0.0f;
        const float *xp = x; float *op = &out;
        void *args[3] = { &xp, &op, &cols };
        launch_kernel(m, "custom_f4_block_max", 1, 1, 1, (uint32_t)bdim, 1, 1, args, 3);
        float e = fabsf(out - ref);
        printf("  %s: S6 custom_f4_block_max(cols=%d) got=%.4f expect=%.4f err=%.3e\n",
               e < 1e-4f ? "ok" : "FAIL", cols, out, ref, e);
        if (e >= 1e-4f) fails++;
        free(x);
    }
    /* 29. S7: custom_f4_exp_store (expf() inside make_float4) */
    if (find_kernel(m, "custom_f4_exp_store")) {
        int n = 512;
        float *x = (float *)aligned_alloc(64, (size_t)n * 4u);
        float *y = (float *)aligned_alloc(64, (size_t)n * 4u);
        float *ref = (float *)calloc((size_t)n, 4u);
        for (int i = 0; i < n; i++) { x[i] = sinf((float)i * 0.08f); ref[i] = expf(x[i]); }
        const float *xp = x; float *yp = y;
        void *args[3] = { &xp, &yp, &n };
        launch_kernel(m, "custom_f4_exp_store", 2, 1, 1, 64, 1, 1, args, 3);
        float e = max_err(y, ref, n);
        printf("  %s: S7 custom_f4_exp_store(n=%d, f4 expf) max_err=%.3e\n",
               e < 1e-5f ? "ok" : "FAIL", n, e);
        if (e >= 1e-5f) fails++;
        free(x); free(y); free(ref);
    }
    /* 30. S8: custom_bor_range_qgemv (([1,8]|[1,8])+[0,7] -> max 22, must NOT truncate to 4-bit!) */
    if (find_kernel(m, "custom_bor_range_qgemv")) {
        int N = 64, K = 256, nb = K / 32;
        uint8_t *A = (uint8_t *)aligned_alloc(64, (size_t)N * K);
        uint8_t *B = (uint8_t *)aligned_alloc(64, (size_t)N * K);
        uint8_t *C = (uint8_t *)aligned_alloc(64, (size_t)N * K);
        float *sc = (float *)aligned_alloc(64, (size_t)N * nb * 4u);
        float *x = (float *)aligned_alloc(64, (size_t)K * 4u);
        float *y = (float *)aligned_alloc(64, (size_t)N * 4u);
        float *ref = (float *)calloc((size_t)N, 4u);
        for (int i = 0; i < N * K; i++) {
            A[i] = (uint8_t)((i * 3 + 6) & 7); /* includes 6 (+1=7=0111b) */
            B[i] = (uint8_t)((i * 5 + 7) & 7); /* includes 7 (+1=8=1000b) -> 7|8=15 */
            C[i] = (uint8_t)((i * 7 + 5) & 7); /* +[0,7] -> up to 22! */
        }
        for (int i = 0; i < N * nb; i++) sc[i] = 0.05f + 0.01f * (float)(i & 7);
        for (int k = 0; k < K; k++) x[k] = sinf((float)k * 0.11f);
        for (int r = 0; r < N; r++) {
            float acc = 0.0f;
            for (int b = 0; b < nb; b++) {
                float d = sc[r * nb + b];
                for (int l = 0; l < 32; l++) {
                    int idx = r * K + b * 32 + l;
                    int x1 = (int)(A[idx] & 7u) + 1;
                    int x2 = (int)(B[idx] & 7u) + 1;
                    int q = (x1 | x2) + (int)(C[idx] & 7u);
                    acc += d * (float)q * x[b * 32 + l];
                }
            }
            ref[r] = acc;
        }
        const uint8_t *Ap = A, *Bp = B, *Cp = C;
        const float *scp = sc, *xp = x; float *yp = y;
        void *args[8] = { &Ap, &Bp, &Cp, &scp, &xp, &yp, &N, &K };
        launch_kernel(m, "custom_bor_range_qgemv", 2, 1, 1, 32, 1, 1, args, 8);
        float e = max_err(y, ref, N);
        printf("  %s: S8 custom_bor_range_qgemv(64x256, q up to 22) max_err=%.3e\n",
               e < 1e-3f ? "ok" : "FAIL", e);
        if (e >= 1e-3f) fails++;
        free(A); free(B); free(C); free(sc); free(x); free(y); free(ref);
    }
    /* 31. S9: custom_inline_i4_scaled_gemv (same W ptr, two different global_scale values!) */
    if (find_kernel(m, "custom_inline_i4_scaled_gemv")) {
        int N = 64, K = 256, nb = K / 32;
        uint8_t *W = (uint8_t *)aligned_alloc(64, (size_t)N * nb * 18u);
        float *x = (float *)aligned_alloc(64, (size_t)K * 4u);
        float *y1 = (float *)aligned_alloc(64, (size_t)N * 4u);
        float *y2 = (float *)aligned_alloc(64, (size_t)N * 4u);
        float *ref1 = (float *)calloc((size_t)N, 4u);
        float *ref2 = (float *)calloc((size_t)N, 4u);
        for (int r = 0; r < N; r++) {
            for (int b = 0; b < nb; b++) {
                uint8_t *blk = W + ((size_t)r * nb + b) * 18u;
                uint16_t h = f32_to_f16(0.05f + 0.01f * (float)((r + b) & 7));
                blk[0] = (uint8_t)(h & 0xFFu); blk[1] = (uint8_t)(h >> 8);
                for (int l = 0; l < 16; l++)
                    blk[2 + l] = (uint8_t)(((r + b + l) & 0xFu) | ((((r * 3 + l) & 0xFu)) << 4));
            }
        }
        for (int k = 0; k < K; k++) x[k] = cosf((float)k * 0.09f);
        float gs1 = 1.0f, gs2 = 2.5f;
        for (int r = 0; r < N; r++) {
            float acc = 0.0f;
            for (int b = 0; b < nb; b++) {
                const uint8_t *blk = W + ((size_t)r * nb + b) * 18u;
                float d = f16_to_f32((uint16_t)blk[0] | ((uint16_t)blk[1] << 8));
                for (int l = 0; l < 16; l++) {
                    acc += d * (float)((int)(blk[2 + l] & 0xFu) - 8) * x[b * 32 + l];
                    acc += d * (float)((int)(blk[2 + l] >> 4) - 8) * x[b * 32 + l + 16];
                }
            }
            ref1[r] = acc * gs1;
            ref2[r] = acc * gs2;
        }
        const uint8_t *Wp = W; const float *xp = x; float *yp = y1;
        void *args1[6] = { &Wp, &xp, &yp, &N, &K, &gs1 };
        launch_kernel(m, "custom_inline_i4_scaled_gemv", 2, 1, 1, 32, 1, 1, args1, 6);
        yp = y2;
        void *args2[6] = { &Wp, &xp, &yp, &N, &K, &gs2 };
        launch_kernel(m, "custom_inline_i4_scaled_gemv", 2, 1, 1, 32, 1, 1, args2, 6);
        float e1 = max_err(y1, ref1, N), e2 = max_err(y2, ref2, N);
        float e = e1 > e2 ? e1 : e2;
        printf("  %s: S9 custom_inline_i4_scaled_gemv(gs=1.0 & 2.5) max_err=%.3e\n",
               e < 1e-3f ? "ok" : "FAIL", e);
        if (e >= 1e-3f) fails++;
        free(W); free(x); free(y1); free(y2); free(ref1); free(ref2);
    }
    /* 32. S10: custom_gemm_inplace_b (writes B read in k-loop -> must reject rowchunk!) */
    if (find_kernel(m, "custom_gemm_inplace_b")) {
        int M = 8, N = 8, K = 8;
        float *A = (float *)aligned_alloc(64, (size_t)M * K * 4u);
        float *B = (float *)aligned_alloc(64, (size_t)K * N * 4u);
        float *ref = (float *)aligned_alloc(64, (size_t)K * N * 4u);
        for (int i = 0; i < M * K; i++) A[i] = (i % (K + 1) == 0) ? 2.0f : 0.0f; /* 2*I */
        for (int i = 0; i < K * N; i++) B[i] = ref[i] = sinf((float)i * 0.17f);
        /* Sequential single-block in-order execution (matches M0 loop order) */
        for (int idx = 0; idx < M * N; idx++) {
            int row = idx / N, col = idx % N;
            float acc = 0.0f;
            for (int k = 0; k < K; k++) acc += A[row * K + k] * ref[k * N + col];
            ref[row * N + col] = acc;
        }
        const float *Ap = A; float *Bp = B;
        void *args[5] = { &Ap, &Bp, &M, &N, &K };
        launch_kernel(m, "custom_gemm_inplace_b", 1, 1, 1, 64, 1, 1, args, 5);
        float e = max_err(B, ref, M * N);
        printf("  %s: S10 custom_gemm_inplace_b(8x8x8, alias B) max_err=%.3e\n",
               e < 1e-5f ? "ok" : "FAIL", e);
        if (e >= 1e-5f) fails++;
        free(A); free(B); free(ref);
    }
    /* 33. S10b: custom_gemm_alias_local_ptr (pre_u local ptr `bp = B + off` forward alias) */
    if (find_kernel(m, "custom_gemm_alias_local_ptr")) {
        int M = 8, N = 8, K = 8, off = 0;
        float *A = (float *)aligned_alloc(64, (size_t)M * K * 4u);
        float *B = (float *)aligned_alloc(64, (size_t)K * N * 4u);
        float *ref = (float *)aligned_alloc(64, (size_t)K * N * 4u);
        for (int i = 0; i < M * K; i++) A[i] = (i % (K + 1) == 0) ? 2.0f : 0.0f;
        for (int i = 0; i < K * N; i++) B[i] = ref[i] = sinf((float)i * 0.17f);
        for (int idx = 0; idx < M * N; idx++) {
            int row = idx / N, col = idx % N;
            float acc = 0.0f;
            for (int k = 0; k < K; k++) acc += A[row * K + k] * ref[k * N + col];
            ref[row * N + col] = acc;
        }
        const float *Ap = A; float *Bp = B;
        void *args[6] = { &Ap, &Bp, &M, &N, &K, &off };
        launch_kernel(m, "custom_gemm_alias_local_ptr", 1, 1, 1, 64, 1, 1, args, 6);
        float e = max_err(B, ref, M * N);
        printf("  %s: S10b custom_gemm_alias_local_ptr(8x8x8, fwd alias bp=B+off) max_err=%.3e\n",
               e < 1e-5f ? "ok" : "FAIL", e);
        if (e >= 1e-5f) fails++;
        free(A); free(B); free(ref);
    }
    /* 34. S5b: custom_warp_dot_alias_local_ptr (pre_u local ptr `xp = x + off` forward alias) */
    if (find_kernel(m, "custom_warp_dot_alias_local_ptr")) {
        const struct rvk_kernel_record *ki = find_kernel(m, "custom_warp_dot_alias_local_ptr");
        int flag_bad = (ki->flags & RVK_FLAG_GRID_STRIDE) ? 1 : 0;
        int N = 8, K = 32, off = 0;
        float *W = (float *)aligned_alloc(64, (size_t)N * K * 4u);
        float *x = (float *)aligned_alloc(64, (size_t)K * 4u);
        float *ref = (float *)aligned_alloc(64, (size_t)K * 4u);
        for (int i = 0; i < N * K; i++) W[i] = sinf((float)i * 0.13f) * 0.5f;
        for (int i = 0; i < K; i++) x[i] = ref[i] = cosf((float)i * 0.19f);
        /* 1 block, 32 threads (1 warp) -> deterministic sequential rows 0..N-1 modifying x[i] */
        for (int i = 0; i < N; i++) {
            float acc = 0.0f;
            for (int k = 0; k < K; k++) acc += W[i * K + k] * ref[k];
            ref[i] = acc;
        }
        const float *Wp = W; float *xp = x;
        void *args[5] = { &Wp, &xp, &N, &K, &off };
        launch_kernel(m, "custom_warp_dot_alias_local_ptr", 1, 1, 1, 32, 1, 1, args, 5);
        float e = max_err(x, ref, K);
        printf("  %s: S5b custom_warp_dot_alias_local_ptr(fwd alias xp=x+off, flags=0x%x) max_err=%.3e\n",
               (!flag_bad && e < 1e-5f) ? "ok" : "FAIL", ki->flags, e);
        if (flag_bad || e >= 1e-5f) fails++;
        free(W); free(x); free(ref);
    }
    /* 35. S5c: custom_warp_dot_post_mut_pre_u (post_shfl mutating pre_u scalar `s += 1.0f`) */
    if (find_kernel(m, "custom_warp_dot_post_mut_pre_u")) {
        const struct rvk_kernel_record *ki = find_kernel(m, "custom_warp_dot_post_mut_pre_u");
        int flag_bad = (ki->flags & RVK_FLAG_GRID_STRIDE) ? 1 : 0;
        int N = 16, K = 32; float scale = 1.5f;
        float *W = (float *)aligned_alloc(64, (size_t)N * K * 4u);
        float *x = (float *)aligned_alloc(64, (size_t)K * 4u);
        float *y = (float *)aligned_alloc(64, (size_t)N * 4u);
        float *ref = (float *)aligned_alloc(64, (size_t)N * 4u);
        for (int i = 0; i < N * K; i++) W[i] = sinf((float)i * 0.07f);
        for (int i = 0; i < K; i++) x[i] = cosf((float)i * 0.11f);
        /* Launch with grid=2, block=64 (2 warps/block -> total_warps=4): warp w gets rows w, w+4, ... */
        for (int wid = 0; wid < 4; wid++) {
            float s = scale;
            for (int i = wid; i < N; i += 4) {
                float acc = 0.0f;
                for (int k = 0; k < K; k++) acc += W[i * K + k] * x[k];
                s += 1.0f;
                ref[i] = acc * s;
            }
        }
        const float *Wp = W, *xp = x; float *yp = y;
        void *args[6] = { &Wp, &xp, &yp, &N, &K, &scale };
        launch_kernel(m, "custom_warp_dot_post_mut_pre_u", 2, 1, 1, 64, 1, 1, args, 6);
        float e = max_err(y, ref, N);
        printf("  %s: S5c custom_warp_dot_post_mut_pre_u(mut pre_u s+=1, flags=0x%x) max_err=%.3e\n",
               (!flag_bad && e < 1e-4f) ? "ok" : "FAIL", ki->flags, e);
        if (flag_bad || e >= 1e-4f) fails++;
        free(W); free(x); free(y); free(ref);
    }
    /* 37. IEEE-754 fmaxf/fminf NaN handling + powf negative/zero base + math */
    if (find_kernel(m, "custom_fp_semantics")) {
        int n = 6;
        float a[6] = { NAN, 3.0f, -2.0f, -2.0f, 0.0f, 2.0f };
        float b[6] = { 3.0f, NAN,  3.0f,  2.0f, 0.0f, 3.0f };
        float out[48];
        const float *ap = a, *bp = b; float *op = out;
        void *args[4] = { &ap, &bp, &op, &n };
        launch_kernel(m, "custom_fp_semantics", 1, 1, 1, 32, 1, 1, args, 4);
        int bad = 0;
        /* fmaxf / fminf with NaN must return the non-NaN operand */
        if (!(out[0*8+0] == 3.0f && out[0*8+1] == 3.0f)) bad++;
        if (!(out[1*8+0] == 3.0f && out[1*8+1] == 3.0f)) bad++;
        /* powf(-2, 3) == -8, powf(-2, 2) == 4, powf(0, 0) == 1, powf(2, 3) == 8 */
        if (fabsf(out[2*8+2] - (-8.0f)) > 1e-5f) bad++;
        if (fabsf(out[3*8+2] - ( 4.0f)) > 1e-5f) bad++;
        if (fabsf(out[4*8+2] - ( 1.0f)) > 1e-5f) bad++;
        if (fabsf(out[5*8+2] - ( 8.0f)) > 1e-4f) bad++;
        /* expf/logf/sinf/cosf/tanhf accuracy on finite b[2]=3.0f */
        if (fabsf(out[2*8+3] - expf(3.0f)) / expf(3.0f) > 1e-5f) bad++;
        if (fabsf(out[2*8+4] - logf(4.0f)) > 1e-5f) bad++;
        if (fabsf(out[2*8+5] - sinf(3.0f)) > 1e-5f) bad++;
        if (fabsf(out[2*8+6] - cosf(3.0f)) > 1e-5f) bad++;
        if (fabsf(out[2*8+7] - tanhf(3.0f)) > 1e-5f) bad++;
        printf("  %s: custom_fp_semantics(NaN fmax/fmin, powf(-2,3)=%.2f, powf(0,0)=%.2f) bad=%d\n",
               bad == 0 ? "ok" : "FAIL", out[2*8+2], out[4*8+2], bad);
        if (bad) fails++;
    }
    /* 38. Empty argmax preserving exact bv_init (-1e38f, not -Inf) in both 1-block & split-red */
    if (find_kernel(m, "custom_argmax_empty_sv")) {
        const struct rvk_kernel_record *ki = find_kernel(m, "custom_argmax_empty_sv");
        float dummy[4] = { 1.0f, 5.0f, 2.0f, 3.0f };
        int out_empty = -1, out_nonempty = -1, n0 = 0, n4 = 4;
        const float *xp = dummy; int *op = &out_empty;
        void *args0[3] = { &xp, &op, &n0 };
        launch_kernel(m, "custom_argmax_empty_sv", 1, 1, 1, 256, 1, 1, args0, 3);
        int *op2 = &out_nonempty;
        void *args4[3] = { &xp, &op2, &n4 };
        launch_kernel(m, "custom_argmax_empty_sv", 1, 1, 1, 256, 1, 1, args4, 3);
        /* Also test 2-phase split-reduction path on empty n=0 */
        int out_split = -1;
        int *op3 = &out_split;
        void *args_s[3] = { &xp, &op3, &n0 };
        uint8_t pbuf[256];
        for (uint16_t p = 0; p < ki->nparams; p++)
            memcpy(pbuf + ki->params[p].offset, args_s[p], ki->params[p].size);
        uint8_t smem[8 * 64];
        memset(smem, 0, sizeof(smem));
        kuda_rv_block_fn fn_ptr = (kuda_rv_block_fn)(uintptr_t)(m->exec_base + ki->entry_offset);
        kuda_rv_dim_t d1 = { { 4u, 1u, RVK_SPLIT_RED_PHASE1 }, { 256u, 1u, 1u }, 0u, m->vlenb };
        for (uint32_t w = 0; w < 4u; w++) fn_ptr(pbuf, &d1, w, 0, 0, smem, &m->rt);
        kuda_rv_dim_t d2 = { { 4u, 1u, RVK_SPLIT_RED_PHASE2 }, { 256u, 1u, 1u }, 0u, m->vlenb };
        fn_ptr(pbuf, &d2, 0, 0, 0, smem, &m->rt);
        int ok = ((ki->flags & RVK_FLAG_SPLIT_RED) != 0) &&
                 (out_empty == 12345) && (out_split == 12345) && (out_nonempty == 1);
        printf("  %s: custom_argmax_empty_sv(flags=0x%x, empty=%d, split=%d, n4=%d)\n",
               ok ? "ok" : "FAIL", ki->flags, out_empty, out_split, out_nonempty);
        if (!ok) fails++;
    }
    /* 39. 1-thread-per-row + factored bsum + fmaf + local float temps + 4-bit sign-ext shift */
    if (find_kernel(m, "custom_q4_one_thr_row_bsum_fma")) {
        int N = 64, K = 512, nb = K / 32;
        uint8_t *W = (uint8_t *)aligned_alloc(64, (size_t)N * nb * 16);
        float *S = (float *)aligned_alloc(64, (size_t)N * nb * 4);
        float *x = (float *)aligned_alloc(64, (size_t)K * 4);
        float *y = (float *)aligned_alloc(64, (size_t)N * 4);
        float *ref = (float *)malloc((size_t)N * 4);
        for (int i = 0; i < K; i++) x[i] = sinf((float)i * 0.09f) * 0.4f;
        for (int r = 0; r < N; r++) {
            float acc = 0.0f;
            for (int b = 0; b < nb; b++) {
                float d = 0.02f + 0.005f * (float)((r + b) & 7);
                S[r * nb + b] = d;
                float bsum = 0.0f;
                for (int l = 0; l < 16; l++) {
                    uint8_t byte = (uint8_t)(((r * 13 + b * 7 + l * 5) & 0xF) |
                                             (((r * 3 + b * 11 + l * 9) & 0xF) << 4));
                    W[(r * nb + b) * 16 + l] = byte;
                    int q0 = ((int)((uint32_t)(byte & 0xFu) << 28)) >> 28;
                    int q1 = ((int)((uint32_t)(byte >> 4) << 28)) >> 28;
                    bsum += (float)q0 * x[b * 32 + l] + (float)q1 * x[b * 32 + l + 16];
                }
                acc += d * bsum;
            }
            ref[r] = acc;
        }
        const uint8_t *Wp = W; const float *Sp = S, *xp = x; float *yp = y;
        void *args[6] = { &Wp, &Sp, &xp, &yp, &N, &K };
        launch_kernel(m, "custom_q4_one_thr_row_bsum_fma", 2, 1, 1, 32, 1, 1, args, 6);
        float e = max_err(y, ref, N);
        printf("  %s: custom_q4_one_thr_row_bsum_fma(64x512, 1thr/row+bsum+fma) max_err=%.3e\n",
               e < 2e-5f ? "ok" : "FAIL", e);
        if (e >= 2e-5f) fails++;
        free(W); free(S); free(x); free(y); free(ref);
    }
    /* 40. Warp-per-row quantized GEMV */
    if (find_kernel(m, "custom_q4_warp_per_row")) {
        int N = 64, K = 512, nb = K / 32;
        uint8_t *W = (uint8_t *)aligned_alloc(64, (size_t)N * nb * 16);
        float *S = (float *)aligned_alloc(64, (size_t)N * nb * 4);
        float *x = (float *)aligned_alloc(64, (size_t)K * 4);
        float *y = (float *)aligned_alloc(64, (size_t)N * 4);
        float *ref = (float *)malloc((size_t)N * 4);
        for (int i = 0; i < K; i++) x[i] = cosf((float)i * 0.07f) * 0.5f;
        for (int r = 0; r < N; r++) {
            float acc = 0.0f;
            for (int b = 0; b < nb; b++) {
                float d = 0.015f + 0.004f * (float)((r + b) & 7);
                S[r * nb + b] = d;
                for (int l = 0; l < 16; l++) {
                    uint8_t byte = (uint8_t)(((r * 17 + b * 5 + l * 3) & 0xF) |
                                             (((r * 7 + b * 13 + l * 11) & 0xF) << 4));
                    W[(r * nb + b) * 16 + l] = byte;
                    int q0 = (int)(byte & 0xFu) - 8;
                    int q1 = (int)(byte >> 4) - 8;
                    acc += (d * (float)q0) * x[b * 32 + l] + (d * (float)q1) * x[b * 32 + l + 16];
                }
            }
            ref[r] = acc;
        }
        const uint8_t *Wp = W; const float *Sp = S, *xp = x; float *yp = y;
        void *args[6] = { &Wp, &Sp, &xp, &yp, &N, &K };
        /* 64 warps = 2048 threads -> grid=16, block=128 */
        launch_kernel(m, "custom_q4_warp_per_row", 16, 1, 1, 128, 1, 1, args, 6);
        float e = max_err(y, ref, N);
        printf("  %s: custom_q4_warp_per_row(64x512, 1warp/row) max_err=%.3e\n",
               e < 2e-5f ? "ok" : "FAIL", e);
        if (e >= 2e-5f) fails++;
        free(W); free(S); free(x); free(y); free(ref);
    }
    /* 41. Warp-stride INT8 GEMV + factored bsum + fused bias/ReLU epilogue (disjoint & aliased) */
    if (find_kernel(m, "custom_q8_warp_stride_epilogue")) {
        int N = 64, K = 512, nb = K / 32;
        float alpha = 1.25f;
        int8_t *W = (int8_t *)aligned_alloc(64, (size_t)N * K);
        float *S = (float *)aligned_alloc(64, (size_t)N * nb * 4);
        float *x = (float *)aligned_alloc(64, (size_t)K * 4);
        float *bias = (float *)aligned_alloc(64, (size_t)N * 4);
        float *y = (float *)aligned_alloc(64, (size_t)N * 4);
        float *ref = (float *)malloc((size_t)N * 4);
        for (int i = 0; i < K; i++) x[i] = sinf((float)i * 0.11f) * 0.3f;
        for (int r = 0; r < N; r++) {
            bias[r] = ((r & 1) ? 0.5f : -0.5f) * (float)((r % 7) + 1) * 0.2f;
            float acc = 0.0f;
            for (int b = 0; b < nb; b++) {
                float d = 0.01f + 0.002f * (float)((r + b) & 7);
                S[r * nb + b] = d;
                float bsum = 0.0f;
                for (int l = 0; l < 32; l++) {
                    int8_t q = (int8_t)(((r * 19 + b * 11 + l * 7) % 121) - 60);
                    W[(r * nb + b) * 32 + l] = q;
                    bsum += (float)q * x[b * 32 + l];
                }
                acc += d * bsum;
            }
            float v = acc * alpha + bias[r];
            ref[r] = v > 0.0f ? v : 0.0f;
        }
        const int8_t *Wp = W; const float *Sp = S, *xp = x, *bp = bias; float *yp = y;
        void *args[8] = { &Wp, &Sp, &xp, &bp, &yp, &N, &K, &alpha };
        launch_kernel(m, "custom_q8_warp_stride_epilogue", 4, 1, 1, 128, 1, 1, args, 8);
        float e1 = max_err(y, ref, N);
        /* Also test in-place aliased bias == y! */
        memcpy(y, bias, (size_t)N * 4);
        const float *bp_alias = y;
        void *args_al[8] = { &Wp, &Sp, &xp, &bp_alias, &yp, &N, &K, &alpha };
        launch_kernel(m, "custom_q8_warp_stride_epilogue", 4, 1, 1, 128, 1, 1, args_al, 8);
        float e2 = max_err(y, ref, N);
        printf("  %s: custom_q8_warp_stride_epilogue(disjoint=%.3e, alias=%.3e)\n",
               (e1 < 1e-4f && e2 < 1e-4f) ? "ok" : "FAIL", e1, e2);
        if (e1 >= 1e-4f || e2 >= 1e-4f) fails++;
        free(W); free(S); free(x); free(bias); free(y); free(ref);
    }
    /* 42. CUDA __dp4a intrinsic (ss, su, us, uu) */
    if (find_kernel(m, "custom_dp4a_basic")) {
        int n = 16;
        int a[16], b[16], out_s[48];
        unsigned int ua[16], ub[16], out_u[16];
        for (int i = 0; i < n; i++) {
            uint8_t a0 = (uint8_t)(i * 17 - 60), a1 = (uint8_t)(i * 29 + 10),
                    a2 = (uint8_t)(200 - i * 11), a3 = (uint8_t)(i * 7 - 100);
            uint8_t b0 = (uint8_t)(50 - i * 9), b1 = (uint8_t)(i * 13 - 80),
                    b2 = (uint8_t)(i * 5 + 120), b3 = (uint8_t)(250 - i * 19);
            uint32_t pa = (uint32_t)a0 | ((uint32_t)a1 << 8) | ((uint32_t)a2 << 16) | ((uint32_t)a3 << 24);
            uint32_t pb = (uint32_t)b0 | ((uint32_t)b1 << 8) | ((uint32_t)b2 << 16) | ((uint32_t)b3 << 24);
            a[i] = (int)pa; b[i] = (int)pb;
            ua[i] = pa; ub[i] = pb;
        }
        const int *ap = a, *bp = b; const unsigned int *uap = ua, *ubp = ub;
        int *osp = out_s; unsigned int *oup = out_u;
        void *args[7] = { &ap, &bp, &uap, &ubp, &osp, &oup, &n };
        launch_kernel(m, "custom_dp4a_basic", 1, 1, 1, 32, 1, 1, args, 7);
        int bad = 0;
        for (int i = 0; i < n; i++) {
            uint32_t pa = ua[i], pb = ub[i];
            int ss = 7, su = -3, us = 5; unsigned int uu = 11u;
            for (int k = 0; k < 4; k++) {
                int8_t sa = (int8_t)((pa >> (8 * k)) & 0xFFu);
                int8_t sb = (int8_t)((pb >> (8 * k)) & 0xFFu);
                uint8_t uav = (uint8_t)((pa >> (8 * k)) & 0xFFu);
                uint8_t ubv = (uint8_t)((pb >> (8 * k)) & 0xFFu);
                ss += (int)sa * (int)sb;
                su += (int)sa * (int)ubv;
                us += (int)uav * (int)sb;
                uu += (unsigned int)uav * (unsigned int)ubv;
            }
            if (out_s[3 * i + 0] != ss || out_s[3 * i + 1] != su ||
                out_s[3 * i + 2] != us || out_u[i] != uu)
                bad++;
        }
        printf("  %s: custom_dp4a_basic(ss/su/us/uu, n=16) bad=%d\n", bad == 0 ? "ok" : "FAIL", bad);
        if (bad) fails++;
    }
    /* 43. llama.cpp-style explicit __dp4a quantized GEMV (direct IME2 i8_q8x) */
    if (find_kernel(m, "custom_dp4a_q8_gemv")) {
        int N = 64, K = 512, nb = K / 32;
        int8_t *W = (int8_t *)aligned_alloc(64, (size_t)N * K);
        float *Sw = (float *)aligned_alloc(64, (size_t)N * nb * 4);
        int8_t *X = (int8_t *)aligned_alloc(64, (size_t)K);
        float *Sx = (float *)aligned_alloc(64, (size_t)nb * 4);
        float *bias = (float *)aligned_alloc(64, (size_t)N * 4);
        float *y = (float *)aligned_alloc(64, (size_t)N * 4);
        float *ref = (float *)malloc((size_t)N * 4);
        for (int b = 0; b < nb; b++) Sx[b] = 0.02f + 0.003f * (float)(b & 7);
        for (int i = 0; i < K; i++) X[i] = (int8_t)(((i * 13) % 121) - 60);
        for (int r = 0; r < N; r++) {
            bias[r] = 0.1f * (float)(r - 32);
            float acc = 0.0f;
            for (int b = 0; b < nb; b++) {
                float dw = 0.015f + 0.004f * (float)((r + b) & 7);
                Sw[r * nb + b] = dw;
                int isum = 0;
                for (int l = 0; l < 32; l++) {
                    int8_t q = (int8_t)(((r * 23 + b * 17 + l * 5) % 121) - 60);
                    W[(r * nb + b) * 32 + l] = q;
                    isum += (int)q * (int)X[b * 32 + l];
                }
                acc += dw * Sx[b] * (float)isum;
            }
            ref[r] = acc + bias[r];
        }
        const int *Wp = (const int *)W, *Xp = (const int *)X;
        const float *Swp = Sw, *Sxp = Sx, *bp = bias; float *yp = y;
        void *args[8] = { &Wp, &Swp, &Xp, &Sxp, &bp, &yp, &N, &K };
        launch_kernel(m, "custom_dp4a_q8_gemv", 2, 1, 1, 32, 1, 1, args, 8);
        float e = max_err(y, ref, N);
        printf("  %s: custom_dp4a_q8_gemv(64x512, explicit __dp4a+Sx+bias) max_err=%.3e\n",
               e < 2e-5f ? "ok" : "FAIL", e);
        if (e >= 2e-5f) fails++;
        free(W); free(Sw); free(X); free(Sx); free(bias); free(y); free(ref);
    }
    /* 44. Hand-written scalar int8_t x int8_t block-dot GEMV (no __dp4a -> IME2 i8_q8x) */
    if (find_kernel(m, "custom_i8_scalar_block_gemv")) {
        int N = 64, K = 512, nb = K / 32;
        int8_t *W = (int8_t *)aligned_alloc(64, (size_t)N * K);
        float *Sw = (float *)aligned_alloc(64, (size_t)N * nb * 4);
        int8_t *X = (int8_t *)aligned_alloc(64, (size_t)K);
        float *Sx = (float *)aligned_alloc(64, (size_t)nb * 4);
        float *y = (float *)aligned_alloc(64, (size_t)N * 4);
        float *ref = (float *)malloc((size_t)N * 4);
        for (int b = 0; b < nb; b++) Sx[b] = 0.025f + 0.004f * (float)(b & 7);
        for (int i = 0; i < K; i++) X[i] = (int8_t)(((i * 19 + 5) % 121) - 60);
        for (int r = 0; r < N; r++) {
            float acc = 0.0f;
            for (int b = 0; b < nb; b++) {
                float dw = 0.012f + 0.003f * (float)((r + b) & 7);
                Sw[r * nb + b] = dw;
                int isum = 0;
                for (int l = 0; l < 32; l++) {
                    int8_t q = (int8_t)(((r * 17 + b * 29 + l * 7) % 121) - 60);
                    W[(r * nb + b) * 32 + l] = q;
                    isum += (int)q * (int)X[b * 32 + l];
                }
                acc += dw * Sx[b] * (float)isum;
            }
            ref[r] = acc;
        }
        const int8_t *Wp = W, *Xp = X;
        const float *Swp = Sw, *Sxp = Sx; float *yp = y;
        void *args[7] = { &Wp, &Swp, &Xp, &Sxp, &yp, &N, &K };
        launch_kernel(m, "custom_i8_scalar_block_gemv", 2, 1, 1, 32, 1, 1, args, 7);
        float e = max_err(y, ref, N);
        printf("  %s: custom_i8_scalar_block_gemv(64x512, scalar i8x8) max_err=%.3e\n",
               e < 2e-5f ? "ok" : "FAIL", e);
        if (e >= 2e-5f) fails++;
        free(W); free(Sw); free(X); free(Sx); free(y); free(ref);
    }
    /* 45. Manually unrolled 4x __dp4a per 16-elem block (no inner for loop -> IME2 i8_q8x) */
    if (find_kernel(m, "custom_dp4a_unrolled_gemv")) {
        int N = 64, K = 512, nb = K / 16;
        int8_t *W = (int8_t *)aligned_alloc(64, (size_t)N * K);
        float *Sw = (float *)aligned_alloc(64, (size_t)N * nb * 4);
        int8_t *X = (int8_t *)aligned_alloc(64, (size_t)K);
        float *Sx = (float *)aligned_alloc(64, (size_t)nb * 4);
        float *y = (float *)aligned_alloc(64, (size_t)N * 4);
        float *ref = (float *)malloc((size_t)N * 4);
        for (int b = 0; b < nb; b++) Sx[b] = 0.018f + 0.002f * (float)(b & 7);
        for (int i = 0; i < K; i++) X[i] = (int8_t)(((i * 11 + 3) % 121) - 60);
        for (int r = 0; r < N; r++) {
            float acc = 0.0f;
            for (int b = 0; b < nb; b++) {
                float dw = 0.015f + 0.005f * (float)((r * 3 + b) & 7);
                Sw[r * nb + b] = dw;
                int isum = 0;
                for (int l = 0; l < 16; l++) {
                    int8_t q = (int8_t)(((r * 13 + b * 23 + l * 11) % 121) - 60);
                    W[(r * nb + b) * 16 + l] = q;
                    isum += (int)q * (int)X[b * 16 + l];
                }
                acc += dw * Sx[b] * (float)isum;
            }
            ref[r] = acc;
        }
        const int *Wp = (const int *)W, *Xp = (const int *)X;
        const float *Swp = Sw, *Sxp = Sx; float *yp = y;
        void *args[7] = { &Wp, &Swp, &Xp, &Sxp, &yp, &N, &K };
        launch_kernel(m, "custom_dp4a_unrolled_gemv", 2, 1, 1, 32, 1, 1, args, 7);
        float e = max_err(y, ref, N);
        printf("  %s: custom_dp4a_unrolled_gemv(64x512, 4x unrolled __dp4a) max_err=%.3e\n",
               e < 2e-5f ? "ok" : "FAIL", e);
        if (e >= 2e-5f) fails++;
        free(W); free(Sw); free(X); free(Sx); free(y); free(ref);
    }
    /* 46. Single flat loop scalar int8_t x int8_t GEMV (K=512 IME2 + K=500 fallback) */
    if (find_kernel(m, "custom_i8_flat_loop_gemv")) {
        int N = 64, ks[2] = { 512, 500 };
        float scale = 0.0025f;
        float e_both[2] = { 0.0f, 0.0f };
        for (int ki = 0; ki < 2; ki++) {
            int K = ks[ki];
            int8_t *W = (int8_t *)aligned_alloc(64, ((size_t)N * K + 63u) & ~63u);
            int8_t *X = (int8_t *)aligned_alloc(64, ((size_t)K + 63u) & ~63u);
            float *bias = (float *)aligned_alloc(64, (size_t)N * 4);
            float *y = (float *)aligned_alloc(64, (size_t)N * 4);
            float *ref = (float *)malloc((size_t)N * 4);
            for (int k = 0; k < K; k++) X[k] = (int8_t)(((k * 17 + 7) % 121) - 60);
            for (int r = 0; r < N; r++) {
                bias[r] = 0.25f * (float)(r - 32);
                int isum = 0;
                for (int k = 0; k < K; k++) {
                    int8_t q = (int8_t)(((r * 29 + k * 13) % 121) - 60);
                    W[(size_t)r * K + k] = q;
                    isum += (int)q * (int)X[k];
                }
                ref[r] = (float)isum * scale + bias[r];
            }
            const int8_t *Wp = W, *Xp = X; const float *bp = bias; float *yp = y;
            void *args[7] = { &Wp, &Xp, &bp, &yp, &N, &K, &scale };
            launch_kernel(m, "custom_i8_flat_loop_gemv", 2, 1, 1, 32, 1, 1, args, 7);
            e_both[ki] = max_err(y, ref, N);
            free(W); free(X); free(bias); free(y); free(ref);
        }
        printf("  %s: custom_i8_flat_loop_gemv(64x512=%.3e, 64x500=%.3e)\n",
               (e_both[0] < 2e-5f && e_both[1] < 2e-5f) ? "ok" : "FAIL", e_both[0], e_both[1]);
        if (e_both[0] >= 2e-5f || e_both[1] >= 2e-5f) fails++;
    }
    /* 47. Single flat warp-per-row __dp4a GEMV */
    if (find_kernel(m, "custom_dp4a_flat_warp_gemv")) {
        int N = 64, K = 512, K4 = K / 4;
        float scale = 0.0015f;
        int8_t *W = (int8_t *)aligned_alloc(64, (size_t)N * K);
        int8_t *X = (int8_t *)aligned_alloc(64, (size_t)K);
        float *y = (float *)aligned_alloc(64, (size_t)N * 4);
        float *ref = (float *)malloc((size_t)N * 4);
        for (int k = 0; k < K; k++) X[k] = (int8_t)(((k * 23 + 11) % 121) - 60);
        for (int r = 0; r < N; r++) {
            int isum = 0;
            for (int k = 0; k < K; k++) {
                int8_t q = (int8_t)(((r * 31 + k * 7) % 121) - 60);
                W[(size_t)r * K + k] = q;
                isum += (int)q * (int)X[k];
            }
            ref[r] = (float)isum * scale;
        }
        const int *Wp = (const int *)W, *Xp = (const int *)X; float *yp = y;
        void *args[6] = { &Wp, &Xp, &yp, &N, &K4, &scale };
        launch_kernel(m, "custom_dp4a_flat_warp_gemv", 16, 1, 1, 128, 1, 1, args, 6);
        float e = max_err(y, ref, N);
        printf("  %s: custom_dp4a_flat_warp_gemv(64x512, flat warp __dp4a) max_err=%.3e\n",
               e < 2e-5f ? "ok" : "FAIL", e);
        if (e >= 2e-5f) fails++;
        free(W); free(X); free(y); free(ref);
    }
    /* 48. P0-1: warp_mode with unit-stride loop must preserve 32x semantics */
    if (find_kernel(m, "custom_p0_1_warp_unit_loop")) {
        int N = 16, K = 128, nb = K / 32;
        int8_t *W = (int8_t *)aligned_alloc(64, (size_t)N * K);
        float *S = (float *)aligned_alloc(64, (size_t)N * nb * 4);
        float *x = (float *)aligned_alloc(64, (size_t)K * 4);
        float *y = (float *)aligned_alloc(64, (size_t)N * 4);
        float *ref = (float *)malloc((size_t)N * 4);
        for (int k = 0; k < K; k++) x[k] = sinf((float)k * 0.13f);
        for (int r = 0; r < N; r++) {
            float acc = 0.0f;
            for (int b = 0; b < nb; b++) {
                float d = 0.02f + 0.005f * (float)((r + b) & 3);
                S[r * nb + b] = d;
                for (int l = 0; l < 32; l++) {
                    int8_t q = (int8_t)(((r * 11 + b * 7 + l * 3) % 61) - 30);
                    W[(r * nb + b) * 32 + l] = q;
                    acc += d * (float)q * x[b * 32 + l];
                }
            }
            ref[r] = 32.0f * acc;
        }
        const int8_t *Wp = W; const float *Sp = S, *xp = x; float *yp = y;
        void *args[6] = { &Wp, &Sp, &xp, &yp, &N, &K };
        launch_kernel(m, "custom_p0_1_warp_unit_loop", 4, 1, 1, 128, 1, 1, args, 6);
        float e = max_err(y, ref, N);
        printf("  %s: P0-1 custom_p0_1_warp_unit_loop(32x semantics) max_err=%.3e\n",
               e < 1e-3f ? "ok" : "FAIL", e);
        if (e >= 1e-3f) fails++;
        free(W); free(S); free(x); free(y); free(ref);
    }
    /* 49. P0-2: mixed bsum (scaled) + direct acc (unscaled) must not cross-contaminate */
    if (find_kernel(m, "custom_p0_2_mixed_bsum_acc")) {
        int N = 64, K = 256, nb = K / 32;
        int8_t *W = (int8_t *)aligned_alloc(64, (size_t)N * K);
        float *S = (float *)aligned_alloc(64, (size_t)N * nb * 4);
        float *x = (float *)aligned_alloc(64, (size_t)K * 4);
        float *y = (float *)aligned_alloc(64, (size_t)N * 4);
        float *ref = (float *)malloc((size_t)N * 4);
        for (int k = 0; k < K; k++) x[k] = sinf((float)k * 0.09f) * 0.5f;
        for (int r = 0; r < N; r++) {
            float acc = 0.0f;
            for (int b = 0; b < nb; b++) {
                float d = 0.25f + 0.1f * (float)((r + b) & 7);
                S[r * nb + b] = d;
                float bsum = 0.0f;
                for (int l = 0; l < 16; l++) {
                    int8_t q0 = (int8_t)(((r * 13 + b * 7 + l * 5) % 81) - 40);
                    int8_t q1 = (int8_t)(((r * 17 + b * 3 + l * 9) % 81) - 40);
                    W[(r * nb + b) * 32 + l]      = q0;
                    W[(r * nb + b) * 32 + l + 16] = q1;
                    bsum += (float)q0 * x[b * 32 + l];
                    acc  += (float)q1 * x[b * 32 + l + 16];
                }
                acc += d * bsum;
            }
            ref[r] = acc;
        }
        const int8_t *Wp = W; const float *Sp = S, *xp = x; float *yp = y;
        void *args[6] = { &Wp, &Sp, &xp, &yp, &N, &K };
        launch_kernel(m, "custom_p0_2_mixed_bsum_acc", 2, 1, 1, 32, 1, 1, args, 6);
        float e = max_err(y, ref, N);
        printf("  %s: P0-2 custom_p0_2_mixed_bsum_acc(64x256) max_err=%.3e\n",
               e < 5e-5f ? "ok" : "FAIL", e);
        if (e >= 5e-5f) fails++;
        free(W); free(S); free(x); free(y); free(ref);
    }
    /* 50. P0-3: int64_t (v << 28) >> 28 is 36-bit signed (must NOT truncate to i4/i8!) */
    if (find_kernel(m, "custom_p0_3_i64_shift_range")) {
        int N = 64, K = 128;
        int *W = (int *)aligned_alloc(64, (size_t)N * K * 4);
        float *x = (float *)aligned_alloc(64, (size_t)K * 4);
        float *y = (float *)aligned_alloc(64, (size_t)N * 4);
        float *ref = (float *)malloc((size_t)N * 4);
        for (int k = 0; k < K; k++) x[k] = 0.5f + 0.01f * (float)k;
        for (int r = 0; r < N; r++) {
            float acc = 0.0f;
            for (int k = 0; k < K; k++) {
                int v = ((r * 37 + k * 53) % 1000) - 500; /* outside [-128, 127]! */
                W[r * K + k] = v;
                acc += (float)v * x[k];
            }
            ref[r] = acc;
        }
        const int *Wp = W; const float *xp = x; float *yp = y;
        void *args[5] = { &Wp, &xp, &yp, &N, &K };
        launch_kernel(m, "custom_p0_3_i64_shift_range", 2, 1, 1, 32, 1, 1, args, 5);
        float e = max_err(y, ref, N);
        printf("  %s: P0-3 custom_p0_3_i64_shift_range(no i4/i8 trunc) max_err=%.3e\n",
               e < 2e-2f ? "ok" : "FAIL", e);
        if (e >= 2e-2f) fails++;
        free(W); free(x); free(y); free(ref);
    }
    /* 51. P0-4: unrolled __dp4a reusing single local `int w` + post-decl scales */
    if (find_kernel(m, "custom_p0_4_unrolled_reuse_w")) {
        int N = 64, K = 512, nb = K / 16;
        int8_t *W = (int8_t *)aligned_alloc(64, (size_t)N * K);
        float *Sw = (float *)aligned_alloc(64, (size_t)N * nb * 4);
        int8_t *X = (int8_t *)aligned_alloc(64, (size_t)K);
        float *Sx = (float *)aligned_alloc(64, (size_t)nb * 4);
        float *y = (float *)aligned_alloc(64, (size_t)N * 4);
        float *ref = (float *)malloc((size_t)N * 4);
        for (int b = 0; b < nb; b++) Sx[b] = 0.02f + 0.003f * (float)(b & 7);
        for (int k = 0; k < K; k++) X[k] = (int8_t)(((k * 17 + 9) % 121) - 60);
        for (int r = 0; r < N; r++) {
            float acc = 0.0f;
            for (int b = 0; b < nb; b++) {
                float dw = 0.014f + 0.004f * (float)((r + b * 3) & 7);
                Sw[r * nb + b] = dw;
                int isum = 0;
                for (int l = 0; l < 16; l++) {
                    int8_t q = (int8_t)(((r * 23 + b * 13 + l * 7) % 121) - 60);
                    W[(r * nb + b) * 16 + l] = q;
                    isum += (int)q * (int)X[b * 16 + l];
                }
                acc += (dw * Sx[b]) * (float)isum;
            }
            ref[r] = acc;
        }
        const int *Wp = (const int *)W, *Xp = (const int *)X;
        const float *Swp = Sw, *Sxp = Sx; float *yp = y;
        void *args[7] = { &Wp, &Swp, &Xp, &Sxp, &yp, &N, &K };
        launch_kernel(m, "custom_p0_4_unrolled_reuse_w", 2, 1, 1, 32, 1, 1, args, 7);
        float e = max_err(y, ref, N);
        printf("  %s: P0-4 custom_p0_4_unrolled_reuse_w(reuse int w) max_err=%.3e\n",
               e < 2e-5f ? "ok" : "FAIL", e);
        if (e >= 2e-5f) fails++;
        free(W); free(Sw); free(X); free(Sx); free(y); free(ref);
    }
    /* 52. P0-5: __dp4a with block-local `float sx = Sx[b]; float ds = dw * sx;` */
    if (find_kernel(m, "custom_p0_5_dp4a_local_sx")) {
        int N = 64, K = 512, nb = K / 32;
        int8_t *W = (int8_t *)aligned_alloc(64, (size_t)N * K);
        float *Sw = (float *)aligned_alloc(64, (size_t)N * nb * 4);
        int8_t *X = (int8_t *)aligned_alloc(64, (size_t)K);
        float *Sx = (float *)aligned_alloc(64, (size_t)nb * 4);
        float *y = (float *)aligned_alloc(64, (size_t)N * 4);
        float *ref = (float *)malloc((size_t)N * 4);
        for (int b = 0; b < nb; b++) Sx[b] = 0.03f + 0.002f * (float)(b & 7);
        for (int k = 0; k < K; k++) X[k] = (int8_t)(((k * 13 + 7) % 121) - 60);
        for (int r = 0; r < N; r++) {
            float acc = 0.0f;
            for (int b = 0; b < nb; b++) {
                float dw = 0.011f + 0.005f * (float)((r * 5 + b) & 7);
                Sw[r * nb + b] = dw;
                int isum = 0;
                for (int l = 0; l < 32; l++) {
                    int8_t q = (int8_t)(((r * 19 + b * 29 + l * 3) % 121) - 60);
                    W[(r * nb + b) * 32 + l] = q;
                    isum += (int)q * (int)X[b * 32 + l];
                }
                acc += (dw * Sx[b]) * (float)isum;
            }
            ref[r] = acc;
        }
        const int *Wp = (const int *)W, *Xp = (const int *)X;
        const float *Swp = Sw, *Sxp = Sx; float *yp = y;
        void *args[7] = { &Wp, &Swp, &Xp, &Sxp, &yp, &N, &K };
        launch_kernel(m, "custom_p0_5_dp4a_local_sx", 2, 1, 1, 32, 1, 1, args, 7);
        float e = max_err(y, ref, N);
        printf("  %s: P0-5 custom_p0_5_dp4a_local_sx(local sx/ds) max_err=%.3e\n",
               e < 2e-5f ? "ok" : "FAIL", e);
        if (e >= 2e-5f) fails++;
        free(W); free(Sw); free(X); free(Sx); free(y); free(ref);
    }
    /* 53. P0-6a: N == 0, g == 0 post-guard div-by-zero safety + normal N=64, g=32 */
    if (find_kernel(m, "custom_p0_6a_n0_postguard")) {
        int N = 64, K = 256, g = 32, nb = K / g;
        int8_t *W = (int8_t *)aligned_alloc(64, (size_t)N * K);
        float *S = (float *)aligned_alloc(64, (size_t)N * nb * 4);
        float *x = (float *)aligned_alloc(64, (size_t)K * 4);
        float *y = (float *)aligned_alloc(64, (size_t)N * 4);
        float *ref = (float *)malloc((size_t)N * 4);
        for (int k = 0; k < K; k++) x[k] = sinf((float)k * 0.07f);
        for (int r = 0; r < N; r++) {
            float acc = 0.0f;
            for (int b = 0; b < nb; b++) {
                float d = 0.02f + 0.005f * (float)((r + b) & 3);
                S[r * nb + b] = d;
                for (int l = 0; l < 32; l++) {
                    int8_t q = (int8_t)(((r * 17 + b * 11 + l * 5) % 81) - 40);
                    W[(r * nb + b) * 32 + l] = q;
                    acc += d * (float)q * x[b * 32 + l];
                }
            }
            ref[r] = acc;
        }
        /* First test N == 0, g == 0, NULL ptrs (would trap on div-by-0 if hoisted before guard!) */
        const int8_t *W0 = NULL; const float *S0 = NULL, *x0 = NULL; float *y0 = NULL;
        int N0 = 0, K0 = 256, g0 = 0;
        void *args0[7] = { &W0, &S0, &x0, &y0, &N0, &K0, &g0 };
        launch_kernel(m, "custom_p0_6a_n0_postguard", 1, 1, 1, 32, 1, 1, args0, 7);
        const int8_t *Wp = W; const float *Sp = S, *xp = x; float *yp = y;
        void *args[7] = { &Wp, &Sp, &xp, &yp, &N, &K, &g };
        launch_kernel(m, "custom_p0_6a_n0_postguard", 2, 1, 1, 32, 1, 1, args, 7);
        float e = max_err(y, ref, N);
        printf("  %s: P0-6a custom_p0_6a_n0_postguard(N=0/g=0 safe, N=64 err=%.3e)\n",
               e < 2e-5f ? "ok" : "FAIL", e);
        if (e >= 2e-5f) fails++;
        free(W); free(S); free(x); free(y); free(ref);
    }
    /* 54. P0-6b: mutated `off += 32` inside main_for must stay per-row */
    if (find_kernel(m, "custom_p0_6b_mut_shared")) {
        int N = 64, K = 256, nb = K / 32;
        int8_t *W = (int8_t *)aligned_alloc(64, (size_t)N * K);
        float *S = (float *)aligned_alloc(64, (size_t)N * nb * 4);
        float *x = (float *)aligned_alloc(64, (size_t)K * 4);
        float *y = (float *)aligned_alloc(64, (size_t)N * 4);
        float *ref = (float *)malloc((size_t)N * 4);
        for (int k = 0; k < K; k++) x[k] = sinf((float)k * 0.11f);
        for (int r = 0; r < N; r++) {
            float acc = 0.0f;
            for (int b = 0; b < nb; b++) {
                float d = 0.02f + 0.004f * (float)((r + b) & 7);
                S[r * nb + b] = d;
                for (int l = 0; l < 32; l++) {
                    int8_t q = (int8_t)(((r * 7 + b * 13 + l * 9) % 81) - 40);
                    W[(r * nb + b) * 32 + l] = q;
                    acc += d * (float)q * x[b * 32 + l];
                }
            }
            ref[r] = acc;
        }
        const int8_t *Wp = W; const float *Sp = S, *xp = x; float *yp = y;
        void *args[6] = { &Wp, &Sp, &xp, &yp, &N, &K };
        launch_kernel(m, "custom_p0_6b_mut_shared", 2, 1, 1, 32, 1, 1, args, 6);
        float e = max_err(y, ref, N);
        printf("  %s: P0-6b custom_p0_6b_mut_shared(mut off+=32 per-row) max_err=%.3e\n",
               e < 2e-5f ? "ok" : "FAIL", e);
        if (e >= 2e-5f) fails++;
        free(W); free(S); free(x); free(y); free(ref);
    }
    /* 55a. P1-2: exact >2^24 int32 flat dot (no 24-bit float roundtrip truncation!) */
    if (find_kernel(m, "custom_p1_2_i32_exact_gt24")) {
        int N = 64, K = 2048;
        int base = 33032000;
        int8_t *W = (int8_t *)aligned_alloc(64, (size_t)N * K);
        int8_t *X = (int8_t *)aligned_alloc(64, (size_t)K);
        float *y = (float *)aligned_alloc(64, (size_t)N * 4);
        float *ref = (float *)malloc((size_t)N * 4);
        for (int k = 0; k < K; k++) X[k] = 127;
        for (int r = 0; r < N; r++) {
            int isum = 0;
            for (int k = 0; k < K; k++) {
                int8_t q = (k == 0) ? (int8_t)(127 - (r & 1)) : 127;
                W[(size_t)r * K + k] = q;
                isum += (int)q * (int)X[k];
            }
            /* isum = 33,032,192 (even) or 33,032,065 (odd > 2^24!): float roundtrip would be off by 1.0! */
            ref[r] = (float)(isum - base);
        }
        const int8_t *Wp = W, *Xp = X; float *yp = y;
        void *args[6] = { &Wp, &Xp, &yp, &N, &K, &base };
        launch_kernel(m, "custom_p1_2_i32_exact_gt24", 2, 1, 1, 32, 1, 1, args, 6);
        float e = max_err(y, ref, N);
        printf("  %s: P1-2 custom_p1_2_i32_exact_gt24(isum>2^24 exact) max_err=%.3e\n",
               e == 0.0f ? "ok" : "FAIL", e);
        if (e != 0.0f) fails++;
        free(W); free(X); free(y); free(ref);
    }
    /* 55b. P1-3: 4-way factored bsum[4] (q6k_gemv style a0..a3) */
    if (find_kernel(m, "custom_p1_3_multi_bsum4")) {
        int N = 64, K = 512, nb = K / 128;
        int8_t *W = (int8_t *)aligned_alloc(64, (size_t)N * K);
        float *S = (float *)aligned_alloc(64, (size_t)N * nb * 4 * 4);
        float *x = (float *)aligned_alloc(64, (size_t)K * 4);
        float *y = (float *)aligned_alloc(64, (size_t)N * 4);
        float *ref = (float *)malloc((size_t)N * 4);
        for (int k = 0; k < K; k++) x[k] = sinf((float)k * 0.07f) * 0.4f;
        for (int r = 0; r < N; r++) {
            float acc = 0.0f;
            for (int b = 0; b < nb; b++) {
                float *sb = S + ((size_t)r * nb + b) * 4;
                for (int s = 0; s < 4; s++) sb[s] = 0.01f + 0.004f * (float)((r + b * 3 + s) & 7);
                float a[4] = { 0, 0, 0, 0 };
                for (int l = 0; l < 32; l++) {
                    for (int s = 0; s < 4; s++) {
                        int8_t q = (int8_t)(((r * 19 + b * 11 + s * 7 + l * 5) % 121) - 60);
                        W[((size_t)r * nb + b) * 128 + s * 32 + l] = q;
                        a[s] += (float)q * x[b * 128 + s * 32 + l];
                    }
                }
                for (int s = 0; s < 4; s++) acc += sb[s] * a[s];
            }
            ref[r] = acc;
        }
        const int8_t *Wp = W; const float *Sp = S, *xp = x; float *yp = y;
        void *args[6] = { &Wp, &Sp, &xp, &yp, &N, &K };
        launch_kernel(m, "custom_p1_3_multi_bsum4", 2, 1, 1, 32, 1, 1, args, 6);
        float e = max_err(y, ref, N);
        printf("  %s: P1-3 custom_p1_3_multi_bsum4(4-way bsum) max_err=%.3e\n",
               e < 2e-5f ? "ok" : "FAIL", e);
        if (e >= 2e-5f) fails++;
        free(W); free(S); free(x); free(y); free(ref);
    }
    /* 56. Non-const weight pointer safety: must skip IME2 tile cache & match RVV exactly */
    if (find_kernel(m, "custom_nonconst_w_nocache")) {
        int N = 64, K = 256, nb = K / 32;
        int8_t *W = (int8_t *)aligned_alloc(64, (size_t)N * K);
        float *S = (float *)aligned_alloc(64, (size_t)N * nb * 4);
        float *x = (float *)aligned_alloc(64, (size_t)K * 4);
        float *y = (float *)aligned_alloc(64, (size_t)N * 4);
        float *ref = (float *)malloc((size_t)N * 4);
        for (int k = 0; k < K; k++) x[k] = cosf((float)k * 0.09f) * 0.5f;
        for (int r = 0; r < N; r++) {
            float acc = 0.0f;
            for (int b = 0; b < nb; b++) {
                float sc = 0.02f + 0.005f * (float)((r + b) & 7);
                S[(size_t)r * nb + b] = sc;
                for (int l = 0; l < 32; l++) {
                    int8_t q = (int8_t)(((r * 13 + b * 7 + l * 3) % 101) - 50);
                    W[((size_t)r * nb + b) * 32 + l] = q;
                    acc += sc * (float)q * x[b * 32 + l];
                }
            }
            ref[r] = acc;
        }
        int8_t *Wp = W; const float *Sp = S, *xp = x; float *yp = y;
        void *args[6] = { &Wp, &Sp, &xp, &yp, &N, &K };
        launch_kernel(m, "custom_nonconst_w_nocache", 2, 1, 1, 32, 1, 1, args, 6);
        float e = max_err(y, ref, N);
        printf("  %s: #56 custom_nonconst_w_nocache(non-const W -> RVV) max_err=%.3e\n",
               e < 2e-5f ? "ok" : "FAIL", e);
        if (e >= 2e-5f) fails++;
        free(W); free(S); free(x); free(y); free(ref);
    }
    return fails ? -1 : 0;
}

static int run_bench(rv_mod *m, const char *kname, int iters)
{
    if (!strcmp(kname, "vec_add")) {
        int n = 65536;
        float *a = (float *)aligned_alloc(64, (size_t)n * 4);
        float *b = (float *)aligned_alloc(64, (size_t)n * 4);
        float *c = (float *)aligned_alloc(64, (size_t)n * 4);
        for (int i = 0; i < n; i++) { a[i] = 1.0f; b[i] = 2.0f; }
        const float *ap = a, *bp = b; float *cp = c;
        void *args[4] = { &ap, &bp, &cp, &n };
        for (int it = 0; it < iters; it++) launch_kernel(m, "vec_add", 64, 1, 1, 256, 1, 1, args, 4);
        free(a); free(b); free(c);
        return 0;
    }
    if (!strcmp(kname, "silu_mul")) {
        int n = 65536;
        float *a = (float *)aligned_alloc(64, (size_t)n * 4);
        float *b = (float *)aligned_alloc(64, (size_t)n * 4);
        float *y = (float *)aligned_alloc(64, (size_t)n * 4);
        for (int i = 0; i < n; i++) { a[i] = 0.5f; b[i] = 0.25f; }
        const float *ap = a, *bp = b; float *yp = y;
        void *args[4] = { &ap, &bp, &yp, &n };
        for (int it = 0; it < iters; it++) launch_kernel(m, "silu_mul", 256, 1, 1, 256, 1, 1, args, 4);
        free(a); free(b); free(y);
        return 0;
    }
    if (!strcmp(kname, "gelu")) {
        int n = 65536;
        float *a = (float *)aligned_alloc(64, (size_t)n * 4);
        for (int i = 0; i < n; i++) a[i] = 0.5f;
        float *ap = a;
        void *args[2] = { &ap, &n };
        for (int it = 0; it < iters; it++) launch_kernel(m, "gelu", 256, 1, 1, 256, 1, 1, args, 2);
        free(a);
        return 0;
    }
    if (!strcmp(kname, "rmsnorm")) {
        int rows = 32, cols = 2048; float eps = 1e-5f;
        float *x = (float *)aligned_alloc(64, (size_t)rows * cols * 4);
        float *w = (float *)aligned_alloc(64, (size_t)cols * 4);
        float *y = (float *)aligned_alloc(64, (size_t)rows * cols * 4);
        for (int i = 0; i < rows * cols; i++) x[i] = 0.5f;
        for (int i = 0; i < cols; i++) w[i] = 1.0f;
        const float *xp = x, *wp = w; float *yp = y;
        void *args[6] = { &xp, &wp, &yp, &rows, &cols, &eps };
        for (int it = 0; it < iters; it++) launch_kernel(m, "rmsnorm", (uint32_t)rows, 1, 1, 256, 1, 1, args, 6);
        free(x); free(w); free(y);
        return 0;
    }
    if (!strcmp(kname, "layernorm")) {
        int rows = 32, cols = 2048; float eps = 1e-5f;
        float *x = (float *)aligned_alloc(64, (size_t)rows * cols * 4);
        float *g = (float *)aligned_alloc(64, (size_t)cols * 4);
        float *b = (float *)aligned_alloc(64, (size_t)cols * 4);
        float *y = (float *)aligned_alloc(64, (size_t)rows * cols * 4);
        for (int i = 0; i < rows * cols; i++) x[i] = 0.5f;
        for (int i = 0; i < cols; i++) { g[i] = 1.0f; b[i] = 0.0f; }
        const float *xp = x, *gp = g, *bp = b; float *yp = y;
        void *args[7] = { &xp, &gp, &bp, &yp, &rows, &cols, &eps };
        for (int it = 0; it < iters; it++) launch_kernel(m, "layernorm", (uint32_t)rows, 1, 1, 256, 1, 1, args, 7);
        free(x); free(g); free(b); free(y);
        return 0;
    }
    if (!strcmp(kname, "softmax")) {
        int rows = 32, cols = 2048;
        float *x = (float *)aligned_alloc(64, (size_t)rows * cols * 4);
        float *y = (float *)aligned_alloc(64, (size_t)rows * cols * 4);
        for (int i = 0; i < rows * cols; i++) x[i] = (float)(i & 15) * 0.1f;
        const float *xp = x; float *yp = y;
        void *args[4] = { &xp, &yp, &rows, &cols };
        for (int it = 0; it < iters; it++) launch_kernel(m, "softmax", (uint32_t)rows, 1, 1, 256, 1, 1, args, 4);
        free(x); free(y);
        return 0;
    }
    if (!strcmp(kname, "rope")) {
        int rows = 32, cols = 128, heads = 8, pos0 = 17; float base = 10000.0f;
        float *x = (float *)aligned_alloc(64, (size_t)rows * cols * 4);
        for (int i = 0; i < rows * cols; i++) x[i] = 0.5f;
        float *xp = x;
        void *args[6] = { &xp, &rows, &cols, &heads, &pos0, &base };
        for (int it = 0; it < iters; it++) launch_kernel(m, "rope", 16, 1, 1, 128, 1, 1, args, 6);
        free(x);
        return 0;
    }
    if (!strcmp(kname, "gemm")) {
        int M = 64, N = 64, K = 128;
        float *A = (float *)aligned_alloc(64, (size_t)M * K * 4);
        float *B = (float *)aligned_alloc(64, (size_t)K * N * 4);
        float *C = (float *)aligned_alloc(64, (size_t)M * N * 4);
        for (int i = 0; i < M * K; i++) A[i] = 0.5f;
        for (int i = 0; i < K * N; i++) B[i] = 0.25f;
        const float *Ap = A, *Bp = B, *bias = NULL; float *Cp = C;
        void *args[7] = { &Ap, &Bp, &bias, &Cp, &M, &N, &K };
        for (int it = 0; it < iters; it++) launch_kernel(m, "gemm", 16, 1, 1, 256, 1, 1, args, 7);
        free(A); free(B); free(C);
        return 0;
    }
    if (!strcmp(kname, "gemv")) {
        int rows = 64, cols = 512;
        float *A = (float *)aligned_alloc(64, (size_t)rows * cols * 4);
        float *x = (float *)aligned_alloc(64, (size_t)cols * 4);
        float *y = (float *)aligned_alloc(64, (size_t)rows * 4);
        for (int i = 0; i < rows * cols; i++) A[i] = 0.1f;
        for (int i = 0; i < cols; i++) x[i] = 0.2f;
        const float *Ap = A, *xp = x, *bias = NULL; float *yp = y;
        void *args[6] = { &Ap, &xp, &bias, &yp, &rows, &cols };
        for (int it = 0; it < iters; it++) launch_kernel(m, "gemv", 16, 1, 1, 128, 1, 1, args, 6);
        free(A); free(x); free(y);
        return 0;
    }
    if (!strcmp(kname, "argmax_f32")) {
        int n = 32768;
        float *x = (float *)aligned_alloc(64, (size_t)n * 4);
        int out = 0;
        for (int i = 0; i < n; i++) x[i] = (float)(i & 255) * 0.01f;
        const float *xp = x; int *op = &out;
        void *args[3] = { &xp, &n, &op };
        for (int it = 0; it < iters; it++) launch_kernel(m, "argmax_f32", 1, 1, 1, 1024, 1, 1, args, 3);
        free(x);
        return 0;
    }
    if (!strcmp(kname, "attention_decode")) {
        int heads = 8, hd = 64, plen = 256, maxpos = 256; float scale = 0.125f;
        float *q = (float *)aligned_alloc(64, (size_t)heads * hd * 4);
        float *K = (float *)aligned_alloc(64, (size_t)maxpos * heads * hd * 4);
        float *V = (float *)aligned_alloc(64, (size_t)maxpos * heads * hd * 4);
        float *o = (float *)aligned_alloc(64, (size_t)heads * hd * 4);
        for (int i = 0; i < heads * hd; i++) q[i] = 0.25f;
        for (int i = 0; i < maxpos * heads * hd; i++) { K[i] = 0.1f; V[i] = 0.2f; }
        const float *qp = q, *Kp = K, *Vp = V; float *op = o;
        void *args[9] = { &qp, &Kp, &Vp, &op, &heads, &hd, &plen, &maxpos, &scale };
        for (int it = 0; it < iters; it++) launch_kernel(m, "attention_decode", (uint32_t)heads, 1, 1, 128, 1, 1, args, 9);
        free(q); free(K); free(V); free(o);
        return 0;
    }
    if (!strcmp(kname, "attention_decode_gqa") || !strcmp(kname, "attention_decode_gqa3")) {
        int heads = 8, kv_heads = 2, hd = 64, plen = 256, maxpos = 256; float scale = 0.125f;
        float *q = (float *)aligned_alloc(64, (size_t)heads * hd * 4);
        float *K = (float *)aligned_alloc(64, (size_t)maxpos * kv_heads * hd * 4);
        float *V = (float *)aligned_alloc(64, (size_t)maxpos * kv_heads * hd * 4);
        float *o = (float *)aligned_alloc(64, (size_t)heads * hd * 4);
        for (int i = 0; i < heads * hd; i++) q[i] = 0.25f;
        for (int i = 0; i < maxpos * kv_heads * hd; i++) { K[i] = 0.1f; V[i] = 0.2f; }
        const float *qp = q, *Kp = K, *Vp = V; float *op = o;
        void *args[10] = { &qp, &Kp, &Vp, &op, &heads, &kv_heads, &hd, &plen, &maxpos, &scale };
        uint32_t gx = !strcmp(kname, "attention_decode_gqa3") ? (uint32_t)kv_heads : (uint32_t)heads;
        for (int it = 0; it < iters; it++) launch_kernel(m, kname, gx, 1, 1, 128, 1, 1, args, 10);
        free(q); free(K); free(V); free(o);
        return 0;
    }
    if (!strcmp(kname, "attention_decode_gqa_rows")) {
        int T = 4, heads = 8, kv_heads = 2, hd = 64, plen = 256, maxpos = 260; float scale = 0.125f;
        float *q = (float *)aligned_alloc(64, (size_t)T * heads * hd * 4);
        float *K = (float *)aligned_alloc(64, (size_t)maxpos * kv_heads * hd * 4);
        float *V = (float *)aligned_alloc(64, (size_t)maxpos * kv_heads * hd * 4);
        float *o = (float *)aligned_alloc(64, (size_t)T * heads * hd * 4);
        for (int i = 0; i < T * heads * hd; i++) q[i] = 0.25f;
        for (int i = 0; i < maxpos * kv_heads * hd; i++) { K[i] = 0.1f; V[i] = 0.2f; }
        const float *qp = q, *Kp = K, *Vp = V; float *op = o;
        void *args[10] = { &qp, &Kp, &Vp, &op, &heads, &kv_heads, &hd, &plen, &maxpos, &scale };
        for (int it = 0; it < iters; it++) launch_kernel(m, "attention_decode_gqa_rows", (uint32_t)(T * heads), 1, 1, 128, 1, 1, args, 10);
        free(q); free(K); free(V); free(o);
        return 0;
    }
    if (!strcmp(kname, "q4k_gemv") || !strcmp(kname, "q6k_gemv") ||
        !strcmp(kname, "q4_0_gemv") || !strcmp(kname, "q8_0_gemv")) {
        int N = 256, K = 1024;
        size_t rb = !strcmp(kname, "q4k_gemv") ? (size_t)(K / 256) * 144 :
                    !strcmp(kname, "q6k_gemv") ? (size_t)(K / 256) * 210 :
                    !strcmp(kname, "q4_0_gemv") ? (size_t)(K / 32) * 18 :
                                                  (size_t)(K / 32) * 34;
        uint8_t *W = (uint8_t *)aligned_alloc(64, ((size_t)N * rb + 63) & ~(size_t)63);
        float *x = (float *)aligned_alloc(64, (size_t)K * 4);
        float *y = (float *)aligned_alloc(64, (size_t)N * 4);
        memset(W, 0x38, (size_t)N * rb);
        for (int i = 0; i < K; i++) x[i] = 0.01f * (float)(i & 15);
        const uint8_t *Wp = W; const float *xp = x; float *yp = y;
        void *args[5] = { &Wp, &xp, &yp, &N, &K };
        for (int it = 0; it < iters; it++) launch_kernel(m, kname, 4, 1, 1, 64, 1, 1, args, 5);
        free(W); free(x); free(y);
        return 0;
    }
    if (!strcmp(kname, "custom_tiled_gemm_2d")) {
        int M = 64, N = 64, K = 64;
        float *A = (float *)aligned_alloc(64, (size_t)M * K * 4);
        float *B = (float *)aligned_alloc(64, (size_t)K * N * 4);
        float *C = (float *)aligned_alloc(64, (size_t)M * N * 4);
        for (int i = 0; i < M * K; i++) A[i] = 0.5f;
        for (int i = 0; i < K * N; i++) B[i] = 0.25f;
        const float *Ap = A, *Bp = B; float *Cp = C;
        void *args[6] = { &Ap, &Bp, &Cp, &M, &N, &K };
        for (int it = 0; it < iters; it++) launch_kernel(m, "custom_tiled_gemm_2d", 4, 4, 1, 16, 16, 1, args, 6);
        free(A); free(B); free(C);
        return 0;
    }
    if (!strcmp(kname, "gdn_step")) {
        int T = 1, Hk = 16, Hv = 16, S = 128;
        int C = (2 * Hk + Hv) * S; float eps = 1e-6f;
        float *qkv = (float *)aligned_alloc(64, (size_t)T * C * 4);
        float *alpha = (float *)aligned_alloc(64, (size_t)T * Hv * 4);
        float *beta = (float *)aligned_alloc(64, (size_t)T * Hv * 4);
        float *dt = (float *)aligned_alloc(64, (size_t)Hv * 4);
        float *a = (float *)aligned_alloc(64, (size_t)Hv * 4);
        float *st = (float *)aligned_alloc(64, (size_t)Hv * S * S * 4);
        float *out = (float *)aligned_alloc(64, (size_t)T * Hv * S * 4);
        float *snap = NULL;
        memset(qkv, 0, (size_t)T * C * 4); memset(st, 0, (size_t)Hv * S * S * 4);
        for (int i = 0; i < Hv; i++) { alpha[i] = 0.1f; beta[i] = 0.2f; dt[i] = 0.1f; a[i] = -0.2f; }
        const float *qp = qkv, *alp = alpha, *bep = beta, *dtp = dt, *ap = a;
        float *stp = st, *op = out, *snp = snap;
        void *args[13] = { &qp, &alp, &bep, &dtp, &ap, &stp, &op, &snp, &T, &Hk, &Hv, &S, &eps };
        for (int it = 0; it < iters; it++) launch_kernel(m, "gdn_step", 16, 1, 1, 128, 1, 1, args, 13);
        free(qkv); free(alpha); free(beta); free(dt); free(a); free(st); free(out);
        return 0;
    }
    if (!strcmp(kname, "custom_warp_online_attn")) {
        int heads = 8, hd = 64, plen = 256; float scale = 0.125f;
        float *q = (float *)aligned_alloc(64, (size_t)heads * hd * 4);
        float *K = (float *)aligned_alloc(64, (size_t)plen * heads * hd * 4);
        float *V = (float *)aligned_alloc(64, (size_t)plen * heads * hd * 4);
        float *o = (float *)aligned_alloc(64, (size_t)heads * hd * 4);
        for (int i = 0; i < heads * hd; i++) q[i] = 0.25f;
        for (int i = 0; i < plen * heads * hd; i++) { K[i] = 0.1f; V[i] = 0.2f; }
        const float *qp = q, *Kp = K, *Vp = V; float *op = o;
        void *args[8] = { &qp, &Kp, &Vp, &op, &heads, &hd, &plen, &scale };
        for (int it = 0; it < iters; it++) launch_kernel(m, "custom_warp_online_attn", (uint32_t)heads, 1, 1, 128, 1, 1, args, 8);
        free(q); free(K); free(V); free(o);
        return 0;
    }
    if (!strcmp(kname, "custom_strided_qdot")) {
        int N = 256, K = 1024, nb = K / 32;
        int8_t *W = (int8_t *)aligned_alloc(64, (size_t)N * K);
        float *S = (float *)aligned_alloc(64, (size_t)N * nb * 4);
        float *x = (float *)aligned_alloc(64, (size_t)K * 4);
        float *y = (float *)aligned_alloc(64, (size_t)N * 4);
        memset(W, 3, (size_t)N * K);
        for (int i = 0; i < N * nb; i++) S[i] = 0.02f;
        for (int i = 0; i < K; i++) x[i] = 0.01f * (float)(i & 15);
        const int8_t *Wp = W; const float *Sp = S, *xp = x; float *yp = y;
        void *args[6] = { &Wp, &Sp, &xp, &yp, &N, &K };
        for (int it = 0; it < iters; it++) launch_kernel(m, "custom_strided_qdot", 4, 1, 1, 64, 1, 1, args, 6);
        free(W); free(S); free(x); free(y);
        return 0;
    }
    fprintf(stderr, "unknown bench kernel: %s\n", kname);
    return -1;
}

static int check_quant_suite(rv_mod *m)
{
    int fails = 0;
    /* 1. q6k_gemv(4x256) */
    if (find_kernel(m, "q6k_gemv")) {
        int N = 4, K = 256;
        uint8_t W[4 * 210];
        float x[256], y[4], ref[4];
        for (int r = 0; r < N; r++) {
            uint8_t *blk = W + r * 210;
            for (int i = 0; i < 128; i++) blk[i] = (uint8_t)((r * 29 + i * 7) & 0xFF);
            for (int i = 0; i < 64; i++) blk[128 + i] = (uint8_t)((r * 17 + i * 11) & 0xFF);
            for (int i = 0; i < 16; i++) blk[192 + i] = (uint8_t)(int8_t)((r + i) - 8);
            blk[208] = 0x00; blk[209] = 0x38; /* d = 0.5 */
        }
        for (int i = 0; i < K; i++) x[i] = sinf((float)i * 0.07f);
        for (int r = 0; r < N; r++) {
            const uint8_t *blk = W + r * 210;
            float acc = 0.0f;
            for (int n = 0; n < 256; n += 128) {
                const uint8_t *ql = blk + n / 2, *qh = blk + 128 + n / 4;
                const int8_t *sc = (const int8_t *)(blk + 192) + n / 16;
                for (int l = 0; l < 32; l++) {
                    int is = l / 16;
                    int q0 = ((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                    int q1 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                    int q2 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                    int q3 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                    acc += 0.5f * ((float)sc[is] * q0 * x[n + l]
                                 + (float)sc[is + 2] * q1 * x[n + l + 32]
                                 + (float)sc[is + 4] * q2 * x[n + l + 64]
                                 + (float)sc[is + 6] * q3 * x[n + l + 96]);
                }
            }
            ref[r] = acc;
        }
        const uint8_t *Wp = W; const float *xp = x; float *yp = y;
        void *args[5] = { &Wp, &xp, &yp, &N, &K };
        launch_kernel(m, "q6k_gemv", 1, 1, 1, 4, 1, 1, args, 5);
        float e = max_err(y, ref, N);
        printf("  %s: q6k_gemv(4x256, Zfh+RVV) max_err=%.3e\n", e < 1e-3f ? "ok" : "FAIL", e);
        if (e >= 1e-3f) fails++;
    }
    /* 2. q4_0_gemv(16x256) + q4_0_row(row=3, K=256) */
    if (find_kernel(m, "q4_0_gemv") && find_kernel(m, "q4_0_row")) {
        int N = 16, K = 256, nb = K / 32;
        uint8_t W[16 * 8 * 18];
        float x[256], y[16], ref[16], row_got[256], row_ref[256];
        for (int r = 0; r < N; r++) {
            for (int b = 0; b < nb; b++) {
                uint8_t *blk = W + (r * nb + b) * 18;
                blk[0] = 0x00; blk[1] = (b & 1) ? 0x34 : 0x38; /* 0.25 or 0.5 */
                for (int l = 0; l < 16; l++)
                    blk[2 + l] = (uint8_t)((r * 19 + b * 7 + l * 13) & 0xFF);
            }
        }
        for (int i = 0; i < K; i++) x[i] = cosf((float)i * 0.09f);
        for (int r = 0; r < N; r++) {
            float acc = 0.0f;
            for (int b = 0; b < nb; b++) {
                const uint8_t *blk = W + (r * nb + b) * 18;
                float d = (b & 1) ? 0.25f : 0.5f;
                for (int l = 0; l < 16; l++) {
                    float w0 = d * (float)((int)(blk[2 + l] & 0xFu) - 8);
                    float w1 = d * (float)((int)(blk[2 + l] >> 4) - 8);
                    acc += w0 * x[b * 32 + l] + w1 * x[b * 32 + l + 16];
                    if (r == 3) { row_ref[b * 32 + l] = w0; row_ref[b * 32 + l + 16] = w1; }
                }
            }
            ref[r] = acc;
        }
        const uint8_t *Wp = W; const float *xp = x; float *yp = y, *rp = row_got;
        void *args[5] = { &Wp, &xp, &yp, &N, &K };
        launch_kernel(m, "q4_0_gemv", 1, 1, 1, 16, 1, 1, args, 5);
        float e1 = max_err(y, ref, N);
        int row = 3;
        void *rargs[4] = { &Wp, &rp, &row, &K };
        launch_kernel(m, "q4_0_row", 1, 1, 1, 32, 1, 1, rargs, 4);
        float e2 = max_err(row_got, row_ref, K);
        printf("  %s: q4_0_gemv(16x256)+q4_0_row(Zfh+RVV) max_err=%.3e/%.3e\n",
               (e1 < 1e-4f && e2 < 1e-6f) ? "ok" : "FAIL", e1, e2);
        if (e1 >= 1e-4f || e2 >= 1e-6f) fails++;
    }
    /* 3. q8_0_gemv(16x256) + q8_0_row(row=5, K=256) */
    if (find_kernel(m, "q8_0_gemv") && find_kernel(m, "q8_0_row")) {
        int N = 16, K = 256, nb = K / 32;
        uint8_t W[16 * 8 * 34];
        float x[256], y[16], ref[16], row_got[256], row_ref[256];
        for (int r = 0; r < N; r++) {
            for (int b = 0; b < nb; b++) {
                uint8_t *blk = W + (r * nb + b) * 34;
                blk[0] = 0x00; blk[1] = (b & 1) ? 0x34 : 0x38; /* 0.25 or 0.5 */
                for (int l = 0; l < 32; l++)
                    blk[2 + l] = (uint8_t)(int8_t)(((r * 13 + b * 5 + l * 7) % 127) - 63);
            }
        }
        for (int i = 0; i < K; i++) x[i] = sinf((float)i * 0.11f);
        for (int r = 0; r < N; r++) {
            float acc = 0.0f;
            for (int b = 0; b < nb; b++) {
                const uint8_t *blk = W + (r * nb + b) * 34;
                float d = (b & 1) ? 0.25f : 0.5f;
                const int8_t *qs = (const int8_t *)(blk + 2);
                for (int l = 0; l < 32; l++) {
                    float w = d * (float)qs[l];
                    acc += w * x[b * 32 + l];
                    if (r == 5) row_ref[b * 32 + l] = w;
                }
            }
            ref[r] = acc;
        }
        const uint8_t *Wp = W; const float *xp = x; float *yp = y, *rp = row_got;
        void *args[5] = { &Wp, &xp, &yp, &N, &K };
        launch_kernel(m, "q8_0_gemv", 1, 1, 1, 16, 1, 1, args, 5);
        float e1 = max_err(y, ref, N);
        int row = 5;
        void *rargs[4] = { &Wp, &rp, &row, &K };
        launch_kernel(m, "q8_0_row", 1, 1, 1, 32, 1, 1, rargs, 4);
        float e2 = max_err(row_got, row_ref, K);
        printf("  %s: q8_0_gemv(16x256)+q8_0_row(Zfh+RVV) max_err=%.3e/%.3e\n",
               (e1 < 1e-3f && e2 < 1e-6f) ? "ok" : "FAIL", e1, e2);
        if (e1 >= 1e-3f || e2 >= 1e-6f) fails++;
    }
    return fails ? -1 : 0;
}

static int check_large_intdot_and_qwen3_attn(rv_mod *m)
{
    int fails = 0;
    /* 1. Qwen3-0.6B shape: attention_decode_gqa3(heads=16, kv=8, G=2, hd=128, plen=35) */
    {
        int heads = 16, kv_heads = 8, hd = 128, plen = 35, maxpos = 64;
        float scale = 1.0f / sqrtf((float)hd);
        float *q = (float *)aligned_alloc(64, (size_t)heads * hd * 4);
        float *K = (float *)aligned_alloc(64, (size_t)maxpos * kv_heads * hd * 4);
        float *V = (float *)aligned_alloc(64, (size_t)maxpos * kv_heads * hd * 4);
        float *out = (float *)aligned_alloc(64, (size_t)heads * hd * 4);
        float *ref = (float *)malloc((size_t)heads * hd * 4);
        for (int i = 0; i < heads * hd; i++) q[i] = sinf((float)i * 0.031f);
        for (int i = 0; i < maxpos * kv_heads * hd; i++) {
            K[i] = cosf((float)i * 0.017f) * 0.5f;
            V[i] = sinf((float)i * 0.023f) * 0.7f;
        }
        for (int h = 0; h < heads; h++) {
            int kvh = h * kv_heads / heads;
            float sc[64], mx = -1e30f;
            for (int p = 0; p < plen; p++) {
                float s = 0.0f;
                for (int d = 0; d < hd; d++) s += K[((size_t)p * kv_heads + kvh) * hd + d] * q[h * hd + d];
                sc[p] = s * scale;
                if (sc[p] > mx) mx = sc[p];
            }
            float sum = 0.0f;
            for (int p = 0; p < plen; p++) { sc[p] = expf(sc[p] - mx); sum += sc[p]; }
            for (int d = 0; d < hd; d++) {
                float a = 0.0f;
                for (int p = 0; p < plen; p++) a += (sc[p] / sum) * V[((size_t)p * kv_heads + kvh) * hd + d];
                ref[h * hd + d] = a;
            }
        }
        const float *qp = q, *Kp = K, *Vp = V; float *op = out;
        void *args[10] = { &qp, &Kp, &Vp, &op, &heads, &kv_heads, &hd, &plen, &maxpos, &scale };
        launch_kernel(m, "attention_decode_gqa3", (uint32_t)kv_heads, 1, 1, 512, 1, 1, args, 10);
        float e = max_err(out, ref, heads * hd);
        printf("  %s: attention_decode_gqa3(16/8x128, Qwen3 G=2) max_err=%.3e\n",
               e < 1e-5f ? "ok" : "FAIL", e);
        if (e >= 1e-5f) fails++;
        free(q); free(K); free(V); free(out); free(ref);
    }

    /* 2. Large (64x1024) quantized GEMV exercising on-the-fly Q8_0 + RVV int8 dot-product */
    {
        int N = 64, K = 1024;
        float *x = (float *)aligned_alloc(64, (size_t)K * 4);
        float *y = (float *)aligned_alloc(64, (size_t)N * 4);
        float *ref = (float *)malloc((size_t)N * 4);
        for (int i = 0; i < K; i++) x[i] = sinf((float)i * 0.07f) * 1.3f + 0.1f * cosf((float)i * 0.13f);
        /* q8_0_gemv (64x1024) */
        {
            int nb = K / 32; size_t rb = (size_t)nb * 34u;
            uint8_t *W = (uint8_t *)malloc((size_t)N * rb);
            for (int r = 0; r < N; r++) {
                float acc = 0.0f;
                for (int b = 0; b < nb; b++) {
                    uint8_t *blk = W + (size_t)r * rb + (size_t)b * 34u;
                    uint16_t dh = f32_to_f16(0.02f + 0.005f * (float)((r + b) & 7));
                    blk[0] = (uint8_t)(dh & 0xFF); blk[1] = (uint8_t)(dh >> 8);
                    float d = f16_to_f32(dh);
                    for (int l = 0; l < 32; l++) {
                        int8_t qv = (int8_t)(((r * 17 + b * 31 + l * 7) % 241) - 120);
                        blk[2 + l] = (uint8_t)qv;
                        acc += d * (float)qv * x[b * 32 + l];
                    }
                }
                ref[r] = acc;
            }
            const uint8_t *Wp = W; const float *xp = x; float *yp = y;
            void *args[5] = { &Wp, &xp, &yp, &N, &K };
            launch_kernel(m, "q8_0_gemv", 4, 1, 1, 256, 1, 1, args, 5);
            float e = max_err(y, ref, N), mref = 1.0f;
            for (int r = 0; r < N; r++) if (fabsf(ref[r]) > mref) mref = fabsf(ref[r]);
            float rel = e / mref;
            printf("  %s: q8_0_gemv(64x1024, RVV i8-dot) max_err=%.3e (rel=%.3e)\n",
                   rel < 1e-2f ? "ok" : "FAIL", e, rel);
            if (rel >= 1e-2f) fails++;
            free(W);
        }
        /* q4_0_gemv (64x1024) */
        {
            int nb = K / 32; size_t rb = (size_t)nb * 18u;
            uint8_t *W = (uint8_t *)malloc((size_t)N * rb);
            for (int r = 0; r < N; r++) {
                float acc = 0.0f;
                for (int b = 0; b < nb; b++) {
                    uint8_t *blk = W + (size_t)r * rb + (size_t)b * 18u;
                    uint16_t dh = f32_to_f16(0.05f + 0.01f * (float)((r + b) & 7));
                    blk[0] = (uint8_t)(dh & 0xFF); blk[1] = (uint8_t)(dh >> 8);
                    float d = f16_to_f32(dh);
                    for (int l = 0; l < 16; l++) {
                        int lo = (r * 5 + b * 11 + l * 3) & 15;
                        int hi = (r * 7 + b * 13 + l * 5 + 1) & 15;
                        blk[2 + l] = (uint8_t)(lo | (hi << 4));
                        acc += d * (float)(lo - 8) * x[b * 32 + l];
                        acc += d * (float)(hi - 8) * x[b * 32 + 16 + l];
                    }
                }
                ref[r] = acc;
            }
            const uint8_t *Wp = W; const float *xp = x; float *yp = y;
            void *args[5] = { &Wp, &xp, &yp, &N, &K };
            launch_kernel(m, "q4_0_gemv", 4, 1, 1, 256, 1, 1, args, 5);
            float e = max_err(y, ref, N), mref = 1.0f;
            for (int r = 0; r < N; r++) if (fabsf(ref[r]) > mref) mref = fabsf(ref[r]);
            float rel = e / mref;
            printf("  %s: q4_0_gemv(64x1024, RVV i8-dot) max_err=%.3e (rel=%.3e)\n",
                   rel < 2e-2f ? "ok" : "FAIL", e, rel);
            if (rel >= 2e-2f) fails++;
            free(W);
        }
        /* q4k_gemv (64x1024) */
        {
            int nb = K / 256; size_t rb = (size_t)nb * 144u;
            uint8_t *W = (uint8_t *)malloc((size_t)N * rb);
            for (int r = 0; r < N; r++) {
                float acc = 0.0f;
                for (int b = 0; b < nb; b++) {
                    uint8_t *blk = W + (size_t)r * rb + (size_t)b * 144u;
                    uint16_t dh = f32_to_f16(0.03f + 0.005f * (float)((r + b) & 3));
                    uint16_t dmh = f32_to_f16(0.01f + 0.002f * (float)((r + b) & 3));
                    blk[0] = (uint8_t)(dh & 0xFF); blk[1] = (uint8_t)(dh >> 8);
                    blk[2] = (uint8_t)(dmh & 0xFF); blk[3] = (uint8_t)(dmh >> 8);
                    for (int i = 0; i < 12; i++) blk[4 + i] = (uint8_t)((r * 13 + b * 7 + i * 19 + 5) & 0xFF);
                    for (int i = 0; i < 128; i++) blk[16 + i] = (uint8_t)((r * 29 + b * 17 + i * 11) & 0xFF);
                    float d = f16_to_f32(dh), dmin = f16_to_f32(dmh);
                    const uint8_t *sc = blk + 4;
                    for (int j = 0; j < 8; j++) {
                        uint32_t su, mu;
                        if (j < 4) { su = sc[j] & 63u; mu = sc[j + 4] & 63u; }
                        else { su = (sc[j + 4] & 15u) | ((sc[j - 4] >> 6) << 4); mu = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4); }
                        float ds = d * (float)su, mm = dmin * (float)mu;
                        const uint8_t *q = blk + 16 + (j >> 1) * 32;
                        const float *xj = x + b * 256 + j * 32;
                        for (int l = 0; l < 32; l++) {
                            int v = (j & 1) ? (q[l] >> 4) : (q[l] & 0xF);
                            acc += (ds * (float)v - mm) * xj[l];
                        }
                    }
                }
                ref[r] = acc;
            }
            const uint8_t *Wp = W; const float *xp = x; float *yp = y;
            void *args[5] = { &Wp, &xp, &yp, &N, &K };
            launch_kernel(m, "q4k_gemv", 4, 1, 1, 256, 1, 1, args, 5);
            float e = max_err(y, ref, N), mref = 1.0f;
            for (int r = 0; r < N; r++) if (fabsf(ref[r]) > mref) mref = fabsf(ref[r]);
            float rel = e / mref;
            printf("  %s: q4k_gemv(64x1024, RVV i8-dot) max_err=%.3e (rel=%.3e)\n",
                   rel < 1e-2f ? "ok" : "FAIL", e, rel);
            if (rel >= 1e-2f) fails++;
            free(W);
        }
        /* q5k_gemv (64x1024 + invalid-K early-return guard) */
        if (find_kernel(m, "q5k_gemv")) {
            int nb = K / 256; size_t rb = (size_t)nb * 176u;
            uint8_t *W = (uint8_t *)malloc((size_t)N * rb);
            for (int r = 0; r < N; r++) {
                float acc = 0.0f;
                for (int b = 0; b < nb; b++) {
                    uint8_t *blk = W + (size_t)r * rb + (size_t)b * 176u;
                    uint16_t dh = f32_to_f16(0.025f + 0.004f * (float)((r + b) & 3));
                    uint16_t dmh = f32_to_f16(0.01f + 0.002f * (float)((r + b) & 3));
                    blk[0] = (uint8_t)(dh & 0xFF); blk[1] = (uint8_t)(dh >> 8);
                    blk[2] = (uint8_t)(dmh & 0xFF); blk[3] = (uint8_t)(dmh >> 8);
                    for (int i = 0; i < 12; i++) blk[4 + i] = (uint8_t)((r * 13 + b * 7 + i * 19 + 5) & 0xFF);
                    for (int i = 0; i < 32; i++) blk[16 + i] = (uint8_t)((r * 17 + b * 23 + i * 31 + 3) & 0xFF);
                    for (int i = 0; i < 128; i++) blk[48 + i] = (uint8_t)((r * 29 + b * 17 + i * 11) & 0xFF);
                    float d = f16_to_f32(dh), dmin = f16_to_f32(dmh);
                    const uint8_t *sc = blk + 4, *qh = blk + 16;
                    for (int j = 0; j < 8; j++) {
                        uint32_t su, mu;
                        if (j < 4) { su = sc[j] & 63u; mu = sc[j + 4] & 63u; }
                        else { su = (sc[j + 4] & 15u) | ((sc[j - 4] >> 6) << 4); mu = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4); }
                        float ds = d * (float)su, mm = dmin * (float)mu;
                        const uint8_t *q = blk + 48 + (j >> 1) * 32;
                        const float *xj = x + b * 256 + j * 32;
                        for (int l = 0; l < 32; l++) {
                            int v = ((j & 1) ? (q[l] >> 4) : (q[l] & 0xF)) | (((qh[l] >> j) & 1) << 4);
                            acc += (ds * (float)v - mm) * xj[l];
                        }
                    }
                }
                ref[r] = acc;
            }
            const uint8_t *Wp = W; const float *xp = x; float *yp = y;
            void *args[5] = { &Wp, &xp, &yp, &N, &K };
            launch_kernel(m, "q5k_gemv", 4, 1, 1, 256, 1, 1, args, 5);
            float e = max_err(y, ref, N), mref = 1.0f;
            for (int r = 0; r < N; r++) if (fabsf(ref[r]) > mref) mref = fabsf(ref[r]);
            float rel = e / mref;
            /* Also verify invalid K (not multiple of 256) returns early without overwriting y */
            int badK = 100, guard_ok = 1;
            y[0] = 777.0f;
            void *bargs[5] = { &Wp, &xp, &yp, &N, &badK };
            launch_kernel(m, "q5k_gemv", 1, 1, 1, 32, 1, 1, bargs, 5);
            if (y[0] != 777.0f) guard_ok = 0;
            printf("  %s: q5k_gemv(64x1024, RVV i8-dot, guard=%d) max_err=%.3e (rel=%.3e)\n",
                   (rel < 1e-2f && guard_ok) ? "ok" : "FAIL", guard_ok, e, rel);
            if (rel >= 1e-2f || !guard_ok) fails++;
            free(W);
        }
        /* q6k_gemv (64x1024) */
        {
            int nb = K / 256; size_t rb = (size_t)nb * 210u;
            uint8_t *W = (uint8_t *)malloc((size_t)N * rb);
            for (int r = 0; r < N; r++) {
                float acc = 0.0f;
                for (int b = 0; b < nb; b++) {
                    uint8_t *blk = W + (size_t)r * rb + (size_t)b * 210u;
                    for (int i = 0; i < 128; i++) blk[i] = (uint8_t)((r * 19 + b * 23 + i * 7) & 0xFF);
                    for (int i = 0; i < 64; i++)  blk[128 + i] = (uint8_t)((r * 11 + b * 13 + i * 5) & 0xFF);
                    for (int i = 0; i < 16; i++)  blk[192 + i] = (uint8_t)(int8_t)(((r * 3 + b * 5 + i * 7) % 41) - 20);
                    uint16_t dh = f32_to_f16(0.02f + 0.004f * (float)((r + b) & 3));
                    blk[208] = (uint8_t)(dh & 0xFF); blk[209] = (uint8_t)(dh >> 8);
                    float d = f16_to_f32(dh);
                    const uint8_t *ql = blk, *qh = blk + 128;
                    const int8_t *sc = (const int8_t *)(blk + 192);
                    for (int n = 0; n < 256; n += 128) {
                        for (int l = 0; l < 32; l++) {
                            int is = l / 16;
                            int q1 = (int)((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                            int q2 = (int)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                            int q3 = (int)((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                            int q4 = (int)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                            acc += d * (float)sc[is + 0] * (float)q1 * x[b * 256 + n + l + 0];
                            acc += d * (float)sc[is + 2] * (float)q2 * x[b * 256 + n + l + 32];
                            acc += d * (float)sc[is + 4] * (float)q3 * x[b * 256 + n + l + 64];
                            acc += d * (float)sc[is + 6] * (float)q4 * x[b * 256 + n + l + 96];
                        }
                        ql += 64; qh += 32; sc += 8;
                    }
                }
                ref[r] = acc;
            }
            const uint8_t *Wp = W; const float *xp = x; float *yp = y;
            void *args[5] = { &Wp, &xp, &yp, &N, &K };
            launch_kernel(m, "q6k_gemv", 4, 1, 1, 256, 1, 1, args, 5);
            float e = max_err(y, ref, N), mref = 1.0f;
            for (int r = 0; r < N; r++) if (fabsf(ref[r]) > mref) mref = fabsf(ref[r]);
            float rel = e / mref;
            printf("  %s: q6k_gemv(64x1024, RVV i8-dot) max_err=%.3e (rel=%.3e)\n",
                   rel < 1e-2f ? "ok" : "FAIL", e, rel);
            if (rel >= 1e-2f) fails++;
            free(W);
        }
        free(x); free(y); free(ref);
    }
    return fails;
}

int main(int argc, char **argv)
{
    size_t sz = 0;
    uint8_t *img;
    rv_mod m;
    int fails = 0;

    if (argc < 2) {
        fprintf(stderr, "usage: verify_rv <ops.kfatbin | ops.rvk> [--bench <kernel> <iters>]\n");
        return 2;
    }
    img = slurp(argv[1], &sz);
    if (!img) return 1;
    if (rv_mod_load(&m, img, sz) != 0) { free(img); return 1; }

    if (argc >= 4 && !strcmp(argv[2], "--bench")) {
        int iters = (argc >= 5) ? atoi(argv[4]) : 5;
        int rc = run_bench(&m, argv[3], iters);
        rv_mod_unload(&m);
        free(img);
        return rc != 0 ? 1 : 0;
    }

    printf("verify_rv: loading %s\n", argv[1]);

    if (find_kernel(&m, "vec_add")) {
        if (check_vec_add(&m, 1024, 0) != 0) fails++;
        if (check_vec_add(&m, 517, 1) != 0) fails++;
    }
    if (find_kernel(&m, "vec_mul")) {
        if (check_elemwise(&m) != 0) fails++;
        if (check_gemm_gemv(&m) != 0) fails++;
        if (check_rope(&m) != 0) fails++;
        if (check_q4k_gemv(&m) != 0) fails++;
        if (check_quant_suite(&m) != 0) fails++;
        if (check_iq4nl_gemv(&m) != 0) fails++;
    }
    if (find_kernel(&m, "rmsnorm")) {
        if (check_rmsnorm_suite(&m) != 0) fails++;
        if (check_gemv_warp(&m) != 0) fails++;
        if (check_argmax(&m) != 0) fails++;
        if (check_attention_suite(&m) != 0) fails++;
        if (check_large_intdot_and_qwen3_attn(&m) != 0) fails++;
        if (check_extra_ops(&m) != 0) fails++;
    }
    if (find_kernel(&m, "custom_axpby_silu")) {
        if (check_custom_suite(&m) != 0) fails++;
    }

    rv_mod_unload(&m);
    free(img);
    if (fails) {
        printf("verify_rv: %d CHECK(S) FAILED\n", fails);
        return 1;
    }
    printf("ALL RV64+RVV EXECUTION CHECKS PASSED\n");
    return 0;
}
