/*
 * test_sim_image.c - tests of the host sim image glue
 * kuda/backends/sim_host/sim_image_host.c (DESIGN 1.2) and its fill mode
 * (KUDA_SIM_FILL_TWINS=1).  Built and run by tests/run.sh, twice:
 *
 *   default          linked with the real twins table (ops/sim_kernels.c)
 *   -DSIMIMG_SYNTHETIC linked with the core and the glue only; this file
 *                    then provides kuda_sim_module_ops: synthetic twins with
 *                    padding layouts, invalid descriptors, a duplicate, a
 *                    zero-parameter kernel and more twins than any image
 *                    leaves room for (the table-full path).
 *
 * usage: test_sim_image <work dir> <image>...
 *   Every image is checked in strict mode (variable unset, or any value but
 *   "1") and in fill mode.  The expected fill-mode table and the expected
 *   stderr line are computed here from the documented rules, independently
 *   of the glue; filled entries are compared with the entries the core
 *   itself builds for a descriptor module of the same twins
 *   (kuModuleLoadData), and filled twins are really launched and compared
 *   with a direct call of the twin.  Garbage images and unload/reload cycles
 *   use the first image.  Scratch files go to <work dir>.
 *   An image may also be an nvcc fatbin or a kfatbin container: the core
 *   unwraps those itself (module.c) for the device's compute capability,
 *   which the glue's device model reports as sm_87.  For ELF images and for
 *   the sm_87 entry of a container (picked with the core's own fatbin /
 *   kfatbin selection helpers) the strict table is compared with a parse
 *   of those bytes that does not go through the glue.
 *   Drop mode (KUDA_SIM_DROP_UNTWINNED=1): the expected table is the strict
 *   table without the kernels that have no twin, in the same order, and the
 *   expected stderr line is computed from the documented rule.
 *
 * Last line: "test_sim_image(<real|synthetic>): N passed, M failed";
 * exit status 0 iff M is 0.
 */
#include "internal.h"
#include "cubin.h"
#include "fatbin.h"
#include "kfatbin.h"
#include <kuda.h>
#include <kuda_sim.h>
#include "kuda_sim_shim.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <fcntl.h>

#ifdef SIMIMG_SYNTHETIC
#define BUILD_NAME "synthetic"
#else
#define BUILD_NAME "real"
#endif

static int npass, nfail;
#define CHECK(c, ...) do { if (c) npass++; else { nfail++; \
    printf("FAIL %s:%d ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)

static const char *workdir;

/* Compute capability the glue's device model reports (sim_image_host.c
 * KUDA_SIM_HOST_SM); containers are unwrapped for it. */
#define KUDA_SIM_HOST_SM_EXPECT 87

/* ---- stderr capture --------------------------------------------------- */
static char errbuf[1 << 16];
static int errfd = -1;
static int saved_fd = -1;

static void cap_begin(void)
{
    fflush(stderr);
    if (errfd < 0) {
        char path[4096];
        snprintf(path, sizeof(path), "%s/stderr.%s.cap", workdir, BUILD_NAME);
        errfd = open(path, O_RDWR | O_CREAT | O_TRUNC, 0600);
        if (errfd < 0) {
            perror(path);
            exit(2);
        }
    }
    if (ftruncate(errfd, 0)) {}
    lseek(errfd, 0, SEEK_SET);
    saved_fd = dup(2);
    dup2(errfd, 2);
}

static const char *cap_end(void)
{
    fflush(stderr);
    dup2(saved_fd, 2);
    close(saved_fd);
    off_t n = lseek(errfd, 0, SEEK_END);
    if (n < 0)
        n = 0;
    if ((size_t)n >= sizeof(errbuf))
        n = sizeof(errbuf) - 1;
    lseek(errfd, 0, SEEK_SET);
    ssize_t r = read(errfd, errbuf, (size_t)n);
    errbuf[r > 0 ? r : 0] = 0;
    return errbuf;
}

#ifdef SIMIMG_SYNTHETIC
/* ---- synthetic twins table ------------------------------------------- */
static unsigned char got_c;
static unsigned short got_s;
static int got_i;
static unsigned long long got_p;
static double got_d[2];
static int got_tail;
static int pad_calls, zero_calls;

static void inv_pad(const void *pp)
{
    /* natural alignment: 1@0 2@2 4@4 8@8 16@16 4@32, window 36 bytes */
    const unsigned char *p = pp;
    memcpy(&got_c, p + 0, 1);
    memcpy(&got_s, p + 2, 2);
    memcpy(&got_i, p + 4, 4);
    memcpy(&got_p, p + 8, 8);
    memcpy(got_d, p + 16, 16);
    memcpy(&got_tail, p + 32, 4);
    pad_calls++;
}

static void inv_axpy(const void *pp)
{
    /* (float *y, const float *x, float a, int n): 8@0 8@8 4@16 4@20 */
    const unsigned char *p = pp;
    float *y;
    const float *x;
    float a;
    int n;
    memcpy(&y, p, 8);
    memcpy(&x, p + 8, 8);
    memcpy(&a, p + 16, 4);
    memcpy(&n, p + 20, 4);
    int i = (int)(kuda_sim_blockIdx.x * kuda_sim_blockDim.x + kuda_sim_threadIdx.x);
    if (i < n)
        y[i] += a * x[i];
}

static void inv_nop(const void *pp) { (void)pp; }
static void inv_zero(const void *pp) { (void)pp; zero_calls++; }

#define D(i) { "simimg_dummy_" #i, 2, { 8, 4 }, inv_nop, 0 },
static const struct kuda_sim_kernel table[] = {
    { "simimg_pad", 6, { 1, 2, 4, 8, 16, 4 }, inv_pad, KUDA_SIM_KERNEL_WHOLE_LAUNCH },
    { "simimg_axpy", 4, { 8, 8, 4, 4 }, inv_axpy, 0 },
    { "simimg_axpy", 4, { 8, 8, 4, 4 }, inv_axpy, 0 },  /* duplicate */
    { "simimg_bad", 2, { 8, 3 }, inv_nop, 0 },          /* invalid size */
    { "simimg_noinv", 1, { 8 }, NULL, 0 },              /* no invoker */
    { "simimg_zero", 0, { 0 }, inv_zero, 0 },           /* no parameters */
    /* more twins than any image leaves room for: the tail is not filled */
    D(00) D(01) D(02) D(03) D(04) D(05) D(06) D(07) D(08) D(09)
    D(10) D(11) D(12) D(13) D(14) D(15) D(16) D(17) D(18) D(19)
    D(20) D(21) D(22) D(23) D(24) D(25) D(26) D(27) D(28) D(29)
    D(30) D(31) D(32) D(33) D(34) D(35) D(36) D(37) D(38) D(39)
    D(40) D(41) D(42) D(43) D(44) D(45) D(46) D(47) D(48) D(49)
    D(50) D(51) D(52) D(53) D(54) D(55) D(56) D(57) D(58) D(59)
    D(60) D(61) D(62) D(63) D(64) D(65) D(66) D(67) D(68) D(69)
    /* no name: the glue skips it.  Last, because backend_sim.c's launch
     * lookup compares names without that check. */
    { NULL, 1, { 8 }, inv_nop, 0 },
};
const struct kuda_sim_module kuda_sim_module_ops = {
    KUDA_SIM_MODULE_MAGIC, sizeof(table) / sizeof(table[0]), table
};
#endif

/* ---- helpers ---------------------------------------------------------- */
static int has(CUmodule m, const char *name)
{
    CUfunction f;
    return kuModuleGetFunction(&f, m, name) == KUDA_SUCCESS;
}

static int table_has(const struct kuda_kernel_info *k, int n, const char *name)
{
    for (int i = 0; i < n; i++)
        if (strcmp(k[i].name, name) == 0)
            return 1;
    return 0;
}

static const struct kuda_sim_kernel *twin_by_name(const char *name)
{
    const struct kuda_sim_module *sm = &kuda_sim_module_ops;
    for (unsigned t = 0; t < sm->nkernels; t++)
        if (sm->kernels[t].name && strcmp(sm->kernels[t].name, name) == 0)
            return &sm->kernels[t];
    return NULL;
}

/* The glue's documented rule for a twin it may fill: the descriptor
 * module_load_sim accepts, plus a name that fits a kernel entry. */
static int twin_valid(const struct kuda_sim_kernel *sk)
{
    if (!sk->name || !sk->invoke || sk->nparams > KUDA_SIM_MAX_PARAMS ||
        sk->nparams > KUDA_MAX_PARAMS)
        return 0;
    size_t len = strlen(sk->name);
    if (len == 0 || len >= KUDA_NAME_MAX)
        return 0;
    for (unsigned p = 0; p < sk->nparams; p++) {
        unsigned sz = sk->param_size[p];
        if (sz == 0 || sz > 16 || (sz & (sz - 1)))
            return 0;
    }
    return 1;
}

/* Packs args into buf with natural alignment (the twin invokers' layout);
 * returns the packed size. */
static size_t pack_natural(unsigned char *buf, const struct kuda_sim_kernel *sk,
                           void **args)
{
    size_t off = 0;
    for (unsigned p = 0; p < sk->nparams; p++) {
        unsigned sz = sk->param_size[p];
        off = (off + sz - 1) / sz * sz;
        memcpy(buf + off, args[p], sz);
        off += sz;
    }
    return off;
}

/* Calls the twin directly, the way the sim harness schedules it. */
static void direct_call(const struct kuda_sim_kernel *sk, void **args,
                        unsigned grid, unsigned block)
{
    unsigned char buf[KUDA_SIM_MAX_PARAMS * 16];
    memset(buf, 0, sizeof(buf));
    pack_natural(buf, sk, args);
    kuda_sim_gridDim.x = grid;
    kuda_sim_gridDim.y = kuda_sim_gridDim.z = 1;
    kuda_sim_blockDim.x = block;
    kuda_sim_blockDim.y = kuda_sim_blockDim.z = 1;
    kuda_sim_blockIdx.y = kuda_sim_blockIdx.z = 0;
    kuda_sim_threadIdx.y = kuda_sim_threadIdx.z = 0;
    if (sk->flags & KUDA_SIM_KERNEL_WHOLE_LAUNCH) {
        kuda_sim_blockIdx.x = kuda_sim_threadIdx.x = 0;
        sk->invoke(buf);
        return;
    }
    for (unsigned b = 0; b < grid; b++)
        for (unsigned t = 0; t < block; t++) {
            kuda_sim_blockIdx.x = b;
            kuda_sim_threadIdx.x = t;
            sk->invoke(buf);
        }
}

static int load_mode(CUmodule *m, const char *path, const char *env, const char **err)
{
    if (env)
        setenv("KUDA_SIM_FILL_TWINS", env, 1);
    else
        unsetenv("KUDA_SIM_FILL_TWINS");
    cap_begin();
    int r = kuModuleLoad(m, path);
    *err = cap_end();
    return r;
}

static unsigned char *read_file(const char *path, size_t *n)
{
    FILE *f = fopen(path, "rb");
    if (!f)
        return NULL;
    unsigned char *b = NULL;
    long len = -1;
    if (fseek(f, 0, SEEK_END) == 0)
        len = ftell(f);
    if (len > 0 && fseek(f, 0, SEEK_SET) == 0) {
        b = malloc((size_t)len);
        if (b && fread(b, 1, (size_t)len, f) != (size_t)len) {
            free(b);
            b = NULL;
        }
    }
    fclose(f);
    *n = b ? (size_t)len : 0;
    return b;
}

static int write_file(const char *path, const void *b, size_t n)
{
    FILE *f = fopen(path, "wb");
    if (!f)
        return -1;
    size_t w = fwrite(b, 1, n, f);
    return (fclose(f) == 0 && w == n) ? 0 : -1;
}

static void cat(char *dst, size_t cap, const char *s)
{
    size_t l = strlen(dst);
    if (l + 1 < cap)
        snprintf(dst + l, cap - l, "%s", s);
}

/* ---- real launches of filled twins ------------------------------------ */
#ifndef SIMIMG_SYNTHETIC
/* vadd(a, b, c) (no bounds check: exactly N threads) and
 * vec_add(a, b, c, n): when fill mode appended it (entry index >= n_img),
 * launched through the filled entry and compared with a direct twin call on
 * host buffers and with c = a + b.  Returns 1 when it launched. */
static int launch_vector_add(CUmodule m, int n_img, const char *name)
{
    const struct kuda_sim_kernel *sk = twin_by_name(name);
    CUfunction f;
    if (!sk || kuModuleGetFunction(&f, m, name) != KUDA_SUCCESS ||
        f->kernel < &m->kernels[n_img])
        return 0;
    enum { N = 1000, BLK = 125 };   /* vadd: exactly N threads */
    static float ha[N], hb[N], hc[N], dc_direct[N];
    for (int i = 0; i < N; i++) {
        ha[i] = (float)i * 0.5f - 7.0f;
        hb[i] = 2.0f * (float)i + 1.0f;
        hc[i] = -1.0f;
        dc_direct[i] = -1.0f;
    }
    CUdeviceptr da, db, dc;
    int ok = kuMemAlloc(&da, sizeof(ha)) == KUDA_SUCCESS &&
             kuMemAlloc(&db, sizeof(hb)) == KUDA_SUCCESS &&
             kuMemAlloc(&dc, sizeof(hc)) == KUDA_SUCCESS;
    CHECK(ok, "%s: kuMemAlloc", name);
    if (!ok)
        return 0;
    kuMemcpyHtoD(da, ha, sizeof(ha));
    kuMemcpyHtoD(db, hb, sizeof(hb));
    kuMemcpyHtoD(dc, hc, sizeof(hc));
    int n = N;
    void *args[] = { &da, &db, &dc, &n };
    CHECK(kuLaunchKernel(f, N / BLK, 1, 1, BLK, 1, 1, 0, NULL, args, NULL) == KUDA_SUCCESS,
          "launch filled %s", name);
    CHECK(kuCtxSynchronize() == KUDA_SUCCESS, "%s: synchronize", name);
    kuMemcpyDtoH(hc, dc, sizeof(hc));

    float *pa = ha, *pb = hb, *pc = dc_direct;
    void *hargs[] = { &pa, &pb, &pc, &n };
    direct_call(sk, hargs, N / BLK, BLK);
    int same = memcmp(hc, dc_direct, sizeof(hc)) == 0, right = 1;
    for (int i = 0; i < N; i++)
        if (hc[i] != ha[i] + hb[i])
            right = 0;
    CHECK(same, "%s: filled launch differs from the direct twin call", name);
    CHECK(right, "%s: filled launch result is not a + b", name);
    printf("  launched filled twin %s: %s\n", name, same && right ? "same as the direct twin call" : "WRONG");
    kuMemFree(da);
    kuMemFree(db);
    kuMemFree(dc);
    return 1;
}
#endif

#ifdef SIMIMG_SYNTHETIC
/* Launches the filled synthetic twins that exist in m; returns the count. */
static int launch_synthetic(CUmodule m)
{
    int launched = 0;
    CUfunction f;
    if (kuModuleGetFunction(&f, m, "simimg_pad") == KUDA_SUCCESS) {
        unsigned char c = 0xab;
        unsigned short s = 0xbeef;
        int i = -123456;
        unsigned long long p = 0x1122334455667788ull;
        double d[2] = { 3.25, -7.5 };
        int tail = 77;
        void *args[] = { &c, &s, &i, &p, d, &tail };
        pad_calls = 0;
        CHECK(kuLaunchKernel(f, 2, 1, 1, 3, 1, 1, 0, NULL, args, NULL) == KUDA_SUCCESS, "launch simimg_pad");
        CHECK(pad_calls == 1, "simimg_pad (whole launch) called %d times", pad_calls);
        CHECK(got_c == c && got_s == s && got_i == i && got_p == p &&
              got_d[0] == d[0] && got_d[1] == d[1] && got_tail == tail,
              "simimg_pad unpacked wrong values");
        CHECK(f->kernel->param_total == 36 && f->kernel->params[5].offset == 32,
              "simimg_pad window %u, last offset %u", f->kernel->param_total, f->kernel->params[5].offset);
        launched++;
    }
    if (kuModuleGetFunction(&f, m, "simimg_zero") == KUDA_SUCCESS) {
        zero_calls = 0;
        CHECK(kuLaunchKernel(f, 2, 1, 1, 4, 1, 1, 0, NULL, NULL, NULL) == KUDA_SUCCESS, "launch simimg_zero");
        CHECK(zero_calls == 8, "simimg_zero called %d times, want 8", zero_calls);
        launched++;
    }
    if (kuModuleGetFunction(&f, m, "simimg_axpy") == KUDA_SUCCESS) {
        const struct kuda_sim_kernel *sk = twin_by_name("simimg_axpy");
        enum { N = 1000 };
        int n = N;
        float a = 0.5f;
        static float hx[N], hy[N], out[N], direct[N];
        for (int i = 0; i < N; i++) {
            hx[i] = (float)i;
            hy[i] = 1.0f;
            direct[i] = 1.0f;
        }
        CUdeviceptr dx, dy;
        int ok = kuMemAlloc(&dx, sizeof(hx)) == KUDA_SUCCESS &&
                 kuMemAlloc(&dy, sizeof(hy)) == KUDA_SUCCESS;
        CHECK(ok, "simimg_axpy: kuMemAlloc");
        if (ok) {
            kuMemcpyHtoD(dx, hx, sizeof(hx));
            kuMemcpyHtoD(dy, hy, sizeof(hy));
            void *args[] = { &dy, &dx, &a, &n };
            CHECK(kuLaunchKernel(f, (N + 255) / 256, 1, 1, 256, 1, 1, 0, NULL, args, NULL) == KUDA_SUCCESS,
                  "launch simimg_axpy");
            kuMemcpyDtoH(out, dy, sizeof(out));
            float *py = direct, *px = hx;
            void *hargs[] = { &py, &px, &a, &n };
            direct_call(sk, hargs, (N + 255) / 256, 256);
            int right = 1;
            for (int i = 0; i < N; i++)
                if (out[i] != 1.0f + 0.5f * (float)i)
                    right = 0;
            CHECK(memcmp(out, direct, sizeof(out)) == 0, "simimg_axpy: filled launch differs from the direct twin call");
            CHECK(right, "simimg_axpy result");
            kuMemFree(dx);
            kuMemFree(dy);
            launched++;
        }
    }
    return launched;
}
#endif

/* ---- per-image checks ------------------------------------------------- */
static int total_filled, total_unfilled, total_launched, full_images, total_dropped;

static void check_image(const char *img)
{
    const struct kuda_sim_module *sm = &kuda_sim_module_ops;
    const char *err;
    static struct kuda_kernel_info ref[KUDA_MAX_KERNELS];
    printf("== %s\n", img);

    /* 1. strict mode: exactly the image's kernels, nothing on stderr */
    CUmodule m0;
    int r = load_mode(&m0, img, NULL, &err);
    CHECK(r == KUDA_SUCCESS, "strict load: %d", r);
    if (r != KUDA_SUCCESS)
        return;
    CHECK(err[0] == 0, "strict mode printed: %s", err);
    int n_img = m0->nkernels;
    int arch = m0->arch;
    memcpy(ref, m0->kernels, sizeof(ref));
    {
        size_t n;
        unsigned char *b = read_file(img, &n);
        static struct cubin_image ci;
        /* The bytes the core hands to the glue: the file itself, or the
         * sm_87 entry of a container, selected with the same fatbin /
         * kfatbin helpers the core uses (a selection bug there would not
         * show up here; the cubin_parse below is independent of the glue). */
        const uint8_t *pb = b;
        size_t pn = n;
        if (b && kfatbin_probe(b, n)) {
            size_t total = kfatbin_image_size(b);
            int sel = total && total <= n ?
                kfatbin_select(b, total, KUDA_SIM_HOST_SM_EXPECT, &pb, &pn) : KFATBIN_ERR_IMAGE;
            CHECK(sel == KFATBIN_OK, "kfatbin: no sm_%d entry (%d)", KUDA_SIM_HOST_SM_EXPECT, sel);
            if (sel != KFATBIN_OK)
                pb = NULL;
            else
                printf("  container: kfatbin, %u entries, sm_%d entry %zu bytes\n",
                       kfatbin_entry_count(b), KUDA_SIM_HOST_SM_EXPECT, pn);
        } else if (b && fatbin_probe(b, n)) {
            size_t total = fatbin_image_size(b);
            int sel = total && total <= n ?
                fatbin_select(b, total, KUDA_SIM_HOST_SM_EXPECT, &pb, &pn) : FATBIN_ERR_IMAGE;
            CHECK(sel == FATBIN_OK, "fatbin: no sm_%d entry (%d)", KUDA_SIM_HOST_SM_EXPECT, sel);
            if (sel != FATBIN_OK)
                pb = NULL;
            else
                printf("  container: fatbin, sm_%d entry %zu bytes\n", KUDA_SIM_HOST_SM_EXPECT, pn);
        }
        if (b && pb != b)
            CHECK(arch == KUDA_SIM_HOST_SM_EXPECT, "container entry is sm_%d, want sm_%d",
                  arch, KUDA_SIM_HOST_SM_EXPECT);
        if (pb && pn > 4 && memcmp(pb, "\177ELF", 4) == 0) {
            memset(&ci, 0, sizeof(ci));
            int ok = cubin_parse(&ci, pb, pn) == KUBIN_OK && ci.nkernels == n_img;
            for (int i = 0; ok && i < n_img; i++) {
                const struct cubin_kernel *ck = &ci.kernels[i];
                ok = strcmp(ck->name, ref[i].name) == 0 && ck->nparams == ref[i].nparams &&
                     ck->param_base == ref[i].param_base && ck->param_total == ref[i].param_total;
                for (unsigned p = 0; ok && p < ck->nparams; p++)
                    ok = ck->params[p].offset == ref[i].params[p].offset &&
                         ck->params[p].size == ref[i].params[p].size;
            }
            CHECK(ok, "strict table is not the image's own kernel list");
        }
        free(b);
    }
    for (int i = n_img; i < KUDA_MAX_KERNELS; i++)
        CHECK(ref[i].name[0] == 0, "strict table has an entry past nkernels at %d", i);
    unsigned twins_missing = 0;
    for (unsigned t = 0; t < sm->nkernels; t++) {
        if (!sm->kernels[t].name || table_has(ref, n_img, sm->kernels[t].name))
            continue;
        twins_missing++;
        CHECK(!has(m0, sm->kernels[t].name), "strict mode resolves twin-only kernel %s", sm->kernels[t].name);
    }
    printf("  image: %d kernels (sm_%d); twins table: %u, of them not in the image: %u\n",
           n_img, arch, sm->nkernels, twins_missing);
    CHECK(kuModuleUnload(m0) == KUDA_SUCCESS, "strict unload");

    /* 2. any value but exactly "1": byte-for-byte the strict table, silent */
    static const char *others[] = { "0", "", "1 ", " 1", "yes", "11", "01", "true" };
    for (unsigned o = 0; o < sizeof(others) / sizeof(others[0]); o++) {
        CUmodule m;
        if (load_mode(&m, img, others[o], &err) != KUDA_SUCCESS) {
            CHECK(0, "load with KUDA_SIM_FILL_TWINS='%s'", others[o]);
            continue;
        }
        CHECK(m->nkernels == n_img && memcmp(m->kernels, ref, sizeof(ref)) == 0,
              "KUDA_SIM_FILL_TWINS='%s': table differs from strict mode", others[o]);
        CHECK(err[0] == 0, "KUDA_SIM_FILL_TWINS='%s': printed %s", others[o], err);
        kuModuleUnload(m);
    }

    /* 3. fill mode: expected table and message from the documented rules */
    static struct kuda_kernel_info want[KUDA_MAX_KERNELS];
    static const struct kuda_sim_kernel *want_sk[KUDA_MAX_KERNELS];
    memcpy(want, ref, sizeof(want));
    int nk = n_img, nfill = 0;
    static char msg[1 << 15];
    msg[0] = 0;
    for (unsigned t = 0; t < sm->nkernels; t++) {
        const struct kuda_sim_kernel *sk = &sm->kernels[t];
        if (!sk->name || table_has(want, nk, sk->name))
            continue;
        if (nk < KUDA_MAX_KERNELS && twin_valid(sk)) {
            if (nfill == 0) {
                char head[160];
                snprintf(head, sizeof(head), "kuda sim: KUDA_SIM_FILL_TWINS=1: image (sm_%d) "
                         "lacks kernels that have C twins; filled:", arch);
                cat(msg, sizeof(msg), head);
            }
            cat(msg, sizeof(msg), " ");
            cat(msg, sizeof(msg), sk->name);
            want_sk[nk] = sk;
            strcpy(want[nk].name, sk->name);   /* fits: twin_valid */
            nk++;
            nfill++;
        }
    }
    int nmiss = 0;
    for (unsigned t = 0; t < sm->nkernels; t++)
        if (sm->kernels[t].name && !table_has(want, nk, sm->kernels[t].name)) {
            if (nmiss++ == 0)
                cat(msg, sizeof(msg), nfill ? "; not filled (kernel table full or invalid twin descriptor):"
                                            : "kuda sim: KUDA_SIM_FILL_TWINS=1: not filled (kernel table full or invalid twin descriptor):");
            cat(msg, sizeof(msg), " ");
            cat(msg, sizeof(msg), sm->kernels[t].name);
        }
    if (nfill || nmiss)
        cat(msg, sizeof(msg), "\n");

    CUmodule m1;
    r = load_mode(&m1, img, "1", &err);
    CHECK(r == KUDA_SUCCESS, "fill load: %d", r);
    if (r != KUDA_SUCCESS)
        return;
    CHECK(m1->nkernels == nk, "fill mode: %d kernels, want %d", m1->nkernels, nk);
    CHECK(memcmp(m1->kernels, ref, sizeof(ref[0]) * (size_t)n_img) == 0, "fill mode changed the image's entries");
    int names_ok = m1->nkernels == nk;
    for (int i = n_img; names_ok && i < nk; i++)
        names_ok = strcmp(m1->kernels[i].name, want[i].name) == 0;
    CHECK(names_ok, "fill mode: filled kernels differ from the twins the image lacks (in table order)");
    CHECK(strcmp(err, msg) == 0, "fill-mode stderr\n  got:  %s\n  want: %s", err, msg);
    for (int i = n_img; i < nk && i < m1->nkernels; i++)
        CHECK(has(m1, want[i].name), "filled %s does not resolve", want[i].name);
    printf("  fill mode: %d filled, %d not filled%s\n", nfill, nmiss,
           nk == KUDA_MAX_KERNELS && nmiss ? " (kernel table full)" : "");
    if (err[0])
        printf("  stderr: %.300s%s", err, strlen(err) > 300 ? "...\n" : "");
    total_filled += nfill;
    total_unfilled += nmiss;
    if (nk == KUDA_MAX_KERNELS && nmiss)
        full_images++;

    /* 4. filled entries == the core's entries for a descriptor module */
    if (nfill > 0 && names_ok) {
        static struct kuda_sim_kernel sub[KUDA_MAX_KERNELS];
        for (int i = 0; i < nfill; i++)
            sub[i] = *want_sk[n_img + i];
        struct kuda_sim_module subm = { KUDA_SIM_MODULE_MAGIC, (unsigned)nfill, sub };
        CUmodule md;
        r = kuModuleLoadData(&md, &subm);
        CHECK(r == KUDA_SUCCESS, "descriptor module of the filled twins: %d", r);
        if (r == KUDA_SUCCESS) {
            int same = md->nkernels == nfill;
            for (int i = 0; same && i < nfill; i++) {
                same = memcmp(&md->kernels[i], &m1->kernels[n_img + i], sizeof(md->kernels[i])) == 0;
                if (!same)
                    printf("  layout of %s differs from the core's descriptor entry\n", sub[i].name);
            }
            CHECK(same, "filled entries differ from the core's descriptor-module entries");
            kuModuleUnload(md);
        }
    }

    /* 5. real launches of filled twins */
#ifdef SIMIMG_SYNTHETIC
    CHECK(!has(m1, "simimg_bad") && !has(m1, "simimg_noinv"), "an invalid twin descriptor was filled");
    {
        int dup = 0;
        for (int i = 0; i < m1->nkernels; i++)
            dup += strcmp(m1->kernels[i].name, "simimg_axpy") == 0;
        CHECK(dup <= 1, "duplicate twin filled %d times", dup);
    }
    total_launched += launch_synthetic(m1);
#else
    total_launched += launch_vector_add(m1, n_img, "vadd");
    total_launched += launch_vector_add(m1, n_img, "vec_add");
    if (twin_by_name("vadd") && !table_has(ref, n_img, "vadd") && !has(m1, "vadd"))
        printf("  vadd is not in the image and not filled (kernel table full)\n");
#endif
    CHECK(kuModuleUnload(m1) == KUDA_SUCCESS, "fill unload");

    /* 7. drop mode: the image kernels without a twin are left out, the
     * others stay byte-for-byte in order; any other value changes nothing */
    {
        static struct kuda_kernel_info keep[KUDA_MAX_KERNELS];
        static char dmsg[1 << 15];
        int nkeep = 0, ndrop = 0;
        memset(keep, 0, sizeof(keep));
        dmsg[0] = 0;
        for (int i = 0; i < n_img; i++) {
            if (twin_by_name(ref[i].name)) {
                keep[nkeep++] = ref[i];
                continue;
            }
            if (ndrop++ == 0) {
                char head[160];
                snprintf(head, sizeof(head), "kuda sim: KUDA_SIM_DROP_UNTWINNED=1: image (sm_%d) "
                         "kernels without a C twin, left out of the module:", arch);
                cat(dmsg, sizeof(dmsg), head);
            }
            cat(dmsg, sizeof(dmsg), " ");
            cat(dmsg, sizeof(dmsg), ref[i].name);
        }
        if (ndrop)
            cat(dmsg, sizeof(dmsg), "\n");
        CUmodule md;
        setenv("KUDA_SIM_DROP_UNTWINNED", "1", 1);
        r = load_mode(&md, img, NULL, &err);
        CHECK(r == KUDA_SUCCESS, "drop load: %d", r);
        if (r == KUDA_SUCCESS) {
            CHECK(md->nkernels == nkeep && memcmp(md->kernels, keep, sizeof(keep)) == 0,
                  "drop mode: %d kernels, want the %d strict entries that have a twin, in order",
                  md->nkernels, nkeep);
            CHECK(strcmp(err, dmsg) == 0, "drop-mode stderr\n  got:  %s\n  want: %s", err, dmsg);
            for (int i = 0; i < n_img; i++)
                CHECK(has(md, ref[i].name) == (twin_by_name(ref[i].name) != NULL),
                      "drop mode: %s resolves %s", ref[i].name,
                      twin_by_name(ref[i].name) ? "not (it has a twin)" : "although it has no twin");
            kuModuleUnload(md);
        }
        /* with fill mode too: nothing without a twin, every kept entry */
        r = load_mode(&md, img, "1", &err);
        CHECK(r == KUDA_SUCCESS, "drop+fill load: %d", r);
        if (r == KUDA_SUCCESS) {
            int ok = md->nkernels >= nkeep &&
                     memcmp(md->kernels, keep, sizeof(keep[0]) * (size_t)nkeep) == 0;
            for (int i = 0; ok && i < md->nkernels; i++)
                ok = twin_by_name(md->kernels[i].name) != NULL;
            CHECK(ok, "drop+fill mode: kept entries changed or an entry without a twin is left");
            kuModuleUnload(md);
        }
        setenv("KUDA_SIM_DROP_UNTWINNED", "0", 1);
        r = load_mode(&md, img, NULL, &err);
        CHECK(r == KUDA_SUCCESS && md->nkernels == n_img && memcmp(md->kernels, ref, sizeof(ref)) == 0
              && err[0] == 0, "KUDA_SIM_DROP_UNTWINNED='0': table differs from strict mode");
        if (r == KUDA_SUCCESS)
            kuModuleUnload(md);
        unsetenv("KUDA_SIM_DROP_UNTWINNED");
        printf("  drop mode: %d of %d image kernels without a twin left out\n", ndrop, n_img);
        total_dropped += ndrop;
    }

    /* 6. strict again after a fill-mode module: nothing carried over */
    CUmodule m2;
    if (load_mode(&m2, img, NULL, &err) == KUDA_SUCCESS) {
        CHECK(m2->nkernels == n_img && memcmp(m2->kernels, ref, sizeof(ref)) == 0 && err[0] == 0,
              "strict reload after fill mode differs");
        kuModuleUnload(m2);
    } else {
        CHECK(0, "strict reload");
    }
}

/* ---- garbage images: rejected in both modes, silently ----------------- */
static void check_garbage(const char *img)
{
    size_t n;
    unsigned char *b = read_file(img, &n);
    CHECK(b != NULL && n > 256, "read %s", img);
    if (!b || n <= 256) {
        free(b);
        return;
    }
    char path[4096];
    snprintf(path, sizeof(path), "%s/garbage.%s.img", workdir, BUILD_NAME);
    unsigned char *c = malloc(n);
    static unsigned char junk[4096];
    for (unsigned i = 0; i < sizeof(junk); i++)
        junk[i] = (unsigned char)(i * 131 + 7);
    static const char *modes[] = { NULL, "1" };
    for (int md = 0; md < 2; md++) {
        const char *mn = modes[md] ? "fill" : "strict";
        const char *err;
        CUmodule mg = NULL;
        write_file(path, junk, sizeof(junk));
        CHECK(load_mode(&mg, path, modes[md], &err) != KUDA_SUCCESS, "%s: junk accepted", mn);
        CHECK(err[0] == 0, "%s: junk printed %s", mn, err);
        write_file(path, b, n / 2);
        CHECK(load_mode(&mg, path, modes[md], &err) != KUDA_SUCCESS, "%s: truncated image accepted", mn);
        CHECK(err[0] == 0, "%s: truncated image printed %s", mn, err);
        write_file(path, b, 64);
        CHECK(load_mode(&mg, path, modes[md], &err) != KUDA_SUCCESS, "%s: header-only image accepted", mn);
        if (c && memcmp(b, "\177ELF", 4) == 0) {
            memcpy(c, b, n);
            c[4] = 9;   /* EI_CLASS */
            write_file(path, c, n);
            CHECK(load_mode(&mg, path, modes[md], &err) != KUDA_SUCCESS, "%s: bad ELF class accepted", mn);
            memcpy(c, b, n);
            memset(c + 0x20, 0xff, 16);   /* e_phoff, e_shoff */
            write_file(path, c, n);
            CHECK(load_mode(&mg, path, modes[md], &err) != KUDA_SUCCESS, "%s: bad header offsets accepted", mn);
            CHECK(err[0] == 0, "%s: bad header printed %s", mn, err);
        }
    }
    unlink(path);
    free(c);
    free(b);
}

/* ---- unload / reload cycles ------------------------------------------- */
static void check_cycles(const char *img, int cycles)
{
    const char *err;
    CUmodule m;
    int n_strict = -1, n_fill = -1, bad = 0;
    if (load_mode(&m, img, NULL, &err) == KUDA_SUCCESS) {
        n_strict = m->nkernels;
        kuModuleUnload(m);
    }
    if (load_mode(&m, img, "1", &err) == KUDA_SUCCESS) {
        n_fill = m->nkernels;
        kuModuleUnload(m);
    }
    CHECK(n_strict > 0 && n_fill >= n_strict, "cycle baseline loads");
    for (int c = 0; c < cycles && !bad; c++) {
        const char *e = (c % 3 == 0) ? NULL : "1";
        if (load_mode(&m, img, e, &err) != KUDA_SUCCESS) {
            bad = 1;
            CHECK(0, "cycle %d: load", c);
            break;
        }
        if (m->nkernels != (e ? n_fill : n_strict)) {
            bad = 1;
            CHECK(0, "cycle %d: %d kernels", c, m->nkernels);
        }
        CUfunction f;
        if (kuModuleGetFunction(&f, m, m->kernels[0].name) != KUDA_SUCCESS) {
            bad = 1;
            CHECK(0, "cycle %d: first kernel does not resolve", c);
        }
        if (e && m->nkernels > n_strict &&
            kuModuleGetFunction(&f, m, m->kernels[m->nkernels - 1].name) != KUDA_SUCCESS) {
            bad = 1;
            CHECK(0, "cycle %d: last filled kernel does not resolve", c);
        }
#ifdef SIMIMG_SYNTHETIC
        if (e && kuModuleGetFunction(&f, m, "simimg_zero") == KUDA_SUCCESS &&
            kuLaunchKernel(f, 1, 1, 1, 1, 1, 1, 0, NULL, NULL, NULL) != KUDA_SUCCESS) {
            bad = 1;
            CHECK(0, "cycle %d: launch", c);
        }
#endif
        if (kuModuleUnload(m) != KUDA_SUCCESS) {
            bad = 1;
            CHECK(0, "cycle %d: unload", c);
        }
    }
    CHECK(!bad, "%d unload/reload cycles", cycles);
}

int main(int argc, char **argv)
{
    if (argc < 3) {
        printf("usage: test_sim_image <work dir> <image>...\n");
        return 2;
    }
    workdir = argv[1];
    CUdevice dev;
    CUcontext ctx;
    CHECK(kuInit(0) == KUDA_SUCCESS, "kuInit");
    CHECK(kuDeviceGet(&dev, 0) == KUDA_SUCCESS, "kuDeviceGet");
    CHECK(kuCtxCreate(&ctx, 0, dev) == KUDA_SUCCESS, "kuCtxCreate");
    {
        int ma = -1, mi = -1;
        CHECK(kuDeviceGetAttribute(&ma, KU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev) == KUDA_SUCCESS &&
              kuDeviceGetAttribute(&mi, KU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev) == KUDA_SUCCESS &&
              ma * 10 + mi == KUDA_SIM_HOST_SM_EXPECT,
              "device model: compute capability %d.%d, want sm_%d", ma, mi, KUDA_SIM_HOST_SM_EXPECT);
    }

    /* Drop mode only where a check asks for it. */
    unsetenv("KUDA_SIM_DROP_UNTWINNED");
    for (int i = 2; i < argc; i++)
        check_image(argv[i]);

    printf("== totals: %d filled, %d not filled, %d filled twins launched, %d image(s) with a full table\n",
           total_filled, total_unfilled, total_launched, full_images);
    /* Coverage this build exists for. */
    CHECK(total_launched > 0, "no filled twin was launched on any image");
    CHECK(total_dropped > 0, "drop mode left out no kernel on any image");
#ifdef SIMIMG_SYNTHETIC
    CHECK(full_images > 0, "the table-full path was not reached");
    CHECK(total_launched >= 3, "only %d synthetic twins launched", total_launched);
#endif

    printf("== garbage images and unload/reload (%s)\n", argv[2]);
    check_garbage(argv[2]);
    check_cycles(argv[2], 40);

    /* a module left loaded is released with its context */
    CUmodule left;
    const char *err;
    CHECK(load_mode(&left, argv[2], "1", &err) == KUDA_SUCCESS, "load before kuCtxDestroy");
    CHECK(kuCtxDestroy(ctx) == KUDA_SUCCESS, "kuCtxDestroy with a module loaded");
    unsetenv("KUDA_SIM_FILL_TWINS");
    if (errfd >= 0)
        close(errfd);
    printf("test_sim_image(%s): %d passed, %d failed\n", BUILD_NAME, npass, nfail);
    return nfail != 0;
}
