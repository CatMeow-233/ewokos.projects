/*
 * test_layer.c - unit tests of a ku* layer (the C shim or kuda-cuda) run
 * against the executing fake driver (tests/fake/fake_cuda.c).
 *
 * Only kuda.h is used, exactly as the llm engine uses it, so the same
 * program checks both layers.  Kernels: vec_add / vec_mul of the shipped
 * kuda/cubin/ops.cubin, executed by the KUDA CPU simulator inside the fake.
 *
 * Usage: test_layer <ops.cubin> [test ...]   (no test name: all tests)
 * Prints one line per failed check and a summary line
 *   test_layer: N 通過, M 失敗
 * Exit status 0 only when nothing failed.
 */
#include <kuda.h>

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int checks, failures;
static const char *cubin;

#define CHECK(cond, what) do { \
    checks++; \
    if (!(cond)) { \
        failures++; \
        printf("  失敗 %s:%d  %s\n", __FILE__, __LINE__, what); \
    } \
} while (0)

#define OK(call) do { \
    CUresult r_ = (call); \
    checks++; \
    if (r_ != KUDA_SUCCESS) { \
        failures++; \
        printf("  失敗 %s:%d  %s 回傳 %d\n", __FILE__, __LINE__, #call, (int)r_); \
    } \
} while (0)

static CUcontext ctx;
static CUmodule mod;
static CUfunction f_add, f_mul;

static void setup(void)
{
    CUdevice dev;
    OK(kuInit(0));
    OK(kuDeviceGet(&dev, 0));
    OK(kuCtxCreate(&ctx, 0, dev));
    OK(kuModuleLoad(&mod, cubin));
    OK(kuModuleGetFunction(&f_add, mod, "vec_add"));
    OK(kuModuleGetFunction(&f_mul, mod, "vec_mul"));
}

static void teardown(void)
{
    OK(kuModuleUnload(mod));
    OK(kuCtxDestroy(ctx));
}

static CUresult launch2(CUfunction f, CUdeviceptr a, CUdeviceptr b, CUdeviceptr c, int n)
{
    void *p[4] = { &a, &b, &c, &n };
    return kuLaunchKernel(f, (unsigned)(n + 255) / 256, 1, 1, 256, 1, 1, 0, NULL, p, NULL);
}

static CUdeviceptr dalloc(size_t floats)
{
    CUdeviceptr p = 0;
    OK(kuMemAlloc(&p, floats * 4));
    return p;
}

static void fill(float *h, size_t n, float v)
{
    for (size_t i = 0; i < n; i++)
        h[i] = v;
}

static int all_eq(const float *h, size_t n, float v)
{
    for (size_t i = 0; i < n; i++)
        if (h[i] != v)
            return 0;
    return 1;
}

/* vec_add on a size that is not a multiple of the block, with sentinels
 * after the end (a wrong 'n' argument writes past it). */
static void t_basic(void)
{
    enum { N = 1000, PAD = 24 };
    static float ha[N], hb[N], hc[N + PAD];
    setup();
    CUdeviceptr a = dalloc(N), b = dalloc(N), c = dalloc(N + PAD);
    for (int i = 0; i < N; i++) {
        ha[i] = (float)i;
        hb[i] = 0.5f;
    }
    fill(hc, N + PAD, -7.0f);
    OK(kuMemcpyHtoD(a, ha, sizeof(ha)));
    OK(kuMemcpyHtoD(b, hb, sizeof(hb)));
    OK(kuMemcpyHtoD(c, hc, sizeof(hc)));
    for (int round = 0; round < 3; round++) {
        OK(launch2(f_add, a, b, c, N));
        fill(hc, N + PAD, 0);
        OK(kuMemcpyDtoH(hc, c, sizeof(hc)));
        int ok = 1;
        for (int i = 0; i < N; i++)
            ok &= hc[i] == (float)i + 0.5f;
        CHECK(ok, "vec_add 的結果");
        CHECK(all_eq(hc + N, PAD, -7.0f), "陣列尾端之後的哨兵值沒有被改寫");
    }
    OK(kuMemFree(a));
    OK(kuMemFree(b));
    OK(kuMemFree(c));
    teardown();
}

/* An upload between two launches must not overtake the first launch,
 * which reads the old contents.  'floats' picks the staged (small) or the
 * direct (large) upload path. */
static void order_case(size_t floats)
{
    float *h = (float *)malloc(floats * 4);
    CUdeviceptr a = dalloc(floats), z = dalloc(floats);
    CUdeviceptr o1 = dalloc(floats), o2 = dalloc(floats);
    OK(kuMemsetD32(z, 0, floats));
    fill(h, floats, 1.0f);
    OK(kuMemcpyHtoD(a, h, floats * 4));
    OK(launch2(f_add, a, z, o1, (int)floats));
    fill(h, floats, 2.0f);
    OK(kuMemcpyHtoD(a, h, floats * 4));
    fill(h, floats, 9.0f);           /* the caller reuses its buffer at once */
    OK(launch2(f_add, a, z, o2, (int)floats));
    OK(kuMemcpyDtoH(h, o1, floats * 4));
    CHECK(all_eq(h, floats, 1.0f), "第一次發射讀到的是上傳前的內容");
    OK(kuMemcpyDtoH(h, o2, floats * 4));
    CHECK(all_eq(h, floats, 2.0f), "第二次發射讀到的是新上傳的內容");
    OK(kuMemFree(a));
    OK(kuMemFree(z));
    OK(kuMemFree(o1));
    OK(kuMemFree(o2));
    free(h);
}

static void t_order(void)
{
    setup();
    order_case(256);          /* 1 KiB: staging ring when it is on */
    order_case(64 * 1024);    /* 256 KiB: larger than the staging limit */
    teardown();
}

/* Many small uploads to the same buffer, each read by a launch, with no
 * synchronisation in between: the staging ring wraps several times. */
static void t_ring(void)
{
    enum { N = 64, ROUNDS = 200 };
    static float h[N], all[N * ROUNDS];
    setup();
    CUdeviceptr a = dalloc(N), z = dalloc(N), out = dalloc((size_t)N * ROUNDS);
    OK(kuMemsetD32(z, 0, N));
    for (int i = 0; i < ROUNDS; i++) {
        fill(h, N, (float)i);
        OK(kuMemcpyHtoD(a, h, sizeof(h)));
        OK(launch2(f_add, a, z, out + (CUdeviceptr)i * N * 4, N));
    }
    OK(kuMemcpyDtoH(all, out, sizeof(all)));
    int ok = 1;
    for (int i = 0; i < ROUNDS; i++)
        ok &= all_eq(all + i * N, N, (float)i);
    CHECK(ok, "每一輪讀到自己那一次上傳的值");
    OK(kuMemFree(a));
    OK(kuMemFree(z));
    OK(kuMemFree(out));
    teardown();
}

/* The same sequence several times with different arguments: in graph mode
 * the second submission builds a graph and later ones replay it with
 * updated nodes. */
static void t_replay(void)
{
    enum { N = 512, IT = 6 };
    static float h[N];
    setup();
    CUdeviceptr a = dalloc(N), b = dalloc(N), c = dalloc(N), tmp = dalloc(N);
    CUdeviceptr out = dalloc((size_t)N * IT), cp = dalloc((size_t)N * IT);
    fill(h, N, 3.0f);
    OK(kuMemcpyHtoD(c, h, sizeof(h)));
    for (int it = 0; it < IT; it++) {
        CUdeviceptr o = out + (CUdeviceptr)it * N * 4;
        CUdeviceptr q = cp + (CUdeviceptr)it * N * 4;
        fill(h, N, (float)it);
        OK(kuMemcpyHtoD(a, h, sizeof(h)));                 /* small upload */
        OK(kuMemsetD32(b, 0x3f800000u + (unsigned)(it & 1), N)); /* 1.0f or next float */
        OK(launch2(f_add, a, b, tmp, N));                  /* tmp = it + b */
        OK(launch2(f_mul, tmp, c, o, N));                  /* o = 3 * tmp */
        OK(kuMemcpyDtoD(q, o, N * 4));
        OK(kuMemcpyDtoH(h, q, sizeof(h)));
        float bv;
        unsigned bits = 0x3f800000u + (unsigned)(it & 1);
        memcpy(&bv, &bits, 4);
        CHECK(all_eq(h, N, ((float)it + bv) * 3.0f), "每一輪的結果（引數與記憶體設定值都換過）");
    }
    for (int it = 0; it < IT; it++) {
        unsigned bits = 0x3f800000u + (unsigned)(it & 1);
        float bv;
        memcpy(&bv, &bits, 4);
        OK(kuMemcpyDtoH(h, out + (CUdeviceptr)it * N * 4, sizeof(h)));
        CHECK(all_eq(h, N, ((float)it + bv) * 3.0f), "先前各輪的輸出沒有被後來的重播覆寫");
    }
    OK(kuMemFree(a));
    OK(kuMemFree(b));
    OK(kuMemFree(c));
    OK(kuMemFree(tmp));
    OK(kuMemFree(out));
    OK(kuMemFree(cp));
    teardown();
}

/* A launch the driver rejects (2048 threads per block): the error appears
 * either at the launch or at the next synchronisation point, exactly once. */
static void t_deferred(void)
{
    enum { N = 256 };
    static float h[N];
    setup();
    CUdeviceptr a = dalloc(N);
    int n = N;
    void *p[4] = { &a, &a, &a, &n };
    CUresult r1 = kuLaunchKernel(f_add, 1, 1, 1, 2048, 1, 1, 0, NULL, p, NULL);
    CUresult r2 = kuMemcpyDtoH(h, a, sizeof(h));
    CUresult r3 = kuMemcpyDtoH(h, a, sizeof(h));
    CHECK((r1 != KUDA_SUCCESS) + (r2 != KUDA_SUCCESS) == 1, "錯誤只回報一次（發射時或下一個同步點）");
    CHECK(r3 == KUDA_SUCCESS, "回報過的錯誤不會再出現");
    OK(kuMemFree(a));
    teardown();
}

/* launch with an explicit configuration (grid, block, dynamic shared memory) */
static CUresult launch_cfg(CUfunction f, CUdeviceptr a, CUdeviceptr b, CUdeviceptr c, int n,
                           unsigned grid, unsigned block, unsigned smem)
{
    void *p[4] = { &a, &b, &c, &n };
    return kuLaunchKernel(f, grid, 1, 1, block, 1, 1, smem, NULL, p, NULL);
}

/* A launch the driver rejects, followed by a valid launch: the valid one
 * must run (a launch-configuration error is not sticky), the error is
 * reported once, and later readbacks see the valid launch's result. */
static void t_err_continue(void)
{
    enum { N = 256 };
    static float h[N];
    setup();
    CUdeviceptr a = dalloc(N), o = dalloc(N);
    fill(h, N, 3.0f);
    OK(kuMemcpyHtoD(a, h, sizeof(h)));
    OK(kuMemsetD32(o, 0, N));
    OK(kuMemcpyDtoH(h, o, 4));
    CUresult r1 = launch_cfg(f_add, a, a, o, N, 1, 2048, 0);   /* invalid block */
    CUresult r2 = launch_cfg(f_add, a, a, o, N, 1, 256, 0);    /* o = 6 */
    CUresult r3 = kuMemcpyDtoH(h, o, sizeof(h));
    CUresult r4 = kuMemcpyDtoH(h, o, sizeof(h));
    CHECK(r2 == KUDA_SUCCESS, "被拒絕的發射之後，有效的發射被接受");
    CHECK((r1 != KUDA_SUCCESS) + (r3 != KUDA_SUCCESS) == 1, "被拒絕的發射的錯誤只回報一次");
    CHECK(r4 == KUDA_SUCCESS && all_eq(h, N, 6.0f), "被拒絕的發射之後的有效發射真的執行了");
    OK(kuMemFree(a));
    OK(kuMemFree(o));
    teardown();
}

/* While an error waits to be reported: a probe for a missing kernel still
 * gets NOT_FOUND, an allocation that returns a pointer reports success,
 * and the waiting error comes from the next synchronising call. */
static void t_err_own_result(void)
{
    enum { N = 256 };
    static float h[N];
    setup();
    CUdeviceptr a = dalloc(N), o = dalloc(N), q = 0;
    CUfunction f = (CUfunction)0x1;
    OK(kuMemsetD32(a, 0, N));
    OK(kuMemcpyDtoH(h, a, 4));
    CUresult r1 = launch_cfg(f_add, a, a, o, N, 1, 2048, 0);   /* invalid block */
    CUresult r2 = launch_cfg(f_add, a, a, o, N, 1, 256, 0);
    CUresult r3 = kuMemcpyDtoH(h, 0x10, 4);                     /* invalid source */
    CUresult r4 = kuModuleGetFunction(&f, mod, "no_such_kernel");
    CUresult r5 = kuMemAlloc(&q, 64);
    CUresult r6 = kuStreamSynchronize(NULL);
    CUresult r7 = kuStreamSynchronize(NULL);
    CHECK(r2 == KUDA_SUCCESS, "有效的發射被接受");
    CHECK(r3 != KUDA_SUCCESS, "從無效位址讀回時回傳錯誤");
    CHECK(r4 == KUDA_ERROR_NOT_FOUND && f == (CUfunction)0x1, "有錯誤在排隊時，找不到核心仍然回傳 NOT_FOUND");
    CHECK(r5 == KUDA_SUCCESS && q != 0, "有錯誤在排隊時，配置成功就回傳成功");
    CHECK((r1 != KUDA_SUCCESS) + (r6 != KUDA_SUCCESS) == 1, "被拒絕的發射的錯誤只回報一次（發射時或下一個同步呼叫）");
    CHECK(r7 == KUDA_SUCCESS, "回報過的錯誤不會再出現");
    if (q)
        OK(kuMemFree(q));
    OK(kuMemFree(a));
    OK(kuMemFree(o));
    teardown();
}

/* Recorded work that uses a buffer, then kuMemFree of that buffer with no
 * allocation in between: the work must run before the free. */
static void t_free_pending(void)
{
    enum { N = 256 };
    static float h[N];
    setup();
    CUdeviceptr a = dalloc(N), b = dalloc(N), o = dalloc(N);
    OK(kuMemsetD32(a, 0x40000000u, N));          /* 2.0f */
    OK(kuMemcpyDtoH(h, a, 4));
    OK(kuMemsetD32(b, 0x3f800000u, N));          /* 1.0f */
    OK(launch2(f_add, a, b, o, N));
    OK(kuMemFree(b));
    OK(kuMemcpyDtoH(h, o, sizeof(h)));
    CHECK(all_eq(h, N, 3.0f), "kuMemFree 之前記錄的工作在釋放前執行");
    OK(kuMemFree(a));
    OK(kuMemFree(o));
    teardown();
}

/* A cached sequence with a memset node whose operand is freed and
 * reallocated (possibly at the same address): later submissions must not
 * use the old executable graph.  run.sh checks in the statistics that no
 * graph update or graph launch was refused by the driver. */
static void t_free_replay(void)
{
    enum { N = 256, IT = 3 };
    static float h[N];
    setup();
    CUdeviceptr a = dalloc(N), o = dalloc(N);
    OK(kuMemsetD32(a, 0x40000000u, N));          /* 2.0f */
    OK(kuMemcpyDtoH(h, a, 4));
    for (int round = 0; round < 2; round++) {
        CUdeviceptr b = dalloc(N);
        for (int it = 0; it < IT; it++) {
            OK(kuMemsetD32(b, 0x3f800000u, N));  /* 1.0f */
            OK(launch2(f_add, a, b, o, N));
            OK(kuMemcpyDtoH(h, o, sizeof(h)));
            CHECK(all_eq(h, N, 3.0f), "釋放並重新配置運算元之後的每一輪結果");
        }
        OK(kuMemFree(b));
    }
    OK(kuMemFree(a));
    OK(kuMemFree(o));
    teardown();
}

/* The same function and arguments with a different grid, then with a
 * different block: the launch must use this call's configuration (grid and
 * block belong to the structure of a sequence, not to its arguments). */
static void t_shape_change(void)
{
    enum { N = 512 };
    static float h[N];
    static const unsigned cfg[][2] = {   /* grid, block */
        { 8, 64 }, { 8, 64 }, { 8, 64 }, { 1, 64 }, { 1, 64 },
        { 2, 64 }, { 2, 64 }, { 2, 128 }, { 2, 128 }, { 2, 64 },
    };
    setup();
    CUdeviceptr a = dalloc(N), z = dalloc(N), o = dalloc(N), x = dalloc(16);
    OK(kuMemsetD32(a, 0x40000000u, N));
    OK(kuMemsetD32(z, 0, N));
    OK(kuMemcpyDtoH(h, a, 4));
    for (size_t it = 0; it < sizeof(cfg) / sizeof(cfg[0]); it++) {
        OK(kuMemsetD32(o, 0, N));
        OK(launch_cfg(f_add, a, z, o, N, cfg[it][0], cfg[it][1], 0));
        OK(launch_cfg(f_add, z, z, x, 16, 1, 64, 0));
        OK(kuMemcpyDtoH(h, o, sizeof(h)));
        int covered = 0;
        for (int i = 0; i < N; i++)
            covered += h[i] == 2.0f;
        CHECK(covered == (int)(cfg[it][0] * cfg[it][1]), "發射用的是這一次呼叫的 grid 與 block");
    }
    OK(kuMemFree(a));
    OK(kuMemFree(z));
    OK(kuMemFree(o));
    OK(kuMemFree(x));
    teardown();
}

/* Dynamic shared memory belongs to the structure too: after a sequence
 * with 0 bytes was cached, the same sequence with more than the 48 KiB a
 * kernel may use without opting in must be rejected (once). */
static void t_smem_change(void)
{
    enum { N = 256 };
    static float h[N];
    static const unsigned smem[] = { 0, 0, 0, 64 * 1024, 0 };
    setup();
    CUdeviceptr a = dalloc(N), z = dalloc(N), o = dalloc(N);
    OK(kuMemsetD32(a, 0x40000000u, N));
    OK(kuMemsetD32(z, 0, N));
    OK(kuMemcpyDtoH(h, a, 4));
    for (size_t it = 0; it < sizeof(smem) / sizeof(smem[0]); it++) {
        CUresult r1 = kuMemsetD32(o, 0, N);
        CUresult r2 = launch_cfg(f_add, a, z, o, N, 1, 256, smem[it]);
        CUresult r3 = launch_cfg(f_add, z, z, z, 16, 1, 64, 0);
        CUresult r4 = kuMemcpyDtoH(h, o, sizeof(h));
        int errs = (r1 != KUDA_SUCCESS) + (r2 != KUDA_SUCCESS) + (r3 != KUDA_SUCCESS) + (r4 != KUDA_SUCCESS);
        if (smem[it] > 48 * 1024) {
            CHECK(errs == 1, "超過 48 KiB 的動態共享記憶體被拒絕（只回報一次）");
            CHECK(all_eq(h, N, 0.0f) || r4 != KUDA_SUCCESS, "被拒絕的發射沒有執行");
        } else {
            CHECK(errs == 0 && all_eq(h, N, 2.0f), "共享記憶體在限制內的每一輪結果");
        }
    }
    OK(kuMemFree(a));
    OK(kuMemFree(z));
    OK(kuMemFree(o));
    teardown();
}

struct worker {
    int ok;
};

static void *worker_main(void *arg)
{
    enum { N = 300 };
    struct worker *w = (struct worker *)arg;
    float h[N];
    CUdeviceptr a = 0, z = 0, o = 0;
    w->ok = kuMemAlloc(&a, N * 4) == KUDA_SUCCESS && kuMemAlloc(&z, N * 4) == KUDA_SUCCESS &&
            kuMemAlloc(&o, N * 4) == KUDA_SUCCESS;
    fill(h, N, 4.0f);
    w->ok = w->ok && kuMemcpyHtoD(a, h, sizeof(h)) == KUDA_SUCCESS;
    w->ok = w->ok && kuMemsetD32(z, 0, N) == KUDA_SUCCESS;
    w->ok = w->ok && launch2(f_add, a, z, o, N) == KUDA_SUCCESS;
    w->ok = w->ok && kuMemcpyDtoH(h, o, sizeof(h)) == KUDA_SUCCESS && all_eq(h, N, 4.0f);
    w->ok = w->ok && kuMemFree(a) == KUDA_SUCCESS && kuMemFree(z) == KUDA_SUCCESS &&
            kuMemFree(o) == KUDA_SUCCESS;
    return NULL;
}

/* The context is created on this thread and used on another one, then
 * destroyed, recreated and used on a third thread. */
static void t_thread(void)
{
    for (int round = 0; round < 2; round++) {
        pthread_t t;
        struct worker w = { 0 };
        setup();
        CHECK(pthread_create(&t, NULL, worker_main, &w) == 0, "建立執行緒");
        pthread_join(t, NULL);
        CHECK(w.ok, "另一條執行緒自動綁定 context 後可以工作");
        teardown();
    }
}

/* Unloading a module with recorded work pending, then loading it again. */
static void t_unload(void)
{
    enum { N = 128 };
    static float h[N];
    setup();
    CUdeviceptr a = dalloc(N), o = dalloc(N);
    fill(h, N, 5.0f);
    OK(kuMemcpyHtoD(a, h, sizeof(h)));
    OK(launch2(f_add, a, a, o, N));
    OK(kuModuleUnload(mod));
    OK(kuModuleLoad(&mod, cubin));
    OK(kuModuleGetFunction(&f_add, mod, "vec_add"));
    OK(kuMemcpyDtoH(h, o, sizeof(h)));
    CHECK(all_eq(h, N, 10.0f), "卸載模組前排入的工作已經完成");
    OK(launch2(f_add, o, o, o, N));
    OK(kuMemcpyDtoH(h, o, sizeof(h)));
    CHECK(all_eq(h, N, 20.0f), "重新載入後可以發射");
    OK(kuMemFree(a));
    OK(kuMemFree(o));
    teardown();
}

/* Error paths that must match the C shim. */
static void t_errors(void)
{
    CUdevice dev;
    CUfunction f = (CUfunction)0x1;
    float h[4];
    CUstream s = NULL;
    OK(kuInit(0));
    OK(kuDeviceGet(&dev, 0));
    CHECK(kuMemcpyDtoH(h, 16, 4) == KUDA_ERROR_INVALID_CONTEXT, "沒有 context 時回傳 INVALID_CONTEXT");
    setup();
    CHECK(kuModuleGetFunction(&f, mod, "no_such_kernel") == KUDA_ERROR_NOT_FOUND, "找不到核心時回傳 NOT_FOUND");
    CHECK(f == (CUfunction)0x1, "找不到核心時不改動輸出");
    OK(kuStreamCreate(&s, 0));
    CHECK(s != NULL, "stream 把手不是 NULL");
    OK(kuStreamSynchronize(s));
    OK(kuStreamDestroy(s));
    CHECK(kuStreamDestroy((CUstream)0x10) == KUDA_ERROR_INVALID_HANDLE, "不認得的 stream 把手");
    const char *str = NULL;
    OK(kuGetErrorString(KUDA_ERROR_INVALID_VALUE, &str));
    CHECK(str != NULL, "錯誤字串");
    teardown();
    CHECK(kuCtxDestroy(ctx) == KUDA_ERROR_INVALID_CONTEXT, "重複銷毀 context");
}

/* A kernel that faults: the driver reports CUDA_ERROR_LAUNCH_FAILED (719),
 * which is sticky.  The engine's CHECK() takes 719 for an advisory and goes
 * on, so the layer must never return it: it reports UNKNOWN, names 719 in
 * the error string, leaves the host buffer alone, and a new context starts
 * clean.  The fault comes after enough rounds for a graph to be replaying. */
static void t_fault_719(void)
{
    enum { N = 256 };
    static float h[N];
    const char *s = NULL;
    setup();
    CUdeviceptr a = dalloc(N), o = dalloc(N), x = 0;
    OK(kuMemsetD32(a, 0x3f800000u, N));
    for (int it = 0; it < 4; it++) {
        OK(launch2(f_add, a, a, o, N));
        OK(launch2(f_mul, a, o, o, N));
        OK(launch2(f_add, a, o, o, N));
        OK(kuMemcpyDtoH(h, o, sizeof(h)));
        CHECK(all_eq(h, N, 3.0f), "出錯之前的結果");
    }
    OK(kuGetErrorString(KUDA_ERROR_UNKNOWN, &s));
    CHECK(!s || !strstr(s, "719"), "沒有發生 719 時，UNKNOWN 是驅動自己的文字");
    fill(h, N, 7.0f);
    setenv("FAKE_CUDA_FAULT_KERNEL", "1", 1);
    OK(launch2(f_add, a, a, o, N));
    OK(launch2(f_mul, a, o, o, N));
    OK(launch2(f_add, a, o, o, N));
    CHECK(kuMemcpyDtoH(h, o, sizeof(h)) == KUDA_ERROR_UNKNOWN, "核心出錯之後的讀回要回 UNKNOWN，不可以回 719");
    unsetenv("FAKE_CUDA_FAULT_KERNEL");
    CHECK(all_eq(h, N, 7.0f), "失敗的讀回不改動主機緩衝區");
    CHECK(kuCtxSynchronize() == KUDA_ERROR_UNKNOWN, "之後的 kuCtxSynchronize 要回 UNKNOWN");
    CHECK(kuMemAlloc(&x, 16) == KUDA_ERROR_UNKNOWN, "之後的配置要回 UNKNOWN");
    CUresult r = launch2(f_add, a, a, o, N);
    CHECK(r == KUDA_SUCCESS || r == KUDA_ERROR_UNKNOWN, "之後的發射不可以回 719");
    CHECK(kuMemcpyDtoH(h, o, sizeof(h)) == KUDA_ERROR_UNKNOWN, "錯誤是黏著的");
    s = NULL;
    OK(kuGetErrorString(KUDA_ERROR_UNKNOWN, &s));
    CHECK(s && strstr(s, "CUDA_ERROR_LAUNCH_FAILED 719"), "錯誤字串要說出驅動原本的 719");
    (void)kuModuleUnload(mod);
    (void)kuCtxDestroy(ctx);
    setup();
    OK(kuGetErrorString(KUDA_ERROR_UNKNOWN, &s));
    CHECK(!s || !strstr(s, "719"), "新的 context 不沿用 719 的文字");
    a = dalloc(N);
    OK(kuMemsetD32(a, 0x3f800000u, N));
    OK(launch2(f_add, a, a, a, N));
    OK(kuMemcpyDtoH(h, a, sizeof(h)));
    CHECK(all_eq(h, N, 2.0f), "新的 context 正常工作");
    OK(kuMemFree(a));
    teardown();
}

struct test {
    const char *name;
    void (*fn)(void);
};

static const struct test tests[] = {
    { "basic", t_basic },
    { "order", t_order },
    { "ring", t_ring },
    { "replay", t_replay },
    { "deferred", t_deferred },
    { "thread", t_thread },
    { "unload", t_unload },
    { "errors", t_errors },
    { "err_continue", t_err_continue },
    { "err_own_result", t_err_own_result },
    { "free_pending", t_free_pending },
    { "free_replay", t_free_replay },
    { "shape_change", t_shape_change },
    { "smem_change", t_smem_change },
    { "fault_719", t_fault_719 },
};

int main(int argc, char **argv)
{
    if (argc < 2) {
        fprintf(stderr, "用法：%s <ops.cubin> [測試名稱 ...]\n", argv[0]);
        return 2;
    }
    cubin = argv[1];
    for (size_t i = 0; i < sizeof(tests) / sizeof(tests[0]); i++) {
        int run = argc == 2;
        for (int a = 2; a < argc; a++)
            run |= strcmp(argv[a], tests[i].name) == 0;
        if (!run)
            continue;
        int before = failures;
        tests[i].fn();
        printf("  %s %s\n", failures == before ? "通過" : "失敗", tests[i].name);
    }
    printf("test_layer: %d 通過, %d 失敗\n", checks - failures, failures);
    return failures ? 1 : 0;
}
