/* KUDA graph tests for the host CPU simulation backend.
 *
 * Covers the CUDA-compatible graph surface added on top of M0: explicit
 * build (kernel/empty nodes, dependencies, cycle refusal), instantiation
 * and batch launch with numeric verification, kmeta parameter snapshots,
 * stream capture at the single launch entry, cross-stream event fork/join,
 * and the destroy/invalidate paths.  The sim backend replays a graph exec
 * synchronously in topological order, so results are checked right after
 * kuGraphLaunch. */
#include <kuda.h>
#include <kuda_sim.h>
#include "kuda_sim_shim.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int pass_count, fail_count;

#define CHECK(cond, ...) do { \
    if (cond) { \
        pass_count++; \
    } else { \
        fail_count++; \
        printf("FAIL %s:%d: ", __FILE__, __LINE__); \
        printf(__VA_ARGS__); \
        printf("\n"); \
    } \
} while (0)

#define EXPECT(call, want) do { \
    CUresult got_ = (call); \
    CHECK(got_ == (want), "%s -> %d, want %d", #call, (int)got_, (int)(want)); \
} while (0)

#define OK(call) EXPECT(call, KUDA_SUCCESS)

enum { N = 8, BLOCK = 4, GRID = (N + BLOCK - 1) / BLOCK };

/* out[i] = a[i] + b[i]; descriptor ABI: natural alignment, 4-byte window */
static void twin_add(const void *packed)
{
    const unsigned char *p = packed;
    CUdeviceptr a_addr, b_addr, out_addr;
    uint32_t count;
    memcpy(&a_addr, p + 0, sizeof(a_addr));
    memcpy(&b_addr, p + 8, sizeof(b_addr));
    memcpy(&out_addr, p + 16, sizeof(out_addr));
    memcpy(&count, p + 24, sizeof(count));
    const uint32_t *a = (const uint32_t *)(uintptr_t)a_addr;
    const uint32_t *b = (const uint32_t *)(uintptr_t)b_addr;
    uint32_t *out = (uint32_t *)(uintptr_t)out_addr;
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        out[i] = a[i] + b[i];
}

static const struct kuda_sim_kernel add_kernel = {
    .name = "graph_add",
    .nparams = 4,
    .param_size = {sizeof(CUdeviceptr), sizeof(CUdeviceptr),
                   sizeof(CUdeviceptr), sizeof(uint32_t)},
    .invoke = twin_add,
};
static const struct kuda_sim_module add_module = {
    .magic = KUDA_SIM_MODULE_MAGIC,
    .nkernels = 1,
    .kernels = &add_kernel,
};

/* Fill a KUDA_KERNEL_NODE_PARAMS for add(a, b -> out). */
static void node_params(KUDA_KERNEL_NODE_PARAMS *p, CUfunction f,
                        void *args[4])
{
    memset(p, 0, sizeof(*p));
    p->func = f;
    p->gridDimX = GRID; p->gridDimY = 1; p->gridDimZ = 1;
    p->blockDimX = BLOCK; p->blockDimY = 1; p->blockDimZ = 1;
    p->kernelParams = args;
}

static int buf_is(const CUdeviceptr d, uint32_t base, uint32_t stride)
{
    const uint32_t *p = (const uint32_t *)(uintptr_t)d;
    for (unsigned i = 0; i < N; i++)
        if (p[i] != base + stride * i)
            return 0;
    return 1;
}

/* ---- explicit build + instantiate + launch ---- */
static void test_explicit(CUfunction f, CUdeviceptr a, CUdeviceptr b,
                          CUdeviceptr c, CUdeviceptr d, CUdeviceptr t1,
                          CUdeviceptr t2, CUdeviceptr out)
{
    CUgraph g = NULL;
    CUgraphNode n1 = NULL, n2 = NULL, n3 = NULL, ne = NULL;
    KUDA_KERNEL_NODE_PARAMS p;
    uint32_t count = N;

    EXPECT(kuGraphCreate(NULL, 0), KUDA_ERROR_INVALID_VALUE);
    EXPECT(kuGraphCreate(&g, 1), KUDA_ERROR_INVALID_VALUE);
    OK(kuGraphCreate(&g, 0));

    void *args1[4] = {&a, &b, &t1, &count};
    node_params(&p, f, args1);
    EXPECT(kuGraphAddKernelNode(NULL, g, NULL, 0, &p), KUDA_ERROR_INVALID_HANDLE);
    EXPECT(kuGraphAddKernelNode(&n1, g, NULL, 0, NULL), KUDA_ERROR_INVALID_HANDLE);
    OK(kuGraphAddKernelNode(&n1, g, NULL, 0, &p));

    /* empty join node depending on n1 */
    OK(kuGraphAddEmptyNode(&ne, g, &n1, 1));

    void *args2[4] = {&t1, &c, &t2, &count};
    node_params(&p, f, args2);
    CUgraphNode deps2[2] = {n1, ne};
    OK(kuGraphAddKernelNode(&n2, g, deps2, 2, &p));

    void *args3[4] = {&t2, &d, &out, &count};
    node_params(&p, f, args3);
    OK(kuGraphAddKernelNode(&n3, g, &n2, 1, &p));

    /* cycle refusal: n3 already runs after n1, so n3->n1 would close a
     * loop; the reverse edge n1->n3 is redundant but acyclic */
    EXPECT(kuGraphAddDependencies(g, &n3, &n1, 1), KUDA_ERROR_INVALID_VALUE);
    EXPECT(kuGraphAddDependencies(g, &n1, &n1, 1), KUDA_ERROR_INVALID_VALUE);
    OK(kuGraphAddDependencies(g, &n1, &n3, 1));
    /* duplicate edge is a no-op */
    OK(kuGraphAddDependencies(g, &n1, &n2, 1));
    /* foreign node handle */
    CUgraph g2 = NULL;
    OK(kuGraphCreate(&g2, 0));
    EXPECT(kuGraphAddDependencies(g2, &n1, &n2, 1), KUDA_ERROR_INVALID_HANDLE);
    OK(kuGraphDestroy(g2));

    size_t nn = 0;
    OK(kuGraphGetNodes(g, NULL, &nn));
    CHECK(nn == 4, "node count %zu, want 4", nn);
    CUgraphNode nodes[8];
    nn = 8;
    OK(kuGraphGetNodes(g, nodes, &nn));
    CHECK(nn == 4, "returned %zu nodes, want 4", nn);

    /* extra launch-param style is not supported on nodes */
    void *extra[] = {KU_LAUNCH_PARAM_END};
    p.extra = extra;
    CUgraphNode nx;
    EXPECT(kuGraphAddKernelNode(&nx, g, NULL, 0, &p), KUDA_ERROR_NOT_SUPPORTED);
    p.extra = NULL;

    CUgraphExec e = NULL;
    EXPECT(kuGraphInstantiate(&e, g, 1), KUDA_ERROR_INVALID_VALUE);
    OK(kuGraphInstantiate(&e, g, 0));
    OK(kuGraphLaunch(e, NULL));
    /* a=1+i b=2+i c=3+i d=4+i: t1=3+2i t2=6+3i out=10+4i */
    CHECK(buf_is(t1, 3, 2), "t1 = a+b wrong");
    CHECK(buf_is(t2, 6, 3), "t2 = t1+c wrong");
    CHECK(buf_is(out, 10, 4), "out = t2+d wrong");

    /* replay is idempotent */
    OK(kuGraphLaunch(e, NULL));
    CHECK(buf_is(out, 10, 4), "replay changed out");

    /* parameter snapshot: the node copied the argument VALUES at creation;
     * retargeting the caller's variable afterwards must not move the write */
    CUdeviceptr save_out = out;
    args3[2] = &save_out; /* same value still */
    save_out = t1;        /* caller variable changes, snapshot must not */
    OK(kuGraphLaunch(e, NULL));
    CHECK(buf_is(out, 10, 4), "snapshot followed caller variable");

    /* SetParams retargets the node; the exec borrows the window, so the
     * next launch writes to t1 instead */
    CUdeviceptr other = t1;
    void *args3b[4] = {&t2, &d, &other, &count};
    node_params(&p, f, args3b);
    OK(kuGraphKernelNodeSetParams(n3, &p));
    OK(kuGraphLaunch(e, NULL));
    CHECK(buf_is(t1, 10, 4), "SetParams did not take effect");
    /* restore */
    args3[2] = &out;
    node_params(&p, f, args3);
    OK(kuGraphKernelNodeSetParams(n3, &p));

    /* empty graph instantiates and launches */
    CUgraph ge = NULL;
    CUgraphExec ee = NULL;
    OK(kuGraphCreate(&ge, 0));
    OK(kuGraphInstantiate(&ee, ge, 0));
    OK(kuGraphLaunch(ee, NULL));
    OK(kuGraphExecDestroy(ee));
    OK(kuGraphDestroy(ge));

    /* graph destroyed: its exec is stale */
    OK(kuGraphDestroy(g));
    EXPECT(kuGraphLaunch(e, NULL), KUDA_ERROR_INVALID_HANDLE);
    EXPECT(kuGraphDestroy(g), KUDA_ERROR_INVALID_HANDLE);
    OK(kuGraphExecDestroy(e));
    EXPECT(kuGraphExecDestroy(e), KUDA_ERROR_INVALID_HANDLE);
}

/* ---- stream capture at the launch entry ---- */
static void test_capture(CUfunction f, CUdeviceptr a, CUdeviceptr b,
                         CUdeviceptr c, CUdeviceptr t1, CUdeviceptr t2)
{
    CUstream s = NULL;
    OK(kuStreamCreate(&s, KU_STREAM_NON_BLOCKING));
    CUstreamCaptureStatus st;
    OK(kuStreamIsCapturing(s, &st));
    CHECK(st == KU_STREAM_CAPTURE_STATUS_NONE, "fresh stream not NONE");

    EXPECT(kuStreamBeginCapture(NULL, KU_STREAM_CAPTURE_MODE_GLOBAL),
           KUDA_ERROR_INVALID_HANDLE);
    EXPECT(kuStreamBeginCapture(s, (CUstreamCaptureMode)7),
           KUDA_ERROR_INVALID_VALUE);
    OK(kuStreamBeginCapture(s, KU_STREAM_CAPTURE_MODE_GLOBAL));
    OK(kuStreamIsCapturing(s, &st));
    CHECK(st == KU_STREAM_CAPTURE_STATUS_ACTIVE, "capture not ACTIVE");
    unsigned long long id = 0;
    OK(kuStreamGetCaptureInfo(s, &st, &id));
    CHECK(st == KU_STREAM_CAPTURE_STATUS_ACTIVE && id >= 2,
          "capture info st=%d id=%llu", (int)st, id);
    EXPECT(kuStreamBeginCapture(s, KU_STREAM_CAPTURE_MODE_GLOBAL),
           KUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED);

    /* operations that cannot be represented refuse while capturing */
    EXPECT(kuStreamSynchronize(s), KUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED);
    EXPECT(kuStreamQuery(s), KUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED);
    EXPECT(kuMemcpyHtoD_v2(t1, (void *)&id, 4),
           KUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED);
    EXPECT(kuMemsetD32_v2(t1, 0, N), KUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED);

    uint32_t count = N;
    void *args1[4] = {&a, &b, &t1, &count};
    void *args2[4] = {&t1, &c, &t2, &count};
    OK(kuLaunchKernel(f, GRID, 1, 1, BLOCK, 1, 1, 0, s, args1, NULL));
    OK(kuLaunchKernel(f, GRID, 1, 1, BLOCK, 1, 1, 0, s, args2, NULL));
    /* nothing ran yet: capture only records */
    CHECK(!buf_is(t2, 6, 3), "capture executed instead of recording");

    /* graph launch into a capturing stream is refused */
    CUgraphExec dummy = NULL;
    CUgraph gd = NULL;
    OK(kuGraphCreate(&gd, 0));
    OK(kuGraphInstantiate(&dummy, gd, 0));
    EXPECT(kuGraphLaunch(dummy, s), KUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED);
    OK(kuGraphExecDestroy(dummy));
    OK(kuGraphDestroy(gd));

    CUgraph g = NULL;
    EXPECT(kuStreamEndCapture(NULL, &g), KUDA_ERROR_INVALID_HANDLE);
    OK(kuStreamEndCapture(s, &g));
    CHECK(g != NULL, "end capture returned NULL graph");
    OK(kuStreamIsCapturing(s, &st));
    CHECK(st == KU_STREAM_CAPTURE_STATUS_NONE, "stream still capturing");
    size_t nn = 0;
    OK(kuGraphGetNodes(g, NULL, &nn));
    CHECK(nn == 2, "captured %zu nodes, want 2", nn);

    CUgraphExec e = NULL;
    OK(kuGraphInstantiate(&e, g, 0));
    OK(kuGraphLaunch(e, NULL));
    CHECK(buf_is(t1, 3, 2), "captured stage 1 wrong");
    CHECK(buf_is(t2, 6, 3), "captured stage 2 wrong");
    OK(kuGraphExecDestroy(e));
    OK(kuGraphDestroy(g));

    /* capture again on the same stream works (id advances) */
    OK(kuStreamBeginCapture(s, KU_STREAM_CAPTURE_MODE_RELAXED));
    unsigned long long id2 = 0;
    OK(kuStreamGetCaptureInfo(s, &st, &id2));
    CHECK(id2 > id, "capture id did not advance");
    OK(kuStreamEndCapture(s, &g));
    OK(kuGraphDestroy(g));
    OK(kuStreamDestroy_v2(s));
}

/* ---- cross-stream fork/join through events ---- */
static void test_fork_join(CUfunction f, CUdeviceptr a, CUdeviceptr b,
                           CUdeviceptr c, CUdeviceptr d, CUdeviceptr t1,
                           CUdeviceptr t2, CUdeviceptr out)
{
    CUstream s1 = NULL, s2 = NULL;
    CUevent ev1 = NULL, ev2 = NULL;
    OK(kuStreamCreate(&s1, KU_STREAM_NON_BLOCKING));
    OK(kuStreamCreate(&s2, KU_STREAM_NON_BLOCKING));
    OK(kuEventCreate(&ev1, KU_EVENT_DISABLE_TIMING));
    OK(kuEventCreate(&ev2, KU_EVENT_DISABLE_TIMING));
    uint32_t count = N;
    void *args1[4] = {&a, &b, &t1, &count};
    void *args2[4] = {&t1, &c, &t2, &count};
    void *args3[4] = {&t2, &d, &out, &count};

    OK(kuStreamBeginCapture(s1, KU_STREAM_CAPTURE_MODE_GLOBAL));
    OK(kuLaunchKernel(f, GRID, 1, 1, BLOCK, 1, 1, 0, s1, args1, NULL));
    OK(kuEventRecord(ev1, s1));
    /* fork: waiting on the captured event pulls s2 into the same capture */
    OK(kuStreamWaitEvent(s2, ev1, 0));
    CUstreamCaptureStatus st2;
    OK(kuStreamIsCapturing(s2, &st2));
    CHECK(st2 == KU_STREAM_CAPTURE_STATUS_ACTIVE, "fork did not join capture");
    OK(kuLaunchKernel(f, GRID, 1, 1, BLOCK, 1, 1, 0, s2, args2, NULL));
    OK(kuEventRecord(ev2, s2));
    /* join back: s1 waits for s2's point */
    OK(kuStreamWaitEvent(s1, ev2, 0));
    OK(kuLaunchKernel(f, GRID, 1, 1, BLOCK, 1, 1, 0, s1, args3, NULL));

    CUgraph g = NULL;
    OK(kuStreamEndCapture(s2, &g));
    CHECK(g == NULL, "graph handed out while s1 still capturing");
    OK(kuStreamEndCapture(s1, &g));
    CHECK(g != NULL, "last end capture returned NULL");
    size_t nn = 0;
    OK(kuGraphGetNodes(g, NULL, &nn));
    /* 3 kernels + 2 empty join nodes (fork wait and join-back wait) */
    CHECK(nn == 5, "fork/join graph has %zu nodes, want 5", nn);

    CUgraphExec e = NULL;
    OK(kuGraphInstantiate(&e, g, 0));
    OK(kuGraphLaunch(e, NULL));
    CHECK(buf_is(out, 10, 4), "fork/join result wrong");
    OK(kuGraphExecDestroy(e));
    OK(kuGraphDestroy(g));

    /* waiting on an event recorded OUTSIDE the capture is unrepresentable */
    OK(kuEventRecord(ev1, NULL));
    OK(kuStreamBeginCapture(s1, KU_STREAM_CAPTURE_MODE_GLOBAL));
    EXPECT(kuStreamWaitEvent(s1, ev1, 0),
           KUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED);
    OK(kuStreamEndCapture(s1, &g));
    OK(kuGraphDestroy(g));

    OK(kuEventDestroy_v2(ev1));
    OK(kuEventDestroy_v2(ev2));
    OK(kuStreamDestroy_v2(s1));
    OK(kuStreamDestroy_v2(s2));
}

/* ---- destroy/invalidate paths ---- */
static void test_invalidate(CUfunction f, CUdeviceptr a, CUdeviceptr b,
                            CUdeviceptr t1)
{
    CUstream s1 = NULL, s2 = NULL;
    CUevent ev = NULL;
    OK(kuStreamCreate(&s1, KU_STREAM_NON_BLOCKING));
    OK(kuStreamCreate(&s2, KU_STREAM_NON_BLOCKING));
    OK(kuEventCreate(&ev, KU_EVENT_DISABLE_TIMING));
    uint32_t count = N;
    void *args[4] = {&a, &b, &t1, &count};

    OK(kuStreamBeginCapture(s1, KU_STREAM_CAPTURE_MODE_GLOBAL));
    OK(kuLaunchKernel(f, GRID, 1, 1, BLOCK, 1, 1, 0, s1, args, NULL));
    OK(kuEventRecord(ev, s1));
    OK(kuStreamWaitEvent(s2, ev, 0)); /* fork into s1's capture */

    /* destroying a capturing stream invalidates the whole capture */
    OK(kuStreamDestroy_v2(s1));
    CUstreamCaptureStatus st;
    OK(kuStreamIsCapturing(s2, &st));
    CHECK(st == KU_STREAM_CAPTURE_STATUS_INVALIDATED,
          "sibling stream not invalidated");
    EXPECT(kuLaunchKernel(f, GRID, 1, 1, BLOCK, 1, 1, 0, s2, args, NULL),
           KUDA_ERROR_STREAM_CAPTURE_INVALIDATED);
    EXPECT(kuStreamSynchronize(s2), KUDA_ERROR_STREAM_CAPTURE_INVALIDATED);
    CUgraph g = NULL;
    EXPECT(kuStreamEndCapture(s2, &g), KUDA_ERROR_STREAM_CAPTURE_INVALIDATED);
    EXPECT(kuStreamBeginCapture(s2, KU_STREAM_CAPTURE_MODE_GLOBAL),
           KUDA_ERROR_STREAM_CAPTURE_INVALIDATED);
    OK(kuStreamDestroy_v2(s2));
    OK(kuEventDestroy_v2(ev));

    /* module unload between instantiate and launch: exec refuses, no
     * dangling function dereference */
    CUmodule mod2 = NULL;
    CUfunction f2 = NULL;
    OK(kuModuleLoadData(&mod2, &add_module));
    OK(kuModuleGetFunction(&f2, mod2, add_kernel.name));
    CUgraph g2 = NULL;
    CUgraphNode n = NULL;
    KUDA_KERNEL_NODE_PARAMS p;
    void *args2[4] = {&a, &b, &t1, &count};
    node_params(&p, f2, args2);
    OK(kuGraphCreate(&g2, 0));
    OK(kuGraphAddKernelNode(&n, g2, NULL, 0, &p));
    CUgraphExec e2 = NULL;
    OK(kuGraphInstantiate(&e2, g2, 0));
    OK(kuModuleUnload(mod2));
    EXPECT(kuGraphLaunch(e2, NULL), KUDA_ERROR_INVALID_HANDLE);
    EXPECT(kuGraphInstantiate(&e2, g2, 0), KUDA_ERROR_INVALID_HANDLE);
    OK(kuGraphExecDestroy(e2));
    OK(kuGraphDestroy(g2));
}

/* ---- error table coverage for the new codes ---- */
static void test_errors(void)
{
    const char *s = NULL;
    OK(kuGetErrorName(KUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED, &s));
    CHECK(strcmp(s, "KUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED") == 0,
          "900 name: %s", s);
    OK(kuGetErrorName(KUDA_ERROR_STREAM_CAPTURE_INVALIDATED, &s));
    CHECK(strcmp(s, "KUDA_ERROR_STREAM_CAPTURE_INVALIDATED") == 0,
          "901 name: %s", s);
    OK(kuGetErrorName(KUDA_ERROR_GRAPH_EXEC_UPDATE_FAILURE, &s));
    CHECK(strcmp(s, "KUDA_ERROR_GRAPH_EXEC_UPDATE_FAILURE") == 0,
          "902 name: %s", s);
    OK(kuGetErrorString(KUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED, &s));
    CHECK(s && s[0], "900 has no description");
}

int main(void)
{
    OK(kuInit(0));
    int ndev = 0;
    OK(kuDeviceGetCount(&ndev));
    CHECK(ndev >= 1, "no sim device");
    CUcontext ctx = NULL;
    OK(kuCtxCreate_v2(&ctx, 0, 0));
    CUmodule mod = NULL;
    CUfunction f = NULL;
    OK(kuModuleLoadData(&mod, &add_module));
    OK(kuModuleGetFunction(&f, mod, add_kernel.name));

    /* device buffers (sim: host memory); a=1+i b=2+i c=3+i d=4+i */
    CUdeviceptr a, b, c, d, t1, t2, out;
    OK(kuMemAlloc_v2(&a, N * 4));
    OK(kuMemAlloc_v2(&b, N * 4));
    OK(kuMemAlloc_v2(&c, N * 4));
    OK(kuMemAlloc_v2(&d, N * 4));
    OK(kuMemAlloc_v2(&t1, N * 4));
    OK(kuMemAlloc_v2(&t2, N * 4));
    OK(kuMemAlloc_v2(&out, N * 4));
    uint32_t ha[N], hb[N], hc[N], hd[N];
    for (unsigned i = 0; i < N; i++) {
        ha[i] = 1 + i; hb[i] = 2 + i; hc[i] = 3 + i; hd[i] = 4 + i;
    }
    OK(kuMemcpyHtoD_v2(a, ha, N * 4));
    OK(kuMemcpyHtoD_v2(b, hb, N * 4));
    OK(kuMemcpyHtoD_v2(c, hc, N * 4));
    OK(kuMemcpyHtoD_v2(d, hd, N * 4));
    OK(kuMemsetD32_v2(t1, 0, N));
    OK(kuMemsetD32_v2(t2, 0, N));
    OK(kuMemsetD32_v2(out, 0, N));

    test_explicit(f, a, b, c, d, t1, t2, out);
    OK(kuMemsetD32_v2(t1, 0, N));
    OK(kuMemsetD32_v2(t2, 0, N));
    test_capture(f, a, b, c, t1, t2);
    OK(kuMemsetD32_v2(t1, 0, N));
    OK(kuMemsetD32_v2(t2, 0, N));
    OK(kuMemsetD32_v2(out, 0, N));
    test_fork_join(f, a, b, c, d, t1, t2, out);
    test_invalidate(f, a, b, t1);
    test_errors();

    /* context destroy cascades over graphs/execs still alive */
    CUgraph g = NULL;
    CUgraphExec e = NULL;
    OK(kuGraphCreate(&g, 0));
    OK(kuGraphInstantiate(&e, g, 0));
    OK(kuCtxDestroy_v2(ctx));
    EXPECT(kuGraphLaunch(e, NULL), KUDA_ERROR_INVALID_CONTEXT);
    EXPECT(kuGraphDestroy(g), KUDA_ERROR_INVALID_HANDLE);

    printf("%d PASS, %d FAIL\n", pass_count, fail_count);
    return fail_count ? 1 : 0;
}