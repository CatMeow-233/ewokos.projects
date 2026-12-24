/*
 * fake_cuda.c - an EXECUTING, adversarial stand-in for libcuda.so.1.
 *
 * Exports the cu* entry points that the C shim (kuda/backends/cuda_driver_b1)
 * and the Rust layer (kuda-cuda) use, and really runs the kernels through the
 * KUDA CPU simulator.  The simulator sources are compiled into this shared
 * library with -fvisibility=hidden, so their ku* symbols never clash with
 * the ku* symbols of the layer under test; only the cu* functions below are
 * exported (FC_API).
 *
 * Adversarial on purpose, but only within what the CUDA Driver API promises:
 *   - Everything that is asynchronous with respect to the host is queued and
 *     executed only when the API says it must have finished: a blocking
 *     device-to-host copy, cuCtxSynchronize, cuStreamSynchronize,
 *     cuEventSynchronize (up to that event), cuMemFree, cuMemFreeHost,
 *     cuModuleUnload and the release of the primary context.  cuEventQuery
 *     never makes progress.
 *   - Synchronous host-to-device copies snapshot the source at the call
 *     (the caller may reuse its buffer at once) but are queued in order.
 *   - Asynchronous host-to-device copies from page-locked memory read the
 *     source when they execute, so a staging buffer that is overwritten too
 *     early is caught.  From pageable memory they snapshot at the call.
 *   - Kernel arguments are copied at cuLaunchKernel, at node creation and at
 *     node update (as the real driver does); a graph launch snapshots the
 *     executable graph's current parameters.
 *   - Graph nodes run in dependency order, preferring the most recently
 *     added ready node, so a missing dependency changes the order.
 *   - The current context is per thread: a thread that did not call
 *     cuCtxSetCurrent gets CUDA_ERROR_INVALID_CONTEXT.
 *   - Only the legacy default stream (NULL) is accepted.
 *   - Errors raised while executing queued work are sticky and returned by
 *     every later call that synchronises.
 *   - Stricter than a real driver where a real card would fault or corrupt
 *     memory silently (so that a layer bug shows here as an error):
 *     device operands of memsets and copies, direct or in graph nodes, must
 *     lie inside a live allocation; a graph memcpy node's host operand must
 *     be page-locked memory and a device operand must not be host memory;
 *     an exec update of a memcpy or memset node fails with INVALID_VALUE
 *     once an operand the node had at instantiation was freed (the
 *     documented rule: the original operands' mappings must not change);
 *     a graph launch fails with INVALID_VALUE when a memcpy or memset node
 *     refers to an allocation that was freed, even if a new allocation got
 *     the same address; dynamic shared memory above 48 KiB is rejected
 *     (there is no cuFuncSetAttribute opt-in here).
 *
 * Environment (read at cuInit):
 *   FAKE_CUDA_REPORT=<file>     at exit write call counts and digests there
 *   FAKE_CUDA_STATE_DIGEST=N    hash all live device memory at every N-th
 *                               blocking device-to-host copy, the first one
 *                               included (into the state digest; 0 = never)
 *   FAKE_CUDA_FAULT_KERNEL=1    (read when a kernel runs, so a test can set it
 *                               at any time) the kernel fails with
 *                               CUDA_ERROR_LAUNCH_FAILED, which is sticky:
 *                               launches, allocations and synchronising calls
 *                               return it until the context is released
 *   FAKE_CUDA_NO_PARAMINFO=1    cuFuncGetParamInfo answers NOT_SUPPORTED
 *   FAKE_CUDA_NO_GRAPHS=1       graph entry points answer NOT_SUPPORTED
 *
 * Not thread-safe by design of the simulator: one global lock serialises
 * every entry point.
 */
#include "internal.h"
#include <kuda_sim.h>

#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define FC_API __attribute__((visibility("default")))

typedef int fc_res;     /* CUresult numbers (kuda.h uses the same values) */
typedef unsigned long long fc_dptr;

enum {
    FC_SUCCESS = 0,
    FC_INVALID_VALUE = 1,
    FC_OUT_OF_MEMORY = 2,
    FC_NOT_INITIALIZED = 3,
    FC_INVALID_CONTEXT = 201,
    FC_INVALID_HANDLE = 400,
    FC_NOT_READY = 600,
    FC_LAUNCH_FAILED = 719,
    FC_NOT_SUPPORTED = 801,
};

/* ---------------------------------------------------------------- */
/* call counters                                                     */
/* ---------------------------------------------------------------- */

#define FC_CALLS(X) \
    X(cuInit) X(cuDriverGetVersion) X(cuDeviceGetCount) X(cuDeviceGet) \
    X(cuDeviceGetName) X(cuDeviceGetAttribute) X(cuDevicePrimaryCtxSetFlags) \
    X(cuDevicePrimaryCtxRetain) X(cuDevicePrimaryCtxRelease) X(cuCtxSetCurrent) \
    X(cuCtxSynchronize) X(cuModuleLoad) X(cuModuleUnload) X(cuModuleGetFunction) \
    X(cuFuncGetAttribute) X(cuFuncGetParamInfo) \
    X(cuOccupancyMaxActiveBlocksPerMultiprocessor) X(cuMemAlloc) X(cuMemFree) \
    X(cuMemsetD32) X(cuMemsetD32Async) X(cuMemcpyHtoD) X(cuMemcpyHtoDAsync) \
    X(cuMemcpyDtoH) X(cuMemcpyDtoD) X(cuMemcpyDtoDAsync) X(cuMemHostAlloc) \
    X(cuMemFreeHost) X(cuLaunchKernel) X(cuLaunchKernelEx) X(cuStreamSynchronize) X(cuEventCreate) \
    X(cuEventRecord) X(cuEventSynchronize) X(cuEventQuery) X(cuEventDestroy) \
    X(cuGraphCreate) X(cuGraphDestroy) X(cuGraphAddKernelNode) \
    X(cuGraphAddMemcpyNode) X(cuGraphAddMemsetNode) X(cuGraphInstantiate) \
    X(cuGraphExecKernelNodeSetParams) X(cuGraphExecMemcpyNodeSetParams) \
    X(cuGraphExecMemsetNodeSetParams) X(cuGraphLaunch) X(cuGraphExecDestroy) \
    X(cuGetErrorString) X(cuGetErrorName)

#define FC_ENUM(n) C_##n,
enum { FC_CALLS(FC_ENUM) C_COUNT };
#define FC_NAME(n) #n,
static const char *const call_names[] = { FC_CALLS(FC_NAME) };

static unsigned long long call_count[C_COUNT];
static unsigned long long kernels_run, d2h_bytes, d2h_count;
static uint64_t d2h_digest = 1469598103934665603ull;   /* FNV-1a offset */
static uint64_t state_digest = 1469598103934665603ull;
static unsigned long long state_snapshots;

static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;
#define LOCK()   pthread_mutex_lock(&g_mu)
#define UNLOCK() pthread_mutex_unlock(&g_mu)

static int env_on(const char *name)
{
    const char *v = getenv(name);
    return v && strcmp(v, "1") == 0;
}

static uint64_t fnv(uint64_t h, const void *p, size_t n)
{
    const unsigned char *b = (const unsigned char *)p;
    /* word-at-a-time variant of FNV-1a: order sensitive, fast enough */
    while (n >= 8) {
        uint64_t w;
        memcpy(&w, b, 8);
        h = (h ^ w) * 1099511628211ull;
        b += 8;
        n -= 8;
    }
    while (n--) {
        h = (h ^ *b++) * 1099511628211ull;
    }
    return h;
}

/* ---------------------------------------------------------------- */
/* state                                                             */
/* ---------------------------------------------------------------- */

struct fc_ctx {
    unsigned magic;
    int refs;
    CUcontext sim;
};
#define CTX_MAGIC 0x43544658u

static struct fc_ctx g_ctx = { CTX_MAGIC, 0, NULL };
static __thread struct fc_ctx *tls_cur;
static int g_inited;
static int g_no_paraminfo, g_no_graphs;
static unsigned long g_state_every; /* 0 = no state digest */
static fc_res g_sticky;            /* first error raised by queued work */

struct alloc {
    fc_dptr p;
    size_t n;
    unsigned long long id;          /* never reused, unlike the address */
};
static struct alloc *allocs;
static size_t nallocs, capallocs;
static unsigned long long alloc_next_id = 1;

/* Id of the live allocation holding [p, p + n), 0 when there is none. */
static unsigned long long alloc_id(fc_dptr p, size_t n)
{
    for (size_t i = 0; i < nallocs; i++)
        if (p >= allocs[i].p && n <= allocs[i].n && p - allocs[i].p <= allocs[i].n - n)
            return allocs[i].id;
    return 0;
}

static int alloc_live(unsigned long long id)
{
    for (size_t i = 0; i < nallocs; i++)
        if (allocs[i].id == id)
            return 1;
    return 0;
}

#define FC_SMEM_MAX (48u * 1024u)

struct pinned {
    char *p;
    size_t n;
};
static struct pinned *pins;
static size_t npins, cappins;

static int is_pinned(const void *p, size_t n)
{
    const char *c = (const char *)p;
    for (size_t i = 0; i < npins; i++)
        if (c >= pins[i].p && c + n <= pins[i].p + pins[i].n)
            return 1;
    return 0;
}

/* Kernel launch description with its own copy of the argument bytes. */
struct klaunch {
    CUfunction f;
    unsigned grid[3], block[3], smem;
    unsigned nparams;
    unsigned char *args;            /* concatenated, KUDA_MAX_PARAMS slots */
    unsigned off[KUDA_MAX_PARAMS];
};

enum qkind { Q_LAUNCH, Q_H2D_COPY, Q_H2D_LIVE, Q_D2D, Q_D2H_LIVE, Q_SET32, Q_EVENT, Q_GRAPH };

struct gnode;
struct qitem {
    enum qkind kind;
    struct klaunch k;               /* Q_LAUNCH */
    fc_dptr dst, src;               /* copies, memset (src = value) */
    void *host;                     /* Q_H2D_COPY: owned; Q_H2D_LIVE/Q_D2H_LIVE: borrowed */
    size_t n;
    struct fc_event *ev;            /* Q_EVENT */
    unsigned long long ev_seq;
    struct gnode *gnodes;           /* Q_GRAPH: owned snapshot */
    size_t ngnodes;
};

static struct qitem *queue;
static size_t qlen, qcap;

struct fc_event {
    unsigned magic;
    unsigned long long recorded;    /* sequence of the last record (0: never) */
    unsigned long long done;        /* sequence that has executed */
};
#define EV_MAGIC 0x45564e54u
static unsigned long long ev_seq_next = 1;

/* graphs */
enum gkind { G_KERNEL, G_MEMCPY, G_MEMSET };
struct gnode {
    enum gkind kind;
    struct klaunch k;
    int cpy_kind;                   /* 0 d2d, 1 h2d (host src), 2 d2h (host dst) */
    fc_dptr dst, src;
    void *host;
    size_t n;
    unsigned value;
    size_t *deps;
    size_t ndeps;
    /* memcpy / memset nodes: allocations of the device operands, now and
     * at instantiation (0: no device operand) */
    unsigned long long dst_id, src_id, inst_dst_id, inst_src_id;
};

struct fc_graph {
    unsigned magic;
    struct gnode *nodes;
    size_t n, cap;
};
#define GRAPH_MAGIC 0x47525048u

struct fc_exec {
    unsigned magic;
    struct fc_graph *from;
    struct gnode *nodes;
    size_t n;
};
#define EXEC_MAGIC 0x47455843u

/* Exec updates of memcpy / memset nodes: the operands the node had at
 * instantiation must still be mapped. */
static int inst_operands_live(const struct gnode *n)
{
    return (!n->inst_dst_id || alloc_live(n->inst_dst_id)) &&
           (!n->inst_src_id || alloc_live(n->inst_src_id));
}

/* Node handles name (graph, index). */
struct fc_node {
    struct fc_graph *g;
    size_t idx;
};

/* ---------------------------------------------------------------- */
/* helpers                                                           */
/* ---------------------------------------------------------------- */

static fc_res need_ctx(void)
{
    if (!g_inited)
        return FC_NOT_INITIALIZED;
    if (tls_cur != &g_ctx || g_ctx.refs <= 0 || !g_ctx.sim)
        return FC_INVALID_CONTEXT;
    return FC_SUCCESS;
}

static int stream_ok(void *s)
{
    return s == NULL;    /* legacy default stream only */
}

static void *xmalloc(size_t n)
{
    void *p = malloc(n ? n : 1);
    if (!p) {
        fprintf(stderr, "fake_cuda：記憶體不足\n");
        abort();
    }
    return p;
}

static fc_res klaunch_make(struct klaunch *k, CUfunction f,
                           const unsigned grid[3], const unsigned block[3],
                           unsigned smem, void **params, void **extra)
{
    if (!kuda_func_live(f))
        return FC_INVALID_HANDLE;
    if (extra)
        return FC_NOT_SUPPORTED;
    for (int i = 0; i < 3; i++)
        if (grid[i] == 0 || block[i] == 0)
            return FC_INVALID_VALUE;
    if ((unsigned long long)block[0] * block[1] * block[2] > 1024)
        return FC_INVALID_VALUE;
    if (smem > FC_SMEM_MAX)
        return FC_INVALID_VALUE;
    const struct kuda_kernel_info *ki = f->kernel;
    size_t total = 0;
    k->f = f;
    memcpy(k->grid, grid, sizeof(k->grid));
    memcpy(k->block, block, sizeof(k->block));
    k->smem = smem;
    k->nparams = ki->nparams;
    for (unsigned i = 0; i < ki->nparams; i++) {
        k->off[i] = (unsigned)total;
        total += (ki->params[i].size + 15u) & ~15u;
    }
    k->args = (unsigned char *)xmalloc(total);
    memset(k->args, 0x5a, total);
    for (unsigned i = 0; i < ki->nparams; i++) {
        if (ki->params[i].size == 0)
            continue;
        if (!params || !params[i]) {
            free(k->args);
            k->args = NULL;
            return FC_INVALID_VALUE;
        }
        memcpy(k->args + k->off[i], params[i], ki->params[i].size);
    }
    return FC_SUCCESS;
}

static void klaunch_copy(struct klaunch *dst, const struct klaunch *src)
{
    size_t total = 0;
    const struct kuda_kernel_info *ki = src->f->kernel;
    for (unsigned i = 0; i < ki->nparams; i++)
        total += (ki->params[i].size + 15u) & ~15u;
    *dst = *src;
    dst->args = (unsigned char *)xmalloc(total);
    memcpy(dst->args, src->args, total);
}

static fc_res klaunch_run(const struct klaunch *k)
{
    void *ptrs[KUDA_MAX_PARAMS];
    static unsigned char dummy[16];
    for (unsigned i = 0; i < k->nparams; i++)
        ptrs[i] = k->f->kernel->params[i].size ? (void *)(k->args + k->off[i]) : (void *)dummy;
    if (env_on("FAKE_CUDA_FAULT_KERNEL"))
        return FC_LAUNCH_FAILED;
    kernels_run++;
    return (fc_res)kuLaunchKernel(k->f, k->grid[0], k->grid[1], k->grid[2],
                                  k->block[0], k->block[1], k->block[2],
                                  k->smem, NULL, ptrs, NULL);
}

static void qpush(const struct qitem *it)
{
    if (qlen == qcap) {
        qcap = qcap ? qcap * 2 : 256;
        queue = (struct qitem *)realloc(queue, qcap * sizeof(*queue));
        if (!queue) {
            fprintf(stderr, "fake_cuda：記憶體不足\n");
            abort();
        }
    }
    queue[qlen++] = *it;
}

static void gnodes_free(struct gnode *n, size_t cnt)
{
    for (size_t i = 0; i < cnt; i++) {
        free(n[i].k.args);
        free(n[i].deps);
    }
    free(n);
}

static fc_res copy_run(int kind, fc_dptr dst, fc_dptr src, void *host, size_t n)
{
    switch (kind) {
    case 0:
        return (fc_res)kuMemcpyDtoD(dst, src, n);
    case 1:
        return (fc_res)kuMemcpyHtoD(dst, host, n);
    default:
        return (fc_res)kuMemcpyDtoH(host, src, n);
    }
}

static fc_res graph_run(struct gnode *nodes, size_t n)
{
    unsigned char *done = (unsigned char *)calloc(n ? n : 1, 1);
    fc_res r = FC_SUCCESS;
    for (size_t step = 0; step < n && r == FC_SUCCESS; step++) {
        /* the most recently added node whose dependencies have all run */
        size_t pick = n;
        for (size_t i = n; i-- > 0;) {
            if (done[i])
                continue;
            int ready = 1;
            for (size_t d = 0; d < nodes[i].ndeps; d++)
                if (!done[nodes[i].deps[d]])
                    ready = 0;
            if (ready) {
                pick = i;
                break;
            }
        }
        if (pick == n) {
            r = FC_INVALID_VALUE;   /* cycle: cannot happen with valid input */
            break;
        }
        struct gnode *g = &nodes[pick];
        if (g->kind == G_KERNEL) {
            r = klaunch_run(&g->k);
            if (r != FC_SUCCESS)
                fprintf(stderr, "fake_cuda：graph 節點 %zu（核心 %s）執行失敗，錯誤 %d\n",
                        pick, g->k.f->kernel->name, r);
        } else if (g->kind == G_MEMCPY) {
            r = copy_run(g->cpy_kind, g->dst, g->src, g->host, g->n);
        } else {
            r = (fc_res)kuMemsetD32(g->dst, g->value, g->n);
        }
        done[pick] = 1;
    }
    free(done);
    return r;
}

static const char *qkind_name(enum qkind k)
{
    switch (k) {
    case Q_LAUNCH: return "發射 ";
    case Q_H2D_COPY: case Q_H2D_LIVE: return "上傳";
    case Q_D2H_LIVE: return "讀回";
    case Q_D2D: return "裝置內複製";
    case Q_SET32: return "記憶體設定";
    case Q_EVENT: return "event";
    case Q_GRAPH: return "graph";
    }
    return "?";
}

/* Executes queued items [0, upto) and removes them from the queue. */
static void qrun(size_t upto)
{
    for (size_t i = 0; i < upto; i++) {
        struct qitem *it = &queue[i];
        fc_res r = FC_SUCCESS;
        if (g_sticky == FC_SUCCESS) {
            switch (it->kind) {
            case Q_LAUNCH:
                r = klaunch_run(&it->k);
                break;
            case Q_H2D_COPY:
            case Q_H2D_LIVE:
                r = (fc_res)kuMemcpyHtoD(it->dst, it->host, it->n);
                break;
            case Q_D2H_LIVE:
                r = (fc_res)kuMemcpyDtoH(it->host, it->src, it->n);
                break;
            case Q_D2D:
                r = (fc_res)kuMemcpyDtoD(it->dst, it->src, it->n);
                break;
            case Q_SET32:
                r = (fc_res)kuMemsetD32(it->dst, (unsigned)it->src, it->n);
                break;
            case Q_EVENT:
                if (it->ev->magic == EV_MAGIC && it->ev_seq > it->ev->done)
                    it->ev->done = it->ev_seq;
                break;
            case Q_GRAPH:
                r = graph_run(it->gnodes, it->ngnodes);
                break;
            }
            if (r != FC_SUCCESS) {
                g_sticky = r;
                fprintf(stderr, "fake_cuda：排隊的工作執行失敗（%s%s，錯誤 %d）；之後的同步呼叫都回傳這個錯誤\n",
                        qkind_name(it->kind), it->kind == Q_LAUNCH ? it->k.f->kernel->name : "", r);
            }
        } else if (it->kind == Q_EVENT && it->ev->magic == EV_MAGIC) {
            /* a failed context still completes its events */
            if (it->ev_seq > it->ev->done)
                it->ev->done = it->ev_seq;
        }
        free(it->k.args);
        if (it->kind == Q_H2D_COPY)
            free(it->host);
        if (it->kind == Q_GRAPH)
            gnodes_free(it->gnodes, it->ngnodes);
    }
    memmove(queue, queue + upto, (qlen - upto) * sizeof(*queue));
    qlen -= upto;
}

static void drain(void)
{
    qrun(qlen);
}

static void state_snapshot(void)
{
    for (size_t i = 0; i < nallocs; i++) {
        state_digest = fnv(state_digest, &allocs[i].n, sizeof(allocs[i].n));
        state_digest = fnv(state_digest, (const void *)(uintptr_t)allocs[i].p, allocs[i].n);
    }
    state_snapshots++;
}

/* ---------------------------------------------------------------- */
/* report                                                            */
/* ---------------------------------------------------------------- */

static void report(void)
{
    const char *path = getenv("FAKE_CUDA_REPORT");
    if (!path || !*path)
        return;
    FILE *f = fopen(path, "w");
    if (!f)
        return;
    unsigned long long total = 0;
    for (int i = 0; i < C_COUNT; i++)
        total += call_count[i];
    fprintf(f, "d2h_digest %016llx\n", (unsigned long long)d2h_digest);
    fprintf(f, "state_digest %016llx\n", (unsigned long long)state_digest);
    fprintf(f, "state_snapshots %llu\n", state_snapshots);
    fprintf(f, "d2h_count %llu\n", d2h_count);
    fprintf(f, "d2h_bytes %llu\n", d2h_bytes);
    fprintf(f, "kernels_run %llu\n", kernels_run);
    fprintf(f, "sticky_error %d\n", g_sticky);
    fprintf(f, "calls_total %llu\n", total);
    for (int i = 0; i < C_COUNT; i++)
        if (call_count[i])
            fprintf(f, "call %s %llu\n", call_names[i], call_count[i]);
    fclose(f);
}

#define COUNT(n) (call_count[C_##n]++)

/* ---------------------------------------------------------------- */
/* init / device                                                     */
/* ---------------------------------------------------------------- */

FC_API fc_res cuInit(unsigned int flags)
{
    LOCK();
    COUNT(cuInit);
    if (flags != 0) {
        UNLOCK();
        return FC_INVALID_VALUE;
    }
    if (!g_inited) {
        if (kuInit(0) != KUDA_SUCCESS) {
            UNLOCK();
            return FC_NOT_INITIALIZED;
        }
        g_no_paraminfo = env_on("FAKE_CUDA_NO_PARAMINFO");
        g_no_graphs = env_on("FAKE_CUDA_NO_GRAPHS");
        {
            const char *every = getenv("FAKE_CUDA_STATE_DIGEST");
            g_state_every = every ? strtoul(every, NULL, 10) : 0;
        }
        atexit(report);
        g_inited = 1;
    }
    UNLOCK();
    return FC_SUCCESS;
}

FC_API fc_res cuDriverGetVersion(int *v)
{
    LOCK();
    COUNT(cuDriverGetVersion);
    UNLOCK();
    if (!v)
        return FC_INVALID_VALUE;
    *v = 12080;
    return FC_SUCCESS;
}

FC_API fc_res cuDeviceGetCount(int *count)
{
    fc_res r;
    LOCK();
    COUNT(cuDeviceGetCount);
    r = g_inited ? (fc_res)kuDeviceGetCount(count) : FC_NOT_INITIALIZED;
    UNLOCK();
    return r;
}

FC_API fc_res cuDeviceGet(int *dev, int ordinal)
{
    fc_res r;
    LOCK();
    COUNT(cuDeviceGet);
    r = g_inited ? (fc_res)kuDeviceGet(dev, ordinal) : FC_NOT_INITIALIZED;
    UNLOCK();
    return r;
}

FC_API fc_res cuDeviceGetName(char *name, int len, int dev)
{
    fc_res r;
    LOCK();
    COUNT(cuDeviceGetName);
    r = g_inited ? (fc_res)kuDeviceGetName(name, len, dev) : FC_NOT_INITIALIZED;
    UNLOCK();
    return r;
}

FC_API fc_res cuDeviceGetAttribute(int *pi, int attrib, int dev)
{
    fc_res r;
    LOCK();
    COUNT(cuDeviceGetAttribute);
    r = g_inited ? (fc_res)kuDeviceGetAttribute(pi, (CUdevice_attribute)attrib, dev)
                 : FC_NOT_INITIALIZED;
    UNLOCK();
    return r;
}

/* ---------------------------------------------------------------- */
/* primary context                                                   */
/* ---------------------------------------------------------------- */

FC_API fc_res cuDevicePrimaryCtxSetFlags_v2(int dev, unsigned int flags)
{
    (void)dev;
    (void)flags;
    LOCK();
    COUNT(cuDevicePrimaryCtxSetFlags);
    UNLOCK();
    return FC_SUCCESS;
}
FC_API fc_res cuDevicePrimaryCtxSetFlags(int dev, unsigned int flags)
{
    return cuDevicePrimaryCtxSetFlags_v2(dev, flags);
}

FC_API fc_res cuDevicePrimaryCtxRetain(void **pctx, int dev)
{
    LOCK();
    COUNT(cuDevicePrimaryCtxRetain);
    if (!g_inited) {
        UNLOCK();
        return FC_NOT_INITIALIZED;
    }
    if (!pctx || dev != 0) {
        UNLOCK();
        return FC_INVALID_VALUE;
    }
    if (g_ctx.refs == 0) {
        CUcontext c;
        CUresult r = kuCtxCreate(&c, 0, 0);
        if (r != KUDA_SUCCESS) {
            UNLOCK();
            return (fc_res)r;
        }
        g_ctx.sim = c;
        g_sticky = FC_SUCCESS;
    }
    g_ctx.refs++;
    *pctx = &g_ctx;
    UNLOCK();
    return FC_SUCCESS;
}

FC_API fc_res cuDevicePrimaryCtxRelease_v2(int dev)
{
    LOCK();
    COUNT(cuDevicePrimaryCtxRelease);
    if (dev != 0 || g_ctx.refs <= 0) {
        UNLOCK();
        return FC_INVALID_CONTEXT;
    }
    if (--g_ctx.refs == 0) {
        drain();
        kuCtxDestroy(g_ctx.sim);
        g_ctx.sim = NULL;
        nallocs = 0;
    }
    UNLOCK();
    return FC_SUCCESS;
}
FC_API fc_res cuDevicePrimaryCtxRelease(int dev)
{
    return cuDevicePrimaryCtxRelease_v2(dev);
}

FC_API fc_res cuCtxSetCurrent(void *ctx)
{
    LOCK();
    COUNT(cuCtxSetCurrent);
    if (ctx && ctx != &g_ctx) {
        UNLOCK();
        return FC_INVALID_CONTEXT;
    }
    tls_cur = (struct fc_ctx *)ctx;
    UNLOCK();
    return FC_SUCCESS;
}

FC_API fc_res cuCtxSynchronize(void)
{
    fc_res r;
    LOCK();
    COUNT(cuCtxSynchronize);
    r = need_ctx();
    if (r == FC_SUCCESS) {
        drain();
        r = g_sticky;
    }
    UNLOCK();
    return r;
}

FC_API fc_res cuStreamSynchronize(void *s)
{
    fc_res r;
    LOCK();
    COUNT(cuStreamSynchronize);
    r = need_ctx();
    if (r == FC_SUCCESS && !stream_ok(s))
        r = FC_INVALID_HANDLE;
    if (r == FC_SUCCESS) {
        drain();
        r = g_sticky;
    }
    UNLOCK();
    return r;
}

/* ---------------------------------------------------------------- */
/* modules and functions                                             */
/* ---------------------------------------------------------------- */

FC_API fc_res cuModuleLoad(void **mod, const char *fname)
{
    fc_res r;
    LOCK();
    COUNT(cuModuleLoad);
    r = need_ctx();
    if (r == FC_SUCCESS)
        r = (fc_res)kuModuleLoad((CUmodule *)mod, fname);
    UNLOCK();
    return r;
}

FC_API fc_res cuModuleUnload(void *mod)
{
    fc_res r;
    LOCK();
    COUNT(cuModuleUnload);
    r = need_ctx();
    if (r == FC_SUCCESS) {
        drain();
        r = (fc_res)kuModuleUnload((CUmodule)mod);
    }
    UNLOCK();
    return r;
}

FC_API fc_res cuModuleGetFunction(void **fn, void *mod, const char *name)
{
    fc_res r;
    LOCK();
    COUNT(cuModuleGetFunction);
    r = need_ctx();
    if (r == FC_SUCCESS)
        r = (fc_res)kuModuleGetFunction((CUfunction *)fn, (CUmodule)mod, name);
    UNLOCK();
    return r;
}

FC_API fc_res cuFuncGetAttribute(int *pi, int attrib, void *fn)
{
    fc_res r;
    LOCK();
    COUNT(cuFuncGetAttribute);
    r = need_ctx();
    if (r == FC_SUCCESS)
        r = (fc_res)kuFuncGetAttribute(pi, (CUfunction_attribute)attrib, (CUfunction)fn);
    UNLOCK();
    return r;
}

FC_API fc_res cuFuncGetParamInfo(void *fn, size_t index, size_t *off, size_t *size)
{
    fc_res r;
    LOCK();
    COUNT(cuFuncGetParamInfo);
    r = need_ctx();
    if (r == FC_SUCCESS && g_no_paraminfo)
        r = FC_NOT_SUPPORTED;
    if (r == FC_SUCCESS && (!kuda_func_live((CUfunction)fn) || !off || !size))
        r = FC_INVALID_VALUE;
    if (r == FC_SUCCESS) {
        const struct kuda_kernel_info *k = ((CUfunction)fn)->kernel;
        if (index >= k->nparams || k->params[index].size == 0) {
            r = FC_INVALID_VALUE;
        } else {
            *off = k->params[index].offset;
            *size = k->params[index].size;
        }
    }
    UNLOCK();
    return r;
}

FC_API fc_res cuOccupancyMaxActiveBlocksPerMultiprocessor(int *nb, void *fn, int bs, size_t dyn)
{
    fc_res r;
    LOCK();
    COUNT(cuOccupancyMaxActiveBlocksPerMultiprocessor);
    r = need_ctx();
    if (r == FC_SUCCESS)
        r = (fc_res)kuOccupancyMaxActiveBlocksPerMultiprocessor(nb, (CUfunction)fn, bs, dyn);
    UNLOCK();
    return r;
}

/* ---------------------------------------------------------------- */
/* memory                                                            */
/* ---------------------------------------------------------------- */

FC_API fc_res cuMemAlloc_v2(fc_dptr *p, size_t n)
{
    fc_res r;
    LOCK();
    COUNT(cuMemAlloc);
    r = need_ctx();
    if (r == FC_SUCCESS && g_sticky == FC_LAUNCH_FAILED)
        r = g_sticky;
    if (r == FC_SUCCESS)
        r = (fc_res)kuMemAlloc(p, n);
    if (r == FC_SUCCESS) {
        /* fresh device memory holds garbage, not zeros */
        memset((void *)(uintptr_t)*p, 0xa7, n);
        if (nallocs == capallocs) {
            capallocs = capallocs ? capallocs * 2 : 64;
            allocs = (struct alloc *)realloc(allocs, capallocs * sizeof(*allocs));
        }
        allocs[nallocs].p = *p;
        allocs[nallocs].n = n;
        allocs[nallocs].id = alloc_next_id++;
        nallocs++;
    }
    UNLOCK();
    return r;
}
FC_API fc_res cuMemAlloc(fc_dptr *p, size_t n)
{
    return cuMemAlloc_v2(p, n);
}

FC_API fc_res cuMemFree_v2(fc_dptr p)
{
    fc_res r;
    LOCK();
    COUNT(cuMemFree);
    r = need_ctx();
    if (r == FC_SUCCESS) {
        drain();
        r = (fc_res)kuMemFree(p);
    }
    if (r == FC_SUCCESS) {
        for (size_t i = 0; i < nallocs; i++)
            if (allocs[i].p == p) {
                allocs[i] = allocs[--nallocs];
                break;
            }
    }
    UNLOCK();
    return r;
}
FC_API fc_res cuMemFree(fc_dptr p)
{
    return cuMemFree_v2(p);
}

FC_API fc_res cuMemHostAlloc(void **pp, size_t n, unsigned int flags)
{
    (void)flags;
    LOCK();
    COUNT(cuMemHostAlloc);
    fc_res r = need_ctx();
    if (r == FC_SUCCESS && (!pp || n == 0))
        r = FC_INVALID_VALUE;
    if (r == FC_SUCCESS) {
        char *p = (char *)malloc(n);
        if (!p) {
            r = FC_OUT_OF_MEMORY;
        } else {
            memset(p, 0xb3, n);
            if (npins == cappins) {
                cappins = cappins ? cappins * 2 : 8;
                pins = (struct pinned *)realloc(pins, cappins * sizeof(*pins));
            }
            pins[npins].p = p;
            pins[npins].n = n;
            npins++;
            *pp = p;
        }
    }
    UNLOCK();
    return r;
}

FC_API fc_res cuMemFreeHost(void *p)
{
    LOCK();
    COUNT(cuMemFreeHost);
    fc_res r = FC_INVALID_VALUE;
    drain();
    for (size_t i = 0; i < npins; i++)
        if (pins[i].p == p) {
            free(p);
            pins[i] = pins[--npins];
            r = FC_SUCCESS;
            break;
        }
    UNLOCK();
    return r;
}

FC_API fc_res cuMemsetD32_v2(fc_dptr dst, unsigned int v, size_t n)
{
    LOCK();
    COUNT(cuMemsetD32);
    fc_res r = need_ctx();
    if (r == FC_SUCCESS && n && (n > SIZE_MAX / 4 || !alloc_id(dst, n * 4)))
        r = FC_INVALID_VALUE;
    if (r == FC_SUCCESS) {
        struct qitem it;
        memset(&it, 0, sizeof(it));
        it.kind = Q_SET32;
        it.dst = dst;
        it.src = v;
        it.n = n;
        qpush(&it);
    }
    UNLOCK();
    return r;
}
FC_API fc_res cuMemsetD32(fc_dptr dst, unsigned int v, size_t n)
{
    return cuMemsetD32_v2(dst, v, n);
}

FC_API fc_res cuMemsetD32Async(fc_dptr dst, unsigned int v, size_t n, void *s)
{
    if (!stream_ok(s))
        return FC_INVALID_HANDLE;
    fc_res r = cuMemsetD32_v2(dst, v, n);
    LOCK();
    call_count[C_cuMemsetD32]--;
    COUNT(cuMemsetD32Async);
    UNLOCK();
    return r;
}

static fc_res h2d(fc_dptr dst, const void *src, size_t n, int async)
{
    fc_res r = need_ctx();
    if (r != FC_SUCCESS)
        return r;
    if (!src && n)
        return FC_INVALID_VALUE;
    if (n && !alloc_id(dst, n))
        return FC_INVALID_VALUE;
    struct qitem it;
    memset(&it, 0, sizeof(it));
    it.dst = dst;
    it.n = n;
    if (async && is_pinned(src, n)) {
        it.kind = Q_H2D_LIVE;
        it.host = (void *)src;
    } else {
        it.kind = Q_H2D_COPY;
        it.host = xmalloc(n);
        memcpy(it.host, src, n);
    }
    qpush(&it);
    return FC_SUCCESS;
}

FC_API fc_res cuMemcpyHtoD_v2(fc_dptr dst, const void *src, size_t n)
{
    LOCK();
    COUNT(cuMemcpyHtoD);
    fc_res r = h2d(dst, src, n, 0);
    UNLOCK();
    return r;
}
FC_API fc_res cuMemcpyHtoD(fc_dptr dst, const void *src, size_t n)
{
    return cuMemcpyHtoD_v2(dst, src, n);
}

FC_API fc_res cuMemcpyHtoDAsync_v2(fc_dptr dst, const void *src, size_t n, void *s)
{
    LOCK();
    COUNT(cuMemcpyHtoDAsync);
    fc_res r = stream_ok(s) ? h2d(dst, src, n, 1) : FC_INVALID_HANDLE;
    UNLOCK();
    return r;
}

FC_API fc_res cuMemcpyDtoH_v2(void *dst, fc_dptr src, size_t n)
{
    LOCK();
    COUNT(cuMemcpyDtoH);
    fc_res r = need_ctx();
    if (r == FC_SUCCESS) {
        drain();
        r = g_sticky;
    }
    if (r == FC_SUCCESS && n && (!dst || !alloc_id(src, n)))
        r = FC_INVALID_VALUE;
    if (r == FC_SUCCESS)
        r = (fc_res)kuMemcpyDtoH(dst, src, n);
    if (r == FC_SUCCESS) {
        d2h_digest = fnv(d2h_digest, dst, n);
        d2h_bytes += n;
        if (g_state_every && d2h_count % g_state_every == 0)
            state_snapshot();
        d2h_count++;
    }
    UNLOCK();
    return r;
}
FC_API fc_res cuMemcpyDtoH(void *dst, fc_dptr src, size_t n)
{
    return cuMemcpyDtoH_v2(dst, src, n);
}

static fc_res d2d(fc_dptr dst, fc_dptr src, size_t n)
{
    fc_res r = need_ctx();
    if (r == FC_SUCCESS && n && (!alloc_id(dst, n) || !alloc_id(src, n)))
        r = FC_INVALID_VALUE;
    if (r == FC_SUCCESS) {
        struct qitem it;
        memset(&it, 0, sizeof(it));
        it.kind = Q_D2D;
        it.dst = dst;
        it.src = src;
        it.n = n;
        qpush(&it);
    }
    return r;
}

FC_API fc_res cuMemcpyDtoD_v2(fc_dptr dst, fc_dptr src, size_t n)
{
    LOCK();
    COUNT(cuMemcpyDtoD);
    fc_res r = d2d(dst, src, n);
    UNLOCK();
    return r;
}
FC_API fc_res cuMemcpyDtoD(fc_dptr dst, fc_dptr src, size_t n)
{
    return cuMemcpyDtoD_v2(dst, src, n);
}

FC_API fc_res cuMemcpyDtoDAsync_v2(fc_dptr dst, fc_dptr src, size_t n, void *s)
{
    LOCK();
    COUNT(cuMemcpyDtoDAsync);
    fc_res r = stream_ok(s) ? d2d(dst, src, n) : FC_INVALID_HANDLE;
    UNLOCK();
    return r;
}

/* ---------------------------------------------------------------- */
/* launch                                                            */
/* ---------------------------------------------------------------- */

FC_API fc_res cuLaunchKernel(void *f, unsigned gx, unsigned gy, unsigned gz,
                             unsigned bx, unsigned by, unsigned bz,
                             unsigned smem, void *s, void **params, void **extra)
{
    LOCK();
    COUNT(cuLaunchKernel);
    fc_res r = need_ctx();
    if (r == FC_SUCCESS && g_sticky == FC_LAUNCH_FAILED)
        r = g_sticky;
    if (r == FC_SUCCESS && !stream_ok(s))
        r = FC_INVALID_HANDLE;
    if (r == FC_SUCCESS) {
        struct qitem it;
        unsigned grid[3] = { gx, gy, gz }, block[3] = { bx, by, bz };
        memset(&it, 0, sizeof(it));
        it.kind = Q_LAUNCH;
        r = klaunch_make(&it.k, (CUfunction)f, grid, block, smem, params, extra);
        if (r == FC_SUCCESS)
            qpush(&it);
    }
    UNLOCK();
    return r;
}

/* The C bridge's kb_launch_pdl (KUDA_B1_PDL=1).  Laid out as NVIDIA's
 * CUlaunchConfig; the attributes are ignored (this driver runs every launch
 * in order, a superset of what programmatic serialization keeps), and the
 * launch is queued by cuLaunchKernel, which counts it once more. */
struct fc_launch_config {
    unsigned gx, gy, gz, bx, by, bz, smem;
    void *stream;
    void *attrs;
    unsigned nattrs;
};

FC_API fc_res cuLaunchKernelEx(const struct fc_launch_config *c, void *f,
                               void **params, void **extra)
{
    LOCK();
    COUNT(cuLaunchKernelEx);
    UNLOCK();
    if (!c || (c->nattrs > 0 && !c->attrs))
        return FC_INVALID_VALUE;
    return cuLaunchKernel(f, c->gx, c->gy, c->gz, c->bx, c->by, c->bz, c->smem,
                          c->stream, params, extra);
}

/* ---------------------------------------------------------------- */
/* events                                                            */
/* ---------------------------------------------------------------- */

FC_API fc_res cuEventCreate(void **pev, unsigned int flags)
{
    (void)flags;
    LOCK();
    COUNT(cuEventCreate);
    fc_res r = need_ctx();
    if (r == FC_SUCCESS && !pev)
        r = FC_INVALID_VALUE;
    if (r == FC_SUCCESS) {
        struct fc_event *e = (struct fc_event *)xmalloc(sizeof(*e));
        e->magic = EV_MAGIC;
        e->recorded = 0;
        e->done = 0;
        *pev = e;
    }
    UNLOCK();
    return r;
}

FC_API fc_res cuEventRecord(void *ev, void *s)
{
    LOCK();
    COUNT(cuEventRecord);
    struct fc_event *e = (struct fc_event *)ev;
    fc_res r = need_ctx();
    if (r == FC_SUCCESS && (!e || e->magic != EV_MAGIC))
        r = FC_INVALID_HANDLE;
    if (r == FC_SUCCESS && !stream_ok(s))
        r = FC_INVALID_HANDLE;
    if (r == FC_SUCCESS) {
        struct qitem it;
        memset(&it, 0, sizeof(it));
        it.kind = Q_EVENT;
        it.ev = e;
        it.ev_seq = ev_seq_next++;
        e->recorded = it.ev_seq;
        qpush(&it);
    }
    UNLOCK();
    return r;
}

FC_API fc_res cuEventSynchronize(void *ev)
{
    LOCK();
    COUNT(cuEventSynchronize);
    struct fc_event *e = (struct fc_event *)ev;
    fc_res r = need_ctx();
    if (r == FC_SUCCESS && (!e || e->magic != EV_MAGIC))
        r = FC_INVALID_HANDLE;
    if (r == FC_SUCCESS && e->done < e->recorded) {
        size_t upto = 0;
        for (size_t i = 0; i < qlen; i++)
            if (queue[i].kind == Q_EVENT && queue[i].ev == e && queue[i].ev_seq == e->recorded) {
                upto = i + 1;
                break;
            }
        qrun(upto);
    }
    if (r == FC_SUCCESS)
        r = g_sticky;
    UNLOCK();
    return r;
}

FC_API fc_res cuEventQuery(void *ev)
{
    LOCK();
    COUNT(cuEventQuery);
    struct fc_event *e = (struct fc_event *)ev;
    fc_res r = need_ctx();
    if (r == FC_SUCCESS && (!e || e->magic != EV_MAGIC))
        r = FC_INVALID_HANDLE;
    if (r == FC_SUCCESS && e->done < e->recorded)
        r = FC_NOT_READY;
    UNLOCK();
    return r;
}

FC_API fc_res cuEventDestroy_v2(void *ev)
{
    LOCK();
    COUNT(cuEventDestroy);
    struct fc_event *e = (struct fc_event *)ev;
    fc_res r = FC_SUCCESS;
    if (!e || e->magic != EV_MAGIC) {
        r = FC_INVALID_HANDLE;
    } else {
        /* queued records still point at it: run them first */
        drain();
        e->magic = 0;
        free(e);
    }
    UNLOCK();
    return r;
}

/* ---------------------------------------------------------------- */
/* graphs                                                            */
/* ---------------------------------------------------------------- */

/* Layouts of the CUDA 12 structures the graph entry points take. */
struct fc_kernel_node_params {           /* CUDA_KERNEL_NODE_PARAMS_v2 */
    void *func;
    unsigned gx, gy, gz, bx, by, bz, smem;
    void **params;
    void **extra;
    void *kern;
    void *ctx;
};

struct fc_memcpy3d {                     /* CUDA_MEMCPY3D */
    size_t srcX, srcY, srcZ, srcLOD;
    int srcType;
    const void *srcHost;
    fc_dptr srcDevice;
    void *srcArray;
    void *reserved0;
    size_t srcPitch, srcHeight;
    size_t dstX, dstY, dstZ, dstLOD;
    int dstType;
    void *dstHost;
    fc_dptr dstDevice;
    void *dstArray;
    void *reserved1;
    size_t dstPitch, dstHeight;
    size_t width, height, depth;
};

struct fc_memset_params {                /* CUDA_MEMSET_NODE_PARAMS */
    fc_dptr dst;
    size_t pitch;
    unsigned value;
    unsigned elementSize;
    size_t width, height;
};

static fc_res graph_ok(void)
{
    fc_res r = need_ctx();
    if (r == FC_SUCCESS && g_no_graphs)
        r = FC_NOT_SUPPORTED;
    return r;
}

FC_API fc_res cuGraphCreate(void **pg, unsigned int flags)
{
    LOCK();
    COUNT(cuGraphCreate);
    fc_res r = graph_ok();
    if (r == FC_SUCCESS && (!pg || flags))
        r = FC_INVALID_VALUE;
    if (r == FC_SUCCESS) {
        struct fc_graph *g = (struct fc_graph *)calloc(1, sizeof(*g));
        g->magic = GRAPH_MAGIC;
        *pg = g;
    }
    UNLOCK();
    return r;
}

FC_API fc_res cuGraphDestroy(void *pg)
{
    LOCK();
    COUNT(cuGraphDestroy);
    struct fc_graph *g = (struct fc_graph *)pg;
    fc_res r = FC_SUCCESS;
    if (!g || g->magic != GRAPH_MAGIC) {
        r = FC_INVALID_HANDLE;
    } else {
        gnodes_free(g->nodes, g->n);
        g->magic = 0;
        free(g);
    }
    UNLOCK();
    return r;
}

/* Appends a node; node handles are heap cells that live with the process
 * (a test helper only needs a stable value). */
static fc_res add_node(void **pnode, struct fc_graph *g, void *const *deps, size_t ndeps,
                       const struct gnode *proto)
{
    if (!pnode || !g || g->magic != GRAPH_MAGIC || (ndeps && !deps))
        return FC_INVALID_VALUE;
    for (size_t d = 0; d < ndeps; d++) {
        const struct fc_node *dn = (const struct fc_node *)deps[d];
        if (!dn || dn->g != g || dn->idx >= g->n)
            return FC_INVALID_VALUE;
    }
    if (g->n == g->cap) {
        g->cap = g->cap ? g->cap * 2 : 64;
        g->nodes = (struct gnode *)realloc(g->nodes, g->cap * sizeof(*g->nodes));
    }
    struct gnode *n = &g->nodes[g->n];
    *n = *proto;
    n->ndeps = ndeps;
    n->deps = (size_t *)xmalloc(ndeps * sizeof(size_t));
    for (size_t d = 0; d < ndeps; d++)
        n->deps[d] = ((const struct fc_node *)deps[d])->idx;
    struct fc_node *h = (struct fc_node *)xmalloc(sizeof(*h));
    h->g = g;
    h->idx = g->n;
    g->n++;
    *pnode = h;
    return FC_SUCCESS;
}

static fc_res kparams_to_node(struct gnode *n, const struct fc_kernel_node_params *p)
{
    unsigned grid[3], block[3];
    if (!p)
        return FC_INVALID_VALUE;
    if (p->kern)
        return FC_NOT_SUPPORTED;
    grid[0] = p->gx; grid[1] = p->gy; grid[2] = p->gz;
    block[0] = p->bx; block[1] = p->by; block[2] = p->bz;
    memset(n, 0, sizeof(*n));
    n->kind = G_KERNEL;
    return klaunch_make(&n->k, (CUfunction)p->func, grid, block, p->smem, p->params, p->extra);
}

FC_API fc_res cuGraphAddKernelNode_v2(void **pnode, void *g, void *const *deps, size_t ndeps,
                                      const struct fc_kernel_node_params *p)
{
    LOCK();
    COUNT(cuGraphAddKernelNode);
    fc_res r = graph_ok();
    struct gnode n;
    if (r == FC_SUCCESS)
        r = kparams_to_node(&n, p);
    if (r == FC_SUCCESS) {
        r = add_node(pnode, (struct fc_graph *)g, deps, ndeps, &n);
        if (r != FC_SUCCESS)
            free(n.k.args);
    }
    UNLOCK();
    return r;
}

static fc_res memcpy_to_node(struct gnode *n, const struct fc_memcpy3d *c)
{
    if (!c)
        return FC_INVALID_VALUE;
    if (c->srcX || c->srcY || c->srcZ || c->srcLOD || c->dstX || c->dstY || c->dstZ ||
        c->dstLOD || c->height != 1 || c->depth != 1 || c->width == 0)
        return FC_INVALID_VALUE;      /* 1D copies only */
    memset(n, 0, sizeof(*n));
    n->kind = G_MEMCPY;
    n->n = c->width;
    if (c->srcType == 2 && c->dstType == 2) {
        n->cpy_kind = 0;
        n->src = c->srcDevice;
        n->dst = c->dstDevice;
    } else if (c->srcType == 1 && c->dstType == 2) {
        n->cpy_kind = 1;
        n->host = (void *)c->srcHost;   /* read when the node runs */
        n->dst = c->dstDevice;
    } else if (c->srcType == 2 && c->dstType == 1) {
        n->cpy_kind = 2;
        n->src = c->srcDevice;
        n->host = c->dstHost;
    } else {
        return FC_INVALID_VALUE;
    }
    /* memory types must match the memory: device operands inside a live
     * allocation, host operands page-locked */
    if (n->cpy_kind != 2 && !(n->dst_id = alloc_id(n->dst, n->n)))
        return FC_INVALID_VALUE;
    if (n->cpy_kind != 1 && !(n->src_id = alloc_id(n->src, n->n)))
        return FC_INVALID_VALUE;
    if (n->cpy_kind != 0 && !is_pinned(n->host, n->n))
        return FC_INVALID_VALUE;
    return FC_SUCCESS;
}

FC_API fc_res cuGraphAddMemcpyNode(void **pnode, void *g, void *const *deps, size_t ndeps,
                                   const struct fc_memcpy3d *c, void *ctx)
{
    LOCK();
    COUNT(cuGraphAddMemcpyNode);
    fc_res r = graph_ok();
    struct gnode n;
    if (r == FC_SUCCESS && ctx != &g_ctx)
        r = FC_INVALID_CONTEXT;
    if (r == FC_SUCCESS)
        r = memcpy_to_node(&n, c);
    if (r == FC_SUCCESS)
        r = add_node(pnode, (struct fc_graph *)g, deps, ndeps, &n);
    UNLOCK();
    return r;
}

static fc_res memset_to_node(struct gnode *n, const struct fc_memset_params *m)
{
    if (!m || m->elementSize != 4 || m->height != 1 || m->width == 0)
        return FC_INVALID_VALUE;
    memset(n, 0, sizeof(*n));
    n->kind = G_MEMSET;
    n->dst = m->dst;
    n->value = m->value;
    n->n = m->width;
    if (m->width > SIZE_MAX / 4 || !(n->dst_id = alloc_id(n->dst, m->width * 4)))
        return FC_INVALID_VALUE;
    return FC_SUCCESS;
}

FC_API fc_res cuGraphAddMemsetNode(void **pnode, void *g, void *const *deps, size_t ndeps,
                                   const struct fc_memset_params *m, void *ctx)
{
    LOCK();
    COUNT(cuGraphAddMemsetNode);
    fc_res r = graph_ok();
    struct gnode n;
    if (r == FC_SUCCESS && ctx != &g_ctx)
        r = FC_INVALID_CONTEXT;
    if (r == FC_SUCCESS)
        r = memset_to_node(&n, m);
    if (r == FC_SUCCESS)
        r = add_node(pnode, (struct fc_graph *)g, deps, ndeps, &n);
    UNLOCK();
    return r;
}

static struct gnode *nodes_clone(const struct gnode *src, size_t n)
{
    struct gnode *d = (struct gnode *)xmalloc(n * sizeof(*d));
    for (size_t i = 0; i < n; i++) {
        d[i] = src[i];
        d[i].k.args = NULL;
        if (src[i].kind == G_KERNEL)
            klaunch_copy(&d[i].k, &src[i].k);
        d[i].deps = (size_t *)xmalloc(src[i].ndeps * sizeof(size_t));
        memcpy(d[i].deps, src[i].deps, src[i].ndeps * sizeof(size_t));
    }
    return d;
}

FC_API fc_res cuGraphInstantiateWithFlags(void **pexec, void *pg, unsigned long long flags)
{
    LOCK();
    COUNT(cuGraphInstantiate);
    struct fc_graph *g = (struct fc_graph *)pg;
    fc_res r = graph_ok();
    if (r == FC_SUCCESS && (!pexec || !g || g->magic != GRAPH_MAGIC || flags))
        r = FC_INVALID_VALUE;
    if (r == FC_SUCCESS) {
        struct fc_exec *x = (struct fc_exec *)calloc(1, sizeof(*x));
        x->magic = EXEC_MAGIC;
        x->from = g;
        x->n = g->n;
        x->nodes = nodes_clone(g->nodes, g->n);
        for (size_t i = 0; i < x->n; i++) {
            x->nodes[i].inst_dst_id = x->nodes[i].dst_id;
            x->nodes[i].inst_src_id = x->nodes[i].src_id;
        }
        *pexec = x;
    }
    UNLOCK();
    return r;
}

static fc_res exec_node(struct fc_exec *x, void *node, struct gnode **out)
{
    const struct fc_node *h = (const struct fc_node *)node;
    if (!x || x->magic != EXEC_MAGIC)
        return FC_INVALID_HANDLE;
    if (!h || h->g != x->from || h->idx >= x->n)
        return FC_INVALID_VALUE;
    *out = &x->nodes[h->idx];
    return FC_SUCCESS;
}

FC_API fc_res cuGraphExecKernelNodeSetParams_v2(void *exec, void *node,
                                                const struct fc_kernel_node_params *p)
{
    LOCK();
    COUNT(cuGraphExecKernelNodeSetParams);
    struct gnode *dst = NULL, n;
    fc_res r = graph_ok();
    if (r == FC_SUCCESS)
        r = exec_node((struct fc_exec *)exec, node, &dst);
    if (r == FC_SUCCESS && dst->kind != G_KERNEL)
        r = FC_INVALID_VALUE;
    if (r == FC_SUCCESS && p && p->func != (void *)dst->k.f)
        r = FC_INVALID_VALUE;         /* the function of a node cannot change */
    if (r == FC_SUCCESS)
        r = kparams_to_node(&n, p);
    if (r == FC_SUCCESS) {
        free(dst->k.args);
        dst->k = n.k;
    }
    UNLOCK();
    return r;
}

FC_API fc_res cuGraphExecMemcpyNodeSetParams(void *exec, void *node,
                                             const struct fc_memcpy3d *c, void *ctx)
{
    LOCK();
    COUNT(cuGraphExecMemcpyNodeSetParams);
    struct gnode *dst = NULL, n;
    fc_res r = graph_ok();
    if (r == FC_SUCCESS && ctx != &g_ctx)
        r = FC_INVALID_CONTEXT;
    if (r == FC_SUCCESS)
        r = exec_node((struct fc_exec *)exec, node, &dst);
    if (r == FC_SUCCESS && dst->kind != G_MEMCPY)
        r = FC_INVALID_VALUE;
    if (r == FC_SUCCESS && !inst_operands_live(dst))
        r = FC_INVALID_VALUE;
    if (r == FC_SUCCESS)
        r = memcpy_to_node(&n, c);
    if (r == FC_SUCCESS && n.cpy_kind != dst->cpy_kind)
        r = FC_INVALID_VALUE;
    if (r == FC_SUCCESS) {
        dst->src = n.src;
        dst->dst = n.dst;
        dst->host = n.host;
        dst->n = n.n;
        dst->dst_id = n.dst_id;
        dst->src_id = n.src_id;
    }
    UNLOCK();
    return r;
}

FC_API fc_res cuGraphExecMemsetNodeSetParams(void *exec, void *node,
                                             const struct fc_memset_params *m, void *ctx)
{
    LOCK();
    COUNT(cuGraphExecMemsetNodeSetParams);
    struct gnode *dst = NULL, n;
    fc_res r = graph_ok();
    if (r == FC_SUCCESS && ctx != &g_ctx)
        r = FC_INVALID_CONTEXT;
    if (r == FC_SUCCESS)
        r = exec_node((struct fc_exec *)exec, node, &dst);
    if (r == FC_SUCCESS && dst->kind != G_MEMSET)
        r = FC_INVALID_VALUE;
    if (r == FC_SUCCESS && !inst_operands_live(dst))
        r = FC_INVALID_VALUE;
    if (r == FC_SUCCESS)
        r = memset_to_node(&n, m);
    if (r == FC_SUCCESS) {
        dst->dst = n.dst;
        dst->value = n.value;
        dst->n = n.n;
        dst->dst_id = n.dst_id;
    }
    UNLOCK();
    return r;
}

FC_API fc_res cuGraphLaunch(void *exec, void *s)
{
    LOCK();
    COUNT(cuGraphLaunch);
    struct fc_exec *x = (struct fc_exec *)exec;
    fc_res r = graph_ok();
    if (r == FC_SUCCESS && (!x || x->magic != EXEC_MAGIC))
        r = FC_INVALID_HANDLE;
    if (r == FC_SUCCESS && !stream_ok(s))
        r = FC_INVALID_HANDLE;
    for (size_t i = 0; r == FC_SUCCESS && i < x->n; i++) {
        const struct gnode *g = &x->nodes[i];
        if (g->kind == G_KERNEL)
            continue;
        if ((g->dst_id && !alloc_live(g->dst_id)) || (g->src_id && !alloc_live(g->src_id)) ||
            (g->kind == G_MEMCPY && g->cpy_kind != 0 && !is_pinned(g->host, g->n))) {
            fprintf(stderr, "fake_cuda：graph 節點 %zu 用到已經釋放的記憶體，cuGraphLaunch 拒絕\n", i);
            r = FC_INVALID_VALUE;
        }
    }
    if (r == FC_SUCCESS) {
        struct qitem it;
        memset(&it, 0, sizeof(it));
        it.kind = Q_GRAPH;
        it.ngnodes = x->n;
        it.gnodes = nodes_clone(x->nodes, x->n);   /* parameters as of now */
        qpush(&it);
    }
    UNLOCK();
    return r;
}

FC_API fc_res cuGraphExecDestroy(void *exec)
{
    LOCK();
    COUNT(cuGraphExecDestroy);
    struct fc_exec *x = (struct fc_exec *)exec;
    fc_res r = FC_SUCCESS;
    if (!x || x->magic != EXEC_MAGIC) {
        r = FC_INVALID_HANDLE;
    } else {
        gnodes_free(x->nodes, x->n);
        x->magic = 0;
        free(x);
    }
    UNLOCK();
    return r;
}

/* ---------------------------------------------------------------- */
/* error strings                                                     */
/* ---------------------------------------------------------------- */

FC_API fc_res cuGetErrorString(fc_res e, const char **s)
{
    LOCK();
    COUNT(cuGetErrorString);
    UNLOCK();
    return (fc_res)kuGetErrorString((CUresult)e, s);
}

FC_API fc_res cuGetErrorName(fc_res e, const char **s)
{
    LOCK();
    COUNT(cuGetErrorName);
    UNLOCK();
    return (fc_res)kuGetErrorName((CUresult)e, s);
}
