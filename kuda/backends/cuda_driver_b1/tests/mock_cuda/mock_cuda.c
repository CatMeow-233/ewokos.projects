/*
 * mock_cuda.c - 假的 CUDA 驅動，只給本機自檢用。
 *
 * 它不做任何真正的運算，但刻意在兩件事上比「什麼都放行」嚴格，
 * 因為這兩件事正是轉接層要守住的行為：
 *
 *   一、目前 context 是每個執行緒各一份。
 *       需要 context 的呼叫，如果呼叫的執行緒沒有綁定、或綁的 context 已經失效，
 *       一律回傳錯誤並記一筆。這樣轉接層如果漏了跨執行緒綁定，測試就會失敗。
 *
 *   二、發射不會立刻執行，而是排進「它那條 stream」的佇列。
 *       同步的複製只會先清空預設 stream 的佇列。
 *       如果讀回時別條 stream 上還有沒執行的發射，就記一筆「讀到舊資料」。
 *       這樣轉接層如果把發射排到別條 stream，測試就會讀到錯的值而失敗。
 *
 * 假驅動認得兩個核心名稱：
 *   inc_u32(dptr)          把 dptr 指到的 32 位元無號整數加一
 *   add_u32(dptr, value)   把 dptr 指到的 32 位元無號整數加上 value
 * 參數的傳法和真的驅動一樣：kernelParams[i] 是「指向第 i 個參數的指標」，
 * 參數值在發射當下就被複製走。
 *
 * Permissive mode (engine load smoke test only): when the environment
 * variable MOCK_CUDA_ANY_KERNEL is exactly "1" at the time of the call,
 * cuModuleGetFunction resolves every OTHER kernel name to a static no-op
 * function.  A launch of the no-op still goes through the per-thread context
 * check, but is never queued: the engine issues several hundred launches
 * between two syncs, more than the queue holds.  Any other value, or no
 * variable at all, keeps the strict default (unknown name -> NOT_FOUND).
 *
 * Kernel attributes and occupancy: cuFuncGetAttribute reports a fixed
 * register count per known kernel (MOCK_REGS_* in mock_ctl.h) and
 * cuOccupancyMaxActiveBlocksPerMultiprocessor applies a small resident-block
 * model (block, warp, register and shared memory limits).  Both need the
 * calling thread's context, like every other call here.
 *
 * Failure injection (negative control of the smoke test only): when
 * MOCK_CUDA_FAIL_ALLOC_AT is a positive integer N, the N-th cuMemAlloc call
 * of the process (counted from 1, never reset) returns
 * CUDA_ERROR_OUT_OF_MEMORY; every other call behaves as usual.  Unset, empty
 * or anything else: no injection.  The real shim and the real driver know
 * nothing of this variable.
 *
 * Sticky launch failure (smoke test only): when MOCK_CUDA_STICKY_719_AT is a
 * positive integer N, the N-th cuLaunchKernel call of the process returns
 * CUDA_ERROR_LAUNCH_FAILED (719) and marks the context as failed; from then
 * on every call that needs that context returns 719 as well, as the official
 * driver does after an "unspecified launch failure".  mock_make_sticky_719()
 * does the same for the unit test.
 */
#include "cuda.h"
#include "mock_ctl.h"

#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---- 內部物件 ---- */

struct CUctx_st { int id; int alive; int sticky; };  /* sticky: 719 on every call */
struct CUmod_st { int alive; };
struct CUfunc_st { int kind; int regs; };  /* kind: 1 = inc_u32，2 = add_u32，3 = no-op */

static struct CUfunc_st fn_inc = { 1, MOCK_REGS_INC_U32 };
static struct CUfunc_st fn_add = { 2, MOCK_REGS_ADD_U32 };
static struct CUfunc_st fn_nop = { 3, MOCK_REGS_NOOP };  /* permissive mode only */
/* Named handles for the PDL allow-list tests; all run the inc_u32 body. */
static struct CUfunc_st fn_xq4 = { 1, MOCK_REGS_INC_U32 };
static struct CUfunc_st fn_xq6 = { 1, MOCK_REGS_INC_U32 };
static struct CUfunc_st fn_xattn = { 1, MOCK_REGS_INC_U32 };
static struct CUfunc_st fn_prepack = { 1, MOCK_REGS_INC_U32 };

static int inc_like(CUfunction f)
{
    return f == &fn_inc || f == &fn_xq4 || f == &fn_xq6 || f == &fn_xattn || f == &fn_prepack;
}

/* Device limits of the occupancy model below.  Mock values in the range NVIDIA
 * publishes for compute capability 12.0; nothing here was read from a card. */
#define MOCK_THREADS_PER_BLOCK 1024
#define MOCK_THREADS_PER_SM    1536
#define MOCK_BLOCKS_PER_SM     32
#define MOCK_REGS_PER_SM       65536
#define MOCK_SMEM_PER_SM       (100 * 1024)
#define MOCK_SMEM_PER_BLOCK    (99 * 1024)

#define MAX_PENDING 256
struct pending {
    int kind;
    CUdeviceptr dptr;
    unsigned int value;
};
struct queue {
    struct pending items[MAX_PENDING];
    int count;
};

static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static int inited;
static struct CUctx_st *primary;         /* 目前有效的 primary context */
static int primary_refs;
static int next_ctx_id = 1;
static struct queue q_default, q_other;

static int n_set_current, n_no_ctx, n_stale, n_launch_default, n_launch_other;
static int n_allocs, n_modules, n_ctx_sync, n_ctx_created;
static int n_func_attr, n_occupancy;
static int n_launch_pdl, last_launch_pdl;
/* No-op launches (permissive mode): total, current and largest run between
 * two points where the queues are flushed.  Not cleared by mock_reset so the
 * exit report covers the whole process. */
static long n_nop_launch;
static int n_nop_burst, n_nop_max_burst;
/* cuMemAlloc calls of the whole process, for MOCK_CUDA_FAIL_ALLOC_AT.  Not
 * cleared by mock_reset. */
static long n_alloc_calls;
/* cuLaunchKernel calls of the whole process, for MOCK_CUDA_STICKY_719_AT.
 * Not cleared by mock_reset. */
static long n_launch_calls;

/* 每個執行緒各自的「目前 context」。 */
static __thread struct CUctx_st *tls_current;

/* ---- 測試控制介面 ---- */

void mock_reset(void)
{
    pthread_mutex_lock(&lock);
    inited = 0;
    primary = NULL;
    primary_refs = 0;
    q_default.count = q_other.count = 0;
    n_set_current = n_no_ctx = n_stale = n_launch_default = n_launch_other = 0;
    n_allocs = n_modules = n_ctx_sync = n_ctx_created = 0;
    n_func_attr = n_occupancy = 0;
    n_launch_pdl = last_launch_pdl = 0;
    pthread_mutex_unlock(&lock);
    tls_current = NULL;
}

#define GETTER(name, var) int name(void) { int v; pthread_mutex_lock(&lock); v = var; pthread_mutex_unlock(&lock); return v; }
GETTER(mock_set_current_calls, n_set_current)
GETTER(mock_no_context_errors, n_no_ctx)
GETTER(mock_stale_reads, n_stale)
GETTER(mock_launches_default, n_launch_default)
GETTER(mock_launches_other, n_launch_other)
GETTER(mock_live_allocs, n_allocs)
GETTER(mock_live_modules, n_modules)
GETTER(mock_primary_refcount, primary_refs)
GETTER(mock_ctx_synchronize_calls, n_ctx_sync)
GETTER(mock_contexts_created, n_ctx_created)
GETTER(mock_noop_launches, (int)n_nop_launch)
GETTER(mock_pending_launches, q_default.count + q_other.count)
GETTER(mock_func_attr_calls, n_func_attr)
GETTER(mock_occupancy_calls, n_occupancy)
GETTER(mock_launches_pdl, n_launch_pdl)
GETTER(mock_last_launch_pdl, last_launch_pdl)

/* Permissive mode is read on every lookup, so a test can switch it. */
static int any_kernel_mode(void)
{
    const char *v = getenv("MOCK_CUDA_ANY_KERNEL");

    return v != NULL && strcmp(v, "1") == 0;
}

/* The cuMemAlloc call number that must fail (MOCK_CUDA_FAIL_ALLOC_AT), or 0. */
static long fail_alloc_at(void)
{
    const char *v = getenv("MOCK_CUDA_FAIL_ALLOC_AT");
    char *end;
    long n;

    if (v == NULL || *v == '\0')
        return 0;
    n = strtol(v, &end, 10);
    return (*end == '\0' && n > 0) ? n : 0;
}

/* The cuLaunchKernel call number that fails stickily (MOCK_CUDA_STICKY_719_AT), or 0. */
static long sticky_719_at(void)
{
    const char *v = getenv("MOCK_CUDA_STICKY_719_AT");
    char *end;
    long n;

    if (v == NULL || *v == '\0')
        return 0;
    n = strtol(v, &end, 10);
    return (*end == '\0' && n > 0) ? n : 0;
}

void mock_make_sticky_719(void)
{
    pthread_mutex_lock(&lock);
    if (primary)
        primary->sticky = 1;
    pthread_mutex_unlock(&lock);
}

void mock_clear_sticky(void)
{
    pthread_mutex_lock(&lock);
    if (primary)
        primary->sticky = 0;
    pthread_mutex_unlock(&lock);
}

/* Exit report for smoke runs: printed only when the no-op was launched and
 * permissive mode is still on at exit (the unit test switches it off again,
 * so its own output stays unchanged). */
__attribute__((destructor)) static void mock_noop_report(void)
{
    if (n_nop_launch > 0 && any_kernel_mode())
        fprintf(stderr, "mock: %ld no-op launches, max %d between syncs\n",
                n_nop_launch, n_nop_max_burst);
}

/* ---- 內部工具（呼叫時必須已持有 lock） ---- */

/* 檢查呼叫的執行緒有沒有有效的目前 context。 */
static CUresult need_ctx_locked(void)
{
    if (!inited)
        return CUDA_ERROR_NOT_INITIALIZED;
    if (!tls_current) {
        n_no_ctx++;
        return CUDA_ERROR_INVALID_CONTEXT;
    }
    if (!tls_current->alive) {
        n_no_ctx++;
        return CUDA_ERROR_CONTEXT_IS_DESTROYED;
    }
    if (tls_current->sticky)
        return CUDA_ERROR_LAUNCH_FAILED;
    return CUDA_SUCCESS;
}

/* 依序執行一條佇列裡的發射，然後清空。 */
static void flush_locked(struct queue *q)
{
    int i;

    n_nop_burst = 0;   /* a flush point also ends a run of no-op launches */
    for (i = 0; i < q->count; i++) {
        uint32_t *p = (uint32_t *)(uintptr_t)q->items[i].dptr;
        if (q->items[i].kind == 1)
            *p += 1;
        else
            *p += q->items[i].value;
    }
    q->count = 0;
}

/* 同步的複製開始前：只清空預設 stream。別條 stream 還有東西就記為「讀到舊資料」。 */
static void before_sync_copy_locked(int is_read)
{
    flush_locked(&q_default);
    if (is_read && q_other.count > 0)
        n_stale++;
}

/* ---- 初始化與裝置 ---- */

CUresult cuInit(unsigned int Flags)
{
    if (Flags != 0)
        return CUDA_ERROR_INVALID_VALUE;
    pthread_mutex_lock(&lock);
    inited = 1;
    pthread_mutex_unlock(&lock);
    return CUDA_SUCCESS;
}

CUresult cuDeviceGetCount(int *count)
{
    if (!inited)
        return CUDA_ERROR_NOT_INITIALIZED;
    *count = 1;
    return CUDA_SUCCESS;
}

CUresult cuDeviceGet(CUdevice *device, int ordinal)
{
    if (!inited)
        return CUDA_ERROR_NOT_INITIALIZED;
    if (ordinal != 0)
        return CUDA_ERROR_INVALID_DEVICE;
    *device = 0;
    return CUDA_SUCCESS;
}

CUresult cuDeviceGetName(char *name, int len, CUdevice dev)
{
    if (dev != 0)
        return CUDA_ERROR_INVALID_DEVICE;
    snprintf(name, (size_t)len, "Mock CUDA Device");
    return CUDA_SUCCESS;
}

CUresult cuDeviceGetAttribute(int *pi, CUdevice_attribute attrib, CUdevice dev)
{
    if (dev != 0)
        return CUDA_ERROR_INVALID_DEVICE;
    switch (attrib) {
    case CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK:    *pi = 1024; break;
    case CU_DEVICE_ATTRIBUTE_WARP_SIZE:                *pi = 32;   break;
    case CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT:     *pi = 4;    break;
    case CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: *pi = 12;   break;
    case CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: *pi = 0;    break;
    default: return CUDA_ERROR_INVALID_VALUE;
    }
    return CUDA_SUCCESS;
}

/* ---- context ---- */

CUresult cuDevicePrimaryCtxSetFlags(CUdevice dev, unsigned int flags)
{
    CUresult r = CUDA_SUCCESS;

    (void)flags;
    if (dev != 0)
        return CUDA_ERROR_INVALID_DEVICE;
    pthread_mutex_lock(&lock);
    if (primary_refs > 0)
        r = CUDA_ERROR_PRIMARY_CONTEXT_ACTIVE;   /* 已啟用時不能改旗標，和真的驅動一樣 */
    pthread_mutex_unlock(&lock);
    return r;
}

CUresult cuDevicePrimaryCtxRetain(CUcontext *pctx, CUdevice dev)
{
    if (!inited)
        return CUDA_ERROR_NOT_INITIALIZED;
    if (dev != 0)
        return CUDA_ERROR_INVALID_DEVICE;
    pthread_mutex_lock(&lock);
    if (primary_refs == 0) {
        /* 每次從零開始都是一個新的 context 物件（舊的把手從此失效）。 */
        primary = (struct CUctx_st *)malloc(sizeof(*primary));
        primary->id = next_ctx_id++;
        primary->alive = 1;
        primary->sticky = 0;
        n_ctx_created++;
    }
    primary_refs++;
    *pctx = primary;
    pthread_mutex_unlock(&lock);
    return CUDA_SUCCESS;
}

CUresult cuDevicePrimaryCtxRelease(CUdevice dev)
{
    CUresult r = CUDA_SUCCESS;

    if (dev != 0)
        return CUDA_ERROR_INVALID_DEVICE;
    pthread_mutex_lock(&lock);
    if (primary_refs <= 0) {
        r = CUDA_ERROR_INVALID_CONTEXT;
    } else if (--primary_refs == 0) {
        /* 刻意不 free：讓還握著舊把手的執行緒能被測出「context 已失效」。 */
        primary->alive = 0;
        primary = NULL;
        q_default.count = q_other.count = 0;
    }
    pthread_mutex_unlock(&lock);
    return r;
}

CUresult cuCtxSetCurrent(CUcontext ctx)
{
    CUresult r = CUDA_SUCCESS;

    pthread_mutex_lock(&lock);
    if (!ctx) {
        tls_current = NULL;
    } else if (!ctx->alive) {
        r = CUDA_ERROR_INVALID_CONTEXT;
    } else {
        tls_current = ctx;
        n_set_current++;
    }
    pthread_mutex_unlock(&lock);
    return r;
}

CUresult cuCtxSynchronize(void)
{
    CUresult r;

    pthread_mutex_lock(&lock);
    r = need_ctx_locked();
    if (r == CUDA_SUCCESS) {
        n_ctx_sync++;
        flush_locked(&q_default);
        flush_locked(&q_other);
    }
    pthread_mutex_unlock(&lock);
    return r;
}

/* ---- 模組 ---- */

CUresult cuModuleLoad(CUmodule *module, const char *fname)
{
    CUresult r;
    FILE *f;

    pthread_mutex_lock(&lock);
    r = need_ctx_locked();
    pthread_mutex_unlock(&lock);
    if (r != CUDA_SUCCESS)
        return r;
    f = fopen(fname, "rb");
    if (!f)
        return CUDA_ERROR_FILE_NOT_FOUND;
    fclose(f);
    *module = (struct CUmod_st *)malloc(sizeof(struct CUmod_st));
    (*module)->alive = 1;
    pthread_mutex_lock(&lock);
    n_modules++;
    pthread_mutex_unlock(&lock);
    return CUDA_SUCCESS;
}

CUresult cuModuleUnload(CUmodule hmod)
{
    CUresult r;

    pthread_mutex_lock(&lock);
    r = need_ctx_locked();
    if (r == CUDA_SUCCESS) {
        if (!hmod || !hmod->alive) {
            r = CUDA_ERROR_INVALID_HANDLE;
        } else {
            hmod->alive = 0;
            n_modules--;
        }
    }
    pthread_mutex_unlock(&lock);
    return r;
}

CUresult cuModuleGetFunction(CUfunction *hfunc, CUmodule hmod, const char *name)
{
    CUresult r;

    pthread_mutex_lock(&lock);
    r = need_ctx_locked();
    pthread_mutex_unlock(&lock);
    if (r != CUDA_SUCCESS)
        return r;
    if (!hmod || !hmod->alive)
        return CUDA_ERROR_INVALID_HANDLE;
    if (strcmp(name, "inc_u32") == 0)
        *hfunc = &fn_inc;
    else if (strcmp(name, "add_u32") == 0)
        *hfunc = &fn_add;
    else if (strcmp(name, "x_q4k_mv") == 0)
        *hfunc = &fn_xq4;
    else if (strcmp(name, "x_q6k_mv") == 0)
        *hfunc = &fn_xq6;
    else if (strcmp(name, "x_attn_split") == 0)
        *hfunc = &fn_xattn;
    else if (strcmp(name, "k3_prepack") == 0)
        *hfunc = &fn_prepack;
    else if (any_kernel_mode())
        *hfunc = &fn_nop;
    else
        return CUDA_ERROR_NOT_FOUND;
    return CUDA_SUCCESS;
}

/* ---- function attributes and occupancy ---- */

/* The kernels this mock hands out; anything else is not a function handle. */
static int known_function(CUfunction f)
{
    return inc_like(f) || f == &fn_add || f == &fn_nop;
}

CUresult cuFuncGetAttribute(int *pi, CUfunction_attribute attrib, CUfunction hfunc)
{
    CUresult r;
    int v;

    pthread_mutex_lock(&lock);
    r = need_ctx_locked();
    if (r == CUDA_SUCCESS)
        n_func_attr++;
    pthread_mutex_unlock(&lock);
    if (r != CUDA_SUCCESS)
        return r;
    if (!pi)
        return CUDA_ERROR_INVALID_VALUE;
    if (!known_function(hfunc))
        return CUDA_ERROR_INVALID_HANDLE;
    switch (attrib) {
    case CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK:            v = MOCK_THREADS_PER_BLOCK; break;
    case CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES:                v = 0; break;
    case CU_FUNC_ATTRIBUTE_CONST_SIZE_BYTES:                 v = 0; break;
    case CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES:                 v = 0; break;
    case CU_FUNC_ATTRIBUTE_NUM_REGS:                         v = hfunc->regs; break;
    case CU_FUNC_ATTRIBUTE_PTX_VERSION:                      v = 0; break;
    case CU_FUNC_ATTRIBUTE_BINARY_VERSION:                   v = 120; break;
    case CU_FUNC_ATTRIBUTE_CACHE_MODE_CA:                    v = 0; break;
    case CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES:    v = 48 * 1024; break;
    case CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT: v = -1; break;
    default: return CUDA_ERROR_INVALID_VALUE;
    }
    *pi = v;
    return CUDA_SUCCESS;
}

/*
 * Resident blocks per SM: the smallest of the block, warp, register and shared
 * memory limits (registers per warp rounded to 256, shared memory to 128 B).
 * A block size above the per-block thread limit, or dynamic shared memory
 * above the per-block limit, gives 0 blocks and success, as libkuda's
 * occupancy.c does.  Not a model of any real card.
 */
CUresult cuOccupancyMaxActiveBlocksPerMultiprocessor(int *numBlocks, CUfunction func,
                                                     int blockSize, size_t dynamicSMemSize)
{
    CUresult r;
    int warps, n, by_warps, by_regs;
    unsigned regs_warp;

    pthread_mutex_lock(&lock);
    r = need_ctx_locked();
    if (r == CUDA_SUCCESS)
        n_occupancy++;
    pthread_mutex_unlock(&lock);
    if (r != CUDA_SUCCESS)
        return r;
    if (!numBlocks || blockSize <= 0)
        return CUDA_ERROR_INVALID_VALUE;
    if (!known_function(func))
        return CUDA_ERROR_INVALID_HANDLE;
    if (blockSize > MOCK_THREADS_PER_BLOCK || dynamicSMemSize > MOCK_SMEM_PER_BLOCK) {
        *numBlocks = 0;
        return CUDA_SUCCESS;
    }
    warps = (blockSize + 31) / 32;
    n = MOCK_BLOCKS_PER_SM;
    by_warps = MOCK_THREADS_PER_SM / 32 / warps;
    if (by_warps < n)
        n = by_warps;
    regs_warp = ((unsigned)func->regs * 32u + 255u) / 256u * 256u;
    by_regs = (int)(MOCK_REGS_PER_SM / regs_warp) / warps;
    if (by_regs < n)
        n = by_regs;
    if (dynamicSMemSize > 0) {
        int by_smem = (int)(MOCK_SMEM_PER_SM / ((dynamicSMemSize + 127) / 128 * 128));
        if (by_smem < n)
            n = by_smem;
    }
    *numBlocks = n;
    return CUDA_SUCCESS;
}

/* ---- 裝置記憶體（用主機的 malloc 假裝） ---- */

CUresult cuMemAlloc(CUdeviceptr *dptr, size_t bytesize)
{
    CUresult r;
    long call;
    void *p;

    pthread_mutex_lock(&lock);
    call = ++n_alloc_calls;
    r = need_ctx_locked();
    pthread_mutex_unlock(&lock);
    if (r != CUDA_SUCCESS)
        return r;
    if (call == fail_alloc_at())
        return CUDA_ERROR_OUT_OF_MEMORY;
    p = calloc(1, bytesize);
    if (!p)
        return CUDA_ERROR_OUT_OF_MEMORY;
    *dptr = (CUdeviceptr)(uintptr_t)p;
    pthread_mutex_lock(&lock);
    n_allocs++;
    pthread_mutex_unlock(&lock);
    return CUDA_SUCCESS;
}

CUresult cuMemFree(CUdeviceptr dptr)
{
    CUresult r;

    pthread_mutex_lock(&lock);
    r = need_ctx_locked();
    if (r == CUDA_SUCCESS) {
        if (!dptr) {
            r = CUDA_ERROR_INVALID_VALUE;
        } else {
            int i, kept = 0;

            before_sync_copy_locked(0);
            /* 別條 stream 上還排著、目標是這塊記憶體的發射直接丟掉，免得之後寫到已釋放的位址。 */
            for (i = 0; i < q_other.count; i++)
                if (q_other.items[i].dptr != dptr)
                    q_other.items[kept++] = q_other.items[i];
            q_other.count = kept;
            n_allocs--;
        }
    }
    pthread_mutex_unlock(&lock);
    if (r == CUDA_SUCCESS)
        free((void *)(uintptr_t)dptr);
    return r;
}

CUresult cuMemsetD32(CUdeviceptr dstDevice, unsigned int ui, size_t N)
{
    CUresult r;
    size_t i;

    pthread_mutex_lock(&lock);
    r = need_ctx_locked();
    if (r == CUDA_SUCCESS) {
        before_sync_copy_locked(0);
        for (i = 0; i < N; i++)
            ((uint32_t *)(uintptr_t)dstDevice)[i] = ui;
    }
    pthread_mutex_unlock(&lock);
    return r;
}

CUresult cuMemcpyHtoD(CUdeviceptr dstDevice, const void *srcHost, size_t ByteCount)
{
    CUresult r;

    pthread_mutex_lock(&lock);
    r = need_ctx_locked();
    if (r == CUDA_SUCCESS) {
        before_sync_copy_locked(0);
        memcpy((void *)(uintptr_t)dstDevice, srcHost, ByteCount);
    }
    pthread_mutex_unlock(&lock);
    return r;
}

CUresult cuMemcpyDtoH(void *dstHost, CUdeviceptr srcDevice, size_t ByteCount)
{
    CUresult r;

    pthread_mutex_lock(&lock);
    r = need_ctx_locked();
    if (r == CUDA_SUCCESS) {
        before_sync_copy_locked(1);
        memcpy(dstHost, (const void *)(uintptr_t)srcDevice, ByteCount);
    }
    pthread_mutex_unlock(&lock);
    return r;
}

CUresult cuMemcpyDtoD(CUdeviceptr dstDevice, CUdeviceptr srcDevice, size_t ByteCount)
{
    CUresult r;

    pthread_mutex_lock(&lock);
    r = need_ctx_locked();
    if (r == CUDA_SUCCESS) {
        before_sync_copy_locked(1);
        memmove((void *)(uintptr_t)dstDevice, (const void *)(uintptr_t)srcDevice, ByteCount);
    }
    pthread_mutex_unlock(&lock);
    return r;
}

/* ---- 發射 ---- */

static CUresult launch_any(CUfunction f,
                           unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ,
                           unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
                           unsigned int sharedMemBytes, CUstream hStream,
                           void **kernelParams, void **extra, int pdl);

CUresult cuLaunchKernel(CUfunction f,
                        unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ,
                        unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
                        unsigned int sharedMemBytes, CUstream hStream,
                        void **kernelParams, void **extra)
{
    return launch_any(f, gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY, blockDimZ,
                      sharedMemBytes, hStream, kernelParams, extra, 0);
}

/* The PDL attribute changes nothing here: the mock executes launches in
 * order (at the next synchronizing call), as a strict superset of the
 * ordering PDL keeps.  It only records which launches carried it. */
CUresult cuLaunchKernelEx(const CUlaunchConfig *config, CUfunction f,
                          void **kernelParams, void **extra)
{
    const char *refuse = getenv("MOCK_CUDA_PDL_REFUSE");
    unsigned int i;
    int pdl = 0;

    if (!config || (config->numAttrs > 0 && !config->attrs))
        return CUDA_ERROR_INVALID_VALUE;
    for (i = 0; i < config->numAttrs; i++) {
        if (config->attrs[i].id == CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION) {
            int v = config->attrs[i].value.programmaticStreamSerializationAllowed;

            if (v != 0 && v != 1)
                return CUDA_ERROR_INVALID_VALUE;
            pdl = v;
        } else if (config->attrs[i].id != CU_LAUNCH_ATTRIBUTE_IGNORE) {
            return CUDA_ERROR_INVALID_VALUE;
        }
    }
    if (pdl && refuse != NULL && strcmp(refuse, "1") == 0)
        return CUDA_ERROR_NOT_SUPPORTED;
    if (pdl && refuse != NULL && strcmp(refuse, "2") == 0)
        return CUDA_ERROR_INVALID_VALUE;
    return launch_any(f, config->gridDimX, config->gridDimY, config->gridDimZ,
                      config->blockDimX, config->blockDimY, config->blockDimZ,
                      config->sharedMemBytes, config->hStream, kernelParams, extra, pdl);
}

static CUresult launch_any(CUfunction f,
                           unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ,
                           unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
                           unsigned int sharedMemBytes, CUstream hStream,
                           void **kernelParams, void **extra, int pdl)
{
    CUresult r;
    struct queue *q;
    struct pending item;

    (void)gridDimX; (void)gridDimY; (void)gridDimZ;
    (void)blockDimX; (void)blockDimY; (void)blockDimZ;
    (void)sharedMemBytes; (void)extra;

    pthread_mutex_lock(&lock);
    r = CUDA_SUCCESS;
    if (++n_launch_calls == sticky_719_at()) {
        r = need_ctx_locked();
        if (r == CUDA_SUCCESS) {
            tls_current->sticky = 1;    /* this launch "faults" */
            r = CUDA_ERROR_LAUNCH_FAILED;
        }
    }
    pthread_mutex_unlock(&lock);
    if (r != CUDA_SUCCESS)
        return r;

    if (f == &fn_nop) {
        /* Same per-thread context check as any launch, but nothing to run
         * and nothing queued (see the permissive mode note at the top). */
        pthread_mutex_lock(&lock);
        r = need_ctx_locked();
        if (r == CUDA_SUCCESS) {
            n_nop_launch++;
            if (++n_nop_burst > n_nop_max_burst)
                n_nop_max_burst = n_nop_burst;
        }
        pthread_mutex_unlock(&lock);
        return r;
    }
    if (!inc_like(f) && f != &fn_add)
        return CUDA_ERROR_INVALID_HANDLE;
    if (!kernelParams)
        return CUDA_ERROR_INVALID_VALUE;

    /* 和真的驅動一樣：參數值在發射當下複製走。 */
    item.kind = f->kind;
    item.dptr = *(CUdeviceptr *)kernelParams[0];
    item.value = (f->kind == 2) ? *(unsigned int *)kernelParams[1] : 0;

    pthread_mutex_lock(&lock);
    r = need_ctx_locked();
    if (r == CUDA_SUCCESS) {
        q = hStream ? &q_other : &q_default;
        if (q->count >= MAX_PENDING) {
            r = CUDA_ERROR_OUT_OF_MEMORY;
        } else {
            q->items[q->count++] = item;
            n_launch_pdl += pdl;
            last_launch_pdl = pdl;
            if (hStream)
                n_launch_other++;
            else
                n_launch_default++;
        }
    }
    pthread_mutex_unlock(&lock);
    return r;
}

/* ---- 錯誤字串 ---- */

CUresult cuGetErrorString(CUresult error, const char **pStr)
{
    switch (error) {
    case CUDA_SUCCESS:                      *pStr = "no error"; break;
    case CUDA_ERROR_INVALID_VALUE:          *pStr = "invalid argument"; break;
    case CUDA_ERROR_OUT_OF_MEMORY:          *pStr = "out of memory"; break;
    case CUDA_ERROR_NOT_INITIALIZED:        *pStr = "initialization error"; break;
    case CUDA_ERROR_INVALID_CONTEXT:        *pStr = "invalid device context"; break;
    case CUDA_ERROR_FILE_NOT_FOUND:         *pStr = "file not found"; break;
    case CUDA_ERROR_INVALID_HANDLE:         *pStr = "invalid resource handle"; break;
    case CUDA_ERROR_NOT_FOUND:              *pStr = "named symbol not found"; break;
    case CUDA_ERROR_CONTEXT_IS_DESTROYED:   *pStr = "context is destroyed"; break;
    case CUDA_ERROR_LAUNCH_FAILED:          *pStr = "unspecified launch failure"; break;
    case CUDA_ERROR_UNKNOWN:                *pStr = "unknown error"; break;
    default:
        *pStr = NULL;
        return CUDA_ERROR_INVALID_VALUE;
    }
    return CUDA_SUCCESS;
}
