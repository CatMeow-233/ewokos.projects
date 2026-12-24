/*
 * kuda_cuda.c - 把 KUDA 的 ku* 介面轉接到 NVIDIA 官方 CUDA Driver API（路線 B1）。
 *
 * 用途：
 *   在裝了 NVIDIA 官方驅動的 Linux 主機上（例如 RTX 5090，sm_120），
 *   讓 projects/llm 不經 libkuda 的核心與任何自製驅動，直接用官方驅動跑。
 *   連結時用這個檔加上 cuda_bridge.c **取代** libkuda.a，再連結官方的 libcuda。
 *
 * 範圍：
 *   只實作 projects/llm 實際用到的 24 個函式（清單見檔尾）。
 *   kuda.h 其餘的函式（event、kuFuncSetAttribute、其他三個 kuOccupancy*、kuMemGetInfo 等）沒有實作；
 *   之後有程式用到時，連結器會直接報出缺少的符號，不會靜默出錯。
 *
 * 兩個必須守住的行為（都來自 llm 的實際用法）：
 *
 *   一、跨執行緒的 context 綁定
 *     官方驅動的「目前 context」是每個執行緒各一份。llm_server 在主執行緒載入模型
 *     （建立 context、上傳權重），卻在每個連線各自的執行緒裡推論。
 *     如果不處理，連線執行緒的第一個呼叫就會因為沒有目前 context 而失敗。
 *     做法：每個需要 context 的 ku* 函式開頭都呼叫 bind_current()。
 *     它用一個「世代號」記錄這條執行緒上次綁定的是哪一個 context；
 *     世代號不同（新執行緒，或 context 被銷毀後重建）就重新呼叫 cuCtxSetCurrent。
 *     世代號相同時只是一次整數比較，沒有額外的驅動呼叫。
 *
 *   二、單一 stream 的順序語意
 *     llm 引擎假設「同步的讀回與複製會等前面排隊的發射做完」，
 *     而且在發射之間穿插了很多裝置內複製與上傳。
 *     做法：所有發射一律走 CUDA 的預設 stream（見 cuda_bridge.c 的 kb_launch），
 *     同步的複製本來就在預設 stream 上執行，所以兩者依呼叫順序排在同一條佇列。
 *     kuStreamCreate 交給呼叫端的只是一個不透明的把手，不會真的建立另一條 stream；
 *     kuStreamSynchronize 對應到等整個 context 的工作做完。
 *     這樣不必依賴「不同 stream 之間會不會互相等待」的隱含規則。
 *
 * 限制（和 kuda.h 自己聲明的一致）：
 *   - 同一時間只支援一個 context（llm 也只建立一個）。
 *   - 這個函式庫不替呼叫端做並行保護：兩條執行緒不可以同時呼叫 ku* 函式。
 *     llm_server 用一把全域鎖讓推論一次只跑一個，符合這個條件。
 *     （建立、銷毀與綁定時讀寫的共用狀態有上鎖，所以「輪流」使用是安全的。）
 *   - kuCtxCreate 的排程旗標只在裝置的 primary context 尚未啟用時有效。
 *
 * 這個檔只引入 kuda.h；真正的 <cuda.h> 只出現在 cuda_bridge.c，原因見 cuda_bridge.h。
 */
#include <kuda.h>

#include <pthread.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cuda_bridge.h"

/*
 * 編譯期檢查：kuda.h 的屬性編號和 cuda_bridge.h 的 KB_* 相同
 * （cuda_bridge.c 那邊拿 <cuda.h> 做同樣的檢查），所以屬性可以原樣轉交給官方驅動。
 */
KB_STATIC_ASSERT(fa_max_threads, KU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK == KB_FUNC_ATTR_MAX_THREADS_PER_BLOCK);
KB_STATIC_ASSERT(fa_shared, KU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES == KB_FUNC_ATTR_SHARED_SIZE_BYTES);
KB_STATIC_ASSERT(fa_const, KU_FUNC_ATTRIBUTE_CONST_SIZE_BYTES == KB_FUNC_ATTR_CONST_SIZE_BYTES);
KB_STATIC_ASSERT(fa_local, KU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES == KB_FUNC_ATTR_LOCAL_SIZE_BYTES);
KB_STATIC_ASSERT(fa_num_regs, KU_FUNC_ATTRIBUTE_NUM_REGS == KB_FUNC_ATTR_NUM_REGS);
KB_STATIC_ASSERT(fa_ptx, KU_FUNC_ATTRIBUTE_PTX_VERSION == KB_FUNC_ATTR_PTX_VERSION);
KB_STATIC_ASSERT(fa_binary, KU_FUNC_ATTRIBUTE_BINARY_VERSION == KB_FUNC_ATTR_BINARY_VERSION);
KB_STATIC_ASSERT(fa_max_dyn, KU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES == KB_FUNC_ATTR_MAX_DYNAMIC_SHARED_SIZE_BYTES);
KB_STATIC_ASSERT(fa_carveout, KU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT == KB_FUNC_ATTR_PREFERRED_SHARED_MEMORY_CARVEOUT);
KB_STATIC_ASSERT(da_max_threads, KU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK == KB_DEV_ATTR_MAX_THREADS_PER_BLOCK);
KB_STATIC_ASSERT(da_warp, KU_DEVICE_ATTRIBUTE_WARP_SIZE == KB_DEV_ATTR_WARP_SIZE);
KB_STATIC_ASSERT(da_sms, KU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT == KB_DEV_ATTR_MULTIPROCESSOR_COUNT);
KB_STATIC_ASSERT(da_cc_major, KU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR == KB_DEV_ATTR_COMPUTE_CAPABILITY_MAJOR);
KB_STATIC_ASSERT(da_cc_minor, KU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR == KB_DEV_ATTR_COMPUTE_CAPABILITY_MINOR);

/* ------------------------------------------------------------------ */
/* 把手的實際內容                                                      */
/* ------------------------------------------------------------------ */

/*
 * kuda.h 只前向宣告了這幾個結構（typedef struct CUctx_st *CUcontext 等），
 * 內容由實作決定。這個轉接層不連結 libkuda 的核心，所以在這裡自己定義。
 * module 與 function 不需要包裝：直接把官方驅動給的指標轉型後交出去。
 */
struct CUctx_st {
    int dev;            /* 這個 context 屬於哪個裝置 */
    unsigned long gen;  /* 世代號：每建立一次 context 就加一 */
};

struct CUstream_st {
    int unused;         /* 只需要一個可以取位址的物件 */
};

/* ------------------------------------------------------------------ */
/* 共用狀態                                                             */
/* ------------------------------------------------------------------ */

static pthread_mutex_t g_lock = PTHREAD_MUTEX_INITIALIZER;
static void *g_cu_ctx;              /* 官方驅動的 context；NULL 表示目前沒有 */
static struct CUctx_st g_ctx;       /* 交給呼叫端的 context 把手 */
static unsigned long g_gen;         /* 發出過的最大世代號（從 1 起算） */
static struct CUstream_st g_stream; /* 交給呼叫端的 stream 把手（代表預設 stream） */

/* 這條執行緒目前綁定的世代；0 表示還沒綁過。 */
static __thread unsigned long tls_gen;

/*
 * Driver result -> ku* result.  Every code passes through unchanged except
 * CUDA_ERROR_LAUNCH_FAILED (719), which is returned as KUDA_ERROR_UNKNOWN.
 *
 * Why: the engine's CHECK() (upstream llm.c) treats 719 as advisory and
 * continues, because on GA10B the KUDA driver reports a false semaphore
 * timeout with that code.  On the official driver 719 ("unspecified launch
 * failure") is a sticky context error: every later launch, copy and
 * allocation fails with it too, DtoH read-backs leave host buffers untouched
 * and the engine would keep emitting tokens from stale data.  Returning a
 * code that CHECK() treats as fatal stops the engine at the first failure.
 * The original code is kept: g_drv_719 makes kuGetErrorString(UNKNOWN) name
 * it.  Whether the RTX 5090 reports kernel faults as 719 or as another code
 * (700, 716, ...) is not verified on the card.
 *
 * g_err_lock is separate from g_lock because kuCtxCreate maps results while
 * holding g_lock.
 */
static pthread_mutex_t g_err_lock = PTHREAD_MUTEX_INITIALIZER;
static int g_drv_719;               /* 1 once the driver returned 719 in this context */

static const char g_drv_719_str[] =
    "unspecified launch failure（官方驅動回報 CUDA_ERROR_LAUNCH_FAILED 719，"
    "context 已失效；轉接層改回報 KUDA_ERROR_UNKNOWN，讓引擎停下）";

static CUresult from_drv(int k)
{
    if (k != KUDA_ERROR_LAUNCH_FAILED)
        return (CUresult)k;
    pthread_mutex_lock(&g_err_lock);
    g_drv_719 = 1;
    pthread_mutex_unlock(&g_err_lock);
    return KUDA_ERROR_UNKNOWN;
}

/*
 * Programmatic dependent launch (KUDA_B1_PDL=1; off by default).
 *
 * Only the kernels named in g_pdl_names are launched with the attribute
 * (kb_launch_pdl).  Both execute griddepcontrol.wait before any global
 * load other than their cp.async weight copies, and write global memory
 * only after it (x_mv_ring.h xmv_prologue; llm/scripts/host/pdl_sass_check.sh
 * checks the sm_120 SASS).  Every other kernel, stable or experimental
 * (x_attn_split, x_q*k_gemm, ...), keeps the plain launch and so the full
 * serialization after its predecessor.
 *
 * The weight copies before the wait are the one exception to "reads after
 * the wait", so they must not race with a kernel that writes the weights.
 * The only kernel of upstream llm.c that writes weights is k3_prepack (at
 * the end of weights_upload; the host repacks go through HtoD copies, which
 * keep full ordering).  So the attribute is armed only by a synchronizing
 * call (a DtoH copy, kuCtxSynchronize or kuStreamSynchronize; armed as the
 * call starts, which is the same thing because the caller issues nothing
 * until it returns), and disarmed again by kuModuleLoad and by every
 * launch of a kernel named in g_pdl_writers.  The handle tables are cleared
 * by kuModuleUnload and kuCtxDestroy, so a reused handle value never
 * inherits the attribute (handles looked up before that lose it: safe).
 *
 * An attributed launch that fails is retried without the attribute.  If
 * the plain launch succeeds, the attribute was the cause whatever the code
 * (CUDA_ERROR_NOT_SUPPORTED, CUDA_ERROR_INVALID_VALUE, ...): the feature is
 * off until kuCtxDestroy.  If the plain launch fails too, its error is
 * returned and the feature stays on (the failure was not the attribute's).
 * One line goes to stderr per context on the first launch that carries the
 * attribute and on a refusal, so a timing run shows whether PDL engaged.
 * KUDA_B1_PDL is read when a handle is looked up, not when it is launched;
 * it is on only for the value 1.
 */
#define KB_PDL_MAX 8

static const char *const g_pdl_names[] = { "x_q4k_mv", "x_q6k_mv" };
static const char *const g_pdl_writers[] = { "k3_prepack" };

static pthread_mutex_t g_pdl_lock = PTHREAD_MUTEX_INITIALIZER;
static int g_pdl_refused;           /* the driver refused the attribute */
static int g_pdl_said;              /* the first attributed launch was reported */
static int g_pdl_armed;
static int g_pdl_n, g_pdl_wn;
static void *g_pdl_fn[KB_PDL_MAX];
static void *g_pdl_wfn[KB_PDL_MAX];

/* KUDA_B1_PDL is read at every kuModuleGetFunction (rare, so cheap). */
static int pdl_env_on(void)
{
    const char *v = getenv("KUDA_B1_PDL");

    return v != NULL && strcmp(v, "1") == 0;
}

static int pdl_listed(const char *name, const char *const *names, size_t n)
{
    size_t i;

    for (i = 0; i < n; i++)
        if (strcmp(name, names[i]) == 0)
            return 1;
    return 0;
}

static void pdl_add(void **tab, int *n, void *fn)
{
    int i;

    for (i = 0; i < *n; i++)
        if (tab[i] == fn)
            return;
    if (*n < KB_PDL_MAX)
        tab[(*n)++] = fn;
}

static void pdl_record(void *fn, const char *name)
{
    pthread_mutex_lock(&g_pdl_lock);
    if (pdl_env_on() && !g_pdl_refused) {
        if (pdl_listed(name, g_pdl_names, sizeof(g_pdl_names) / sizeof(g_pdl_names[0])))
            pdl_add(g_pdl_fn, &g_pdl_n, fn);
        if (pdl_listed(name, g_pdl_writers, sizeof(g_pdl_writers) / sizeof(g_pdl_writers[0])))
            pdl_add(g_pdl_wfn, &g_pdl_wn, fn);
    }
    pthread_mutex_unlock(&g_pdl_lock);
}

static void pdl_set_armed(int armed)
{
    pthread_mutex_lock(&g_pdl_lock);
    g_pdl_armed = armed;
    pthread_mutex_unlock(&g_pdl_lock);
}

static void pdl_forget(void)
{
    pthread_mutex_lock(&g_pdl_lock);
    g_pdl_n = 0;
    g_pdl_wn = 0;
    g_pdl_armed = 0;
    pthread_mutex_unlock(&g_pdl_lock);
}

/* 1 when this launch of fn gets the attribute; a weight writer disarms */
static int pdl_use(void *fn)
{
    int i, use = 0;

    pthread_mutex_lock(&g_pdl_lock);
    if (!g_pdl_refused) {
        for (i = 0; i < g_pdl_wn; i++)
            if (g_pdl_wfn[i] == fn)
                g_pdl_armed = 0;
        if (g_pdl_armed)
            for (i = 0; i < g_pdl_n; i++)
                if (g_pdl_fn[i] == fn)
                    use = 1;
    }
    pthread_mutex_unlock(&g_pdl_lock);
    return use;
}

static void pdl_refused(int code)
{
    int say;

    pthread_mutex_lock(&g_pdl_lock);
    say = !g_pdl_refused;
    g_pdl_refused = 1;
    g_pdl_n = 0;
    g_pdl_wn = 0;
    pthread_mutex_unlock(&g_pdl_lock);
    if (say)
        fprintf(stderr, "kuda_b1：KUDA_B1_PDL：驅動不接受 programmatic 屬性（錯誤碼 %d），"
                        "這個 context 改用一般發射\n", code);
}

/* the first launch of a context that carried the attribute */
static void pdl_used(void)
{
    int say;

    pthread_mutex_lock(&g_pdl_lock);
    say = !g_pdl_said;
    g_pdl_said = 1;
    pthread_mutex_unlock(&g_pdl_lock);
    if (say)
        fprintf(stderr, "kuda_b1：KUDA_B1_PDL：驅動接受 programmatic 屬性，"
                        "x_q4k_mv／x_q6k_mv 以 programmatic dependent launch 發射\n");
}

/*
 * 確保呼叫的執行緒已經綁定目前的 context。
 * 回傳 KUDA_SUCCESS，或是沒有 context／綁定失敗時的錯誤碼。
 */
static CUresult bind_current(void)
{
    void *ctx;
    unsigned long gen;
    int r;

    pthread_mutex_lock(&g_lock);
    ctx = g_cu_ctx;
    gen = g_ctx.gen;
    pthread_mutex_unlock(&g_lock);

    if (!ctx)
        return KUDA_ERROR_INVALID_CONTEXT;
    if (tls_gen == gen)
        return KUDA_SUCCESS;        /* 這條執行緒已經綁好了 */

    r = kb_ctx_set_current(ctx);    /* 新執行緒，或 context 重建過：重新綁定 */
    if (r != 0)
        return from_drv(r);
    tls_gen = gen;
    return KUDA_SUCCESS;
}

/* 檢查 stream 把手：NULL（預設 stream）或我們發出去的那一個才算有效。 */
static int stream_ok(CUstream h)
{
    return h == NULL || h == &g_stream;
}

/* ------------------------------------------------------------------ */
/* 初始化與裝置（不需要 context）                                       */
/* ------------------------------------------------------------------ */

CUresult kuInit(unsigned int Flags)
{
    return from_drv(kb_init(Flags));
}

CUresult kuDeviceGetCount(int *count)
{
    if (!count)
        return KUDA_ERROR_INVALID_VALUE;
    return from_drv(kb_device_count(count));
}

CUresult kuDeviceGet(CUdevice *device, int ordinal)
{
    if (!device)
        return KUDA_ERROR_INVALID_VALUE;
    return from_drv(kb_device_get(device, ordinal));
}

CUresult kuDeviceGetName(char *name, int len, CUdevice dev)
{
    if (!name || len <= 0)
        return KUDA_ERROR_INVALID_VALUE;
    return from_drv(kb_device_name(name, len, dev));
}

CUresult kuDeviceGetAttribute(int *pi, CUdevice_attribute attrib, CUdevice dev)
{
    if (!pi)
        return KUDA_ERROR_INVALID_VALUE;
    return from_drv(kb_device_attr(pi, (int)attrib, dev));
}

/* ------------------------------------------------------------------ */
/* context                                                             */
/* ------------------------------------------------------------------ */

CUresult kuCtxCreate_v2(CUcontext *pctx, unsigned int flags, CUdevice dev)
{
    void *ctx = NULL;
    int r;

    if (!pctx)
        return KUDA_ERROR_INVALID_VALUE;

    pthread_mutex_lock(&g_lock);
    if (g_cu_ctx) {
        /* 同一時間只支援一個 context。 */
        pthread_mutex_unlock(&g_lock);
        return KUDA_ERROR_NOT_SUPPORTED;
    }
    r = kb_ctx_retain(&ctx, flags, dev);
    if (r == 0) {
        r = kb_ctx_set_current(ctx);
        if (r != 0)
            (void)kb_ctx_release(dev);   /* 綁不上就把剛取得的引用還回去 */
    }
    if (r != 0) {
        pthread_mutex_unlock(&g_lock);
        return from_drv(r);
    }
    g_cu_ctx = ctx;
    pthread_mutex_lock(&g_err_lock);
    g_drv_719 = 0;                       /* a new context starts without a sticky error */
    pthread_mutex_unlock(&g_err_lock);
    g_ctx.dev = dev;
    g_ctx.gen = ++g_gen;
    tls_gen = g_ctx.gen;                 /* 建立者這條執行緒已經綁好 */
    pthread_mutex_unlock(&g_lock);

    *pctx = &g_ctx;
    return KUDA_SUCCESS;
}

CUresult kuCtxDestroy_v2(CUcontext ctx)
{
    int dev;

    if (ctx != &g_ctx)
        return KUDA_ERROR_INVALID_CONTEXT;

    /* 先讓這條執行緒綁上 context，等還在排隊的工作做完，再釋放。 */
    if (bind_current() != KUDA_SUCCESS)
        return KUDA_ERROR_INVALID_CONTEXT;   /* 已經銷毀過了 */
    (void)kb_ctx_synchronize();

    pthread_mutex_lock(&g_lock);
    dev = g_ctx.dev;
    g_cu_ctx = NULL;                     /* 從這一刻起，其他執行緒的呼叫會得到 INVALID_CONTEXT */
    pthread_mutex_unlock(&g_lock);

    (void)kb_ctx_set_current(NULL);      /* 解除這條執行緒的綁定 */
    tls_gen = 0;
    pdl_forget();
    pthread_mutex_lock(&g_pdl_lock);
    g_pdl_refused = 0;                   /* a new context asks the driver again */
    g_pdl_said = 0;
    pthread_mutex_unlock(&g_pdl_lock);
    return from_drv(kb_ctx_release(dev));
}

CUresult kuCtxSynchronize(void)
{
    CUresult r = bind_current();

    if (r != KUDA_SUCCESS)
        return r;                        /* 沒有 context：INVALID_CONTEXT，不送進驅動 */
    /*
     * 等目前 context 裡排隊的工作全部做完（所有發射都在預設 stream 上，見檔頭）。
     * 發射本身的執行錯誤（例如核心越界存取）通常要到這裡或下一個同步的複製才會回報。
     */
    pdl_set_armed(1);                        /* a synchronizing point (PDL note) */
    return from_drv(kb_ctx_synchronize());   /* kuCtxSynchronize：轉交 cuCtxSynchronize */
}

/* ------------------------------------------------------------------ */
/* stream（只是把手，實際一律用預設 stream）                             */
/* ------------------------------------------------------------------ */

CUresult kuStreamCreate(CUstream *phStream, unsigned int Flags)
{
    CUresult r;

    (void)Flags;    /* 預設 stream 沒有「阻塞／非阻塞」之分，旗標不適用 */
    if (!phStream)
        return KUDA_ERROR_INVALID_VALUE;
    r = bind_current();
    if (r != KUDA_SUCCESS)
        return r;
    *phStream = &g_stream;
    return KUDA_SUCCESS;
}

CUresult kuStreamDestroy_v2(CUstream hStream)
{
    if (hStream != &g_stream)
        return KUDA_ERROR_INVALID_HANDLE;
    return bind_current();               /* 沒有真的資源要釋放 */
}

CUresult kuStreamSynchronize(CUstream hStream)
{
    CUresult r;

    if (!stream_ok(hStream))
        return KUDA_ERROR_INVALID_HANDLE;
    r = bind_current();
    if (r != KUDA_SUCCESS)
        return r;
    /* 所有工作都在預設 stream 上，等整個 context 做完就等於等這條 stream 做完。 */
    pdl_set_armed(1);
    return from_drv(kb_ctx_synchronize());
}

/* ------------------------------------------------------------------ */
/* 模組與核心函式                                                       */
/* ------------------------------------------------------------------ */

CUresult kuModuleLoad(CUmodule *module, const char *fname)
{
    void *mod = NULL;
    CUresult r;
    int k;

    if (!module || !fname)
        return KUDA_ERROR_INVALID_VALUE;
    r = bind_current();
    if (r != KUDA_SUCCESS)
        return r;
    pdl_set_armed(0);
    k = kb_module_load(&mod, fname);
    if (k != 0)
        return from_drv(k);
    *module = (CUmodule)mod;
    return KUDA_SUCCESS;
}

CUresult kuModuleUnload(CUmodule hmod)
{
    CUresult r;

    if (!hmod)
        return KUDA_ERROR_INVALID_HANDLE;
    r = bind_current();
    if (r != KUDA_SUCCESS)
        return r;
    pdl_forget();
    return from_drv(kb_module_unload((void *)hmod));
}

CUresult kuModuleGetFunction(CUfunction *hfunc, CUmodule hmod, const char *name)
{
    void *fn = NULL;
    CUresult r;
    int k;

    if (!hfunc || !name)
        return KUDA_ERROR_INVALID_VALUE;
    if (!hmod)
        return KUDA_ERROR_INVALID_HANDLE;
    r = bind_current();
    if (r != KUDA_SUCCESS)
        return r;
    /*
     * 找不到名稱時官方驅動回傳 NOT_FOUND，這裡原樣轉交、不動 *hfunc。
     * llm 靠這個錯誤碼判斷「可選核心不存在」，然後退回較慢的路徑。
     */
    k = kb_module_get_function(&fn, (void *)hmod, name);
    if (k != 0)
        return from_drv(k);
    pdl_record(fn, name);
    *hfunc = (CUfunction)fn;
    return KUDA_SUCCESS;
}

/* ------------------------------------------------------------------ */
/* 核心函式的屬性與佔用率                                               */
/* ------------------------------------------------------------------ */

/*
 * llm 用它讀 q4k_gemvr 的暫存器數（KU_FUNC_ATTRIBUTE_NUM_REGS），決定
 * 2048 列的 GEMV 用 256 還是 512 個執行緒的區塊。數值由官方驅動依 cubin 回報；
 * 屬性編號與 NVIDIA 相同（檔頭的編譯期檢查），原樣轉交。
 * 失敗時不動 *pi（和 kuModuleGetFunction 一樣）。
 */
CUresult kuFuncGetAttribute(int *pi, CUfunction_attribute attrib, CUfunction hfunc)
{
    int v = 0;
    CUresult r;
    int k;

    if (!pi)
        return KUDA_ERROR_INVALID_VALUE;
    if (!hfunc)
        return KUDA_ERROR_INVALID_HANDLE;
    r = bind_current();
    if (r != KUDA_SUCCESS)
        return r;
    k = kb_func_attr(&v, (int)attrib, (void *)hfunc);
    if (k != 0)
        return from_drv(k);              /* 不認得的屬性、失效的把手：驅動的錯誤碼原樣轉交 */
    *pi = v;
    return KUDA_SUCCESS;
}

/*
 * llm 用它找 attention_decode_gqa3 / _hd64 的區塊大小上限：從 19（或 24）個 warp 往下試，
 * 第一個「每個 SM 至少能放一個區塊」的大小就用它。
 * 區塊大小必須是正數（libkuda 的實作也這樣檢查）。超過上限的大小：libkuda 回報 0 個區塊
 * （成功），由呼叫端換更小的大小；官方驅動在這種情況回什麼，未在 RTX 5090 上驗證。
 * 呼叫端用 CHECK 包著這個呼叫，所以驅動若改回錯誤碼，llm 會在載入時停下並印出它。
 * 其他情況的結果與錯誤碼都原樣轉交。失敗時不動 *numBlocks。
 */
CUresult kuOccupancyMaxActiveBlocksPerMultiprocessor(int *numBlocks, CUfunction func,
                                                     int blockSize, size_t dynamicSMemSize)
{
    int n = 0;
    CUresult r;
    int k;

    if (!numBlocks || blockSize <= 0)
        return KUDA_ERROR_INVALID_VALUE;
    if (!func)
        return KUDA_ERROR_INVALID_HANDLE;
    r = bind_current();
    if (r != KUDA_SUCCESS)
        return r;
    k = kb_occupancy_max_blocks(&n, (void *)func, blockSize, dynamicSMemSize);
    if (k != 0)
        return from_drv(k);
    *numBlocks = n;
    return KUDA_SUCCESS;
}

/* ------------------------------------------------------------------ */
/* 裝置記憶體                                                           */
/* ------------------------------------------------------------------ */

CUresult kuMemAlloc_v2(CUdeviceptr *dptr, size_t bytesize)
{
    kb_u64 p = 0;
    CUresult r;
    int k;

    if (!dptr || bytesize == 0)
        return KUDA_ERROR_INVALID_VALUE;
    r = bind_current();
    if (r != KUDA_SUCCESS)
        return r;
    k = kb_mem_alloc(&p, bytesize);
    if (k != 0)
        return from_drv(k);
    *dptr = (CUdeviceptr)p;
    return KUDA_SUCCESS;
}

CUresult kuMemFree_v2(CUdeviceptr dptr)
{
    CUresult r = bind_current();

    if (r != KUDA_SUCCESS)
        return r;
    return from_drv(kb_mem_free((kb_u64)dptr));
}

CUresult kuMemsetD32_v2(CUdeviceptr dstDevice, unsigned int ui, size_t N)
{
    CUresult r = bind_current();

    if (r != KUDA_SUCCESS)
        return r;
    return from_drv(kb_memset_d32((kb_u64)dstDevice, ui, N));
}

CUresult kuMemcpyHtoD_v2(CUdeviceptr dstDevice, const void *srcHost, size_t ByteCount)
{
    CUresult r = bind_current();

    if (r != KUDA_SUCCESS)
        return r;
    return from_drv(kb_memcpy_h2d((kb_u64)dstDevice, srcHost, ByteCount));
}

CUresult kuMemcpyDtoH_v2(void *dstHost, CUdeviceptr srcDevice, size_t ByteCount)
{
    CUresult r = bind_current();

    if (r != KUDA_SUCCESS)
        return r;
    /* 同步讀回：在預設 stream 上執行，會等前面排隊的發射全部做完。 */
    pdl_set_armed(1);
    return from_drv(kb_memcpy_d2h(dstHost, (kb_u64)srcDevice, ByteCount));
}

CUresult kuMemcpyDtoD_v2(CUdeviceptr dstDevice, CUdeviceptr srcDevice, size_t ByteCount)
{
    CUresult r = bind_current();

    if (r != KUDA_SUCCESS)
        return r;
    return from_drv(kb_memcpy_d2d((kb_u64)dstDevice, (kb_u64)srcDevice, ByteCount));
}

/* ------------------------------------------------------------------ */
/* 發射核心                                                             */
/* ------------------------------------------------------------------ */

CUresult kuLaunchKernel(CUfunction f,
                        unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ,
                        unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
                        unsigned int sharedMemBytes, CUstream hStream,
                        void **kernelParams, void **extra)
{
    CUresult r;

    if (!f)
        return KUDA_ERROR_INVALID_HANDLE;
    if (!stream_ok(hStream))
        return KUDA_ERROR_INVALID_HANDLE;
    r = bind_current();
    if (r != KUDA_SUCCESS)
        return r;
    /*
     * 不論呼叫端傳哪個 stream 把手，實際都排進預設 stream。
     * kernelParams 是「指向各參數的指標」陣列，格式和官方驅動相同，直接轉交。
     */
    if (pdl_use((void *)f)) {
        int k = kb_launch_pdl((void *)f,
                              gridDimX, gridDimY, gridDimZ,
                              blockDimX, blockDimY, blockDimZ,
                              sharedMemBytes, kernelParams, extra);
        int k2;

        if (k == 0) {
            pdl_used();
            return KUDA_SUCCESS;
        }
        /* see the PDL note at the top: retry plainly */
        k2 = kb_launch((void *)f,
                       gridDimX, gridDimY, gridDimZ,
                       blockDimX, blockDimY, blockDimZ,
                       sharedMemBytes, kernelParams, extra);
        if (k2 == 0)
            pdl_refused(k);
        return from_drv(k2);
    }
    return from_drv(kb_launch((void *)f,
                              gridDimX, gridDimY, gridDimZ,
                              blockDimX, blockDimY, blockDimZ,
                              sharedMemBytes, kernelParams, extra));
}

/* ------------------------------------------------------------------ */
/* 錯誤字串                                                             */
/* ------------------------------------------------------------------ */

CUresult kuGetErrorString(CUresult error, const char **pStr)
{
    if (!pStr)
        return KUDA_ERROR_INVALID_VALUE;
    if (error == KUDA_ERROR_UNKNOWN) {
        int seen;

        pthread_mutex_lock(&g_err_lock);
        seen = g_drv_719;
        pthread_mutex_unlock(&g_err_lock);
        if (seen) {
            /* UNKNOWN that stands for a 719 from the driver (see from_drv). */
            *pStr = g_drv_719_str;
            return KUDA_SUCCESS;
        }
    }
    /* 錯誤碼數值與官方驅動相同，交給官方驅動轉成文字；不認得的碼會得到 NULL。 */
    return (CUresult)kb_error_string((int)error, pStr);
}

/*
 * 實作的 24 個函式（kuda.h 用巨集把不帶尾碼的名稱對到 _v2）：
 *   kuInit
 *   kuDeviceGetCount  kuDeviceGet  kuDeviceGetName  kuDeviceGetAttribute
 *   kuCtxCreate(_v2)  kuCtxDestroy(_v2)  kuCtxSynchronize
 *   kuStreamCreate  kuStreamDestroy(_v2)  kuStreamSynchronize
 *   kuModuleLoad  kuModuleUnload  kuModuleGetFunction
 *   kuFuncGetAttribute  kuOccupancyMaxActiveBlocksPerMultiprocessor
 *   kuMemAlloc(_v2)  kuMemFree(_v2)  kuMemsetD32(_v2)
 *   kuMemcpyHtoD(_v2)  kuMemcpyDtoH(_v2)  kuMemcpyDtoD(_v2)
 *   kuLaunchKernel
 *   kuGetErrorString
 */
