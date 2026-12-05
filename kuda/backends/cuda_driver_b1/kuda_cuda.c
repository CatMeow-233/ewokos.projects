/*
 * kuda_cuda.c - 把 KUDA 的 ku* 介面轉接到 NVIDIA 官方 CUDA Driver API（路線 B1）。
 *
 * 用途：
 *   在裝了 NVIDIA 官方驅動的 Linux 主機上（例如 RTX 5090，sm_120），
 *   讓 projects/llm 不經 libkuda 的核心與任何自製驅動，直接用官方驅動跑。
 *   連結時用這個檔加上 cuda_bridge.c **取代** libkuda.a，再連結官方的 libcuda。
 *
 * 範圍：
 *   只實作 projects/llm 實際用到的 21 個函式（清單見檔尾）。
 *   kuda.h 其餘的函式（event、occupancy、kuMemGetInfo 等）沒有實作；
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

#include "cuda_bridge.h"

/* ------------------------------------------------------------------ */
/* 把手的實際內容                                                       */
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
        return (CUresult)r;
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
    return (CUresult)kb_init(Flags);
}

CUresult kuDeviceGetCount(int *count)
{
    if (!count)
        return KUDA_ERROR_INVALID_VALUE;
    return (CUresult)kb_device_count(count);
}

CUresult kuDeviceGet(CUdevice *device, int ordinal)
{
    if (!device)
        return KUDA_ERROR_INVALID_VALUE;
    return (CUresult)kb_device_get(device, ordinal);
}

CUresult kuDeviceGetName(char *name, int len, CUdevice dev)
{
    if (!name || len <= 0)
        return KUDA_ERROR_INVALID_VALUE;
    return (CUresult)kb_device_name(name, len, dev);
}

CUresult kuDeviceGetAttribute(int *pi, CUdevice_attribute attrib, CUdevice dev)
{
    if (!pi)
        return KUDA_ERROR_INVALID_VALUE;
    return (CUresult)kb_device_attr(pi, (int)attrib, dev);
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
        return (CUresult)r;
    }
    g_cu_ctx = ctx;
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
    return (CUresult)kb_ctx_release(dev);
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
    return (CUresult)kb_ctx_synchronize();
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
    k = kb_module_load(&mod, fname);
    if (k != 0)
        return (CUresult)k;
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
    return (CUresult)kb_module_unload((void *)hmod);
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
        return (CUresult)k;
    *hfunc = (CUfunction)fn;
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
        return (CUresult)k;
    *dptr = (CUdeviceptr)p;
    return KUDA_SUCCESS;
}

CUresult kuMemFree_v2(CUdeviceptr dptr)
{
    CUresult r = bind_current();

    if (r != KUDA_SUCCESS)
        return r;
    return (CUresult)kb_mem_free((kb_u64)dptr);
}

CUresult kuMemsetD32_v2(CUdeviceptr dstDevice, unsigned int ui, size_t N)
{
    CUresult r = bind_current();

    if (r != KUDA_SUCCESS)
        return r;
    return (CUresult)kb_memset_d32((kb_u64)dstDevice, ui, N);
}

CUresult kuMemcpyHtoD_v2(CUdeviceptr dstDevice, const void *srcHost, size_t ByteCount)
{
    CUresult r = bind_current();

    if (r != KUDA_SUCCESS)
        return r;
    return (CUresult)kb_memcpy_h2d((kb_u64)dstDevice, srcHost, ByteCount);
}

CUresult kuMemcpyDtoH_v2(void *dstHost, CUdeviceptr srcDevice, size_t ByteCount)
{
    CUresult r = bind_current();

    if (r != KUDA_SUCCESS)
        return r;
    /* 同步讀回：在預設 stream 上執行，會等前面排隊的發射全部做完。 */
    return (CUresult)kb_memcpy_d2h(dstHost, (kb_u64)srcDevice, ByteCount);
}

CUresult kuMemcpyDtoD_v2(CUdeviceptr dstDevice, CUdeviceptr srcDevice, size_t ByteCount)
{
    CUresult r = bind_current();

    if (r != KUDA_SUCCESS)
        return r;
    return (CUresult)kb_memcpy_d2d((kb_u64)dstDevice, (kb_u64)srcDevice, ByteCount);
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
    return (CUresult)kb_launch((void *)f,
                               gridDimX, gridDimY, gridDimZ,
                               blockDimX, blockDimY, blockDimZ,
                               sharedMemBytes, kernelParams, extra);
}

/* ------------------------------------------------------------------ */
/* 錯誤字串                                                             */
/* ------------------------------------------------------------------ */

CUresult kuGetErrorString(CUresult error, const char **pStr)
{
    if (!pStr)
        return KUDA_ERROR_INVALID_VALUE;
    /* 錯誤碼數值與官方驅動相同，交給官方驅動轉成文字；不認得的碼會得到 NULL。 */
    return (CUresult)kb_error_string((int)error, pStr);
}

/*
 * 實作的 21 個函式（kuda.h 用巨集把不帶尾碼的名稱對到 _v2）：
 *   kuInit
 *   kuDeviceGetCount  kuDeviceGet  kuDeviceGetName  kuDeviceGetAttribute
 *   kuCtxCreate(_v2)  kuCtxDestroy(_v2)
 *   kuStreamCreate  kuStreamDestroy(_v2)  kuStreamSynchronize
 *   kuModuleLoad  kuModuleUnload  kuModuleGetFunction
 *   kuMemAlloc(_v2)  kuMemFree(_v2)  kuMemsetD32(_v2)
 *   kuMemcpyHtoD(_v2)  kuMemcpyDtoH(_v2)  kuMemcpyDtoD(_v2)
 *   kuLaunchKernel
 *   kuGetErrorString
 */
