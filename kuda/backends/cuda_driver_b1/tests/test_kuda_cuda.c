/*
 * test_kuda_cuda.c - 轉接層的單元測試（對假驅動 mock_cuda.c 執行）。
 *
 * 只透過 kuda.h 的公開介面呼叫轉接層，和 llm 的用法相同；
 * 另外用 mock_ctl.h 讀假驅動的計數器，確認轉接層有沒有守住兩個關鍵行為：
 *   - 跨執行緒時自動綁定 context；
 *   - 發射與同步複製排在同一條 stream 上，讀回一定看得到前面發射的結果。
 *
 * 用法：test_kuda_cuda <一個存在的檔案路徑>
 *       （路徑只是拿來當成「模組檔」交給假驅動，內容不會被解析）
 * 結束碼：0 表示全部通過，1 表示有檢查失敗。
 */
#include <kuda.h>

#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "mock_cuda/mock_ctl.h"

static int checks, failures;

/* 檢查一個條件；失敗時印出位置與說明，但繼續跑完其他檢查。 */
#define CHECK(cond, what) do { \
    checks++; \
    if (!(cond)) { \
        failures++; \
        printf("  失敗 %s:%d  %s\n", __FILE__, __LINE__, what); \
    } \
} while (0)

#define CHECK_OK(call, what) do { \
    CUresult r_ = (call); \
    checks++; \
    if (r_ != KUDA_SUCCESS) { \
        failures++; \
        printf("  失敗 %s:%d  %s（回傳 %d）\n", __FILE__, __LINE__, what, (int)r_); \
    } \
} while (0)

static const char *module_path;

/* 讀回一個 32 位元整數；失敗回傳 0xFFFFFFFF。 */
static uint32_t read_u32(CUdeviceptr p)
{
    uint32_t v = 0xFFFFFFFFu;

    if (kuMemcpyDtoH(&v, p, sizeof(v)) != KUDA_SUCCESS)
        return 0xFFFFFFFFu;
    return v;
}

/* ------------------------------------------------------------------ */

static void test_device_and_errors_without_context(void)
{
    int count = -1, warp = -1;
    CUdevice dev = -1;
    CUdeviceptr p = 0;
    CUstream s = NULL;
    char name[64] = "";
    const char *str = NULL;

    printf("[1] 裝置查詢，以及沒有 context 時的錯誤\n");
    mock_reset();
    CHECK_OK(kuInit(0), "kuInit");
    CHECK_OK(kuDeviceGetCount(&count), "kuDeviceGetCount");
    CHECK(count == 1, "裝置數應為 1");
    CHECK_OK(kuDeviceGet(&dev, 0), "kuDeviceGet");
    CHECK_OK(kuDeviceGetName(name, sizeof(name), dev), "kuDeviceGetName");
    CHECK(strcmp(name, "Mock CUDA Device") == 0, "裝置名稱應原樣傳回");
    CHECK_OK(kuDeviceGetAttribute(&warp, KU_DEVICE_ATTRIBUTE_WARP_SIZE, dev), "kuDeviceGetAttribute");
    CHECK(warp == 32, "WARP_SIZE 的編號應與官方一致（讀到 32）");

    /* 還沒建立 context：轉接層要自己擋下來，不可以把呼叫送進驅動。 */
    CHECK(kuMemAlloc(&p, 16) == KUDA_ERROR_INVALID_CONTEXT, "沒有 context 時配置記憶體應回 INVALID_CONTEXT");
    CHECK(kuStreamCreate(&s, KU_STREAM_DEFAULT) == KUDA_ERROR_INVALID_CONTEXT, "沒有 context 時建立 stream 應回 INVALID_CONTEXT");
    CHECK(mock_no_context_errors() == 0, "沒有 context 的呼叫不應該到達驅動");

    /* 錯誤字串交給驅動轉換。 */
    CHECK_OK(kuGetErrorString(KUDA_ERROR_NOT_FOUND, &str), "kuGetErrorString");
    CHECK(str != NULL && strlen(str) > 0, "已知錯誤碼應有文字");
    str = "x";
    CHECK(kuGetErrorString((CUresult)12345, &str) != KUDA_SUCCESS && str == NULL, "不認得的錯誤碼應回錯誤並給 NULL");

    /* 參數檢查。 */
    CHECK(kuDeviceGetCount(NULL) == KUDA_ERROR_INVALID_VALUE, "NULL 參數應回 INVALID_VALUE");
}

static void test_single_thread_flow(void)
{
    CUdevice dev = 0;
    CUcontext ctx = NULL, ctx2 = NULL;
    CUstream stream = NULL;
    CUmodule mod = NULL;
    CUfunction f_inc = NULL, f_add = NULL, f_missing = (CUfunction)(uintptr_t)0x1234;
    CUdeviceptr a = 0, b = 0;
    uint32_t host[4] = { 10, 20, 30, 40 }, back[4] = { 0, 0, 0, 0 };
    unsigned int add = 7;
    void *p_inc[1], *p_add[2];
    int i, set_before;

    printf("[2] 單一執行緒：建立、上傳、發射、讀回的順序\n");
    mock_reset();
    CHECK_OK(kuInit(0), "kuInit");
    CHECK_OK(kuDeviceGet(&dev, 0), "kuDeviceGet");
    CHECK_OK(kuCtxCreate(&ctx, 0, dev), "kuCtxCreate");
    CHECK(ctx != NULL, "應拿到 context 把手");
    CHECK(mock_primary_refcount() == 1, "primary context 引用計數應為 1");
    CHECK(kuCtxCreate(&ctx2, 0, dev) == KUDA_ERROR_NOT_SUPPORTED, "第二個 context 應被拒絕");
    CHECK(mock_primary_refcount() == 1, "被拒絕的建立不應多拿引用");

    CHECK_OK(kuStreamCreate(&stream, KU_STREAM_DEFAULT), "kuStreamCreate");
    CHECK(stream != NULL, "應拿到 stream 把手");

    /* 模組與核心函式。 */
    CHECK(kuModuleLoad(&mod, "/沒有/這個/檔案.cubin") == KUDA_ERROR_FILE_NOT_FOUND, "檔案不存在應回 FILE_NOT_FOUND");
    CHECK_OK(kuModuleLoad(&mod, module_path), "kuModuleLoad");
    CHECK_OK(kuModuleGetFunction(&f_inc, mod, "inc_u32"), "取得 inc_u32");
    CHECK_OK(kuModuleGetFunction(&f_add, mod, "add_u32"), "取得 add_u32");
    CHECK(kuModuleGetFunction(&f_missing, mod, "不存在的核心") == KUDA_ERROR_NOT_FOUND, "核心不存在應回 NOT_FOUND");
    CHECK(f_missing == (CUfunction)(uintptr_t)0x1234, "找不到核心時不應改動輸出參數");

    /* 上傳與讀回。 */
    CHECK_OK(kuMemAlloc(&a, sizeof(host)), "kuMemAlloc a");
    CHECK_OK(kuMemAlloc(&b, sizeof(host)), "kuMemAlloc b");
    CHECK_OK(kuMemcpyHtoD(a, host, sizeof(host)), "kuMemcpyHtoD");
    CHECK_OK(kuMemcpyDtoH(back, a, sizeof(back)), "kuMemcpyDtoH");
    CHECK(memcmp(host, back, sizeof(host)) == 0, "上傳後讀回應相同");
    CHECK_OK(kuMemsetD32(b, 0, 4), "kuMemsetD32");
    CHECK(read_u32(b) == 0, "清零後應為 0");

    /* 關鍵：連續發射後「不呼叫同步」直接讀回，必須看得到全部結果。 */
    p_inc[0] = &b;
    for (i = 0; i < 5; i++)
        CHECK_OK(kuLaunchKernel(f_inc, 1, 1, 1, 1, 1, 1, 0, stream, p_inc, NULL), "kuLaunchKernel inc");
    CHECK(read_u32(b) == 5, "發射 5 次後直接讀回應為 5（讀回要等前面的發射做完）");

    /* 參數是「指向參數的指標」陣列，要原樣轉交。 */
    p_add[0] = &b;
    p_add[1] = &add;
    CHECK_OK(kuLaunchKernel(f_add, 1, 1, 1, 1, 1, 1, 0, stream, p_add, NULL), "kuLaunchKernel add");
    /* 發射後馬上做裝置內複製：複製也要排在發射之後。 */
    CHECK_OK(kuMemcpyDtoD(a, b, sizeof(uint32_t)), "kuMemcpyDtoD");
    CHECK(read_u32(a) == 12, "發射後的裝置內複製應拿到新值 12");

    /* 用 NULL（預設 stream）發射也可以。 */
    CHECK_OK(kuLaunchKernel(f_inc, 1, 1, 1, 1, 1, 1, 0, NULL, p_inc, NULL), "用預設 stream 發射");
    CHECK(read_u32(b) == 13, "預設 stream 發射後讀回應為 13");

    CHECK(mock_launches_default() == 7, "7 次發射都應排在預設 stream");
    CHECK(mock_launches_other() == 0, "不應有發射排到別條 stream");
    CHECK(mock_stale_reads() == 0, "不應有讀到舊資料的情況");

    /* 同步：對應到等整個 context 做完。 */
    set_before = mock_ctx_synchronize_calls();
    CHECK_OK(kuStreamSynchronize(stream), "kuStreamSynchronize");
    CHECK(mock_ctx_synchronize_calls() == set_before + 1, "kuStreamSynchronize 應等整個 context");

    /* 把手檢查。 */
    CHECK(kuLaunchKernel(f_inc, 1, 1, 1, 1, 1, 1, 0, (CUstream)(uintptr_t)0xBAD0, p_inc, NULL) == KUDA_ERROR_INVALID_HANDLE, "不認得的 stream 把手應回 INVALID_HANDLE");
    CHECK(kuLaunchKernel(NULL, 1, 1, 1, 1, 1, 1, 0, stream, p_inc, NULL) == KUDA_ERROR_INVALID_HANDLE, "NULL 核心應回 INVALID_HANDLE");
    CHECK(kuStreamDestroy((CUstream)(uintptr_t)0xBAD0) == KUDA_ERROR_INVALID_HANDLE, "銷毀不認得的 stream 應回 INVALID_HANDLE");

    /* 同一條執行緒從頭到尾只需要綁定一次（建立時那一次）。 */
    CHECK(mock_set_current_calls() == 1, "單一執行緒應只綁定一次 context");
    CHECK(mock_no_context_errors() == 0, "驅動不應收到沒有 context 的呼叫");

    /* 釋放。 */
    CHECK_OK(kuMemFree(a), "kuMemFree a");
    CHECK_OK(kuMemFree(b), "kuMemFree b");
    CHECK_OK(kuStreamDestroy(stream), "kuStreamDestroy");
    CHECK_OK(kuModuleUnload(mod), "kuModuleUnload");
    CHECK_OK(kuCtxDestroy(ctx), "kuCtxDestroy");
    CHECK(mock_live_allocs() == 0, "裝置記憶體應全部釋放");
    CHECK(mock_live_modules() == 0, "模組應全部卸載");
    CHECK(mock_primary_refcount() == 0, "primary context 引用計數應歸零");
    CHECK(kuCtxDestroy(ctx) == KUDA_ERROR_INVALID_CONTEXT, "重複銷毀應回 INVALID_CONTEXT");
    CHECK(kuMemAlloc(&a, 16) == KUDA_ERROR_INVALID_CONTEXT, "銷毀後配置記憶體應回 INVALID_CONTEXT");
}

/* ------------------------------------------------------------------ */
/* 跨執行緒：模擬 llm_server「主執行緒載入、連線執行緒推論」              */
/* ------------------------------------------------------------------ */

struct worker_args {
    CUfunction f_inc;
    CUstream stream;
    CUdeviceptr buf;
    int rounds;
    int ok;                 /* 全部呼叫都成功 */
    uint32_t last;          /* 最後讀回的值 */
    int binds_after_first;  /* 第一個呼叫之後，驅動多收到幾次綁定 */
    int binds_after_all;    /* 全部做完之後，累計多收到幾次綁定 */
};

static void *worker_once(void *arg)
{
    struct worker_args *w = (struct worker_args *)arg;
    void *p[1];
    int before = mock_set_current_calls(), i;

    p[0] = &w->buf;
    w->ok = 1;
    /* 這條執行緒從沒呼叫過任何 ku* 函式，第一個呼叫就是發射。 */
    if (kuLaunchKernel(w->f_inc, 1, 1, 1, 1, 1, 1, 0, w->stream, p, NULL) != KUDA_SUCCESS)
        w->ok = 0;
    w->binds_after_first = mock_set_current_calls() - before;
    for (i = 1; i < w->rounds; i++)
        if (kuLaunchKernel(w->f_inc, 1, 1, 1, 1, 1, 1, 0, w->stream, p, NULL) != KUDA_SUCCESS)
            w->ok = 0;
    w->last = read_u32(w->buf);
    w->binds_after_all = mock_set_current_calls() - before;
    return NULL;
}

static void test_cross_thread_binding(void)
{
    CUdevice dev = 0;
    CUcontext ctx = NULL;
    CUstream stream = NULL;
    CUmodule mod = NULL;
    CUfunction f_inc = NULL;
    CUdeviceptr buf = 0;
    struct worker_args w1, w2;
    pthread_t t1, t2;

    printf("[3] 跨執行緒：主執行緒載入，兩條新執行緒先後推論\n");
    mock_reset();
    CHECK_OK(kuInit(0), "kuInit");
    CHECK_OK(kuDeviceGet(&dev, 0), "kuDeviceGet");
    CHECK_OK(kuCtxCreate(&ctx, 0, dev), "kuCtxCreate");
    CHECK_OK(kuStreamCreate(&stream, KU_STREAM_DEFAULT), "kuStreamCreate");
    CHECK_OK(kuModuleLoad(&mod, module_path), "kuModuleLoad");
    CHECK_OK(kuModuleGetFunction(&f_inc, mod, "inc_u32"), "取得 inc_u32");
    CHECK_OK(kuMemAlloc(&buf, sizeof(uint32_t)), "kuMemAlloc");
    CHECK_OK(kuMemsetD32(buf, 0, 1), "kuMemsetD32");

    memset(&w1, 0, sizeof(w1));
    w1.f_inc = f_inc; w1.stream = stream; w1.buf = buf; w1.rounds = 4;
    w2 = w1;
    w2.rounds = 3;

    /* 兩條執行緒輪流（不同時）使用，和 llm_server 用全域鎖序列化推論的情況一樣。 */
    CHECK(pthread_create(&t1, NULL, worker_once, &w1) == 0, "建立執行緒 1");
    pthread_join(t1, NULL);
    CHECK(pthread_create(&t2, NULL, worker_once, &w2) == 0, "建立執行緒 2");
    pthread_join(t2, NULL);

    CHECK(w1.ok, "執行緒 1 的呼叫應全部成功");
    CHECK(w1.binds_after_first == 1, "執行緒 1 的第一個呼叫應自動綁定 context（剛好一次）");
    CHECK(w1.binds_after_all == 1, "執行緒 1 之後的呼叫不應重複綁定");
    CHECK(w1.last == 4, "執行緒 1 讀回應為 4");
    CHECK(w2.ok, "執行緒 2 的呼叫應全部成功");
    CHECK(w2.binds_after_first == 1, "執行緒 2 的第一個呼叫應自動綁定 context（剛好一次）");
    CHECK(w2.last == 7, "執行緒 2 讀回應為 7（接續執行緒 1 的結果）");
    CHECK(mock_no_context_errors() == 0, "驅動不應收到沒有 context 的呼叫");
    CHECK(mock_stale_reads() == 0, "不應有讀到舊資料的情況");

    /* 主執行緒回來繼續用，不需要重新綁定。 */
    CHECK(read_u32(buf) == 7, "主執行緒讀回應為 7");
    CHECK(mock_set_current_calls() == 3, "總共應綁定 3 次：主執行緒 1 次、兩條工作執行緒各 1 次");

    CHECK_OK(kuMemFree(buf), "kuMemFree");
    CHECK_OK(kuModuleUnload(mod), "kuModuleUnload");
    CHECK_OK(kuStreamDestroy(stream), "kuStreamDestroy");
    CHECK_OK(kuCtxDestroy(ctx), "kuCtxDestroy");
}

/* ------------------------------------------------------------------ */
/* 重建 context：一條活著的工作執行緒橫跨「銷毀再建立」                    */
/* ------------------------------------------------------------------ */

struct stepper {
    pthread_mutex_t mu;
    pthread_cond_t cv;
    int step;               /* 主執行緒要求工作執行緒做第幾步；-1 表示結束 */
    int done;               /* 工作執行緒做完第幾步 */
    CUdeviceptr buf;
    CUresult result;        /* 這一步的回傳值 */
    uint32_t value;         /* 這一步讀到的值 */
    int binds;              /* 這一步讓驅動多收到幾次綁定 */
};

static void *worker_stepper(void *arg)
{
    struct stepper *s = (struct stepper *)arg;
    int my = 0;

    pthread_mutex_lock(&s->mu);
    for (;;) {
        while (s->step == my)
            pthread_cond_wait(&s->cv, &s->mu);
        if (s->step < 0)
            break;
        my = s->step;
        pthread_mutex_unlock(&s->mu);
        {
            int before = mock_set_current_calls();
            uint32_t v = 0xFFFFFFFFu;
            CUresult r = kuMemcpyDtoH(&v, s->buf, sizeof(v));
            pthread_mutex_lock(&s->mu);
            s->result = r;
            s->value = v;
            s->binds = mock_set_current_calls() - before;
        }
        s->done = my;
        pthread_cond_broadcast(&s->cv);
    }
    pthread_mutex_unlock(&s->mu);
    return NULL;
}

/* 要求工作執行緒做下一步，並等它做完。 */
static void run_step(struct stepper *s, CUdeviceptr buf)
{
    pthread_mutex_lock(&s->mu);
    s->buf = buf;
    s->step++;
    pthread_cond_broadcast(&s->cv);
    while (s->done != s->step)
        pthread_cond_wait(&s->cv, &s->mu);
    pthread_mutex_unlock(&s->mu);
}

static void test_recreate_context(void)
{
    CUdevice dev = 0;
    CUcontext ctx = NULL;
    CUdeviceptr buf = 0, stale;
    uint32_t v = 111;
    struct stepper s;
    pthread_t t;

    printf("[4] 重建 context：活著的執行緒要自動改綁到新的 context\n");
    mock_reset();
    memset(&s, 0, sizeof(s));
    pthread_mutex_init(&s.mu, NULL);
    pthread_cond_init(&s.cv, NULL);

    CHECK_OK(kuInit(0), "kuInit");
    CHECK_OK(kuDeviceGet(&dev, 0), "kuDeviceGet");
    CHECK_OK(kuCtxCreate(&ctx, 0, dev), "第一次 kuCtxCreate");
    CHECK_OK(kuMemAlloc(&buf, sizeof(v)), "kuMemAlloc");
    CHECK_OK(kuMemcpyHtoD(buf, &v, sizeof(v)), "kuMemcpyHtoD");
    CHECK(pthread_create(&t, NULL, worker_stepper, &s) == 0, "建立工作執行緒");

    /* 第 1 步：工作執行緒在第一個 context 上讀。 */
    run_step(&s, buf);
    CHECK(s.result == KUDA_SUCCESS && s.value == 111, "第一個 context：工作執行緒讀回應為 111");
    CHECK(s.binds == 1, "第一個 context：工作執行緒應綁定一次");

    /* 銷毀。工作執行緒還握著舊的綁定。 */
    stale = buf;
    CHECK_OK(kuMemFree(buf), "kuMemFree");
    CHECK_OK(kuCtxDestroy(ctx), "kuCtxDestroy");

    /* 第 2 步：沒有 context 的期間，工作執行緒的呼叫要被轉接層擋下。 */
    run_step(&s, stale);
    CHECK(s.result == KUDA_ERROR_INVALID_CONTEXT, "沒有 context 的期間：應回 INVALID_CONTEXT");
    CHECK(s.binds == 0, "沒有 context 的期間：不應嘗試綁定");
    CHECK(mock_no_context_errors() == 0, "沒有 context 的期間：呼叫不應到達驅動");

    /* 重建。 */
    v = 222;
    CHECK_OK(kuCtxCreate(&ctx, 0, dev), "第二次 kuCtxCreate");
    CHECK(mock_contexts_created() == 2, "驅動應建立過兩個 context");
    CHECK_OK(kuMemAlloc(&buf, sizeof(v)), "kuMemAlloc");
    CHECK_OK(kuMemcpyHtoD(buf, &v, sizeof(v)), "kuMemcpyHtoD");

    /* 第 3 步：同一條工作執行緒在新的 context 上讀，必須自動改綁。 */
    run_step(&s, buf);
    CHECK(s.result == KUDA_SUCCESS && s.value == 222, "第二個 context：工作執行緒讀回應為 222");
    CHECK(s.binds == 1, "第二個 context：工作執行緒應重新綁定一次");

    /* 第 4 步：再讀一次，不需要再綁。 */
    run_step(&s, buf);
    CHECK(s.result == KUDA_SUCCESS && s.binds == 0, "第二個 context：之後的呼叫不應重複綁定");
    CHECK(mock_no_context_errors() == 0, "整個過程驅動都不應收到沒有 context 的呼叫");

    pthread_mutex_lock(&s.mu);
    s.step = -1;
    pthread_cond_broadcast(&s.cv);
    pthread_mutex_unlock(&s.mu);
    pthread_join(t, NULL);

    CHECK_OK(kuMemFree(buf), "kuMemFree");
    CHECK_OK(kuCtxDestroy(ctx), "kuCtxDestroy");
    CHECK(mock_primary_refcount() == 0, "primary context 引用計數應歸零");
    pthread_mutex_destroy(&s.mu);
    pthread_cond_destroy(&s.cv);
}

/* ------------------------------------------------------------------ */
/* Mock driver modes: strict by default, permissive only for "1"        */
/* ------------------------------------------------------------------ */

/* Looks up an unknown kernel name; returns 1 iff the strict answer came
 * back (NOT_FOUND and the output parameter untouched). */
static int lookup_is_strict(CUmodule mod)
{
    CUfunction f = (CUfunction)(uintptr_t)0x1234;

    return kuModuleGetFunction(&f, mod, "rmsnorm") == KUDA_ERROR_NOT_FOUND
        && f == (CUfunction)(uintptr_t)0x1234;
}

static void test_strict_vs_permissive(void)
{
    CUdevice dev = 0;
    CUcontext ctx = NULL;
    CUstream stream = NULL;
    CUmodule mod = NULL;
    CUfunction f_nop = NULL, f_inc = NULL;
    CUdeviceptr buf = 0;
    void *p[1];
    int i, all_ok = 1, nop_before, queued_before;

    printf("[5] 假驅動的寬鬆模式：只有 MOCK_CUDA_ANY_KERNEL=1 才開啟\n");
    mock_reset();
    unsetenv("MOCK_CUDA_ANY_KERNEL");
    unsetenv("KUDA_B1_PDL");
    unsetenv("MOCK_CUDA_STICKY_719_AT");
    CHECK_OK(kuInit(0), "kuInit");
    CHECK_OK(kuDeviceGet(&dev, 0), "kuDeviceGet");
    CHECK_OK(kuCtxCreate(&ctx, 0, dev), "kuCtxCreate");
    CHECK_OK(kuStreamCreate(&stream, KU_STREAM_DEFAULT), "kuStreamCreate");
    CHECK_OK(kuModuleLoad(&mod, module_path), "kuModuleLoad");
    CHECK_OK(kuMemAlloc(&buf, sizeof(uint32_t)), "kuMemAlloc");
    CHECK_OK(kuMemsetD32(buf, 0, 1), "kuMemsetD32");

    CHECK(lookup_is_strict(mod), "沒有設定環境變數：不認得的核心應回 NOT_FOUND（嚴格模式）");
    setenv("MOCK_CUDA_ANY_KERNEL", "0", 1);
    CHECK(lookup_is_strict(mod), "值為 0：仍是嚴格模式");
    setenv("MOCK_CUDA_ANY_KERNEL", "11", 1);
    CHECK(lookup_is_strict(mod), "值為 11：仍是嚴格模式");
    setenv("MOCK_CUDA_ANY_KERNEL", "", 1);
    CHECK(lookup_is_strict(mod), "值為空字串：仍是嚴格模式");

    setenv("MOCK_CUDA_ANY_KERNEL", "1", 1);
    CHECK_OK(kuModuleGetFunction(&f_nop, mod, "rmsnorm"), "寬鬆模式：不認得的核心也能取得");
    CHECK(f_nop != NULL, "寬鬆模式：應拿到空核心的把手");
    CHECK_OK(kuModuleGetFunction(&f_inc, mod, "inc_u32"), "寬鬆模式：認得的核心照舊取得");

    /* More launches than the mock queue holds (256): no-ops must not queue. */
    nop_before = mock_noop_launches();
    queued_before = mock_launches_default() + mock_launches_other();
    p[0] = &buf;
    for (i = 0; i < 300; i++)
        if (kuLaunchKernel(f_nop, 1, 1, 1, 256, 1, 1, 0, stream, p, NULL) != KUDA_SUCCESS)
            all_ok = 0;
    CHECK(all_ok, "寬鬆模式：連續 300 次空核心發射都成功（不受佇列 256 的上限影響）");
    CHECK(mock_noop_launches() == nop_before + 300, "寬鬆模式：300 次都算在空核心上");
    CHECK(mock_launches_default() + mock_launches_other() == queued_before, "寬鬆模式：空核心不排進佇列");
    CHECK(read_u32(buf) == 0, "寬鬆模式：空核心不改動記憶體");
    p[0] = &buf;
    CHECK_OK(kuLaunchKernel(f_inc, 1, 1, 1, 1, 1, 1, 0, stream, p, NULL), "寬鬆模式：認得的核心照舊發射");
    CHECK(read_u32(buf) == 1, "寬鬆模式：認得的核心照舊執行（讀回 1）");

    unsetenv("MOCK_CUDA_ANY_KERNEL");
    CHECK(lookup_is_strict(mod), "拿掉環境變數後：回到嚴格模式");
    CHECK(mock_no_context_errors() == 0, "驅動不應收到沒有 context 的呼叫");

    CHECK_OK(kuMemFree(buf), "kuMemFree");
    CHECK_OK(kuModuleUnload(mod), "kuModuleUnload");
    CHECK_OK(kuStreamDestroy(stream), "kuStreamDestroy");
    CHECK_OK(kuCtxDestroy(ctx), "kuCtxDestroy");
}

/* ------------------------------------------------------------------ */
/* kuCtxSynchronize, kuFuncGetAttribute, kuOccupancy...: the three calls */
/* the merged engine added (llm.c kuda_setup and its LLM_DBG dump)       */
/* ------------------------------------------------------------------ */

struct query_args {
    CUfunction f;
    CUresult attr_r, occ_r;
    int regs, blocks;
    int binds;              /* bindings the driver saw during this thread's calls */
};

/* A thread whose FIRST ku* call is kuFuncGetAttribute (as when another
 * thread loaded the model), then an occupancy query. */
static void *worker_query(void *arg)
{
    struct query_args *q = (struct query_args *)arg;
    int before = mock_set_current_calls();

    q->attr_r = kuFuncGetAttribute(&q->regs, KU_FUNC_ATTRIBUTE_NUM_REGS, q->f);
    q->occ_r = kuOccupancyMaxActiveBlocksPerMultiprocessor(&q->blocks, q->f, 19 * 32, 0);
    q->binds = mock_set_current_calls() - before;
    return NULL;
}

static void test_sync_attr_occupancy(void)
{
    CUdevice dev = 0;
    CUcontext ctx = NULL;
    CUstream stream = NULL;
    CUmodule mod = NULL;
    CUfunction f_inc = NULL, f_add = NULL;
    CUfunction f_bad = (CUfunction)(uintptr_t)0xBAD0;
    CUdeviceptr buf = 0;
    struct query_args q;
    pthread_t t;
    void *p[1];
    int v, n, i, sync_before, attr_before, occ_before, cap;

    printf("[6] kuCtxSynchronize、kuFuncGetAttribute、kuOccupancyMaxActiveBlocksPerMultiprocessor\n");
    mock_reset();
    CHECK_OK(kuInit(0), "kuInit");
    CHECK_OK(kuDeviceGet(&dev, 0), "kuDeviceGet");

    /* No context yet: the shim answers itself, nothing reaches the driver. */
    v = -7; n = -7;
    CHECK(kuCtxSynchronize() == KUDA_ERROR_INVALID_CONTEXT, "沒有 context 時 kuCtxSynchronize 應回 INVALID_CONTEXT");
    CHECK(kuFuncGetAttribute(&v, KU_FUNC_ATTRIBUTE_NUM_REGS, f_bad) == KUDA_ERROR_INVALID_CONTEXT, "沒有 context 時 kuFuncGetAttribute 應回 INVALID_CONTEXT");
    CHECK(kuOccupancyMaxActiveBlocksPerMultiprocessor(&n, f_bad, 256, 0) == KUDA_ERROR_INVALID_CONTEXT, "沒有 context 時 kuOccupancyMaxActiveBlocksPerMultiprocessor 應回 INVALID_CONTEXT");
    CHECK(v == -7 && n == -7, "失敗時不應改動輸出參數");
    CHECK(mock_no_context_errors() == 0 && mock_ctx_synchronize_calls() == 0
          && mock_func_attr_calls() == 0 && mock_occupancy_calls() == 0, "沒有 context 的呼叫不應該到達驅動");

    CHECK_OK(kuCtxCreate(&ctx, 0, dev), "kuCtxCreate");
    CHECK_OK(kuStreamCreate(&stream, KU_STREAM_DEFAULT), "kuStreamCreate");
    CHECK_OK(kuModuleLoad(&mod, module_path), "kuModuleLoad");
    CHECK_OK(kuModuleGetFunction(&f_inc, mod, "inc_u32"), "取得 inc_u32");
    CHECK_OK(kuModuleGetFunction(&f_add, mod, "add_u32"), "取得 add_u32");
    CHECK_OK(kuMemAlloc(&buf, sizeof(uint32_t)), "kuMemAlloc");
    CHECK_OK(kuMemsetD32(buf, 0, 1), "kuMemsetD32");

    /* kuCtxSynchronize: waits for every queued launch, through the driver. */
    p[0] = &buf;
    for (i = 0; i < 3; i++)
        CHECK_OK(kuLaunchKernel(f_inc, 1, 1, 1, 1, 1, 1, 0, stream, p, NULL), "kuLaunchKernel inc");
    CHECK(mock_pending_launches() == 3, "同步之前假驅動應有 3 個還沒執行的發射");
    sync_before = mock_ctx_synchronize_calls();
    CHECK_OK(kuCtxSynchronize(), "kuCtxSynchronize");
    CHECK(mock_ctx_synchronize_calls() == sync_before + 1, "kuCtxSynchronize 應轉交 cuCtxSynchronize 一次");
    CHECK(mock_pending_launches() == 0, "kuCtxSynchronize 之後不應有還沒執行的發射");
    CHECK(read_u32(buf) == 3, "同步之後讀回應為 3");

    /* kuFuncGetAttribute: handle and attribute are passed on unchanged. */
    attr_before = mock_func_attr_calls();
    v = -1;
    CHECK_OK(kuFuncGetAttribute(&v, KU_FUNC_ATTRIBUTE_NUM_REGS, f_inc), "kuFuncGetAttribute NUM_REGS inc_u32");
    CHECK(v == MOCK_REGS_INC_U32, "inc_u32 的暫存器數應是假驅動給的值（屬性編號與核心把手原樣轉交）");
    v = -1;
    CHECK_OK(kuFuncGetAttribute(&v, KU_FUNC_ATTRIBUTE_NUM_REGS, f_add), "kuFuncGetAttribute NUM_REGS add_u32");
    CHECK(v == MOCK_REGS_ADD_U32, "add_u32 的暫存器數應是假驅動給的值");
    v = -1;
    CHECK_OK(kuFuncGetAttribute(&v, KU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, f_inc), "kuFuncGetAttribute MAX_THREADS_PER_BLOCK");
    CHECK(v == 1024, "MAX_THREADS_PER_BLOCK 的編號應與官方一致（讀到 1024）");
    v = -1;
    CHECK_OK(kuFuncGetAttribute(&v, KU_FUNC_ATTRIBUTE_BINARY_VERSION, f_inc), "kuFuncGetAttribute BINARY_VERSION");
    CHECK(v == 120, "BINARY_VERSION 的編號應與官方一致（讀到 120）");
    CHECK(mock_func_attr_calls() == attr_before + 4, "四次查詢都應到達驅動");
    /* Failure paths: argument checks in the shim, driver errors passed on. */
    v = -7;
    CHECK(kuFuncGetAttribute(NULL, KU_FUNC_ATTRIBUTE_NUM_REGS, f_inc) == KUDA_ERROR_INVALID_VALUE, "NULL 輸出參數應回 INVALID_VALUE");
    CHECK(kuFuncGetAttribute(&v, KU_FUNC_ATTRIBUTE_NUM_REGS, NULL) == KUDA_ERROR_INVALID_HANDLE, "NULL 核心應回 INVALID_HANDLE");
    CHECK(mock_func_attr_calls() == attr_before + 4, "參數不對的呼叫不應到達驅動");
    CHECK(kuFuncGetAttribute(&v, (CUfunction_attribute)99, f_inc) == KUDA_ERROR_INVALID_VALUE, "不認得的屬性：驅動的 INVALID_VALUE 應原樣轉交");
    CHECK(kuFuncGetAttribute(&v, KU_FUNC_ATTRIBUTE_NUM_REGS, f_bad) == KUDA_ERROR_INVALID_HANDLE, "不認得的核心把手：驅動的 INVALID_HANDLE 應原樣轉交");
    CHECK(v == -7, "失敗時不應改動 *pi");

    /* kuOccupancyMaxActiveBlocksPerMultiprocessor (mock model: 1536 threads,
     * 65536 registers and 32 blocks per SM, 1024 threads per block). */
    occ_before = mock_occupancy_calls();
    n = -1;
    CHECK_OK(kuOccupancyMaxActiveBlocksPerMultiprocessor(&n, f_inc, 19 * 32, 0), "occupancy inc_u32 608 執行緒");
    CHECK(n == 2, "608 執行緒（19 個 warp）：受 warp 數限制，每個 SM 2 個區塊");
    n = -1;
    CHECK_OK(kuOccupancyMaxActiveBlocksPerMultiprocessor(&n, f_add, 1024, 0), "occupancy add_u32 1024 執行緒");
    CHECK(n == 1, "1024 執行緒：每個 SM 1 個區塊");
    n = -1;
    CHECK_OK(kuOccupancyMaxActiveBlocksPerMultiprocessor(&n, f_inc, 1056, 0), "occupancy 1056 執行緒");
    CHECK(n == 0, "超過每個區塊 1024 執行緒的上限：成功並回報 0 個區塊");
    n = -1;
    CHECK_OK(kuOccupancyMaxActiveBlocksPerMultiprocessor(&n, f_inc, 256, 50 * 1024), "occupancy 帶動態共用記憶體");
    CHECK(n == 2, "256 執行緒加 50 KB 動態共用記憶體：受共用記憶體限制，每個 SM 2 個區塊（大小原樣轉交）");
    CHECK(mock_occupancy_calls() == occ_before + 4, "四次查詢都應到達驅動");
    /* The engine's gqa3 loop: from 19 warps down to the first size with a
     * resident block. */
    for (cap = 19; cap > 0; cap--) {
        n = 0;
        if (kuOccupancyMaxActiveBlocksPerMultiprocessor(&n, f_inc, cap * 32, 0) != KUDA_SUCCESS || n > 0)
            break;
    }
    CHECK(cap == 19 && n > 0, "引擎的 gqa3 迴圈：19 個 warp 就有可放的區塊");
    occ_before = mock_occupancy_calls();
    n = -7;
    CHECK(kuOccupancyMaxActiveBlocksPerMultiprocessor(NULL, f_inc, 256, 0) == KUDA_ERROR_INVALID_VALUE, "NULL 輸出參數應回 INVALID_VALUE");
    CHECK(kuOccupancyMaxActiveBlocksPerMultiprocessor(&n, f_inc, 0, 0) == KUDA_ERROR_INVALID_VALUE, "區塊大小 0 應回 INVALID_VALUE");
    CHECK(kuOccupancyMaxActiveBlocksPerMultiprocessor(&n, f_inc, -32, 0) == KUDA_ERROR_INVALID_VALUE, "負的區塊大小應回 INVALID_VALUE");
    CHECK(kuOccupancyMaxActiveBlocksPerMultiprocessor(&n, NULL, 256, 0) == KUDA_ERROR_INVALID_HANDLE, "NULL 核心應回 INVALID_HANDLE");
    CHECK(mock_occupancy_calls() == occ_before, "參數不對的呼叫不應到達驅動");
    CHECK(kuOccupancyMaxActiveBlocksPerMultiprocessor(&n, f_bad, 256, 0) == KUDA_ERROR_INVALID_HANDLE, "不認得的核心把手：驅動的 INVALID_HANDLE 應原樣轉交");
    CHECK(n == -7, "失敗時不應改動 *numBlocks");

    /* Another thread whose first call is a query: it binds by itself. */
    memset(&q, 0, sizeof(q));
    q.f = f_inc;
    CHECK(pthread_create(&t, NULL, worker_query, &q) == 0, "建立執行緒");
    pthread_join(t, NULL);
    CHECK(q.attr_r == KUDA_SUCCESS && q.regs == MOCK_REGS_INC_U32, "新執行緒的第一個呼叫是 kuFuncGetAttribute：應成功");
    CHECK(q.occ_r == KUDA_SUCCESS && q.blocks == 2, "新執行緒的 occupancy 查詢應成功");
    CHECK(q.binds == 1, "新執行緒應自動綁定 context（剛好一次）");
    CHECK(mock_no_context_errors() == 0, "驅動不應收到沒有 context 的呼叫");

    CHECK_OK(kuMemFree(buf), "kuMemFree");
    CHECK_OK(kuModuleUnload(mod), "kuModuleUnload");
    CHECK_OK(kuStreamDestroy(stream), "kuStreamDestroy");
    CHECK_OK(kuCtxDestroy(ctx), "kuCtxDestroy");
    /* After destroy: refused by the shim again. */
    sync_before = mock_ctx_synchronize_calls();
    CHECK(kuCtxSynchronize() == KUDA_ERROR_INVALID_CONTEXT, "銷毀後 kuCtxSynchronize 應回 INVALID_CONTEXT");
    CHECK(kuFuncGetAttribute(&v, KU_FUNC_ATTRIBUTE_NUM_REGS, f_inc) == KUDA_ERROR_INVALID_CONTEXT, "銷毀後 kuFuncGetAttribute 應回 INVALID_CONTEXT");
    CHECK(mock_ctx_synchronize_calls() == sync_before && mock_no_context_errors() == 0, "銷毀後的呼叫不應到達驅動");
}

/*
 * A sticky "unspecified launch failure" (CUDA_ERROR_LAUNCH_FAILED, 719) of
 * the driver must not reach the caller as KUDA_ERROR_LAUNCH_FAILED: the
 * engine's CHECK() treats that code as advisory and would keep running on a
 * dead context.  The shim returns KUDA_ERROR_UNKNOWN instead and
 * kuGetErrorString names the original code.
 */
static void test_sticky_launch_failure(void)
{
    CUdevice dev = 0;
    CUcontext ctx = NULL;
    CUmodule mod = NULL;
    CUfunction f_inc = NULL;
    CUdeviceptr buf = 0, buf2 = 0;
    uint32_t zero = 0, back = 0x5a5a5a5au;
    void *params[1];
    const char *str = NULL;
    CUresult r;

    printf("[7] 驅動回報 CUDA_ERROR_LAUNCH_FAILED（719，context 失效）時，不可以原樣交給引擎\n");
    mock_reset();
    CHECK_OK(kuInit(0), "kuInit");
    CHECK_OK(kuDeviceGet(&dev, 0), "kuDeviceGet");
    CHECK_OK(kuCtxCreate(&ctx, 0, dev), "kuCtxCreate");
    CHECK_OK(kuModuleLoad(&mod, module_path), "kuModuleLoad");
    CHECK_OK(kuModuleGetFunction(&f_inc, mod, "inc_u32"), "取得 inc_u32");
    CHECK_OK(kuMemAlloc(&buf, sizeof(zero)), "kuMemAlloc");
    CHECK_OK(kuMemcpyHtoD(buf, &zero, sizeof(zero)), "kuMemcpyHtoD");
    /* Before the fault: 999 keeps the driver's own text. */
    CHECK_OK(kuGetErrorString(KUDA_ERROR_UNKNOWN, &str), "kuGetErrorString(UNKNOWN)");
    CHECK(str != NULL && strstr(str, "719") == NULL, "沒有發生 719 時，UNKNOWN 應是驅動自己的文字");

    mock_make_sticky_719();
    params[0] = &buf;
    r = kuLaunchKernel(f_inc, 1, 1, 1, 1, 1, 1, 0, NULL, params, NULL);
    CHECK(r != KUDA_SUCCESS && r != KUDA_ERROR_LAUNCH_FAILED, "719 之後的發射：不可以成功，也不可以回 KUDA_ERROR_LAUNCH_FAILED");
    CHECK(r == KUDA_ERROR_UNKNOWN, "719 之後的發射應回 KUDA_ERROR_UNKNOWN");
    r = kuMemcpyDtoH(&back, buf, sizeof(back));
    CHECK(r == KUDA_ERROR_UNKNOWN, "719 之後的讀回應回 KUDA_ERROR_UNKNOWN");
    CHECK(back == 0x5a5a5a5au, "失敗的讀回不應改動主機緩衝區");
    CHECK(kuCtxSynchronize() == KUDA_ERROR_UNKNOWN, "719 之後的 kuCtxSynchronize 應回 KUDA_ERROR_UNKNOWN");
    CHECK(kuMemAlloc(&buf2, 16) == KUDA_ERROR_UNKNOWN, "719 之後的配置應回 KUDA_ERROR_UNKNOWN");
    str = NULL;
    CHECK_OK(kuGetErrorString(KUDA_ERROR_UNKNOWN, &str), "kuGetErrorString(UNKNOWN)");
    CHECK(str != NULL && strstr(str, "CUDA_ERROR_LAUNCH_FAILED 719") != NULL, "錯誤字串應說出驅動原本的 719");
    str = NULL;
    CHECK_OK(kuGetErrorString(KUDA_ERROR_LAUNCH_FAILED, &str), "kuGetErrorString(LAUNCH_FAILED)");
    CHECK(str != NULL && strcmp(str, "unspecified launch failure") == 0, "719 本身的文字仍交給驅動");

    /* Teardown still releases the context; a new one starts clean. */
    (void)kuMemFree(buf);
    (void)kuModuleUnload(mod);
    CHECK_OK(kuCtxDestroy(ctx), "kuCtxDestroy");
    CHECK(mock_primary_refcount() == 0, "銷毀後 primary context 引用應歸零");
    CHECK_OK(kuCtxCreate(&ctx, 0, dev), "重新 kuCtxCreate");
    CHECK_OK(kuMemAlloc(&buf2, 16), "新 context 的配置應成功");
    CHECK_OK(kuGetErrorString(KUDA_ERROR_UNKNOWN, &str), "kuGetErrorString(UNKNOWN)");
    CHECK(str != NULL && strstr(str, "719") == NULL, "新 context 的 UNKNOWN 不應再沿用 719 的文字");
    CHECK_OK(kuMemFree(buf2), "kuMemFree");
    CHECK_OK(kuCtxDestroy(ctx), "kuCtxDestroy");
}

/*
 * [8] Programmatic dependent launch (KUDA_B1_PDL=1): only x_q4k_mv and
 * x_q6k_mv get the attribute, only once armed by a synchronizing call, a
 * weight writer (k3_prepack) or a module load disarms, a refusing driver
 * falls back to the plain launch, and without the switch nothing changes.
 */
static int launch1(CUfunction f, CUdeviceptr *buf)
{
    void *params[1];

    params[0] = buf;
    return kuLaunchKernel(f, 1, 1, 1, 1, 1, 1, 0, NULL, params, NULL) == KUDA_SUCCESS;
}

static void test_pdl_allow_list(void)
{
    CUdevice dev = 0;
    CUcontext ctx = NULL;
    CUmodule mod = NULL, mod2 = NULL;
    CUfunction f_q4 = NULL, f_q6 = NULL, f_attn = NULL, f_inc = NULL, f_pre = NULL;
    CUdeviceptr buf = 0;
    uint32_t zero = 0;
    int n = 0;

    printf("[8] KUDA_B1_PDL=1：只有 x_q4k_mv、x_q6k_mv 帶 programmatic 屬性，且只在同步點之後\n");
    mock_reset();
    unsetenv("MOCK_CUDA_PDL_REFUSE");
    setenv("KUDA_B1_PDL", "1", 1);
    CHECK_OK(kuInit(0), "kuInit");
    CHECK_OK(kuDeviceGet(&dev, 0), "kuDeviceGet");
    CHECK_OK(kuCtxCreate(&ctx, 0, dev), "kuCtxCreate");
    CHECK_OK(kuModuleLoad(&mod, module_path), "kuModuleLoad");
    CHECK_OK(kuModuleGetFunction(&f_q4, mod, "x_q4k_mv"), "取得 x_q4k_mv");
    CHECK_OK(kuModuleGetFunction(&f_q6, mod, "x_q6k_mv"), "取得 x_q6k_mv");
    CHECK_OK(kuModuleGetFunction(&f_attn, mod, "x_attn_split"), "取得 x_attn_split");
    CHECK_OK(kuModuleGetFunction(&f_inc, mod, "inc_u32"), "取得 inc_u32");
    CHECK_OK(kuModuleGetFunction(&f_pre, mod, "k3_prepack"), "取得 k3_prepack");
    CHECK_OK(kuMemAlloc(&buf, sizeof(zero)), "kuMemAlloc");
    CHECK_OK(kuMemcpyHtoD(buf, &zero, sizeof(zero)), "kuMemcpyHtoD");

    n += launch1(f_q4, &buf);
    CHECK(mock_launches_pdl() == 0, "還沒有同步點（載入中）：x_q4k_mv 不應帶屬性");
    CHECK(read_u32(buf) == (uint32_t)n, "讀回應等於發射次數");

    n += launch1(f_q4, &buf);
    CHECK(mock_launches_pdl() == 1 && mock_last_launch_pdl() == 1, "讀回之後：x_q4k_mv 應帶屬性");
    n += launch1(f_q6, &buf);
    CHECK(mock_launches_pdl() == 2 && mock_last_launch_pdl() == 1, "x_q6k_mv 應帶屬性");
    n += launch1(f_attn, &buf);
    CHECK(mock_launches_pdl() == 2 && mock_last_launch_pdl() == 0, "x_attn_split 不可以帶屬性");
    n += launch1(f_inc, &buf);
    CHECK(mock_launches_pdl() == 2 && mock_last_launch_pdl() == 0, "穩定版核心不可以帶屬性");
    n += launch1(f_q4, &buf);
    CHECK(mock_launches_pdl() == 3, "穩定版核心之後的 x_q4k_mv 仍帶屬性");

    n += launch1(f_pre, &buf);
    CHECK(mock_last_launch_pdl() == 0, "k3_prepack（寫權重）不可以帶屬性");
    n += launch1(f_q4, &buf);
    CHECK(mock_launches_pdl() == 3, "k3_prepack 之後、下一個同步點之前：x_q4k_mv 不應帶屬性");
    CHECK_OK(kuCtxSynchronize(), "kuCtxSynchronize");
    n += launch1(f_q6, &buf);
    CHECK(mock_launches_pdl() == 4, "kuCtxSynchronize 之後重新啟用");

    CHECK_OK(kuModuleLoad(&mod2, module_path), "第二次 kuModuleLoad");
    n += launch1(f_q4, &buf);
    CHECK(mock_launches_pdl() == 4, "kuModuleLoad 之後、下一個同步點之前：不應帶屬性");
    CHECK(read_u32(buf) == (uint32_t)n, "讀回應等於發射次數");
    n += launch1(f_q4, &buf);
    CHECK(mock_launches_pdl() == 5, "讀回之後重新啟用");

    setenv("MOCK_CUDA_PDL_REFUSE", "1", 1);
    n += launch1(f_q4, &buf);
    CHECK(mock_launches_pdl() == 5 && mock_last_launch_pdl() == 0, "驅動拒絕屬性時：改用一般發射，而且要成功");
    unsetenv("MOCK_CUDA_PDL_REFUSE");
    CHECK_OK(kuStreamSynchronize(NULL), "kuStreamSynchronize");
    n += launch1(f_q4, &buf);
    CHECK(mock_launches_pdl() == 5, "被拒絕過之後，同一個 context 不再嘗試");
    CHECK(read_u32(buf) == (uint32_t)n, "所有發射都執行了（讀回等於發射次數）");
    CHECK(mock_launches_other() == 0, "所有發射都在預設 stream");

    (void)kuModuleUnload(mod2);
    n += launch1(f_q4, &buf);
    CHECK(read_u32(buf) == (uint32_t)n && mock_launches_pdl() == 5, "kuModuleUnload 清掉把手表之後不帶屬性");
    CHECK_OK(kuMemFree(buf), "kuMemFree");
    (void)kuModuleUnload(mod);
    CHECK_OK(kuCtxDestroy(ctx), "kuCtxDestroy");

    /* Without the switch: the same lookups and launches never use it. */
    unsetenv("KUDA_B1_PDL");
    mock_reset();
    n = 0;
    CHECK_OK(kuInit(0), "kuInit");
    CHECK_OK(kuCtxCreate(&ctx, 0, dev), "kuCtxCreate");
    CHECK_OK(kuModuleLoad(&mod, module_path), "kuModuleLoad");
    CHECK_OK(kuModuleGetFunction(&f_q4, mod, "x_q4k_mv"), "取得 x_q4k_mv");
    CHECK_OK(kuModuleGetFunction(&f_q6, mod, "x_q6k_mv"), "取得 x_q6k_mv");
    CHECK_OK(kuMemAlloc(&buf, sizeof(zero)), "kuMemAlloc");
    CHECK_OK(kuMemcpyHtoD(buf, &zero, sizeof(zero)), "kuMemcpyHtoD");
    CHECK(read_u32(buf) == 0, "讀回 0");
    n += launch1(f_q4, &buf);
    n += launch1(f_q6, &buf);
    CHECK(read_u32(buf) == (uint32_t)n, "讀回應等於發射次數");
    CHECK(mock_launches_pdl() == 0, "沒有設定 KUDA_B1_PDL：從不帶屬性");
    CHECK_OK(kuMemFree(buf), "kuMemFree");
    (void)kuModuleUnload(mod);
    CHECK_OK(kuCtxDestroy(ctx), "kuCtxDestroy");
}

/* stderr of the shim goes to a temporary file while a test watches it */
static FILE *err_file;
static int err_saved = -1;

static void err_capture(void)
{
    fflush(stderr);
    err_file = tmpfile();
    if (!err_file)
        return;
    err_saved = dup(2);
    dup2(fileno(err_file), 2);
}

/* restores stderr; returns how many lines of the capture contain `what`
 * (and copies the capture to stdout so the log shows it) */
static int err_release(const char *what, const char *what2, int *n2)
{
    char line[512];
    int n = 0;

    *n2 = 0;
    fflush(stderr);
    if (err_saved >= 0) {
        dup2(err_saved, 2);
        close(err_saved);
        err_saved = -1;
    }
    if (!err_file)
        return -1;
    rewind(err_file);
    while (fgets(line, sizeof(line), err_file)) {
        printf("    （stderr）%s", line);
        if (strstr(line, what))
            n++;
        if (strstr(line, what2))
            (*n2)++;
    }
    fclose(err_file);
    err_file = NULL;
    return n;
}

static void test_pdl_lifecycle(void)
{
    CUdevice dev = 0;
    CUcontext ctx = NULL;
    CUmodule mod = NULL, mod2 = NULL;
    CUfunction f_q4 = NULL, f_old = NULL;
    CUdeviceptr buf = 0;
    uint32_t zero = 0;
    int n = 0, used, refused;

    printf("[9] KUDA_B1_PDL：把手表在 kuModuleUnload、kuCtxDestroy 清掉；拒絕與一般錯誤分開；stderr 各說一次\n");
    mock_reset();
    unsetenv("MOCK_CUDA_PDL_REFUSE");
    setenv("KUDA_B1_PDL", "1", 1);
    err_capture();
    CHECK_OK(kuInit(0), "kuInit");
    CHECK_OK(kuDeviceGet(&dev, 0), "kuDeviceGet");
    CHECK_OK(kuCtxCreate(&ctx, 0, dev), "kuCtxCreate");
    CHECK_OK(kuModuleLoad(&mod, module_path), "kuModuleLoad");
    CHECK_OK(kuModuleLoad(&mod2, module_path), "第二個 kuModuleLoad");
    CHECK_OK(kuModuleGetFunction(&f_q4, mod, "x_q4k_mv"), "取得 x_q4k_mv");
    CHECK_OK(kuMemAlloc(&buf, sizeof(zero)), "kuMemAlloc");
    CHECK_OK(kuMemcpyHtoD(buf, &zero, sizeof(zero)), "kuMemcpyHtoD");
    CHECK(read_u32(buf) == 0, "讀回 0（同步點）");
    n += launch1(f_q4, &buf);
    n += launch1(f_q4, &buf);
    CHECK(mock_launches_pdl() == 2, "同步點之後：x_q4k_mv 帶屬性");

    /* (a) Unloading the module clears the tables, even with the switch on and
     * no refusal: after the next sync the old handle launches plainly. */
    CHECK_OK(kuModuleUnload(mod), "kuModuleUnload（第一個模組）");
    CHECK(read_u32(buf) == (uint32_t)n, "讀回應等於發射次數（同步點）");
    n += launch1(f_q4, &buf);
    CHECK(mock_launches_pdl() == 2 && mock_last_launch_pdl() == 0,
          "kuModuleUnload 之後，舊把手在同步點之後也不帶屬性");
    CHECK_OK(kuModuleGetFunction(&f_q4, mod2, "x_q4k_mv"), "從第二個模組重新取得 x_q4k_mv");
    CHECK(read_u32(buf) == (uint32_t)n, "讀回應等於發射次數（同步點）");
    n += launch1(f_q4, &buf);
    CHECK(mock_launches_pdl() == 3, "重新取得之後再帶屬性");

    /* (b) A failure that is not the attribute's (the plain retry fails too)
     * is returned and does not turn the feature off. */
    mock_make_sticky_719();
    CHECK(!launch1(f_q4, &buf), "context 失效時，帶屬性的發射回報錯誤");
    mock_clear_sticky();
    n += launch1(f_q4, &buf);
    CHECK(mock_launches_pdl() == 4, "一般錯誤之後仍帶屬性（不當成驅動拒絕）");
    CHECK(read_u32(buf) == (uint32_t)n, "讀回應等於發射次數");

    /* (c) kuCtxDestroy clears the tables: in the next context a handle looked
     * up in the old one launches plainly.  The module stays loaded here, so
     * only kuCtxDestroy can clear them (kuModuleUnload would as well). */
    f_old = f_q4;
    CHECK_OK(kuMemFree(buf), "kuMemFree");
    CHECK_OK(kuCtxDestroy(ctx), "kuCtxDestroy");
    n = 0;
    CHECK_OK(kuCtxCreate(&ctx, 0, dev), "第二個 kuCtxCreate");
    CHECK_OK(kuModuleLoad(&mod, module_path), "kuModuleLoad");
    CHECK_OK(kuMemAlloc(&buf, sizeof(zero)), "kuMemAlloc");
    CHECK_OK(kuMemcpyHtoD(buf, &zero, sizeof(zero)), "kuMemcpyHtoD");
    CHECK(read_u32(buf) == 0, "讀回 0（同步點）");
    n += launch1(f_old, &buf);
    CHECK(mock_launches_pdl() == 4 && mock_last_launch_pdl() == 0,
          "kuCtxDestroy 之後，舊 context 的把手不帶屬性");
    CHECK_OK(kuModuleGetFunction(&f_q4, mod, "x_q4k_mv"), "新 context 取得 x_q4k_mv");
    CHECK(read_u32(buf) == (uint32_t)n, "讀回應等於發射次數（同步點）");
    n += launch1(f_q4, &buf);
    CHECK(mock_launches_pdl() == 5, "新 context 重新取得之後帶屬性");

    /* (d) A refusal with a code other than 801: the launch still succeeds
     * (plain), the feature stays off in this context ... */
    setenv("MOCK_CUDA_PDL_REFUSE", "2", 1);
    n += launch1(f_q4, &buf);
    CHECK(mock_launches_pdl() == 5 && mock_last_launch_pdl() == 0,
          "驅動以 CUDA_ERROR_INVALID_VALUE 拒絕屬性時：改用一般發射，而且要成功");
    unsetenv("MOCK_CUDA_PDL_REFUSE");
    CHECK(read_u32(buf) == (uint32_t)n, "讀回應等於發射次數（同步點）");
    n += launch1(f_q4, &buf);
    CHECK(mock_launches_pdl() == 5, "被拒絕過之後，同一個 context 不再嘗試");
    CHECK(read_u32(buf) == (uint32_t)n, "讀回應等於發射次數");

    /* ... and a new context asks the driver again. */
    CHECK_OK(kuMemFree(buf), "kuMemFree");
    CHECK_OK(kuModuleUnload(mod), "kuModuleUnload");
    CHECK_OK(kuCtxDestroy(ctx), "kuCtxDestroy");
    n = 0;
    CHECK_OK(kuCtxCreate(&ctx, 0, dev), "第三個 kuCtxCreate");
    CHECK_OK(kuModuleLoad(&mod, module_path), "kuModuleLoad");
    CHECK_OK(kuModuleGetFunction(&f_q4, mod, "x_q4k_mv"), "取得 x_q4k_mv");
    CHECK_OK(kuMemAlloc(&buf, sizeof(zero)), "kuMemAlloc");
    CHECK_OK(kuMemcpyHtoD(buf, &zero, sizeof(zero)), "kuMemcpyHtoD");
    CHECK(read_u32(buf) == 0, "讀回 0（同步點）");
    n += launch1(f_q4, &buf);
    CHECK(mock_launches_pdl() == 6, "拒絕之後 kuCtxDestroy，新 context 再試屬性");

    /* (e) KUDA_B1_PDL=0 is off: only the value 1 turns it on. */
    setenv("KUDA_B1_PDL", "0", 1);
    CHECK_OK(kuModuleUnload(mod), "kuModuleUnload");
    CHECK_OK(kuModuleLoad(&mod, module_path), "kuModuleLoad");
    CHECK_OK(kuModuleGetFunction(&f_q4, mod, "x_q4k_mv"), "KUDA_B1_PDL=0 時取得 x_q4k_mv");
    CHECK(read_u32(buf) == (uint32_t)n, "讀回應等於發射次數（同步點）");
    n += launch1(f_q4, &buf);
    CHECK(mock_launches_pdl() == 6 && mock_last_launch_pdl() == 0, "KUDA_B1_PDL=0：不帶屬性");
    CHECK(read_u32(buf) == (uint32_t)n, "讀回應等於發射次數");
    CHECK(mock_launches_other() == 0, "所有發射都在預設 stream");
    CHECK_OK(kuMemFree(buf), "kuMemFree");
    (void)kuModuleUnload(mod);
    CHECK_OK(kuCtxDestroy(ctx), "kuCtxDestroy");
    unsetenv("KUDA_B1_PDL");

    used = err_release("驅動接受 programmatic 屬性", "驅動不接受 programmatic 屬性（錯誤碼 1）", &refused);
    CHECK(used == 3, "stderr：每個實際用到屬性的 context 各印一次「驅動接受」（共 3 次）");
    CHECK(refused == 1, "stderr：拒絕只印一次「驅動不接受」，並寫出驅動的錯誤碼 1");
}

int main(int argc, char **argv)
{
    if (argc < 2) {
        printf("用法：%s <一個存在的檔案路徑>\n", argv[0]);
        return 2;
    }
    module_path = argv[1];
    /* The strict checks below must not depend on the caller's environment. */
    unsetenv("MOCK_CUDA_ANY_KERNEL");

    test_device_and_errors_without_context();
    test_single_thread_flow();
    test_cross_thread_binding();
    test_recreate_context();
    test_strict_vs_permissive();
    test_sync_attr_occupancy();
    test_sticky_launch_failure();
    test_pdl_allow_list();
    test_pdl_lifecycle();

    printf("共 %d 項檢查，失敗 %d 項\n", checks, failures);
    return failures ? 1 : 0;
}
