/*
 * cuda_bridge.c - 實際呼叫 NVIDIA 官方 CUDA Driver API 的那一半。
 *
 * 這個檔只引入 <cuda.h>，不引入 kuda.h（兩者型別名稱相同，不能並存，
 * 說明見 cuda_bridge.h）。每個 kb_* 函式都是一對一的薄包裝，
 * 不保存任何狀態；狀態與策略（跨執行緒綁定 context、單一 stream）
 * 都在 kuda_cuda.c。
 *
 * 版本注意事項：
 *   - 一律使用 <cuda.h> 提供的「不帶版本尾碼」的名稱（cuMemAlloc、cuMemcpyHtoD……）。
 *     這些名稱在真的標頭裡是巨集，會展開成當前工具鏈對應的 _v2 等符號。
 *     不要自己手寫 _v2：舊的不帶尾碼符號在 libcuda 裡是 32 位元長度的舊 ABI。
 *   - 不使用 cuCtxCreate。它的簽章在不同版本的 CUDA 之間變動過；
 *     改用裝置的 primary context（cuDevicePrimaryCtxRetain／Release），
 *     這組介面的簽章長期穩定，也是 NVIDIA 建議與其他函式庫共存時的做法。
 */
/*
 * 這個轉接層的順序語意建立在「所有工作都排在行程共用的預設 stream」上。
 * 定義 CUDA_API_PER_THREAD_DEFAULT_STREAM 會讓 NULL stream 變成每個執行緒各自一條，
 * 那樣跨執行緒時就不再是同一條佇列，所以直接擋掉。
 */
#ifdef CUDA_API_PER_THREAD_DEFAULT_STREAM
#error "cuda_bridge.c 不可以用 CUDA_API_PER_THREAD_DEFAULT_STREAM 編譯"
#endif

#include <cuda.h>
#include <string.h>

#include "cuda_bridge.h"

/* 編譯期檢查：CUdeviceptr 必須是 64 位元，才能和 kuda.h 的 CUdeviceptr 互轉。 */
typedef char kb_assert_deviceptr_is_64bit[(sizeof(CUdeviceptr) == sizeof(kb_u64)) ? 1 : -1];
/* 編譯期檢查：CUdevice 必須能放進 int（kuda.h 的 CUdevice 就是 int）。 */
typedef char kb_assert_device_fits_int[(sizeof(CUdevice) == sizeof(int)) ? 1 : -1];

/*
 * 編譯期檢查：屬性編號和 cuda_bridge.h 的 KB_* 相同（kuda_cuda.c 那邊拿 kuda.h 做同樣的檢查）。
 * 用真的 <cuda.h> 編譯時，這幾行就是「kuda.h 的編號等於這一版 CUDA 的編號」的證明。
 */
KB_STATIC_ASSERT(fa_max_threads, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK == KB_FUNC_ATTR_MAX_THREADS_PER_BLOCK);
KB_STATIC_ASSERT(fa_shared, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES == KB_FUNC_ATTR_SHARED_SIZE_BYTES);
KB_STATIC_ASSERT(fa_const, CU_FUNC_ATTRIBUTE_CONST_SIZE_BYTES == KB_FUNC_ATTR_CONST_SIZE_BYTES);
KB_STATIC_ASSERT(fa_local, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES == KB_FUNC_ATTR_LOCAL_SIZE_BYTES);
KB_STATIC_ASSERT(fa_num_regs, CU_FUNC_ATTRIBUTE_NUM_REGS == KB_FUNC_ATTR_NUM_REGS);
KB_STATIC_ASSERT(fa_ptx, CU_FUNC_ATTRIBUTE_PTX_VERSION == KB_FUNC_ATTR_PTX_VERSION);
KB_STATIC_ASSERT(fa_binary, CU_FUNC_ATTRIBUTE_BINARY_VERSION == KB_FUNC_ATTR_BINARY_VERSION);
KB_STATIC_ASSERT(fa_max_dyn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES == KB_FUNC_ATTR_MAX_DYNAMIC_SHARED_SIZE_BYTES);
KB_STATIC_ASSERT(fa_carveout, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT == KB_FUNC_ATTR_PREFERRED_SHARED_MEMORY_CARVEOUT);
KB_STATIC_ASSERT(da_max_threads, CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK == KB_DEV_ATTR_MAX_THREADS_PER_BLOCK);
KB_STATIC_ASSERT(da_warp, CU_DEVICE_ATTRIBUTE_WARP_SIZE == KB_DEV_ATTR_WARP_SIZE);
KB_STATIC_ASSERT(da_sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT == KB_DEV_ATTR_MULTIPROCESSOR_COUNT);
KB_STATIC_ASSERT(da_cc_major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR == KB_DEV_ATTR_COMPUTE_CAPABILITY_MAJOR);
KB_STATIC_ASSERT(da_cc_minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR == KB_DEV_ATTR_COMPUTE_CAPABILITY_MINOR);

/* ------------------------------------------------------------------ */
/* 初始化與裝置                                                         */
/* ------------------------------------------------------------------ */

int kb_init(unsigned int flags)
{
    return (int)cuInit(flags);
}

int kb_device_count(int *count)
{
    return (int)cuDeviceGetCount(count);
}

int kb_device_get(int *dev, int ordinal)
{
    CUdevice d = 0;
    CUresult r = cuDeviceGet(&d, ordinal);
    if (r == CUDA_SUCCESS && dev)
        *dev = (int)d;
    return (int)r;
}

int kb_device_name(char *name, int len, int dev)
{
    return (int)cuDeviceGetName(name, len, (CUdevice)dev);
}

int kb_device_attr(int *value, int attrib, int dev)
{
    /* kuda.h 的屬性編號與 NVIDIA 相同，數值原樣轉交。 */
    return (int)cuDeviceGetAttribute(value, (CUdevice_attribute)attrib, (CUdevice)dev);
}

/* ------------------------------------------------------------------ */
/* context（primary context）                                          */
/* ------------------------------------------------------------------ */

int kb_ctx_retain(void **pctx, unsigned int flags, int dev)
{
    CUcontext ctx = NULL;
    CUresult r;

    /*
     * 排程旗標（自旋、讓出、阻塞等待）只能在 primary context 還沒啟用時設定。
     * 已經啟用時這個呼叫會失敗，這裡刻意忽略它的結果：旗標只影響等待方式，不影響正確性。
     */
    if (flags != 0)
        (void)cuDevicePrimaryCtxSetFlags((CUdevice)dev, flags);

    r = cuDevicePrimaryCtxRetain(&ctx, (CUdevice)dev);
    if (r == CUDA_SUCCESS && pctx)
        *pctx = (void *)ctx;
    return (int)r;
}

int kb_ctx_release(int dev)
{
    return (int)cuDevicePrimaryCtxRelease((CUdevice)dev);
}

int kb_ctx_set_current(void *ctx)
{
    return (int)cuCtxSetCurrent((CUcontext)ctx);
}

int kb_ctx_synchronize(void)
{
    return (int)cuCtxSynchronize();
}

/* ------------------------------------------------------------------ */
/* 模組與核心函式                                                       */
/* ------------------------------------------------------------------ */

int kb_module_load(void **pmod, const char *fname)
{
    CUmodule mod = NULL;
    CUresult r = cuModuleLoad(&mod, fname);
    if (r == CUDA_SUCCESS && pmod)
        *pmod = (void *)mod;
    return (int)r;
}

int kb_module_unload(void *mod)
{
    return (int)cuModuleUnload((CUmodule)mod);
}

int kb_module_get_function(void **pfn, void *mod, const char *name)
{
    CUfunction fn = NULL;
    CUresult r = cuModuleGetFunction(&fn, (CUmodule)mod, name);
    if (r == CUDA_SUCCESS && pfn)
        *pfn = (void *)fn;
    return (int)r;
}

/* ------------------------------------------------------------------ */
/* 核心函式的屬性與佔用率                                               */
/* ------------------------------------------------------------------ */

int kb_func_attr(int *value, int attrib, void *fn)
{
    /* 屬性編號與 NVIDIA 相同（上面的編譯期檢查），原樣轉交。 */
    return (int)cuFuncGetAttribute(value, (CUfunction_attribute)attrib, (CUfunction)fn);
}

int kb_occupancy_max_blocks(int *blocks, void *fn, int block_size, size_t dyn_smem_bytes)
{
    return (int)cuOccupancyMaxActiveBlocksPerMultiprocessor(blocks, (CUfunction)fn,
                                                           block_size, dyn_smem_bytes);
}

/* ------------------------------------------------------------------ */
/* 裝置記憶體                                                           */
/* ------------------------------------------------------------------ */

int kb_mem_alloc(kb_u64 *dptr, size_t bytes)
{
    CUdeviceptr p = 0;
    CUresult r = cuMemAlloc(&p, bytes);
    if (r == CUDA_SUCCESS && dptr)
        *dptr = (kb_u64)p;
    return (int)r;
}

int kb_mem_free(kb_u64 dptr)
{
    return (int)cuMemFree((CUdeviceptr)dptr);
}

int kb_memset_d32(kb_u64 dst, unsigned int value, size_t count)
{
    return (int)cuMemsetD32((CUdeviceptr)dst, value, count);
}

int kb_memcpy_h2d(kb_u64 dst, const void *src, size_t bytes)
{
    return (int)cuMemcpyHtoD((CUdeviceptr)dst, src, bytes);
}

int kb_memcpy_d2h(void *dst, kb_u64 src, size_t bytes)
{
    return (int)cuMemcpyDtoH(dst, (CUdeviceptr)src, bytes);
}

int kb_memcpy_d2d(kb_u64 dst, kb_u64 src, size_t bytes)
{
    return (int)cuMemcpyDtoD((CUdeviceptr)dst, (CUdeviceptr)src, bytes);
}

/* ------------------------------------------------------------------ */
/* 發射核心                                                             */
/* ------------------------------------------------------------------ */

int kb_launch(void *fn,
              unsigned int gx, unsigned int gy, unsigned int gz,
              unsigned int bx, unsigned int by, unsigned int bz,
              unsigned int shared_mem_bytes, void **params, void **extra)
{
    /*
     * stream 固定傳 NULL，也就是 CUDA 的預設 stream。
     * 上面那些同步的 cuMemcpy／cuMemset 也都在預設 stream 上執行，
     * 所以「發射」與「複製」在同一條 stream 上依呼叫順序排隊：
     * 後面的複製一定等前面的發射做完。這正是 llm 引擎需要的語意。
     */
    return (int)cuLaunchKernel((CUfunction)fn, gx, gy, gz, bx, by, bz,
                               shared_mem_bytes, NULL /* 預設 stream */,
                               params, extra);
}

int kb_launch_pdl(void *fn,
                  unsigned int gx, unsigned int gy, unsigned int gz,
                  unsigned int bx, unsigned int by, unsigned int bz,
                  unsigned int shared_mem_bytes, void **params, void **extra)
{
    /*
     * Same stream as kb_launch (NULL, the legacy default stream).  The
     * attribute only relaxes the kernel-to-kernel dependency: the driver may
     * start this grid once the previous kernel in the stream has triggered
     * (griddepcontrol.launch_dependents, or its completion); this grid's
     * griddepcontrol.wait still waits for that kernel to complete and flush.
     * Copies and memsets keep their full ordering.  The header documents no
     * restriction for the legacy stream; the behaviour there is not verified
     * on an RTX 5090.
     */
    CUlaunchAttribute attr;
    CUlaunchConfig cfg;

    memset(&attr, 0, sizeof(attr));
    memset(&cfg, 0, sizeof(cfg));
    attr.id = CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION;
    attr.value.programmaticStreamSerializationAllowed = 1;
    cfg.gridDimX = gx;
    cfg.gridDimY = gy;
    cfg.gridDimZ = gz;
    cfg.blockDimX = bx;
    cfg.blockDimY = by;
    cfg.blockDimZ = bz;
    cfg.sharedMemBytes = shared_mem_bytes;
    cfg.hStream = NULL;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    return (int)cuLaunchKernelEx(&cfg, (CUfunction)fn, params, extra);
}

/* ------------------------------------------------------------------ */
/* 錯誤字串                                                             */
/* ------------------------------------------------------------------ */

int kb_error_string(int err, const char **pstr)
{
    return (int)cuGetErrorString((CUresult)err, pstr);
}
