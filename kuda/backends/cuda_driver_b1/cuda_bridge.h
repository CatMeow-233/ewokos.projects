/*
 * cuda_bridge.h - kuda_cuda.c 與 cuda_bridge.c 之間的私有介面。
 *
 * 為什麼要有這一層：
 *   kuda.h 沿用 NVIDIA 的型別名稱（CUdevice、CUcontext、CUresult……），
 *   所以同一個 .c 檔不能同時 #include <kuda.h> 和真正的 <cuda.h>，
 *   兩邊的 typedef 與 enum 會互相衝突。
 *   解法是拆成兩個編譯單元：
 *     kuda_cuda.c   只引入 kuda.h，對外提供 ku* 函式；
 *     cuda_bridge.c 只引入 <cuda.h>，實際呼叫 cu* 函式；
 *   兩者之間只用這份標頭溝通，而這份標頭只用 C 的基本型別，
 *   不引入任何一邊的標頭。這樣兩邊各自都對自己的標頭做完整的型別檢查。
 *
 * 約定：
 *   - 每個函式回傳 int，就是 CUDA 的 CUresult 數值（0 代表成功）。
 *     kuda.h 的錯誤碼數值與 NVIDIA 相同，所以可以原樣轉交。
 *   - context、module、function 都用 void * 傳遞（不透明把手）。
 *   - 裝置位址用 kb_u64（CUdeviceptr 在兩邊都是 64 位元無號整數）。
 *   - 沒有 stream 參數：所有發射與複製一律走 CUDA 的預設 stream，理由見 kuda_cuda.c。
 */
#ifndef KUDA_CUDA_BRIDGE_H
#define KUDA_CUDA_BRIDGE_H

#include <stddef.h>

typedef unsigned long long kb_u64;

/*
 * 編譯期檢查用的工具：條件不成立時陣列長度是 -1，編譯失敗。
 * 兩邊各自檢查：kuda_cuda.c 拿 kuda.h 的列舉值和下面的 KB_* 比，
 * cuda_bridge.c 拿 <cuda.h> 的列舉值和 KB_* 比。兩邊都過，就代表
 * kuda.h 與編譯時用的 <cuda.h> 對這些屬性給的編號相同，可以原樣轉交。
 */
#define KB_STATIC_ASSERT(name, cond) typedef char kb_assert_##name[(cond) ? 1 : -1]

/* 核心函式屬性（CUfunction_attribute）：kuda.h 宣告的全部九個，NVIDIA 的編號。 */
#define KB_FUNC_ATTR_MAX_THREADS_PER_BLOCK            0
#define KB_FUNC_ATTR_SHARED_SIZE_BYTES                1
#define KB_FUNC_ATTR_CONST_SIZE_BYTES                 2
#define KB_FUNC_ATTR_LOCAL_SIZE_BYTES                 3
#define KB_FUNC_ATTR_NUM_REGS                         4
#define KB_FUNC_ATTR_PTX_VERSION                      5
#define KB_FUNC_ATTR_BINARY_VERSION                   6
#define KB_FUNC_ATTR_MAX_DYNAMIC_SHARED_SIZE_BYTES    8
#define KB_FUNC_ATTR_PREFERRED_SHARED_MEMORY_CARVEOUT 9

/* 裝置屬性（CUdevice_attribute）：llm 引擎查詢的兩個，加上自檢用到的三個。 */
#define KB_DEV_ATTR_MAX_THREADS_PER_BLOCK    1
#define KB_DEV_ATTR_WARP_SIZE                10
#define KB_DEV_ATTR_MULTIPROCESSOR_COUNT     16
#define KB_DEV_ATTR_COMPUTE_CAPABILITY_MAJOR 75
#define KB_DEV_ATTR_COMPUTE_CAPABILITY_MINOR 76

/* ---- 初始化與裝置（不需要 context） ---- */
int kb_init(unsigned int flags);
int kb_device_count(int *count);
int kb_device_get(int *dev, int ordinal);
int kb_device_name(char *name, int len, int dev);
int kb_device_attr(int *value, int attrib, int dev);

/* ---- context：使用裝置的 primary context ---- */
int kb_ctx_retain(void **pctx, unsigned int flags, int dev);  /* 取得（引用計數加一） */
int kb_ctx_release(int dev);                                  /* 釋放（引用計數減一） */
int kb_ctx_set_current(void *ctx);                            /* 綁到呼叫的執行緒；NULL 表示解除 */
int kb_ctx_synchronize(void);                                 /* 等目前 context 裡所有工作做完 */

/* ---- 模組與核心函式 ---- */
int kb_module_load(void **pmod, const char *fname);
int kb_module_unload(void *mod);
int kb_module_get_function(void **pfn, void *mod, const char *name);

/* ---- 核心函式的屬性與佔用率（需要 context） ---- */
int kb_func_attr(int *value, int attrib, void *fn);           /* cuFuncGetAttribute */
int kb_occupancy_max_blocks(int *blocks, void *fn,            /* cuOccupancyMaxActiveBlocksPerMultiprocessor */
                            int block_size, size_t dyn_smem_bytes);

/* ---- 裝置記憶體（全部是同步呼叫，走預設 stream） ---- */
int kb_mem_alloc(kb_u64 *dptr, size_t bytes);
int kb_mem_free(kb_u64 dptr);
int kb_memset_d32(kb_u64 dst, unsigned int value, size_t count);
int kb_memcpy_h2d(kb_u64 dst, const void *src, size_t bytes);
int kb_memcpy_d2h(void *dst, kb_u64 src, size_t bytes);
int kb_memcpy_d2d(kb_u64 dst, kb_u64 src, size_t bytes);

/* ---- 發射核心（固定走預設 stream） ---- */
int kb_launch(void *fn,
              unsigned int gx, unsigned int gy, unsigned int gz,
              unsigned int bx, unsigned int by, unsigned int bz,
              unsigned int shared_mem_bytes, void **params, void **extra);

/*
 * Same launch on the same default stream, through cuLaunchKernelEx with
 * CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION = 1 (programmatic
 * dependent launch).  Only for kernels that execute griddepcontrol.wait
 * before they read anything a previous kernel may have written; kuda_cuda.c
 * decides which (KUDA_B1_PDL).
 */
int kb_launch_pdl(void *fn,
                  unsigned int gx, unsigned int gy, unsigned int gz,
                  unsigned int bx, unsigned int by, unsigned int bz,
                  unsigned int shared_mem_bytes, void **params, void **extra);

/* ---- 錯誤字串 ---- */
int kb_error_string(int err, const char **pstr);

#endif /* KUDA_CUDA_BRIDGE_H */
