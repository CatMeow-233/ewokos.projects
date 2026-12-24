/*
 * cuda.h（假的）- 只給本機自檢用的極簡 CUDA Driver API 標頭。
 *
 * 用途：在沒有 NVIDIA 驅動與工具鏈的機器上（例如 Mac），
 *       編譯 cuda_bridge.c 並連結 mock_cuda.c 這個假驅動，跑單元測試。
 * 絕對不要把這個目錄加進正式建置的標頭搜尋路徑：
 *       正式建置必須用 CUDA Toolkit 附的真 <cuda.h>。
 *
 * 內容只涵蓋 cuda_bridge.c 用到的型別與函式，簽章照 NVIDIA 公開文件的寫法。
 * 真標頭裡多數名稱是展開成 _v2 符號的巨集；這裡直接宣告成一般函式。
 * 所以「這份假標頭編得過」只能證明轉接層自己前後一致，
 * 不能證明和某一版真標頭完全相符，後者要在真機上編譯才算數。
 */
#ifndef MOCK_CUDA_H
#define MOCK_CUDA_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef int CUdevice;
typedef unsigned long long CUdeviceptr;
typedef struct CUctx_st *CUcontext;
typedef struct CUmod_st *CUmodule;
typedef struct CUfunc_st *CUfunction;
typedef struct CUstream_st *CUstream;

typedef enum cudaError_enum {
    CUDA_SUCCESS                       = 0,
    CUDA_ERROR_INVALID_VALUE           = 1,
    CUDA_ERROR_OUT_OF_MEMORY           = 2,
    CUDA_ERROR_NOT_INITIALIZED         = 3,
    CUDA_ERROR_NO_DEVICE               = 100,
    CUDA_ERROR_INVALID_DEVICE          = 101,
    CUDA_ERROR_INVALID_CONTEXT         = 201,
    CUDA_ERROR_FILE_NOT_FOUND          = 301,
    CUDA_ERROR_INVALID_HANDLE          = 400,
    CUDA_ERROR_NOT_FOUND               = 500,
    CUDA_ERROR_PRIMARY_CONTEXT_ACTIVE  = 708,
    CUDA_ERROR_CONTEXT_IS_DESTROYED    = 709,
    CUDA_ERROR_LAUNCH_FAILED           = 719,
    CUDA_ERROR_NOT_SUPPORTED           = 801,
    CUDA_ERROR_UNKNOWN                 = 999
} CUresult;

typedef enum CUdevice_attribute_enum {
    CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK    = 1,
    CU_DEVICE_ATTRIBUTE_WARP_SIZE                = 10,
    CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT     = 16,
    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75,
    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR = 76
} CUdevice_attribute;

/* Numbering as in NVIDIA's documentation of CUfunction_attribute. */
typedef enum CUfunction_attribute_enum {
    CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK            = 0,
    CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES                = 1,
    CU_FUNC_ATTRIBUTE_CONST_SIZE_BYTES                 = 2,
    CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES                 = 3,
    CU_FUNC_ATTRIBUTE_NUM_REGS                         = 4,
    CU_FUNC_ATTRIBUTE_PTX_VERSION                      = 5,
    CU_FUNC_ATTRIBUTE_BINARY_VERSION                   = 6,
    CU_FUNC_ATTRIBUTE_CACHE_MODE_CA                    = 7,
    CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES    = 8,
    CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT = 9
} CUfunction_attribute;

CUresult cuInit(unsigned int Flags);

CUresult cuDeviceGetCount(int *count);
CUresult cuDeviceGet(CUdevice *device, int ordinal);
CUresult cuDeviceGetName(char *name, int len, CUdevice dev);
CUresult cuDeviceGetAttribute(int *pi, CUdevice_attribute attrib, CUdevice dev);

CUresult cuDevicePrimaryCtxSetFlags(CUdevice dev, unsigned int flags);
CUresult cuDevicePrimaryCtxRetain(CUcontext *pctx, CUdevice dev);
CUresult cuDevicePrimaryCtxRelease(CUdevice dev);
CUresult cuCtxSetCurrent(CUcontext ctx);
CUresult cuCtxSynchronize(void);

CUresult cuModuleLoad(CUmodule *module, const char *fname);
CUresult cuModuleUnload(CUmodule hmod);
CUresult cuModuleGetFunction(CUfunction *hfunc, CUmodule hmod, const char *name);

CUresult cuFuncGetAttribute(int *pi, CUfunction_attribute attrib, CUfunction hfunc);
CUresult cuOccupancyMaxActiveBlocksPerMultiprocessor(int *numBlocks, CUfunction func,
                                                     int blockSize, size_t dynamicSMemSize);

CUresult cuMemAlloc(CUdeviceptr *dptr, size_t bytesize);
CUresult cuMemFree(CUdeviceptr dptr);
CUresult cuMemsetD32(CUdeviceptr dstDevice, unsigned int ui, size_t N);
CUresult cuMemcpyHtoD(CUdeviceptr dstDevice, const void *srcHost, size_t ByteCount);
CUresult cuMemcpyDtoH(void *dstHost, CUdeviceptr srcDevice, size_t ByteCount);
CUresult cuMemcpyDtoD(CUdeviceptr dstDevice, CUdeviceptr srcDevice, size_t ByteCount);

CUresult cuLaunchKernel(CUfunction f,
                        unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ,
                        unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
                        unsigned int sharedMemBytes, CUstream hStream,
                        void **kernelParams, void **extra);

/* Launch attributes: only the subset kb_launch_pdl uses, numbered and laid
 * out as in NVIDIA's documentation (the value union is 64 bytes there). */
typedef enum CUlaunchAttributeID_enum {
    CU_LAUNCH_ATTRIBUTE_IGNORE                              = 0,
    CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION   = 6
} CUlaunchAttributeID;

typedef union CUlaunchAttributeValue_union {
    char pad[64];
    int programmaticStreamSerializationAllowed;
} CUlaunchAttributeValue;

typedef struct CUlaunchAttribute_st {
    CUlaunchAttributeID id;
    char pad[8 - sizeof(CUlaunchAttributeID)];
    CUlaunchAttributeValue value;
} CUlaunchAttribute;

typedef struct CUlaunchConfig_st {
    unsigned int gridDimX, gridDimY, gridDimZ;
    unsigned int blockDimX, blockDimY, blockDimZ;
    unsigned int sharedMemBytes;
    CUstream hStream;
    CUlaunchAttribute *attrs;
    unsigned int numAttrs;
} CUlaunchConfig;

CUresult cuLaunchKernelEx(const CUlaunchConfig *config, CUfunction f,
                          void **kernelParams, void **extra);

CUresult cuGetErrorString(CUresult error, const char **pStr);

#ifdef __cplusplus
}
#endif

#endif /* MOCK_CUDA_H */
