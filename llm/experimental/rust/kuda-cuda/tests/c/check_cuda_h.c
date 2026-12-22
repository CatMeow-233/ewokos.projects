/* check_cuda_h.c - compile-time check of src/sys.rs against a real cuda.h.
 *
 * The Rust layer declares the CUDA Driver API by hand (it links nothing from
 * NVIDIA).  This file compiles only if the header it is given agrees with
 * those declarations: struct layouts, type sizes, constants and the versioned
 * symbol names that dlsym looks up.  Nothing is linked or executed.
 *
 *   cc -std=c11 -Wall -Werror -fsyntax-only -I<CUDA>/include tests/c/check_cuda_h.c
 *
 * The expected numbers are the layouts Rust's #[repr(C)] gives the structs in
 * src/sys.rs on a 64-bit target; `sys::tests::layout` pins the same numbers on
 * the Rust side, so the two checks together tie sys.rs to the header.
 */
#include <stddef.h>
#include <string.h>
#include <cuda.h>

#define SAME(expr, want) _Static_assert((expr) == (want), #expr " differs from src/sys.rs")

/* ---- type sizes ---- */
SAME(sizeof(CUresult), 4);
SAME(sizeof(CUdevice), 4);
SAME(sizeof(CUdeviceptr), 8);
SAME(sizeof(CUdevice_attribute), 4);
SAME(sizeof(CUfunction_attribute), 4);
SAME(sizeof(CUcontext), 8);
SAME(sizeof(CUmodule), 8);
SAME(sizeof(CUfunction), 8);
SAME(sizeof(CUstream), 8);
SAME(sizeof(CUevent), 8);
SAME(sizeof(CUgraph), 8);
SAME(sizeof(CUgraphNode), 8);
SAME(sizeof(CUgraphExec), 8);

/* ---- constants ---- */
SAME(CUDA_SUCCESS, 0);
SAME(CUDA_ERROR_INVALID_VALUE, 1);
SAME(CUDA_ERROR_NOT_INITIALIZED, 3);
SAME(CUDA_ERROR_NO_DEVICE, 100);
SAME(CUDA_ERROR_INVALID_CONTEXT, 201);
SAME(CUDA_ERROR_INVALID_HANDLE, 400);
SAME(CUDA_ERROR_NOT_SUPPORTED, 801);
SAME(CUDA_ERROR_UNKNOWN, 999);
SAME(CU_MEMORYTYPE_HOST, 1);
SAME(CU_MEMORYTYPE_DEVICE, 2);

/* kuda.h's attribute numbers reach the driver unchanged (src/api.rs). */
SAME(CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK, 1);
SAME(CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X, 2);
SAME(CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y, 3);
SAME(CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z, 4);
SAME(CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X, 5);
SAME(CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y, 6);
SAME(CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z, 7);
SAME(CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK, 8);
SAME(CU_DEVICE_ATTRIBUTE_TOTAL_CONSTANT_MEMORY, 9);
SAME(CU_DEVICE_ATTRIBUTE_WARP_SIZE, 10);
SAME(CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK, 12);
SAME(CU_DEVICE_ATTRIBUTE_CLOCK_RATE, 13);
SAME(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, 16);
SAME(CU_DEVICE_ATTRIBUTE_INTEGRATED, 18);
SAME(CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY, 19);
SAME(CU_DEVICE_ATTRIBUTE_CONCURRENT_KERNELS, 31);
SAME(CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE, 36);
SAME(CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH, 37);
SAME(CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR, 39);
SAME(CU_DEVICE_ATTRIBUTE_ASYNC_ENGINE_COUNT, 40);
SAME(CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING, 41);
SAME(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, 75);
SAME(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, 76);
SAME(CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR, 81);
SAME(CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR, 82);
SAME(CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH, 95);
SAME(CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, 97);
SAME(CU_DEVICE_ATTRIBUTE_MAX_BLOCKS_PER_MULTIPROCESSOR, 106);
SAME(CU_DEVICE_ATTRIBUTE_RESERVED_SHARED_MEMORY_PER_BLOCK, 111);
SAME(CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, 0);
SAME(CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, 1);
SAME(CU_FUNC_ATTRIBUTE_CONST_SIZE_BYTES, 2);
SAME(CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, 3);
SAME(CU_FUNC_ATTRIBUTE_NUM_REGS, 4);
SAME(CU_FUNC_ATTRIBUTE_PTX_VERSION, 5);
SAME(CU_FUNC_ATTRIBUTE_BINARY_VERSION, 6);
SAME(CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 8);
SAME(CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, 9);

/* ---- KernelNodeParams = CUDA_KERNEL_NODE_PARAMS_v2 ---- */
#define K(f, o) SAME(offsetof(CUDA_KERNEL_NODE_PARAMS_v2, f), o)
K(func, 0);
K(gridDimX, 8);
K(gridDimY, 12);
K(gridDimZ, 16);
K(blockDimX, 20);
K(blockDimY, 24);
K(blockDimZ, 28);
K(sharedMemBytes, 32);
K(kernelParams, 40);
K(extra, 48);
K(kern, 56);
K(ctx, 64);
SAME(sizeof(CUDA_KERNEL_NODE_PARAMS_v2), 72);
SAME(sizeof(CUDA_KERNEL_NODE_PARAMS), 72); /* the plain name must be v2 */

/* ---- Memcpy3d = CUDA_MEMCPY3D ---- */
#define M(f, o) SAME(offsetof(CUDA_MEMCPY3D, f), o)
M(srcXInBytes, 0);
M(srcY, 8);
M(srcZ, 16);
M(srcLOD, 24);
M(srcMemoryType, 32);
M(srcHost, 40);
M(srcDevice, 48);
M(srcArray, 56);
M(reserved0, 64);
M(srcPitch, 72);
M(srcHeight, 80);
M(dstXInBytes, 88);
M(dstY, 96);
M(dstZ, 104);
M(dstLOD, 112);
M(dstMemoryType, 120);
M(dstHost, 128);
M(dstDevice, 136);
M(dstArray, 144);
M(reserved1, 152);
M(dstPitch, 160);
M(dstHeight, 168);
M(WidthInBytes, 176);
M(Height, 184);
M(Depth, 192);
SAME(sizeof(CUDA_MEMCPY3D), 200);

/* ---- MemsetNodeParams = CUDA_MEMSET_NODE_PARAMS ---- */
#define S(f, o) SAME(offsetof(CUDA_MEMSET_NODE_PARAMS, f), o)
S(dst, 0);
S(pitch, 8);
S(value, 16);
S(elementSize, 20);
S(width, 24);
S(height, 32);
SAME(sizeof(CUDA_MEMSET_NODE_PARAMS), 40);

/* ---- signatures ----
 * Each pointer below has the type written in src/sys.rs, with the C type that
 * has the same ABI.  A changed parameter list is a compile error under
 * -Werror.  The declared name goes through the header's own macros, so it is
 * the versioned entry point that sys.rs resolves. */
#define FN(name, sig) static CUresult (CUDAAPI *const p_##name) sig __attribute__((unused)) = name
FN(cuInit, (unsigned int));
FN(cuDeviceGetCount, (int *));
FN(cuDeviceGet, (CUdevice *, int));
FN(cuDeviceGetName, (char *, int, CUdevice));
FN(cuDeviceGetAttribute, (int *, CUdevice_attribute, CUdevice));
FN(cuDevicePrimaryCtxSetFlags, (CUdevice, unsigned int));
FN(cuDevicePrimaryCtxRetain, (CUcontext *, CUdevice));
FN(cuDevicePrimaryCtxRelease, (CUdevice));
FN(cuCtxSetCurrent, (CUcontext));
FN(cuCtxSynchronize, (void));
FN(cuModuleLoad, (CUmodule *, const char *));
FN(cuModuleUnload, (CUmodule));
FN(cuModuleGetFunction, (CUfunction *, CUmodule, const char *));
FN(cuFuncGetAttribute, (int *, CUfunction_attribute, CUfunction));
FN(cuOccupancyMaxActiveBlocksPerMultiprocessor, (int *, CUfunction, int, size_t));
FN(cuMemAlloc, (CUdeviceptr *, size_t));
FN(cuMemFree, (CUdeviceptr));
FN(cuMemsetD32, (CUdeviceptr, unsigned int, size_t));
FN(cuMemcpyHtoD, (CUdeviceptr, const void *, size_t));
FN(cuMemcpyDtoH, (void *, CUdeviceptr, size_t));
FN(cuMemcpyDtoD, (CUdeviceptr, CUdeviceptr, size_t));
FN(cuLaunchKernel, (CUfunction, unsigned int, unsigned int, unsigned int, unsigned int,
                    unsigned int, unsigned int, unsigned int, CUstream, void **, void **));
FN(cuGetErrorString, (CUresult, const char **));
#if CUDA_VERSION >= 12040
FN(cuFuncGetParamInfo, (CUfunction, size_t, size_t *, size_t *));
#endif
FN(cuMemHostAlloc, (void **, size_t, unsigned int));
FN(cuMemFreeHost, (void *));
FN(cuMemcpyHtoDAsync, (CUdeviceptr, const void *, size_t, CUstream));
FN(cuEventCreate, (CUevent *, unsigned int));
FN(cuEventRecord, (CUevent, CUstream));
FN(cuEventSynchronize, (CUevent));
FN(cuEventDestroy, (CUevent));
FN(cuGraphCreate, (CUgraph *, unsigned int));
FN(cuGraphDestroy, (CUgraph));
FN(cuGraphAddKernelNode, (CUgraphNode *, CUgraph, const CUgraphNode *, size_t,
                          const CUDA_KERNEL_NODE_PARAMS_v2 *));
FN(cuGraphAddMemcpyNode, (CUgraphNode *, CUgraph, const CUgraphNode *, size_t,
                          const CUDA_MEMCPY3D *, CUcontext));
FN(cuGraphAddMemsetNode, (CUgraphNode *, CUgraph, const CUgraphNode *, size_t,
                          const CUDA_MEMSET_NODE_PARAMS *, CUcontext));
FN(cuGraphInstantiate, (CUgraphExec *, CUgraph, unsigned long long));
FN(cuGraphExecKernelNodeSetParams, (CUgraphExec, CUgraphNode, const CUDA_KERNEL_NODE_PARAMS_v2 *));
FN(cuGraphExecMemcpyNodeSetParams, (CUgraphExec, CUgraphNode, const CUDA_MEMCPY3D *, CUcontext));
FN(cuGraphExecMemsetNodeSetParams, (CUgraphExec, CUgraphNode, const CUDA_MEMSET_NODE_PARAMS *,
                                    CUcontext));
FN(cuGraphLaunch, (CUgraphExec, CUstream));
FN(cuGraphExecDestroy, (CUgraphExec));

/* ---- symbol names ----
 * sizeof of the expanded name is a constant expression; a header that maps a
 * name to a newer version changes its length or, for the ones listed, fails
 * the __builtin_strcmp fold (GCC and Clang fold it at compile time). */
#define STR_(x) #x
#define STR(x) STR_(x)
#define NAME(plain, want) \
    _Static_assert(__builtin_strcmp(STR(plain), want) == 0, #plain " is not " want " in this cuda.h")
NAME(cuDevicePrimaryCtxSetFlags, "cuDevicePrimaryCtxSetFlags_v2");
NAME(cuDevicePrimaryCtxRelease, "cuDevicePrimaryCtxRelease_v2");
NAME(cuCtxSynchronize, "cuCtxSynchronize");
NAME(cuModuleLoad, "cuModuleLoad");
NAME(cuMemAlloc, "cuMemAlloc_v2");
NAME(cuMemFree, "cuMemFree_v2");
NAME(cuMemsetD32, "cuMemsetD32_v2");
NAME(cuMemcpyHtoD, "cuMemcpyHtoD_v2");
NAME(cuMemcpyDtoH, "cuMemcpyDtoH_v2");
NAME(cuMemcpyDtoD, "cuMemcpyDtoD_v2");
NAME(cuMemcpyHtoDAsync, "cuMemcpyHtoDAsync_v2");
NAME(cuMemHostAlloc, "cuMemHostAlloc");
NAME(cuLaunchKernel, "cuLaunchKernel");
NAME(cuEventRecord, "cuEventRecord");
NAME(cuEventDestroy, "cuEventDestroy_v2");
NAME(cuGraphAddKernelNode, "cuGraphAddKernelNode_v2");
NAME(cuGraphExecKernelNodeSetParams, "cuGraphExecKernelNodeSetParams_v2");
NAME(cuGraphInstantiate, "cuGraphInstantiateWithFlags");
NAME(cuGraphAddMemcpyNode, "cuGraphAddMemcpyNode");
NAME(cuGraphAddMemsetNode, "cuGraphAddMemsetNode");
NAME(cuGraphLaunch, "cuGraphLaunch");
