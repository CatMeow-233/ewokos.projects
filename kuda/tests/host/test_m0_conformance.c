/* KUDA M0 contract tests for the host CPU simulation backend. */
#include <kuda.h>
#include <kuda_sim.h>
#include "kuda_sim_shim.h"

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/utsname.h>

#define M0_APIS(X) \
    X(kuInit) \
    X(kuDriverGetVersion) \
    X(kuDeviceGetCount) \
    X(kuDeviceGet) \
    X(kuDeviceGetName) \
    X(kuDeviceTotalMem_v2) \
    X(kuDeviceGetAttribute) \
    X(kuDeviceComputeCapability) \
    X(kuCtxCreate_v2) \
    X(kuCtxDestroy_v2) \
    X(kuCtxSetCurrent) \
    X(kuCtxGetCurrent) \
    X(kuCtxSynchronize) \
    X(kuCtxGetDevice) \
    X(kuModuleLoad) \
    X(kuModuleLoadData) \
    X(kuModuleUnload) \
    X(kuModuleGetFunction) \
    X(kuFuncGetAttribute) \
    X(kuFuncSetAttribute) \
    X(kuMemAlloc_v2) \
    X(kuMemFree_v2) \
    X(kuMemGetInfo_v2) \
    X(kuMemcpyHtoD_v2) \
    X(kuMemcpyDtoH_v2) \
    X(kuMemcpyDtoD_v2) \
    X(kuMemsetD8_v2) \
    X(kuMemsetD32_v2) \
    X(kuLaunchKernel) \
    X(kuStreamCreate) \
    X(kuStreamDestroy_v2) \
    X(kuStreamSynchronize) \
    X(kuStreamQuery) \
    X(kuStreamWaitEvent) \
    X(kuEventCreate) \
    X(kuEventDestroy_v2) \
    X(kuEventRecord) \
    X(kuEventSynchronize) \
    X(kuEventQuery) \
    X(kuEventElapsedTime) \
    X(kuOccupancyMaxActiveBlocksPerMultiprocessor) \
    X(kuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags) \
    X(kuOccupancyMaxPotentialBlockSize) \
    X(kuOccupancyMaxPotentialBlockSizeWithFlags) \
    X(kuGetErrorString) \
    X(kuGetErrorName)

#define API_ID(api) API_##api,
enum api_id { M0_APIS(API_ID) API_COUNT };
#undef API_ID
_Static_assert(API_COUNT == 46, "KUDA M0 API count");

enum status { NOT_RUN, PASS, UNSUPPORTED, FAIL };
static const char *const status_names[] = {"NOT_RUN", "PASS", "UNSUPPORTED", "FAIL"};

struct observation {
    const char *description;
    CUresult actual;
    CUresult expected;
    enum status status;
};

struct api_result {
    const char *name;
    enum status status;
    CUresult actual;
    size_t count;
    struct observation checks[48];
};

#define API_RESULT(api) [API_##api] = {.name = #api},
static struct api_result results[API_COUNT] = { M0_APIS(API_RESULT) };
#undef API_RESULT

static void record(enum api_id id, const char *description, CUresult actual,
                   CUresult expected, enum status status)
{
    struct api_result *result = &results[id];
    if (result->count == sizeof(result->checks) / sizeof(result->checks[0])) {
        fprintf(stderr, "Too many checks for %s\n", result->name);
        exit(EXIT_FAILURE);
    }
    result->checks[result->count++] =
        (struct observation){description, actual, expected, status};
    if (status > result->status || (status == PASS && result->status == PASS &&
                                    actual == KUDA_SUCCESS)) {
        result->status = status;
        result->actual = actual;
    }
    if (status == FAIL)
        fprintf(stderr, "%s %s: CUresult %d (expected %d)\n", result->name,
                description, (int)actual, (int)expected);
}

#define CHECK(api, args, expected, condition) do { \
    CUresult actual = api args; \
    record(API_##api, #args " [" #condition "]", actual, expected, \
           actual == (expected) && (condition) ? PASS : FAIL); \
} while (0)
#define OK(api, args, condition) CHECK(api, args, KUDA_SUCCESS, condition)
#define EXPECT(api, args, expected) CHECK(api, args, expected, true)
#define LAST_OK(api) last_ok(API_##api)

static bool last_ok(enum api_id id)
{
    const struct api_result *result = &results[id];
    return result->count && result->checks[result->count - 1].status == PASS;
}

/* A successful producer must also pass its read-back assertion. */
static void check_payload(enum api_id producer, const char *description, bool matches)
{
    const struct api_result *result = &results[producer];
    CUresult actual = result->checks[result->count - 1].actual;
    record(producer, description, actual, KUDA_SUCCESS, matches ? PASS : FAIL);
}

static CUcontext test_lifecycle(size_t *device_bytes)
{
    int version = 0, count = 0, max_threads = 0, major = -1, minor = -1;
    CUdevice dev = -1, current_dev = -1;
    CUcontext ctx = NULL, current = NULL;
    char name[128] = {0};
    char shortest_name[] = {'x', '!'};

    EXPECT(kuDeviceGetCount, (&count), KUDA_ERROR_NOT_INITIALIZED);
    EXPECT(kuInit, (1), KUDA_ERROR_INVALID_VALUE);
    OK(kuInit, (0), true);
    if (!LAST_OK(kuInit))
        return NULL;
    OK(kuInit, (0), true);
    OK(kuDriverGetVersion, (&version), version == KUDA_VERSION);
    EXPECT(kuDriverGetVersion, (NULL), KUDA_ERROR_INVALID_VALUE);
    OK(kuDeviceGetCount, (&count), count > 0);
    if (!LAST_OK(kuDeviceGetCount))
        return NULL;

    EXPECT(kuDeviceGet, (&dev, count), KUDA_ERROR_INVALID_DEVICE);
    OK(kuDeviceGet, (&dev, 0), dev == 0);
    if (!LAST_OK(kuDeviceGet))
        return NULL;

    OK(kuDeviceGetName, (name, sizeof(name), dev),
       name[0] != '\0' && memchr(name, '\0', sizeof(name)) != NULL);
    OK(kuDeviceGetName, (shortest_name, 1, dev),
       shortest_name[0] == '\0' && shortest_name[1] == '!');
    EXPECT(kuDeviceGetName, (name, 0, dev), KUDA_ERROR_INVALID_VALUE);
    OK(kuDeviceTotalMem_v2, (device_bytes, dev), *device_bytes > 0);
    EXPECT(kuDeviceTotalMem_v2, (NULL, dev), KUDA_ERROR_INVALID_VALUE);
    OK(kuDeviceGetAttribute, (&max_threads, KU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK, dev),
       max_threads > 0);
    EXPECT(kuDeviceGetAttribute, (NULL, KU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK, dev),
           KUDA_ERROR_INVALID_VALUE);
    OK(kuDeviceComputeCapability, (&major, &minor, dev), major >= 0 && minor >= 0);
    EXPECT(kuDeviceComputeCapability, (NULL, &minor, dev), KUDA_ERROR_INVALID_VALUE);

    EXPECT(kuCtxCreate_v2, (&ctx, KU_CTX_SCHED_AUTO, count), KUDA_ERROR_INVALID_DEVICE);
    OK(kuCtxCreate_v2, (&ctx, KU_CTX_SCHED_AUTO, dev), ctx != NULL);
    if (!LAST_OK(kuCtxCreate_v2))
        return NULL;
    OK(kuCtxGetCurrent, (&current), current == ctx);
    EXPECT(kuCtxGetCurrent, (NULL), KUDA_ERROR_INVALID_VALUE);
    OK(kuCtxSetCurrent, (NULL), true);
    OK(kuCtxGetCurrent, (&current), current == NULL);
    EXPECT(kuCtxSynchronize, (), KUDA_ERROR_INVALID_CONTEXT);
    EXPECT(kuStreamSynchronize, (NULL), KUDA_ERROR_INVALID_CONTEXT);
    EXPECT(kuStreamQuery, (NULL), KUDA_ERROR_INVALID_CONTEXT);
    OK(kuCtxSetCurrent, (ctx), true);
    OK(kuCtxGetCurrent, (&current), current == ctx);
    OK(kuCtxSynchronize, (), true);
    OK(kuCtxGetDevice, (&current_dev), current_dev == dev);
    EXPECT(kuCtxGetDevice, (NULL), KUDA_ERROR_INVALID_VALUE);
    return ctx;
}

enum { VECTOR_LENGTH = 7, BLOCK_SIZE = 4 };
/* Descriptor ABI aligns each parameter to its width and rounds the window
 * to four bytes. The last parameter is an element count, not a pointer. */
enum {
    A_OFFSET = 0,
    B_OFFSET = A_OFFSET + sizeof(CUdeviceptr),
    OUT_OFFSET = B_OFFSET + sizeof(CUdeviceptr),
    COUNT_OFFSET = OUT_OFFSET + sizeof(CUdeviceptr),
    PARAM_BYTES = COUNT_OFFSET + sizeof(uint32_t),
};

static void vector_add(const void *packed_params)
{
    const unsigned char *params = packed_params;
    CUdeviceptr a_addr, b_addr, out_addr;
    uint32_t count;
    memcpy(&a_addr, params + A_OFFSET, sizeof(a_addr));
    memcpy(&b_addr, params + B_OFFSET, sizeof(b_addr));
    memcpy(&out_addr, params + OUT_OFFSET, sizeof(out_addr));
    memcpy(&count, params + COUNT_OFFSET, sizeof(count));
    const uint32_t *a = (const uint32_t *)(uintptr_t)a_addr;
    const uint32_t *b = (const uint32_t *)(uintptr_t)b_addr;
    uint32_t *out = (uint32_t *)(uintptr_t)out_addr;
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        out[i] = a[i] + b[i];
}

static const struct kuda_sim_kernel vector_kernel = {
    .name = "m0_vector_add",
    .nparams = 4,
    .param_size = {sizeof(CUdeviceptr), sizeof(CUdeviceptr),
                   sizeof(CUdeviceptr), sizeof(uint32_t)},
    .invoke = vector_add,
};
static const struct kuda_sim_module vector_module = {
    .magic = KUDA_SIM_MODULE_MAGIC,
    .nkernels = 1,
    .kernels = &vector_kernel,
};

static CUfunction test_module(const char *image, CUmodule *module)
{
    CUmodule file_module = NULL;
    CUfunction fn = NULL, again = NULL, missing = NULL;
    int bytes = -1;

    EXPECT(kuModuleLoad, (&file_module, ""), KUDA_ERROR_FILE_NOT_FOUND);
    CUresult actual = kuModuleLoad(&file_module, image);
    enum status status = FAIL;
    if (actual == KUDA_ERROR_NOT_SUPPORTED)
        status = UNSUPPORTED; /* Core-only BSP has no binary image parser. */
    else if (actual == KUDA_SUCCESS && file_module)
        status = PASS;
    record(API_kuModuleLoad, "load cubin from file", actual, KUDA_SUCCESS, status);
    if (file_module)
        OK(kuModuleUnload, (file_module), true);

    EXPECT(kuModuleLoadData, (module, NULL), KUDA_ERROR_INVALID_VALUE);
    OK(kuModuleLoadData, (module, &vector_module), *module != NULL);
    if (!LAST_OK(kuModuleLoadData))
        return NULL;
    EXPECT(kuModuleGetFunction, (&missing, *module, "absent"), KUDA_ERROR_NOT_FOUND);
    OK(kuModuleGetFunction, (&fn, *module, vector_kernel.name), fn != NULL);
    if (!LAST_OK(kuModuleGetFunction))
        return NULL;
    OK(kuModuleGetFunction, (&again, *module, vector_kernel.name), again == fn);

    EXPECT(kuFuncSetAttribute, (fn, KU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, -1),
           KUDA_ERROR_INVALID_VALUE);
    OK(kuFuncSetAttribute, (fn, KU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 256), true);
    OK(kuFuncGetAttribute, (&bytes, KU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, fn),
       bytes == 256);
    EXPECT(kuFuncGetAttribute, (NULL, KU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, fn),
           KUDA_ERROR_INVALID_VALUE);
    return fn;
}

static void test_memory(size_t device_bytes)
{
    const uint32_t input[] = {3, 17, 59, 101};
    uint32_t output[sizeof(input) / sizeof(input[0])] = {0};
    const uint32_t pattern[] = {0x31e2abcd, 0x31e2abcd, 0x31e2abcd, 0x31e2abcd};
    unsigned char bytes[sizeof(output)];
    memset(bytes, 0xa5, sizeof(bytes));
    CUdeviceptr src = 0, dst = 0;
    size_t initial = 0, available = 0, total = 0;
    const size_t n = sizeof(input);
    const size_t words = sizeof(pattern) / sizeof(pattern[0]);

    EXPECT(kuMemGetInfo_v2, (NULL, &total), KUDA_ERROR_INVALID_VALUE);
    OK(kuMemGetInfo_v2, (&initial, &total), initial <= total && total == device_bytes);
    EXPECT(kuMemAlloc_v2, (&src, 0), KUDA_ERROR_INVALID_VALUE);
    OK(kuMemAlloc_v2, (&src, n), src != 0);
    if (!LAST_OK(kuMemAlloc_v2))
        goto cleanup;
    OK(kuMemAlloc_v2, (&dst, n), dst != 0 && dst != src);
    if (!LAST_OK(kuMemAlloc_v2))
        goto cleanup;
    OK(kuMemGetInfo_v2, (&available, &total),
       total == device_bytes && initial >= 2 * n && available == initial - 2 * n);

    EXPECT(kuMemcpyHtoD_v2, (src, NULL, n), KUDA_ERROR_INVALID_VALUE);
    EXPECT(kuMemcpyDtoH_v2, (NULL, src, n), KUDA_ERROR_INVALID_VALUE);
    EXPECT(kuMemcpyDtoD_v2, (dst, 0, n), KUDA_ERROR_INVALID_VALUE);
    OK(kuMemcpyHtoD_v2, (src, input, n), true);
    if (LAST_OK(kuMemcpyHtoD_v2)) {
        OK(kuMemcpyDtoH_v2, (output, src, n), true);
        if (LAST_OK(kuMemcpyDtoH_v2)) {
            bool matches = memcmp(output, input, n) == 0;
            check_payload(API_kuMemcpyHtoD_v2, "host-to-device round trip", matches);
            check_payload(API_kuMemcpyDtoH_v2, "host-to-device round trip", matches);
        }
        memset(output, 0, sizeof(output));
        OK(kuMemcpyDtoD_v2, (dst, src, n), true);
        if (LAST_OK(kuMemcpyDtoD_v2)) {
            OK(kuMemcpyDtoH_v2, (output, dst, n), true);
            if (LAST_OK(kuMemcpyDtoH_v2))
                check_payload(API_kuMemcpyDtoD_v2, "device copy read-back",
                              memcmp(output, input, n) == 0);
        }
    }

    EXPECT(kuMemsetD8_v2, (0, 0xa5, n), KUDA_ERROR_INVALID_VALUE);
    OK(kuMemsetD8_v2, (dst, 0xa5, n), true);
    if (LAST_OK(kuMemsetD8_v2)) {
        OK(kuMemcpyDtoH_v2, (output, dst, n), true);
        if (LAST_OK(kuMemcpyDtoH_v2))
            check_payload(API_kuMemsetD8_v2, "byte fill read-back",
                          memcmp(output, bytes, n) == 0);
    }
    EXPECT(kuMemsetD32_v2, (0, pattern[0], words), KUDA_ERROR_INVALID_VALUE);
    OK(kuMemsetD32_v2, (dst, pattern[0], words), true);
    if (LAST_OK(kuMemsetD32_v2)) {
        OK(kuMemcpyDtoH_v2, (output, dst, n), true);
        if (LAST_OK(kuMemcpyDtoH_v2))
            check_payload(API_kuMemsetD32_v2, "word fill read-back",
                          memcmp(output, pattern, n) == 0);
    }

cleanup:
    EXPECT(kuMemFree_v2, (0), KUDA_ERROR_INVALID_VALUE);
    if (dst && dst != src)
        OK(kuMemFree_v2, (dst), true);
    if (src)
        OK(kuMemFree_v2, (src), true);
    OK(kuMemGetInfo_v2, (&available, &total), available == initial && total == device_bytes);
}

static void test_vector_launch(CUfunction fn, CUstream stream)
{
    const uint32_t a[VECTOR_LENGTH] = {4, 11, 23, 35, 2, 83, 29};
    const uint32_t b[VECTOR_LENGTH] = {7, 5, 3, 13, 41, 17, 99};
    uint32_t expected[VECTOR_LENGTH], output[VECTOR_LENGTH];
    CUdeviceptr da = 0, db = 0, dout = 0;
    uint32_t count = VECTOR_LENGTH;
    const unsigned grid = (VECTOR_LENGTH + BLOCK_SIZE - 1) / BLOCK_SIZE;
    void *params[] = {&da, &db, &dout, &count};
    unsigned char packed[PARAM_BYTES];
    size_t packed_size = sizeof(packed);
    void *extra[] = {KU_LAUNCH_PARAM_BUFFER_POINTER, packed,
                     KU_LAUNCH_PARAM_BUFFER_SIZE, &packed_size, KU_LAUNCH_PARAM_END};

    OK(kuMemAlloc_v2, (&da, sizeof(a)), da != 0);
    if (!LAST_OK(kuMemAlloc_v2))
        goto cleanup;
    OK(kuMemAlloc_v2, (&db, sizeof(b)), db != 0);
    if (!LAST_OK(kuMemAlloc_v2))
        goto cleanup;
    OK(kuMemAlloc_v2, (&dout, sizeof(output)), dout != 0);
    if (!LAST_OK(kuMemAlloc_v2))
        goto cleanup;
    OK(kuMemcpyHtoD_v2, (da, a, sizeof(a)), true);
    if (!LAST_OK(kuMemcpyHtoD_v2))
        goto cleanup;
    OK(kuMemcpyHtoD_v2, (db, b, sizeof(b)), true);
    if (!LAST_OK(kuMemcpyHtoD_v2))
        goto cleanup;

    for (size_t i = 0; i < VECTOR_LENGTH; ++i)
        expected[i] = a[i] + b[i];
    memcpy(packed + A_OFFSET, &da, sizeof(da));
    memcpy(packed + B_OFFSET, &db, sizeof(db));
    memcpy(packed + OUT_OFFSET, &dout, sizeof(dout));
    memcpy(packed + COUNT_OFFSET, &count, sizeof(count));
    EXPECT(kuLaunchKernel, (fn, 0, 1, 1, BLOCK_SIZE, 1, 1, 0, stream, params, NULL),
           KUDA_ERROR_INVALID_VALUE);

    for (unsigned use_extra = 0; use_extra <= 1; ++use_extra) {
        OK(kuMemsetD32_v2, (dout, 0, VECTOR_LENGTH), true);
        if (!LAST_OK(kuMemsetD32_v2))
            continue;
        if (use_extra)
            OK(kuLaunchKernel, (fn, grid, 1, 1, BLOCK_SIZE, 1, 1, 0, stream, NULL, extra),
               true);
        else
            OK(kuLaunchKernel, (fn, grid, 1, 1, BLOCK_SIZE, 1, 1, 0, stream, params, NULL),
               true);
        if (!LAST_OK(kuLaunchKernel))
            continue;
        OK(kuStreamSynchronize, (stream), true);
        if (!LAST_OK(kuStreamSynchronize))
            continue;
        memset(output, 0, sizeof(output));
        OK(kuMemcpyDtoH_v2, (output, dout, sizeof(output)), true);
        if (LAST_OK(kuMemcpyDtoH_v2))
            check_payload(API_kuLaunchKernel,
                          use_extra ? "extra vector sum" : "kernelParams vector sum",
                          memcmp(output, expected, sizeof(output)) == 0);
    }

cleanup:
    if (dout)
        OK(kuMemFree_v2, (dout), true);
    if (db)
        OK(kuMemFree_v2, (db), true);
    if (da)
        OK(kuMemFree_v2, (da), true);
}

static void test_launch_stream_events(CUfunction fn)
{
    CUstream stream = NULL;
    CUevent start = NULL, end = NULL;
    float ms = -1.0f;

    OK(kuStreamSynchronize, (NULL), true);
    OK(kuStreamQuery, (NULL), true);
    EXPECT(kuStreamCreate, (NULL, KU_STREAM_DEFAULT), KUDA_ERROR_INVALID_VALUE);
    OK(kuStreamCreate, (&stream, KU_STREAM_NON_BLOCKING), stream != NULL);
    EXPECT(kuEventCreate, (NULL, KU_EVENT_DEFAULT), KUDA_ERROR_INVALID_VALUE);
    OK(kuEventCreate, (&start, KU_EVENT_DEFAULT), start != NULL);
    OK(kuEventCreate, (&end, KU_EVENT_DEFAULT), end != NULL && end != start);
    EXPECT(kuEventRecord, (NULL, stream), KUDA_ERROR_INVALID_HANDLE);
    EXPECT(kuEventSynchronize, (NULL), KUDA_ERROR_INVALID_HANDLE);
    EXPECT(kuEventQuery, (NULL), KUDA_ERROR_INVALID_HANDLE);
    EXPECT(kuStreamWaitEvent, (stream, NULL, 0), KUDA_ERROR_INVALID_HANDLE);
    EXPECT(kuEventElapsedTime, (NULL, start, end), KUDA_ERROR_INVALID_VALUE);

    bool started = false;
    if (start) {
        OK(kuEventRecord, (start, stream), true);
        started = LAST_OK(kuEventRecord);
    }
    if (fn)
        test_vector_launch(fn, stream);
    if (end && end != start) {
        OK(kuEventRecord, (end, stream), true);
        if (LAST_OK(kuEventRecord)) {
            OK(kuStreamWaitEvent, (NULL, end, 0), true);
            OK(kuEventSynchronize, (end), true);
            OK(kuEventQuery, (end), true);
            if (started)
                OK(kuEventElapsedTime, (&ms, start, end), isfinite(ms) && ms >= 0.0f);
        }
    }
    OK(kuStreamSynchronize, (stream), true);
    OK(kuStreamQuery, (stream), true);
    EXPECT(kuEventDestroy_v2, (NULL), KUDA_ERROR_INVALID_HANDLE);
    if (end && end != start)
        OK(kuEventDestroy_v2, (end), true);
    if (start)
        OK(kuEventDestroy_v2, (start), true);
    EXPECT(kuStreamDestroy_v2, (NULL), KUDA_ERROR_INVALID_HANDLE);
    if (stream)
        OK(kuStreamDestroy_v2, (stream), true);
}

static size_t shared_memory_for_block(int threads)
{
    return (size_t)threads;
}

static void test_occupancy(CUfunction fn)
{
    enum { THREADS = 64 };
    int blocks = 0, flagged_blocks = 0, grid = 0, block = 0;
    int flagged_grid = 0, flagged_block = 0;

    EXPECT(kuOccupancyMaxActiveBlocksPerMultiprocessor, (&blocks, fn, 0, 0),
           KUDA_ERROR_INVALID_VALUE);
    OK(kuOccupancyMaxActiveBlocksPerMultiprocessor, (&blocks, fn, THREADS, 0),
       blocks > 0);
    EXPECT(kuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags,
           (NULL, fn, THREADS, 0, KU_OCCUPANCY_DEFAULT), KUDA_ERROR_INVALID_VALUE);
    OK(kuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags,
       (&flagged_blocks, fn, THREADS, 0, KU_OCCUPANCY_DEFAULT),
       flagged_blocks > 0 && flagged_blocks == blocks);
    EXPECT(kuOccupancyMaxPotentialBlockSize, (&grid, &block, fn, NULL, 0, -1),
           KUDA_ERROR_INVALID_VALUE);
    OK(kuOccupancyMaxPotentialBlockSize, (&grid, &block, fn, shared_memory_for_block, 0, THREADS),
       grid > 0 && block > 0 && block <= THREADS);
    EXPECT(kuOccupancyMaxPotentialBlockSizeWithFlags,
           (NULL, NULL, fn, NULL, 0, THREADS, KU_OCCUPANCY_DEFAULT),
           KUDA_ERROR_INVALID_VALUE);
    OK(kuOccupancyMaxPotentialBlockSizeWithFlags,
       (&flagged_grid, &flagged_block, fn, shared_memory_for_block, 0, THREADS, KU_OCCUPANCY_DEFAULT),
       flagged_grid > 0 && flagged_block > 0 && flagged_grid == grid && flagged_block == block);
}

static void test_errors(void)
{
    const char *description = NULL, *name = NULL;
    OK(kuGetErrorString, (KUDA_SUCCESS, &description), description && description[0]);
    OK(kuGetErrorString, (KUDA_ERROR_INVALID_VALUE, &description),
       description && strcmp(description, "invalid argument") == 0);
    EXPECT(kuGetErrorString, (KUDA_SUCCESS, NULL), KUDA_ERROR_INVALID_VALUE);
    OK(kuGetErrorName, (KUDA_SUCCESS, &name), name && strcmp(name, "KUDA_SUCCESS") == 0);
    OK(kuGetErrorName, (KUDA_ERROR_INVALID_VALUE, &name),
       name && strcmp(name, "KUDA_ERROR_INVALID_VALUE") == 0);
    EXPECT(kuGetErrorName, (KUDA_SUCCESS, NULL), KUDA_ERROR_INVALID_VALUE);
}

static void json_string(FILE *out, const char *value)
{
    fputc('"', out);
    for (const unsigned char *p = (const unsigned char *)value; *p; ++p) {
        if (*p == '"' || *p == '\\')
            fprintf(out, "\\%c", *p);
        else if (*p < 0x20)
            fprintf(out, "\\u%04x", (unsigned)*p);
        else
            fputc(*p, out);
    }
    fputc('"', out);
}

#if defined(__clang__)
#define HOST_COMPILER "Clang " __clang_version__
#elif defined(__GNUC__)
#define HOST_COMPILER "GCC " __VERSION__
#else
#define HOST_COMPILER "unknown C11 compiler"
#endif

static void write_receipt(FILE *out, const struct utsname *host, const unsigned counts[])
{
    fputs("{\n  \"backend\": \"sim\",\n  \"sysname\": ", out);
    json_string(out, host->sysname);
    fputs(",\n  \"machine\": ", out);
    json_string(out, host->machine);
    fputs(",\n  \"compiler\": ", out);
    json_string(out, HOST_COMPILER);
    fprintf(out, ",\n  \"api_count\": %d,\n  \"pass_count\": %u,\n  \"fail_count\": %u,"
                 "\n  \"unsupported_count\": %u,\n  \"not_run_count\": %u,\n  \"apis\": {\n",
            API_COUNT, counts[PASS], counts[FAIL], counts[UNSUPPORTED], counts[NOT_RUN]);

    for (unsigned i = 0; i < API_COUNT; ++i) {
        const struct api_result *api = &results[i];
        fputs("    ", out);
        json_string(out, api->name);
        fprintf(out, ": {\"status\": \"%s\", \"cu_result\": ", status_names[api->status]);
        if (api->status == NOT_RUN)
            fputs("null", out);
        else
            fprintf(out, "%d", (int)api->actual);
        fputs(", \"checks\": [", out);
        for (size_t j = 0; j < api->count; ++j) {
            const struct observation *check = &api->checks[j];
            fputs(j ? ",\n        {\"description\": " : "\n        {\"description\": ", out);
            json_string(out, check->description);
            fprintf(out, ", \"status\": \"%s\", \"cu_result\": %d, \"expected\": %d}",
                    status_names[check->status], (int)check->actual, (int)check->expected);
        }
        fprintf(out, "%s]}%s\n", api->count ? "\n    " : "", i + 1 < API_COUNT ? "," : "");
    }
    fputs("  }\n}\n", out);
}

/* ---- binary-image paths of the core-only cubin loader ---- */

static uint8_t *slurp_file(const char *path, size_t *size)
{
    FILE *f = fopen(path, "rb");
    if (!f)
        return NULL;
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return NULL;
    }
    long n = ftell(f);
    if (n <= 0) {
        fclose(f);
        return NULL;
    }
    rewind(f);
    uint8_t *buf = (uint8_t *)malloc((size_t)n);
    if (!buf) {
        fclose(f);
        return NULL;
    }
    if (fread(buf, 1, (size_t)n, f) != (size_t)n) {
        free(buf);
        fclose(f);
        return NULL;
    }
    fclose(f);
    *size = (size_t)n;
    return buf;
}

/* Scratch images need a writable directory; try the usual candidates. */
static int write_scratch(const char *name, const uint8_t *data, size_t size,
                         char *path, size_t pathlen)
{
    static const char *const dirs[] = {".", "/home/root", "/tmp"};
    for (unsigned i = 0; i < sizeof(dirs) / sizeof(dirs[0]); i++) {
        snprintf(path, pathlen, "%s/%s", dirs[i], name);
        FILE *f = fopen(path, "wb");
        if (!f)
            continue;
        size_t wrote = size ? fwrite(data, 1, size, f) : 0;
        fclose(f);
        if (wrote == size)
            return 1;
        remove(path);
    }
    path[0] = '\0';
    return 0;
}

static void put16(uint8_t *p, uint16_t v)
{
    p[0] = (uint8_t)v;
    p[1] = (uint8_t)(v >> 8);
}

static void put32(uint8_t *p, uint32_t v)
{
    for (int i = 0; i < 4; i++)
        p[i] = (uint8_t)(v >> (8 * i));
}

static void put64(uint8_t *p, uint64_t v)
{
    for (int i = 0; i < 8; i++)
        p[i] = (uint8_t)(v >> (8 * i));
}

static void put_shdr(uint8_t *s, uint32_t name, uint32_t type, uint64_t flags,
                     uint64_t off, uint64_t size, uint32_t link, uint32_t info,
                     uint64_t align, uint64_t entsize)
{
    memset(s, 0, 64);
    put32(s + 0, name);
    put32(s + 4, type);
    put64(s + 8, flags);
    put64(s + 16, 0); /* sh_addr */
    put64(s + 24, off);
    put64(s + 32, size);
    put32(s + 40, link);
    put32(s + 44, info);
    put64(s + 48, align);
    put64(s + 56, entsize);
}

/* Minimal KUDA ELF holding nkernels .text.kNNN kernels: ET_EXEC/EM_KUDA
 * header, one STT_FUNC symbol per text section and the three string/symbol
 * tables cubin_parse requires.  No .nv.info, so the kernels carry no params.
 * 128 kernels must load, 129 must hit the parser's resource cap. */
static uint8_t *make_cubin(unsigned nkernels, size_t *out_size)
{
    enum { TEXT_BYTES = 16, SYM_BYTES = 24, SHDR_BYTES = 64, EHDR_BYTES = 64 };
    unsigned shnum = nkernels + 4;
    unsigned symtab_sh = nkernels + 1, strtab_sh = nkernels + 2, shstr_sh = nkernels + 3;
    size_t text_total = (size_t)nkernels * TEXT_BYTES;
    size_t sym_total = (size_t)nkernels * SYM_BYTES;
    size_t strtab_size = 1 + (size_t)nkernels * 5;              /* "" + "kNNN\0" */
    size_t shstr_size = 1 + (size_t)nkernels * 11 + 8 + 8 + 10; /* names below */
    size_t shdr_total = (size_t)shnum * SHDR_BYTES;
    size_t total = EHDR_BYTES + text_total + sym_total + strtab_size + shstr_size +
                   shdr_total;
    size_t text_off = EHDR_BYTES;
    size_t sym_off = text_off + text_total;
    size_t str_off = sym_off + sym_total;
    size_t shstr_off = str_off + strtab_size;
    size_t shdr_off = shstr_off + shstr_size;

    uint8_t *img = (uint8_t *)calloc(1, total);
    if (!img)
        return NULL;
    uint8_t *strtab = img + str_off;
    uint8_t *shstr = img + shstr_off;
    size_t str_cur = 1, shstr_cur = 1;

    for (unsigned i = 0; i < nkernels; i++) {
        char kname[8];
        snprintf(kname, sizeof(kname), "k%03u", i);
        uint32_t sym_name_off = (uint32_t)str_cur;
        memcpy(strtab + str_cur, kname, 5);
        str_cur += 5;
        uint32_t sec_name_off = (uint32_t)shstr_cur;
        memcpy(shstr + shstr_cur, ".text.", 6);
        memcpy(shstr + shstr_cur + 6, kname, 5);
        shstr_cur += 11;

        put_shdr(img + shdr_off + (size_t)(i + 1) * SHDR_BYTES, sec_name_off,
                 1 /* SHT_PROGBITS */, 0x6 /* ALLOC | EXECINSTR */,
                 text_off + (size_t)i * TEXT_BYTES, TEXT_BYTES, 0, 0, 16, 0);

        uint8_t *sym = img + sym_off + (size_t)i * SYM_BYTES;
        memset(sym, 0, SYM_BYTES);
        put32(sym + 0, sym_name_off);
        sym[4] = 0x12;                     /* STB_GLOBAL | STT_FUNC */
        put16(sym + 6, (uint16_t)(i + 1)); /* st_shndx */
        put64(sym + 16, TEXT_BYTES);       /* st_size */
    }

    uint32_t symtab_name = (uint32_t)shstr_cur;
    memcpy(shstr + shstr_cur, ".symtab", 8);
    shstr_cur += 8;
    uint32_t strtab_name = (uint32_t)shstr_cur;
    memcpy(shstr + shstr_cur, ".strtab", 8);
    shstr_cur += 8;
    uint32_t shstr_name = (uint32_t)shstr_cur;
    memcpy(shstr + shstr_cur, ".shstrtab", 10);

    put_shdr(img + shdr_off, 0, 0 /* SHT_NULL */, 0, 0, 0, 0, 0, 0, 0);
    put_shdr(img + shdr_off + (size_t)symtab_sh * SHDR_BYTES, symtab_name,
             2 /* SHT_SYMTAB */, 0, sym_off, sym_total, strtab_sh, 1, 8,
             SYM_BYTES);
    put_shdr(img + shdr_off + (size_t)strtab_sh * SHDR_BYTES, strtab_name,
             3 /* SHT_STRTAB */, 0, str_off, strtab_size, 0, 0, 1, 0);
    put_shdr(img + shdr_off + (size_t)shstr_sh * SHDR_BYTES, shstr_name,
             3 /* SHT_STRTAB */, 0, shstr_off, shstr_size, 0, 0, 1, 0);

    uint8_t *eh = img;
    eh[0] = 0x7f;
    eh[1] = 'E';
    eh[2] = 'L';
    eh[3] = 'F';
    eh[4] = 2; /* ELFCLASS64 */
    eh[5] = 1; /* ELFDATA2LSB */
    eh[6] = 1; /* EV_CURRENT */
    put16(eh + 16, 2);   /* e_type = ET_EXEC */
    put16(eh + 18, 190); /* e_machine = EM_KUDA */
    put32(eh + 20, 1);   /* e_version */
    put64(eh + 40, shdr_off);
    put32(eh + 48, 87); /* e_flags: sm_87 (abiversion 0 -> low byte) */
    put16(eh + 52, EHDR_BYTES);
    put16(eh + 58, SHDR_BYTES);
    put16(eh + 60, (uint16_t)shnum);
    put16(eh + 62, (uint16_t)shstr_sh);

    *out_size = total;
    return img;
}

static void test_image_paths(const char *image, const char *fatbin_path,
                             const char *kfatbin_path)
{
    enum { MAX_ARGS = 32 };
    CUmodule mod = NULL;
    char path[128];

    /* Garbage through the size-less path: not an ELF, so the loader must
     * refuse before it derives an extent. */
    unsigned char garbage[256];
    memset(garbage, 0xAB, sizeof(garbage));
    EXPECT(kuModuleLoadData, (&mod, garbage), KUDA_ERROR_INVALID_IMAGE);

    /* The real cubin in memory: kuModuleLoadData carries no size, so the
     * extent comes from the ELF headers. */
    size_t size = 0;
    uint8_t *buf = slurp_file(image, &size);
    if (!buf) {
        record(API_kuModuleLoadData, "read cubin fixture",
               KUDA_ERROR_FILE_NOT_FOUND, KUDA_SUCCESS, FAIL);
        return;
    }
    mod = NULL;
    OK(kuModuleLoadData, (&mod, buf), mod != NULL);
    if (mod) {
        CUfunction fn = NULL, missing = NULL;
        OK(kuModuleGetFunction, (&fn, mod, "vadd"), fn != NULL);
        EXPECT(kuModuleGetFunction, (&missing, mod, "no_such_kernel"),
               KUDA_ERROR_NOT_FOUND);
        if (fn) {
            /* No CPU twin for a cubin kernel in a core-only link: the sim
             * backend must report NOT_FOUND rather than run or crash. */
            static unsigned char argbuf[MAX_ARGS][256];
            void *args[MAX_ARGS];
            for (unsigned i = 0; i < MAX_ARGS; i++)
                args[i] = argbuf[i];
            EXPECT(kuLaunchKernel, (fn, 1, 1, 1, 1, 1, 1, 0, NULL, args, NULL),
                   KUDA_ERROR_NOT_FOUND);
        }
        OK(kuModuleUnload, (mod), true);
    }

    /* Truncated and empty files: the file path knows the real size, so a
     * short image must fail validation instead of reading past the buffer. */
    size_t keep = size < 128 ? size : 128;
    if (write_scratch("kuda_m0_trunc.bin", buf, keep, path, sizeof(path))) {
        mod = NULL;
        EXPECT(kuModuleLoad, (&mod, path), KUDA_ERROR_INVALID_IMAGE);
        remove(path);
    } else {
        record(API_kuModuleLoad, "scratch file for truncated cubin",
               KUDA_ERROR_FILE_NOT_FOUND, KUDA_SUCCESS, FAIL);
    }
    if (write_scratch("kuda_m0_empty.bin", NULL, 0, path, sizeof(path))) {
        mod = NULL;
        EXPECT(kuModuleLoad, (&mod, path), KUDA_ERROR_INVALID_IMAGE);
        remove(path);
    } else {
        record(API_kuModuleLoad, "scratch file for empty image",
               KUDA_ERROR_FILE_NOT_FOUND, KUDA_SUCCESS, FAIL);
    }
    free(buf);

    /* The kernel-table cap: 128 loads, 129 is refused by the parser. */
    size_t cap_size = 0, over_size = 0;
    uint8_t *cap = make_cubin(128, &cap_size);
    if (cap) {
        mod = NULL;
        OK(kuModuleLoadData, (&mod, cap), mod != NULL);
        if (mod)
            OK(kuModuleUnload, (mod), true);
        free(cap);
    } else {
        record(API_kuModuleLoadData, "build 128-kernel image",
               KUDA_ERROR_OUT_OF_MEMORY, KUDA_SUCCESS, FAIL);
    }
    uint8_t *over = make_cubin(129, &over_size);
    if (over) {
        mod = NULL;
        EXPECT(kuModuleLoadData, (&mod, over), KUDA_ERROR_INVALID_IMAGE);
        free(over);
    } else {
        record(API_kuModuleLoadData, "build 129-kernel image",
               KUDA_ERROR_OUT_OF_MEMORY, KUDA_SUCCESS, FAIL);
    }

    /* Containers: a core-only link has no image arch to select an entry
     * with, so both must report "no binary for this GPU". */
    if (fatbin_path) {
        mod = NULL;
        EXPECT(kuModuleLoad, (&mod, fatbin_path), KUDA_ERROR_NO_BINARY_FOR_GPU);
    }
    if (kfatbin_path) {
        mod = NULL;
        EXPECT(kuModuleLoad, (&mod, kfatbin_path), KUDA_ERROR_NO_BINARY_FOR_GPU);
    }
}

int main(int argc, char **argv)
{
    const char *receipt = NULL;
    const char *image = "cubin/vectorAdd.sm_87.cubin";
    const char *fatbin_path = NULL, *kfatbin_path = NULL;
    for (int i = 1; i < argc; i += 2) {
        if (i + 1 < argc && strcmp(argv[i], "--json") == 0)
            receipt = argv[i + 1];
        else if (i + 1 < argc && strcmp(argv[i], "--module") == 0)
            image = argv[i + 1];
        else if (i + 1 < argc && strcmp(argv[i], "--fatbin") == 0)
            fatbin_path = argv[i + 1];
        else if (i + 1 < argc && strcmp(argv[i], "--kfatbin") == 0)
            kfatbin_path = argv[i + 1];
        else {
            fprintf(stderr,
                    "Usage: %s [--json receipt_path] [--module cubin_path]"
                    " [--fatbin fatbin_path] [--kfatbin kfatbin_path]\n",
                    argv[0]);
            return EXIT_FAILURE;
        }
    }
    FILE *fixture = fopen(image, "rb");
    if (!fixture) {
        perror(image);
        return EXIT_FAILURE;
    }
    fclose(fixture);
    struct utsname host;
    if (uname(&host) != 0) {
        perror("uname");
        return EXIT_FAILURE;
    }

    test_errors();
    size_t device_bytes = 0;
    CUcontext ctx = test_lifecycle(&device_bytes);
    if (ctx) {
        CUmodule module = NULL;
        CUfunction fn = test_module(image, &module);
        test_memory(device_bytes);
        test_launch_stream_events(fn);
        if (fn)
            test_occupancy(fn);
        test_image_paths(image, fatbin_path, kfatbin_path);
        EXPECT(kuModuleUnload, (NULL), KUDA_ERROR_INVALID_VALUE);
        if (module)
            OK(kuModuleUnload, (module), true);
        EXPECT(kuCtxDestroy_v2, (NULL), KUDA_ERROR_INVALID_CONTEXT);
        OK(kuCtxDestroy_v2, (ctx), true);
        if (LAST_OK(kuCtxDestroy_v2)) {
            CUcontext current = NULL;
            OK(kuCtxGetCurrent, (&current), current == NULL);
        }
    }

    unsigned counts[FAIL + 1] = {0};
    for (unsigned i = 0; i < API_COUNT; ++i) {
        ++counts[results[i].status];
        printf("%-52s %s\n", results[i].name, status_names[results[i].status]);
    }
    printf("%u PASS, %u FAIL, %u UNSUPPORTED, %u NOT_RUN\n",
           counts[PASS], counts[FAIL], counts[UNSUPPORTED], counts[NOT_RUN]);
    if (receipt) {
        FILE *out = fopen(receipt, "w");
        if (!out) {
            perror(receipt);
            return EXIT_FAILURE;
        }
        write_receipt(out, &host, counts);
        bool write_failed = ferror(out);
        if (fclose(out) != 0 || write_failed) {
            fprintf(stderr, "Could not write %s\n", receipt);
            return EXIT_FAILURE;
        }
    }
    return counts[FAIL] || counts[NOT_RUN] ? EXIT_FAILURE : EXIT_SUCCESS;
}
