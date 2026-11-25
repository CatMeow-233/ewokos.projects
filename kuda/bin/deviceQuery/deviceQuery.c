/*
 * deviceQuery.c - KUDA driver-API device query for the EwokOS libkuda port.
 * Prints the GA10B property table: from the orin backend when the nvgpu
 * driver node is present, otherwise from the CPU simulator (the device name
 * tells which).
 */
#include <kuda.h>
#include <stdio.h>

#define CHECK(x) do { \
    CUresult _r = (x); \
    if (_r != KUDA_SUCCESS) { \
        const char *s = NULL; \
        kuGetErrorString(_r, &s); \
        printf("deviceQuery: %s failed: %d (%s)\n", #x, _r, s ? s : "?"); \
        return 1; \
    } \
} while (0)

static int attr(CUdevice dev, CUdevice_attribute a)
{
    int v = 0;
    kuDeviceGetAttribute(&v, a, dev);
    return v;
}

int main(void)
{
    int version = 0, count = 0;
    CHECK(kuInit(0));
    CHECK(kuDriverGetVersion(&version));
    CHECK(kuDeviceGetCount(&count));
    printf("deviceQuery: KUDA driver API version %d, %d device(s)\n",
           version, count);
    if (count == 0) {
        printf("deviceQuery: no KUDA device\n");
        return 0;
    }

    for (int i = 0; i < count; i++) {
        CUdevice dev;
        char name[128];
        size_t total = 0;
        CHECK(kuDeviceGet(&dev, i));
        CHECK(kuDeviceGetName(name, sizeof(name), dev));
        CHECK(kuDeviceTotalMem(&total, dev));
        printf("\nDevice %d: %s\n", i, name);
        printf("  Compute capability:        %d.%d\n",
               attr(dev, KU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR),
               attr(dev, KU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR));
        printf("  Total memory:              %zu MB\n", total >> 20);
        printf("  Multiprocessors:           %d\n",
               attr(dev, KU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT));
        printf("  KUDA cores (MP x 128):     %d\n",
               attr(dev, KU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT) * 128);
        printf("  GPU clock:                 %d MHz\n",
               attr(dev, KU_DEVICE_ATTRIBUTE_CLOCK_RATE) / 1000);
        printf("  Memory clock:              %d MHz\n",
               attr(dev, KU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE) / 1000);
        printf("  Memory bus width:          %d bits\n",
               attr(dev, KU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH));
        printf("  L2 cache:                  %d KB\n",
               attr(dev, KU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE) / 1024);
        printf("  Warp size:                 %d\n",
               attr(dev, KU_DEVICE_ATTRIBUTE_WARP_SIZE));
        printf("  Max threads per block:     %d\n",
               attr(dev, KU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK));
        printf("  Max threads per MP:        %d\n",
               attr(dev, KU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR));
        printf("  Max shared mem per block:  %d KB\n",
               attr(dev, KU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK) / 1024);
        printf("  Max shared mem per block:  %d KB (opt-in)\n",
               attr(dev, KU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN) / 1024);
        printf("  Max shared mem per MP:     %d KB\n",
               attr(dev, KU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR) / 1024);
        printf("  Registers per block:       %d\n",
               attr(dev, KU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK));
        printf("  Constant memory:           %d KB\n",
               attr(dev, KU_DEVICE_ATTRIBUTE_TOTAL_CONSTANT_MEMORY) / 1024);
        printf("  Integrated / unified VA:   %d / %d\n",
               attr(dev, KU_DEVICE_ATTRIBUTE_INTEGRATED),
               attr(dev, KU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING));
        printf("  Concurrent kernels:        %d\n",
               attr(dev, KU_DEVICE_ATTRIBUTE_CONCURRENT_KERNELS));
        printf("  Async engines:             %d\n",
               attr(dev, KU_DEVICE_ATTRIBUTE_ASYNC_ENGINE_COUNT));
        printf("  Cooperative launch:        %d\n",
               attr(dev, KU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH));
    }
    return 0;
}