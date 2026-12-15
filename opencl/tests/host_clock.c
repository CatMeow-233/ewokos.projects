#include <ewoksys/kernel_tic.h>
#include <time.h>

int32_t kernel_tic_nsec(uint64_t *ns)
{
    struct timespec now;
    if (clock_gettime(CLOCK_MONOTONIC, &now) != 0)
        return -1;
    *ns = (uint64_t)now.tv_sec * 1000000000u + now.tv_nsec;
    return 0;
}

int32_t kernel_tic(uint32_t *sec, uint64_t *usec)
{
    uint64_t ns;
    if (kernel_tic_nsec(&ns) != 0)
        return -1;
    *sec = ns / 1000000000u;
    *usec = ns % 1000000000u / 1000u;
    return 0;
}
