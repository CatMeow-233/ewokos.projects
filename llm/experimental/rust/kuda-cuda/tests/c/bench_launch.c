/*
 * bench_launch.c - host time of a ku* layer per kernel launch, measured
 * against tests/fake/null_cuda.c (a driver whose calls do nothing).
 *
 * One round = K launches of a 4-argument kernel + one kuMemcpyDtoH (the
 * synchronisation point that submits recorded work in graph mode).
 *   same: every round passes the same arguments (graph mode replays with
 *         no node update);
 *   vary: one argument of every launch changes every round (all nodes
 *         change: graph mode issues the sequence directly).
 * The time per launch includes the share of the round's read.
 *
 * Usage: bench_launch <same|vary> [K] [rounds] [repeats]
 * Output: bench <mode> K=<K> ns_per_launch min=<..> max=<..> (over repeats)
 */
#include <kuda.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}

#define OK(c) do { CUresult r_ = (c); if (r_ != KUDA_SUCCESS) { \
    fprintf(stderr, "bench_launch：%s 回傳 %d\n", #c, (int)r_); exit(1); } } while (0)

int main(int argc, char **argv)
{
    if (argc < 2 || (strcmp(argv[1], "same") && strcmp(argv[1], "vary"))) {
        fprintf(stderr, "用法：%s <same|vary> [K] [rounds] [repeats]\n", argv[0]);
        return 2;
    }
    int vary = strcmp(argv[1], "vary") == 0;
    int K = argc > 2 ? atoi(argv[2]) : 256;
    int R = argc > 3 ? atoi(argv[3]) : 400;
    int REP = argc > 4 ? atoi(argv[4]) : 11;
    if (K <= 0 || R <= 0 || REP <= 0)
        return 2;
    CUdevice dev;
    CUcontext ctx;
    CUmodule mod;
    CUfunction f;
    OK(kuInit(0));
    OK(kuDeviceGet(&dev, 0));
    OK(kuCtxCreate(&ctx, 0, dev));
    OK(kuModuleLoad(&mod, "null.cubin"));
    OK(kuModuleGetFunction(&f, mod, "vec_add"));
    CUdeviceptr a, b, c;
    OK(kuMemAlloc(&a, 1 << 20));
    OK(kuMemAlloc(&b, 1 << 20));
    OK(kuMemAlloc(&c, 1 << 20));
    double best = 1e30, worst = 0;
    float sink;
    for (int rep = 0; rep < REP + 1; rep++) {
        double t0 = now_ns();
        for (int r = 0; r < R; r++) {
            for (int k = 0; k < K; k++) {
                CUdeviceptr x = a + (CUdeviceptr)(k * 64);
                CUdeviceptr y = b;
                CUdeviceptr z = c + (CUdeviceptr)(vary ? (r & 1) * 4096 : 0);
                int n = 256;
                void *p[4] = { &x, &y, &z, &n };
                OK(kuLaunchKernel(f, 1, 1, 1, 256, 1, 1, 0, NULL, p, NULL));
            }
            OK(kuMemcpyDtoH(&sink, c, sizeof(sink)));
        }
        double ns = (now_ns() - t0) / ((double)R * K);
        if (rep == 0)
            continue;   /* warm-up: first sight, graph build */
        if (ns < best)
            best = ns;
        if (ns > worst)
            worst = ns;
    }
    printf("bench %s K=%d ns_per_launch min=%.1f max=%.1f\n", argv[1], K, best, worst);
    OK(kuMemFree(a));
    OK(kuMemFree(b));
    OK(kuMemFree(c));
    OK(kuModuleUnload(mod));
    OK(kuCtxDestroy(ctx));
    return 0;
}
