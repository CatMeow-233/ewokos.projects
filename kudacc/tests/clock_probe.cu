/* clock_probe.cu - verify the SM cycle counter intrinsic end to end.
 * out[0]=t0 out[1]=t1 out[2]=t1-t0 out[3]=acc (keeps the loop live). */
__global__ void clock_probe(unsigned *out, int n)
{
    unsigned t0 = clock();
    unsigned acc = 0;
    for (int i = 0; i < n; i++)
        acc += (unsigned)i * 3u + 1u;
    unsigned t1 = clock();
    if (threadIdx.x == 0) {
        out[0] = t0;
        out[1] = t1;
        out[2] = t1 - t0;
        out[3] = acc;
    }
}