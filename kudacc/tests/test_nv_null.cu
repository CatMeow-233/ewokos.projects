extern "C" __global__ void null_probe(const int *flag, int bias, int *out, const int *data)
{
    int result = bias;
    if (flag)
        result += 1;
    if (data)
        result += data[0];
    out[0] = result;
}
