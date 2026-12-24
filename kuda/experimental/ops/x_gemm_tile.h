/*
 * x_gemm_tile.h - shared body of the EXPERIMENTAL tiled f32 GEMMs
 * x_gemm_nt_tile.cu, x_gemm_nn_acc_tile.cu and x_gemm_tn_tile.cu (ops_x).
 * Included by those kernel files after x_common.h (and x_gpu.h for the GPU
 * body); not a kernel file, so it is not listed in the manifest.
 *
 * The three kernels compute exactly what x_gemm_nt / x_gemm_nn_acc /
 * x_gemm_tn compute (same parameters, same semantics), with this rounding
 * rule for every output element (m,n) of C:
 *
 *     acc = +0.0f;  for k = 0, 1, ..., K-1:  acc = fmaf(a(m,k), b(k,n), acc)
 *     C[m,n] = acc                 (nt, tn)
 *     C[m,n] = C[m,n] + acc        (nn_acc, one rounded add)
 *
 * i.e. one accumulator per output, k ascending, no split-K.  That is the
 * order nvcc's default contraction (--fmad=true) gives the untiled kernels'
 * `acc += a[k] * b[k]` (nvcc 13.5 for sm_120: their loops contain FFMA and
 * no FMUL), so on the card the tiled result is meant to equal the untiled
 * one bit for bit.  Not verified on an RTX 5090.  Zero-padded slots of a
 * partial k-slice are never fed to the fma (fma(0, 0, -0) would turn a
 * -0 accumulator into +0); out-of-range rows and columns are loaded as 0
 * and never stored.
 *
 * GPU body: 1-D grid of any size, block exactly 256 threads (any other
 * blockDim.x makes the launch a no-op).  The output is cut into BM x BN
 * tiles, numbered t = tm * ntn + tn (ntn = ceil(N / BN)); CTA b computes
 * tiles b, b + gridDim.x, ... (grid-stride), so the untiled launch geometry
 * (ceil(M*N / 256) blocks) is valid too, it only leaves CTAs idle.  Per
 * tile, k advances in slices of XGT_BK = 16: the slice is loaded from
 * global memory into registers while the previous one is consumed from
 * shared memory (two shared buffers, one __syncthreads per slice).  Thread
 * (ty, tx) = (tid / (BN/TN), tid % (BN/TN)) owns the TM x TN outputs
 * (ty*TM + i, tx*TN + j) and reads its TM a-values and TN b-values of a k
 * step as one 8- or 16-byte shared load each.  Shared memory per CTA:
 * 2 * XGT_BK * ((BM + 4) + (BN + 4)) * 4 bytes (at most 17 KB here).
 *
 * C twin (sim): each thread takes the outputs i = X_GID, i + gridDim.x *
 * blockDim.x, ... and runs the untiled kernel's scalar loop on them, so the
 * sim result is the untiled twin's result bit for bit under any geometry.
 */
#ifndef KUDA_X_GEMM_TILE_H
#define KUDA_X_GEMM_TILE_H

/* operand forms: a(m,k) and b(k,n) of the three kernels */
#define XGT_NT 0   /* a = A[m*K + k], b = B[n*K + k] */
#define XGT_NN 1   /* a = A[m*K + k], b = B[k*N + n], C += */
#define XGT_TN 2   /* a = A[k*M + m], b = B[k*N + n] */

#ifdef KUDA_SIM

static void xgt_twin(int form, const float *A, const float *B, float *C, int M, int N,
                     int K)
{
    long long cnt = X_COUNT2(M, N);
    long long step = (long long)gridDim.x * (long long)blockDim.x;
    long long i;

    for (i = X_GID; i < cnt; i += step) {
        long long m = i / N, n = i % N;
        float acc = 0.0f;
        int k;
        for (k = 0; k < K; k++) {
            float a = form == XGT_TN ? A[(long long)k * M + m] : A[m * K + k];
            float b = form == XGT_NT ? B[n * K + k] : B[(long long)k * N + n];
            acc += a * b;
        }
        if (form == XGT_NN)
            C[i] += acc;
        else
            C[i] = acc;
    }
}

#else /* GPU body */

#define XGT_BK  16
#define XGT_PAD 4
#define XGT_NTH 256

/* test mutants of the emulator test (production: never) */
#if defined(KUDA_EMU) && defined(X_GT_MUTANTS)
extern int g_x_gt_mut;
#define XGT_MUT(k) (g_x_gt_mut == (k))
#else
#define XGT_MUT(k) 0
#endif

template <int FORM>
static __device__ __forceinline__ float xgt_a(const float *__restrict__ A, long long m,
                                              long long k, int M, int K)
{
    return FORM == XGT_TN ? x_ldg(A + k * M + m) : x_ldg(A + m * K + k);
}

template <int FORM>
static __device__ __forceinline__ float xgt_b(const float *__restrict__ B, long long k,
                                              long long n, int N, int K)
{
    return FORM == XGT_NT ? x_ldg(B + n * K + k) : x_ldg(B + k * N + n);
}

/*
 * One k-slice of the A tile (BM x BK) and the B tile (BK x BN) into
 * registers.  The element order follows the contiguous dimension of the
 * operand in global memory (k for a row-major A of nt/nn and for B of nt;
 * m or n otherwise), so a warp reads consecutive addresses.
 */
template <int FORM, int BM, int BN>
static __device__ __forceinline__ void xgt_fetch(const float *__restrict__ A,
                                                 const float *__restrict__ B, int M, int N,
                                                 int K, long long m0, long long n0, int k0,
                                                 int tid, float *ra, float *rb)
{
    const int LA = BM * XGT_BK / XGT_NTH, LB = BN * XGT_BK / XGT_NTH;
#pragma unroll
    for (int l = 0; l < LA; l++) {
        int e = tid + l * XGT_NTH, mi, ki;
        if (FORM == XGT_TN) {
            mi = e % BM;
            ki = e / BM;
        } else {
            ki = e % XGT_BK;
            mi = e / XGT_BK;
        }
        long long m = m0 + mi;
        int k = k0 + ki;
        ra[l] = (m < M && k < K) ? xgt_a<FORM>(A, m, k, M, K) : 0.0f;
    }
#pragma unroll
    for (int l = 0; l < LB; l++) {
        int e = tid + l * XGT_NTH, ni, ki;
        if (FORM == XGT_NT) {
            ki = e % XGT_BK;
            ni = e / XGT_BK;
        } else {
            ni = e % BN;
            ki = e / BN;
        }
        long long n = n0 + ni;
        int k = k0 + ki;
        rb[l] = (n < N && k < K) ? xgt_b<FORM>(B, k, n, N, K) : 0.0f;
    }
}

/* the registers of xgt_fetch into shared buffer `buf`: As[k][m], Bs[k][n] */
template <int FORM, int BM, int BN, typename SA, typename SB>
static __device__ __forceinline__ void xgt_stash(SA &As, SB &Bs, int buf, int tid,
                                                 const float *ra, const float *rb)
{
    const int LA = BM * XGT_BK / XGT_NTH, LB = BN * XGT_BK / XGT_NTH;
    const int SAW = BM + XGT_PAD, SBW = BN + XGT_PAD;
#pragma unroll
    for (int l = 0; l < LA; l++) {
        int e = tid + l * XGT_NTH, mi, ki;
        if (FORM == XGT_TN) {
            mi = e % BM;
            ki = e / BM;
        } else {
            ki = e % XGT_BK;
            mi = e / XGT_BK;
        }
        As[(buf * XGT_BK + ki) * SAW + mi] = ra[l];
    }
#pragma unroll
    for (int l = 0; l < LB; l++) {
        int e = tid + l * XGT_NTH, ni, ki;
        if (FORM == XGT_NT) {
            ki = e % XGT_BK;
            ni = e / XGT_BK;
        } else {
            ni = e % BN;
            ki = e / BN;
        }
        Bs[(buf * XGT_BK + ki) * SBW + ni] = rb[l];
    }
}

/* T consecutive floats of shared memory (T = 1, 2 or 4; p aligned to T*4) */
template <int T>
static __device__ __forceinline__ void xgt_lds(X_SPTR(float) p, float *v)
{
    if (T == 4) {
        float4 q = *X_SCAST(float4, p);
        v[0] = q.x;
        v[1] = q.y;
        v[2] = q.z;
        v[3] = q.w;
    } else if (T == 2) {
        float2 q = *X_SCAST(float2, p);
        v[0] = q.x;
        v[1] = q.y;
    } else {
        v[0] = p[0];
    }
}

/*
 * The store of xgt_gemm: C = acc (nt, tn) or C = C + acc (nn_acc) for the
 * in-range outputs of the thread's TM x TN microtile.  xgt_gemm_epi calls an
 * epilogue object e as e(m0, n0, ty, tx, acc) once per tile, uniformly in
 * the CTA (every thread of the CTA calls it, so an epilogue may use warp
 * shuffles); x_ce_p1_tile.cu has a second one.
 */
template <int FORM, int TM, int TN>
struct xgt_store_epi {
    float *C;
    int M, N;
    __device__ __forceinline__ void operator()(long long m0, long long n0, int ty, int tx,
                                               float (&acc)[TM][TN]) const
    {
#pragma unroll
        for (int i = 0; i < TM; i++) {
            const long long m = m0 + ty * TM + i;
            if (m >= M)
                continue;
#pragma unroll
            for (int j = 0; j < TN; j++) {
                const long long n = n0 + tx * TN + j;
                if (n >= N)
                    continue;
                float *c = C + m * N + n;
                if (FORM == XGT_NN && !XGT_MUT(2))   /* mutant 2: C overwritten */
                    x_st(c, __fadd_rn(x_ld(c), acc[i][j]));
                else
                    x_st(c, acc[i][j]);
            }
        }
    }
};

template <int FORM, int BM, int BN, int TM, int TN, class EPI>
static __device__ __forceinline__ void xgt_gemm_epi(const float *__restrict__ A,
                                                    const float *__restrict__ B, int M, int N,
                                                    int K, const EPI &epi)
{
    static_assert((BM / TM) * (BN / TN) == XGT_NTH, "256 threads per tile");
    static_assert(BM * XGT_BK % XGT_NTH == 0 && BN * XGT_BK % XGT_NTH == 0, "slice split");
    const int LA = BM * XGT_BK / XGT_NTH, LB = BN * XGT_BK / XGT_NTH;
    const int SAW = BM + XGT_PAD, SBW = BN + XGT_PAD;
    const int CS = BN / TN;
    X_SHARED(float, As, 2 * XGT_BK * (BM + XGT_PAD));
    X_SHARED(float, Bs, 2 * XGT_BK * (BN + XGT_PAD));

    if (blockDim.x != XGT_NTH || M <= 0 || N <= 0)
        return;
    const int tid = (int)threadIdx.x;
    const int ty = tid / CS, tx = tid % CS;
    const long long ntm = ((long long)M + BM - 1) / BM, ntn = ((long long)N + BN - 1) / BN;
    const long long ntiles = ntm * ntn;
    const int nk = K > 0 ? (K + XGT_BK - 1) / XGT_BK : 0;

    for (long long t = blockIdx.x; t < ntiles; t += gridDim.x) {
        const long long m0 = (t / ntn) * BM, n0 = (t % ntn) * BN;
        float acc[TM][TN];
        float ra[LA], rb[LB];
#pragma unroll
        for (int i = 0; i < TM; i++)
#pragma unroll
            for (int j = 0; j < TN; j++)
                acc[i][j] = 0.0f;

        if (nk > 0) {
            xgt_fetch<FORM, BM, BN>(A, B, M, N, K, m0, n0, 0, tid, ra, rb);
            xgt_stash<FORM, BM, BN>(As, Bs, 0, tid, ra, rb);
            __syncthreads();
        }
        for (int s = 0; s < nk; s++) {
            const int buf = s & 1;
            /* mutant 1: zero-padded slots fed to the fma */
            const int kn = XGT_MUT(1) ? XGT_BK : K - s * XGT_BK < XGT_BK ? K - s * XGT_BK : XGT_BK;
            if (s + 1 < nk)
                xgt_fetch<FORM, BM, BN>(A, B, M, N, K, m0, n0, (s + 1) * XGT_BK, tid, ra, rb);
            if (kn == XGT_BK) {
#pragma unroll
                for (int k1 = 0; k1 < XGT_BK; k1++) {
                    const int kk = XGT_MUT(3) ? XGT_BK - 1 - k1 : k1;   /* mutant 3: k descending */
                    float av[TM], bv[TN];
                    xgt_lds<TM>(&As[(buf * XGT_BK + kk) * SAW + ty * TM], av);
                    xgt_lds<TN>(&Bs[(buf * XGT_BK + kk) * SBW + tx * TN], bv);
#pragma unroll
                    for (int i = 0; i < TM; i++)
#pragma unroll
                        for (int j = 0; j < TN; j++)
                            acc[i][j] = __fmaf_rn(av[i], bv[j], acc[i][j]);
                }
            } else {
                /* last, partial slice: only the kn real k values */
                for (int kk = 0; kk < kn; kk++) {
                    float av[TM], bv[TN];
                    xgt_lds<TM>(&As[(buf * XGT_BK + kk) * SAW + ty * TM], av);
                    xgt_lds<TN>(&Bs[(buf * XGT_BK + kk) * SBW + tx * TN], bv);
#pragma unroll
                    for (int i = 0; i < TM; i++)
#pragma unroll
                        for (int j = 0; j < TN; j++)
                            acc[i][j] = __fmaf_rn(av[i], bv[j], acc[i][j]);
                }
            }
            if (s + 1 < nk)
                /* mutant 4: the next slice overwrites the one being read */
                xgt_stash<FORM, BM, BN>(As, Bs, XGT_MUT(4) ? buf : buf ^ 1, tid, ra, rb);
            __syncthreads();
        }

        epi(m0, n0, ty, tx, acc);
    }
}

template <int FORM, int BM, int BN, int TM, int TN>
static __device__ __forceinline__ void xgt_gemm(const float *__restrict__ A,
                                                const float *__restrict__ B,
                                                float *__restrict__ C, int M, int N, int K)
{
    const xgt_store_epi<FORM, TM, TN> st = { C, M, N };

    xgt_gemm_epi<FORM, BM, BN, TM, TN>(A, B, M, N, K, st);
}

#undef XGT_MUT

#endif /* KUDA_SIM */

#endif /* KUDA_X_GEMM_TILE_H */
