/*
 * llm_x_mv.inc - EXPERIMENTAL adapters that run the ops_x kernels x_q4k_mv,
 * x_q6k_mv (kuda/experimental/ops/x_q4k_mv.cu, x_q6k_mv.cu) and x_argmax
 * (x_argmax.cu) in place of the stable packed GEMVs and argmax_f32, and
 * x_xquant + x_q4k_gemm / x_q6k_gemm in the multi-column slots q4k_gemm /
 * q6k_gemm that the stable module leaves empty (end of file).
 *
 * NOT a stand-alone source: #included at the end of llm_hook.inc (its table
 * of built-in adapters holds forward declarations; unity-TU hygiene as
 * there: no system headers, names start with llmx_).  Opt-in only, through
 *   LLM_EXT_SUBST=q4k_gemvr=x_q4k_mv,q6k_gemvr=x_q6k_mv,
 *                 q4k_gemv3r=x_q4k_mv,q6k_gemv3r=x_q6k_mv,
 *                 q4q6k_gemv3r=x_q4k_mv,argmax_f32=x_argmax
 * (any subset) or llm_ext_subst() from inside the unity unit.
 *
 * Launch shape (GEMVs): block 128 (four worker warps), ks warps per 16-row
 * group (split-K), grid = min(tiles, C) with C = SMs x occupancy of the
 * kernel at 128 threads and tiles = ceil(groups / (4 / ks)).  ks (1, 2 or
 * 4, never more than the super-blocks per row nb) minimises a warp's
 * critical path ceil(tiles / C) * ceil(nb / ks) (rounds of tiles times the
 * super-blocks of one tile); on a tie a slice that fits the warp's digit
 * slots (Q4_K 4, Q6_K 2: x is quantized once per warp, not per tile), then
 * the fewest rounds, then the larger split.  Two splits with the same path
 * occupy the same share of the C slots over time (tiles * (nb / ks) is
 * constant), so a partial last round costs nothing the other split saves:
 * the 8B q/k/v launch (384 groups, nb 16, C 340) keeps ks = 4 (two rounds
 * of 4 super-blocks, digits cached) rather than ks = 2 (one round of 8,
 * uncached).  N = 2048 still fills only 128 CTAs (ks = 4 is the most warps
 * per group; there is no split across CTAs).  The kernel is correct for any grid; the choice only moves the
 * work.  It is a model, not a measurement (待 RTX 5090 實測).
 *
 * Named options (read at every launch; environment of the process):
 *   LLM_EXT_MV_KS=1|2|4      fixed split instead of the rule above;
 *   LLM_EXT_MV3=fused|split  q4k_gemv3r / q6k_gemv3r: one launch with all
 *                            three matrices (fused, the default: the most
 *                            groups per launch) or one launch per matrix,
 *                            each with its own split and grid (split: the
 *                            first ones are launched by the adapter, the
 *                            last one is the hook's launch).
 * Stable launches whose geometry the hook keeps (q4q6k_gemv3r is 'fixed';
 * q6k_gemvr launched 2-D for 144..256 groups) cannot be re-gridded, and
 * that geometry (48 or 32 CTAs on an 8B model) would leave most of the 170
 * SMs idle.  For them the adapter launches the work itself (q4q6k_gemv3r:
 * x_q4k_mv for the Q4_K matrices and x_q6k_mv for the Q6_K one) and the
 * hook's launch is x_q4k_mv / x_q6k_mv with N = 0, which returns at once:
 * one empty launch more per call.  The census records the adapter's own
 * launches too (no scalars), so the totals stay right.
 *
 * The argmax adapter launches x_argmax with block 256 and
 * grid = min(ceil(n / 2048), C); its two words of state are the hook's
 * zeroed scratch, reset by the kernel after every launch.
 *
 * Declined (LLM_EXT_ADAPT_STABLE): K not a positive multiple of 256, an
 * unaligned W or x (16 bytes), N < 1 everywhere.  The fused argmax of the
 * GEMVs (amx) is not used here: the engine reads the logits after the head
 * (sampling, soft-cap); a driver that owns the step can pass amx itself.
 *
 * Results: not bit-identical to the stable kernels (another fixed-point
 * rounding of x and another summation order), both within the derived
 * bounds of kuda/experimental/ops/tests/test_x_mv_emu.cpp; x_argmax is
 * exact.  Speed on the card: 待 RTX 5090 實測.
 */

static int llmx_mv_occ_cache[3] = { 0, 0, 0 };   /* x_q4k_mv, x_q6k_mv, x_argmax */
static unsigned llmx_mv_gen;                      /* llmx_load_gen of the cache */

static const char *llmx_mv_env(const char *name)
{
    const char *e = getenv(name);
    return e && *e ? e : NULL;
}

/* CTA slots of one kernel: SMs x occupancy (both at least 1) */
static int llmx_mv_slots(CUfunction f, int kind, int block)
{
    if (llmx_mv_gen != llmx_load_gen) {   /* a new load: ask again */
        llmx_mv_gen = llmx_load_gen;
        llmx_mv_occ_cache[0] = llmx_mv_occ_cache[1] = llmx_mv_occ_cache[2] = 0;
    }
    int sms = llmx_dev_sms();
    if (sms < 1)
        sms = 1;
    if (llmx_mv_occ_cache[kind] <= 0) {
        int occ = 0;
        if (kuOccupancyMaxActiveBlocksPerMultiprocessor(&occ, f, block, 0) != KUDA_SUCCESS ||
            occ < 1)
            occ = 1;
        llmx_mv_occ_cache[kind] = occ;
    }
    return sms * llmx_mv_occ_cache[kind];
}

/* digit slots per warp of x_q4k_mv / x_q6k_mv (X4_NSLOT, X6_NSLOT): a
 * slice of at most that many super-blocks keeps its digits across tiles */
static const int llmx_mv_nslot[2] = { 4, 2 };

/* split and grid for Gt groups of nb super-blocks */
static void llmx_mv_plan(CUfunction f, int kind, int Gt, int nb, int *ks, unsigned *grid)
{
    int C = llmx_mv_slots(f, kind, 128);
    int k = 0;
    const char *e = llmx_mv_env("LLM_EXT_MV_KS");
    if (e && (e[0] == '1' || e[0] == '2' || e[0] == '4') && !e[1])
        k = e[0] - '0';
    if (!k) {
        /* the critical path of a warp: rounds = ceil(tiles / C) tiles of
         * ceil(nb / ks) super-blocks each.  Take the split with the
         * shortest path; on a tie a slice short enough to keep its digits
         * (x quantized once per warp), then the fewest rounds, then the
         * larger split */
        long long best = -1, best_r = 0;
        int best_c = 0;
        for (int c = 1; c <= 4; c <<= 1) {
            if (c > 1 && nb < c)
                break;
            long long tl = ((long long)Gt + 4 / c - 1) / (4 / c);
            long long r = (tl + C - 1) / C;
            long long path = r * (long long)((nb + c - 1) / c);
            int cache = (nb + c - 1) / c <= llmx_mv_nslot[kind & 1];
            int better = best < 0 || path < best || (path == best && cache > best_c) ||
                         (path == best && cache == best_c && r <= best_r);
            if (better) {
                best = path;
                best_r = r;
                best_c = cache;
                k = c;
            }
        }
        if (!k)
            k = 1;
    }
    while (k > 1 && nb < k)
        k >>= 1;
    long long tiles = ((long long)Gt + 4 / k - 1) / (4 / k);
    *ks = k;
    *grid = (unsigned)(tiles < C ? (tiles > 0 ? tiles : 1) : C);
}

/* one launch of x_q4k_mv / x_q6k_mv, parameters in *P */
typedef struct {
    CUdeviceptr W[3], y[3];
    int N[3];
    CUdeviceptr x;
    int K, ks, row0;
    CUdeviceptr amx;
    int fin;
    void *pv[15];
} llmx_mv_args;

static void llmx_mv_bind(llmx_mv_args *P)
{
    void **v = P->pv;
    v[0] = &P->W[0];
    v[1] = &P->y[0];
    v[2] = &P->N[0];
    v[3] = &P->W[1];
    v[4] = &P->y[1];
    v[5] = &P->N[1];
    v[6] = &P->W[2];
    v[7] = &P->y[2];
    v[8] = &P->N[2];
    v[9] = &P->x;
    v[10] = &P->K;
    v[11] = &P->ks;
    v[12] = &P->row0;
    v[13] = &P->amx;
    v[14] = &P->fin;
}

static int llmx_mv_groups(const llmx_mv_args *P)
{
    int g = 0;
    for (int m = 0; m < 3; m++)
        if (P->N[m] > 0)
            g += (P->N[m] + 15) / 16;
    return g;
}

/* fills a launch for matrices W[a..b) of (W,y,N) lists */
static void llmx_mv_fill(llmx_mv_args *P, const CUdeviceptr *W, const CUdeviceptr *y,
                         const int *N, int a, int b, CUdeviceptr x, int K)
{
    for (int m = 0; m < 3; m++) {
        int src = a + m;
        int on = src < b;
        P->W[m] = on ? W[src] : 0;
        P->y[m] = on ? y[src] : 0;
        P->N[m] = on && N[src] > 0 ? N[src] : 0;
    }
    P->x = x;
    P->K = K;
    P->ks = 4;
    P->row0 = 0;
    P->amx = 0;
    P->fin = 0;
    llmx_mv_bind(P);
}

/* the adapter's own launch (census: no scalars) */
static int llmx_mv_direct(const char *slot, const char *xname, CUfunction f, int kind,
                          llmx_mv_args *P)
{
    unsigned g[3] = { 1, 1, 1 }, b[3] = { 128, 1, 1 };
    int Gt = llmx_mv_groups(P);
    if (Gt == 0)
        return 0;
    llmx_mv_plan(f, kind, Gt, P->K / 256, &P->ks, &g[0]);
    double ms = 0;
    CUresult r = llmx_do_launch(f, g, b, 0, stream, P->pv, NULL, &ms);
    if (llmx_cen_on)
        llmx_cen_record(slot, xname, NULL, g, b, 0, g, b, NULL, (int)r, ms);
    return r == KUDA_SUCCESS ? 0 : -1;
}

static int llmx_mv_ok(CUdeviceptr W, CUdeviceptr x, int N, int K)
{
    return N < 1 || (K > 0 && (K & 255) == 0 && ((W | x) & 15) == 0);
}

/* hands the hook's launch to L: P with its plan, or a no-op (N = 0) */
static int llmx_mv_hand(llm_ext_launch *L, llmx_mv_args *P, int kind, int noop)
{
    if (noop) {
        P->N[0] = P->N[1] = P->N[2] = 0;
    } else {
        llmx_mv_plan(L->f, kind, llmx_mv_groups(P), P->K / 256, &P->ks, &L->grid[0]);
        L->grid[1] = L->grid[2] = 1;
        L->block[0] = 128;
        L->block[1] = L->block[2] = 1;
        L->shmem = 0;
    }
    L->params = P->pv;
    return LLM_EXT_ADAPT_LAUNCH;
}

static llmx_mv_args llmx_mv_last;   /* the hook launches right after the adapter returns */

/* q4k_gemvr / q6k_gemvr (W, x, y, N, K) */
static int llmx_mv_adapter(llm_ext_launch *L)
{
    void **pp = L->params;
    if (!pp)
        return -1;
    int kind = strcmp(L->xname, "x_q6k_mv") == 0 ? 1 : 0;
    CUdeviceptr W = *(CUdeviceptr *)pp[0], x = *(CUdeviceptr *)pp[1], y = *(CUdeviceptr *)pp[2];
    int N = *(int *)pp[3], K = *(int *)pp[4];
    if (N < 1 || !llmx_mv_ok(W, x, N, K))
        return LLM_EXT_ADAPT_STABLE;
    llmx_mv_args *P = &llmx_mv_last;
    llmx_mv_fill(P, &W, &y, &N, 0, 1, x, K);
    int fixed = L->grid[1] > 1 || L->grid[2] > 1;   /* q6k_gemvr's 2-D split-K launch */
    if (fixed) {
        if (llmx_mv_direct(L->name, L->xname, L->f, kind, P) != 0)
            return -1;
        return llmx_mv_hand(L, P, kind, 1);
    }
    return llmx_mv_hand(L, P, kind, 0);
}

/* q4k_gemv3r / q6k_gemv3r (W0,Y0,N0, W1,Y1,N1, W2,Y2,N2, x, K) */
static int llmx_mv3_adapter(llm_ext_launch *L)
{
    void **pp = L->params;
    if (!pp)
        return -1;
    int kind = strcmp(L->xname, "x_q6k_mv") == 0 ? 1 : 0;
    CUdeviceptr W[3], Y[3];
    int N[3];
    for (int m = 0; m < 3; m++) {
        W[m] = *(CUdeviceptr *)pp[3 * m];
        Y[m] = *(CUdeviceptr *)pp[3 * m + 1];
        N[m] = *(int *)pp[3 * m + 2];
    }
    CUdeviceptr x = *(CUdeviceptr *)pp[9];
    int K = *(int *)pp[10];
    int any = 0;
    for (int m = 0; m < 3; m++) {
        if (!llmx_mv_ok(W[m], x, N[m], K))
            return LLM_EXT_ADAPT_STABLE;
        any |= N[m] > 0;
    }
    if (!any)
        return LLM_EXT_ADAPT_STABLE;
    llmx_mv_args *P = &llmx_mv_last;
    const char *mode = llmx_mv_env("LLM_EXT_MV3");
    if (mode && strcmp(mode, "split") == 0) {
        int last = 2;
        while (last > 0 && N[last] < 1)
            last--;
        for (int m = 0; m < last; m++) {
            llmx_mv_args D;
            llmx_mv_fill(&D, W, Y, N, m, m + 1, x, K);
            if (llmx_mv_direct(L->name, L->xname, L->f, kind, &D) != 0)
                return -1;
        }
        llmx_mv_fill(P, W, Y, N, last, last + 1, x, K);
        return llmx_mv_hand(L, P, kind, 0);
    }
    llmx_mv_fill(P, W, Y, N, 0, 3, x, K);
    return llmx_mv_hand(L, P, kind, 0);
}

/* q4q6k_gemv3r: Q4_K W0, W1 and Q6_K W2 ('fixed' geometry, see the top) */
static int llmx_mv46_adapter(llm_ext_launch *L)
{
    void **pp = L->params;
    if (!pp || strcmp(L->xname, "x_q4k_mv") != 0)
        return -1;
    CUdeviceptr W[3], Y[3];
    int N[3];
    for (int m = 0; m < 3; m++) {
        W[m] = *(CUdeviceptr *)pp[3 * m];
        Y[m] = *(CUdeviceptr *)pp[3 * m + 1];
        N[m] = *(int *)pp[3 * m + 2];
    }
    CUdeviceptr x = *(CUdeviceptr *)pp[9];
    int K = *(int *)pp[10];
    for (int m = 0; m < 3; m++)
        if (!llmx_mv_ok(W[m], x, N[m], K))
            return LLM_EXT_ADAPT_STABLE;
    CUfunction f6 = NULL;
    if (N[2] > 0 && (!llmx_xmod || kuModuleGetFunction(&f6, llmx_xmod, "x_q6k_mv") != KUDA_SUCCESS ||
                     !f6))
        return LLM_EXT_ADAPT_STABLE;
    llmx_mv_args D;
    llmx_mv_fill(&D, W, Y, N, 0, 2, x, K);
    if (llmx_mv_direct(L->name, L->xname, L->f, 0, &D) != 0)
        return -1;
    if (N[2] > 0) {
        llmx_mv_fill(&D, W, Y, N, 2, 3, x, K);
        if (llmx_mv_direct(L->name, "x_q6k_mv", f6, 1, &D) != 0)
            return -1;
    }
    llmx_mv_args *P = &llmx_mv_last;
    llmx_mv_fill(P, W, Y, N, 0, 0, x, K);
    return llmx_mv_hand(L, P, 0, 1);
}

/* argmax_f32 (x, n, out) + the scratch words */
static struct {
    CUdeviceptr x, out, ws;
    int n;
} llmx_am_args;

static int llmx_argmax_adapter(llm_ext_launch *L)
{
    void **pp = L->params;
    if (!pp)
        return -1;
    if (L->scratch_bytes < 16) {
        L->scratch_need = 16;
        return LLM_EXT_ADAPT_LAUNCH;   /* the hook grows the scratch and asks again */
    }
    llmx_am_args.x = *(CUdeviceptr *)pp[0];
    llmx_am_args.n = *(int *)pp[1];
    llmx_am_args.out = *(CUdeviceptr *)pp[2];
    llmx_am_args.ws = L->scratch;
    int C = llmx_mv_slots(L->f, 2, 256);
    long long g = ((long long)(llmx_am_args.n > 0 ? llmx_am_args.n : 1) + 2047) / 2048;
    L->grid[0] = (unsigned)(g < C ? g : C);
    L->grid[1] = L->grid[2] = 1;
    L->block[0] = 256;
    L->block[1] = L->block[2] = 1;
    L->shmem = 0;
    L->pv[0] = &llmx_am_args.x;
    L->pv[1] = &llmx_am_args.n;
    L->pv[2] = &llmx_am_args.out;
    L->pv[3] = &llmx_am_args.ws;
    L->params = L->pv;
    return LLM_EXT_ADAPT_LAUNCH;
}

/* ---- q4k_gemm / q6k_gemm: x_xquant + x_q4k_gemm / x_q6k_gemm -----------
 * The engine's multi-column slot (W, x, y, T, N, K) of llm.c w_gemvN: T
 * columns of x (column t at x + t K) against one weight, y column t at
 * y + t N.  The stable module has no kernel behind it, so the hook hands
 * the slot out only when these adapters run it: opt-in only
 * (LLM_EXT_X_GEMM=1 or LLM_EXT_SUBST=q4k_gemm=x_q4k_gemm,q6k_gemm=x_q6k_gemm;
 * LLM_X5090 does not turn it on).  Once both handles exist the engine
 * raises its prefill column count from 8 to 128 on non-gemma4 models with
 * n_embd > 512 (32 on gemma4) and sizes its scratch for that at load
 * (llm.c llm_load and the prefill loop; read only).
 *
 * At lookup (llmx_getfn_hook) the slot is handed out only when the stable
 * packed GEMVs exist (q4k_gemvr, q4k_gemv3r, q4k_rowr, q6k_gemvr,
 * q6k_gemv3r, q6k_rowr resolved: the engine then repacks every Q4_K and
 * Q6_K weight, llm.c q4_packed / q6_packed, and never uses the padded
 * Q6_K layout), so the weights the slot sees are always packed.
 *
 * Per launch: the digits of the T columns go to the slot's scratch
 * (T * K / 256 * 1280 bytes, grown by the hook; about 9 MB for T = 128,
 * K = 14336) by one launch of x_xquant (the adapter's own launch, block
 * 128, grid min(ceil(T nb / 4), C)), then the hook's launch is
 * x_q4k_gemm / x_q6k_gemm, block 128, with the split ks and the grid of
 * llmx_gemm_plan.  Column t of the result is bit for bit x_q4k_mv's /
 * x_q6k_mv's on column t at that ks (GPU bodies under emulation,
 * kuda/experimental/ops/tests/test_x_gemm_emu.cpp); on the sim the twins
 * run the stable twins' order per column.
 *
 * T = 2 and T = 3 (the verify steps of speculative decoding, and the
 * last few columns of a prompt) run the stable packed kernel that w_gemvN
 * picks without the slot (q4k_gemv2r / q4k_gemvc3r, q6k_gemv2r /
 * q6k_gemvc3r; the stable handle also when one is substituted), launched
 * by the adapter with w_gemvN's geometry, and the hook gets an empty
 * launch: the multi-column kernels always compute XGM_TB = 8 columns per
 * unit, so they would waste 3/4 (5/8) of the work there, and decode keeps
 * the numerics of the stable path.  LLM_EXT_X_GEMM_SMALL=1 hands those
 * launches to the multi-column kernels as well (for the A/B on the card;
 * 待 RTX 5090 實測).
 *
 * A launch the kernels cannot take (K not a positive multiple of 256, W or
 * x not 16-byte aligned, no x_xquant in the module) runs the
 * stable packed GEMV (q4k_gemvr / q6k_gemvr, the stable handle also when
 * LLM_EXT_X_MV substitutes it) once per column, 1-D, as llm.c w_gemv does
 * for an unaligned x, and hands the hook an empty launch (N = 0).  A failed
 * launch of x_xquant, x_q4k_gemm or x_q6k_gemm and a scratch the hook
 * cannot allocate have no way back: the error goes to the engine.  Speed on the card: 待 RTX 5090 實測. */

/* the packed layout is certain (see above); *why says why not */
static int llmx_gemm_ready(const char **why)
{
    if (f_q4k_gemvr && f_q4k_gemv3r && f_q4k_rowr && f_q6k_gemvr && f_q6k_gemv3r && f_q6k_rowr)
        return 1;
    *why = "穩定版模組沒有 packed 版面的 GEMV（q4k_gemvr、q4k_gemv3r、q4k_rowr、q6k_gemvr、"
           "q6k_gemv3r、q6k_rowr），多欄核心只讀 packed 版面";
    return 0;
}

static struct {
    CUdeviceptr W, x, dig, y;
    int T, N, K, ks;
    void *pv[8];
} llmx_gm_args;
static CUfunction llmx_gm_quant;      /* x_xquant of this load */
static unsigned llmx_gm_gen;
static int llmx_gm_occ[3];            /* x_q4k_gemm, x_q6k_gemm, x_xquant */
static int llmx_gm_small_on;          /* LLM_EXT_X_GEMM_SMALL=1 of this load */

static int llmx_gm_slots(CUfunction f, int kind)
{
    if (llmx_gm_gen != llmx_load_gen) {
        llmx_gm_gen = llmx_load_gen;
        llmx_gm_occ[0] = llmx_gm_occ[1] = llmx_gm_occ[2] = 0;
        llmx_gm_quant = NULL;
        llmx_gm_small_on = llmx_env01("LLM_EXT_X_GEMM_SMALL") == 1;
        if (llmx_xmod && (kuModuleGetFunction(&llmx_gm_quant, llmx_xmod, "x_xquant") !=
                              KUDA_SUCCESS))
            llmx_gm_quant = NULL;
    }
    int sms = llmx_dev_sms();
    if (sms < 1)
        sms = 1;
    if (!f)
        return sms;
    if (llmx_gm_occ[kind] <= 0) {
        int occ = 0;
        if (kuOccupancyMaxActiveBlocksPerMultiprocessor(&occ, f, 128, 0) != KUDA_SUCCESS || occ < 1)
            occ = 1;
        llmx_gm_occ[kind] = occ;
    }
    return sms * llmx_gm_occ[kind];
}

/* split and grid: the shortest critical path of a warp,
 * ceil(units / C) rounds of ceil(nb / ks) items, units =
 * ceil(groups / (4 / ks)) * ceil(T / 8); on a tie the smaller split (fewer
 * barriers per unit).  LLM_EXT_MV_KS=1|2|4 fixes the split, as for the
 * GEMVs.  A model, not a measurement (待 RTX 5090 實測). */
static void llmx_gemm_plan(CUfunction f, int kind, int Gt, int nb, int T, int *ks,
                           unsigned *grid)
{
    int C = llmx_gm_slots(f, kind);
    long long ntb = (T + 7) / 8;
    int k = 0;
    const char *e = llmx_mv_env("LLM_EXT_MV_KS");
    if (e && (e[0] == '1' || e[0] == '2' || e[0] == '4') && !e[1])
        k = e[0] - '0';
    if (!k) {
        long long best = -1;
        for (int c = 1; c <= 4; c <<= 1) {
            if (c > 1 && nb < c)
                break;
            long long units = ((long long)Gt + 4 / c - 1) / (4 / c) * ntb;
            long long path = (units + C - 1) / C * (long long)((nb + c - 1) / c);
            if (best < 0 || path < best) {
                best = path;
                k = c;
            }
        }
        if (!k)
            k = 1;
    }
    while (k > 1 && nb < k)
        k >>= 1;
    long long units = ((long long)Gt + 4 / k - 1) / (4 / k) * ntb;
    *ks = k;
    *grid = (unsigned)(units < C ? (units > 0 ? units : 1) : C);
}

/* the stable packed GEMV once per column (the declined case) */
static int llmx_gemm_percol(int kind, CUdeviceptr W, CUdeviceptr x, CUdeviceptr y, int T, int N,
                            int K)
{
    CUfunction f = kind ? f_q6k_gemvr : f_q4k_gemvr;
    llmx_sub *ps = llmx_proxy_sub(f);
    if (ps)
        f = ps->sf;
    if (!f)
        return -1;
    int block = launch_block_max < 512 ? launch_block_max : 512;
    int wbytes = kind ? 3360 : 2304;
    for (int t = 0; t < T; t++) {
        CUdeviceptr xt = x + (size_t)t * K * 4;
        /* q4k_gemvr keeps to its tested row range (llm.c w_gemv) */
        int chunk = !kind && N > 65536 ? 65536 : N;
        for (int row = 0; row < N; row += chunk) {
            int nr = N - row < chunk ? N - row : chunk;
            CUdeviceptr wr = W + (size_t)(row / 16) * (K / 256) * wbytes;
            CUdeviceptr yr = y + ((size_t)t * N + row) * 4;
            int warps = (nr + 15) / 16;
            if (warps > gemv_warp_cap)
                warps = gemv_warp_cap;
            int b = !kind && nr == 2048 && K <= 2048 ? q4_small_block : block;
            if (b > launch_block_max)
                b = launch_block_max;
            void *p[5] = { &wr, &xt, &yr, &nr, &K };
            unsigned g[3] = { (unsigned)((warps * 32 + b - 1) / b), 1, 1 };
            unsigned bl[3] = { (unsigned)b, 1, 1 };
            double ms = 0;
            if (llmx_do_launch(f, g, bl, 0, stream, p, NULL, &ms) != KUDA_SUCCESS)
                return -1;
            if (llmx_cen_on)
                llmx_cen_record(kind ? "q6k_gemvr" : "q4k_gemvr", NULL, NULL, g, bl, 0, g, bl,
                                NULL, 0, ms);
        }
    }
    return 0;
}

/* T = 2 or 3: the stable packed kernel llm.c w_gemvN would pick without
 * the slot (q4k_gemv2r / q4k_gemvc3r, q6k_gemv2r / q6k_gemvc3r), launched
 * with w_gemvN's geometry.  0 done, 1 not handled here, -1 launch failed. */
static int llmx_gemm_small(int kind, CUdeviceptr W, CUdeviceptr x, CUdeviceptr y, int T, int N,
                           int K)
{
    if ((T != 2 && T != 3) || N <= 0 || !(kind ? q6_packed : q4_packed) || llmx_gm_small_on)
        return 1;
    CUfunction f = kind ? (T == 2 ? f_q6k_gemv2r : f_q6k_gemvc3r)
                        : (T == 2 ? f_q4k_gemv2r : f_q4k_gemvc3r);
    llmx_sub *ps = llmx_proxy_sub(f);
    if (ps)
        f = ps->sf;
    if (!f)
        return 1;
    int warps = (N + 15) / 16;
    if (warps > gemv_mx_warp_cap)
        warps = gemv_mx_warp_cap;
    int b = warps == 128 && !kind ? 512 : 256;
    if (b > launch_block_max)
        b = launch_block_max;
    void *p[5] = { &W, &x, &y, &N, &K };
    unsigned g[3] = { (unsigned)((warps * 32 + b - 1) / b), 1, 1 };
    unsigned bl[3] = { (unsigned)b, 1, 1 };
    double ms = 0;
    CUresult r = llmx_do_launch(f, g, bl, 0, stream, p, NULL, &ms);
    if (llmx_cen_on)
        llmx_cen_record(kind ? (T == 2 ? "q6k_gemv2r" : "q6k_gemvc3r")
                             : (T == 2 ? "q4k_gemv2r" : "q4k_gemvc3r"),
                        NULL, NULL, g, bl, 0, g, bl, NULL, (int)r, ms);
    return r == KUDA_SUCCESS ? 0 : -1;
}

/* q4k_gemm / q6k_gemm (W, x, y, T, N, K) */
static int llmx_gemm_adapter(llm_ext_launch *L)
{
    void **pp = L->params;
    if (!pp)
        return -1;
    int kind = strcmp(L->xname, "x_q6k_gemm") == 0 ? 1 : 0;
    CUdeviceptr W = *(CUdeviceptr *)pp[0], x = *(CUdeviceptr *)pp[1], y = *(CUdeviceptr *)pp[2];
    int T = *(int *)pp[3], N = *(int *)pp[4], K = *(int *)pp[5];
    llmx_gm_slots(NULL, 0);   /* per-load refresh (x_xquant handle) */
    int nb = K > 0 ? K / 256 : 0;
    int small = llmx_gemm_small(kind, W, x, y, T, N, K);
    if (small < 0)
        return -1;
    int fits = small && T > 0 && N > 0 && K > 0 && (K & 255) == 0 && ((W | x) & 15) == 0 &&
               llmx_gm_quant;
    size_t need = fits ? (size_t)T * nb * 1280 : 0;
    if (fits && L->scratch_bytes < need) {
        L->scratch_need = need;
        return LLM_EXT_ADAPT_LAUNCH;   /* the hook grows the scratch and asks again */
    }
    llmx_gm_args.W = W;
    llmx_gm_args.x = x;
    llmx_gm_args.y = y;
    llmx_gm_args.K = K;
    llmx_gm_args.dig = L->scratch;
    llmx_gm_args.T = T;
    llmx_gm_args.N = N;
    llmx_gm_args.ks = 1;
    void **v = llmx_gm_args.pv;
    v[0] = &llmx_gm_args.W;
    v[1] = &llmx_gm_args.x;
    v[2] = &llmx_gm_args.dig;
    v[3] = &llmx_gm_args.y;
    v[4] = &llmx_gm_args.T;
    v[5] = &llmx_gm_args.N;
    v[6] = &llmx_gm_args.K;
    v[7] = &llmx_gm_args.ks;
    L->grid[1] = L->grid[2] = 1;
    L->block[0] = 128;
    L->block[1] = L->block[2] = 1;
    L->shmem = 0;
    L->params = v;
    if (!fits) {
        if (small && T > 0 && N > 0 && llmx_gemm_percol(kind, W, x, y, T, N, K) != 0)
            return -1;
        llmx_gm_args.N = 0;     /* the hook's launch: returns at once */
        L->grid[0] = 1;
        return LLM_EXT_ADAPT_LAUNCH;
    }
    /* x_xquant: one warp per (column, super-block) */
    {
        CUdeviceptr dg = L->scratch;
        void *pq[4] = { &llmx_gm_args.x, &dg, &llmx_gm_args.T, &llmx_gm_args.K };
        long long items = (long long)T * nb;
        long long gq = (items + 3) / 4;
        int Cq = llmx_gm_slots(llmx_gm_quant, 2);
        unsigned g[3] = { (unsigned)(gq < Cq ? gq : Cq), 1, 1 }, b[3] = { 128, 1, 1 };
        double ms = 0;
        CUresult r = llmx_do_launch(llmx_gm_quant, g, b, 0, stream, pq, NULL, &ms);
        if (llmx_cen_on)
            llmx_cen_record(L->name, "x_xquant", NULL, g, b, 0, g, b, NULL, (int)r, ms);
        if (r != KUDA_SUCCESS)
            return -1;
    }
    llmx_gemm_plan(L->f, kind, (N + 15) / 16, nb, T, &llmx_gm_args.ks, &L->grid[0]);
    return LLM_EXT_ADAPT_LAUNCH;
}
