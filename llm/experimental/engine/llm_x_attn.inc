/*
 * llm_x_attn.inc - EXPERIMENTAL adapter that runs the ops_x kernel
 * x_attn_split (kuda/experimental/ops/x_attn_split.cu) in place of the
 * stable decode attention kernels attention_decode_gqa3, _gqa3_hd64 and
 * _gqa2 (same ten parameters: q, Kc, Vc, out, heads, kv, hd, plen, ctx_max,
 * scale).
 *
 * NOT a stand-alone source: #included at the end of llm_hook.inc (its table
 * of built-in adapters holds a forward declaration; unity-TU hygiene as there: no system headers, names
 * start with llmx_).  Opt-in only, through
 *   LLM_EXT_SUBST=attention_decode_gqa3=x_attn_split
 *   (and/or attention_decode_gqa3_hd64=x_attn_split,
 *    attention_decode_gqa2=x_attn_split)
 * or llm_ext_subst() with llmx_attn_adapter from inside the unity unit.
 *
 * Launch it chooses: grid kv_heads * nsplit, block 32 * NW, where
 *   nsplit = min(Smax, ceil(plen / MINPOS)),
 *   Smax = floor(occ * SMs / kv_heads) capped to 1..64 (occ: resident CTAs
 *   of x_attn_split per SM at 32 * NW threads, from the driver's occupancy
 *   query), so kv_heads * nsplit never exceeds one wave of resident CTAs
 *   (sm_120, 170 SMs, 2 CTAs per SM at 256 threads: kv 8 gives 42 splits,
 *   336 CTAs on 340 slots), MINPOS = 32 positions, NW = 8 warps.
 * Tuning knobs for the card (read again at every llm_load, kept by a load
 * generation counter of llm_hook.inc): LLM_X_ATTN_SPLITS=<1..64> (Smax),
 * LLM_X_ATTN_MINPOS=<1..65536>, LLM_X_ATTN_WARPS=<1..8>.  The defaults are a
 * model, not a measurement (待 RTX 5090 實測).
 *
 * Shapes the kernel does not take (G = heads / kv not in 1..8, hd not a
 * multiple of 4 or above 128, unaligned q/K/V, plen < 1) go to the stable
 * kernel (LLM_EXT_ADAPT_STABLE).  The workspace is the hook's scratch,
 * sized once for Smax splits at the first launch (about 4 * kv * Smax *
 * (G * hd + 2G) bytes, 0.7 MB for an 8B model on 170 SMs).  Its ticket
 * counters start at 0 (the hook zeroes new scratch) and every merging CTA
 * resets its own, so no memset is needed between launches or graph
 * replays.
 *
 * The output is NOT bit-identical to the stable kernels (another summation
 * order and the kernel's own exp); both are within fp32 rounding of exact
 * attention.  Speed on the card: 待 RTX 5090 實測.
 */

static int llmx_attn_nsplit;          /* appended parameters: live during the launch */
static CUdeviceptr llmx_attn_pdev;    /* 0: plen from the argument */
static unsigned llmx_attn_gen;       /* llmx_load_gen of the knobs below */
static int llmx_attn_smax_env, llmx_attn_minpos = 32, llmx_attn_warps = 8;
static int llmx_attn_occ;            /* CTAs per SM (0: not asked this load) */

static int llmx_attn_env(const char *name, int def, int lo, int hi)
{
    const char *e = getenv(name);
    if (!e || !*e)
        return def;
    char *end = NULL;
    long v = strtol(e, &end, 10);
    if (!end || *end || v < lo || v > hi) {
        printf("llm_ext：%s=%s 超出範圍 %d..%d，用預設值\n", name, e, lo, hi);
        return def;
    }
    return (int)v;
}

/* bytes of workspace for nsplit splits (layout in x_attn_split.cu) */
static size_t llmx_attn_ws_bytes(int kv, int G, int hd, int nsplit)
{
    size_t R = (size_t)G * (size_t)hd + (size_t)((2 * G + 3) & ~3);
    return 4 * ((size_t)((kv + 3) & ~3) + (size_t)kv * (size_t)nsplit * R);
}

static int llmx_attn_adapter(llm_ext_launch *L)
{
    void **pp = L->params;
    if (!pp)
        return -1;
    CUdeviceptr q = *(CUdeviceptr *)pp[0], K = *(CUdeviceptr *)pp[1], V = *(CUdeviceptr *)pp[2];
    int heads = *(int *)pp[4], kv = *(int *)pp[5], hd = *(int *)pp[6], plen = *(int *)pp[7];
    if (kv <= 0 || heads <= 0 || heads % kv != 0 || heads / kv > 8 || hd < 4 || hd > 128 ||
        (hd & 3) != 0 || plen < 1 || ((q | K | V) & 15) != 0)
        return LLM_EXT_ADAPT_STABLE;
    /* a new load (llmx_load_gen moved) reads the knobs again */
    if (llmx_attn_gen != llmx_load_gen) {
        llmx_attn_gen = llmx_load_gen;
        llmx_attn_smax_env = llmx_attn_env("LLM_X_ATTN_SPLITS", 0, 1, 64);
        llmx_attn_minpos = llmx_attn_env("LLM_X_ATTN_MINPOS", 32, 1, 65536);
        llmx_attn_warps = llmx_attn_env("LLM_X_ATTN_WARPS", 8, 1, 8);
        llmx_attn_occ = 0;
    }
    int G = heads / kv;
    int sms = llmx_dev_sms();
    if (sms < 1)
        sms = 1;
    if (llmx_attn_occ <= 0) {
        int occ = 0;
        if (kuOccupancyMaxActiveBlocksPerMultiprocessor(&occ, L->f, 32 * llmx_attn_warps, 0) !=
                KUDA_SUCCESS ||
            occ < 1)
            occ = 1;
        llmx_attn_occ = occ;
    }
    int smax = llmx_attn_smax_env;
    if (smax <= 0)
        smax = (int)(((long long)llmx_attn_occ * sms) / kv);   /* one wave: floor */
    if (smax < 1)
        smax = 1;
    if (smax > 64)
        smax = 64;
    int ns = plen / llmx_attn_minpos + (plen % llmx_attn_minpos != 0);
    if (ns > smax)
        ns = smax;
    if (ns < 1)
        ns = 1;
    /* sized for smax at the first launch (position 0 of the first step),
     * so neither a growing context nor a later graph capture regrows it
     * (growing synchronizes the stream) */
    size_t need = llmx_attn_ws_bytes(kv, G, hd, smax);
    if (L->scratch_bytes < need) {
        L->scratch_need = need;
        return LLM_EXT_ADAPT_LAUNCH;   /* the hook grows it and asks again */
    }
    llmx_attn_nsplit = ns;
    llmx_attn_pdev = 0;
    L->grid[0] = (unsigned)(kv * ns);
    L->grid[1] = L->grid[2] = 1;
    L->block[0] = (unsigned)(32 * llmx_attn_warps);
    L->block[1] = L->block[2] = 1;
    L->shmem = 0;
    for (int i = 0; i < 10; i++)
        L->pv[i] = pp[i];
    L->pv[10] = &L->scratch;
    L->pv[11] = &llmx_attn_nsplit;
    L->pv[12] = &llmx_attn_pdev;
    L->params = L->pv;
    return LLM_EXT_ADAPT_LAUNCH;
}
