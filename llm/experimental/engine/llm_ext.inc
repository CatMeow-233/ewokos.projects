/*
 * llm_ext.inc - EXPERIMENTAL engine extension surface (llm_ext.h).
 *
 * This file is NOT a stand-alone source: it is #included by llm_ext_unit.c
 * right after the unmodified libs/engine/src/llm.c, so it sees the engine's
 * file-scope statics (E, e_loaded, ad, cfg, gguf, w_emb, w_output, dxn,
 * stream, ctx_handle, gpu_greedy, ...).  If upstream renames one of them only
 * the experimental build breaks, at compile time.
 *
 * Unity-TU hygiene:
 *   - no system headers here: everything needed is already included by
 *     llm.c (in particular never <unistd.h>: its dup() clashes with the
 *     engine's static `dup` buffer);
 *   - the engine's CHECK macro exits the process, so it is not used; device
 *     errors are reported as -1 instead.  CHECK is not redefined either;
 *   - every name defined here starts with llm_ext_ / ext_ so nothing shadows
 *     an engine static.
 *
 * Rules (DESIGN 2.3):
 *   - llm_ext_hidden validates the token, refuses architectures outside an
 *     explicit allowlist (gemma4 and any architecture added by a later
 *     upstream merge default to unsupported), then goes through the PUBLIC
 *     llm_step(e, tok, pos, NULL) so its bounds check and any bookkeeping it
 *     does (upstream: caches_taken()) are kept.  With logits == NULL the
 *     default graph returns right after the final norm, which always writes
 *     dxn on the last layer.
 *   - head rows are read from the FILE bytes (gguf_tensor_read +
 *     ggml_dequantize), never through weight_host() (which caches the whole
 *     tensor and exits on error) and never with llm.c's row_bytes() (which
 *     describes the device layout, e.g. 4 B per BF16 element).
 *   - nothing here calls exit().
 */

#include "../include/llm_ext.h"

/* Architectures whose default decode graph leaves the final-normed hidden
 * state in dxn when llm_step() runs without logits.  Compared by strcmp on
 * the GGUF architecture name; keep in sync with llm_ext.h. */
static const char *const ext_arch_allow[] = {
    "llama", "mistral", "qwen2", "qwen3", "gemma", "gemma2", "phi3",
};

/* `e` must be the engine singleton returned by llm_load, still loaded. */
static int ext_live(const llm_engine *e)
{
    return e != NULL && e == &E && e_loaded && ad != NULL && cfg != NULL &&
           gguf != NULL;
}

static int ext_arch_ok(void)
{
    for (size_t i = 0; i < sizeof(ext_arch_allow) / sizeof(ext_arch_allow[0]);
         i++)
        if (strcmp(ad->arch, ext_arch_allow[i]) == 0)
            return 1;
    return 0;
}

/* LLM_Q4F re-quantizes tensors on upload and rewrites ti->type in place, so
 * the tensor info no longer describes the bytes in the file.  The engine
 * reads the variable at load time; it is checked here at call time (do not
 * change it while an engine is loaded). */
static int ext_q4f_active(void)
{
    const char *q4f = getenv("LLM_Q4F");
    return q4f != NULL && atoi(q4f) > 0;
}

/* Types ggml_dequantize (libs/gguf/src/dequant.c) can expand to f32. */
static int ext_type_ok(uint32_t t)
{
    switch (t) {
    case GGML_TYPE_F32:
    case GGML_TYPE_F16:
    case GGML_TYPE_BF16:
    case GGML_TYPE_Q4_0:
    case GGML_TYPE_Q8_0:
    case GGML_TYPE_Q4_K:
    case GGML_TYPE_Q5_K:
    case GGML_TYPE_Q6_K:
        return 1;
    default:
        return 0;
    }
}

/* The lm_head tensor exactly as the decode graph picks it (output.weight,
 * else the tied token_embd.weight), or NULL when its layout is not a plain
 * [n_vocab rows x n_embd cols] matrix of a dequantisable type. */
static const gguf_tensor_info *ext_head_ti(int *tied)
{
    const gguf_tensor_info *ti = w_output.ti ? w_output.ti : w_emb.ti;
    if (!ti)
        return NULL;
    if (ti->n_dims != 2 || ti->dims[0] == 0 || ti->dims[1] == 0)
        return NULL;
    if (cfg->n_embd <= 0 || cfg->n_vocab <= 0 ||
        ti->dims[0] != (uint64_t)cfg->n_embd ||
        ti->dims[1] != (uint64_t)cfg->n_vocab)
        return NULL;
    uint32_t bs = ggml_block_size(ti->type);
    if (!ext_type_ok(ti->type) || bs == 0 || ggml_type_size(ti->type) == 0 ||
        ti->dims[0] % bs != 0)
        return NULL;
    if (tied)
        *tied = w_output.ti == NULL;
    return ti;
}

int llm_ext_api_version(void)
{
    return LLM_EXT_API_VERSION;
}

int llm_ext_device(llm_engine *e, CUcontext *ctx, CUstream *strm)
{
    if (!ext_live(e) || !ctx || !strm)
        return -1;
    *ctx = ctx_handle;
    *strm = stream;
    return 0;
}

int llm_ext_head(llm_engine *e, llm_ext_head_info *info)
{
    if (!ext_live(e) || !info || ext_q4f_active())
        return -1;
    int tied = 0;
    const gguf_tensor_info *ti = ext_head_ti(&tied);
    if (!ti)
        return -1;
    info->name = ti->name;
    info->arch = ad->arch;
    info->ggml_type = ti->type;
    info->rows = ti->dims[1];
    info->cols = ti->dims[0];
    info->tied = tied;
    info->final_softcap = E.final_softcap;
    return 0;
}

/* Refusals (bad engine / range / layout / architecture) leave dst untouched;
 * after a read or dequantisation error dst may hold some complete rows. */
int llm_ext_head_rows_f32(llm_engine *e, uint64_t row0, uint64_t nrows,
                          float *dst)
{
    if (!ext_live(e) || !dst || !ext_arch_ok() || ext_q4f_active())
        return -1;
    const gguf_tensor_info *ti = ext_head_ti(NULL);
    if (!ti)
        return -1;
    uint64_t cols = ti->dims[0], rows = ti->dims[1];
    if (row0 > rows || nrows > rows - row0)
        return -1;
    if (nrows == 0)
        return 0;
    /* bytes of one row in the FILE: whole blocks (cols % bs == 0 checked) */
    uint64_t rb = cols / ggml_block_size(ti->type) * ggml_type_size(ti->type);
    uint8_t *buf = malloc((size_t)rb);
    if (!buf)
        return -1;
    int rc = 0;
    for (uint64_t r = 0; r < nrows; r++) {
        if (gguf_tensor_read(gguf, ti, (row0 + r) * rb, buf, rb) != 0 ||
            ggml_dequantize(ti->type, buf, dst + (size_t)(r * cols), cols) != 0) {
            rc = -1;
            break;
        }
    }
    free(buf);
    return rc;
}

int llm_ext_hidden(llm_engine *e, int tok, int pos, CUdeviceptr *h)
{
    if (!ext_live(e) || !h || !ext_arch_ok())
        return -1;
    /* llm_step does not check the token: emb_row would read past the table */
    if (tok < 0 || tok >= cfg->n_vocab)
        return -1;
    if (llm_step(e, tok, pos, NULL) != 0)
        return -1;
    /* the trunk was only queued: make dxn readable by any consumer (a copy
     * on another stream, the host) before handing it out */
    if (kuStreamSynchronize(stream) != KUDA_SUCCESS)
        return -1;
    *h = dxn;
    return 0;
}

void llm_ext_reset_decode_state(llm_engine *e)
{
    if (!ext_live(e))
        return;
    gpu_greedy = 0;
}

/* ------------------------------------------------------------------------
 * Launch profile (llm_ext.h).
 *
 * ext_prof_def holds what the engine had right after llm_load (taken by the
 * llm_load wrapper below); every llm_ext_profile call starts from it, so the
 * profile is a pure function of the flags.  Only statics the engine reads at
 * launch time are touched: warp caps and kernel pointers (NULL = the engine
 * takes its fallback path; the SPEC aliases point the plain multi-column
 * names at the packed "r" kernels, which the engine already uses for those
 * shapes whenever q4_packed / q6_packed hold).
 */
typedef struct {
    int valid;
    int gemv_warp_cap, gemv_mx_warp_cap;
    CUfunction q4k_gemv3r_rope, ffn_an, ffn_an_2560, gqa3, gqa3_hd64;
    CUfunction q4k_gemv2, q6k_gemv2, q4k_gemvc3, q6k_gemvc3;
} ext_prof_saved;
static ext_prof_saved ext_prof_def;
static unsigned ext_prof_flags;

static void ext_prof_snapshot(void)
{
    ext_prof_def.valid = 1;
    ext_prof_def.gemv_warp_cap = gemv_warp_cap;
    ext_prof_def.gemv_mx_warp_cap = gemv_mx_warp_cap;
    ext_prof_def.q4k_gemv3r_rope = f_q4k_gemv3r_rope;
    ext_prof_def.ffn_an = f_ffn_an;
    ext_prof_def.ffn_an_2560 = f_ffn_an_2560;
    ext_prof_def.gqa3 = f_gqa3;
    ext_prof_def.gqa3_hd64 = f_gqa3_hd64;
    ext_prof_def.q4k_gemv2 = f_q4k_gemv2;
    ext_prof_def.q6k_gemv2 = f_q6k_gemv2;
    ext_prof_def.q4k_gemvc3 = f_q4k_gemvc3;
    ext_prof_def.q6k_gemvc3 = f_q6k_gemvc3;
    ext_prof_flags = LLM_EXT_PROFILE_DEFAULT;
}

static void ext_prof_restore(void)
{
    gemv_warp_cap = ext_prof_def.gemv_warp_cap;
    gemv_mx_warp_cap = ext_prof_def.gemv_mx_warp_cap;
    f_q4k_gemv3r_rope = ext_prof_def.q4k_gemv3r_rope;
    f_ffn_an = ext_prof_def.ffn_an;
    f_ffn_an_2560 = ext_prof_def.ffn_an_2560;
    f_gqa3 = ext_prof_def.gqa3;
    f_gqa3_hd64 = ext_prof_def.gqa3_hd64;
    f_q4k_gemv2 = ext_prof_def.q4k_gemv2;
    f_q6k_gemv2 = ext_prof_def.q6k_gemv2;
    f_q4k_gemvc3 = ext_prof_def.q4k_gemvc3;
    f_q6k_gemvc3 = ext_prof_def.q6k_gemvc3;
    ext_prof_flags = LLM_EXT_PROFILE_DEFAULT;
}

/* multiprocessor count of device 0, -1 when the driver does not say */
static int ext_sm_count(void)
{
    return llmx_dev_sms();
}

#define EXT_PROFILE_ALL (LLM_EXT_PROFILE_SM120 | LLM_EXT_PROFILE_ROPE_SPLIT | \
                         LLM_EXT_PROFILE_ROPE_FUSED | LLM_EXT_PROFILE_NO_FFN_AN | \
                         LLM_EXT_PROFILE_NO_GQA3 | LLM_EXT_PROFILE_SPEC)

int llm_ext_profile(llm_engine *e, unsigned flags)
{
    if (!ext_live(e) || !ext_prof_def.valid || (flags & ~EXT_PROFILE_ALL) ||
        ((flags & LLM_EXT_PROFILE_ROPE_SPLIT) && (flags & LLM_EXT_PROFILE_ROPE_FUSED)))
        return -1;
    if (flags & LLM_EXT_PROFILE_SPEC) {
        /* the aliases are only valid for the packed layouts, and the verify
         * kernels need the multi-column warp cap of SM120 (otherwise a
         * T-column step costs more per weight byte than T = 1) */
        if (!(flags & LLM_EXT_PROFILE_SM120) || !q4_packed || !q6_packed ||
            !f_q4k_gemv2r || !f_q6k_gemv2r || !f_q4k_gemvc3r || !f_q6k_gemvc3r)
            return -1;
    }
    ext_prof_restore();
    if (flags & LLM_EXT_PROFILE_SM120) {
        gemv_warp_cap = 2048;
        gemv_mx_warp_cap = 2048;
    }
    int split = 0;
    if (flags & LLM_EXT_PROFILE_ROPE_SPLIT)
        split = 1;
    else if (!(flags & LLM_EXT_PROFILE_ROPE_FUSED) && (flags & LLM_EXT_PROFILE_SM120))
        split = ext_sm_count() >= 64;
    if (split)
        f_q4k_gemv3r_rope = NULL;
    if (flags & LLM_EXT_PROFILE_NO_FFN_AN) {
        f_ffn_an = NULL;
        f_ffn_an_2560 = NULL;
    }
    if (flags & LLM_EXT_PROFILE_NO_GQA3) {
        f_gqa3 = NULL;
        f_gqa3_hd64 = NULL;
    }
    if (flags & LLM_EXT_PROFILE_SPEC) {
        f_q4k_gemv2 = f_q4k_gemv2r;
        f_q6k_gemv2 = f_q6k_gemv2r;
        f_q4k_gemvc3 = f_q4k_gemvc3r;
        f_q6k_gemvc3 = f_q6k_gemvc3r;
    }
    ext_prof_flags = flags;
    return 0;
}

static int ext_kstate(CUfunction f, CUfunction alias)
{
    return !f ? 0 : (alias && f == alias) ? 2 : 1;
}

int llm_ext_profile_get(llm_engine *e, llm_ext_profile_state *st)
{
    if (!ext_live(e) || !st)
        return -1;
    memset(st, 0, sizeof(*st));
    st->flags = ext_prof_flags;
    st->sms = ext_sm_count();
    st->gemv_warp_cap = gemv_warp_cap;
    st->gemv_mx_warp_cap = gemv_mx_warp_cap;
    st->q4k_gemv3r_rope = ext_kstate(f_q4k_gemv3r_rope, NULL);
    st->ffn_an = ext_kstate(f_ffn_an, NULL);
    st->ffn_an_2560 = ext_kstate(f_ffn_an_2560, NULL);
    st->gqa3 = ext_kstate(f_gqa3, NULL);
    st->gqa3_hd64 = ext_kstate(f_gqa3_hd64, NULL);
    st->q4k_gemv2 = ext_kstate(f_q4k_gemv2, f_q4k_gemv2r);
    st->q6k_gemv2 = ext_kstate(f_q6k_gemv2, f_q6k_gemv2r);
    st->q4k_gemvc3 = ext_kstate(f_q4k_gemvc3, f_q4k_gemvc3r);
    st->q6k_gemvc3 = ext_kstate(f_q6k_gemvc3, f_q6k_gemvc3r);
    st->q4_packed = q4_packed;
    st->q6_packed = q6_packed;
    return 0;
}

int llm_ext_profile_parse(const char *s, unsigned *flags)
{
    if (!flags)
        return -1;
    if (!s || !*s || strcmp(s, "0") == 0 || strcmp(s, "off") == 0) {
        *flags = LLM_EXT_PROFILE_DEFAULT;
        return 0;
    }
    if (strcmp(s, "sm120") == 0) {
        *flags = LLM_EXT_PROFILE_SM120;
        return 0;
    }
    return -1;
}

/* The A/B companions of LLM_EXT_PROFILE: each accepts exactly two values,
 * one that adds its flag and one that keeps the profile's default; an empty
 * variable reads as unset. */
typedef struct {
    const char *name, *on, *off;
    unsigned flag, flag_off;    /* flag_off: added for the "off" value (ROPE) */
} ext_companion;
static const ext_companion ext_companions[4] = {
    { "LLM_EXT_FFN_AN", "0", "1", LLM_EXT_PROFILE_NO_FFN_AN, 0 },
    { "LLM_EXT_GQA3", "0", "1", LLM_EXT_PROFILE_NO_GQA3, 0 },
    { "LLM_EXT_ROPE", "split", "fused", LLM_EXT_PROFILE_ROPE_SPLIT, LLM_EXT_PROFILE_ROPE_FUSED },
    { "LLM_EXT_SPEC", "1", "0", LLM_EXT_PROFILE_SPEC, 0 },
};

/* Reads the companions into *add.  Returns 0, or -1 after printing and
 * refusing the first unknown value (then nothing may be applied).  With
 * apply == 0 (no profile applies) every set companion is refused. */
static int ext_env_companions(int apply, unsigned *add)
{
    *add = 0;
    for (int i = 0; i < 4; i++) {
        const ext_companion *c = &ext_companions[i];
        const char *v = getenv(c->name);
        char what[96];
        if (!v || !*v)
            continue;
        snprintf(what, sizeof(what), "%s=%s", c->name, v);
        if (strcmp(v, c->on) != 0 && strcmp(v, c->off) != 0) {
            printf("llm_ext：不認得 %s（可用：%s、%s），不套用設定檔\n", what, c->on, c->off);
            llmx_refuse(what, "不認得的值，不套用設定檔");
            return -1;
        }
        if (!apply) {
            printf("llm_ext：%s 需要 LLM_EXT_PROFILE=sm120（或 LLM_X5090=1），沒有套用\n", what);
            llmx_refuse(what, "需要 LLM_EXT_PROFILE=sm120");
            continue;
        }
        *add |= strcmp(v, c->on) == 0 ? c->flag : c->flag_off;
    }
    return 0;
}

/* where the profile of this load came from (for the load line) */
static const char *ext_prof_src;

/* LLM_EXT_PROFILE and its A/B companions, applied by llm_load.  Unset
 * LLM_EXT_PROFILE with LLM_X5090=1 means sm120; a set LLM_EXT_PROFILE
 * (also "0") always wins.  LLM_X5090 never adds LLM_EXT_SPEC.  An unknown
 * value of the profile or of a companion applies nothing. */
static void ext_env_profile(llm_engine *e)
{
    const char *v = getenv("LLM_EXT_PROFILE");
    unsigned flags, add;
    ext_prof_src = NULL;
    if (!v && llmx_x5090) {
        v = "sm120";
        ext_prof_src = "LLM_X5090=1";
    } else if (v && *v) {
        ext_prof_src = "LLM_EXT_PROFILE";
    }
    if (!v || !*v) {
        (void)ext_env_companions(0, &add);
        return;
    }
    if (llm_ext_profile_parse(v, &flags) != 0) {
        printf("llm_ext：不認得 LLM_EXT_PROFILE=%s（可用：sm120、0），不套用設定檔\n", v);
        llmx_refuse("LLM_EXT_PROFILE", "不認得的值，不套用設定檔");
        return;
    }
    if (flags == LLM_EXT_PROFILE_DEFAULT) {
        (void)ext_env_companions(0, &add);
        return;
    }
    if (ext_env_companions(1, &add) != 0)
        return;
    flags |= add;
    if (llm_ext_profile(e, flags) != 0 && (flags & LLM_EXT_PROFILE_SPEC)) {
        printf("llm_ext：LLM_EXT_SPEC=1 需要 Q4_K 與 Q6_K 的封裝排列與多欄核心，這個模型不適用；"
               "推測解碼不開\n");
        llmx_refuse("LLM_EXT_SPEC=1", "這個模型沒有 Q4_K／Q6_K 封裝排列與多欄核心");
        flags &= ~LLM_EXT_PROFILE_SPEC;
        if (llm_ext_profile(e, flags) != 0) {
            llmx_refuse("設定檔", "llm_ext_profile 拒絕");
            return;
        }
    }
    printf("llm_ext：已套用發射設定檔 %s（GEMV warp 上限 %d／%d，q/k/v 與 rope %s%s%s%s）\n", v,
           gemv_warp_cap, gemv_mx_warp_cap, f_q4k_gemv3r_rope ? "合併" : "分開",
           (flags & LLM_EXT_PROFILE_NO_FFN_AN) ? "，不用 ffn_an" : "",
           (flags & LLM_EXT_PROFILE_NO_GQA3) ? "，不用 gqa3" : "",
           (flags & LLM_EXT_PROFILE_SPEC) ? "，推測解碼（結果會變）" : "");
}

/* The one line every load of the experimental engine prints: engine,
 * LLM_X5090, profile, the substitutions resolved at load (the engine looks up
 * every kernel at load, so this is not what ran: the census shows that),
 * registered kernels the engine never looked up, what was refused and why,
 * and the sampler. */
static void ext_load_line(void)
{
    char sub[2048], unused[2048];
    size_t ns = 0, nu = 0;
    sub[0] = unused[0] = 0;
    for (int i = 0; i < llmx_nsub; i++) {
        const llmx_sub *x = &llmx_subs[i];
        if (x->resolved && ns + 8 < sizeof(sub))
            ns += (size_t)snprintf(sub + ns, sizeof(sub) - ns, "%s%s→%s", ns ? "、" : "",
                                   x->name, x->xname);
        else if (!x->looked_up && nu + 8 < sizeof(unused))
            nu += (size_t)snprintf(unused + nu, sizeof(unused) - nu, "%s%s", nu ? "、" : "",
                                   x->name);
    }
    if (ns >= sizeof(sub))
        ns = sizeof(sub) - 1;
    if (nu >= sizeof(unused))
        nu = sizeof(unused) - 1;
    char prof[256];
    if (ext_prof_flags == LLM_EXT_PROFILE_DEFAULT)
        snprintf(prof, sizeof(prof), "預設（和穩定版相同）");
    else
        snprintf(prof, sizeof(prof), "%s（%s；GEMV warp 上限 %d／%d，q/k/v 與 rope %s%s%s%s）",
                 (ext_prof_flags & LLM_EXT_PROFILE_SM120) ? "sm120" : "自訂",
                 ext_prof_src ? ext_prof_src : "llm_ext_profile",
                 gemv_warp_cap, gemv_mx_warp_cap, f_q4k_gemv3r_rope ? "合併" : "分開",
                 (ext_prof_flags & LLM_EXT_PROFILE_NO_FFN_AN) ? "，不用 ffn_an" : "",
                 (ext_prof_flags & LLM_EXT_PROFILE_NO_GQA3) ? "，不用 gqa3" : "",
                 (ext_prof_flags & LLM_EXT_PROFILE_SPEC) ? "，推測解碼（結果會變）" : "");
    printf("llm_ext：引擎 ext；LLM_X5090=%d；設定檔 %s；已登記的取代 %s%s%s%s；引擎沒有查詢 %s；"
           "拒絕 %s；取樣器 %s\n",
           llmx_x5090, prof, ns ? sub : "無", ns && llmx_xmod_used[0] ? "（ops_x：" : "",
           ns && llmx_xmod_used[0] ? llmx_xmod_used : "", ns && llmx_xmod_used[0] ? "）" : "",
           nu ? unused : "無", llmx_refused[0] ? llmx_refused : "無",
           llmx_sampler_stable ? "穩定版 sample_token（LLM_EXT_SAMPLER=stable）"
           : LLMX_SAMPLER_FORCE_STABLE ? "穩定版 sample_token（以 -ffast-math 或 -ffinite-math-only 編譯，x5090 不保證逐位元相同）"
                                       : "x5090（與穩定版逐位元相同）");
}

/* The public llm_load of the experimental engine: the stable loader (renamed
 * by llm_ext_unit.c) between the hook's per-load reset and the environment
 * profile / census. */
llm_engine *llm_load(const char *gguf_path, const char *cubin_path, int ctx)
{
    if (e_loaded)   /* refused by the loader; the loaded engine is untouched */
        return llmx_engine_load(gguf_path, cubin_path, ctx);
    llmx_load_reset();
    /* the caps are plain statics that survive llm_free: a profile applied to
     * the previous engine must not leak into this one */
    if (ext_prof_def.valid)
        ext_prof_restore();
    ext_prof_def.valid = 0;
    const char *c = getenv("LLM_EXT_CENSUS");
    llmx_cen_env = 0;
    if (c && *c && strcmp(c, "0") != 0 &&
        llm_ext_census_start(65536, strcmp(c, "time") == 0) == 0)
        llmx_cen_env = 1;
    /* LLM_EXT_SAMPLER=stable: the engine's own sample_token(); default
     * (also "x5090"): x5090_sample_token(), bit-identical (llm_x5090.inc) */
    const char *sv = getenv("LLM_EXT_SAMPLER");
    llmx_sampler_stable = sv && strcmp(sv, "stable") == 0;
    if (sv && *sv && !llmx_sampler_stable && strcmp(sv, "x5090") != 0) {
        printf("llm_ext：不認得 LLM_EXT_SAMPLER=%s（可用：x5090、stable），用 x5090\n", sv);
        llmx_refuse("LLM_EXT_SAMPLER", "不認得的值，用 x5090");
    }
    llm_engine *e = llmx_engine_load(gguf_path, cubin_path, ctx);
    if (!e)
        return NULL;
    ext_prof_snapshot();
    ext_env_profile(e);
    ext_load_line();
    return e;
}
