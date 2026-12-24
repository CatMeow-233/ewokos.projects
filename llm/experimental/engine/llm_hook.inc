/*
 * llm_hook.inc - EXPERIMENTAL launch and lookup hook of the unity engine
 * (interface: the substitution and census part of llm_ext.h).
 *
 * NOT a stand-alone source: #included by llm_ext_unit.c after the
 * unmodified libs/engine/src/llm.c, whose calls of kuLaunchKernel,
 * kuModuleGetFunction, kuModuleLoad, kuFuncGetAttribute,
 * kuOccupancyMaxActiveBlocksPerMultiprocessor and kuCtxDestroy_v2 were
 * renamed to the llmx_*_hook functions defined here.  Unity-TU hygiene as in
 * llm_ext.inc: no system headers, no exit(), names start with llmx_.
 *
 * Pieces:
 *   - the slot registry: stable kernels the hook knows, with their parameter
 *     list (abi) and geometry class.  It must match
 *     llm/experimental/tune/kernels.geom (checked by the hook test);
 *   - substitution: llmx_getfn_hook hands the engine a proxy handle (the
 *     address of the hook's table entry) for a substituted name; the launch
 *     hook recognises proxies by address range, so a launch of any other
 *     kernel costs one flag test (no table, no census) or one range test;
 *   - census: a ring of launch records, optional per-launch timing;
 *   - teardown before the context goes away (scratch, the ops_x module).
 *
 * Per-load state is reset by llmx_load_reset (called by the llm_load wrapper
 * in llm_ext.inc before the engine loads).  Not thread-safe (the engine is a
 * single-threaded singleton).
 */

#include "../include/llm_ext.h"

/* ---- slot registry (keep in sync with llm/experimental/tune/kernels.geom) */
#define LLMX_GEOM_REGRID   0   /* geometry may change */
#define LLMX_GEOM_REGRID1D 1   /* may change while gridDim.y == 1 */
#define LLMX_GEOM_FIXED    2   /* parameters may change, geometry may not */

typedef struct {
    const char *name;
    const char *abi;
    int geom;
} llmx_slot;

static const llmx_slot llmx_slots[] = {
    { "q4k_gemvr",                  "pppii",             LLMX_GEOM_REGRID },
    { "q6k_gemvr",                  "pppii",             LLMX_GEOM_REGRID1D },
    { "q4k_gemv3r",                 "ppippippipi",       LLMX_GEOM_REGRID },
    { "q6k_gemv3r",                 "ppippippipi",       LLMX_GEOM_REGRID },
    { "q4q6k_gemv3r",               "ppippippipi",       LLMX_GEOM_FIXED },
    { "q4k_gemv3r_rope",            "ppippippipipi",     LLMX_GEOM_REGRID },
    { "q4q6k_gemv3r_rope_an",       "ppippippippppifpi", LLMX_GEOM_FIXED },
    { "q4q6k_gemv3r_rope_an_2560",  "ppippippippppifpi", LLMX_GEOM_FIXED },
    { "q4k_ffn_an",                 "pppippppif",        LLMX_GEOM_FIXED },
    { "q4k_ffn_an_2560",            "pppippppif",        LLMX_GEOM_FIXED },
    { "attention_decode_gqa3",      "ppppiiiiif",        LLMX_GEOM_REGRID },
    { "attention_decode_gqa3_hd64", "ppppiiiiif",        LLMX_GEOM_REGRID },
    { "attention_decode_gqa2",      "ppppiiiiif",        LLMX_GEOM_REGRID },
    { "attention_decode_gqa2w",     "ppppiiiiif",        LLMX_GEOM_REGRID },
    { "argmax_f32",                 "pip",               LLMX_GEOM_REGRID },
    { "q4k_gemm",                   "pppiii",            LLMX_GEOM_REGRID },
    { "q6k_gemm",                   "pppiii",            LLMX_GEOM_REGRID },
};
#define LLMX_NSLOT ((int)(sizeof(llmx_slots) / sizeof(llmx_slots[0])))

static const llmx_slot *llmx_slot_find(const char *name)
{
    for (int i = 0; name && i < LLMX_NSLOT; i++)
        if (strcmp(llmx_slots[i].name, name) == 0)
            return &llmx_slots[i];
    return NULL;
}

/* Built-in adapters for LLM_EXT_SUBST (stable name, ops_x name, adapter).
 * A slot above gets its row here together with its ops_x kernel. */
typedef struct {
    const char *name, *xname;
    llm_ext_adapter fn;
    const char *group;   /* the variable that turns it on or off under LLM_X5090 */
} llmx_builtin;
static int llmx_attn_adapter(llm_ext_launch *L);   /* llm_x_attn.inc (end of file) */
/* llm_x_mv.inc (end of file) */
static int llmx_mv_adapter(llm_ext_launch *L);
static int llmx_mv3_adapter(llm_ext_launch *L);
static int llmx_mv46_adapter(llm_ext_launch *L);
static int llmx_argmax_adapter(llm_ext_launch *L);
static int llmx_gemm_adapter(llm_ext_launch *L);
static int llmx_gemm_ready(const char **why);
static const llmx_builtin llmx_builtins[] = {
    { "attention_decode_gqa3",      "x_attn_split", llmx_attn_adapter,   "LLM_EXT_X_ATTN" },
    { "attention_decode_gqa3_hd64", "x_attn_split", llmx_attn_adapter,   "LLM_EXT_X_ATTN" },
    { "attention_decode_gqa2",      "x_attn_split", llmx_attn_adapter,   "LLM_EXT_X_ATTN" },
    { "q4k_gemvr",                  "x_q4k_mv",     llmx_mv_adapter,     "LLM_EXT_X_MV" },
    { "q6k_gemvr",                  "x_q6k_mv",     llmx_mv_adapter,     "LLM_EXT_X_MV" },
    { "q4k_gemv3r",                 "x_q4k_mv",     llmx_mv3_adapter,    "LLM_EXT_X_MV" },
    { "q6k_gemv3r",                 "x_q6k_mv",     llmx_mv3_adapter,    "LLM_EXT_X_MV" },
    { "q4q6k_gemv3r",               "x_q4k_mv",     llmx_mv46_adapter,   "LLM_EXT_X_MV" },
    { "argmax_f32",                 "x_argmax",     llmx_argmax_adapter, "LLM_EXT_X_ARGMAX" },
    /* no stable kernel behind these two slots: LLM_X5090 does not turn the
     * group on, only LLM_EXT_X_GEMM=1 or LLM_EXT_SUBST (llmx_env_subst) */
    { "q4k_gemm",                   "x_q4k_gemm",   llmx_gemm_adapter,   "LLM_EXT_X_GEMM" },
    { "q6k_gemm",                   "x_q6k_gemm",   llmx_gemm_adapter,   "LLM_EXT_X_GEMM" },
    { NULL, NULL, NULL, NULL },
};

/* ---- LLM_X5090 and the load line -------------------------------------- */
/* LLM_X5090=1 at this load (llmx_load_reset reads it) */
static int llmx_x5090;
/* what this load refused, for the one line llm_load prints */
static char llmx_refused[4096];

static void llmx_refuse(const char *what, const char *why)
{
    size_t n = strlen(llmx_refused);
    if (n + 8 >= sizeof(llmx_refused))
        return;
    snprintf(llmx_refused + n, sizeof(llmx_refused) - n, "%s%s（%s）",
             n ? "、" : "", what, why);
}

/* the driver's name for an error code (kuGetErrorString), "?" without one */
static const char *llmx_errstr(CUresult r)
{
    const char *s = NULL;
    if (kuGetErrorString(r, &s) != KUDA_SUCCESS || !s)
        s = "?";
    return s;
}

/* 0/1 for a variable set to 0/1, 0 when set but empty (like LLM_EXT_SUBST
 * and LLM_EXT_PROFILE: a set variable decides, an empty one means off), -1
 * when unset; any other value is refused (and reads as unset) */
static int llmx_env01(const char *name)
{
    const char *v = getenv(name);
    if (!v)
        return -1;
    if (!*v)
        return 0;
    if (strcmp(v, "0") == 0 || strcmp(v, "1") == 0)
        return v[0] - '0';
    printf("llm_ext：%s=%s 不是 0 或 1，當成沒有設定\n", name, v);
    llmx_refuse(name, "值不是 0 或 1，當成沒有設定");
    return -1;
}

/* ---- substitution table ---------------------------------------------- */
#define LLMX_NSUB 24
typedef struct {
    char name[64], xname[64];
    llm_ext_adapter fn;
    void *user;
    const llmx_slot *slot;
    int from_env;      /* 0 program, 1 LLM_EXT_SUBST, 2 LLM_X5090 / LLM_EXT_X_* defaults */
    /* per load */
    int resolved, looked_up;
    int live;          /* resolved and the engine's context still exists */
    CUfunction xf, sf;
    CUdeviceptr scr;
    size_t scr_bytes;
    int failed, last_error;
    unsigned long launched, declined, fallbacks;
} llmx_sub;
static llmx_sub llmx_subs[LLMX_NSUB];
static int llmx_nsub;

/* 1 while the launch hook has work (a resolved substitution or a census) */
static int llmx_active;

static llmx_sub *llmx_proxy_sub(CUfunction f)
{
    uintptr_t a = (uintptr_t)(const void *)f, b = (uintptr_t)(const void *)llmx_subs;
    if (a < b || a >= b + sizeof(llmx_subs))
        return NULL;
    return &llmx_subs[(a - b) / sizeof(llmx_sub)];
}

static llmx_sub *llmx_sub_find(const char *name)
{
    for (int i = 0; i < llmx_nsub; i++)
        if (strcmp(llmx_subs[i].name, name) == 0)
            return &llmx_subs[i];
    return NULL;
}

static int llmx_sub_put(const char *name, const char *xname, llm_ext_adapter fn,
                        void *user, int from_env)
{
    const llmx_slot *sl = llmx_slot_find(name);
    if (!sl || !xname || !*xname || !fn || strlen(name) >= 64 || strlen(xname) >= 64)
        return -1;
    llmx_sub *s = llmx_sub_find(name);
    if (!s) {
        if (llmx_nsub >= LLMX_NSUB)
            return -1;
        s = &llmx_subs[llmx_nsub++];
    }
    memset(s, 0, sizeof(*s));
    snprintf(s->name, sizeof(s->name), "%s", name);
    snprintf(s->xname, sizeof(s->xname), "%s", xname);
    s->fn = fn;
    s->user = user;
    s->slot = sl;
    s->from_env = from_env;
    return 0;
}

/* ---- ops_x module ------------------------------------------------------ */
static char llmx_mod_path[1024];       /* llm_ext_subst_module path */
static const void *llmx_mod_image;     /* llm_ext_subst_module sim image */
static char llmx_stable_path[1024];    /* last stable cubin loaded */
static CUmodule llmx_xmod;
static int llmx_xmod_tried;
static char llmx_xmod_why[512];        /* why there is no ops_x module */
static char llmx_xmod_used[1100];      /* the path or "內建模擬描述表" */

/* 1 when the file can be opened and read */
static int llmx_file_ok(const char *path)
{
    FILE *f = fopen(path, "rb");
    if (!f)
        return 0;
    int c = fgetc(f);
    fclose(f);
    return c != EOF;
}

/* "sm_<digits>[letter]" */
static int llmx_is_arch(const char *s, size_t n)
{
    size_t i = 3;
    if (n < 4 || strncmp(s, "sm_", 3) != 0)
        return 0;
    while (i < n && s[i] >= '0' && s[i] <= '9')
        i++;
    if (i == 3)
        return 0;
    if (i < n && s[i] >= 'a' && s[i] <= 'z')
        i++;
    return i == n;
}

/* The default places of ops_x.cubin, after LLM_EXT_XMODULE:
 *   1. <directory of the stable cubin>/ops_x.cubin;
 *   2. when that directory is <P>/kuda/cubin/<arch> (after realpath):
 *      <P>/llm/build/cubin_<arch>/ops_x.cubin, the default X_OUT_DIR of
 *      kuda/scripts/build_cubins_sm120.sh.
 * The first readable file wins.  0 when neither is (llmx_xmod_why says
 * what was tried). */
static int llmx_xmod_search(char *out, size_t cap)
{
    char dir[1024];
    const char *sl = strrchr(llmx_stable_path, '/');
    if (!llmx_stable_path[0]) {
        snprintf(llmx_xmod_why, sizeof(llmx_xmod_why),
                 "不知道穩定版核心檔的位置，請用 LLM_EXT_XMODULE 指定 ops_x.cubin");
        return 0;
    }
    if (!llmx_file_ok(llmx_stable_path))   /* a directory (or unreadable): use it as is */
        snprintf(dir, sizeof(dir), "%s", llmx_stable_path);
    else if (sl == llmx_stable_path)
        snprintf(dir, sizeof(dir), "/");
    else if (sl)
        snprintf(dir, sizeof(dir), "%.*s", (int)(sl - llmx_stable_path), llmx_stable_path);
    else
        snprintf(dir, sizeof(dir), ".");
    snprintf(out, cap, "%s%sops_x.cubin", dir, strcmp(dir, "/") ? "/" : "");
    if (llmx_file_ok(out))
        return 1;
    char first[1100];
    snprintf(first, sizeof(first), "%s", out);
    char *real = realpath(dir, NULL);
    int found = 0;
    char second[1100];
    second[0] = 0;
    if (real) {
        /* .../kuda/cubin/<arch> */
        char *a = strrchr(real, '/');
        if (a && a > real && llmx_is_arch(a + 1, strlen(a + 1))) {
            *a = 0;
            char *c = strrchr(real, '/');
            if (c && strcmp(c + 1, "cubin") == 0) {
                *c = 0;
                char *k = strrchr(real, '/');
                if (k && strcmp(k + 1, "kuda") == 0) {
                    *k = 0;
                    snprintf(second, sizeof(second), "%s/llm/build/cubin_%s/ops_x.cubin",
                             real, a + 1);
                    found = llmx_file_ok(second);
                }
            }
        }
        free(real);
    }
    if (found) {
        snprintf(out, cap, "%s", second);
        return 1;
    }
    snprintf(llmx_xmod_why, sizeof(llmx_xmod_why), "找不到 ops_x.cubin：找過 %.220s%s%.220s", first,
             second[0] ? "、" : "", second);
    return 0;
}
#ifdef KUDA_SIM
/* the sim descriptor of ops_x, when sim_xkernels.c is linked */
extern const struct kuda_sim_module kuda_sim_module_ops_x __attribute__((weak));
#endif

static CUmodule llmx_xmod_load(void);

/* the ops_x module of this load (tried once; a failure is refused once) */
static CUmodule llmx_xmod_get(void)
{
    if (llmx_xmod_tried)
        return llmx_xmod;
    CUmodule m = llmx_xmod_load();
    if (!m)
        llmx_refuse("實驗核心模組 ops_x", llmx_xmod_why[0] ? llmx_xmod_why : "載入失敗");
    return m;
}

static CUmodule llmx_xmod_load(void)
{
    llmx_xmod_tried = 1;
    CUresult r = KUDA_ERROR_NOT_FOUND;
    const char *env = getenv("LLM_EXT_XMODULE");
    char path[1100];
    path[0] = 0;
    if (llmx_mod_path[0])
        snprintf(path, sizeof(path), "%s", llmx_mod_path);
    else if (!llmx_mod_image && env && *env)
        snprintf(path, sizeof(path), "%s", env);
#ifdef KUDA_SIM
    const void *img = llmx_mod_image;
    if (!path[0] && !img)
        img = &kuda_sim_module_ops_x;   /* NULL when not linked (weak) */
    if (!path[0] && img) {
        r = kuModuleLoadData(&llmx_xmod, img);
        if (r != KUDA_SUCCESS) {
            printf("llm_ext：載入實驗核心模組（模擬描述表）失敗：%s（錯誤碼 %d）\n",
                   llmx_errstr(r), (int)r);
            snprintf(llmx_xmod_why, sizeof(llmx_xmod_why), "載入模擬描述表失敗：%.60s（錯誤碼 %d）",
                     llmx_errstr(r), (int)r);
        } else {
            snprintf(llmx_xmod_used, sizeof(llmx_xmod_used), "內建的模擬描述表");
            return llmx_xmod;
        }
        llmx_xmod = NULL;
        return NULL;
    }
#endif
    if (!path[0] && !llmx_xmod_search(path, sizeof(path))) {
        printf("llm_ext：%s；全部照用穩定版核心\n", llmx_xmod_why);
        return NULL;
    }
    r = kuModuleLoad(&llmx_xmod, path);
    if (r != KUDA_SUCCESS) {
        printf("llm_ext：載入實驗核心模組 %s 失敗：%s（錯誤碼 %d），全部照用穩定版核心\n",
               path, llmx_errstr(r), (int)r);
        snprintf(llmx_xmod_why, sizeof(llmx_xmod_why), "載入 %.300s 失敗：%.60s（錯誤碼 %d）", path,
                 llmx_errstr(r), (int)r);
        llmx_xmod = NULL;
    } else {
        snprintf(llmx_xmod_used, sizeof(llmx_xmod_used), "%s", path);
    }
    return llmx_xmod;
}

/* ---- device facts for adapters (cached per load) ------------------------ */
static int llmx_sms_cached = -2;
/* load generation: llmx_load_reset increments it.  An adapter that caches
 * per-load facts (knobs, occupancy) keeps its own copy and refreshes when
 * the two differ; the SM cache above is shared and is no such marker. */
static unsigned llmx_load_gen = 1;
/* multiprocessor count of device 0 (-1 when the driver does not say); an
 * adapter that sizes a persistent grid calls this and
 * kuOccupancyMaxActiveBlocksPerMultiprocessor on L->f */
static int llmx_dev_sms(void)
{
    if (llmx_sms_cached == -2) {
        CUdevice dev;
        int n = -1;
        if (kuDeviceGet(&dev, 0) != KUDA_SUCCESS ||
            kuDeviceGetAttribute(&n, KU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev) !=
                KUDA_SUCCESS)
            n = -1;
        llmx_sms_cached = n;
    }
    return llmx_sms_cached;
}

/* ---- handle -> name table (census) ------------------------------------- */
#define LLMX_NNAME 512
static struct {
    CUfunction f;
    const char *name;
} llmx_names[LLMX_NNAME];
static int llmx_nname;

static const char *llmx_name_of(CUfunction f)
{
    for (int i = 0; i < llmx_nname; i++)
        if (llmx_names[i].f == f)
            return llmx_names[i].name;
    return "?";
}

/* ---- census ------------------------------------------------------------ */
static llm_ext_census_rec *llmx_cen;
static size_t llmx_cen_cap, llmx_cen_n, llmx_cen_head;
static unsigned long llmx_cen_total;
static int llmx_cen_on, llmx_cen_timing, llmx_cen_env;

static void llmx_active_update(void)
{
    int a = llmx_cen_on;
    for (int i = 0; i < llmx_nsub; i++)
        if (llmx_subs[i].live)
            a = 1;
    llmx_active = a;
}

static void llmx_cen_record(const char *name, const char *xname, const llmx_slot *sl,
                            const unsigned g[3], const unsigned b[3], unsigned shmem,
                            const unsigned rg[3], const unsigned rb[3],
                            void **params, int result, double ms)
{
    llmx_cen_total++;
    if (!llmx_cen || llmx_cen_cap == 0)
        return;
    llm_ext_census_rec *r = &llmx_cen[(llmx_cen_head + llmx_cen_n) % llmx_cen_cap];
    if (llmx_cen_n == llmx_cen_cap)
        llmx_cen_head = (llmx_cen_head + 1) % llmx_cen_cap;
    else
        llmx_cen_n++;
    memset(r, 0, sizeof(*r));
    r->name = name;
    r->xname = xname;
    for (int k = 0; k < 3; k++) {
        r->grid[k] = g[k];
        r->block[k] = b[k];
        r->req_grid[k] = rg[k];
        r->req_block[k] = rb[k];
    }
    r->shmem = shmem;
    r->nscalar = -1;
    if (sl && params) {
        r->nscalar = 0;
        for (int k = 0; sl->abi[k] && r->nscalar < 8; k++) {
            char t = sl->abi[k];
            if (t == 'p')
                continue;
            memcpy(&r->scalar[r->nscalar], params[k], 4);
            r->stype[r->nscalar++] = t;
        }
    }
    r->result = result;
    r->ms = ms;
}

/* one launch, timed in census timing mode */
static CUresult llmx_do_launch(CUfunction f, const unsigned g[3], const unsigned b[3],
                               unsigned shmem, CUstream st, void **params, void **extra,
                               double *ms)
{
    double t0 = 0;
    *ms = 0;
    if (llmx_cen_on && llmx_cen_timing) {
        kuStreamSynchronize(st);
        t0 = now_ms();
    }
    CUresult r = kuLaunchKernel(f, g[0], g[1], g[2], b[0], b[1], b[2], shmem, st,
                                params, extra);
    if (llmx_cen_on && llmx_cen_timing) {
        kuStreamSynchronize(st);
        *ms = now_ms() - t0;
    }
    return r;
}

/* ---- scratch ----------------------------------------------------------- */
static int llmx_scratch_grow(llmx_sub *s, size_t need, CUstream st)
{
    size_t bytes = (need + 255) & ~(size_t)255;
    CUdeviceptr p = 0;
    if (s->scr) {
        /* queued launches may still use the old buffer */
        if (kuStreamSynchronize(st) != KUDA_SUCCESS)
            return -1;
        kuMemFree_v2(s->scr);
        s->scr = 0;
        s->scr_bytes = 0;
    }
    if (kuMemAlloc_v2(&p, bytes) != KUDA_SUCCESS)
        return -1;
    if (kuMemsetD32_v2(p, 0, bytes / 4) != KUDA_SUCCESS) {
        kuMemFree_v2(p);
        return -1;
    }
    s->scr = p;
    s->scr_bytes = bytes;
    return 0;
}

/* ---- the hooks --------------------------------------------------------- */
CUresult llmx_modload_hook(CUmodule *module, const char *fname)
{
    if (fname)
        snprintf(llmx_stable_path, sizeof(llmx_stable_path), "%s", fname);
    return kuModuleLoad(module, fname);
}

CUresult llmx_getfn_hook(CUfunction *hfunc, CUmodule hmod, const char *name)
{
    CUresult r = kuModuleGetFunction(hfunc, hmod, name);
    if (r == KUDA_SUCCESS && hfunc && name && llmx_nname < LLMX_NNAME) {
        llmx_names[llmx_nname].f = *hfunc;
        llmx_names[llmx_nname].name = name;   /* the engine's literals */
        llmx_nname++;
    }
    llmx_sub *s = name ? llmx_sub_find(name) : NULL;
    if (!s || !hfunc)
        return r;
    if (!s->looked_up) {
        s->looked_up = 1;
        s->sf = r == KUDA_SUCCESS ? *hfunc : NULL;
        const char *nwhy = NULL;
        if (s->fn == llmx_gemm_adapter && !llmx_gemm_ready(&nwhy)) {
            /* the multi-column kernels read only the packed layout */
            char w[160];
            snprintf(w, sizeof(w), "%s→%s", s->name, s->xname);
            llmx_refuse(w, nwhy);
            return r;
        }
        if (!s->sf && s->from_env == 2) {
            /* LLM_X5090 defaults only replace kernels that have a way back */
            char w[160];
            snprintf(w, sizeof(w), "%s→%s", s->name, s->xname);
            llmx_refuse(w, "穩定版模組沒有這個核心、失敗時沒有退路；LLM_X5090 不取代，"
                           "要的話用 LLM_EXT_SUBST 指定");
            return r;
        }
        CUmodule xm = llmx_xmod_get();
        CUfunction xf = NULL;
        if (xm && kuModuleGetFunction(&xf, xm, s->xname) == KUDA_SUCCESS && xf) {
            s->xf = xf;
            s->resolved = 1;
            s->live = 1;
            printf("llm_ext：%s 改用實驗核心 %s%s\n", s->name, s->xname,
                   s->sf ? "" : "（穩定版模組沒有這個核心，沒有退路）");
        } else if (xm) {
            /* a slot without a stable kernel (q4k_gemm / q6k_gemm) has
             * nothing to fall back to: the engine sees the lookup fail */
            if (s->sf)
                printf("llm_ext：實驗核心模組沒有 %s，%s 照用穩定版\n", s->xname, s->name);
            else
                printf("llm_ext：實驗核心模組沒有 %s，穩定版模組也沒有 %s：這個槽位不用，"
                       "引擎照沒有這個核心時的路徑執行\n",
                       s->xname, s->name);
            char w[160];
            snprintf(w, sizeof(w), "%s→%s", s->name, s->xname);
            llmx_refuse(w, s->sf ? "實驗核心模組沒有這個核心"
                                 : "實驗核心模組沒有這個核心，穩定版模組也沒有：槽位不用");
        } else {
            char w[160];
            snprintf(w, sizeof(w), "%s→%s", s->name, s->xname);
            llmx_refuse(w, "沒有實驗核心模組");
        }
        llmx_active_update();
    }
    if (!s->resolved)
        return r;
    *hfunc = (CUfunction)(void *)s;
    return KUDA_SUCCESS;
}

/* queries of a proxy answer for the stable kernel (else the ops_x kernel) */
CUresult llmx_fattr_hook(int *pi, CUfunction_attribute attrib, CUfunction hfunc)
{
    llmx_sub *s = llmx_proxy_sub(hfunc);
    if (s)
        hfunc = s->sf ? s->sf : s->xf;
    return kuFuncGetAttribute(pi, attrib, hfunc);
}

CUresult llmx_occ_hook(int *numBlocks, CUfunction func, int blockSize, size_t dynamicSMemSize)
{
    llmx_sub *s = llmx_proxy_sub(func);
    if (s)
        func = s->sf ? s->sf : s->xf;
    return kuOccupancyMaxActiveBlocksPerMultiprocessor(numBlocks, func, blockSize,
                                                       dynamicSMemSize);
}

static CUresult llmx_launch_slow(CUfunction f, const unsigned rg[3], const unsigned rb[3],
                                 unsigned shmem, CUstream st, void **params, void **extra)
{
    double ms = 0;
    llmx_sub *s = llmx_proxy_sub(f);
    if (!s) {
        CUresult r = llmx_do_launch(f, rg, rb, shmem, st, params, extra, &ms);
        if (llmx_cen_on)
            llmx_cen_record(llmx_name_of(f), NULL, llmx_slot_find(llmx_name_of(f)),
                            rg, rb, shmem, rg, rb, params, (int)r, ms);
        return r;
    }
    int a = LLM_EXT_ADAPT_STABLE;
    llm_ext_launch L;
    if (!s->failed && !extra) {
        memset(&L, 0, sizeof(L));
        L.name = s->name;
        L.xname = s->xname;
        L.f = s->xf;
        for (int k = 0; k < 3; k++) {
            L.grid[k] = rg[k];
            L.block[k] = rb[k];
        }
        L.shmem = shmem;
        L.params = params;
        L.scratch = s->scr;
        L.scratch_bytes = s->scr_bytes;
        L.user = s->user;
        a = s->fn(&L);
        if (a == LLM_EXT_ADAPT_LAUNCH && L.scratch_need > s->scr_bytes) {
            if (llmx_scratch_grow(s, L.scratch_need, st) != 0) {
                a = -1;
            } else {
                L.scratch = s->scr;
                L.scratch_bytes = s->scr_bytes;
                L.scratch_need = 0;
                L.params = params;
                a = s->fn(&L);
                if (a == LLM_EXT_ADAPT_LAUNCH && L.scratch_need > s->scr_bytes)
                    a = -1;
            }
        }
        if (a == LLM_EXT_ADAPT_LAUNCH) {
            int fixed = s->slot->geom == LLMX_GEOM_FIXED ||
                        (s->slot->geom == LLMX_GEOM_REGRID1D && rg[1] > 1);
            int moved = 0;
            for (int k = 0; k < 3; k++)
                moved |= L.grid[k] != rg[k] || L.block[k] != rb[k];
            if (L.f != s->xf || !L.params || (fixed && moved))
                a = -1;
        }
    }
    if (a == LLM_EXT_ADAPT_LAUNCH) {
        CUresult r = llmx_do_launch(L.f, L.grid, L.block, L.shmem, st, L.params, NULL, &ms);
        if (llmx_cen_on)
            llmx_cen_record(s->name, s->xname, s->slot, L.grid, L.block, L.shmem,
                            rg, rb, params, (int)r, ms);
        if (r == KUDA_SUCCESS) {
            s->launched++;
            return r;
        }
        s->failed = 1;
        s->last_error = (int)r;
        if (s->sf)
            printf("llm_ext：實驗核心 %s 發射失敗：%s（錯誤碼 %d），%s 改回穩定版\n",
                   s->xname, llmx_errstr(r), (int)r, s->name);
        else
            printf("llm_ext：實驗核心 %s 發射失敗：%s（錯誤碼 %d），%s 沒有穩定版核心，"
                   "錯誤交回引擎\n", s->xname, llmx_errstr(r), (int)r, s->name);
        if (!s->sf)
            return r;
        s->fallbacks++;
    } else if (a == LLM_EXT_ADAPT_STABLE && !s->failed) {
        s->declined++;
    } else {
        if (!s->failed) {
            s->failed = 1;
            s->last_error = -1;
            if (s->sf)
                printf("llm_ext：%s 的轉接函式回報錯誤，改回穩定版\n", s->name);
            else
                printf("llm_ext：%s 的轉接函式回報錯誤，%s 沒有穩定版核心，錯誤交回引擎\n",
                       s->name, s->name);
        }
        if (s->sf)
            s->fallbacks++;
    }
    if (!s->sf)
        return KUDA_ERROR_NOT_FOUND;
    CUresult r = llmx_do_launch(s->sf, rg, rb, shmem, st, params, extra, &ms);
    if (llmx_cen_on)
        llmx_cen_record(s->name, NULL, s->slot, rg, rb, shmem, rg, rb, params, (int)r, ms);
    return r;
}

CUresult llmx_launch_hook(CUfunction f,
                          unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ,
                          unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
                          unsigned int sharedMemBytes, CUstream hStream,
                          void **kernelParams, void **extra)
{
    if (!llmx_active)
        return kuLaunchKernel(f, gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY,
                              blockDimZ, sharedMemBytes, hStream, kernelParams, extra);
    unsigned g[3] = { gridDimX, gridDimY, gridDimZ };
    unsigned b[3] = { blockDimX, blockDimY, blockDimZ };
    return llmx_launch_slow(f, g, b, sharedMemBytes, hStream, kernelParams, extra);
}

/* per-kernel summary of the census (LLM_EXT_CENSUS) */
static void llmx_cen_summary(void)
{
    printf("llm_ext：發射統計：共 %lu 次（記錄保留 %lu 筆）\n", llmx_cen_total,
           (unsigned long)llmx_cen_n);
    char *done = calloc(llmx_cen_n ? llmx_cen_n : 1, 1);
    if (!done)
        return;
    for (size_t i = 0; i < llmx_cen_n; i++) {
        if (done[i])
            continue;
        const llm_ext_census_rec *a = &llmx_cen[(llmx_cen_head + i) % llmx_cen_cap];
        unsigned long n = 0;
        double ms = 0;
        for (size_t j = i; j < llmx_cen_n; j++) {
            const llm_ext_census_rec *b = &llmx_cen[(llmx_cen_head + j) % llmx_cen_cap];
            if (done[j] || strcmp(a->name, b->name) != 0 ||
                (a->xname != b->xname) || memcmp(a->grid, b->grid, sizeof(a->grid)) ||
                memcmp(a->block, b->block, sizeof(a->block)))
                continue;
            done[j] = 1;
            n++;
            ms += b->ms;
        }
        printf("  %-30s %-16s grid %u,%u,%u block %u  %lu 次", a->name,
               a->xname ? a->xname : "-", a->grid[0], a->grid[1], a->grid[2], a->block[0], n);
        if (llmx_cen_timing)
            printf("  %.3f ms", ms);
        printf("\n");
    }
    free(done);
}

/* before the engine's context goes away */
static void llmx_teardown(void)
{
    if (llmx_cen_env && llmx_cen_on) {
        llmx_cen_summary();
        printf("llm_ext：取樣器呼叫：x5090 %lu 次，穩定版 %lu 次\n", llmx_samp_x5090,
               llmx_samp_stable);
    }
    for (int i = 0; i < llmx_nsub; i++) {
        llmx_sub *s = &llmx_subs[i];
        if (s->scr)
            kuMemFree_v2(s->scr);
        s->scr = 0;
        s->scr_bytes = 0;
        s->live = 0;    /* resolved and the counters stay readable */
    }
    if (llmx_xmod)
        kuModuleUnload(llmx_xmod);
    llmx_xmod = NULL;
    llmx_xmod_tried = 0;
    llmx_nname = 0;
    llmx_active_update();
}

CUresult llmx_ctxdestroy_hook(CUcontext ctx)
{
    llmx_teardown();
    return kuCtxDestroy_v2(ctx);
}

/* The substitutions of the environment, through the built-in adapters:
 *   LLM_EXT_SUBST=name=xname,...  when set (also to "" or "0" = none) it is
 *                                 the whole list;
 *   otherwise, per group of built-in rows, LLM_EXT_X_ATTN, LLM_EXT_X_MV,
 *   LLM_EXT_X_ARGMAX and LLM_EXT_X_GEMM (0 or 1) and, for a group whose
 *   variable is unset, LLM_X5090=1 (every built-in row on, except
 *   LLM_EXT_X_GEMM: its slots have no stable kernel, so only its own
 *   variable turns it on, as an explicit choice like LLM_EXT_SUBST). */
static void llmx_env_subst(void)
{
    for (int i = 0; i < llmx_nsub;) {
        if (llmx_subs[i].from_env) {
            llmx_subs[i] = llmx_subs[llmx_nsub - 1];
            llmx_nsub--;
        } else {
            i++;
        }
    }
    static const char *const groups[] = { "LLM_EXT_X_ATTN", "LLM_EXT_X_MV", "LLM_EXT_X_ARGMAX",
                                          "LLM_EXT_X_GEMM" };
#define LLMX_NGROUP 4
#define LLMX_GROUP_GEMM 3
    const char *e = getenv("LLM_EXT_SUBST");
    if (!e) {
        int on[LLMX_NGROUP], set[LLMX_NGROUP];
        for (int g = 0; g < LLMX_NGROUP; g++) {
            on[g] = llmx_env01(groups[g]);
            set[g] = on[g] >= 0;
            if (on[g] < 0)
                on[g] = g == LLMX_GROUP_GEMM ? 0 : llmx_x5090;
        }
        for (size_t k = 0; llmx_builtins[k].name; k++) {
            const llmx_builtin *bi = &llmx_builtins[k];
            int g = 0;
            while (g < LLMX_NGROUP - 1 && strcmp(groups[g], bi->group) != 0)
                g++;
            if (!on[g] || llmx_sub_find(bi->name))
                continue;
            /* from_env 2: only with a stable kernel to fall back to;
             * LLM_EXT_X_GEMM=1 is an explicit choice (from_env 1) */
            int fe = g == LLMX_GROUP_GEMM && set[g] ? 1 : 2;
            if (llmx_sub_put(bi->name, bi->xname, bi->fn, NULL, fe) != 0)
                llmx_refuse(bi->name, "加不進取代表");
        }
        return;
    }
    for (int g = 0; g < LLMX_NGROUP; g++) {
        const char *v = getenv(groups[g]);
        if (v) {
            char w[96];
            snprintf(w, sizeof(w), "%s=%s", groups[g], v);
            llmx_refuse(w, "已經用 LLM_EXT_SUBST 指定取代清單，忽略");
        }
    }
#undef LLMX_NGROUP
#undef LLMX_GROUP_GEMM
    if (!*e || strcmp(e, "0") == 0)
        return;
    char buf[1024];
    snprintf(buf, sizeof(buf), "%s", e);
    for (char *tok = strtok(buf, ","); tok; tok = strtok(NULL, ",")) {
        char *eq = strchr(tok, '=');
        if (!eq) {
            printf("llm_ext：LLM_EXT_SUBST 的「%s」不是「名稱=實驗核心」，略過\n", tok);
            llmx_refuse(tok, "LLM_EXT_SUBST 的項目不是「名稱=實驗核心」");
            continue;
        }
        *eq = 0;
        const char *nm = tok, *xn = eq + 1;
        if (!llmx_slot_find(nm)) {
            printf("llm_ext：LLM_EXT_SUBST：%s 不是登記的槽位，略過\n", nm);
            llmx_refuse(nm, "不是登記的槽位");
            continue;
        }
        if (llmx_sub_find(nm)) {
            printf("llm_ext：LLM_EXT_SUBST：%s 已經由程式指定，略過環境變數\n", nm);
            llmx_refuse(nm, "已經由程式指定");
            continue;
        }
        const llmx_builtin *bi = NULL;
        for (size_t k = 0; k < sizeof(llmx_builtins) / sizeof(llmx_builtins[0]); k++)
            if (llmx_builtins[k].name && strcmp(llmx_builtins[k].name, nm) == 0 &&
                strcmp(llmx_builtins[k].xname, xn) == 0)
                bi = &llmx_builtins[k];
        if (!bi) {
            printf("llm_ext：LLM_EXT_SUBST：槽位 %s 還沒有實驗核心 %s 的轉接函式，略過\n", nm, xn);
            llmx_refuse(nm, "這個實驗核心沒有轉接函式");
            continue;
        }
        if (llmx_sub_put(nm, xn, bi->fn, NULL, 1) != 0) {
            printf("llm_ext：LLM_EXT_SUBST：%s 加不進取代表，略過\n", nm);
            llmx_refuse(nm, "加不進取代表");
        }
    }
}

/* called by the llm_load wrapper before the engine loads */
static void llmx_load_reset(void)
{
    llmx_refused[0] = 0;
    llmx_samp_x5090 = llmx_samp_stable = 0;
    llmx_xmod_why[0] = 0;
    llmx_xmod_used[0] = 0;
    const char *xv = getenv("LLM_X5090");
    llmx_x5090 = 0;
    if (xv && strcmp(xv, "1") == 0) {
        llmx_x5090 = 1;
    } else if (xv && *xv && strcmp(xv, "0") != 0) {
        printf("llm_ext：LLM_X5090=%s 不是 1 或 0，當成 0\n", xv);
        llmx_refuse("LLM_X5090", "值不是 1 或 0，當成 0");
    }
    llmx_env_subst();
    for (int i = 0; i < llmx_nsub; i++) {
        llmx_sub *s = &llmx_subs[i];
        s->resolved = s->looked_up = s->live = 0;
        s->xf = s->sf = NULL;
        s->scr = 0;     /* a previous engine that failed to load leaked its context */
        s->scr_bytes = 0;
        s->failed = s->last_error = 0;
        s->launched = s->declined = s->fallbacks = 0;
    }
    llmx_xmod = NULL;
    llmx_xmod_tried = 0;
    llmx_nname = 0;
    llmx_stable_path[0] = 0;
    llmx_sms_cached = -2;
    llmx_load_gen++;
    llmx_active_update();
}

/* ---- public API -------------------------------------------------------- */
int llm_ext_subst(const char *name, const char *xname, llm_ext_adapter fn, void *user)
{
    if (e_loaded)
        return -1;
    return llmx_sub_put(name, xname, fn, user, 0);
}

int llm_ext_subst_clear(void)
{
    if (e_loaded)
        return -1;
    llmx_nsub = 0;
    memset(llmx_subs, 0, sizeof(llmx_subs));
    llmx_active_update();
    return 0;
}

int llm_ext_subst_module(const char *path, const void *sim_image)
{
    if (e_loaded || (path && sim_image) || (path && strlen(path) >= sizeof(llmx_mod_path)))
        return -1;
#ifndef KUDA_SIM
    if (sim_image)
        return -1;
#endif
    snprintf(llmx_mod_path, sizeof(llmx_mod_path), "%s", path ? path : "");
    llmx_mod_image = sim_image;
    return 0;
}

int llm_ext_subst_get(const char *name, llm_ext_subst_info *info)
{
    llmx_sub *s = name ? llmx_sub_find(name) : NULL;
    if (!s || !info)
        return -1;
    info->resolved = s->resolved;
    info->has_stable = s->sf != NULL;
    info->failed = s->failed;
    info->last_error = s->last_error;
    info->launched = s->launched;
    info->declined = s->declined;
    info->fallbacks = s->fallbacks;
    return 0;
}

int llm_ext_slot_count(void)
{
    return LLMX_NSLOT;
}

const char *llm_ext_slot_name(int i)
{
    return i >= 0 && i < LLMX_NSLOT ? llmx_slots[i].name : NULL;
}

int llm_ext_slot_info(const char *name, const char **abi, const char **geom)
{
    static const char *const gn[] = { "regrid", "regrid1d", "fixed" };
    const llmx_slot *sl = llmx_slot_find(name);
    if (!sl)
        return -1;
    if (abi)
        *abi = sl->abi;
    if (geom)
        *geom = gn[sl->geom];
    return 0;
}

int llm_ext_census_start(size_t cap, int timing)
{
    if (cap == 0 || cap > ((size_t)1 << 24))
        return -1;
    llm_ext_census_rec *c = calloc(cap, sizeof(*c));
    if (!c)
        return -1;
    free(llmx_cen);
    llmx_cen = c;
    llmx_cen_cap = cap;
    llmx_cen_n = llmx_cen_head = 0;
    llmx_cen_total = 0;
    llmx_cen_on = 1;
    llmx_cen_timing = timing != 0;
    llmx_active_update();
    return 0;
}

void llm_ext_census_stop(void)
{
    llmx_cen_on = 0;
    llmx_active_update();
}

void llm_ext_census_clear(void)
{
    llmx_cen_n = llmx_cen_head = 0;
    llmx_cen_total = 0;
}

unsigned long llm_ext_census_total(void)
{
    return llmx_cen_total;
}

size_t llm_ext_census_count(void)
{
    return llmx_cen_n;
}

int llm_ext_census_get(size_t i, llm_ext_census_rec *rec)
{
    if (!rec || i >= llmx_cen_n)
        return -1;
    *rec = llmx_cen[(llmx_cen_head + i) % llmx_cen_cap];
    return 0;
}

/* ---- built-in adapters (after the helpers they use) --------------------- */
#include "llm_x_attn.inc"
#include "llm_x_mv.inc"
