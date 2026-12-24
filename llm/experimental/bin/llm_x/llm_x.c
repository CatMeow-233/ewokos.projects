/*
 * llm_x.c - EXPERIMENTAL command-line tool for the "speed" primitives
 * (llm/experimental/speed, DESIGN 3.5).  Not part of the stable CLI; may
 * change or disappear between commits.
 *
 *   llm_x selftest [--module <ops_x.cubin>]
 *   llm_x fold <in.gguf> <out.gguf>
 *   llm_x ce <model.gguf> --cubin <ops.cubin|dir> --ids a,b,c[,...]
 *            [--module <ops_x.cubin>] [--chunk C] [--ctx n] [--check]
 *   llm_x bench [--n N] [--v V] [--e E] [--k K] [--chunk C] [--iters I]
 *               [--module <ops_x.cubin>]
 *
 * Exit status: 0 ok, 1 failure, 2 usage error.  Messages are in
 * Traditional Chinese (fork convention); parseable summary lines are noted
 * where they are printed.
 *
 * Interfaces used: llm.h + llm_ext.h for everything that touches a model
 * (never engine internals), llmx_speed.h for the primitives, kuda.h for
 * device memory.  Only the ku* calls of DESIGN C6 are used.  With an engine
 * loaded the context and stream are BORROWED from llm_ext_device; selftest
 * and bench create (and destroy) their own context and never load an
 * engine.
 *
 * Module rules (DESIGN 2.2): CPU-sim builds (KUDA_SIM) always use the
 * built-in descriptor module ops_x, so --module is accepted and ignored with
 * a notice.  Real-CUDA builds load ops_x.cubin with kuModuleLoad: --module,
 * or for `ce` by default the first existing file of
 * <directory of the stable cubin>/ops_x.cubin and, when the stable cubin
 * lies in <projects>/kuda/cubin/<arch>/, <projects>/llm/build/cubin_<arch>/
 * ops_x.cubin (where kuda/scripts/build_cubins_sm120.sh writes it); no file
 * there is a usage error.  `ce` opens the module before the expensive trunk
 * and head upload.
 *
 * This file is also #included by llm/experimental/tests/test_e2e.c (with
 * main renamed to llm_x_main) so the test exercises the exact ce code path:
 * keep the helpers above main() free of process-global side effects.
 */
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

#include <kuda.h>
#include <llm.h>
#include <llm_ext.h>
#include <llmx_speed.h>

#define X_EXIT_OK 0
#define X_EXIT_FAIL 1
#define X_EXIT_USAGE 2

/* x_ce_engine / x_trunk_build return values besides 0 and -1 */
#define X_REFUSED (-2)

/* Host staging block for the head upload (bytes).  A variable so that
 * test_e2e can force many (and ragged) blocks on the tiny test models. */
#define X_HEAD_BLOCK_BYTES ((size_t)16 << 20)
static size_t x_head_block_bytes = X_HEAD_BLOCK_BYTES;
/* Largest host memory bench is willing to use at once (bytes): H, the
 * teacher logits (or one W staging block once they are freed) and the
 * payload.  W itself is generated and uploaded block by block. */
#define X_BENCH_HOST_MAX ((size_t)2 << 30)
/* Host staging block for bench's W upload (bytes). */
#define X_BENCH_W_BLOCK ((size_t)64 << 20)
/* CPU sim: the "device" memory is host memory too, so the sum of the host
 * arrays and the device buffers is capped as well (bytes). */
#define X_BENCH_SIM_MAX ((size_t)2 << 30)

/* ------------------------------------------------------------------ */
/* small helpers                                                       */
/* ------------------------------------------------------------------ */

static const char *x_ku_str(CUresult r)
{
    const char *s = NULL;

    if (kuGetErrorString(r, &s) != KUDA_SUCCESS || !s)
        return "未知錯誤";
    return s;
}

/* Prints a device error; returns -1. */
static int x_ku_fail(const char *what, CUresult r)
{
    printf("llm_x：%s 失敗：%s（錯誤碼 %d）\n", what, x_ku_str(r), (int)r);
    return -1;
}

static int x_mul(size_t a, size_t b, size_t *out)
{
    if (a != 0 && b > SIZE_MAX / a)
        return -1;
    *out = a * b;
    return 0;
}

static int x_add(size_t a, size_t b, size_t *out)
{
    if (b > SIZE_MAX - a)
        return -1;
    *out = a + b;
    return 0;
}

static int x_alloc(CUdeviceptr *p, size_t bytes, const char *what)
{
    CUresult r;

    *p = 0;
    r = kuMemAlloc(p, bytes);
    if (r != KUDA_SUCCESS) {
        *p = 0;
        printf("llm_x：配置裝置記憶體 %s（%zu 位元組）失敗：%s（錯誤碼 %d）\n",
               what, bytes, x_ku_str(r), (int)r);
        return -1;
    }
    return 0;
}

static void x_free(CUdeviceptr *p)
{
    if (*p)
        (void)kuMemFree(*p);
    *p = 0;
}

static double x_now_ms(void)
{
    struct timespec ts;

    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static const char *x_type_name(uint32_t t)
{
    /* ggml type ids (gguf.h is not part of this tool's interface) */
    switch (t) {
    case 0: return "F32";
    case 1: return "F16";
    case 2: return "Q4_0";
    case 8: return "Q8_0";
    case 12: return "Q4_K";
    case 13: return "Q5_K";
    case 14: return "Q6_K";
    case 30: return "BF16";
    default: return "其他";
    }
}

/* splitmix64, fixed seeds: reproducible data for selftest / bench */
static uint64_t x_rng_state;

static void x_rng_seed(uint64_t s)
{
    x_rng_state = s;
}

static uint64_t x_rng_u64(void)
{
    uint64_t z = (x_rng_state += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

/* uniform in [-a, a) */
static float x_rng_f(float a)
{
    double u = (double)(x_rng_u64() >> 11) * (1.0 / 9007199254740992.0);
    return (float)((2.0 * u - 1.0) * a);
}

/* ------------------------------------------------------------------ */
/* strict argument parsing                                             */
/* ------------------------------------------------------------------ */

/* Decimal unsigned value in [lo, hi]; no sign, no spaces, no suffix. */
static int x_parse_size(const char *opt, const char *s, size_t lo, size_t hi, size_t *out)
{
    unsigned long long v;
    char *end;

    if (!s || !*s || *s < '0' || *s > '9') {
        printf("llm_x：%s 需要非負整數，收到「%s」\n", opt, s ? s : "");
        return -1;
    }
    errno = 0;
    v = strtoull(s, &end, 10);
    if (errno || *end) {
        printf("llm_x：%s 需要非負整數，收到「%s」\n", opt, s);
        return -1;
    }
    if (v < lo || v > hi) {
        printf("llm_x：%s 必須在 %zu 到 %zu 之間，收到 %s\n", opt, lo, hi, s);
        return -1;
    }
    *out = (size_t)v;
    return 0;
}

/* Comma-separated token ids, each in [0, INT_MAX]; *ids is malloc'd. */
static int x_parse_ids(const char *s, int **ids, size_t *n)
{
    size_t cap = 1, k = 0;
    const char *p;
    int *v;

    *ids = NULL;
    *n = 0;
    if (!s || !*s) {
        printf("llm_x：--ids 不能是空的\n");
        return -1;
    }
    for (p = s; *p; p++)
        if (*p == ',')
            cap++;
    v = (int *)malloc(cap * sizeof(int));
    if (!v) {
        printf("llm_x：記憶體不足\n");
        return -1;
    }
    p = s;
    for (;;) {
        unsigned long long x;
        char *end;

        if (*p < '0' || *p > '9') {
            printf("llm_x：--ids 的第 %zu 項不是非負整數（「%s」）\n", k + 1, s);
            free(v);
            return -1;
        }
        errno = 0;
        x = strtoull(p, &end, 10);
        if (errno || x > INT_MAX || (*end != ',' && *end != '\0')) {
            printf("llm_x：--ids 的第 %zu 項無效（「%s」）\n", k + 1, s);
            free(v);
            return -1;
        }
        v[k++] = (int)x;
        if (*end == '\0')
            break;
        p = end + 1;
    }
    *ids = v;
    *n = k;
    return 0;
}

/* Matches "--name value" (advancing *i) or "--name=value".
 * Returns 1 on a match with *val set, 0 when argv[*i] is another option,
 * -1 when the value is missing. */
static int x_opt(int argc, char **argv, int *i, const char *name, const char **val)
{
    const char *a = argv[*i];
    size_t n = strlen(name);

    if (strncmp(a, name, n) != 0)
        return 0;
    if (a[n] == '=') {
        *val = a + n + 1;
        return 1;
    }
    if (a[n] != '\0')
        return 0;
    if (*i + 1 >= argc) {
        printf("llm_x：%s 後面缺少參數值\n", name);
        return -1;
    }
    *val = argv[++*i];
    return 1;
}

static int x_is_help(const char *a)
{
    return strcmp(a, "-h") == 0 || strcmp(a, "--help") == 0;
}

/* ------------------------------------------------------------------ */
/* help texts                                                          */
/* ------------------------------------------------------------------ */

/* Stable cubin of the help examples: the sim loads the committed sm_87
 * image, the real card (RTX 5090) the sm_120 one of build_cubins_sm120.sh. */
#ifdef KUDA_SIM
#define X_EX_CUBIN "kuda/cubin/ops.cubin"
#else
#define X_EX_CUBIN "kuda/cubin/sm_120/ops.cubin"
#endif

static void x_help_main(void)
{
    printf(
        "llm_x - 實驗性工具：RMSNorm 權重折疊、分塊交叉熵、Top-K＋尾桶 KL\n"
        "（實驗層，不是穩定版 llm 的一部分；介面隨時可能改變）\n"
        "\n"
        "用法：llm_x <子命令> [選項]      各子命令的說明：llm_x <子命令> --help\n"
        "\n"
        "子命令：\n"
        "  selftest   快速自我檢查：主機參考實作與裝置路徑互相比對（幾秒鐘）\n"
        "  fold       把 RMSNorm 權重折疊進後面的線性層，另存一份 GGUF\n"
        "  ce         用模型的 lm_head 算一串 token 的平均下一個 token 交叉熵（分塊，不展開 N×V logits）\n"
        "  bench      用隨機資料量測 CE 與 KL 每一遍的耗時\n"
        "\n"
        "範例：\n"
        "  llm_x selftest\n"
        "  llm_x selftest --module llm/build/cubin_sm_120/ops_x.cubin     （真顯卡的第一步）\n"
        "  llm_x fold model.gguf model.folded.gguf\n"
        "  llm_x ce model.gguf --cubin " X_EX_CUBIN " --ids 1,7,42,3,99 --check\n"
        "  llm_x bench --n 64 --v 32000 --e 1024 --k 32 --chunk 4096\n"
        "\n"
        "結束碼：0 成功；1 失敗；2 用法錯誤。\n");
#ifdef KUDA_SIM
    printf("這個執行檔是 CPU 模擬版：實驗核心模組一律用內建的 ops_x，--module 會被忽略。\n");
#else
    printf("這個執行檔是真顯卡版（路線 B1）：實驗核心模組 ops_x.cubin 由\n"
           "kuda/scripts/build_cubins_sm120.sh 產生（預設在 llm/build/cubin_sm_120/）。\n");
#endif
}

static void x_help_selftest(void)
{
    printf(
        "用法：llm_x selftest [--module <ops_x.cubin>]\n"
        "\n"
        "用固定的小型隨機資料檢查三個實驗功能：主機 FP64 參考實作（折疊恆等式、\n"
        "llm/experimental/DESIGN.md 3.3 的算例），以及裝置路徑 llmx_dev_ce／llmx_dev_kl_tail\n"
        "和參考實作的差距（損失與梯度，容許誤差同 llm/experimental/DESIGN.md 3.2）。\n"
        "裝置路徑另外跑一組對抗性的小案例：K＝V（老師尾桶是空的）、學生尾桶極小（< 1e-7）、\n"
        "尾桶比值 r 接近 1、log r > 88、chunk＝1 的 KL，以及 H 有 NaN、W 有 +Inf 或 NaN 時\n"
        "必須由有限值檢查回報錯誤（回傳 -1），之後同一個 handle 仍可使用。\n"
        "自己建立 context，不載入模型。\n"
        "\n"
        "  --module <檔>  實驗核心模組 ops_x.cubin（真顯卡版必填；模擬版忽略）\n"
        "\n"
        "最後一行固定是「llm_x selftest: N passed, M failed」。全部通過時結束碼 0。\n"
        "\n"
        "範例：\n"
        "  llm_x selftest\n"
        "  llm_x selftest --module llm/build/cubin_sm_120/ops_x.cubin\n");
}

static void x_help_fold(void)
{
    printf(
        "用法：llm_x fold <輸入.gguf> <輸出.gguf>\n"
        "\n"
        "把每個 RMSNorm 的權重 g 乘進讀它的線性層（W[r][j] *= g[j]），再把 g 設成 1.0。\n"
        "只在 norm 和它所有的線性層都是 F32 時才折疊（全有或全無）；量化的權重會原封不動\n"
        "地略過並說明原因。支援 llama、mistral、qwen2、qwen3、phi3；其他架構（含 gemma 系列）\n"
        "會拒絕，也不會產生輸出檔。輸入和輸出不能是同一個檔。\n"
        "輸出先寫到同一個目錄的暫存檔 <輸出>.tmp.<行程編號>.<n>，檢查無誤後才改名成 <輸出>；\n"
        "折疊被中斷（例如 Ctrl-C，或超過檔案大小限制）時這個暫存檔可能留下來，可以放心刪掉。\n"
        "張量大小、型別、位移與中繼資料都不變；在這個引擎裡解碼速度預期不會變快\n"
        "（norm 的核心照樣執行，只是乘上的 g 變成 1.0），這是一個精確的轉換工具。\n"
        "\n"
        "範例：\n"
        "  llm_x fold model.gguf model.folded.gguf\n");
}

static void x_help_ce(void)
{
    printf(
        "用法：llm_x ce <模型.gguf> --cubin <ops.cubin|目錄> --ids a,b,c[,...] [選項]\n"
        "\n"
        "算 token 序列的平均下一個 token 交叉熵：位置 0..n-2 的隱藏狀態由引擎算出\n"
        "（llm_ext_hidden），lm_head 以 F32 上傳，然後用分塊 CE（llmx_dev_ce）計算，\n"
        "目標是 ids[1..n-1]。不支援 lm_head 之後有 softcap 的模型（GGUF 帶有\n"
        "final_logit_softcapping 的檔，一般的 gemma、gemma2 都是），\n"
        "也不支援 llama、mistral、qwen2、qwen3、gemma、gemma2、phi3 以外的架構。\n"
        "\n"
        "  --cubin <檔或目錄>  穩定版核心檔（和 llm --cubin 相同）\n"
        "  --ids <清單>        逗號分隔的 token id，至少 2 個\n"
        "  --module <檔>       實驗核心模組（模擬版忽略）。真顯卡版沒給時依序找：\n"
        "                      1. 穩定版核心檔所在目錄的 ops_x.cubin；\n"
        "                      2. 穩定版核心檔在 <projects>/kuda/cubin/<架構>/ 時，\n"
        "                         <projects>/llm/build/cubin_<架構>/ops_x.cubin\n"
        "                         （kuda/scripts/build_cubins_sm120.sh 的預設輸出位置）；\n"
        "                      都找不到就是用法錯誤（結束碼 2）\n"
        "  --chunk <C>         每次處理的詞彙列數（預設 4096；大於詞彙量時等於整個詞彙）\n"
        "  --ctx <n>           KV 長度（預設＝ids 的個數）\n"
        "  --check             另外用穩定版 llm_step 的 logits 算一次 CE，印出差距；\n"
        "                      差距超過容許值（F32 lm_head：1e-5×max(1,CE)，其他：1e-4×max(1,CE)）\n"
        "                      時結束碼為 1。lm_head 只能是 F32、BF16、Q8_0、Q4_K 或 Q6_K\n"
        "                      （穩定版的矩陣向量乘法不能正確處理其他型別，例如 Q5_K）\n"
        "\n"
        "範例：\n"
        "  llm_x ce model.gguf --cubin " X_EX_CUBIN " --ids 1,7,42,3,99,200 --chunk 64 --check\n");
}

static void x_help_bench(void)
{
    printf(
        "用法：llm_x bench [--n N] [--v V] [--e E] [--k K] [--chunk C] [--iters I] [--module <ops_x.cubin>]\n"
        "\n"
        "用隨機的 H[N×E]、W[V×E] 量測分塊 CE 與 Top-K＋尾桶 KL：只算損失（第 1 遍）與\n"
        "損失加梯度（兩遍）的每次耗時（在 kuStreamSynchronize 前後用 clock_gettime 計時），\n"
        "並列出 logits 緩衝區的峰值（由大小計算，不是查詢出來的）。自己建立 context。\n"
        "開頭印出 GEMM 模式（LLMX_DEV_TILED／LLM_X5090）；計時之後另外跑一次 CE 與 KL 的\n"
        "完整梯度，把 gH 與每一塊 gW 讀回主機，印出兩行梯度摘要（FNV-1a 64），用來比較兩種\n"
        "GEMM 模式是否逐位元相同（不計時）。\n"
        "\n"
        "  --n N       位置數（預設 32）       --v V      詞彙量（預設 4096）\n"
        "  --e E       隱藏維度（預設 256）    --k K      KL 的 top-K（預設 16，K ≤ V）\n"
        "  --chunk C   分塊列數（預設 1024）   --iters I  重複次數，取平均（預設 3）\n"
        "  --module    實驗核心模組（真顯卡版必填；模擬版忽略）\n"
        "\n"
        "W 分塊產生、逐塊上傳，不會整個放在主機記憶體裡。主機上同時存在的陣列\n"
        "（H、老師 logits N×V×8 位元組或一塊 W 暫存區、Top-K 資料）最多 2 GiB；\n"
        "模擬版的「裝置」記憶體也在主機上，所以主機與裝置合計也最多 2 GiB。\n"
        "超過時結束碼為 2。模擬版量到的是 CPU 模擬器的耗時，和 GPU 效能無關。\n"
        "\n"
        "範例：\n"
        "  llm_x bench --n 8 --v 300 --e 32 --k 4 --chunk 64 --iters 1\n"
        "  llm_x bench --n 64 --v 152064 --e 3584 --k 32 --chunk 8192 \\\n"
        "              --module llm/build/cubin_sm_120/ops_x.cubin      （真顯卡版）\n");
}

/* ------------------------------------------------------------------ */
/* module path                                                         */
/* ------------------------------------------------------------------ */

#ifndef KUDA_SIM
/* Last path component of p[0..n) (no trailing slash expected): *c, *cl. */
static void x_last_comp(const char *p, size_t n, const char **c, size_t *cl)
{
    size_t i = n;

    while (i > 0 && p[i - 1] != '/')
        i--;
    *c = p + i;
    *cl = n - i;
}

/* 1 when s[0..n) is a CUDA architecture directory name: "sm_" followed by
 * digits and an optional lower-case letter (sm_120, sm_90a). */
static int x_is_arch(const char *s, size_t n)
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

/* The second default place of ops_x.cubin, derived from the canonical path
 * of the stable cubin's directory dir: <P>/kuda/cubin/<arch> gives
 * <P>/llm/build/cubin_<arch>/ops_x.cubin (build_cubins_sm120.sh's X_OUT_DIR
 * default).  NULL when the layout does not match (or out of memory). */
static char *x_module_build_path(const char *dir)
{
    char *real = realpath(dir, NULL), *out = NULL;
    const char *arch, *c;
    size_t n, al, cl;

    if (!real)
        return NULL;
    n = strlen(real);
    x_last_comp(real, n, &arch, &al);
    if (x_is_arch(arch, al) && arch > real) {
        n = (size_t)(arch - real) - 1;          /* .../kuda/cubin */
        x_last_comp(real, n, &c, &cl);
        if (cl == 5 && strncmp(c, "cubin", 5) == 0 && c > real) {
            n = (size_t)(c - real) - 1;         /* .../kuda */
            x_last_comp(real, n, &c, &cl);
            if (cl == 4 && strncmp(c, "kuda", 4) == 0) {
                size_t pl = (size_t)(c - real); /* "<P>/" (or "/" at the root) */
                size_t need = pl + sizeof("llm/build/cubin_") - 1 + al + sizeof("/ops_x.cubin");

                out = (char *)malloc(need);
                if (out) {
                    memcpy(out, real, pl);
                    memcpy(out + pl, "llm/build/cubin_", sizeof("llm/build/cubin_") - 1);
                    memcpy(out + pl + sizeof("llm/build/cubin_") - 1, arch, al);
                    strcpy(out + pl + sizeof("llm/build/cubin_") - 1 + al, "/ops_x.cubin");
                }
            }
        }
    }
    free(real);
    return out;
}
#endif

/* Resolves the ops_x module path.  Sim: always NULL (notice when one was
 * given).  Real CUDA: `module` when given; else, when cubin is given, the
 * first existing file of <dir of cubin>/ops_x.cubin and
 * <projects>/llm/build/cubin_<arch>/ops_x.cubin (x_module_build_path);
 * else an error.  *buf receives a malloc'd string when one had to be built.
 * Returns 0 or -1 (usage-level error, message printed). */
static int x_module_path(const char *module, const char *cubin, const char **out, char **buf)
{
    *out = NULL;
    *buf = NULL;
#ifdef KUDA_SIM
    (void)cubin;
    if (module)
        printf("llm_x：注意：CPU 模擬版一律使用內建的實驗核心模組 ops_x，忽略 --module %s\n", module);
    return 0;
#else
    struct stat sb;
    const char *slash = NULL;
    char *dir, *alt;
    size_t dl = 0;
    int isdir;

    if (module) {
        if (!*module) {
            printf("llm_x：--module 不能是空字串\n");
            return -1;
        }
        *out = module;
        if (stat(*out, &sb) != 0)
            printf("llm_x：注意：找不到實驗核心模組 %s（用 kuda/scripts/build_cubins_sm120.sh 產生）\n",
                   *out);
        return 0;
    }
    if (!cubin) {
        printf("llm_x：真顯卡版需要用 --module 指定實驗核心模組 ops_x.cubin\n"
               "（由 kuda/scripts/build_cubins_sm120.sh 產生，預設在 llm/build/cubin_sm_120/ops_x.cubin）\n");
        return -1;
    }
    /* 1. <directory of the stable cubin>/ops_x.cubin */
    isdir = stat(cubin, &sb) == 0 && S_ISDIR(sb.st_mode);
    if (isdir)
        dl = strlen(cubin);
    else if ((slash = strrchr(cubin, '/')) != NULL)
        dl = (size_t)(slash - cubin);
    dir = (char *)malloc(dl + sizeof("/ops_x.cubin"));
    if (!dir) {
        printf("llm_x：記憶體不足\n");
        return -1;
    }
    if (!isdir && !slash) {
        strcpy(dir, ".");
    } else if (dl == 0) {
        strcpy(dir, "/");                       /* cubin directly under / */
    } else {
        memcpy(dir, cubin, dl);
        dir[dl] = '\0';
    }
    *buf = (char *)malloc(strlen(dir) + sizeof("/ops_x.cubin"));
    if (!*buf) {
        free(dir);
        printf("llm_x：記憶體不足\n");
        return -1;
    }
    if (!isdir && !slash)
        strcpy(*buf, "ops_x.cubin");
    else
        sprintf(*buf, "%s%sops_x.cubin", dir, dl == 0 ? "" : "/");
    if (stat(*buf, &sb) == 0 && S_ISREG(sb.st_mode)) {
        free(dir);
        *out = *buf;
        return 0;
    }
    /* 2. <projects>/llm/build/cubin_<arch>/ops_x.cubin */
    alt = x_module_build_path(dir);
    free(dir);
    if (alt && stat(alt, &sb) == 0 && S_ISREG(sb.st_mode)) {
        printf("llm_x：使用實驗核心模組 %s\n", alt);
        free(*buf);
        *buf = alt;
        *out = alt;
        return 0;
    }
    printf("llm_x：找不到實驗核心模組 ops_x.cubin。找過：\n"
           "  %s\n"
           "  %s\n"
           "請先用 kuda/scripts/build_cubins_sm120.sh 產生（預設輸出 llm/build/cubin_<架構>/ops_x.cubin），\n"
           "或用 --module 指定。\n",
           *buf,
           alt ? alt : "（無法從穩定版核心檔的位置推出 <projects>/llm/build/cubin_<架構>/："
                       "它不在 <projects>/kuda/cubin/<架構>/ 底下）");
    free(alt);
    free(*buf);
    *buf = NULL;
    return -1;
#endif
}

/* The stable cubin given to llm_load: a directory means <dir>/ops.cubin
 * (llm_load itself needs the file).  *buf receives a malloc'd string when
 * one had to be built.  Returns the path, or NULL when out of memory. */
static const char *x_cubin_file(const char *cubin, char **buf)
{
    struct stat sb;
    size_t n;

    *buf = NULL;
    if (stat(cubin, &sb) != 0 || !S_ISDIR(sb.st_mode))
        return cubin;
    n = strlen(cubin);
    *buf = (char *)malloc(n + sizeof("/ops.cubin"));
    if (!*buf) {
        printf("llm_x：記憶體不足\n");
        return NULL;
    }
    memcpy(*buf, cubin, n);
    strcpy(*buf + n, "/ops.cubin");
    return *buf;
}

/* ------------------------------------------------------------------ */
/* model trunk + head on the device (shared by ce and test_e2e)        */
/* ------------------------------------------------------------------ */

typedef struct {
    llm_ext_head_info hi;
    size_t N, V, E;
    CUdeviceptr H;   /* [N*E] f32: final-normed hidden state of ids[0..N-1] */
    CUdeviceptr W;   /* [V*E] f32: lm_head rows, dequantised on the host */
} x_trunk;

static void x_trunk_free(x_trunk *t)
{
    x_free(&t->H);
    x_free(&t->W);
}

/* Checks that the loaded model can be used for CE/KL over its lm_head:
 * an allowlisted architecture (probed with an empty head-row read, which
 * applies the same allowlist as llm_ext_hidden) and no final softcap.
 * Returns 0, X_REFUSED (message printed) or -1. */
static int x_head_probe(llm_engine *e, llm_ext_head_info *hi)
{
    float dummy = 0.0f;

    if (llm_ext_api_version() != LLM_EXT_API_VERSION) {
        printf("llm_x：引擎擴充介面版本不符（%d，需要 %d）\n", llm_ext_api_version(),
               LLM_EXT_API_VERSION);
        return -1;
    }
    if (llm_ext_head(e, hi) != 0) {
        printf("llm_x：無法取得 lm_head 的資訊（模型版面不支援，或設了 LLM_Q4F）\n");
        return X_REFUSED;
    }
    if (llm_ext_head_rows_f32(e, 0, 0, &dummy) != 0) {
        printf("llm_x：不支援架構「%s」（只支援 llama、mistral、qwen2、qwen3、gemma、gemma2、phi3）\n",
               hi->arch ? hi->arch : "?");
        return X_REFUSED;
    }
    if (hi->final_softcap > 0.0f) {
        printf("llm_x：架構「%s」在 lm_head 之後有 softcap（%g），logits 不是 W·h，不能用這個 CE 路徑\n",
               hi->arch, (double)hi->final_softcap);
        return X_REFUSED;
    }
    if (hi->rows == 0 || hi->cols == 0 || hi->rows > INT_MAX || hi->cols > INT_MAX) {
        printf("llm_x：lm_head 的大小不支援（%llu × %llu）\n",
               (unsigned long long)hi->rows, (unsigned long long)hi->cols);
        return X_REFUSED;
    }
    return 0;
}

/* Runs ids[0..N-1] through the trunk (positions 0..N-1) and copies each
 * hidden row into t->H, then uploads the head as f32 into t->W.  The engine
 * must be loaded and probed (x_head_probe).  Every id must be < V and N must
 * not exceed the engine context.  Returns 0 or -1 (message printed; device
 * buffers freed). */
static int x_trunk_build(llm_engine *e, const llm_ext_head_info *hi, const int *ids, size_t N,
                         x_trunk *t)
{
    size_t V = (size_t)hi->rows, E = (size_t)hi->cols, bytes, row_bytes, block, r0;
    float *stage = NULL;
    CUresult r;

    memset(t, 0, sizeof(*t));
    t->hi = *hi;
    t->V = V;
    t->E = E;
    t->N = N;
    if (N == 0 || N > (size_t)llm_ctx(e)) {
        printf("llm_x：位置數 %zu 超過引擎的 KV 長度 %d（--ctx 或模型本身的 context 長度太小）\n", N,
               llm_ctx(e));
        return -1;
    }
    for (size_t p = 0; p < N; p++)
        if (ids[p] < 0 || (size_t)ids[p] >= V) {
            printf("llm_x：token id %d 超出詞彙範圍 [0, %zu)\n", ids[p], V);
            return -1;
        }
    row_bytes = E * sizeof(float);
    if (x_mul(N, row_bytes, &bytes) || x_alloc(&t->H, bytes, "H"))
        goto fail;
    if (x_mul(V, row_bytes, &bytes) || x_alloc(&t->W, bytes, "W（lm_head）"))
        goto fail;

    for (size_t p = 0; p < N; p++) {
        CUdeviceptr h = 0;

        if (llm_ext_hidden(e, ids[p], (int)p, &h) != 0) {
            printf("llm_x：引擎在位置 %zu（token %d）算隱藏狀態失敗\n", p, ids[p]);
            goto fail;
        }
        /* *h is only valid until the next engine call: copy it now.
         * llm_ext_hidden synchronised the engine stream.  (The Route B1
         * shim queues every copy and launch on CUDA's single default
         * stream, so the next trunk step and the CE launches are ordered
         * after this copy as well.) */
        r = kuMemcpyDtoD(t->H + (CUdeviceptr)(p * row_bytes), h, row_bytes);
        if (r != KUDA_SUCCESS) {
            x_ku_fail("複製隱藏狀態（kuMemcpyDtoD）", r);
            goto fail;
        }
    }

    block = x_head_block_bytes / row_bytes;
    if (block == 0)
        block = 1;
    if (block > V)
        block = V;
    stage = (float *)malloc(block * row_bytes);
    if (!stage) {
        printf("llm_x：記憶體不足（lm_head 暫存區）\n");
        goto fail;
    }
    for (r0 = 0; r0 < V; r0 += block) {
        size_t nr = V - r0 < block ? V - r0 : block;

        if (llm_ext_head_rows_f32(e, r0, nr, stage) != 0) {
            printf("llm_x：讀取 lm_head 第 %zu..%zu 列失敗\n", r0, r0 + nr - 1);
            goto fail;
        }
        r = kuMemcpyHtoD(t->W + (CUdeviceptr)(r0 * row_bytes), stage, nr * row_bytes);
        if (r != KUDA_SUCCESS) {
            x_ku_fail("上傳 lm_head（kuMemcpyHtoD）", r);
            goto fail;
        }
    }
    free(stage);
    return 0;

fail:
    free(stage);
    x_trunk_free(t);
    return -1;
}

/* 1 when the stable engine's matrix-vector path computes llm_step logits
 * correctly for a head of this ggml type: F32 and BF16 (f32 GEMV), Q4_K and
 * Q6_K (their own kernels) and Q8_0 (newer engines expand it to f32 on the
 * device; older ones refuse to load such a head).  The engine sends every
 * other quantised head, e.g. Q5_K, to the Q6_K kernel, which then reads the
 * wrong bytes (an engine bug, not fixed here). */
static int x_stable_head_ok(uint32_t t)
{
    return t == 0 || t == 30 || t == 8 || t == 12 || t == 14;
}

/* Mean next-token CE from llm_step logits (the stable path) in double.
 * Resets the sticky greedy decode state first.  Returns 0 or -1. */
static int x_ce_stable(llm_engine *e, const int *ids, size_t N, size_t V, double *ce)
{
    float *z = (float *)malloc(V * sizeof(float));
    double sum = 0.0;

    if (!z) {
        printf("llm_x：記憶體不足\n");
        return -1;
    }
    llm_ext_reset_decode_state(e);
    for (size_t p = 0; p < N; p++) {
        double m = -INFINITY, s = 0.0;

        if (llm_step(e, ids[p], (int)p, z) != 0) {
            printf("llm_x：llm_step 在位置 %zu 失敗\n", p);
            free(z);
            return -1;
        }
        for (size_t v = 0; v < V; v++)
            if ((double)z[v] > m)
                m = z[v];
        for (size_t v = 0; v < V; v++)
            s += exp((double)z[v] - m);
        sum += m + log(s) - (double)z[ids[p + 1]];
    }
    free(z);
    *ce = sum / (double)N;
    return 0;
}

typedef struct {
    llm_ext_head_info hi;
    size_t N, V, E, chunk;
    double ce, ppl;
    llmx_dev_stats st;
    int have_ref;
    double ce_ref;   /* from llm_step logits (with check) */
    double tol;      /* tolerance used for |ce - ce_ref| */
    int tiled;       /* llmx_dev_tiled of the handle that computed ce */
    unsigned modes;  /* llmx_dev_modes of that handle */
} x_ce_result;

/* Tolerance of the CE comparison (device path over the f32 head vs stable
 * llm_step logits): DESIGN 3.6(b). */
static double x_ce_tol(uint32_t head_type, double ce)
{
    double scale = fabs(ce) > 1.0 ? fabs(ce) : 1.0;
    return (head_type == 0 ? 1e-5 : 1e-4) * scale;
}

/* The `ce` computation on a loaded engine: n ids give N = n-1 positions.
 * module: ops_x path (real CUDA) or NULL (sim).  chunk 0 = 4096.
 * check: also compute the CE from llm_step logits (refused for a head type
 * the stable path mishandles, x_stable_head_ok).  The experimental module is
 * opened before the trunk and head upload, so a missing or unloadable
 * module fails fast.
 * Returns 0, X_REFUSED (unsupported model, message printed) or -1. */
static int x_ce_engine(llm_engine *e, const char *module, const int *ids, size_t n,
                       size_t chunk, int check, x_ce_result *res)
{
    CUcontext ctx;
    CUstream st;
    llmx_dev *d = NULL;
    x_trunk t;
    int rc;

    memset(res, 0, sizeof(*res));
    if (n < 2) {
        printf("llm_x：--ids 至少要有 2 個 token\n");
        return -1;
    }
    rc = x_head_probe(e, &res->hi);
    if (rc != 0)
        return rc;
    res->N = n - 1;
    res->V = (size_t)res->hi.rows;
    res->E = (size_t)res->hi.cols;
    res->chunk = chunk ? chunk : 4096;
    for (size_t i = 0; i < n; i++)
        if (ids[i] < 0 || (size_t)ids[i] >= res->V) {
            printf("llm_x：token id %d 超出詞彙範圍 [0, %zu)\n", ids[i], res->V);
            return -1;
        }
    if (check && !x_stable_head_ok(res->hi.ggml_type)) {
        printf("llm_x：--check 要用穩定版 llm_step 的 logits 對照，但穩定版的矩陣向量乘法不能正確處理\n"
               "%s 型別的 lm_head（會把它當成別的量化格式讀，算出錯誤的 logits）；\n"
               "對照只支援 F32、BF16、Q8_0、Q4_K、Q6_K。不加 --check 可以照常算 CE。\n",
               x_type_name(res->hi.ggml_type));
        return X_REFUSED;
    }
    if (llm_ext_device(e, &ctx, &st) != 0) {
        printf("llm_x：無法取得引擎的裝置 context\n");
        return -1;
    }
    d = llmx_dev_open(ctx, st, module);
    if (!d)
        return -1;
    res->tiled = llmx_dev_tiled(d);
    res->modes = llmx_dev_modes(d);
    if (x_trunk_build(e, &res->hi, ids, res->N, &t) != 0) {
        llmx_dev_close(d);
        return -1;
    }
    if (llmx_dev_ce(d, t.H, t.W, ids + 1, res->N, res->V, res->E, res->chunk, &res->ce, 0,
                    NULL, NULL, &res->st) != 0) {
        printf("llm_x：分塊交叉熵（llmx_dev_ce）失敗：%s\n", llmx_dev_error(d));
        llmx_dev_close(d);
        x_trunk_free(&t);
        return -1;
    }
    llmx_dev_close(d);
    x_trunk_free(&t);
    res->ppl = exp(res->ce);
    if (check) {
        if (x_ce_stable(e, ids, res->N, res->V, &res->ce_ref) != 0)
            return -1;
        res->have_ref = 1;
        res->tol = x_ce_tol(res->hi.ggml_type, res->ce_ref);
    }
    return 0;
}

/* Which GEMM kernels a handle runs (llmx_dev_tiled), for the printed logs. */
static const char *x_gemm_mode(int tiled)
{
    return tiled ? "分塊（x_gemm_*_tile；LLMX_DEV_TILED／LLM_X5090）"
                 : "未分塊（x_gemm_nt／x_gemm_nn_acc／x_gemm_tn）";
}

/* The other opt-in parts of a handle (llmx_dev_modes), one line after the
 * GEMM mode line; nothing when none is on. */
static void x_parts_line(const char *indent, unsigned modes)
{
    if (!(modes & (LLMX_DEV_MODE_KEEP | LLMX_DEV_MODE_STORE_Z | LLMX_DEV_MODE_FUSED_P1)))
        return;
    printf("%s其他選用部分：%s%s%s\n", indent,
           (modes & LLMX_DEV_MODE_KEEP) ? "暫存區留在 handle（LLMX_DEV_KEEP）　" : "",
           (modes & LLMX_DEV_MODE_STORE_Z) ? "保留第 1 遍的 logits（LLMX_DEV_STORE_Z）　" : "",
           (modes & LLMX_DEV_MODE_FUSED_P1) ? "融合的 CE 第 1 遍（LLMX_DEV_FUSED_P1，改變 fp32 捨入）"
                                             : "");
}

/* ------------------------------------------------------------------ */
/* own context (selftest, bench)                                       */
/* ------------------------------------------------------------------ */

typedef struct {
    CUcontext ctx;
    CUstream st;
    llmx_dev *d;
} x_own;

static int x_own_open(x_own *o, const char *module)
{
    CUdevice dev;
    CUresult r;
    char name[128];

    memset(o, 0, sizeof(*o));
    r = kuInit(0);
    if (r != KUDA_SUCCESS)
        return x_ku_fail("kuInit", r);
    r = kuDeviceGet(&dev, 0);
    if (r != KUDA_SUCCESS)
        return x_ku_fail("kuDeviceGet", r);
    if (kuDeviceGetName(name, (int)sizeof(name), dev) == KUDA_SUCCESS)
        printf("裝置 0：%s\n", name);
    r = kuCtxCreate(&o->ctx, 0, dev);
    if (r != KUDA_SUCCESS) {
        o->ctx = NULL;
        return x_ku_fail("kuCtxCreate", r);
    }
    r = kuStreamCreate(&o->st, 0);
    if (r != KUDA_SUCCESS) {
        o->st = NULL;
        (void)kuCtxDestroy(o->ctx);
        o->ctx = NULL;
        return x_ku_fail("kuStreamCreate", r);
    }
    o->d = llmx_dev_open(o->ctx, o->st, module);
    if (!o->d) {
        (void)kuStreamDestroy(o->st);
        (void)kuCtxDestroy(o->ctx);
        memset(o, 0, sizeof(*o));
        return -1;
    }
    return 0;
}

static void x_own_close(x_own *o)
{
    if (o->d)
        llmx_dev_close(o->d);   /* synchronises the stream before unloading */
    if (o->st)
        (void)kuStreamDestroy(o->st);
    if (o->ctx)
        (void)kuCtxDestroy(o->ctx);
    memset(o, 0, sizeof(*o));
}

/* ------------------------------------------------------------------ */
/* selftest                                                            */
/* ------------------------------------------------------------------ */

static int xs_pass, xs_fail;

static void xs_check(int ok, const char *what, double got, double tol)
{
    if (ok)
        xs_pass++;
    else
        xs_fail++;
    if (tol >= 0)
        printf("  %s  %s（%.3e，容許 %.1e）\n", ok ? "通過" : "失敗", what, got, tol);
    else
        printf("  %s  %s\n", ok ? "通過" : "失敗", what);
}

/* max|a - b| / max|b| (0/0 = 0; max|b| == 0 -> absolute error) */
static double xs_rel(const double *a, const double *b, size_t n)
{
    double md = 0.0, mb = 0.0;

    for (size_t i = 0; i < n; i++) {
        double dd = fabs(a[i] - b[i]);
        if (dd > md || dd != dd)
            md = dd;
        if (fabs(b[i]) > mb)
            mb = fabs(b[i]);
    }
    return mb > 0.0 ? md / mb : md;
}

typedef struct {
    double *gW;     /* host [V*E] */
    size_t E;
    size_t next;    /* next expected row0 */
    int bad;
} xs_gw_sink;

static int xs_gw_cb(void *user, size_t row0, size_t nrows, CUdeviceptr gWb)
{
    xs_gw_sink *s = (xs_gw_sink *)user;
    size_t cnt = nrows * s->E;
    float *tmp;
    CUresult r;

    if (row0 != s->next) {
        s->bad = 1;
        return 1;
    }
    s->next = row0 + nrows;
    tmp = (float *)malloc(cnt * sizeof(float));
    if (!tmp) {
        s->bad = 1;
        return 1;
    }
    r = kuMemcpyDtoH(tmp, gWb, cnt * sizeof(float));
    if (r != KUDA_SUCCESS) {
        free(tmp);
        s->bad = 1;
        return 1;
    }
    for (size_t i = 0; i < cnt; i++)
        s->gW[row0 * s->E + i] = tmp[i];
    free(tmp);
    return 0;
}

/* Host-only checks: API versions, fold identity, the worked example of
 * DESIGN 3.3 and the chunked == full CE identity. */
static void xs_host(void)
{
    double W[3 * 5], g[5], ref[3 * 5], md = 0.0;
    double zT[3] = {0.0, 0.0, 0.0}, zS[3] = {0.0, 0.0, -5.0};
    double tl[2], lz, lpt, loss = 0.0, gz[3];
    double exp_g[3] = {0.164988, 0.164988, -0.329976};
    int ids[2];
    llmx_topk tk;
    int rc;

    xs_check(llmx_speed_api_version() == LLMX_SPEED_API_VERSION,
             "llmx_speed 介面版本一致", -1, -1);
    xs_check(llm_ext_api_version() == LLM_EXT_API_VERSION, "llm_ext 介面版本一致", -1, -1);

    x_rng_seed(11);
    for (int i = 0; i < 15; i++)
        W[i] = ref[i] = x_rng_f(2.0f);
    for (int j = 0; j < 5; j++)
        g[j] = x_rng_f(1.5f);
    for (int r = 0; r < 3; r++)
        for (int j = 0; j < 5; j++)
            ref[r * 5 + j] *= g[j];
    llmx_fold_cols_f64(W, 3, 5, g);
    for (int i = 0; i < 15; i++)
        if (fabs(W[i] - ref[i]) > md)
            md = fabs(W[i] - ref[i]);
    xs_check(md == 0.0, "折疊恆等式 W[r][j]*g[j]（FP64，應完全相等）", md, 0.0);

    /* DESIGN 3.3 worked example: V=3, K=2, teacher (0,0,0), student (0,0,-5) */
    rc = llmx_topk_from_logits(zT, 1, 3, 2, ids, tl, &lz, &lpt);
    xs_check(rc == 0 && ids[0] == 0 && ids[1] == 1, "Top-K 選取（同分時小的 id 優先）", -1, -1);
    tk.K = 2;
    tk.ids = ids;
    tk.logit = tl;
    tk.logZ = &lz;
    tk.log_ptail = &lpt;
    rc = llmx_ref_kl_tail_logits(zS, &tk, 1, 3, &loss, gz);
    xs_check(rc == 0 && fabs(loss - 1.2645648698) <= 1e-9,
             "算例（V=3、K=2，老師 logits (0,0,0)，學生 (0,0,-5)）KL_tail = 1.2645648698", fabs(loss - 1.2645648698), 1e-9);
    md = 0.0;
    for (int i = 0; i < 3; i++)
        if (fabs(gz[i] - exp_g[i]) > md)
            md = fabs(gz[i] - exp_g[i]);
    xs_check(rc == 0 && md <= 1e-6, "同一個算例的梯度 (0.164988, 0.164988, -0.329976)", md, 1e-6);

    /* chunked == full in FP64 */
    {
        enum { N = 3, V = 37, E = 6 };
        double H[N * E], Wd[V * E], l1, l2, g1[N * E], g2[N * E], w1[V * E], w2[V * E];
        int y[N] = {0, 36, 17};

        x_rng_seed(12);
        for (int i = 0; i < N * E; i++)
            H[i] = x_rng_f(1.0f);
        for (int i = 0; i < V * E; i++)
            Wd[i] = x_rng_f(1.0f);
        rc = llmx_ref_ce_full(H, Wd, y, N, V, E, &l1, g1, w1);
        rc |= llmx_ref_ce_chunked(H, Wd, y, N, V, E, 5, &l2, g2, w2);
        md = fabs(l1 - l2);
        if (xs_rel(g2, g1, N * E) > md)
            md = xs_rel(g2, g1, N * E);
        if (xs_rel(w2, w1, V * E) > md)
            md = xs_rel(w2, w1, V * E);
        xs_check(rc == 0 && md <= 1e-13, "FP64 分塊 CE（chunk=5）＝完整 CE（損失與梯度）", md, 1e-13);
    }
}

/* Device checks on fixed random data: CE and KL vs the FP64 references. */
static void xs_device(x_own *o)
{
    enum { N = 5, V = 300, E = 40, K = 8 };
    static const size_t chunks[] = {64, 1, V + 11};
    float *Hf = NULL, *Wf = NULL, *gHf = NULL;
    double *H = NULL, *W = NULL, *gH = NULL, *gW = NULL, *gHr = NULL, *gWr = NULL;
    double *zT = NULL, *zS = NULL, tl[N * K], lz[N], lpt[N];
    int y[N] = {0, 299, 64, 63, 128};
    int ids[N * K];
    CUdeviceptr dH = 0, dW = 0, dgH = 0;
    llmx_topk tk;
    llmx_dev_stats st;
    xs_gw_sink sink;
    double loss, lref, e1, e2;
    char what[160];
    int rc;

    Hf = (float *)malloc(sizeof(float) * N * E);
    Wf = (float *)malloc(sizeof(float) * V * E);
    gHf = (float *)malloc(sizeof(float) * N * E);
    H = (double *)malloc(sizeof(double) * N * E);
    W = (double *)malloc(sizeof(double) * V * E);
    gH = (double *)malloc(sizeof(double) * N * E);
    gW = (double *)malloc(sizeof(double) * V * E);
    gHr = (double *)malloc(sizeof(double) * N * E);
    gWr = (double *)malloc(sizeof(double) * V * E);
    zT = (double *)malloc(sizeof(double) * N * V);
    zS = (double *)malloc(sizeof(double) * N * V);
    if (!Hf || !Wf || !gHf || !H || !W || !gH || !gW || !gHr || !gWr || !zT || !zS) {
        xs_check(0, "配置主機記憶體", -1, -1);
        goto out;
    }
    x_rng_seed(21);
    for (int i = 0; i < N * E; i++)
        H[i] = Hf[i] = x_rng_f(1.0f);
    for (int i = 0; i < V * E; i++)
        W[i] = Wf[i] = x_rng_f(0.5f);
    if (x_alloc(&dH, sizeof(float) * N * E, "H") || x_alloc(&dW, sizeof(float) * V * E, "W") ||
        x_alloc(&dgH, sizeof(float) * N * E, "gH") ||
        kuMemcpyHtoD(dH, Hf, sizeof(float) * N * E) != KUDA_SUCCESS ||
        kuMemcpyHtoD(dW, Wf, sizeof(float) * V * E) != KUDA_SUCCESS) {
        xs_check(0, "準備裝置記憶體", -1, -1);
        goto out;
    }

    /* CE, loss + gH + gW (callback), ragged last chunk */
    if (llmx_ref_ce_full(H, W, y, N, V, E, &lref, gHr, gWr) != 0) {
        xs_check(0, "CE 參考實作", -1, -1);
        goto out;
    }
    for (size_t c = 0; c < sizeof(chunks) / sizeof(chunks[0]); c++) {
        int full = c == 0;

        memset(&sink, 0, sizeof(sink));
        sink.gW = gW;
        sink.E = E;
        memset(gW, 0, sizeof(double) * V * E);
        rc = llmx_dev_ce(o->d, dH, dW, y, N, V, E, chunks[c], &loss, full ? dgH : 0,
                         full ? xs_gw_cb : NULL, full ? &sink : NULL, &st);
        if (rc != 0) {
            snprintf(what, sizeof(what), "裝置 CE（N=%d V=%d E=%d chunk=%zu）：%s", N, V, E,
                     chunks[c], llmx_dev_error(o->d));
            xs_check(0, what, -1, -1);
            continue;
        }
        e1 = fabs(loss - lref);
        snprintf(what, sizeof(what), "裝置 CE 損失（chunk=%zu）vs FP64", chunks[c]);
        xs_check(e1 <= 1e-5 * (fabs(lref) > 1 ? fabs(lref) : 1), what, e1,
                 1e-5 * (fabs(lref) > 1 ? fabs(lref) : 1));
        snprintf(what, sizeof(what), "logits 峰值 = N×min(chunk,V)×4（保留 logits 時 N×V×4；chunk=%zu）",
                 chunks[c]);
        xs_check(st.peak_logit_bytes ==
                         (size_t)N * (st.stored_logits ? V : chunks[c] < V ? chunks[c] : V) * 4 &&
                     st.full_logit_bytes == (size_t)N * V * 4,
                 what, -1, -1);
        if (!full)
            continue;
        if (kuMemcpyDtoH(gHf, dgH, sizeof(float) * N * E) != KUDA_SUCCESS) {
            xs_check(0, "讀回 gH", -1, -1);
            continue;
        }
        for (int i = 0; i < N * E; i++)
            gH[i] = gHf[i];
        e1 = xs_rel(gH, gHr, N * E);
        xs_check(e1 <= 3e-5, "裝置 CE 梯度 gH（相對 max|ref|）", e1, 3e-5);
        e2 = xs_rel(gW, gWr, V * E);
        xs_check(!sink.bad && sink.next == V && e2 <= 3e-5,
                 "裝置 CE 梯度 gW（回呼逐塊收集，相對 max|ref|）", e2, 3e-5);
    }

    /* KL: random teacher logits, payload with log_ptail */
    for (int i = 0; i < N * V; i++)
        zT[i] = 3.0 * x_rng_f(1.0f);
    if (llmx_topk_from_logits(zT, N, V, K, ids, tl, lz, lpt) != 0) {
        xs_check(0, "建立 Top-K 資料", -1, -1);
        goto out;
    }
    tk.K = K;
    tk.ids = ids;
    tk.logit = tl;
    tk.logZ = lz;
    tk.log_ptail = lpt;
    if (llmx_ref_kl_tail(H, W, &tk, N, V, E, 64, &lref, gHr, gWr) != 0) {
        xs_check(0, "KL 參考實作", -1, -1);
        goto out;
    }
    memset(&sink, 0, sizeof(sink));
    sink.gW = gW;
    sink.E = E;
    memset(gW, 0, sizeof(double) * V * E);
    rc = llmx_dev_kl_tail(o->d, dH, dW, &tk, N, V, E, 64, &loss, dgH, xs_gw_cb, &sink, &st);
    if (rc != 0) {
        snprintf(what, sizeof(what), "裝置 KL（K=%d chunk=64）：%s", K, llmx_dev_error(o->d));
        xs_check(0, what, -1, -1);
    } else {
        e1 = fabs(loss - lref);
        xs_check(e1 <= 1e-5 * (fabs(lref) > 1 ? fabs(lref) : 1), "裝置 KL_tail 損失 vs FP64", e1,
                 1e-5 * (fabs(lref) > 1 ? fabs(lref) : 1));
        if (kuMemcpyDtoH(gHf, dgH, sizeof(float) * N * E) != KUDA_SUCCESS) {
            xs_check(0, "讀回 gH", -1, -1);
        } else {
            for (int i = 0; i < N * E; i++)
                gH[i] = gHf[i];
            e1 = xs_rel(gH, gHr, N * E);
            xs_check(e1 <= 3e-5, "裝置 KL 梯度 gH（相對 max|ref|）", e1, 3e-5);
            e2 = xs_rel(gW, gWr, V * E);
            xs_check(!sink.bad && sink.next == V && e2 <= 3e-5, "裝置 KL 梯度 gW（相對 max|ref|）",
                     e2, 3e-5);
        }
    }

    /* KL with teacher == student (payload from the student's own logits):
     * the loss must vanish up to f32 rounding */
    for (int n = 0; n < N; n++)
        for (int v = 0; v < V; v++) {
            double s = 0.0;
            for (int k = 0; k < E; k++)
                s += H[n * E + k] * W[v * E + k];
            zS[n * V + v] = s;
        }
    if (llmx_topk_from_logits(zS, N, V, K, ids, tl, lz, lpt) != 0 ||
        llmx_dev_kl_tail(o->d, dH, dW, &tk, N, V, E, 7, &loss, 0, NULL, NULL, &st) != 0) {
        snprintf(what, sizeof(what), "裝置 KL（老師＝學生）：%s", llmx_dev_error(o->d));
        xs_check(0, what, -1, -1);
    } else {
        xs_check(fabs(loss) <= 1e-5, "裝置 KL 老師＝學生時損失約為 0", fabs(loss), 1e-5);
    }

    /* error path: target out of range -> -1 with a message; handle reusable */
    {
        int ybad[N] = {0, 1, V, 2, 3};

        rc = llmx_dev_ce(o->d, dH, dW, ybad, N, V, E, 64, &loss, 0, NULL, NULL, NULL);
        xs_check(rc == -1 && llmx_dev_error(o->d)[0] != '\0',
                 "目標 id 超出範圍時回傳 -1 並留下錯誤訊息", -1, -1);
        rc = llmx_dev_ce(o->d, dH, dW, y, N, V, E, 64, &loss, 0, NULL, NULL, NULL);
        xs_check(rc == 0 && llmx_dev_error(o->d)[0] == '\0',
                 "錯誤之後同一個 handle 仍可正常使用", -1, -1);
    }

out:
    x_free(&dH);
    x_free(&dW);
    x_free(&dgH);
    free(Hf);
    free(Wf);
    free(gHf);
    free(H);
    free(W);
    free(gH);
    free(gW);
    free(gHr);
    free(gWr);
    free(zT);
    free(zS);
}

/* ---- adversarial device cases (ported from tests/test_dev.c) ---------- */

/* A small problem: f32 H, W on the host and the device, their double
 * copies and the double logits z = W h of the f32 values. */
typedef struct {
    size_t N, V, E;
    float *Hf, *Wf;
    double *H, *W, *z;
    CUdeviceptr dH, dW;
} xs_prob;

static void xs_prob_free(xs_prob *p)
{
    x_free(&p->dH);
    x_free(&p->dW);
    free(p->Hf);
    free(p->Wf);
    free(p->H);
    free(p->W);
    free(p->z);
    memset(p, 0, sizeof(*p));
}

/* Refreshes the double copies and the logits from Hf/Wf and uploads both.
 * Returns 0 or -1. */
static int xs_prob_sync(xs_prob *p)
{
    for (size_t i = 0; i < p->N * p->E; i++)
        p->H[i] = p->Hf[i];
    for (size_t i = 0; i < p->V * p->E; i++)
        p->W[i] = p->Wf[i];
    for (size_t n = 0; n < p->N; n++)
        for (size_t v = 0; v < p->V; v++) {
            double a = 0.0;
            for (size_t k = 0; k < p->E; k++)
                a += p->H[n * p->E + k] * p->W[v * p->E + k];
            p->z[n * p->V + v] = a;
        }
    if (kuMemcpyHtoD(p->dH, p->Hf, p->N * p->E * 4) != KUDA_SUCCESS ||
        kuMemcpyHtoD(p->dW, p->Wf, p->V * p->E * 4) != KUDA_SUCCESS)
        return -1;
    return 0;
}

/* Random H, W in [-1, 1), W then scaled so that max|z| == zmax (as
 * test_dev's problem_init).  Returns 0 or -1 (check printed). */
static int xs_prob_init(xs_prob *p, size_t N, size_t V, size_t E, double zmax)
{
    double m = 0.0, f;

    memset(p, 0, sizeof(*p));
    p->N = N;
    p->V = V;
    p->E = E;
    p->Hf = (float *)malloc(N * E * 4);
    p->Wf = (float *)malloc(V * E * 4);
    p->H = (double *)malloc(N * E * 8);
    p->W = (double *)malloc(V * E * 8);
    p->z = (double *)malloc(N * V * 8);
    if (!p->Hf || !p->Wf || !p->H || !p->W || !p->z || x_alloc(&p->dH, N * E * 4, "H") ||
        x_alloc(&p->dW, V * E * 4, "W")) {
        xs_check(0, "準備對抗性案例的記憶體", -1, -1);
        xs_prob_free(p);
        return -1;
    }
    for (size_t i = 0; i < N * E; i++)
        p->Hf[i] = x_rng_f(1.0f);
    for (size_t i = 0; i < V * E; i++)
        p->Wf[i] = x_rng_f(1.0f);
    if (xs_prob_sync(p) != 0)
        goto fail;
    for (size_t i = 0; i < N * V; i++)
        if (fabs(p->z[i]) > m)
            m = fabs(p->z[i]);
    f = m > 0.0 ? zmax / m : 1.0;
    for (size_t i = 0; i < V * E; i++)
        p->Wf[i] = (float)(p->Wf[i] * f);
    if (xs_prob_sync(p) != 0)
        goto fail;
    return 0;
fail:
    xs_check(0, "上傳對抗性案例的資料", -1, -1);
    xs_prob_free(p);
    return -1;
}

/* log-sum-exp of z[0..n) in double, entries with skip[i] != 0 left out */
static double xs_lse(const double *z, size_t n, const unsigned char *skip)
{
    double m = -INFINITY, s = 0.0;

    for (size_t i = 0; i < n; i++)
        if ((!skip || !skip[i]) && z[i] > m)
            m = z[i];
    if (m == -INFINITY)
        return -INFINITY;
    for (size_t i = 0; i < n; i++)
        if (!skip || !skip[i])
            s += exp(z[i] - m);
    return m + log(s);
}

/* Teacher payload over the given ids[N*K] from full teacher logits zT[N*V]:
 * logit = zT at the ids, logZ = LSE of the row, log_ptail = masked LSE -
 * logZ.  A real distribution (it satisfies the payload rules of
 * llmx_speed.h).  Returns 0 or -1. */
static int xs_payload_ids(const double *zT, size_t N, size_t V, size_t K, const int *ids,
                          double *logit, double *logZ, double *lpt)
{
    unsigned char *mask = (unsigned char *)malloc(V);

    if (!mask)
        return -1;
    for (size_t n = 0; n < N; n++) {
        memset(mask, 0, V);
        for (size_t i = 0; i < K; i++) {
            mask[ids[n * K + i]] = 1;
            logit[n * K + i] = zT[n * V + ids[n * K + i]];
        }
        logZ[n] = xs_lse(zT + n * V, V, NULL);
        lpt[n] = xs_lse(zT + n * V, V, mask) - logZ[n];
    }
    free(mask);
    return 0;
}

/* Device KL (loss, gH, gW through the callback) at `chunk` vs the FP64
 * reference, with selftest's tolerances (loss 1e-5 x max(1,|L|), gradients
 * 3e-5 relative to max|ref|). */
static void xs_kl_vs_ref(x_own *o, const xs_prob *p, const llmx_topk *tk, size_t chunk,
                         const char *label)
{
    size_t N = p->N, V = p->V, E = p->E;
    double *gH = (double *)malloc(N * E * 8), *gHr = (double *)malloc(N * E * 8);
    double *gW = (double *)calloc(V * E, 8), *gWr = (double *)malloc(V * E * 8);
    float *gHf = (float *)malloc(N * E * 4);
    CUdeviceptr dgH = 0;
    xs_gw_sink sink;
    double L, Lr, e1, tol;
    char what[200];
    int rc;

    if (!gH || !gHr || !gW || !gWr || !gHf || x_alloc(&dgH, N * E * 4, "gH")) {
        snprintf(what, sizeof(what), "%s：配置記憶體", label);
        xs_check(0, what, -1, -1);
        goto out;
    }
    if (llmx_ref_kl_tail(p->H, p->W, tk, N, V, E, V, &Lr, gHr, gWr) != 0) {
        snprintf(what, sizeof(what), "%s：KL 參考實作", label);
        xs_check(0, what, -1, -1);
        goto out;
    }
    memset(&sink, 0, sizeof(sink));
    sink.gW = gW;
    sink.E = E;
    rc = llmx_dev_kl_tail(o->d, p->dH, p->dW, tk, N, V, E, chunk, &L, dgH, xs_gw_cb, &sink, NULL);
    if (rc != 0) {
        snprintf(what, sizeof(what), "%s（chunk=%zu）：%s", label, chunk, llmx_dev_error(o->d));
        xs_check(0, what, -1, -1);
        goto out;
    }
    e1 = fabs(L - Lr);
    tol = 1e-5 * (fabs(Lr) > 1 ? fabs(Lr) : 1);
    snprintf(what, sizeof(what), "%s（chunk=%zu）：損失 vs FP64", label, chunk);
    xs_check(e1 <= tol, what, e1, tol);
    if (kuMemcpyDtoH(gHf, dgH, N * E * 4) != KUDA_SUCCESS) {
        xs_check(0, "讀回 gH", -1, -1);
        goto out;
    }
    for (size_t i = 0; i < N * E; i++)
        gH[i] = gHf[i];
    e1 = xs_rel(gH, gHr, N * E);
    snprintf(what, sizeof(what), "%s：梯度 gH（相對 max|ref|）", label);
    xs_check(e1 <= 3e-5, what, e1, 3e-5);
    e1 = xs_rel(gW, gWr, V * E);
    snprintf(what, sizeof(what), "%s：梯度 gW（相對 max|ref|）", label);
    xs_check(!sink.bad && sink.next == V && e1 <= 3e-5, what, e1, 3e-5);
out:
    x_free(&dgH);
    free(gH);
    free(gHr);
    free(gW);
    free(gWr);
    free(gHf);
}

/* Student puts almost all mass on a fixed id set S (H[n][0] = 1,
 * W[S][0] = shift, the other features halved), the teacher (random logits
 * of scale 2) keeps a large tail.  Payload over S.  Checks the student tail
 * q_tail (< 1e-7) and log r = log p_T(tail) - log q_tail (> min_lr) in
 * double, then compares the device KL with the reference at `chunk`. */
static void xs_small_tail(x_own *o, size_t N, size_t V, size_t E, size_t K, float shift,
                          double qmax_lim, double min_lr, const size_t *chunks, size_t nch,
                          const char *label)
{
    xs_prob p;
    int *ids = (int *)malloc(N * K * sizeof(int));
    unsigned char *inS = (unsigned char *)calloc(V, 1);
    double *zT = (double *)malloc(N * V * 8), *tl = (double *)malloc(N * K * 8);
    double *lz = (double *)malloc(N * 8), *lpt = (double *)malloc(N * 8);
    double qmax = 0.0, lrmin = INFINITY;
    llmx_topk tk;
    char what[200];

    if (!ids || !inS || !zT || !tl || !lz || !lpt) {
        xs_check(0, "配置主機記憶體", -1, -1);
        goto out0;
    }
    if (xs_prob_init(&p, N, V, E, 1.0) != 0)
        goto out0;
    for (size_t i = 0; i < K; i++) {        /* same id set in every row, rotated */
        size_t id;

        do
            id = (size_t)(x_rng_u64() % V);
        while (inS[id]);
        inS[id] = 1;
        for (size_t n = 0; n < N; n++)
            ids[n * K + (n + i) % K] = (int)id;
    }
    for (size_t n = 0; n < N; n++)
        p.Hf[n * E] = 1.0f;
    for (size_t v = 0; v < V; v++) {
        p.Wf[v * E] = inS[v] ? shift : 0.0f;
        for (size_t k = 1; k < E; k++)
            p.Wf[v * E + k] *= 0.5f;
    }
    if (xs_prob_sync(&p) != 0) {
        xs_check(0, "上傳對抗性案例的資料", -1, -1);
        goto out;
    }
    for (size_t i = 0; i < N * V; i++)
        zT[i] = 2.0 * x_rng_f(1.0f);
    if (xs_payload_ids(zT, N, V, K, ids, tl, lz, lpt) != 0) {
        xs_check(0, "建立 Top-K 資料", -1, -1);
        goto out;
    }
    for (size_t n = 0; n < N; n++) {
        double lq = xs_lse(p.z + n * V, V, inS) - xs_lse(p.z + n * V, V, NULL);

        if (exp(lq) > qmax)
            qmax = exp(lq);
        if (lpt[n] - lq < lrmin)
            lrmin = lpt[n] - lq;
    }
    snprintf(what, sizeof(what), "%s：學生尾桶 max q_tail = %.3g < %.0e，min log r = %.1f > %.0f",
             label, qmax, qmax_lim, lrmin, min_lr);
    xs_check(qmax < qmax_lim && lrmin > min_lr, what, -1, -1);
    tk.K = K;
    tk.ids = ids;
    tk.logit = tl;
    tk.logZ = lz;
    tk.log_ptail = lpt;
    for (size_t c = 0; c < nch; c++)
        xs_kl_vs_ref(o, &p, &tk, chunks[c], label);
out:
    xs_prob_free(&p);
out0:
    free(ids);
    free(inS);
    free(zT);
    free(tl);
    free(lz);
    free(lpt);
}

/* The device paths that differ most between the sim and a real card
 * (DESIGN 3.2-3.4): empty teacher tail, tiny student
 * tail, tail factor r ~ 1, log r > 88 (expf overflows to +inf on the S
 * entries before x_scatter_set overwrites them), KL at chunk = 1, and the
 * finite check on NaN / +Inf inputs followed by a reuse of the handle.
 * Same tolerances as xs_device.  Constructions as in tests/test_dev.c. */
static void xs_adversarial(x_own *o)
{
    char what[320];

#ifndef KUDA_SIM
    printf("  （真顯卡版：這組案例還沒有在 RTX 5090 上實測過。用 B1 假驅動建置時核心什麼都不做，\n"
           "    結果沒有意義，只檢查流程能跑完。）\n");
#endif
    /* K == V: log_ptail = -inf (empty teacher tail), chunk 7 */
    {
        enum { N = 3, V = 53, E = 8 };
        xs_prob p;
        double zT[N * V], tl[N * V], lz[N], lpt[N];
        int ids[N * V], allinf = 1;
        llmx_topk tk;

        x_rng_seed(41);
        if (xs_prob_init(&p, N, V, E, 5.0) == 0) {
            for (int i = 0; i < N * V; i++)
                zT[i] = 3.0 * x_rng_f(1.0f);
            if (llmx_topk_from_logits(zT, N, V, V, ids, tl, lz, lpt) != 0) {
                xs_check(0, "建立 Top-K 資料（K＝V）", -1, -1);
            } else {
                for (int n = 0; n < N; n++)
                    if (lpt[n] != -INFINITY)
                        allinf = 0;
                xs_check(allinf, "K＝V 時 log_ptail ＝ -inf（老師尾桶是空的）", -1, -1);
                tk.K = V;
                tk.ids = ids;
                tk.logit = tl;
                tk.logZ = lz;
                tk.log_ptail = lpt;
                xs_kl_vs_ref(o, &p, &tk, 7, "KL K＝V、log_ptail＝-inf");
            }
            xs_prob_free(&p);
        }
    }

    /* tiny student tail (q_tail < 1e-7, r ~ 1e10) */
    {
        static const size_t ch[] = {7, 64};

        x_rng_seed(42);
        xs_small_tail(o, 3, 257, 8, 4, 30.0f, 1e-7, 0.0, ch, 2, "KL 學生尾桶極小");
    }

    /* log r > 88: exp(z - lse_eff) overflows f32 on the S entries */
    {
        static const size_t ch[] = {7};

        x_rng_seed(43);
        xs_small_tail(o, 2, 53, 8, 2, 120.0f, 1e-30, 88.0, ch, 1, "KL log r > 88");
    }

    /* tail factor r = p_T(tail) / q_tail close to 1: teacher = student
     * logits + 0.05 U(-1,1), small K, large V, near-uniform logits; then the
     * teacher's S logits are shifted per row so that log r = +-log_r[c]
     * exactly (in double; the sign alternates by row).  The device's
     * absolute error eps in log q_tail (a few ulp(|lse|) times P_S(S) on the
     * log1p path of tail_lse_for_host in llmx_dev.c) reaches the tail
     * gradient (1 - r) as eps / |log r|.  With the data alone deciding,
     * |log r| fell to 2.5e-8 for some seeds and the strict metric failed
     * (11 of 200 seeds on the sim); fixing |log r| keeps the case out of that
     * regime for any data.  Measured on the sim (gcc and clang, -O0 and -O2,
     * this group's seed varied over 0..249): worst gradient error 3.52e-06
     * (log_r 2e-4, N=1) and 1.72e-06 (log_r 1e-3, N=4) against 3e-5, i.e.
     * 8.5x and 17x margin, never a failure.  With log q_tail always taken as
     * the masked LSE difference (the error tail_lse_for_host avoids) the
     * N=1 case gives 8.05e-05 at seed 44 and fails, which is why log_r[0]
     * is not larger.  Not measured on a real card. */
    {
        static const size_t cfg[2][4] = {{1, 1000, 8, 1}, {4, 1000, 64, 2}};
        static const double log_r[2] = {2e-4, 1e-3};

        x_rng_seed(44);
        for (int c = 0; c < 2; c++) {
            size_t N = cfg[c][0], V = cfg[c][1], E = cfg[c][2], K = cfg[c][3];
            xs_prob p;
            double *zT = (double *)malloc(N * V * 8), *tl = (double *)malloc(N * K * 8);
            double lz[4], lpt[4], rmin = INFINITY, rmax = 0.0;
            int *ids = (int *)malloc(N * K * sizeof(int));
            unsigned char *m = (unsigned char *)malloc(V);
            llmx_topk tk;

            if (!zT || !tl || !ids || !m) {
                xs_check(0, "配置主機記憶體", -1, -1);
            } else if (xs_prob_init(&p, N, V, E, 1.0) == 0) {
                int bad = 0;
                double rho = log_r[c];

                for (size_t i = 0; i < N * V; i++)
                    zT[i] = p.z[i] + 0.05 * x_rng_f(1.0f);
                bad = llmx_topk_from_logits(zT, N, V, K, ids, tl, lz, lpt) != 0;
                for (size_t n = 0; n < N && !bad; n++) {
                    /* lq = log q_tail; shift S by d so that log p_T(tail) =
                     * lq + s * rho: exp(lse_S + d) = exp(lse_tail) *
                     * expm1(-(lq + s * rho)) */
                    double lq, lt, ls, d, s = (n + (size_t)c) % 2 ? 1.0 : -1.0;

                    memset(m, 0, V);
                    for (size_t j = 0; j < K; j++)
                        m[ids[n * K + j]] = 1;
                    lq = xs_lse(p.z + n * V, V, m) - xs_lse(p.z + n * V, V, NULL);
                    lt = xs_lse(zT + n * V, V, m);
                    for (size_t v = 0; v < V; v++)
                        m[v] = !m[v];
                    ls = xs_lse(zT + n * V, V, m);
                    d = lt + log(expm1(-(lq + s * rho))) - ls;
                    for (size_t j = 0; j < K; j++)
                        zT[n * V + ids[n * K + j]] += d;
                }
                if (!bad)
                    bad = xs_payload_ids(zT, N, V, K, ids, tl, lz, lpt) != 0;
                for (size_t n = 0; n < N && !bad; n++) {
                    double lq, lr;

                    memset(m, 0, V);
                    for (size_t j = 0; j < K; j++)
                        m[ids[n * K + j]] = 1;
                    lq = xs_lse(p.z + n * V, V, m) - xs_lse(p.z + n * V, V, NULL);
                    lr = fabs(lpt[n] - lq);
                    if (lr < rmin)
                        rmin = lr;
                    if (lr > rmax)
                        rmax = lr;
                }
                if (bad) {
                    xs_check(0, "建立 Top-K 資料", -1, -1);
                } else {
                    tk.K = K;
                    tk.ids = ids;
                    tk.logit = tl;
                    tk.logZ = lz;
                    tk.log_ptail = c == 0 ? lpt : NULL;
                    snprintf(what, sizeof(what), "KL r 接近 1：|log r| 在 [%.3g, %.3g]（N=%zu V=%zu K=%zu，%s）",
                             rmin, rmax, N, V, K, c == 0 ? "有 log_ptail" : "log_ptail 為 NULL");
                    xs_check(rmin >= 0.99 * rho && rmax <= 1.01 * rho, what, -1, -1);
                    xs_kl_vs_ref(o, &p, &tk, 64, what);
                }
                xs_prob_free(&p);
            }
            free(zT);
            free(tl);
            free(ids);
            free(m);
        }
    }

    /* KL at chunk = 1 (every chunk one row, also the gW callback) */
    {
        enum { N = 3, V = 53, E = 8, K = 4 };
        xs_prob p;
        double zT[N * V], tl[N * K], lz[N], lpt[N];
        int ids[N * K];
        llmx_topk tk;

        x_rng_seed(45);
        if (xs_prob_init(&p, N, V, E, 5.0) == 0) {
            for (int i = 0; i < N * V; i++)
                zT[i] = 3.0 * x_rng_f(1.0f);
            if (llmx_topk_from_logits(zT, N, V, K, ids, tl, lz, lpt) != 0) {
                xs_check(0, "建立 Top-K 資料", -1, -1);
            } else {
                tk.K = K;
                tk.ids = ids;
                tk.logit = tl;
                tk.logZ = lz;
                tk.log_ptail = lpt;
                xs_kl_vs_ref(o, &p, &tk, 1, "KL 每塊只有一列");
            }
            xs_prob_free(&p);
        }
    }

    /* Non-finite H / W: CE and KL must return -1 with the message of the
     * finite check (check_finite_rows in llmx_dev.c; the message is compared,
     * so a later row check that also rejects the data does not count), and
     * the handle must work again afterwards.  The third case is the one of
     * tests/test_dev.c that only the finite check catches: chunk = 1 and NaN
     * in a W row that is neither a target nor in S, so that the NaN logits
     * fill whole chunks. */
    {
        enum { N = 3, V = 53, E = 8, K = 4 };
        static const char fin_msg[] = "logits 含非有限值";
        xs_prob p;
        double zT[N * V], tl[N * K], lz[N], lpt[N], L, Lce, Lkl;
        int ids[N * K], y[N] = {3, 30, 52};
        size_t wrow = 17;
        llmx_topk tk;
        int rc, ok;

        x_rng_seed(46);
        if (xs_prob_init(&p, N, V, E, 5.0) == 0) {
            for (int i = 0; i < N * V; i++)
                zT[i] = 3.0 * x_rng_f(1.0f);
            if (llmx_topk_from_logits(zT, N, V, K, ids, tl, lz, lpt) != 0 ||
                llmx_ref_ce_full(p.H, p.W, y, N, V, E, &Lce, NULL, NULL) != 0) {
                xs_check(0, "建立 Top-K 資料與 CE 參考值", -1, -1);
                xs_prob_free(&p);
                return;
            }
            tk.K = K;
            tk.ids = ids;
            tk.logit = tl;
            tk.logZ = lz;
            tk.log_ptail = lpt;
            if (llmx_ref_kl_tail(p.H, p.W, &tk, N, V, E, V, &Lkl, NULL, NULL) != 0) {
                xs_check(0, "KL 參考實作", -1, -1);
                xs_prob_free(&p);
                return;
            }
            /* first W row (from 17 on) that is no target and in no row's S */
            for (; wrow + 1 < V; wrow++) {
                int used = 0;

                for (int i = 0; i < N; i++)
                    used |= y[i] == (int)wrow;
                for (int i = 0; i < N * K; i++)
                    used |= ids[i] == (int)wrow;
                if (!used)
                    break;
            }
            for (int bad = 0; bad < 3; bad++) {
                float *arr = bad == 0 ? p.Hf : p.Wf;
                size_t pos = bad == 0 ? 1 * E + 3 : bad == 1 ? 17 * E + 2 : wrow * E + 2;
                size_t chunk = bad == 2 ? 1 : 7;
                float save = arr[pos], badv = bad == 1 ? INFINITY : NAN;
                const char *nm = bad == 0 ? "H 有 NaN" : bad == 1 ? "W 有 +Inf" : "W 有 NaN（整塊，chunk＝1）";

                arr[pos] = badv;
                if (kuMemcpyHtoD(p.dH, p.Hf, N * E * 4) != KUDA_SUCCESS ||
                    kuMemcpyHtoD(p.dW, p.Wf, V * E * 4) != KUDA_SUCCESS) {
                    xs_check(0, "上傳對抗性案例的資料", -1, -1);
                    break;
                }
                for (int kl = 0; kl < 2; kl++) {
                    double ref = kl ? Lkl : Lce, tol = 1e-5 * (fabs(ref) > 1 ? fabs(ref) : 1);

                    rc = kl ? llmx_dev_kl_tail(o->d, p.dH, p.dW, &tk, N, V, E, chunk, &L, 0, NULL,
                                               NULL, NULL)
                            : llmx_dev_ce(o->d, p.dH, p.dW, y, N, V, E, chunk, &L, 0, NULL, NULL, NULL);
                    ok = rc == -1 && strstr(llmx_dev_error(o->d), fin_msg) != NULL;
                    if (ok)
                        snprintf(what, sizeof(what), "%s %s：回傳 -1，是有限值檢查的訊息", kl ? "KL" : "CE",
                                 nm);
                    else
                        snprintf(what, sizeof(what), "%s %s：要回傳 -1 與有限值檢查的訊息，實際 rc=%d：%s",
                                 kl ? "KL" : "CE", nm, rc, llmx_dev_error(o->d));
                    xs_check(ok, what, -1, -1);
                    arr[pos] = save;
                    if (kuMemcpyHtoD(p.dH, p.Hf, N * E * 4) != KUDA_SUCCESS ||
                        kuMemcpyHtoD(p.dW, p.Wf, V * E * 4) != KUDA_SUCCESS) {
                        xs_check(0, "上傳對抗性案例的資料", -1, -1);
                        break;
                    }
                    rc = kl ? llmx_dev_kl_tail(o->d, p.dH, p.dW, &tk, N, V, E, chunk, &L, 0, NULL,
                                               NULL, NULL)
                            : llmx_dev_ce(o->d, p.dH, p.dW, y, N, V, E, chunk, &L, 0, NULL, NULL, NULL);
                    if (rc != 0) {
                        snprintf(what, sizeof(what), "%s %s 之後同一個 handle 仍可使用：%s",
                                 kl ? "KL" : "CE", nm, llmx_dev_error(o->d));
                        xs_check(0, what, -1, -1);
                    } else {
                        snprintf(what, sizeof(what), "%s %s 之後同一個 handle 仍可使用（損失 vs FP64）",
                                 kl ? "KL" : "CE", nm);
                        xs_check(llmx_dev_error(o->d)[0] == '\0' && fabs(L - ref) <= tol, what,
                                 fabs(L - ref), tol);
                    }
                    if (kl == 0) {
                        arr[pos] = badv;
                        if (kuMemcpyHtoD(p.dH, p.Hf, N * E * 4) != KUDA_SUCCESS ||
                            kuMemcpyHtoD(p.dW, p.Wf, V * E * 4) != KUDA_SUCCESS) {
                            xs_check(0, "上傳對抗性案例的資料", -1, -1);
                            arr[pos] = save;
                            break;
                        }
                    }
                }
            }
            xs_prob_free(&p);
        }
    }
}

static int cmd_selftest(int argc, char **argv)
{
    const char *module = NULL, *mpath;
    char *mbuf;
    x_own o;
    int rc;

    for (int i = 0; i < argc; i++) {
        const char *v;

        if (x_is_help(argv[i])) {
            x_help_selftest();
            return X_EXIT_OK;
        }
        rc = x_opt(argc, argv, &i, "--module", &v);
        if (rc < 0)
            return X_EXIT_USAGE;
        if (rc > 0) {
            module = v;
            continue;
        }
        printf("llm_x selftest：不認得的參數「%s」（說明：llm_x selftest --help）\n", argv[i]);
        return X_EXIT_USAGE;
    }
    if (x_module_path(module, NULL, &mpath, &mbuf) != 0)
        return X_EXIT_USAGE;

    xs_pass = xs_fail = 0;
    printf("== llm_x 自我檢查 ==\n");
    printf("[主機參考實作]\n");
    xs_host();
    printf("[裝置路徑]%s\n",
#ifdef KUDA_SIM
           "（CPU 模擬，內建 ops_x）"
#else
           ""
#endif
    );
    if (x_own_open(&o, mpath) != 0) {
        xs_check(0, "開啟裝置與實驗核心模組", -1, -1);
    } else {
        printf("  GEMM 模式：%s\n", x_gemm_mode(llmx_dev_tiled(o.d)));
        x_parts_line("  ", llmx_dev_modes(o.d));
        xs_device(&o);
        printf("[裝置路徑：對抗性案例]\n");
        xs_adversarial(&o);
        x_own_close(&o);
    }
    free(mbuf);
    printf("%s：通過 %d、失敗 %d\n", xs_fail ? "自我檢查沒有通過" : "自我檢查全部通過", xs_pass,
           xs_fail);
    /* parseable summary line */
    printf("llm_x selftest: %d passed, %d failed\n", xs_pass, xs_fail);
    return xs_fail ? X_EXIT_FAIL : X_EXIT_OK;
}

/* ------------------------------------------------------------------ */
/* fold                                                                */
/* ------------------------------------------------------------------ */

static void x_fold_log(void *user, const char *line)
{
    (void)user;
    printf("  %s\n", line);
}

static int cmd_fold(int argc, char **argv)
{
    const char *pos[2] = {NULL, NULL};
    int npos = 0;
    llmx_fold_report rep;
    int rc;

    for (int i = 0; i < argc; i++) {
        if (x_is_help(argv[i])) {
            x_help_fold();
            return X_EXIT_OK;
        }
        if (argv[i][0] == '-' && argv[i][1] != '\0') {
            printf("llm_x fold：不認得的參數「%s」（說明：llm_x fold --help）\n", argv[i]);
            return X_EXIT_USAGE;
        }
        if (npos == 2) {
            printf("llm_x fold：多出來的參數「%s」\n", argv[i]);
            return X_EXIT_USAGE;
        }
        pos[npos++] = argv[i];
    }
    if (npos != 2 || !*pos[0] || !*pos[1]) {
        printf("用法：llm_x fold <輸入.gguf> <輸出.gguf>（說明：llm_x fold --help）\n");
        return X_EXIT_USAGE;
    }
    memset(&rep, 0, sizeof(rep));
    printf("== RMSNorm 權重折疊：%s → %s ==\n", pos[0], pos[1]);
    rc = llmx_fold_gguf(pos[0], pos[1], &rep, x_fold_log, NULL);
    if (rc != 0) {
        if (rep.refused)
            printf("拒絕：架構「%s」不支援折疊，沒有產生輸出檔。\n", rep.arch[0] ? rep.arch : "?");
        else
            printf("折疊失敗，沒有產生（或沒有改動既有的）輸出檔。\n");
        return X_EXIT_FAIL;
    }
    printf("架構 %s，%d 層：折疊 %d 個 norm、改寫 %d 個線性層、略過 %d 個 norm。\n", rep.arch,
           rep.n_layers, rep.norms_folded, rep.linears_folded, rep.norms_skipped);
    if (rep.norms_folded == 0)
        printf("沒有可以折疊的 norm：輸出檔是輸入檔的完整複本。\n");
    printf("已寫入 %s\n", pos[1]);
    return X_EXIT_OK;
}

/* ------------------------------------------------------------------ */
/* ce                                                                  */
/* ------------------------------------------------------------------ */

static int cmd_ce(int argc, char **argv)
{
    const char *model = NULL, *cubin = NULL, *module = NULL, *ids_s = NULL, *mpath, *cfile;
    char *mbuf = NULL, *cbuf = NULL;
    size_t chunk = 4096, ctx = 0, n = 0;
    int check = 0, *ids = NULL, rc, ret = X_EXIT_FAIL;
    llm_engine *e;
    x_ce_result res;

    for (int i = 0; i < argc; i++) {
        const char *v;

        if (x_is_help(argv[i])) {
            x_help_ce();
            return X_EXIT_OK;
        }
        if (strcmp(argv[i], "--check") == 0) {
            check = 1;
            continue;
        }
        if ((rc = x_opt(argc, argv, &i, "--cubin", &v)) != 0) {
            if (rc < 0)
                return X_EXIT_USAGE;
            cubin = v;
            continue;
        }
        if ((rc = x_opt(argc, argv, &i, "--module", &v)) != 0) {
            if (rc < 0)
                return X_EXIT_USAGE;
            module = v;
            continue;
        }
        if ((rc = x_opt(argc, argv, &i, "--ids", &v)) != 0) {
            if (rc < 0)
                return X_EXIT_USAGE;
            ids_s = v;
            continue;
        }
        if ((rc = x_opt(argc, argv, &i, "--chunk", &v)) != 0) {
            if (rc < 0 || x_parse_size("--chunk", v, 1, (size_t)INT_MAX, &chunk) != 0)
                return X_EXIT_USAGE;
            continue;
        }
        if ((rc = x_opt(argc, argv, &i, "--ctx", &v)) != 0) {
            if (rc < 0 || x_parse_size("--ctx", v, 1, (size_t)INT_MAX, &ctx) != 0)
                return X_EXIT_USAGE;
            continue;
        }
        if (argv[i][0] == '-' && argv[i][1] != '\0') {
            printf("llm_x ce：不認得的參數「%s」（說明：llm_x ce --help）\n", argv[i]);
            return X_EXIT_USAGE;
        }
        if (model) {
            printf("llm_x ce：多出來的參數「%s」（只能指定一個模型）\n", argv[i]);
            return X_EXIT_USAGE;
        }
        model = argv[i];
    }
    if (!model || !*model || !cubin || !*cubin || !ids_s) {
        printf("用法：llm_x ce <模型.gguf> --cubin <ops.cubin|目錄> --ids a,b,c[,...] "
               "（說明：llm_x ce --help）\n");
        return X_EXIT_USAGE;
    }
    if (x_parse_ids(ids_s, &ids, &n) != 0)
        return X_EXIT_USAGE;
    if (n < 2) {
        printf("llm_x ce：--ids 至少要有 2 個 token（目前 %zu 個）\n", n);
        free(ids);
        return X_EXIT_USAGE;
    }
    if (ctx == 0)
        ctx = n;
    if (ctx < n - 1) {
        printf("llm_x ce：--ctx %zu 太小，%zu 個 id 需要至少 %zu 個位置\n", ctx, n, n - 1);
        free(ids);
        return X_EXIT_USAGE;
    }
    if (x_module_path(module, cubin, &mpath, &mbuf) != 0) {
        free(ids);
        return X_EXIT_USAGE;
    }

    cfile = x_cubin_file(cubin, &cbuf);
    e = cfile ? llm_load(model, cfile, (int)ctx) : NULL;
    free(cbuf);
    if (!e) {
        printf("llm_x ce：載入模型失敗：%s\n", model);
        free(ids);
        free(mbuf);
        return X_EXIT_FAIL;
    }
    if (n - 1 > (size_t)llm_ctx(e)) {
        /* ctx >= n - 1 was checked above: the engine clamped it */
        printf("llm_x ce：%zu 個 id 需要 %zu 個位置，但這個模型本身的 context 長度（或滑動視窗）\n"
               "只允許 %d 個位置（--ctx %zu 已被限制成 %d）；加大 --ctx 沒有用，請把 --ids 減到\n"
               "最多 %d 個\n",
               n, n - 1, llm_ctx(e), ctx, llm_ctx(e), llm_ctx(e) + 1);
        llm_free(e);
        free(ids);
        free(mbuf);
        return X_EXIT_FAIL;
    }
    rc = x_ce_engine(e, mpath, ids, n, chunk, check, &res);
    if (rc == 0) {
        printf("== 分塊交叉熵 ==\n");
        printf("模型：%s（架構 %s）\n", model, res.hi.arch);
        printf("lm_head：%s（%s，%s），詞彙 V=%zu，隱藏維度 E=%zu\n", res.hi.name,
               x_type_name(res.hi.ggml_type), res.hi.tied ? "和 token_embd 共用" : "獨立的 output.weight",
               res.V, res.E);
        printf("位置數 N=%zu（%zu 個 id，預測下一個 token），分塊 chunk=%zu，共 %zu 塊\n", res.N, n,
               res.chunk, res.st.chunks);
        printf("GEMM 模式：%s\n", x_gemm_mode(res.tiled));
        x_parts_line("", res.modes);
        printf("平均交叉熵 CE = %.9f\n", res.ce);
        printf("困惑度 PPL = %.6f\n", res.ppl);
        printf("logits 緩衝區峰值：%zu 位元組（N×min(chunk,V)×4）；不分塊需要 %zu 位元組（N×V×4）\n",
               res.st.peak_logit_bytes, res.st.full_logit_bytes);
        printf("核心發射次數：%zu\n", res.st.launches);
        ret = X_EXIT_OK;
        if (res.have_ref) {
            double dd = fabs(res.ce - res.ce_ref);

            printf("對照（穩定版 llm_step 的 logits）CE = %.9f\n", res.ce_ref);
            printf("差距 |ΔCE| = %.3e（容許 %.1e）：%s\n", dd, res.tol,
                   dd <= res.tol ? "一致" : "不一致");
            if (!(dd <= res.tol))
                ret = X_EXIT_FAIL;
        }
    } else if (rc == X_REFUSED) {
        printf("llm_x ce：這個模型（或這個選項）不能用這個 CE 路徑（見上面的原因）\n");
    }
    llm_free(e);
    free(ids);
    free(mbuf);
    return ret;
}

/* ------------------------------------------------------------------ */
/* bench                                                               */
/* ------------------------------------------------------------------ */

static int xb_noop_cb(void *user, size_t row0, size_t nrows, CUdeviceptr gWb)
{
    (void)user;
    (void)row0;
    (void)nrows;
    (void)gWb;
    return 0;
}

/* Gradient digest: FNV-1a 64 over the bytes of gH and of every gWb chunk in
 * row order.  The same digest under LLMX_DEV_TILED=0 and =1 means the
 * gradient pass gave the same bits in both GEMM modes.  The chunks are read
 * back through a fixed staging buffer, outside the timed runs. */
#define X_DIGEST_BLOCK ((size_t)1 << 20)

typedef struct {
    uint64_t h;
    unsigned char *buf;     /* X_DIGEST_BLOCK bytes */
    size_t E;
    size_t next_row;        /* rows must arrive in order, without gaps */
    int bad;
} xb_digest;

static void xb_fnv(uint64_t *h, const unsigned char *p, size_t n)
{
    for (size_t i = 0; i < n; i++) {
        *h ^= p[i];
        *h *= 0x100000001b3ull;
    }
}

/* Folds device bytes [p, p + n) into *h; 0 or -1. */
static int xb_fnv_dev(uint64_t *h, unsigned char *buf, CUdeviceptr p, size_t n)
{
    for (size_t off = 0; off < n; off += X_DIGEST_BLOCK) {
        size_t m = n - off < X_DIGEST_BLOCK ? n - off : X_DIGEST_BLOCK;
        CUresult r = kuMemcpyDtoH(buf, p + (CUdeviceptr)off, m);

        if (r != KUDA_SUCCESS)
            return x_ku_fail("kuMemcpyDtoH（梯度摘要）", r);
        xb_fnv(h, buf, m);
    }
    return 0;
}

static int xb_digest_cb(void *user, size_t row0, size_t nrows, CUdeviceptr gWb)
{
    xb_digest *g = (xb_digest *)user;

    if (row0 != g->next_row) {
        g->bad = 1;
        return -1;
    }
    g->next_row = row0 + nrows;
    return xb_fnv_dev(&g->h, g->buf, gWb, nrows * g->E * 4);
}

/* One untimed gradient run (CE or KL) with the digest sink; prints the
 * digest of gWb and of gH.  Returns 0 or -1. */
static int xb_grad_digest(x_own *o, int kl, CUdeviceptr H, CUdeviceptr W, CUdeviceptr gH,
                          const int *y, const llmx_topk *tk, size_t N, size_t V, size_t E,
                          size_t chunk)
{
    xb_digest g;
    uint64_t hg = 0xcbf29ce484222325ull;
    double loss;
    int rc;

    memset(&g, 0, sizeof(g));
    g.h = 0xcbf29ce484222325ull;
    g.E = E;
    g.buf = (unsigned char *)malloc(X_DIGEST_BLOCK);
    if (!g.buf) {
        printf("llm_x bench：主機記憶體不足（梯度摘要）\n");
        return -1;
    }
    if (kl)
        rc = llmx_dev_kl_tail(o->d, H, W, tk, N, V, E, chunk, &loss, gH, xb_digest_cb, &g, NULL);
    else
        rc = llmx_dev_ce(o->d, H, W, y, N, V, E, chunk, &loss, gH, xb_digest_cb, &g, NULL);
    if (rc != 0 || g.bad || g.next_row != V) {
        printf("llm_x bench：梯度摘要的 %s 失敗：%s\n", kl ? "llmx_dev_kl_tail" : "llmx_dev_ce",
               g.bad || (rc == 0 && g.next_row != V) ? "gWb 的列沒有依序完整送達"
                                                       : llmx_dev_error(o->d));
        free(g.buf);
        return -1;
    }
    rc = xb_fnv_dev(&hg, g.buf, gH, N * E * 4);
    free(g.buf);
    if (rc != 0)
        return -1;
    printf("梯度摘要（%s，FNV-1a 64）：gH %016llx，gW %016llx\n", kl ? "KL_tail" : "CE",
           (unsigned long long)hg, (unsigned long long)g.h);
    return 0;
}

/* One timed configuration; *lossp receives the loss of the last run.
 * Returns 0 or -1. */
static int xb_time(x_own *o, int kl, int grad, CUdeviceptr H, CUdeviceptr W, CUdeviceptr gH,
                   const int *y, const llmx_topk *tk, size_t N, size_t V, size_t E, size_t chunk,
                   size_t iters, double *ms, llmx_dev_stats *st, double *lossp)
{
    double t0, total = 0.0, loss;
    CUresult r;
    int rc;

    *lossp = NAN;
    for (size_t it = 0; it < iters; it++) {
        r = kuStreamSynchronize(o->st);
        if (r != KUDA_SUCCESS)
            return x_ku_fail("kuStreamSynchronize", r);
        t0 = x_now_ms();
        if (kl)
            rc = llmx_dev_kl_tail(o->d, H, W, tk, N, V, E, chunk, &loss, grad ? gH : 0,
                                  grad ? xb_noop_cb : NULL, NULL, st);
        else
            rc = llmx_dev_ce(o->d, H, W, y, N, V, E, chunk, &loss, grad ? gH : 0,
                             grad ? xb_noop_cb : NULL, NULL, st);
        if (rc != 0) {
            printf("llm_x bench：%s 失敗：%s\n", kl ? "llmx_dev_kl_tail" : "llmx_dev_ce",
                   llmx_dev_error(o->d));
            return -1;
        }
        r = kuStreamSynchronize(o->st);
        if (r != KUDA_SUCCESS)
            return x_ku_fail("kuStreamSynchronize", r);
        total += x_now_ms() - t0;
        *lossp = loss;
    }
    *ms = total / (double)iters;
    return 0;
}

static int cmd_bench(int argc, char **argv)
{
    size_t N = 32, V = 4096, E = 256, K = 16, chunk = 1024, iters = 3;
    size_t ne, ve, nv, nk, host, fixed, wrows, wblk, dev, lg, r0;
    const char *module = NULL, *mpath;
    char *mbuf = NULL;
    float *Hf = NULL, *Wb = NULL;
    double *zT = NULL, *tl = NULL, *lz = NULL, *lpt = NULL;
    int *y = NULL, *ids = NULL, rc, ret = X_EXIT_FAIL;
    uint64_t wstate;
    CUdeviceptr dH = 0, dW = 0, dgH = 0;
    llmx_topk tk;
    x_own o;
    static const char *const names[4] = {
        "CE  只算損失（第 1 遍）", "CE  損失＋梯度（兩遍）",
        "KL  只算損失（第 1 遍）", "KL  損失＋梯度（兩遍）"};
    double ms[4], loss[4];
    llmx_dev_stats st[4];

    for (int i = 0; i < argc; i++) {
        static const struct {
            const char *name;
            size_t lo, hi;
            int idx;
        } o_tab[] = {
            {"--n", 1, INT_MAX, 0},     {"--v", 1, INT_MAX, 1},     {"--e", 1, INT_MAX, 2},
            {"--k", 1, INT_MAX, 3},     {"--chunk", 1, INT_MAX, 4}, {"--iters", 1, 1000, 5},
        };
        size_t *dst[6] = {&N, &V, &E, &K, &chunk, &iters};
        const char *v;
        int hit = 0;

        if (x_is_help(argv[i])) {
            x_help_bench();
            return X_EXIT_OK;
        }
        if ((rc = x_opt(argc, argv, &i, "--module", &v)) != 0) {
            if (rc < 0)
                return X_EXIT_USAGE;
            module = v;
            continue;
        }
        for (size_t t = 0; t < sizeof(o_tab) / sizeof(o_tab[0]); t++) {
            rc = x_opt(argc, argv, &i, o_tab[t].name, &v);
            if (rc < 0)
                return X_EXIT_USAGE;
            if (rc > 0) {
                if (x_parse_size(o_tab[t].name, v, o_tab[t].lo, o_tab[t].hi, dst[o_tab[t].idx]) != 0)
                    return X_EXIT_USAGE;
                hit = 1;
                break;
            }
        }
        if (hit)
            continue;
        printf("llm_x bench：不認得的參數「%s」（說明：llm_x bench --help）\n", argv[i]);
        return X_EXIT_USAGE;
    }
    if (K > V) {
        printf("llm_x bench：--k %zu 不能大於 --v %zu\n", K, V);
        return X_EXIT_USAGE;
    }
    /* Host memory in use at once: H (f32), the payload (ids, logits, logZ,
     * log_ptail) and the targets, plus the teacher logits N*V (f64), which
     * are freed before the W staging block is allocated.  W itself is
     * generated and uploaded block by block (X_BENCH_W_BLOCK), so it never
     * sits whole in host memory.  Every sum is checked for overflow. */
    if (x_mul(N, E, &ne) || x_mul(V, E, &ve) || x_mul(N, V, &nv) || x_mul(N, K, &nk) ||
        ne > SIZE_MAX / 8 || ve > SIZE_MAX / 8 || nv > SIZE_MAX / 16 || nk > SIZE_MAX / 16 ||
        N > SIZE_MAX / 32 || E > SIZE_MAX / 8) {
        printf("llm_x bench：大小相乘溢位\n");
        return X_EXIT_USAGE;
    }
    wrows = X_BENCH_W_BLOCK / (E * 4);
    if (wrows == 0)
        wrows = 1;
    if (wrows > V)
        wrows = V;
    wblk = wrows * E * 4;           /* <= max(X_BENCH_W_BLOCK, E * 4) <= ve * 4 */
    if (x_add(ne * 4, nk * 12, &fixed) || x_add(fixed, N * 20, &fixed) ||
        x_add(fixed, nv * 8 > wblk ? nv * 8 : wblk, &host)) {
        printf("llm_x bench：大小相加溢位\n");
        return X_EXIT_USAGE;
    }
    if (host > X_BENCH_HOST_MAX) {
        printf("llm_x bench：需要約 %zu 位元組的主機記憶體，超過上限 %zu（請縮小 --n／--v／--k／--e；\n"
               "W 是分塊上傳的，不算在內）\n",
               host, X_BENCH_HOST_MAX);
        return X_EXIT_USAGE;
    }
    /* device: H, gH, W and about two logits buffers N x min(chunk, V) */
    lg = chunk < V ? chunk : V;
    if (x_mul(N, lg, &lg) || lg > SIZE_MAX / 8 || x_add(ne * 8, ve * 4, &dev) ||
        x_add(dev, lg * 8, &dev)) {
        printf("llm_x bench：大小相加溢位\n");
        return X_EXIT_USAGE;
    }
#ifdef KUDA_SIM
    {
        size_t total;

        if (x_add(host, dev, &total) || total > X_BENCH_SIM_MAX) {
            printf("llm_x bench：CPU 模擬版的「裝置」記憶體也在主機上：需要約 %zu 位元組的主機暫存\n"
                   "加上約 %zu 位元組的裝置記憶體（W 就佔 %zu），合計超過模擬版的上限 %zu\n"
                   "（請縮小 --n／--v／--e；這種大小請在真顯卡版上量）\n",
                   host, dev, ve * 4, X_BENCH_SIM_MAX);
            return X_EXIT_USAGE;
        }
    }
#endif
    if (x_module_path(module, NULL, &mpath, &mbuf) != 0)
        return X_EXIT_USAGE;

    Hf = (float *)malloc(ne * sizeof(float));
    zT = (double *)malloc(nv * sizeof(double));
    tl = (double *)malloc(nk * sizeof(double));
    ids = (int *)malloc(nk * sizeof(int));
    lz = (double *)malloc(N * sizeof(double));
    lpt = (double *)malloc(N * sizeof(double));
    y = (int *)malloc(N * sizeof(int));
    if (!Hf || !zT || !tl || !ids || !lz || !lpt || !y) {
        printf("llm_x bench：主機記憶體不足\n");
        goto out_host;
    }
    /* One generator stream, always in the order H, W, teacher logits,
     * targets.  splitmix64 advances its state by a constant per draw, so the
     * W draws are skipped here and replayed block by block at upload time
     * from wstate: the same numbers as generating W whole. */
    x_rng_seed(31);
    for (size_t i = 0; i < ne; i++)
        Hf[i] = x_rng_f(1.0f);
    wstate = x_rng_state;
    x_rng_state += (uint64_t)ve * 0x9e3779b97f4a7c15ull;
    for (size_t i = 0; i < nv; i++)
        zT[i] = 3.0 * x_rng_f(1.0f);
    for (size_t n = 0; n < N; n++)
        y[n] = (int)(x_rng_u64() % V);
    /* the payload is the top-K of these teacher logits: a distribution */
    if (llmx_topk_from_logits(zT, N, V, K, ids, tl, lz, lpt) != 0) {
        printf("llm_x bench：建立 Top-K 資料失敗\n");
        goto out_host;
    }
    free(zT);
    zT = NULL;
    tk.K = K;
    tk.ids = ids;
    tk.logit = tl;
    tk.logZ = lz;
    tk.log_ptail = lpt;

    printf("== llm_x bench：N=%zu V=%zu E=%zu K=%zu chunk=%zu，每項重複 %zu 次 ==\n", N, V, E, K,
           chunk, iters);
    if (x_own_open(&o, mpath) != 0)
        goto out_host;
    printf("GEMM 模式：%s\n", x_gemm_mode(llmx_dev_tiled(o.d)));
    x_parts_line("", llmx_dev_modes(o.d));
    if (x_alloc(&dH, ne * 4, "H") || x_alloc(&dW, ve * 4, "W") || x_alloc(&dgH, ne * 4, "gH"))
        goto out_dev;
    if (kuMemcpyHtoD(dH, Hf, ne * 4) != KUDA_SUCCESS) {
        printf("llm_x bench：上傳資料失敗\n");
        goto out_dev;
    }
    Wb = (float *)malloc(wblk);
    if (!Wb) {
        printf("llm_x bench：主機記憶體不足（W 暫存區）\n");
        goto out_dev;
    }
    x_rng_state = wstate;
    for (r0 = 0; r0 < V; r0 += wrows) {
        size_t nr = V - r0 < wrows ? V - r0 : wrows;

        for (size_t i = 0; i < nr * E; i++)
            Wb[i] = x_rng_f(0.1f);
        if (kuMemcpyHtoD(dW + (CUdeviceptr)(r0 * E * 4), Wb, nr * E * 4) != KUDA_SUCCESS) {
            printf("llm_x bench：上傳資料失敗（W 第 %zu..%zu 列）\n", r0, r0 + nr - 1);
            goto out_dev;
        }
    }
    free(Wb);
    Wb = NULL;
    for (int c = 0; c < 4; c++)
        if (xb_time(&o, c >= 2, c & 1, dH, dW, dgH, y, &tk, N, V, E, chunk, iters, &ms[c], &st[c],
                    &loss[c]) != 0)
            goto out_dev;

    printf("%-28s %14s %12s %20s\n", "項目", "每次(ms)", "發射次數", "logits 峰值(位元組)");
    for (int c = 0; c < 4; c++)
        printf("%-30s %12.3f %10zu %18zu\n", names[c], ms[c], st[c].launches,
               st[c].peak_logit_bytes);
    printf("第 2 遍（估計＝兩遍－第 1 遍）：CE %.3f ms，KL %.3f ms\n", ms[1] - ms[0], ms[3] - ms[2]);
    printf("logits 緩衝區：分塊峰值 %zu 位元組（N×min(chunk,V)×4），不分塊需要 %zu 位元組（N×V×4）\n",
           st[0].peak_logit_bytes, st[0].full_logit_bytes);
    printf("損失（固定種子，最後一次）：CE %.9f，KL_tail %.9f\n", loss[0], loss[2]);
    if (xb_grad_digest(&o, 0, dH, dW, dgH, y, &tk, N, V, E, chunk) != 0 ||
        xb_grad_digest(&o, 1, dH, dW, dgH, y, &tk, N, V, E, chunk) != 0)
        goto out_dev;
#ifdef KUDA_SIM
    printf("注意：以上是 CPU 模擬器的耗時，只反映模擬器本身，和 GPU 效能無關；\n"
           "      真顯卡的數字要在 RTX 5090 上實測（待 RTX 5090 實測）。\n");
#else
    if (llmx_dev_tiled(o.d))
        printf("注意：三個大 GEMM 用分塊核心，其餘是參考等級的核心（未調校）；"
               "每次耗時含主機端的讀回與逐列計算。\n");
    else
        printf("注意：參考等級的核心（未調校）；每次耗時含主機端的讀回與逐列計算。\n");
#endif
    ret = X_EXIT_OK;

out_dev:
    x_free(&dH);
    x_free(&dW);
    x_free(&dgH);
    x_own_close(&o);
out_host:
    free(Hf);
    free(Wb);
    free(zT);
    free(tl);
    free(ids);
    free(lz);
    free(lpt);
    free(y);
    free(mbuf);
    return ret;
}

/* ------------------------------------------------------------------ */

int main(int argc, char **argv)
{
    setvbuf(stdout, NULL, _IOLBF, 0);
    if (argc < 2) {
        x_help_main();
        return X_EXIT_USAGE;
    }
    if (x_is_help(argv[1]) || strcmp(argv[1], "help") == 0) {
        x_help_main();
        return X_EXIT_OK;
    }
    if (strcmp(argv[1], "selftest") == 0)
        return cmd_selftest(argc - 2, argv + 2);
    if (strcmp(argv[1], "fold") == 0)
        return cmd_fold(argc - 2, argv + 2);
    if (strcmp(argv[1], "ce") == 0)
        return cmd_ce(argc - 2, argv + 2);
    if (strcmp(argv[1], "bench") == 0)
        return cmd_bench(argc - 2, argv + 2);
    printf("llm_x：不認得的子命令「%s」（說明：llm_x --help）\n", argv[1]);
    return X_EXIT_USAGE;
}
