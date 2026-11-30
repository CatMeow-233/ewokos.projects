/*
 * llm - CLI for the generic libllm engine.
 *   llm <model.gguf> [options]           interactive chat (default mode)
 *   llm <model.gguf> -s [--port N]       OpenAI-compatible HTTP server
 *   llm --selftest <cubin-dir|file>
 *       synthetic tiny GGUF per architecture family (llama+freqs, mistral,
 *       qwen2+bias+untied head, qwen3 QK-norm, gemma, gemma2 softcaps+post
 *       norms, phi3 fused projections), F32 and Q4_K/Q6_K mixes: logits vs
 *       double reference + incremental KV vs batch recompute.
 *   llm --gen <model.gguf> [options]     one-shot chat-template generation
 *   llm --raw <model.gguf> --prompt ...  raw completion (BOS per policy)
 * options: --cubin path --prompt text --system text --turn --tokens N
 *          --ctx N --prof --temp F --top-p F --top-k N --seed N --stop S
 *          --port N (with -s)
 */
#include <llm.h>
#include "fp16.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <inttypes.h>

static int n_pass, n_fail;

static void report(const char *label, double diff, double tol)
{
    int ok = diff <= tol;
    printf("  [%s] %-34s max_diff=%.3e (tol %.1e)\n",
           ok ? "PASS" : "FAIL", label, diff, tol);
    if (ok) n_pass++; else n_fail++;
}

static void ocheck(const char *label, int ok)
{
    printf("  [%s] %s\n", ok ? "PASS" : "FAIL", label);
    if (ok) n_pass++; else n_fail++;
}

/* ---------------- synthetic tiny GGUF per arch family ---------------- */

static uint32_t lcg = 777;
static float frand(void)
{
    lcg = lcg * 1664525u + 1013904223u;
    return (float)(lcg >> 8) / 16777216.0f - 0.5f;
}

static void wr_u32(FILE *f, uint32_t v) { fwrite(&v, 4, 1, f); }
static void wr_u64(FILE *f, uint64_t v) { fwrite(&v, 8, 1, f); }
static void wr_str(FILE *f, const char *s)
{
    uint64_t len = strlen(s);
    wr_u64(f, len);
    fwrite(s, 1, (size_t)len, f);
}

enum { T_E = 256, T_L = 2, T_KV = 2, T_HD = 64, T_FF = 512,
       T_V = 256, T_SEQ = 8, T_PROMPT = 3, T_LONG = 100 };
/* query heads and context of the model being written (the long-sequence
 * check widens both) */
static int T_H = 4, T_CTX = T_SEQ;
#define T_QD (T_H * T_HD)
#define T_KD (T_KV * T_HD)
#define T_MAXNT (4 + T_L * 16)

typedef struct {
    const char *arch;
    int freqs;      /* rope_freqs.weight tensor (interleaved scaling) */
    int qk_norm;
    int bias;
    int fused;      /* fused attn_qkv + ffn gate_up */
    int gemma;      /* (1+w) norms + embd*sqrt(E) */
    int post;       /* post-attention / post-ffn norms */
    int softcap;    /* 1: final only, 2: final + attention */
    int window;     /* sliding window KV (0: absent) */
    int untied;     /* separate output.weight */
} fam_def;

static const fam_def fams[] = {
    { "llama",   1, 0, 0, 0, 0, 0, 0, 0, 0 },
    { "mistral", 0, 0, 0, 0, 0, 0, 0, 8, 0 },
    { "qwen2",   0, 0, 1, 0, 0, 0, 0, 0, 1 },
    { "qwen3",   0, 1, 0, 0, 0, 0, 0, 0, 0 },
    { "gemma",   0, 0, 0, 0, 1, 0, 1, 0, 0 },
    { "gemma2",  0, 0, 0, 0, 1, 1, 2, 0, 0 },
    { "phi3",    0, 0, 0, 1, 0, 0, 0, 0, 0 },
};
#define N_FAM ((int)(sizeof(fams) / sizeof(fams[0])))

typedef struct {
    const char *name;
    uint32_t type;
    uint64_t d0, d1;
    int nd;
} tsyn;

static int syn_tensors(const fam_def *fd, tsyn *out, int quantized)
{
    int n = 0;
    static char names[T_L][16][48];
#define ADD(nm, t, ndims, a, b) do { out[n].name = nm; out[n].type = t; \
    out[n].nd = ndims; out[n].d0 = a; out[n].d1 = b; n++; } while (0)
    ADD("token_embd.weight", quantized ? GGML_TYPE_Q6_K : GGML_TYPE_F32,
        2, T_E, T_V);
    ADD("output_norm.weight", GGML_TYPE_F32, 1, T_E, 0);
    if (fd->untied)
        ADD("output.weight", quantized ? GGML_TYPE_Q4_K : GGML_TYPE_F32,
            2, T_E, T_V);
    if (fd->freqs)
        ADD("rope_freqs.weight", GGML_TYPE_F32, 1, T_HD / 2, 0);
    uint32_t qt = quantized ? GGML_TYPE_Q4_K : GGML_TYPE_F32;
    uint32_t qt2 = quantized ? GGML_TYPE_Q6_K : GGML_TYPE_F32;
    for (int l = 0; l < T_L; l++) {
        int k = 0;
#define NM(suf) (snprintf(names[l][k], sizeof(names[l][k]), \
                          "blk.%d.%s", l, suf), names[l][k])
        ADD(NM("attn_norm.weight"), GGML_TYPE_F32, 1, T_E, 0); k++;
        if (fd->fused) {
            ADD(NM("attn_qkv.weight"), qt, 2, T_E, T_QD + 2 * T_KD); k++;
        } else {
            ADD(NM("attn_q.weight"), qt, 2, T_E, T_QD); k++;
            ADD(NM("attn_k.weight"), (fd->freqs || fd->window) ? qt : qt2,
                2, T_E, T_KD); k++;
            ADD(NM("attn_v.weight"), fd->freqs ? qt2 : qt, 2, T_E, T_KD); k++;
        }
        ADD(NM("attn_output.weight"), qt, 2, T_QD, T_E); k++;
        if (fd->bias) {
            ADD(NM("attn_q.bias"), GGML_TYPE_F32, 1, T_QD, 0); k++;
            ADD(NM("attn_k.bias"), GGML_TYPE_F32, 1, T_KD, 0); k++;
            ADD(NM("attn_v.bias"), GGML_TYPE_F32, 1, T_KD, 0); k++;
        }
        if (fd->qk_norm) {
            ADD(NM("attn_q_norm.weight"), GGML_TYPE_F32, 1, T_HD, 0); k++;
            ADD(NM("attn_k_norm.weight"), GGML_TYPE_F32, 1, T_HD, 0); k++;
        }
        ADD(NM("ffn_norm.weight"), GGML_TYPE_F32, 1, T_E, 0); k++;
        if (fd->fused) {
            ADD(NM("ffn_up.weight"), qt2, 2, T_E, 2 * T_FF); k++;
        } else {
            ADD(NM("ffn_gate.weight"), qt, 2, T_E, T_FF); k++;
            ADD(NM("ffn_up.weight"), qt2, 2, T_E, T_FF); k++;
        }
        ADD(NM("ffn_down.weight"), qt, 2, T_FF, T_E); k++;
        if (fd->post) {
            ADD(NM("attn_post_norm.weight"), GGML_TYPE_F32, 1, T_E, 0); k++;
            ADD(NM("ffn_post_norm.weight"), GGML_TYPE_F32, 1, T_E, 0); k++;
        }
#undef NM
    }
#undef ADD
    return n;
}

typedef struct { const char *k; int type; uint32_t u; float f; const char *s; } kv_ent;

static int syn_write(const fam_def *fd, const char *path, int quantized)
{
    tsyn ts[T_MAXNT];
    int nt = syn_tensors(fd, ts, quantized);
    kv_ent kvs[24];
    int nk = 0;
#define KVS(kk, ss) do { kvs[nk].k = kk; kvs[nk].type = GGUF_TYPE_STRING; \
    kvs[nk].s = ss; nk++; } while (0)
#define KVU(kk, uu) do { kvs[nk].k = kk; kvs[nk].type = GGUF_TYPE_UINT32; \
    kvs[nk].u = uu; nk++; } while (0)
#define KVF(kk, ff) do { kvs[nk].k = kk; kvs[nk].type = GGUF_TYPE_FLOAT32; \
    kvs[nk].f = ff; nk++; } while (0)
    KVS("general.architecture", fd->arch);
    KVS("general.name", "synthetic");
    static char kbuf[16][96];
    int kb = 0;
#define KVU_A(suf, uu) do { snprintf(kbuf[kb], 96, "%s.%s", fd->arch, suf); \
    KVU(kbuf[kb], uu); kb++; } while (0)
#define KVF_A(suf, ff) do { snprintf(kbuf[kb], 96, "%s.%s", fd->arch, suf); \
    KVF(kbuf[kb], ff); kb++; } while (0)
    KVU_A("block_count", T_L);
    KVU_A("context_length", (uint32_t)T_CTX);
    KVU_A("embedding_length", T_E);
    KVU_A("feed_forward_length", T_FF);
    KVU_A("attention.head_count", (uint32_t)T_H);
    KVU_A("attention.head_count_kv", T_KV);
    KVU_A("attention.key_length", T_HD);
    KVF_A("rope.freq_base", 10000.0f);
    KVF_A("attention.layer_norm_rms_epsilon", 1e-5f);
    if (fd->window)
        KVU_A("attention.sliding_window", (uint32_t)fd->window);
    if (fd->softcap == 2) {
        KVF_A("attention.query_pre_attn_scalar", 128.0f);
        KVF_A("attn_logit_softcapping", 50.0f);
    }
    if (fd->softcap)
        KVF_A("final_logit_softcapping", 30.0f);
#undef AK
    FILE *f = fopen(path, "wb");
    if (!f)
        return 0;
    wr_u32(f, GGUF_MAGIC);
    wr_u32(f, 3);
    wr_u64(f, (uint64_t)nt);
    wr_u64(f, (uint64_t)nk);
    for (int i = 0; i < nk; i++) {
        wr_str(f, kvs[i].k);
        wr_u32(f, (uint32_t)kvs[i].type);
        if (kvs[i].type == GGUF_TYPE_STRING)
            wr_str(f, kvs[i].s);
        else if (kvs[i].type == GGUF_TYPE_UINT32)
            wr_u32(f, kvs[i].u);
        else
            fwrite(&kvs[i].f, 4, 1, f);
    }
    uint64_t off = 0;
    uint64_t offs[T_MAXNT];
    for (int i = 0; i < nt; i++) {
        offs[i] = off;
        uint64_t ne = ts[i].d0 * (ts[i].nd > 1 ? ts[i].d1 : 1);
        uint64_t nb = ne / ggml_block_size(ts[i].type) *
                      ggml_type_size(ts[i].type);
        off += (nb + 31) & ~(uint64_t)31;
    }
    for (int i = 0; i < nt; i++) {
        wr_str(f, ts[i].name);
        wr_u32(f, (uint32_t)ts[i].nd);
        wr_u64(f, ts[i].d0);
        if (ts[i].nd > 1)
            wr_u64(f, ts[i].d1);
        wr_u32(f, ts[i].type);
        wr_u64(f, offs[i]);
    }
    long pos = ftell(f);
    while (pos % 32) { fputc(0, f); pos++; }
    for (int i = 0; i < nt; i++) {
        uint64_t ne = ts[i].d0 * (ts[i].nd > 1 ? ts[i].d1 : 1);
        uint32_t bs = ggml_block_size(ts[i].type);
        uint32_t tsz = ggml_type_size(ts[i].type);
        uint64_t nb = ne / bs * tsz;
        uint8_t *buf = calloc(1, (size_t)nb);
        if (ts[i].type == GGML_TYPE_F32) {
            float *fp = (float *)buf;
            int is_norm = strstr(ts[i].name, "_norm.weight") != NULL;
            int is_freqs = strstr(ts[i].name, "rope_freqs") != NULL;
            int is_bias = strstr(ts[i].name, ".bias") != NULL;
            for (uint64_t k = 0; k < ne; k++) {
                if (is_freqs)
                    fp[k] = 1.0f + (float)(k % 8) * 0.5f;
                else if (is_norm)
                    /* gemma stores (gamma - 1); the engine folds +1 */
                    fp[k] = (fd->gemma ? 0.0f : 1.0f) + frand() * 0.2f;
                else if (is_bias)
                    fp[k] = frand() * 0.05f;
                else
                    fp[k] = frand() * 0.1f;
            }
        } else {
            for (uint64_t b = 0; b < ne / bs; b++) {
                uint8_t *blk = buf + b * tsz;
                if (ts[i].type == GGML_TYPE_Q4_K) {
                    uint16_t d = f2h(0.002f + frand() * 0.006f);
                    uint16_t dm = f2h(0.001f + frand() * 0.003f);
                    memcpy(blk, &d, 2);
                    memcpy(blk + 2, &dm, 2);
                    for (int j = 4; j < 144; j++)
                        blk[j] = (uint8_t)(lcg >> 16);
                } else {
                    for (int j = 0; j < 192; j++)
                        blk[j] = (uint8_t)(lcg >> 16);
                    for (int j = 0; j < 16; j++)
                        blk[192 + j] = (uint8_t)(int8_t)((lcg >> 16) % 15 - 7);
                    uint16_t d = f2h(0.001f + frand() * 0.004f);
                    memcpy(blk + 208, &d, 2);
                }
            }
        }
        fwrite(buf, 1, (size_t)nb, f);
        free(buf);
        uint64_t pad = ((nb + 31) & ~(uint64_t)31) - nb;
        for (uint64_t k = 0; k < pad; k++)
            fputc(0, f);
    }
    fclose(f);
    return 1;
}

/* ---------------- check driver ---------------- */

static int argmaxf(const float *x, int n)
{
    int best = 0;
    for (int i = 1; i < n; i++)
        if (x[i] > x[best])
            best = i;
    return best;
}

static double max_diff(const float *a, const double *b, int n)
{
    double m = 0;
    for (int i = 0; i < n; i++) {
        double d = fabs((double)a[i] - b[i]);
        if (d > m)
            m = d;
    }
    return m;
}

static int run_checks(llm_engine *e, const char *label)
{
    const llm_cfg *c = llm_config(e);
    printf("== %s: %s embd=%d L=%d heads=%d/%d hd=%d ff=%d vocab=%d ctx=%d ==\n",
           label, llm_arch(e), c->n_embd, c->n_layers, c->n_head, c->n_head_kv,
           c->head_dim, c->n_ff, c->n_vocab, llm_ctx(e));
    int T = T_SEQ;
    int tokens[T_SEQ];
    tokens[0] = 1; tokens[1] = 5; tokens[2] = 9;
    float *li = malloc((size_t)T * c->n_vocab * 4);
    double *lr = malloc((size_t)c->n_vocab * 8);
    float *lb = malloc((size_t)c->n_vocab * 4);
    for (int p = 0; p < T; p++) {
        if (p >= T_PROMPT)
            tokens[p] = argmaxf(li + (size_t)(p - 1) * c->n_vocab, c->n_vocab);
        llm_step(e, tokens[p], p, li + (size_t)p * c->n_vocab);
        llm_ref_forward(e, tokens, p + 1, lr);
        char lbl[64];
        snprintf(lbl, sizeof(lbl), "logits pos %d vs double ref", p);
        report(lbl, max_diff(li + (size_t)p * c->n_vocab, lr, c->n_vocab),
               2e-3);
        if (p >= T_PROMPT) {
            /* tokens[p] came from float logits at p-1; the double ref for
             * p-1 is the last row of a p-token forward */
            llm_ref_forward(e, tokens, p, lr);
            int rr = 0;
            for (int i = 1; i < c->n_vocab; i++)
                if (lr[i] > lr[rr])
                    rr = i;
            snprintf(lbl, sizeof(lbl), "token pos %d vs ref argmax", p);
            ocheck(lbl, tokens[p] == rr);
        }
    }
    printf("sequence:");
    for (int p = 0; p < T; p++)
        printf(" %d", tokens[p]);
    printf("\n");
    for (int p = 0; p < T; p++) {
        llm_batch(e, tokens, p + 1, lb);
        char lbl[64];
        snprintf(lbl, sizeof(lbl), "batch==incr pos %d", p);
        double m = 0;
        for (int i = 0; i < c->n_vocab; i++) {
            double d = fabs((double)lb[i] - li[(size_t)p * c->n_vocab + i]);
            if (d > m)
                m = d;
        }
        report(lbl, m, 1e-5);
    }
    free(li); free(lr); free(lb);
    return 1;
}

/* Attention over many positions: with 4 query heads per KV head and plen
 * well past the kernel's stream count, every position stream runs several
 * rounds and the checked lengths straddle the points where the two halves of
 * a warp end unevenly. */
static void run_long_checks(llm_engine *e, const char *label)
{
    const llm_cfg *c = llm_config(e);
    printf("== %s: long sequence heads=%d/%d ctx=%d ==\n", label, c->n_head,
           c->n_head_kv, llm_ctx(e));
    static const int at[] = { 30, 31, 32, 33, 62, 63, 64, 65, T_LONG - 1 };
    int tokens[T_LONG];
    float *li = malloc((size_t)c->n_vocab * 4);
    double *lr = malloc((size_t)c->n_vocab * 8);
    unsigned k = 0;
    for (int p = 0; p < T_LONG; p++) {
        tokens[p] = (p * 37 + 11) % c->n_vocab;
        int want = k < sizeof(at) / sizeof(at[0]) && at[k] == p;
        llm_step(e, tokens[p], p, want ? li : NULL);
        if (!want)
            continue;
        llm_ref_forward(e, tokens, p + 1, lr);
        char lbl[64];
        snprintf(lbl, sizeof(lbl), "long logits pos %d vs double ref", p);
        report(lbl, max_diff(li, lr, c->n_vocab), 2e-3);
        k++;
    }
    free(li); free(lr);
}

static void resolve_cubin(const char *arg, char *path, size_t cap)
{
    size_t alen = strlen(arg);
    if ((alen > 6 && strcmp(arg + alen - 6, ".cubin") == 0) ||
        (alen > 7 && strcmp(arg + alen - 7, ".fatbin") == 0) ||
        (alen > 4 && strcmp(arg + alen - 4, ".q8b") == 0))
        snprintf(path, cap, "%s", arg);
    else
        snprintf(path, cap, "%s/ops.cubin", arg);
}

static int selftest(const char *cubin_arg)
{
    char cubin[512];
    resolve_cubin(cubin_arg, cubin, sizeof(cubin));
    for (int fi = 0; fi < N_FAM; fi++) {
        for (int q = 0; q < 2; q++) {
            char path[128];
            snprintf(path, sizeof(path), "llm_selftest_%s_%s.gguf",
                     fams[fi].arch, q ? "quant" : "f32");
            lcg = 777;
            if (!syn_write(&fams[fi], path, q)) {
                printf("cannot write %s\n", path);
                return 1;
            }
            llm_engine *e = llm_load(path, cubin, T_SEQ);
            if (!e) {
                printf("load failed: %s\n", path);
                return 1;
            }
            char label[96];
            snprintf(label, sizeof(label), "%s %s", fams[fi].arch,
                     q ? "quantized (Q4_K/Q6_K/F32)" : "F32");
            run_checks(e, label);
            llm_free(e);
            remove(path);
        }
    }
    T_H = 4 * T_KV;
    T_CTX = T_LONG;
    for (int q = 0; q < 2; q++) {
        const char *path = "llm_selftest_long.gguf";
        lcg = 777;
        if (!syn_write(&fams[0], path, q)) {
            printf("cannot write %s\n", path);
            return 1;
        }
        llm_engine *e = llm_load(path, cubin, T_LONG);
        if (!e) {
            printf("load failed: %s\n", path);
            return 1;
        }
        run_long_checks(e, q ? "llama quantized" : "llama F32");
        llm_free(e);
        remove(path);
    }
    T_H = 4;
    T_CTX = T_SEQ;
    printf("selftest: %d passed, %d failed\n", n_pass, n_fail);
    return n_fail ? 1 : 0;
}

/* ---------------- generation ---------------- */

static char reply[65536];
static size_t reply_len;

static int print_cb(const char *piece, int32_t id, void *user)
{
    (void)id; (void)user;
    size_t l = strlen(piece);
    fwrite(piece, 1, l, stdout);
    fflush(stdout);
    if (reply_len + l < sizeof(reply)) {
        memcpy(reply + reply_len, piece, l);
        reply_len += l;
        reply[reply_len] = 0;
    }
    return 0;
}

static void print_stats(const llm_stats *st)
{
    const char *fin = st->finish == LLM_FINISH_STOP ? "stop" :
                      st->finish == LLM_FINISH_ABORT ? "abort" : "length";
    printf("\n[%d prompt tok, %d gen tok, prefill %.0f ms, decode %.0f ms"
           " (%.2f tok/s), finish=%s]\n",
           st->prompt_tokens, st->gen_tokens, st->prefill_ms, st->decode_ms,
           st->decode_ms > 0 ? st->decode_steps * 1000.0 / st->decode_ms : 0.0,
           fin);
}

int llm_server_main(int argc, char **argv);

int main(int argc, char **argv)
{
    const char *mode = NULL, *model = NULL, *cubin = "ops.cubin";
    const char *prompt = "Give me a short introduction to large language models.";
    const char *system = NULL;
    int tokens = 64, ctx = 0, prof = 0, turn = 0, server = 0, port = 8080;
    int tokens_set = 0;
    llm_params p;
    memset(&p, 0, sizeof(p));
    p.max_tokens = 64;
    const char *stops[8];
    int n_stop = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--selftest") && i + 1 < argc) {
            mode = "selftest"; cubin = argv[++i];
        } else if (!strcmp(argv[i], "--gen") && i + 1 < argc) {
            mode = "gen"; model = argv[++i];
        } else if (!strcmp(argv[i], "--raw") && i + 1 < argc) {
            mode = "raw"; model = argv[++i];
        } else if (!strcmp(argv[i], "-s"))
            server = 1;
        else if (!strcmp(argv[i], "--port") && i + 1 < argc)
            port = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--cubin") && i + 1 < argc)
            cubin = argv[++i];
        else if (!strcmp(argv[i], "--prompt") && i + 1 < argc)
            prompt = argv[++i];
        else if (!strcmp(argv[i], "--system") && i + 1 < argc)
            system = argv[++i];
        else if (!strcmp(argv[i], "--tokens") && i + 1 < argc) {
            tokens = atoi(argv[++i]);
            tokens_set = 1;
        } else if (!strcmp(argv[i], "--ctx") && i + 1 < argc)
            ctx = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--temp") && i + 1 < argc)
            p.temperature = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--top-p") && i + 1 < argc)
            p.top_p = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--top-k") && i + 1 < argc)
            p.top_k = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--seed") && i + 1 < argc)
            p.seed = (uint64_t)strtoull(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--stop") && i + 1 < argc && n_stop < 8)
            stops[n_stop++] = argv[++i];
        else if (!strcmp(argv[i], "--prof"))
            prof = 1;
        else if (!strcmp(argv[i], "--ignore-eos"))
            llm_set_ignore_eos(1);
        else if (!strcmp(argv[i], "--turn"))
            turn = 1;
        else if (!model && argv[i][0] != '-')
            model = argv[i];
        else {
            printf("unknown arg: %s\n", argv[i]);
            return 1;
        }
    }
    if (!mode && !model) {
        printf("usage: llm <model.gguf> [options]          interactive chat\n"
               "       llm <model.gguf> -s [--port N]      OpenAI HTTP server\n"
               "       llm --selftest <cubin-dir|file>\n"
               "       llm --gen <model.gguf> [--cubin path] [--prompt text]\n"
               "           [--system text] [--turn] [--tokens N] [--ctx N]\n"
               "           [--temp F] [--top-p F] [--top-k N] [--seed N]\n"
               "           [--stop S] [--prof] [--ignore-eos]\n"
               "       llm --raw <model.gguf> --prompt text [options]\n");
        return 1;
    }
    if (mode && !strcmp(mode, "selftest"))
        return selftest(cubin);
    if (server) {
        char portstr[16], ctxstr[16];
        snprintf(portstr, sizeof(portstr), "%d", port);
        snprintf(ctxstr, sizeof(ctxstr), "%d", ctx);
        char *sargv[8];
        int sn = 0;
        sargv[sn++] = (char *)"llm_server";
        sargv[sn++] = (char *)model;
        sargv[sn++] = (char *)"--cubin";
        sargv[sn++] = (char *)cubin;
        sargv[sn++] = (char *)"--port";
        sargv[sn++] = portstr;
        sargv[sn++] = (char *)"--ctx";
        sargv[sn++] = ctxstr;
        return llm_server_main(sn, sargv);
    }
    char cubin_path[512];
    resolve_cubin(cubin, cubin_path, sizeof(cubin_path));
    llm_set_prof(prof);
    if (!mode && !tokens_set)
        tokens = 512;   /* interactive default */
    p.max_tokens = tokens;
    p.stop = stops;
    p.n_stop = n_stop;
    llm_engine *e = llm_load(model, cubin_path, ctx);
    if (!e)
        return 1;
    llm_stats st;
    if (mode && !strcmp(mode, "raw")) {
        if (llm_complete(e, prompt, 1, &p, print_cb, NULL, &st))
            return 1;
        print_stats(&st);
        llm_free(e);
        return 0;
    }
    tok_msg msgs[64];
    int n_msg = 0;
    if (system) {
        msgs[n_msg].role = "system";
        msgs[n_msg].content = system;
        n_msg++;
    }
    if (mode && !turn) {
        msgs[n_msg].role = "user";
        msgs[n_msg].content = prompt;
        n_msg++;
        if (llm_chat(e, msgs, n_msg, &p, print_cb, NULL, &st))
            return 1;
        print_stats(&st);
        llm_free(e);
        return 0;
    }
    /* interactive multi-turn: read user lines, keep the full history */
    printf("%s (%s, ctx %d) — type exit/quit to leave\n",
           llm_name(e), llm_arch(e), llm_ctx(e));
    static char replies[32][8192];
    static char lines[32][4096];
    char line[4096];
    int n_turn = 0;
    for (;;) {
        printf("user> ");
        fflush(stdout);
        if (!fgets(line, sizeof(line), stdin))
            break;
        size_t l = strlen(line);
        while (l && (line[l - 1] == '\n' || line[l - 1] == '\r'))
            line[--l] = 0;
        if (!strcmp(line, "exit") || !strcmp(line, "quit"))
            break;
        if (!l)
            continue;
        if (n_msg + 2 > 64 || n_turn >= 32) {
            printf("history full\n");
            break;
        }
        snprintf(lines[n_turn], sizeof(lines[n_turn]), "%s", line);
        msgs[n_msg].role = "user";
        msgs[n_msg].content = lines[n_turn];
        n_msg++;
        reply_len = 0;
        reply[0] = 0;
        if (llm_chat(e, msgs, n_msg, &p, print_cb, NULL, &st))
            break;
        print_stats(&st);
        snprintf(replies[n_turn], sizeof(replies[n_turn]), "%s", reply);
        msgs[n_msg].role = "assistant";
        msgs[n_msg].content = replies[n_turn];
        n_msg++;
        n_turn++;
    }
    llm_free(e);
    return 0;
}