/*
 * qwen_llm.c - Qwen3 dense transformer inference runtime on the libkuda
 * driver API, weights loaded from a GGUF file via libgguf (projects/qwen).
 * Lineage of mini_llm (M4 of the Orin LLM route), extended for Qwen3:
 *   - GQA attention (n_head query heads, n_head_kv KV heads)
 *   - per-head Q/K RMSNorm before rope
 *   - NeoX split-half rope (HF Qwen3 rotate_half)
 *   - quantized weights kept in ggml Q4_K/Q6_K blocks on device; GEMV
 *     dequantizes on the fly (q4k_gemv/q6k_gemv), F32 tensors use gemv
 *   - tied lm_head: output projection reuses token_embd
 *
 * Decode graph per token:
 *   emb row -> [rmsnorm -> q/k/v gemv -> q/k head-norm -> rope_neox(pos) ->
 *   KV write -> attention_decode_gqa(plen=pos+1) -> o gemv -> residual ->
 *   rmsnorm -> gate/up gemv -> silu -> mul -> down gemv -> residual] x L ->
 *   rmsnorm -> lm_head gemv -> argmax.
 *
 * Modes:
 *   qwen_llm <model.gguf> [cubin-dir|image] [--ctx N]
 *       load + config summary + 3-step decode vs double reference (the
 *       reference dequantizes from host-cached weight bytes; host RAM only)
 *   qwen_llm --selftest [cubin-dir|image]
 *       synthetic tiny Qwen3 models (quantized mix + all-F32), full checks:
 *       logits vs double ref, token argmax, incremental KV vs batch recompute
 *
 * Exit code 0 = all checks pass.
 */
#include <kuda.h>
#include <gguf.h>
#include <bpe.h>
#include "fp16.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <inttypes.h>

static int checks, failures;

#define CHECK(call) do { \
    CUresult _r = (call); \
    if (_r != KUDA_SUCCESS) { \
        const char *_s = NULL; \
        kuGetErrorString(_r, &_s); \
        printf("FAIL %s:%d: %s -> %s\n", __FILE__, __LINE__, #call, \
               _s ? _s : "?"); \
        exit(1); \
    } \
} while (0)

#define OCHECK(x) do { \
    checks++; \
    if (!(x)) { \
        failures++; \
        printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); \
    } \
} while (0)

static void report(const char *name, double max_err, double tol)
{
    checks++;
    int ok = max_err <= tol;
    if (!ok)
        failures++;
    printf("  %-30s max_err=%.3g tol=%.1g  %s\n",
           name, max_err, tol, ok ? "PASS" : "FAIL");
}

/* ---------------- model config + weights ---------------- */

typedef struct {
    int n_layers, n_embd, n_ff, n_head, n_head_kv, head_dim, n_vocab;
    int ctx_len;
    float rope_theta, rms_eps;
} qcfg;

typedef struct {
    const gguf_tensor_info *ti;
    CUdeviceptr ptr;
    uint8_t *host;   /* lazy host copy for the double reference (selftest) */
} weight;

static gguf_context *gguf;
static qcfg cfg;
static int ctx_max;
static float att_scale;

static weight w_emb, w_out_norm;
static weight *w_attn_norm, *w_q, *w_k, *w_v, *w_o, *w_q_norm, *w_k_norm,
              *w_ffn_norm, *w_gate, *w_up, *w_down;

static int cfg_read(void)
{
    uint64_t v;
    float f;
#define CFG_U(key, field) do { \
        if (!gguf_u64(gguf, key, &v)) { printf("missing %s\n", key); return 0; } \
        cfg.field = (int)v; \
    } while (0)
    CFG_U("qwen3.block_count", n_layers);
    CFG_U("qwen3.embedding_length", n_embd);
    CFG_U("qwen3.feed_forward_length", n_ff);
    CFG_U("qwen3.attention.head_count", n_head);
    CFG_U("qwen3.attention.head_count_kv", n_head_kv);
    CFG_U("qwen3.attention.key_length", head_dim);
    CFG_U("qwen3.context_length", ctx_len);
#undef CFG_U
    if (!gguf_f32(gguf, "qwen3.rope.freq_base", &f))
        return 0;
    cfg.rope_theta = f;
    if (!gguf_f32(gguf, "qwen3.attention.layer_norm_rms_epsilon", &f))
        return 0;
    cfg.rms_eps = f;
    const gguf_kv *toks = gguf_kv_find(gguf, "tokenizer.ggml.tokens");
    cfg.n_vocab = toks && toks->type == GGUF_TYPE_ARRAY ?
                  (int)toks->v.arr.count : 0;
    if (cfg.n_vocab == 0) {
        const gguf_tensor_info *ti = gguf_tensor_find(gguf, "token_embd.weight");
        if (ti && ti->n_dims == 2)
            cfg.n_vocab = (int)ti->dims[1];
    }
    if (cfg.n_layers <= 0 || cfg.n_embd <= 0 || cfg.n_head_kv <= 0 ||
        cfg.n_head % cfg.n_head_kv != 0 || cfg.n_vocab <= 0 ||
        cfg.n_embd % 256 != 0 || cfg.n_ff % 256 != 0 ||
        (cfg.n_head * cfg.head_dim) % 256 != 0) {
        printf("unsupported qwen3 config (dims must be multiples of 256 "
               "for quantized GEMV)\n");
        return 0;
    }
    return 1;
}

static int weight_bind(weight *w, const char *name)
{
    w->ti = gguf_tensor_find(gguf, name);
    w->host = NULL;
    if (!w->ti) {
        printf("missing tensor %s\n", name);
        return 0;
    }
    uint32_t t = w->ti->type;
    if (t != GGML_TYPE_F32 && t != GGML_TYPE_Q4_K && t != GGML_TYPE_Q6_K) {
        printf("tensor %s: unsupported type %s\n", name, ggml_type_name(t));
        return 0;
    }
    return 1;
}

static int weights_bind(void)
{
    char name[64];
    if (!weight_bind(&w_emb, "token_embd.weight") ||
        !weight_bind(&w_out_norm, "output_norm.weight"))
        return 0;
    int L = cfg.n_layers;
    w_attn_norm = calloc(L, sizeof(weight));
    w_q = calloc(L, sizeof(weight));
    w_k = calloc(L, sizeof(weight));
    w_v = calloc(L, sizeof(weight));
    w_o = calloc(L, sizeof(weight));
    w_q_norm = calloc(L, sizeof(weight));
    w_k_norm = calloc(L, sizeof(weight));
    w_ffn_norm = calloc(L, sizeof(weight));
    w_gate = calloc(L, sizeof(weight));
    w_up = calloc(L, sizeof(weight));
    w_down = calloc(L, sizeof(weight));
    for (int l = 0; l < L; l++) {
#define BIND(arr, suf) do { \
        snprintf(name, sizeof(name), "blk.%d.%s", l, suf); \
        if (!weight_bind(&arr[l], name)) return 0; \
    } while (0)
        BIND(w_attn_norm, "attn_norm.weight");
        BIND(w_q, "attn_q.weight");
        BIND(w_k, "attn_k.weight");
        BIND(w_v, "attn_v.weight");
        BIND(w_o, "attn_output.weight");
        BIND(w_q_norm, "attn_q_norm.weight");
        BIND(w_k_norm, "attn_k_norm.weight");
        BIND(w_ffn_norm, "ffn_norm.weight");
        BIND(w_gate, "ffn_gate.weight");
        BIND(w_up, "ffn_up.weight");
        BIND(w_down, "ffn_down.weight");
#undef BIND
    }
    return 1;
}

static int weights_upload(void)
{
    uint64_t total = 0;
    for (uint64_t i = 0; i < gguf->n_tensors; i++) {
        const gguf_tensor_info *ti = &gguf->tensors[i];
        uint64_t nb = gguf_tensor_nbytes(ti);
        uint8_t *buf = malloc((size_t)nb);
        if (!buf) {
            printf("oom hosting %s (%" PRIu64 " B)\n", ti->name, nb);
            return 0;
        }
        if (gguf_tensor_read(gguf, ti, 0, buf, nb)) {
            printf("read failed %s\n", ti->name);
            free(buf);
            return 0;
        }
        CUdeviceptr p;
        CHECK(kuMemAlloc(&p, (size_t)nb));
        CHECK(kuMemcpyHtoD(p, buf, (size_t)nb));
        free(buf);
        total += nb;
        /* bind device ptr into the weight table by tensor identity */
        weight *tab[] = { &w_emb, &w_out_norm };
        for (size_t k = 0; k < 2; k++)
            if (tab[k]->ti == ti)
                tab[k]->ptr = p;
        for (int l = 0; l < cfg.n_layers; l++) {
            weight *arr[] = { &w_attn_norm[l], &w_q[l], &w_k[l], &w_v[l],
                &w_o[l], &w_q_norm[l], &w_k_norm[l], &w_ffn_norm[l],
                &w_gate[l], &w_up[l], &w_down[l] };
            for (size_t k = 0; k < sizeof(arr) / sizeof(arr[0]); k++)
                if (arr[k]->ti == ti)
                    arr[k]->ptr = p;
        }
    }
    printf("weights: %" PRIu64 " tensors, %.2f GiB on device\n",
           gguf->n_tensors, (double)total / (1024.0 * 1024.0 * 1024.0));
    return 1;
}

/* ---------------- device state + launch wrappers ---------------- */

static CUstream stream;
static CUfunction f_rms, f_gemv, f_silu, f_add, f_mul, f_rope, f_gqa,
                  f_q4k_gemv, f_q6k_gemv, f_q4k_row, f_q6k_row;
static CUdeviceptr dK, dV;   /* [L, ctx_max, n_head_kv, hd] each */
static CUdeviceptr dx, dxn, dq, dk, dv, dao, dao2, dx2, dxn2,
                   dgate, dup, dhid, dff, dxa, dxb, dlogits;
/* batch scratch (selftest only) */
static CUdeviceptr bx, bxn, bq, bk, bv, bao, bx2, bxn2, bg, bu, bh, bf, bl;

static CUdeviceptr allocf(size_t nfloats)
{
    CUdeviceptr p;
    CHECK(kuMemAlloc(&p, nfloats * sizeof(float)));
    return p;
}

static void launch1d(CUfunction f, int n, int block, void **p)
{
    CHECK(kuLaunchKernel(f, (n + block - 1) / block, 1, 1,
                         block, 1, 1, 0, stream, p, NULL));
}

static void k_rms(CUdeviceptr x, CUdeviceptr g, CUdeviceptr y,
                  int rows, int cols)
{
    float eps = cfg.rms_eps;
    void *p[6] = { &x, &g, &y, &rows, &cols, &eps };
    launch1d(f_rms, rows, 64, p);
}

static void k_add(CUdeviceptr a, CUdeviceptr b, CUdeviceptr c, int n)
{
    void *p[4] = { &a, &b, &c, &n };
    launch1d(f_add, n, 128, p);
}

static void k_mul(CUdeviceptr a, CUdeviceptr b, CUdeviceptr c, int n)
{
    void *p[4] = { &a, &b, &c, &n };
    launch1d(f_mul, n, 128, p);
}

static void k_silu(CUdeviceptr x, int n)
{
    void *p[2] = { &x, &n };
    launch1d(f_silu, n, 128, p);
}

static void k_rope(CUdeviceptr x, int rows, int heads, int pos0)
{
    int cols = cfg.head_dim;
    float base = cfg.rope_theta;
    void *p[6] = { &x, &rows, &cols, &heads, &pos0, &base };
    launch1d(f_rope, rows * (cols / 2), 64, p);
}

static void k_gqa(CUdeviceptr q, CUdeviceptr Kc, CUdeviceptr Vc,
                  CUdeviceptr out, int plen)
{
    int heads = cfg.n_head, kv = cfg.n_head_kv, hd = cfg.head_dim;
    float scale = att_scale;
    void *p[10] = { &q, &Kc, &Vc, &out, &heads, &kv, &hd, &plen,
                    &ctx_max, &scale };
    launch1d(f_gqa, heads, 64, p);
}

/* type-dispatched weight GEMV: y[N] = W[N,K] * x[K] */
static void w_gemv(const weight *w, CUdeviceptr x, CUdeviceptr y, int N, int K)
{
    CUdeviceptr wp = w->ptr;
    if (w->ti->type == GGML_TYPE_F32) {
        CUdeviceptr nb = 0;
        void *p[6] = { &wp, &x, &nb, &y, &N, &K };
        launch1d(f_gemv, N, 64, p);
    } else {
        void *p[5] = { &wp, &x, &y, &N, &K };
        launch1d(w->ti->type == GGML_TYPE_Q4_K ? f_q4k_gemv : f_q6k_gemv,
                 N, 64, p);
    }
}

/* embedding row lookup: y[K] = emb[tok, :] */
static void emb_row(int tok, CUdeviceptr y)
{
    int K = cfg.n_embd;
    if (w_emb.ti->type == GGML_TYPE_F32) {
        CHECK(kuMemcpyDtoD(y, w_emb.ptr + (CUdeviceptr)tok * K * 4,
                           (size_t)K * 4));
    } else {
        void *p[4] = { &w_emb.ptr, &y, &tok, &K };
        launch1d(w_emb.ti->type == GGML_TYPE_Q4_K ? f_q4k_row : f_q6k_row,
                 K / 256, 64, p);
    }
}

static size_t kv_layer_stride(void)
{
    return (size_t)ctx_max * cfg.n_head_kv * cfg.head_dim;
}

/* ---------------- incremental decode ---------------- */

static void step(int tok, int pos, float *logits)
{
    int E = cfg.n_embd, FF = cfg.n_ff;
    int QD = cfg.n_head * cfg.head_dim, KD = cfg.n_head_kv * cfg.head_dim;
    emb_row(tok, dx);
    CUdeviceptr xs = dx;
    for (int l = 0; l < cfg.n_layers; l++) {
        k_rms(xs, w_attn_norm[l].ptr, dxn, 1, E);
        w_gemv(&w_q[l], dxn, dq, QD, E);
        w_gemv(&w_k[l], dxn, dk, KD, E);
        w_gemv(&w_v[l], dxn, dv, KD, E);
        k_rms(dq, w_q_norm[l].ptr, dq, cfg.n_head, cfg.head_dim);
        k_rms(dk, w_k_norm[l].ptr, dk, cfg.n_head_kv, cfg.head_dim);
        k_rope(dq, cfg.n_head, cfg.n_head, pos);
        k_rope(dk, cfg.n_head_kv, cfg.n_head_kv, pos);
        size_t koff = (size_t)l * kv_layer_stride() +
                      (size_t)pos * KD;
        CHECK(kuMemcpyDtoD(dK + koff * 4, dk, (size_t)KD * 4));
        CHECK(kuMemcpyDtoD(dV + koff * 4, dv, (size_t)KD * 4));
        k_gqa(dq, dK + (size_t)l * kv_layer_stride() * 4,
              dV + (size_t)l * kv_layer_stride() * 4, dao, pos + 1);
        w_gemv(&w_o[l], dao, dao2, E, QD);
        k_add(xs, dao2, dx2, E);
        k_rms(dx2, w_ffn_norm[l].ptr, dxn2, 1, E);
        w_gemv(&w_gate[l], dxn2, dgate, FF, E);
        w_gemv(&w_up[l], dxn2, dup, FF, E);
        k_silu(dgate, FF);
        k_mul(dgate, dup, dhid, FF);
        w_gemv(&w_down[l], dhid, dff, E, FF);
        CUdeviceptr xo = (l & 1) ? dxb : dxa;
        k_add(dx2, dff, xo, E);
        xs = xo;
    }
    k_rms(xs, w_out_norm.ptr, dxn, 1, E);
    w_gemv(&w_emb, dxn, dlogits, cfg.n_vocab, E);
    CHECK(kuStreamSynchronize(stream));
    CHECK(kuMemcpyDtoH(logits, dlogits, (size_t)cfg.n_vocab * 4));
}

/* ---------------- batch recompute (selftest) ---------------- */

static void forward_batch(const int *toks, int T, float *logits)
{
    int E = cfg.n_embd, FF = cfg.n_ff;
    int QD = cfg.n_head * cfg.head_dim, KD = cfg.n_head_kv * cfg.head_dim;
    for (int t = 0; t < T; t++)
        emb_row(toks[t], bx + (size_t)t * E * 4);
    for (int l = 0; l < cfg.n_layers; l++) {
        k_rms(bx, w_attn_norm[l].ptr, bxn, T, E);
        for (int t = 0; t < T; t++) {
            CUdeviceptr off = (size_t)t * E * 4;
            w_gemv(&w_q[l], bxn + off, bq + (size_t)t * QD * 4, QD, E);
            w_gemv(&w_k[l], bxn + off, bk + (size_t)t * KD * 4, KD, E);
            w_gemv(&w_v[l], bxn + off, bv + (size_t)t * KD * 4, KD, E);
        }
        k_rms(bq, w_q_norm[l].ptr, bq, T * cfg.n_head, cfg.head_dim);
        k_rms(bk, w_k_norm[l].ptr, bk, T * cfg.n_head_kv, cfg.head_dim);
        k_rope(bq, T * cfg.n_head, cfg.n_head, 0);
        k_rope(bk, T * cfg.n_head_kv, cfg.n_head_kv, 0);
        CHECK(kuMemcpyDtoD(dK + (size_t)l * kv_layer_stride() * 4, bk,
                           (size_t)T * KD * 4));
        CHECK(kuMemcpyDtoD(dV + (size_t)l * kv_layer_stride() * 4, bv,
                           (size_t)T * KD * 4));
        for (int t = 0; t < T; t++) {
            k_gqa(bq + (size_t)t * QD * 4,
                  dK + (size_t)l * kv_layer_stride() * 4,
                  dV + (size_t)l * kv_layer_stride() * 4,
                  bao + (size_t)t * QD * 4, t + 1);
            w_gemv(&w_o[l], bao + (size_t)t * QD * 4,
                   bx2 + (size_t)t * E * 4, E, QD);
        }
        k_add(bx, bx2, bx, T * E);
        k_rms(bx, w_ffn_norm[l].ptr, bxn2, T, E);
        for (int t = 0; t < T; t++) {
            CUdeviceptr ix = (size_t)t * E * 4, fx = (size_t)t * FF * 4;
            w_gemv(&w_gate[l], bxn2 + ix, bg + fx, FF, E);
            w_gemv(&w_up[l], bxn2 + ix, bu + fx, FF, E);
        }
        k_silu(bg, T * FF);
        k_mul(bg, bu, bh, T * FF);
        for (int t = 0; t < T; t++) {
            CUdeviceptr ix = (size_t)t * E * 4, fx = (size_t)t * FF * 4;
            w_gemv(&w_down[l], bh + fx, bf + ix, E, FF);
        }
        k_add(bx, bf, bx, T * E);
    }
    k_rms(bx, w_out_norm.ptr, bxn, T, E);
    for (int t = 0; t < T; t++)
        w_gemv(&w_emb, bxn + (size_t)t * E * 4,
               bl + (size_t)t * cfg.n_vocab * 4, cfg.n_vocab, E);
    CHECK(kuStreamSynchronize(stream));
    CHECK(kuMemcpyDtoH(logits, bl + (size_t)(T - 1) * cfg.n_vocab * 4,
                       (size_t)cfg.n_vocab * 4));
}

/* ---------------- double-precision reference ----------------
 * Quantized weights are dequantized block-by-block from a lazy host cache
 * (ggml_dequantize, cross-checked in qwen_ops_test); accumulation is double. */

static uint8_t *weight_host(weight *w)
{
    if (!w->host) {
        uint64_t nb = gguf_tensor_nbytes(w->ti);
        w->host = malloc((size_t)nb);
        if (!w->host || gguf_tensor_read(gguf, w->ti, 0, w->host, nb)) {
            printf("ref: cannot host %s\n", w->ti->name);
            exit(1);
        }
    }
    return w->host;
}

static void ref_w_gemv(weight *w, const double *x, double *y,
                       int N, int K)
{
    const uint8_t *bytes = weight_host(w);
    uint32_t ts = ggml_type_size(w->ti->type);
    uint32_t bs = ggml_block_size(w->ti->type);
    int nb = K / (int)bs;
    float blk[256];
    for (int i = 0; i < N; i++) {
        double acc = 0;
        const uint8_t *row = bytes + (size_t)i * nb * ts;
        for (int b = 0; b < nb; b++) {
            if (w->ti->type == GGML_TYPE_F32) {
                const float *f = (const float *)(row + (size_t)b * ts);
                for (uint32_t l = 0; l < bs; l++)
                    acc += (double)f[l] * x[b * bs + l];
            } else {
                ggml_dequantize(w->ti->type, row + (size_t)b * ts, blk, bs);
                for (uint32_t l = 0; l < bs; l++)
                    acc += (double)blk[l] * x[b * bs + l];
            }
        }
        y[i] = acc;
    }
}

static void ref_emb_row(int tok, double *y)
{
    int K = cfg.n_embd;
    const uint8_t *bytes = weight_host(&w_emb);
    uint32_t ts = ggml_type_size(w_emb.ti->type);
    uint32_t bs = ggml_block_size(w_emb.ti->type);
    int nb = K / (int)bs;
    const uint8_t *row = bytes + (size_t)tok * nb * ts;
    float blk[256];
    for (int b = 0; b < nb; b++) {
        if (w_emb.ti->type == GGML_TYPE_F32)
            memcpy(blk, row + (size_t)b * ts, (size_t)bs * 4);
        else
            ggml_dequantize(w_emb.ti->type, row + (size_t)b * ts, blk, bs);
        for (uint32_t l = 0; l < bs; l++)
            y[b * bs + l] = blk[l];
    }
}

static void ref_rms(const double *x, weight *g, double *y,
                    int rows, int cols)
{
    const float *gamma = (const float *)weight_host(g);
    for (int r = 0; r < rows; r++) {
        double ss = 0;
        for (int j = 0; j < cols; j++)
            ss += x[r * cols + j] * x[r * cols + j];
        double inv = 1.0 / sqrt(ss / cols + (double)cfg.rms_eps);
        for (int j = 0; j < cols; j++)
            y[r * cols + j] = gamma[j] * x[r * cols + j] * inv;
    }
}

static void ref_rope(double *x, int rows, int heads, int pos0)
{
    int cols = cfg.head_dim, half = cols / 2;
    for (int r = 0; r < rows; r++) {
        int pos = pos0 + r / heads;
        for (int j = 0; j < half; j++) {
            double freq = pow((double)cfg.rope_theta, -(double)(2 * j) / cols);
            double ang = pos * freq;
            double c = cos(ang), s = sin(ang);
            double x0 = x[r * cols + j], x1 = x[r * cols + j + half];
            x[r * cols + j] = x0 * c - x1 * s;
            x[r * cols + j + half] = x0 * s + x1 * c;
        }
    }
}

static void ref_gqa(const double *q, const double *Kc, const double *Vc,
                    double *out, int plen)
{
    int hd = cfg.head_dim, kv = cfg.n_head_kv;
    for (int h = 0; h < cfg.n_head; h++) {
        int kvh = h * kv / cfg.n_head;
        const double *qh = q + h * hd;
        double *scores = malloc((size_t)plen * sizeof(double));
        double m = -1e300, sum = 0;
        for (int p = 0; p < plen; p++) {
            const double *kp = Kc + ((size_t)p * kv + kvh) * hd;
            double s = 0;
            for (int d = 0; d < hd; d++)
                s += kp[d] * qh[d];
            scores[p] = s * (double)att_scale;
            if (scores[p] > m)
                m = scores[p];
        }
        for (int p = 0; p < plen; p++) {
            scores[p] = exp(scores[p] - m);
            sum += scores[p];
        }
        for (int d = 0; d < hd; d++) {
            double acc = 0;
            for (int p = 0; p < plen; p++)
                acc += scores[p] / sum * Vc[((size_t)p * kv + kvh) * hd + d];
            out[h * hd + d] = acc;
        }
        free(scores);
    }
}

static void ref_forward(const int *toks, int T, double *logits)
{
    int E = cfg.n_embd, FF = cfg.n_ff;
    int QD = cfg.n_head * cfg.head_dim, KD = cfg.n_head_kv * cfg.head_dim;
    int L = cfg.n_layers;
    double *rx = malloc((size_t)T * E * 8);
    double *rn = malloc((size_t)T * E * 8);
    double *rq = malloc((size_t)T * QD * 8);
    double *rk = malloc((size_t)T * KD * 8);
    double *rv = malloc((size_t)T * KD * 8);
    double *ra = malloc((size_t)T * QD * 8);
    double *rg = malloc((size_t)T * FF * 8);
    double *rh = malloc((size_t)T * FF * 8);
    double *rK = malloc((size_t)L * T * KD * 8);
    double *rV = malloc((size_t)L * T * KD * 8);
    for (int t = 0; t < T; t++)
        ref_emb_row(toks[t], rx + (size_t)t * E);
    for (int l = 0; l < L; l++) {
        ref_rms(rx, &w_attn_norm[l], rn, T, E);
        for (int t = 0; t < T; t++) {
            ref_w_gemv(&w_q[l], rn + (size_t)t * E, rq + (size_t)t * QD, QD, E);
            ref_w_gemv(&w_k[l], rn + (size_t)t * E, rk + (size_t)t * KD, KD, E);
            ref_w_gemv(&w_v[l], rn + (size_t)t * E, rv + (size_t)t * KD, KD, E);
        }
        ref_rms(rq, &w_q_norm[l], rq, T * cfg.n_head, cfg.head_dim);
        ref_rms(rk, &w_k_norm[l], rk, T * cfg.n_head_kv, cfg.head_dim);
        ref_rope(rq, T * cfg.n_head, cfg.n_head, 0);
        ref_rope(rk, T * cfg.n_head_kv, cfg.n_head_kv, 0);
        memcpy(rK + (size_t)l * T * KD, rk, (size_t)T * KD * 8);
        memcpy(rV + (size_t)l * T * KD, rv, (size_t)T * KD * 8);
        for (int t = 0; t < T; t++) {
            ref_gqa(rq + (size_t)t * QD, rK + (size_t)l * T * KD,
                    rV + (size_t)l * T * KD, ra + (size_t)t * QD, t + 1);
            ref_w_gemv(&w_o[l], ra + (size_t)t * QD, rn + (size_t)t * E, E, QD);
            for (int j = 0; j < E; j++)
                rx[(size_t)t * E + j] += rn[(size_t)t * E + j];
        }
        ref_rms(rx, &w_ffn_norm[l], rn, T, E);
        for (int t = 0; t < T; t++) {
            ref_w_gemv(&w_gate[l], rn + (size_t)t * E, rg + (size_t)t * FF, FF, E);
            ref_w_gemv(&w_up[l], rn + (size_t)t * E, rh + (size_t)t * FF, FF, E);
            for (int j = 0; j < FF; j++) {
                double g = rg[(size_t)t * FF + j];
                rg[(size_t)t * FF + j] = g / (1.0 + exp(-g)) * rh[(size_t)t * FF + j];
            }
            ref_w_gemv(&w_down[l], rg + (size_t)t * FF, rn + (size_t)t * E, E, FF);
            for (int j = 0; j < E; j++)
                rx[(size_t)t * E + j] += rn[(size_t)t * E + j];
        }
    }
    ref_rms(rx, &w_out_norm, rn, T, E);
    ref_w_gemv(&w_emb, rn + (size_t)(T - 1) * E, logits, cfg.n_vocab, E);
    free(rx); free(rn); free(rq); free(rk); free(rv); free(ra);
    free(rg); free(rh); free(rK); free(rV);
}

/* ---------------- device alloc / free ---------------- */

static int kv_alloc(int with_batch, int T)
{
    size_t kvn = (size_t)cfg.n_layers * kv_layer_stride();
    dK = allocf(kvn);
    dV = allocf(kvn);
    CHECK(kuMemsetD32(dK, 0, kvn));
    CHECK(kuMemsetD32(dV, 0, kvn));
    int E = cfg.n_embd, FF = cfg.n_ff;
    int QD = cfg.n_head * cfg.head_dim, KD = cfg.n_head_kv * cfg.head_dim;
    dx = allocf(E); dxn = allocf(E); dq = allocf(QD); dk = allocf(KD);
    dv = allocf(KD); dao = allocf(QD); dao2 = allocf(E); dx2 = allocf(E);
    dxn2 = allocf(E); dgate = allocf(FF); dup = allocf(FF); dhid = allocf(FF);
    dff = allocf(E); dxa = allocf(E); dxb = allocf(E);
    dlogits = allocf(cfg.n_vocab);
    if (with_batch) {
        bx = allocf((size_t)T * E); bxn = allocf((size_t)T * E);
        bq = allocf((size_t)T * QD); bk = allocf((size_t)T * KD);
        bv = allocf((size_t)T * KD); bao = allocf((size_t)T * QD);
        bx2 = allocf((size_t)T * E); bxn2 = allocf((size_t)T * E);
        bg = allocf((size_t)T * FF); bu = allocf((size_t)T * FF);
        bh = allocf((size_t)T * FF); bf = allocf((size_t)T * E);
        bl = allocf((size_t)T * cfg.n_vocab);
    }
    return 1;
}

static void dev_free(int with_batch)
{
    CUdeviceptr ps[] = { dK, dV, dx, dxn, dq, dk, dv, dao, dao2, dx2, dxn2,
        dgate, dup, dhid, dff, dxa, dxb, dlogits };
    for (size_t i = 0; i < sizeof(ps) / sizeof(ps[0]); i++)
        CHECK(kuMemFree(ps[i]));
    if (with_batch) {
        CUdeviceptr bs[] = { bx, bxn, bq, bk, bv, bao, bx2, bxn2, bg, bu,
            bh, bf, bl };
        for (size_t i = 0; i < sizeof(bs) / sizeof(bs[0]); i++)
            CHECK(kuMemFree(bs[i]));
    }
}

static int kuda_setup(const char *cubin_path)
{
    CHECK(kuInit(0));
    int ndev = 0;
    CHECK(kuDeviceGetCount(&ndev));
    if (ndev == 0) {
        printf("no device\n");
        return 0;
    }
    CUdevice dev;
    CHECK(kuDeviceGet(&dev, 0));
    char name[128];
    CHECK(kuDeviceGetName(name, sizeof(name), dev));
    printf("device 0: %s\n", name);
    CUcontext ctx;
    CHECK(kuCtxCreate(&ctx, 0, dev));
    CHECK(kuStreamCreate(&stream, KU_STREAM_DEFAULT));
    CUmodule mod;
    CHECK(kuModuleLoad(&mod, cubin_path));
    printf("module: %s\n", cubin_path);
    CHECK(kuModuleGetFunction(&f_rms, mod, "rmsnorm"));
    CHECK(kuModuleGetFunction(&f_gemv, mod, "gemv"));
    CHECK(kuModuleGetFunction(&f_silu, mod, "silu"));
    CHECK(kuModuleGetFunction(&f_add, mod, "vec_add"));
    CHECK(kuModuleGetFunction(&f_mul, mod, "vec_mul"));
    CHECK(kuModuleGetFunction(&f_rope, mod, "rope_neox"));
    CHECK(kuModuleGetFunction(&f_gqa, mod, "attention_decode_gqa"));
    CHECK(kuModuleGetFunction(&f_q4k_gemv, mod, "q4k_gemv"));
    CHECK(kuModuleGetFunction(&f_q6k_gemv, mod, "q6k_gemv"));
    CHECK(kuModuleGetFunction(&f_q4k_row, mod, "q4k_row"));
    CHECK(kuModuleGetFunction(&f_q6k_row, mod, "q6k_row"));
    return 1;
}

/* ---------------- synthetic tiny GGUF (selftest) ---------------- */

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
static void wr_kv_str(FILE *f, const char *k, const char *v)
{
    wr_str(f, k); wr_u32(f, GGUF_TYPE_STRING); wr_str(f, v);
}
static void wr_kv_u32(FILE *f, const char *k, uint32_t v)
{
    wr_str(f, k); wr_u32(f, GGUF_TYPE_UINT32); wr_u32(f, v);
}
static void wr_kv_f32(FILE *f, const char *k, float v)
{
    wr_str(f, k); wr_u32(f, GGUF_TYPE_FLOAT32); fwrite(&v, 4, 1, f);
}

enum { T_E = 256, T_L = 2, T_H = 4, T_KV = 2, T_HD = 64, T_FF = 512,
       T_V = 256, T_SEQ = 8, T_PROMPT = 3 };


static void gen_q4k_blk(uint8_t *b)
{
    uint16_t d = f2h(0.002f + frand() * 0.006f);
    uint16_t dm = f2h(0.001f + frand() * 0.003f);
    memcpy(b, &d, 2);
    memcpy(b + 2, &dm, 2);
    for (int i = 0; i < 12; i++)
        b[4 + i] = (uint8_t)(lcg >> 16);
    for (int i = 0; i < 128; i++)
        b[16 + i] = (uint8_t)(lcg >> 16);
}

static void gen_q6k_blk(uint8_t *b)
{
    for (int i = 0; i < 192; i++)
        b[i] = (uint8_t)(lcg >> 16);
    for (int i = 0; i < 16; i++)
        b[192 + i] = (uint8_t)(int8_t)((lcg >> 16) % 15 - 7);
    uint16_t d = f2h(0.001f + frand() * 0.004f);
    memcpy(b + 208, &d, 2);
}

typedef struct {
    const char *name;
    uint32_t type;
    uint64_t d0, d1;
    int nd;
} tsyn;

static int syn_tensors(tsyn *out, int quantized)
{
    int n = 0;
#define ADD(nm, t, ndims, a, b) do { out[n].name = nm; out[n].type = t; \
    out[n].nd = ndims; out[n].d0 = a; out[n].d1 = b; n++; } while (0)
    ADD("token_embd.weight", quantized ? GGML_TYPE_Q6_K : GGML_TYPE_F32,
        2, T_E, T_V);
    ADD("output_norm.weight", GGML_TYPE_F32, 1, T_E, 0);
    static char names[T_L][11][40];
    static const char *suf[11] = {
        "attn_norm.weight", "attn_q.weight", "attn_k.weight",
        "attn_v.weight", "attn_output.weight", "attn_q_norm.weight",
        "attn_k_norm.weight", "ffn_norm.weight", "ffn_gate.weight",
        "ffn_up.weight", "ffn_down.weight"
    };
    for (int l = 0; l < T_L; l++) {
        for (int k = 0; k < 11; k++)
            snprintf(names[l][k], sizeof(names[l][k]), "blk.%d.%s", l, suf[k]);
        uint32_t qt = quantized ? GGML_TYPE_Q4_K : GGML_TYPE_F32;
        uint32_t qt2 = quantized ? GGML_TYPE_Q6_K : GGML_TYPE_F32;
        ADD(names[l][0], GGML_TYPE_F32, 1, T_E, 0);
        ADD(names[l][1], qt, 2, T_E, T_H * T_HD);
        ADD(names[l][2], qt2, 2, T_E, T_KV * T_HD);
        ADD(names[l][3], qt, 2, T_E, T_KV * T_HD);
        ADD(names[l][4], qt, 2, T_H * T_HD, T_E);
        ADD(names[l][5], GGML_TYPE_F32, 1, T_HD, 0);
        ADD(names[l][6], GGML_TYPE_F32, 1, T_HD, 0);
        ADD(names[l][7], GGML_TYPE_F32, 1, T_E, 0);
        ADD(names[l][8], qt, 2, T_E, T_FF);
        ADD(names[l][9], qt2, 2, T_E, T_FF);
        ADD(names[l][10], qt, 2, T_FF, T_E);
    }
#undef ADD
    return n;
}

static int syn_write(const char *path, int quantized)
{
    tsyn ts[2 + T_L * 11];
    int nt = syn_tensors(ts, quantized);
    FILE *f = fopen(path, "wb");
    if (!f)
        return 0;
    wr_u32(f, GGUF_MAGIC);
    wr_u32(f, 3);
    wr_u64(f, (uint64_t)nt);
    wr_u64(f, 10);
    wr_kv_str(f, "general.architecture", "qwen3");
    wr_kv_u32(f, "qwen3.block_count", T_L);
    wr_kv_u32(f, "qwen3.context_length", T_SEQ);
    wr_kv_u32(f, "qwen3.embedding_length", T_E);
    wr_kv_u32(f, "qwen3.feed_forward_length", T_FF);
    wr_kv_u32(f, "qwen3.attention.head_count", T_H);
    wr_kv_u32(f, "qwen3.attention.head_count_kv", T_KV);
    wr_kv_u32(f, "qwen3.attention.key_length", T_HD);
    wr_kv_f32(f, "qwen3.rope.freq_base", 10000.0f);
    wr_kv_f32(f, "qwen3.attention.layer_norm_rms_epsilon", 1e-5f);

    /* tensor directory: offsets assigned sequentially, 32-aligned */
    uint64_t off = 0;
    uint64_t offs[2 + T_L * 11];
    for (int i = 0; i < nt; i++) {
        offs[i] = off;
        uint64_t ne = ts[i].d0 * (ts[i].nd > 1 ? ts[i].d1 : 1);
        uint32_t bs = ggml_block_size(ts[i].type);
        uint32_t tsz = ggml_type_size(ts[i].type);
        uint64_t nb = ne / bs * tsz;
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
            for (uint64_t k = 0; k < ne; k++)
                fp[k] = is_norm ? 1.0f + frand() * 0.2f : frand() * 0.1f;
        } else {
            uint64_t nblk = ne / bs;
            for (uint64_t b = 0; b < nblk; b++) {
                if (ts[i].type == GGML_TYPE_Q4_K)
                    gen_q4k_blk(buf + b * tsz);
                else
                    gen_q6k_blk(buf + b * tsz);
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

/* ---------------- check drivers ---------------- */

static int argmax(const float *x, int n)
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

static int run_model_checks(const char *label, int T, int do_batch)
{
    printf("== %s: dim=%d layers=%d heads=%d/%d hd=%d ff=%d vocab=%d ctx=%d ==\n",
           label, cfg.n_embd, cfg.n_layers, cfg.n_head, cfg.n_head_kv,
           cfg.head_dim, cfg.n_ff, cfg.n_vocab, ctx_max);
    int tokens[T_SEQ];
    tokens[0] = 1; tokens[1] = 5; tokens[2] = 9;
    float *logits_inc = malloc((size_t)T * cfg.n_vocab * 4);
    double *logits_ref = malloc((size_t)cfg.n_vocab * 8);
    float *logits_batch = malloc((size_t)cfg.n_vocab * 4);
    int ref_token[T_SEQ];
    for (int p = 0; p < T; p++) {
        if (p >= T_PROMPT)
            tokens[p] = argmax(logits_inc + (size_t)(p - 1) * cfg.n_vocab,
                               cfg.n_vocab);
        step(tokens[p], p, logits_inc + (size_t)p * cfg.n_vocab);
        ref_forward(tokens, p + 1, logits_ref);
        char lbl[48];
        snprintf(lbl, sizeof(lbl), "logits pos %d vs double ref", p);
        report(lbl, max_diff(logits_inc + (size_t)p * cfg.n_vocab,
                             logits_ref, cfg.n_vocab), 2e-3);
        ref_token[p] = 0;
        for (int i = 1; i < cfg.n_vocab; i++)
            if (logits_ref[i] > logits_ref[ref_token[p]])
                ref_token[p] = i;
        if (p >= T_PROMPT) {
            snprintf(lbl, sizeof(lbl), "token pos %d vs ref argmax", p);
            OCHECK(tokens[p] == ref_token[p - 1]);
        }
    }
    printf("sequence:");
    for (int p = 0; p < T; p++)
        printf(" %d", tokens[p]);
    printf("\n");
    if (do_batch) {
        for (int p = 0; p < T; p++) {
            forward_batch(tokens, p + 1, logits_batch);
            char lbl[48];
            snprintf(lbl, sizeof(lbl), "batch==incr pos %d", p);
            double m = 0;
            for (int i = 0; i < cfg.n_vocab; i++) {
                double d = fabs((double)logits_batch[i] -
                                logits_inc[(size_t)p * cfg.n_vocab + i]);
                if (d > m)
                    m = d;
            }
            report(lbl, m, 1e-5);
        }
    }
    free(logits_inc);
    free(logits_ref);
    free(logits_batch);
    return 1;
}

static int load_model(const char *path, int ctx)
{
    gguf = gguf_open(path);
    if (!gguf) {
        printf("cannot parse GGUF: %s\n", path);
        return 0;
    }
    const char *arch = gguf_str(gguf, "general.architecture");
    if (!arch || strcmp(arch, "qwen3") != 0) {
        printf("not a qwen3 GGUF\n");
        return 0;
    }
    if (!cfg_read() || !weights_bind())
        return 0;
    ctx_max = ctx > 0 ? ctx : cfg.ctx_len;
    if (ctx_max > cfg.ctx_len)
        ctx_max = cfg.ctx_len;
    if (ctx <= 0 && ctx_max > 2048)
        ctx_max = 2048;   /* fp32 KV default cap; --ctx overrides */
    att_scale = 1.0f / sqrtf((float)cfg.head_dim);
    const char *name = gguf_str(gguf, "general.name");
    printf("model: %s | %" PRIu64 " tensors | %.2f GiB file\n",
           name ? name : "?", gguf->n_tensors,
           (double)gguf->file_size / (1024.0 * 1024.0 * 1024.0));
    return weights_upload();
}

static void resolve_cubin(const char *arg, char *path, size_t cap)
{
    size_t alen = strlen(arg);
    if ((alen > 6 && strcmp(arg + alen - 6, ".cubin") == 0) ||
        (alen > 7 && strcmp(arg + alen - 7, ".fatbin") == 0))
        snprintf(path, cap, "%s", arg);
    else
        snprintf(path, cap, "%s/ops.cubin", arg);
}

/* ---------------- generation (tokenizer + autoregressive loop) ---------- */

static int generate(const char *prompt, const char *system, int raw,
                    int max_new)
{
    bpe *bp = bpe_load(gguf);
    if (!bp) {
        printf("no tokenizer metadata in GGUF\n");
        return 0;
    }
    static char text[65536];
    if (raw) {
        snprintf(text, sizeof(text), "%s", prompt);
    } else {
        bpe_msg msgs[2];
        int nm = 0;
        if (system) {
            msgs[nm].role = "system";
            msgs[nm].content = system;
            nm++;
        }
        msgs[nm].role = "user";
        msgs[nm].content = prompt;
        nm++;
        if (bpe_chat(bp, msgs, nm, 1, text, sizeof(text)) < 0) {
            printf("chat render overflow\n");
            return 0;
        }
    }
    static int32_t ids[65536];
    int n_ids = bpe_encode(bp, text, ids, 65536);
    if (n_ids <= 0) {
        printf("encode failed\n");
        return 0;
    }
    if (n_ids + max_new > ctx_max) {
        printf("prompt %d tokens + %d new > ctx %d\n", n_ids, max_new, ctx_max);
        return 0;
    }
    printf("prompt: %d tokens, generating up to %d (ctx %d)\n",
           n_ids, max_new, ctx_max);
    static float *logits = NULL;
    logits = malloc((size_t)cfg.n_vocab * 4);
    int pos = 0;
    for (int i = 0; i < n_ids; i++)
        step(ids[i], pos++, logits);
    printf("---\n");
    int n_gen = 0;
    for (int t = 0; t < max_new; t++) {
        int tok = argmax(logits, cfg.n_vocab);
        if (tok == 151645 || tok == 151643)   /* <|im_end|> / <|endoftext|> */
            break;
        char piece[256];
        int32_t tid = tok;
        int pl = bpe_decode(bp, &tid, 1, piece, sizeof(piece));
        if (pl > 0) {
            fwrite(piece, 1, (size_t)pl, stdout);
            fflush(stdout);
        }
        n_gen++;
        if (t + 1 < max_new)
            step(tok, pos++, logits);
    }
    printf("\n---\ngenerated %d tokens\n", n_gen);
    free(logits);
    bpe_free(bp);
    return 1;
}

int main(int argc, char **argv)
{
    const char *model = NULL;
    const char *cubin_arg = "cubin";
    const char *prompt = NULL, *system = NULL;
    int selftest = 0, ctx = 0, raw = 0, max_new = 0;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--selftest") == 0) {
            selftest = 1;
        } else if (strcmp(argv[i], "--ctx") == 0 && i + 1 < argc) {
            ctx = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--gen") == 0 && i + 1 < argc) {
            prompt = argv[++i];
            if (max_new == 0)
                max_new = 64;
        } else if (strcmp(argv[i], "--tokens") == 0 && i + 1 < argc) {
            max_new = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--system") == 0 && i + 1 < argc) {
            system = argv[++i];
        } else if (strcmp(argv[i], "--raw") == 0) {
            raw = 1;
        } else if (argv[i][0] != '-') {
            if (!model)
                model = argv[i];
            else
                cubin_arg = argv[i];
        } else {
            printf("usage: qwen_llm <model.gguf> [cubin-dir|image] [--ctx N]\n"
                   "       qwen_llm <model.gguf> [cubin] --gen \"prompt\" "
                   "[--tokens N] [--system \"...\"] [--raw] [--ctx N]\n"
                   "       qwen_llm --selftest [cubin-dir|image]\n");
            return 1;
        }
    }
    char cubin_path[256];
    resolve_cubin(cubin_arg, cubin_path, sizeof(cubin_path));

    if (selftest) {
        if (!kuda_setup(cubin_path))
            return 1;
        const char *paths[2] = { "qwen_llm_syn_q.gguf", "qwen_llm_syn_f.gguf" };
        for (int q = 1; q >= 0; q--) {
            lcg = 777;
            if (!syn_write(paths[q], q)) {
                printf("cannot write synthetic GGUF\n");
                return 1;
            }
            if (!load_model(paths[q], T_SEQ))
                return 1;
            if (!kv_alloc(1, T_SEQ))
                return 1;
            run_model_checks(q ? "synthetic quantized (Q4_K/Q6_K/F32)" :
                                 "synthetic F32", T_SEQ, 1);
            dev_free(1);
            gguf_close(gguf);
            gguf = NULL;
            remove(paths[q]);
        }
    } else {
        if (!model) {
            printf("usage: qwen_llm <model.gguf> [cubin-dir|image] [--ctx N]\n");
            return 1;
        }
        if (!kuda_setup(cubin_path))
            return 1;
        if (!load_model(model, ctx))
            return 1;
        if (!kv_alloc(0, 0))
            return 1;
        if (prompt) {
            if (!generate(prompt, system, raw, max_new))
                failures++;
        } else {
            /* 3 fixed prompt tokens, logits vs double reference; no tokenizer
             * needed.  --ctx caps the KV cache. */
            int T = 3;
            if (ctx_max < T)
                T = ctx_max;
            run_model_checks("real model decode check", T, 0);
        }
        dev_free(0);
        gguf_close(gguf);
    }
    CHECK(kuStreamDestroy(stream));
    printf("qwen_llm: %d checks, %d failures\n", checks, failures);
    return failures ? 1 : 0;
}