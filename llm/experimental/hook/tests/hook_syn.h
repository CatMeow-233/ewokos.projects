/*
 * hook_syn.h - EXPERIMENTAL test helper: writes small synthetic GGUF models
 * with a chosen shape and a chosen quantisation per tensor, for the hook and
 * profile tests (test_hook.c, test_profile.c).  Header-only (static
 * functions), C standard library only; no tokenizer metadata (the tests use
 * token ids).
 *
 * The families mirror the stable CLI's selftest families (bin/llm/llm.c
 * fams[]: llama with rope_freqs, mistral with a sliding window, qwen2 with
 * q/k/v bias and an untied head, qwen3 with q/k norms, gemma, gemma2 with
 * post norms and soft caps, phi3 with fused q/k/v and gate/up; the window
 * is 32 here, not 8, so a test can run past 8 positions), but the
 * bytes are this file's own: random Q4_K / Q6_K blocks with small scales
 * from a fixed LCG, so the same spec always writes the same file.
 */
#ifndef HOOK_SYN_H
#define HOOK_SYN_H

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ggml type ids (gguf.h values) */
#define HS_F32  0
#define HS_Q4_K 12
#define HS_Q6_K 14
#define HS_MAXL 16

typedef struct {
    const char *arch;
    int freqs, qk_norm, bias, fused, gemma, post, softcap, window, untied;
} hs_fam;

static const hs_fam hs_fams[] = {
    { "llama",   1, 0, 0, 0, 0, 0, 0, 0, 0 },
    { "mistral", 0, 0, 0, 0, 0, 0, 0, 32, 0 },
    { "qwen2",   0, 0, 1, 0, 0, 0, 0, 0, 1 },
    { "qwen3",   0, 1, 0, 0, 0, 0, 0, 0, 0 },
    { "gemma",   0, 0, 0, 0, 1, 0, 1, 0, 0 },
    { "gemma2",  0, 0, 0, 0, 1, 1, 2, 0, 0 },
    { "phi3",    0, 0, 0, 1, 0, 0, 0, 0, 0 },
};
#define HS_NFAM ((int)(sizeof(hs_fams) / sizeof(hs_fams[0])))

typedef struct {
    const hs_fam *fam;
    int E, L, H, KV, HD, FF, V, ctx;
    int untied;              /* -1: the family's choice */
    /* types; HS_F32 everywhere = an F32 model */
    int t_emb, t_out, t_q, t_k, t_o, t_gate, t_up;
    int t_v[HS_MAXL], t_down[HS_MAXL];
} hs_spec;

/* the CLI selftest mix of family f (E 256, 2 layers, vocab 256) */
static hs_spec hs_selftest(int f, int quantized)
{
    hs_spec s;
    memset(&s, 0, sizeof(s));
    s.fam = &hs_fams[f];
    s.E = 256; s.L = 2; s.KV = 2; s.HD = 64; s.H = 4; s.FF = 512; s.V = 256; s.ctx = 32;
    s.untied = -1;
    if (quantized) {
        s.t_emb = HS_Q6_K; s.t_out = HS_Q4_K; s.t_q = HS_Q4_K; s.t_o = HS_Q4_K;
        s.t_k = (s.fam->freqs || s.fam->window) ? HS_Q4_K : HS_Q6_K;
        s.t_gate = HS_Q4_K; s.t_up = HS_Q6_K;
        for (int l = 0; l < HS_MAXL; l++) {
            s.t_v[l] = s.fam->freqs ? HS_Q6_K : HS_Q4_K;
            s.t_down[l] = HS_Q4_K;
        }
    }
    return s;
}

/* a llama shaped like Llama-3-8B Q4_K_M at a smaller size: q/k/o/gate/up
 * Q4_K, per layer v and down Q6_K where q6[l] is set, else Q4_K; Q4_K
 * embedding, untied Q6_K head */
static hs_spec hs_llama_mix(int E, int H, int KV, int HD, int FF, int V, int L,
                            const int *q6, int ctx)
{
    hs_spec s;
    memset(&s, 0, sizeof(s));
    s.fam = &hs_fams[0];
    s.E = E; s.H = H; s.KV = KV; s.HD = HD; s.FF = FF; s.V = V; s.L = L; s.ctx = ctx;
    s.untied = 1;
    s.t_emb = HS_Q4_K; s.t_out = HS_Q6_K;
    s.t_q = s.t_k = s.t_o = s.t_gate = s.t_up = HS_Q4_K;
    for (int l = 0; l < HS_MAXL; l++) {
        s.t_v[l] = l < L && q6 && q6[l] ? HS_Q6_K : HS_Q4_K;
        s.t_down[l] = s.t_v[l];
    }
    return s;
}

static uint32_t hs_lcg;
static uint32_t hs_next(void)
{
    hs_lcg = hs_lcg * 1664525u + 1013904223u;
    return hs_lcg;
}
static float hs_frand(void)   /* [-0.5, 0.5) */
{
    return (float)(hs_next() >> 8) / 16777216.0f - 0.5f;
}

/* f32 -> f16 for small positive normal values (the block scales) */
static uint16_t hs_f2h(float f)
{
    uint32_t x;
    memcpy(&x, &f, 4);
    int e = (int)((x >> 23) & 255) - 127 + 15;
    uint32_t m = (x >> 13) & 1023;
    if (e <= 0)
        return 0;
    if (e >= 31)
        return 0x7bff;
    return (uint16_t)((e << 10) | m);
}

typedef struct {
    char name[48];
    int type, nd;
    uint64_t d0, d1;
} hs_t;

static int hs_bs(int t) { return t == HS_F32 ? 1 : 256; }
static int hs_ts(int t) { return t == HS_F32 ? 4 : t == HS_Q4_K ? 144 : 210; }

static void hs_w(FILE *f, const void *p, size_t n, int *err)
{
    if (fwrite(p, 1, n, f) != n)
        *err = 1;
}
static void hs_u32(FILE *f, uint32_t v, int *err) { hs_w(f, &v, 4, err); }
static void hs_u64(FILE *f, uint64_t v, int *err) { hs_w(f, &v, 8, err); }
static void hs_str(FILE *f, const char *s, int *err)
{
    hs_u64(f, strlen(s), err);
    hs_w(f, s, strlen(s), err);
}

static int hs_add(hs_t *t, int n, const char *name, int type, int nd, uint64_t d0, uint64_t d1)
{
    snprintf(t[n].name, sizeof(t[n].name), "%s", name);
    t[n].type = type;
    t[n].nd = nd;
    t[n].d0 = d0;
    t[n].d1 = d1;
    return n + 1;
}

/* 0 written, -1 error */
static int hs_write(const hs_spec *s, const char *path)
{
    const hs_fam *fd = s->fam;
    int untied = s->untied < 0 ? fd->untied : s->untied;
    int QD = s->H * s->HD, KD = s->KV * s->HD;
    if (s->L < 1 || s->L > HS_MAXL)
        return -1;
    hs_t *t = calloc(16 + 24 * HS_MAXL, sizeof(hs_t));
    if (!t)
        return -1;
    int n = 0;
    char nm[48];
    n = hs_add(t, n, "token_embd.weight", s->t_emb, 2, s->E, s->V);
    n = hs_add(t, n, "output_norm.weight", HS_F32, 1, s->E, 0);
    if (untied)
        n = hs_add(t, n, "output.weight", s->t_out, 2, s->E, s->V);
    if (fd->freqs)
        n = hs_add(t, n, "rope_freqs.weight", HS_F32, 1, s->HD / 2, 0);
    for (int l = 0; l < s->L; l++) {
#define HS_NM(suf) (snprintf(nm, sizeof(nm), "blk.%d.%s", l, suf), nm)
        n = hs_add(t, n, HS_NM("attn_norm.weight"), HS_F32, 1, s->E, 0);
        if (fd->fused) {
            n = hs_add(t, n, HS_NM("attn_qkv.weight"), s->t_q, 2, s->E, QD + 2 * KD);
        } else {
            n = hs_add(t, n, HS_NM("attn_q.weight"), s->t_q, 2, s->E, QD);
            n = hs_add(t, n, HS_NM("attn_k.weight"), s->t_k, 2, s->E, KD);
            n = hs_add(t, n, HS_NM("attn_v.weight"), s->t_v[l], 2, s->E, KD);
        }
        n = hs_add(t, n, HS_NM("attn_output.weight"), s->t_o, 2, QD, s->E);
        if (fd->bias) {
            n = hs_add(t, n, HS_NM("attn_q.bias"), HS_F32, 1, QD, 0);
            n = hs_add(t, n, HS_NM("attn_k.bias"), HS_F32, 1, KD, 0);
            n = hs_add(t, n, HS_NM("attn_v.bias"), HS_F32, 1, KD, 0);
        }
        if (fd->qk_norm) {
            n = hs_add(t, n, HS_NM("attn_q_norm.weight"), HS_F32, 1, s->HD, 0);
            n = hs_add(t, n, HS_NM("attn_k_norm.weight"), HS_F32, 1, s->HD, 0);
        }
        n = hs_add(t, n, HS_NM("ffn_norm.weight"), HS_F32, 1, s->E, 0);
        if (fd->fused) {
            n = hs_add(t, n, HS_NM("ffn_up.weight"), s->t_up, 2, s->E, 2 * s->FF);
        } else {
            n = hs_add(t, n, HS_NM("ffn_gate.weight"), s->t_gate, 2, s->E, s->FF);
            n = hs_add(t, n, HS_NM("ffn_up.weight"), s->t_up, 2, s->E, s->FF);
        }
        n = hs_add(t, n, HS_NM("ffn_down.weight"), s->t_down[l], 2, s->FF, s->E);
        if (fd->post) {
            n = hs_add(t, n, HS_NM("attn_post_norm.weight"), HS_F32, 1, s->E, 0);
            n = hs_add(t, n, HS_NM("ffn_post_norm.weight"), HS_F32, 1, s->E, 0);
        }
#undef HS_NM
    }
    FILE *f = fopen(path, "wb");
    if (!f) {
        free(t);
        return -1;
    }
    int err = 0, nk = 11 + (fd->window ? 1 : 0) + (fd->softcap == 2 ? 2 : 0) +
                      (fd->softcap ? 1 : 0);
    char k[96];
    hs_u32(f, 0x46554747u, &err);   /* "GGUF" */
    hs_u32(f, 3, &err);
    hs_u64(f, (uint64_t)n, &err);
    hs_u64(f, (uint64_t)nk, &err);
#define HS_KS(key, val) do { hs_str(f, key, &err); hs_u32(f, 8, &err); hs_str(f, val, &err); } while (0)
#define HS_KU(suf, val) do { snprintf(k, sizeof(k), "%s.%s", fd->arch, suf); hs_str(f, k, &err); \
        hs_u32(f, 4, &err); hs_u32(f, (uint32_t)(val), &err); } while (0)
#define HS_KF(suf, val) do { float v_ = (val); snprintf(k, sizeof(k), "%s.%s", fd->arch, suf); \
        hs_str(f, k, &err); hs_u32(f, 6, &err); hs_w(f, &v_, 4, &err); } while (0)
    HS_KS("general.architecture", fd->arch);
    HS_KS("general.name", "hook test model");
    HS_KU("block_count", s->L);
    HS_KU("context_length", s->ctx);
    HS_KU("embedding_length", s->E);
    HS_KU("feed_forward_length", s->FF);
    HS_KU("attention.head_count", s->H);
    HS_KU("attention.head_count_kv", s->KV);
    HS_KU("attention.key_length", s->HD);
    HS_KF("rope.freq_base", 10000.0f);
    HS_KF("attention.layer_norm_rms_epsilon", 1e-5f);
    if (fd->window)
        HS_KU("attention.sliding_window", fd->window);
    if (fd->softcap == 2) {
        HS_KF("attention.query_pre_attn_scalar", 128.0f);
        HS_KF("attn_logit_softcapping", 50.0f);
    }
    if (fd->softcap)
        HS_KF("final_logit_softcapping", 30.0f);
#undef HS_KS
#undef HS_KU
#undef HS_KF
    uint64_t off = 0;
    for (int i = 0; i < n; i++) {
        uint64_t ne = t[i].d0 * (t[i].nd > 1 ? t[i].d1 : 1);
        uint64_t nb = ne / hs_bs(t[i].type) * hs_ts(t[i].type);
        hs_str(f, t[i].name, &err);
        hs_u32(f, (uint32_t)t[i].nd, &err);
        hs_u64(f, t[i].d0, &err);
        if (t[i].nd > 1)
            hs_u64(f, t[i].d1, &err);
        hs_u32(f, (uint32_t)t[i].type, &err);
        hs_u64(f, off, &err);
        off += (nb + 31) & ~(uint64_t)31;
    }
    static const uint8_t zero[32];
    long pos = ftell(f);
    hs_w(f, zero, (size_t)((32 - pos % 32) % 32), &err);
    hs_lcg = 4242;
    for (int i = 0; i < n && !err; i++) {
        uint64_t ne = t[i].d0 * (t[i].nd > 1 ? t[i].d1 : 1);
        int ty = t[i].type;
        uint64_t nb = ne / hs_bs(ty) * hs_ts(ty);
        uint8_t *buf = calloc(1, (size_t)nb + 32);
        if (!buf) {
            err = 1;
            break;
        }
        if (ty == HS_F32) {
            float *fp = (float *)buf;
            int is_norm = strstr(t[i].name, "_norm.weight") != NULL;
            int is_freqs = strstr(t[i].name, "rope_freqs") != NULL;
            int is_bias = strstr(t[i].name, ".bias") != NULL;
            for (uint64_t j = 0; j < ne; j++)
                fp[j] = is_freqs ? 1.0f + (float)(j % 8) * 0.5f :
                        is_norm ? (fd->gemma ? 0.0f : 1.0f) + hs_frand() * 0.2f :
                        is_bias ? hs_frand() * 0.05f : hs_frand() * 0.1f;
        } else {
            for (uint64_t b = 0; b < ne / 256; b++) {
                uint8_t *blk = buf + b * hs_ts(ty);
                uint16_t d;
                if (ty == HS_Q4_K) {
                    uint16_t dm = hs_f2h(0.001f + (hs_frand() + 0.5f) * 0.003f);
                    d = hs_f2h(0.002f + (hs_frand() + 0.5f) * 0.006f);
                    memcpy(blk, &d, 2);
                    memcpy(blk + 2, &dm, 2);
                    for (int j = 4; j < 144; j++)
                        blk[j] = (uint8_t)(hs_next() >> 24);
                } else {
                    for (int j = 0; j < 192; j++)
                        blk[j] = (uint8_t)(hs_next() >> 24);
                    for (int j = 0; j < 16; j++)
                        blk[192 + j] = (uint8_t)(int8_t)((int)((hs_next() >> 24) % 15) - 7);
                    d = hs_f2h(0.001f + (hs_frand() + 0.5f) * 0.004f);
                    memcpy(blk + 208, &d, 2);
                }
            }
        }
        hs_w(f, buf, (size_t)nb, &err);
        hs_w(f, zero, (size_t)(((nb + 31) & ~(uint64_t)31) - nb), &err);
        free(buf);
    }
    if (fclose(f) != 0)
        err = 1;
    free(t);
    return err ? -1 : 0;
}

#endif /* HOOK_SYN_H */
