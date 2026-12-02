#ifndef LLM_H
#define LLM_H

#include <stdint.h>
#include <gguf.h>
#include <tok.h>

/* Generic GGUF dense-transformer inference engine on the libkuda driver API.
 * All dimensions come from GGUF metadata; an architecture table dispatches
 * the graph variants (rope layout, QK-norm, QKV bias, fused projections,
 * Gemma norm/embedding conventions, softcapping, chat template, end tokens).
 * Supported architectures: llama, mistral, qwen2, qwen3, gemma, gemma2, phi3.
 * Quantized weights stay in ggml Q4_K/Q6_K blocks on device (on-the-fly
 * dequantizing GEMV); F32 tensors use the plain GEMV. */

typedef struct llm_engine llm_engine;

typedef struct {
	int n_layers, n_embd, n_ff, n_head, n_head_kv, head_dim, n_vocab;
	int ctx_len;
	float rope_theta, rms_eps;
} llm_cfg;

/* ctx <= 0: default KV cap 2048 (clamped to the model context length and
 * sliding window when present).  NULL on any error (message on stdout). */
llm_engine *llm_load(const char *gguf_path, const char *cubin_path, int ctx);
void llm_free(llm_engine *e);

const llm_cfg *llm_config(const llm_engine *e);
const char *llm_arch(const llm_engine *e);
const char *llm_name(const llm_engine *e);
int llm_ctx(const llm_engine *e);
int llm_chat_style(const llm_engine *e);
tok *llm_tokenizer(llm_engine *e);   /* lazy load, NULL if no metadata */
void llm_set_prof(int on);
void llm_set_ignore_eos(int on);   /* benchmarking: run to max_tokens */

typedef struct {
	float temperature;   /* <= 0: greedy argmax */
	float top_p;         /* <= 0 or >= 1: disabled */
	int top_k;           /* <= 0: disabled */
	uint64_t seed;       /* 0: fixed default seed */
	int max_tokens;
	const char *const *stop;   /* stop strings (NULL when n_stop == 0) */
	int n_stop;
    /* ids-only sink: skips the tokenizer, collects generated ids */
    int *out_ids; int *n_out_ids; int out_ids_cap;
    /* speculative greedy decode: draft() writes up to max_toks tokens that
     * follow hist[n-1] (prompt + output so far) and returns how many (0 for
     * none).  They are verified in the same weight read as the token before
     * them, so the output never depends on the draft - only the speed does. */
    int (*draft)(void *user, const int *hist, int n, int *toks, int max_toks);
    void *draft_user;
} llm_params;

enum {
	LLM_FINISH_LENGTH = 0,   /* hit max_tokens */
	LLM_FINISH_STOP = 1,     /* EOS token or stop string */
	LLM_FINISH_ABORT = 2     /* callback requested abort */
};

/* Ready-made draft source: prompt lookup.  draft_user is a zeroed
 * llm_lookup, kept for one generation. */
#define LLM_LOOKUP_MAX 8
typedef struct {
	int min_len;         /* shortest suffix match that may propose */
	int at, tok;         /* last proposal: history index and token */
	int tries, hits;     /* record of the proposals since the last review */
} llm_lookup;
int llm_draft_lookup(void *user, const int *hist, int n, int *toks, int max_toks);

typedef struct {
	int prompt_tokens, gen_tokens;
	int decode_steps;        /* forward passes timed in decode_ms */
	double prefill_ms, decode_ms;
	int finish;
	int spec_drafts, spec_accepted;   /* two-token steps tried / kept */
} llm_stats;

/* Called for every generated token with its decoded piece (possibly empty
 * for byte-continuation tokens) and id.  Return nonzero to abort. */
typedef int (*llm_token_cb)(const char *piece, int32_t id, void *user);

/* Multi-turn chat: render with the model template, prefill, sample.
 * Returns 0 on success, -1 on error. */
int llm_chat(llm_engine *e, const tok_msg *msgs, int n,
	     const llm_params *p, llm_token_cb cb, void *user, llm_stats *st);

/* Raw completion: encode the prompt as-is; prepend BOS when add_bos and the
 * tokenizer policy allows it. */
int llm_complete(llm_engine *e, const char *prompt, int add_bos,
		 const llm_params *p, llm_token_cb cb, void *user, llm_stats *st);

/* Low-level hooks for verification: one decode step / batch recompute,
 * logits written to a caller buffer of n_vocab floats. */
int llm_step(llm_engine *e, int tok, int pos, float *logits);
/* two tokens in one weight read; logits2 holds two n_vocab rows */
int llm_pair(llm_engine *e, int tokA, int tokB, int pos0, float *logits2);
/* three tokens in one weight read; logits3 holds three n_vocab rows */
int llm_triple(llm_engine *e, int tokA, int tokB, int tokC, int pos0,
               float *logits3);

/* Token-id driven generation: the decode loop of llm_complete without the
 * tokenizer.  The generated ids come back through p->out_ids. */
int llm_generate_ids(llm_engine *e, const int *ids, int n_ids,
                     const llm_params *p, llm_stats *st);

int llm_batch(llm_engine *e, const int *toks, int T, float *logits);
/* Double-precision reference forward (dequantizes from host-cached bytes). */
int llm_ref_forward(llm_engine *e, const int *toks, int T, double *logits);

#endif