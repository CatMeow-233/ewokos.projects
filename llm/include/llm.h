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
} llm_params;

enum {
	LLM_FINISH_LENGTH = 0,   /* hit max_tokens */
	LLM_FINISH_STOP = 1,     /* EOS token or stop string */
	LLM_FINISH_ABORT = 2     /* callback requested abort */
};

typedef struct {
	int prompt_tokens, gen_tokens;
	int decode_steps;        /* forward passes timed in decode_ms */
	double prefill_ms, decode_ms;
	int finish;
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
int llm_batch(llm_engine *e, const int *toks, int T, float *logits);
/* Double-precision reference forward (dequantizes from host-cached bytes). */
int llm_ref_forward(llm_engine *e, const int *toks, int T, double *logits);

#endif