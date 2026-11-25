#ifndef QWEN_MODEL_H
#define QWEN_MODEL_H

#include <gguf.h>

/* Qwen3-4B-Instruct-2507 hyperparameters (HF Qwen/Qwen3-4B-Instruct-2507
 * config.json).  tie_word_embeddings=true: no output.weight tensor, the
 * lm_head shares token_embd.weight. */
#define QWEN3_4B_N_LAYERS      36
#define QWEN3_4B_N_EMBD        2560
#define QWEN3_4B_N_FF          9728
#define QWEN3_4B_N_HEAD        32
#define QWEN3_4B_N_HEAD_KV     8
#define QWEN3_4B_HEAD_DIM      128
#define QWEN3_4B_N_VOCAB       151936
#define QWEN3_4B_CTX_LEN       262144
#define QWEN3_4B_ROPE_THETA    5000000.0f
#define QWEN3_4B_RMS_EPS       1e-6f
#define QWEN3_4B_N_TENSORS     (2 + QWEN3_4B_N_LAYERS * 11) /* 398 */

typedef struct {
	const char *name;
	uint32_t n_dims;
	uint64_t dims[4];
} qwen_tensor_spec;

/* Fills out[] with the full expected tensor set; returns the count (398). */
int qwen3_4b_expected_tensors(qwen_tensor_spec *out, int max);

/* Validates ctx against the Qwen3-4B-Instruct-2507 spec: metadata, tokenizer,
 * tensor set/shapes/types, data layout, and dequantized weight sampling
 * (sample_blocks spots per tensor: first/middle/last; 0 disables).
 * Prints a report; returns the number of failed checks. */
int qwen_validate(const gguf_context *ctx, int sample_blocks);

#endif