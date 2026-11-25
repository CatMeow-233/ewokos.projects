#ifndef QWEN_BPE_H
#define QWEN_BPE_H

#include <stdint.h>
#include <gguf.h>

typedef struct bpe bpe;

/* Loads vocab/merges/token_type from GGUF tokenizer metadata. */
bpe *bpe_load(const gguf_context *g);
void bpe_free(bpe *b);

int bpe_n_vocab(const bpe *b);

/* Byte-level BPE encode with Qwen3 pre-tokenizer; added tokens (control /
 * user_defined) are matched atomically.  Returns id count, -1 on overflow. */
int bpe_encode(const bpe *b, const char *text, int32_t *ids, int max);

/* Inverse byte-level decode; added tokens are emitted literally.
 * Returns byte count written (NUL-terminated), -1 on overflow. */
int bpe_decode(const bpe *b, const int32_t *ids, int n, char *out, int cap);

typedef struct {
	const char *role;
	const char *content;
} bpe_msg;

/* ChatML rendering (Qwen3-Instruct-2507 default template, no tools):
 * <|im_start|>role\ncontent<|im_end|>\n per message, then
 * <|im_start|>assistant\n when gen_prompt.  Returns length, -1 on overflow. */
int bpe_chat(const bpe *b, const bpe_msg *msgs, int n, int gen_prompt,
	     char *out, int cap);

#endif