#ifndef LLM_TOK_H
#define LLM_TOK_H

#include <stdint.h>
#include <gguf.h>

typedef struct tok tok;

/* Unified tokenizer loaded from GGUF metadata.  Three families:
 *   tokenizer.ggml.model == "gpt2": byte-level BPE (Llama-3 / Qwen2 / Qwen3),
 *     pre-tokenizer digit rule from tokenizer.ggml.pre ("llama3" groups up to
 *     three digits, everything else one digit per chunk).
 *   tokenizer.ggml.model == "llama": SentencePiece-style unigram vocab
 *     (Mistral / Gemma / Phi-3 / Llama-2), tokenized with space escaping and
 *     greedy longest-match (the same naive scheme llama.cpp uses for SPM).
 *   tokenizer.ggml.model == "gemma4": raw UTF-8 ranked BPE; spaces map to
 *     U+2581 without a forced leading marker, merges span non-newline chunks,
 *     and unknown bytes use <0xXX> tokens.
 * Added tokens (control / user_defined) are matched atomically in all three. */
tok *tok_load(const gguf_context *g);
void tok_free(tok *t);

int tok_n_vocab(const tok *t);
int tok_is_spm(const tok *t);

/* BOS id honoring tokenizer.ggml.add_bos_token (-1 = do not prepend);
 * EOS id from tokenizer.ggml.eos_token_id (-1 if absent). */
int tok_bos(const tok *t);
int tok_eos(const tok *t);

/* Encode without implicit BOS.  Returns id count, -1 on overflow/error. */
int tok_encode(const tok *t, const char *text, int32_t *ids, int max);

/* Inverse decode to raw bytes (NUL-terminated).  SPM pieces map the U+2581
 * space marker back to ' '; byte-fallback tokens emit their raw byte.
 * Returns byte count, -1 on overflow. */
int tok_decode(const tok *t, const int32_t *ids, int n, char *out, int cap);

typedef struct {
	const char *role;
	const char *content;
} tok_msg;

enum tok_chat_style {
	TOK_CHAT_CHATML = 0,   /* Qwen2/3, Llama-2 instruct, TinyLlama */
	TOK_CHAT_LLAMA3,       /* Llama-3.x header format */
	TOK_CHAT_MISTRAL,      /* [INST] ... [/INST] */
	TOK_CHAT_GEMMA,        /* <start_of_turn>role ... (assistant -> model) */
	TOK_CHAT_GEMMA4,       /* <|turn>role ... <turn|> (assistant -> model) */
	TOK_CHAT_PHI3          /* <|role|> ... <|end|> */
};

/* Render a conversation with the given template; gen_prompt appends the
 * assistant generation prefix.  BOS is rendered literally so tok_encode
 * matches it atomically.  Returns length, -1 on overflow. */
int tok_chat(const tok *t, int style, const tok_msg *msgs, int n,
	     int gen_prompt, char *out, int cap);

#endif