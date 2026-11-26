/*
 * test_tok_spm.c - SPM (SentencePiece-style) path of the unified tokenizer
 * against a synthetic vocab with hand-computed expectations, plus the
 * Mistral / Gemma / Phi-3 chat renderers.  No external model needed.
 */
#include <tok.h>
#include <gguf.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int n_pass, n_fail;
#define CHECK(cond, ...) do { \
    if (cond) { n_pass++; } \
    else { n_fail++; printf("FAIL %s:%d: ", __FILE__, __LINE__); \
           printf(__VA_ARGS__); printf("\n"); } \
} while (0)

#define MARK "\xe2\x96\x81"

static const char *spm_tokens[] = {
	"<unk>", "<s>", "</s>", MARK, MARK "hello", MARK "world", MARK "hi",
	"h", "e", "l", "o", "i", MARK "the", "<0x09>", "<0x0A>",
	MARK "a", MARK "b", MARK "c",
	"[INST]", "[/INST]", "<bos>", "<start_of_turn>", "<end_of_turn>"
};
static const int32_t spm_types[] = {
	2, 3, 3, 1, 1, 1, 1,
	1, 1, 1, 1, 1, 1, 6, 6,
	1, 1, 1,
	4, 4, 3, 4, 4
};
#define N_SPM_TOK (int)(sizeof(spm_tokens) / sizeof(spm_tokens[0]))

static void wr_u32(FILE *f, uint32_t v) { fwrite(&v, 4, 1, f); }
static void wr_u64(FILE *f, uint64_t v) { fwrite(&v, 8, 1, f); }
static void wr_str(FILE *f, const char *s)
{
	uint64_t len = strlen(s);
	wr_u64(f, len);
	fwrite(s, 1, (size_t)len, f);
}
static void kv_str(FILE *f, const char *k, const char *v)
{
	wr_str(f, k); wr_u32(f, GGUF_TYPE_STRING); wr_str(f, v);
}
static void kv_u32(FILE *f, const char *k, uint32_t v)
{
	wr_str(f, k); wr_u32(f, GGUF_TYPE_UINT32); wr_u32(f, v);
}
static void kv_bool(FILE *f, const char *k, int v)
{
	wr_str(f, k); wr_u32(f, GGUF_TYPE_BOOL); fputc(v ? 1 : 0, f);
}

static int write_spm_gguf(const char *path)
{
	FILE *f = fopen(path, "wb");
	if (!f)
		return 0;
	wr_u32(f, GGUF_MAGIC);
	wr_u32(f, 3);
	wr_u64(f, 0);    /* no tensors */
	wr_u64(f, 8);    /* kv count */
	kv_str(f, "general.architecture", "mistral");
	kv_str(f, "tokenizer.ggml.model", "llama");
	wr_str(f, "tokenizer.ggml.tokens");
	wr_u32(f, GGUF_TYPE_ARRAY);
	wr_u32(f, GGUF_TYPE_STRING);
	wr_u64(f, (uint64_t)N_SPM_TOK);
	for (int i = 0; i < N_SPM_TOK; i++)
		wr_str(f, spm_tokens[i]);
	wr_str(f, "tokenizer.ggml.token_type");
	wr_u32(f, GGUF_TYPE_ARRAY);
	wr_u32(f, GGUF_TYPE_INT32);
	wr_u64(f, (uint64_t)N_SPM_TOK);
	fwrite(spm_types, 4, (size_t)N_SPM_TOK, f);
	wr_str(f, "tokenizer.ggml.scores");
	wr_u32(f, GGUF_TYPE_ARRAY);
	wr_u32(f, GGUF_TYPE_FLOAT32);
	wr_u64(f, (uint64_t)N_SPM_TOK);
	for (int i = 0; i < N_SPM_TOK; i++) {
		float s = -1.0f * (float)i;
		fwrite(&s, 4, 1, f);
	}
	kv_u32(f, "tokenizer.ggml.bos_token_id", 1);
	kv_u32(f, "tokenizer.ggml.eos_token_id", 2);
	kv_bool(f, "tokenizer.ggml.add_bos_token", 1);
	long pos = ftell(f);
	while (pos % 32) { fputc(0, f); pos++; }
	fclose(f);
	return 1;
}

static void expect_ids(tok *t, const char *text, const int32_t *want, int n,
		       const char *label)
{
	int32_t ids[256];
	int got = tok_encode(t, text, ids, 256);
	if (got != n) {
		CHECK(0, "%s: count %d want %d", label, got, n);
		return;
	}
	for (int i = 0; i < n; i++)
		if (ids[i] != want[i]) {
			CHECK(0, "%s: pos %d got %d want %d", label, i, ids[i], want[i]);
			return;
		}
	n_pass++;
}

int main(void)
{
	const char *path = "test_tok_spm.gguf";
	if (!write_spm_gguf(path)) {
		printf("cannot write synthetic GGUF\n");
		return 1;
	}
	gguf_context *g = gguf_open(path);
	CHECK(g != NULL, "gguf_open");
	if (!g)
		return 1;
	tok *t = tok_load(g);
	CHECK(t != NULL, "tok_load");
	if (!t)
		return 1;
	CHECK(tok_is_spm(t), "spm family");
	CHECK(tok_n_vocab(t) == N_SPM_TOK, "vocab");
	CHECK(tok_bos(t) == 1, "bos");
	CHECK(tok_eos(t) == 2, "eos");

	{
		const int32_t e0[] = { 4, 5 };
		expect_ids(t, "hello world", e0, 2, "enc hello world");
		const int32_t e1[] = { 6 };
		expect_ids(t, "hi", e1, 1, "enc hi");
		const int32_t e2[] = { 12 };
		expect_ids(t, "the", e2, 1, "enc the");
		const int32_t e3[] = { 3, 7 };
		expect_ids(t, "h", e3, 2, "enc h (marker + piece)");
		const int32_t e4[] = { 15, 13, 16 };
		expect_ids(t, "a\t b", e4, 3, "enc byte fallback");
		const int32_t e4b[] = { 15, 13, 0 };
		expect_ids(t, "a\tb", e4b, 3, "enc unk fallback");
		const int32_t e5[] = { 1, 4, 2 };
		expect_ids(t, "<s>hello</s>", e5, 3, "enc specials atomic");
		const int32_t e6[] = { 1, 18, 4, 19 };
		expect_ids(t, "<s>[INST]hello[/INST]", e6, 4, "enc inst");
	}
	{
		char out[256];
		const int32_t d0[] = { 4, 5 };
		int l = tok_decode(t, d0, 2, out, sizeof(out));
		CHECK(l == 12 && strcmp(out, " hello world") == 0, "dec pieces");
		const int32_t d1[] = { 15, 13, 16 };
		l = tok_decode(t, d1, 3, out, sizeof(out));
		CHECK(l == 5 && strcmp(out, " a\t b") == 0, "dec byte token");
		const int32_t d2[] = { 1, 4, 2 };
		l = tok_decode(t, d2, 3, out, sizeof(out));
		CHECK(l > 0 && strcmp(out, "<s> hello</s>") == 0, "dec specials");
	}
	{
		char text[1024];
		tok_msg m0[] = { { "user", "What is 2+2?" } };
		int l = tok_chat(t, TOK_CHAT_MISTRAL, m0, 1, 1, text, sizeof(text));
		CHECK(l > 0 && strcmp(text, "<s>[INST] What is 2+2? [/INST]") == 0,
		      "mistral render 0");
		tok_msg m1[] = { { "system", "Be brief." },
		                 { "user", "Hi" },
		                 { "assistant", "Hello!" },
		                 { "user", "More?" } };
		l = tok_chat(t, TOK_CHAT_MISTRAL, m1, 4, 1, text, sizeof(text));
		CHECK(l > 0 && strcmp(text,
		      "<s>[INST] Be brief.\n\nHi [/INST]Hello!</s>[INST] More? [/INST]") == 0,
		      "mistral render 1");
		tok_msg m2[] = { { "user", "Hi" },
		                 { "assistant", "Hello!" } };
		l = tok_chat(t, TOK_CHAT_GEMMA, m2, 2, 1, text, sizeof(text));
		CHECK(l > 0 && strcmp(text,
		      "<bos><start_of_turn>user\nHi<end_of_turn>\n"
		      "<start_of_turn>model\nHello!<end_of_turn>\n"
		      "<start_of_turn>model\n") == 0, "gemma render");
		tok_msg m3[] = { { "system", "S" }, { "user", "U" } };
		l = tok_chat(t, TOK_CHAT_PHI3, m3, 2, 1, text, sizeof(text));
		CHECK(l > 0 && strcmp(text,
		      "<|system|>\nS<|end|>\n<|user|>\nU<|end|>\n<|assistant|>\n") == 0,
		      "phi3 render");
		/* rendered templates must encode with specials atomic */
		tok_msg m4[] = { { "user", "hello" } };
		l = tok_chat(t, TOK_CHAT_MISTRAL, m4, 1, 1, text, sizeof(text));
		int32_t ids[256];
		int n = tok_encode(t, text, ids, 256);
		const int32_t want[] = { 1, 18, 4, 3, 19 };
		CHECK(n == 5 && memcmp(ids, want, sizeof(want)) == 0,
		      "mistral template encode");
	}

	tok_free(t);
	gguf_close(g);
	remove(path);
	printf("test_tok_spm: %d passed, %d failed\n", n_pass, n_fail);
	return n_fail ? 1 : 0;
}