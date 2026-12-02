/*
 * test_tok_gemma4.c - Gemma4 raw UTF-8 BPE against its real GGUF vocabulary.
 * Golden IDs follow llama.cpp's newline splitting and ranked-merge rules.
 */
#include <tok.h>
#include <gguf.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef MODEL_DEFAULT
#define MODEL_DEFAULT "/Users/tony/work/nfs-orin/gemma-4-E4B-it-Q4_K_M.gguf"
#endif

static int n_pass, n_fail;
#define CHECK(cond, ...) do { \
	if (cond) { n_pass++; } \
	else { n_fail++; printf("FAIL %s:%d: ", __FILE__, __LINE__); \
	       printf(__VA_ARGS__); printf("\n"); } \
} while (0)

static void expect_golden(tok *t, const char *text, const int32_t *want,
			  int nw, const char *label)
{
	int32_t ids[256];
	char decoded[2048];
	int n = tok_encode(t, text, ids, 256);
	if (n != nw) {
		CHECK(0, "%s: count %d want %d", label, n, nw);
		return;
	}
	int bad = -1;
	for (int i = 0; i < n; i++) {
		if (ids[i] != want[i]) {
			bad = i;
			break;
		}
	}
	if (bad >= 0) {
		CHECK(0, "%s: pos %d got %d want %d", label, bad, ids[bad], want[bad]);
		return;
	}
	n_pass++;
	int dl = tok_decode(t, ids, n, decoded, sizeof(decoded));
	CHECK(dl == (int)strlen(text) && memcmp(decoded, text, (size_t)dl) == 0,
	      "%s: decode roundtrip", label);
}

static void expect_roundtrip(tok *t, const char *text, const char *label)
{
	int32_t ids[512];
	char decoded[4096];
	int n = tok_encode(t, text, ids, 512);
	if (n < 0) {
		CHECK(0, "%s: encode failed", label);
		return;
	}
	int dl = tok_decode(t, ids, n, decoded, sizeof(decoded));
	CHECK(dl == (int)strlen(text) && memcmp(decoded, text, (size_t)dl) == 0,
	      "%s: encode/decode roundtrip", label);
}

static void expect_special(tok *t, const char *text, int32_t want)
{
	int32_t ids[8];
	char decoded[64];
	int n = tok_encode(t, text, ids, 8);
	CHECK(n == 1 && ids[0] == want, "special %s: count %d id %d want %d",
	      text, n, n > 0 ? ids[0] : -1, want);
	if (n == 1) {
		int dl = tok_decode(t, ids, 1, decoded, sizeof(decoded));
		CHECK(dl == (int)strlen(text) && strcmp(decoded, text) == 0,
		      "special %s: decode", text);
	}
}

int main(int argc, char **argv)
{
	const char *path = argc > 1 ? argv[1] : MODEL_DEFAULT;
	gguf_context *g = gguf_open(path);
	if (!g) {
		printf("cannot open %s\n", path);
		return 1;
	}
	tok *t = tok_load(g);
	CHECK(t != NULL, "tok_load");
	if (!t) {
		gguf_close(g);
		return 1;
	}
	CHECK(tok_n_vocab(t) == 262144, "vocab %d", tok_n_vocab(t));
	CHECK(!tok_is_spm(t), "gemma4 is BPE, not legacy SPM");
	CHECK(tok_bos(t) == 2, "BOS %d", tok_bos(t));
	CHECK(tok_eos(t) == 106, "EOS %d", tok_eos(t));

	static const int32_t ascii[] = { 9259, 236764, 1902, 236888 };
	static const int32_t spaces[] = { 138, 26016, 532, 138, 136697, 138 };
	static const int32_t newlines[] = { 1257, 886, 107, 1257, 1156, 108,
					    1257, 2390, 107 };
	static const int32_t chinese[] = { 144626, 236900, 12811, 237354 };
	static const int32_t utf8[] = { 160319, 236859, 120362, 2192, 155818 };
	static const int32_t combining[] = { 236744, 238288 };
	static const int32_t nl1[] = { 107 };
	static const int32_t nl2[] = { 108 };
	static const int32_t nl3[] = { 109 };
	expect_golden(t, "Hello, world!", ascii, 4, "ASCII");
	expect_golden(t, "  leading and  trailing  ", spaces, 6, "spaces");
	expect_golden(t, "line one\nline two\n\nline four\n", newlines, 9, "newlines");
	expect_golden(t, "你好，世界！", chinese, 4, "Chinese UTF-8");
	expect_golden(t, "Café naïve — 👋", utf8, 5, "accent/emoji UTF-8");
	expect_golden(t, "e\xcc\x81", combining, 2, "combining UTF-8");
	expect_golden(t, "\n", nl1, 1, "one newline direct");
	expect_golden(t, "\n\n", nl2, 1, "two newlines direct");
	expect_golden(t, "\n\n\n", nl3, 1, "three newlines direct");

	/* A non-SPM start must not acquire a phantom leading U+2581/space. */
	{
		int32_t ids[16];
		char first[64];
		int n = tok_encode(t, "Hello", ids, 16);
		int dl = n > 0 ? tok_decode(t, ids, 1, first, sizeof(first)) : -1;
		CHECK(n > 0 && dl > 0 && first[0] != ' ', "no forced leading space");
	}

	expect_special(t, "<bos>", 2);
	expect_special(t, "<|turn>", 105);
	expect_special(t, "<turn|>", 106);
	expect_special(t, "<|tool_response>", 50);

	{
		tok_msg msgs[3] = {
			{ "system", "Be concise" }, { "user", "Hello" },
			{ "assistant", "Hi" }
		};
		char chat[256];
		const char *want = "<bos><|turn>system\nBe concise<turn|>\n"
		                   "<|turn>user\nHello<turn|>\n"
		                   "<|turn>model\nHi<turn|>\n<|turn>model\n";
		int n = tok_chat(t, TOK_CHAT_GEMMA4, msgs, 3, 1, chat, sizeof(chat));
		CHECK(n == (int)strlen(want) && strcmp(chat, want) == 0,
		      "gemma4 chat template: %s", chat);
		int32_t ids[64];
		char decoded[256];
		int ni = tok_encode(t, chat, ids, 64);
		int dl = ni > 0 ? tok_decode(t, ids, ni, decoded, sizeof(decoded)) : -1;
		CHECK(ni > 0 && dl == (int)strlen(want) && strcmp(decoded, want) == 0,
		      "chat encode/decode roundtrip");
	}

	expect_roundtrip(t, "ASCII: The quick brown fox jumps over the lazy dog. 0123456789",
			 "long ASCII");
	expect_roundtrip(t, "tabs\tand\rcarriage returns", "tabs and carriage return");
	expect_roundtrip(t, "<bos><|turn>user\nHello<turn|>\n<|tool_response>",
			 "adjacent atomic specials");
	/* U+10FFFF is absent from the vocab and exercises four raw byte tokens. */
	{
		int32_t ids[8];
		const char unknown[] = "\xf4\x8f\xbf\xbf";
		int n = tok_encode(t, unknown, ids, 8);
		CHECK(n == 4, "unknown UTF-8 byte fallback count %d", n);
		if (n == 4) {
			char decoded[8];
			int dl = tok_decode(t, ids, n, decoded, sizeof(decoded));
			CHECK(dl == 4 && memcmp(decoded, unknown, 4) == 0,
			      "unknown UTF-8 byte fallback roundtrip");
		}
	}

	tok_free(t);
	gguf_close(g);
	printf("test_tok_gemma4: %d passed, %d failed\n", n_pass, n_fail);
	return n_fail ? 1 : 0;
}
