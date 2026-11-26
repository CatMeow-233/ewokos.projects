/*
 * test_tok.c - unified tokenizer vs the golden fixtures of one model family.
 * Compiled twice (Llama-3 and Qwen3 fixture headers) by run_host_tests.sh.
 * Usage: test_tok_<family> [model.gguf]
 */
#include <tok.h>
#include <gguf.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "bpe_fixtures.h"

static int n_pass, n_fail;
#define CHECK(cond, ...) do { \
    if (cond) { n_pass++; } \
    else { n_fail++; printf("FAIL %s:%d: ", __FILE__, __LINE__); \
           printf(__VA_ARGS__); printf("\n"); } \
} while (0)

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
    if (!t)
        return 1;
    CHECK(tok_n_vocab(t) == VOCAB_EXPECT, "vocab %d", tok_n_vocab(t));
    CHECK(!tok_is_spm(t), "gpt2 family");

    static int32_t ids[8192];
    static char text[8192];

    for (size_t i = 0; i < sizeof(enc_fixtures) / sizeof(enc_fixtures[0]); i++) {
        const bpe_fixture *f = &enc_fixtures[i];
        int n = tok_encode(t, f->text, ids, 8192);
        if (n != f->n) {
            CHECK(0, "enc[%zu] count %d want %d text=%s", i, n, f->n, f->text);
            continue;
        }
        int bad = -1;
        for (int k = 0; k < n; k++)
            if (ids[k] != f->ids[k]) { bad = k; break; }
        if (bad >= 0) {
            CHECK(0, "enc[%zu] pos %d got %d want %d text=%s",
                  i, bad, ids[bad], f->ids[bad], f->text);
            continue;
        }
        n_pass++;
        int dl = tok_decode(t, ids, n, text, sizeof(text));
        CHECK(dl == (int)strlen(f->text) && strcmp(text, f->text) == 0,
              "dec[%zu] roundtrip", i);
    }

    for (size_t i = 0; i < sizeof(chat_fixtures) / sizeof(chat_fixtures[0]); i++) {
        const chat_fixture *f = &chat_fixtures[i];
        int n = tok_encode(t, f->text, ids, 8192);
        if (n != f->n) {
            CHECK(0, "chat[%zu] count %d want %d", i, n, f->n);
            continue;
        }
        int bad = -1;
        for (int k = 0; k < n; k++)
            if (ids[k] != f->ids[k]) { bad = k; break; }
        CHECK(bad < 0, "chat[%zu] pos %d got %d want %d",
              i, bad, bad >= 0 ? ids[bad] : 0, bad >= 0 ? f->ids[bad] : 0);
    }

    {
        tok_msg m0[] = { { "user", "What is 2+2?" } };
        int l = tok_chat(t, TOK_STYLE, m0, 1, 1, text, sizeof(text));
        CHECK(l > 0 && strcmp(text, chat_text_0) == 0, "chat render 0");
        tok_msg m1[] = { { "system", "You are a helpful assistant." },
                         { "user", "你好，请自我介绍。" } };
        l = tok_chat(t, TOK_STYLE, m1, 2, 1, text, sizeof(text));
        CHECK(l > 0 && strcmp(text, chat_text_1) == 0, "chat render 1");
        tok_msg m2[] = { { "user", "Hi" },
                         { "assistant", "Hello! How can I help?" },
                         { "user", "Tell me a joke." } };
        l = tok_chat(t, TOK_STYLE, m2, 3, 1, text, sizeof(text));
        CHECK(l > 0 && strcmp(text, chat_text_2) == 0, "chat render 2");
    }

    tok_free(t);
    gguf_close(g);
    printf("test_tok: %d passed, %d failed\n", n_pass, n_fail);
    return n_fail ? 1 : 0;
}