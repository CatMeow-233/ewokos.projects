/* Print one JSON token ID array per input using the real GGUF tokenizer. */
#include <tok.h>
#include <gguf.h>
#include <stdio.h>

int main(int argc, char **argv)
{
	if (argc < 3) {
		fprintf(stderr, "usage: %s tokenizer.gguf text [text ...]\n", argv[0]);
		return 1;
	}
	gguf_context *g = gguf_open(argv[1]);
	if (!g) {
		fprintf(stderr, "cannot open %s\n", argv[1]);
		return 1;
	}
	tok *t = tok_load(g);
	gguf_close(g);
	if (!t) {
		fprintf(stderr, "cannot load tokenizer from %s\n", argv[1]);
		return 1;
	}
	for (int i = 2; i < argc; i++) {
		int32_t ids[1024];
		int n = tok_encode(t, argv[i], ids, sizeof(ids) / sizeof(ids[0]));
		if (n < 0) {
			fprintf(stderr, "encoding failed for input %d\n", i - 1);
			tok_free(t);
			return 1;
		}
		putchar('[');
		for (int j = 0; j < n; j++)
			printf("%s%d", j ? "," : "", ids[j]);
		puts("]");
	}
	tok_free(t);
	return 0;
}
