/*
 * tok.c - unified GGUF tokenizer for the generic llm engine.
 *
 * gpt2 family (byte-level BPE): Llama-3 / Qwen2 / Qwen3 / Qwen3.5.
 * The pre-tokenizer scans tokenizer.json regex alternatives leftmost first:
 *   (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}|
 *   ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
 * tokenizer.ggml.pre == "llama3" groups digits in runs of up to three;
 * qwen2/gpt-2 style pre-tokenizers emit one digit per chunk.
 * "qwen35" also includes \p{M} in letter runs and excludes it from punctuation.
 *
 * llama family (SentencePiece unigram vocab): Mistral / Gemma / Phi-3 /
 * Llama-2.  Spaces are escaped to U+2581 and a leading marker is prepended;
 * segmentation is greedy longest-match over normal pieces with byte-token
 * fallback (<0xXX>), the same naive SPM scheme llama.cpp implements.
 *
 * gemma4 family (raw UTF-8 BPE): spaces are escaped to U+2581 without a
 * forced leading marker.  Ranked merges run over whole non-newline chunks;
 * newline runs use a direct token when available.  Unmatched UTF-8 bytes use
 * <0xXX> tokens rather than GPT-2's byte-to-Unicode encoding.
 *
 * \p{L}/\p{M}/\p{N} use generated Unicode category ranges.
 */
#include <tok.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>
#include <stdio.h>
#include <time.h>
#include "unicode_tables.h"

/* ---------------- hash tables (open addressing) ---------------- */

typedef struct {
	char **keys;
	uint32_t *vals;
	uint32_t cap;   /* power of two */
	uint32_t mask;
} strtab;

static double tok_ms(void)
{
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static uint32_t str_hash(const char *s)
{
	uint32_t h = 2166136261u;
	for (; *s; s++) {
		h ^= (uint8_t)*s;
		h *= 16777619u;
	}
	return h;
}

static int strtab_init(strtab *t, uint32_t cap)
{
	t->cap = cap;
	t->mask = cap - 1;
	t->keys = calloc(cap, sizeof(char *));
	t->vals = calloc(cap, sizeof(uint32_t));
	return t->keys && t->vals;
}

static void strtab_free(strtab *t)
{
	free(t->keys);
	free(t->vals);
}

/* returns slot; *found set if key present */
static uint32_t strtab_slot(const strtab *t, const char *key, int *found)
{
	uint32_t i = str_hash(key) & t->mask;
	while (t->keys[i]) {
		if (strcmp(t->keys[i], key) == 0) {
			*found = 1;
			return i;
		}
		i = (i + 1) & t->mask;
	}
	*found = 0;
	return i;
}

typedef struct {
	uint64_t *keys;   /* (a<<32)|b symbol ids */
	uint32_t *vals;   /* merge rank */
	uint32_t mask;
} pairtab;

static int pairtab_init(pairtab *t, uint32_t cap)
{
	t->mask = cap - 1;
	t->keys = calloc(cap, sizeof(uint64_t));
	t->vals = calloc(cap, sizeof(uint32_t));
	return t->keys && t->vals;
}

static void pairtab_free(pairtab *t)
{
	free(t->keys);
	free(t->vals);
}

static void pairtab_put(pairtab *t, uint64_t key, uint32_t val)
{
	key++;   /* 0 is the empty sentinel; (sym0,sym0) is a valid pair */
	uint32_t i = (uint32_t)(key * 0x9E3779B97F4A7C15ULL >> 32) & t->mask;
	while (t->keys[i]) {
		if (t->keys[i] == key) {
			t->vals[i] = val;
			return;
		}
		i = (i + 1) & t->mask;
	}
	t->keys[i] = key;
	t->vals[i] = val;
}

static int pairtab_get(const pairtab *t, uint64_t key, uint32_t *val)
{
	key++;
	uint32_t i = (uint32_t)(key * 0x9E3779B97F4A7C15ULL >> 32) & t->mask;
	while (t->keys[i]) {
		if (t->keys[i] == key) {
			*val = t->vals[i];
			return 1;
		}
		i = (i + 1) & t->mask;
	}
	return 0;
}

/* ---------------- tokenizer state ---------------- */

enum pretoken_mode {
	PRE_DEFAULT,       /* qwen2-style */
	PRE_LLAMA3,
	PRE_QWEN35,
};

struct tok {
	char **tokens;      /* id -> string (borrowed from gguf when owns_tokens=0) */
	int owns_tokens;
	uint8_t *ttype;     /* ggml token type */
	int n_vocab;
	strtab vocab;       /* string -> id */
	int is_spm;
	int is_gemma4;
	/* gpt2/gemma4 BPE */
	strtab symbols;     /* interned BPE symbols */
	char **symstr;
	uint32_t n_sym, cap_sym;
	char **symblk;
	uint32_t n_symblk, cap_symblk;
	size_t symblk_used, symblk_cap;
	pairtab merges;
	enum pretoken_mode pre;
	/* SPM */
	int spm_maxlen;     /* longest normal piece, bytes */
	int32_t byte_ids[256];
	int32_t unk_id;
	/* shared */
	int32_t *specials;  /* ids of control/user_defined tokens */
	int n_specials;
	int32_t bos_id, eos_id;
	int add_bos;
};

static uint32_t sym_intern(tok *b, const char *s)
{
	int found;
	uint32_t slot = strtab_slot(&b->symbols, s, &found);
	if (found)
		return b->symbols.vals[slot];
	if (b->n_sym == b->cap_sym) {
		uint32_t nc = b->cap_sym ? b->cap_sym * 2 : 4096;
		char **ns = realloc(b->symstr, nc * sizeof(char *));
		if (!ns)
			return UINT32_MAX;
		b->symstr = ns;
		b->cap_sym = nc;
		/* rehash */
		strtab_free(&b->symbols);
		uint32_t sc = 4096;
		while (sc < nc * 2)
			sc *= 2;
		strtab_init(&b->symbols, sc);
		for (uint32_t i = 0; i < b->n_sym; i++) {
			int f;
			uint32_t sl = strtab_slot(&b->symbols, b->symstr[i], &f);
			b->symbols.keys[sl] = b->symstr[i];
			b->symbols.vals[sl] = i;
		}
		slot = strtab_slot(&b->symbols, s, &found);
	}
	uint32_t id = b->n_sym++;
	size_t sl = strlen(s) + 1;
	if (b->n_symblk == 0 || b->symblk_used + sl > b->symblk_cap) {
		size_t bc = 256 * 1024;
		if (sl > bc)
			bc = sl;
		char *blk = malloc(bc);
		if (!blk)
			return UINT32_MAX;
		if (b->n_symblk == b->cap_symblk) {
			uint32_t nc = b->cap_symblk ? b->cap_symblk * 2 : 8;
			char **nb = realloc(b->symblk, nc * sizeof(char *));
			if (!nb) {
				free(blk);
				return UINT32_MAX;
			}
			b->symblk = nb;
			b->cap_symblk = nc;
		}
		b->symblk[b->n_symblk++] = blk;
		b->symblk_cap = bc;
		b->symblk_used = 0;
	}
	char *dst = b->symblk[b->n_symblk - 1] + b->symblk_used;
	memcpy(dst, s, sl);
	b->symblk_used += sl;
	b->symstr[id] = dst;
	b->symbols.keys[slot] = dst;
	b->symbols.vals[slot] = id;
	return id;
}

/* ---------------- gpt2 byte <-> unicode map ---------------- */

static uint32_t byte_cp[256];   /* byte -> codepoint */
static int cp_byte[512];        /* codepoint -> byte, -1 unmapped */

static void byte_map_init(void)
{
	static int done;
	if (done)
		return;
	done = 1;
	int bs[256], n = 0;
	for (int c = '!'; c <= '~'; c++)
		bs[n++] = c;
	for (int c = 0xA1; c <= 0xAC; c++)
		bs[n++] = c;
	for (int c = 0xAE; c <= 0xFF; c++)
		bs[n++] = c;
	int used[256] = { 0 };
	for (int i = 0; i < n; i++)
		used[bs[i]] = 1;
	for (int i = 0; i < 512; i++)
		cp_byte[i] = -1;
	for (int i = 0; i < n; i++) {
		byte_cp[bs[i]] = (uint32_t)bs[i];
		cp_byte[bs[i]] = bs[i];
	}
	int extra = 0;
	for (int c = 0; c < 256; c++) {
		if (!used[c]) {
			byte_cp[c] = (uint32_t)(256 + extra);
			cp_byte[256 + extra] = c;
			extra++;
		}
	}
}

static int utf8_put(char *out, uint32_t cp)
{
	if (cp < 0x80) {
		out[0] = (char)cp;
		return 1;
	}
	if (cp < 0x800) {
		out[0] = (char)(0xC0 | (cp >> 6));
		out[1] = (char)(0x80 | (cp & 63));
		return 2;
	}
	out[0] = (char)(0xE0 | (cp >> 12));
	out[1] = (char)(0x80 | ((cp >> 6) & 63));
	out[2] = (char)(0x80 | (cp & 63));
	return 3;
}

/* decode one codepoint; advances *pi; returns cp */
static uint32_t utf8_get(const char *s, int len, int *pi)
{
	int i = *pi;
	uint8_t c = (uint8_t)s[i];
	uint32_t cp;
	int n;
	if (c < 0x80) {
		*pi = i + 1;
		return c;
	} else if ((c & 0xE0) == 0xC0) {
		cp = c & 31;
		n = 2;
	} else if ((c & 0xF0) == 0xE0) {
		cp = c & 15;
		n = 3;
	} else {
		cp = c & 7;
		n = 4;
	}
	for (int k = 1; k < n && i + k < len; k++)
		cp = (cp << 6) | ((uint8_t)s[i + k] & 63);
	*pi = i + n;
	return cp;
}

/* ---------------- unicode classes ---------------- */

static int in_ranges(uint32_t cp, const uint32_t r[][2], int n)
{
	int lo = 0, hi = n - 1;
	while (lo <= hi) {
		int mid = (lo + hi) / 2;
		if (cp < r[mid][0])
			hi = mid - 1;
		else if (cp > r[mid][1])
			lo = mid + 1;
		else
			return 1;
	}
	return 0;
}

static int is_word_char(uint32_t cp, enum pretoken_mode pre)
{
	return in_ranges(cp, uni_letter_ranges,
			 (int)(sizeof(uni_letter_ranges) / sizeof(uni_letter_ranges[0]))) ||
	       (pre == PRE_QWEN35 &&
		in_ranges(cp, uni_qwen35_word_extra,
			  (int)(sizeof(uni_qwen35_word_extra) / sizeof(uni_qwen35_word_extra[0]))));
}

static int is_number(uint32_t cp, enum pretoken_mode pre)
{
	return in_ranges(cp, uni_number_ranges,
			 (int)(sizeof(uni_number_ranges) / sizeof(uni_number_ranges[0]))) ||
	       (pre == PRE_QWEN35 &&
		in_ranges(cp, uni_qwen35_number_extra,
			  (int)(sizeof(uni_qwen35_number_extra) / sizeof(uni_qwen35_number_extra[0]))));
}

static int is_space(uint32_t cp)
{
	/* Rust regex \s (Unicode White_Space) */
	if (cp == ' ' || (cp >= 0x09 && cp <= 0x0D))
		return 1;
	return cp == 0x85 || cp == 0xA0 || cp == 0x1680 ||
	       (cp >= 0x2000 && cp <= 0x200A) ||
	       cp == 0x2028 || cp == 0x2029 || cp == 0x202F ||
	       cp == 0x205F || cp == 0x3000;
}

/* ---------------- load ---------------- */

static int kv_u64(const gguf_context *g, const char *key, uint64_t *out)
{
	return gguf_u64(g, key, out);
}

tok *tok_load(const gguf_context *g)
{
	byte_map_init();
	const gguf_kv *kt = gguf_kv_find(g, "tokenizer.ggml.tokens");
	const gguf_kv *ky = gguf_kv_find(g, "tokenizer.ggml.token_type");
	if (!kt || kt->type != GGUF_TYPE_ARRAY ||
	    kt->v.arr.elem_type != GGUF_TYPE_STRING)
		return NULL;
	const char *model = gguf_str(g, "tokenizer.ggml.model");
	int is_gemma4 = model && strcmp(model, "gemma4") == 0;
	int is_spm = model && !is_gemma4 && strcmp(model, "gpt2") != 0;
	const gguf_kv *km = gguf_kv_find(g, "tokenizer.ggml.merges");
	if (!is_spm && (!km || km->type != GGUF_TYPE_ARRAY ||
			km->v.arr.elem_type != GGUF_TYPE_STRING))
		return NULL;
	tok *b = calloc(1, sizeof(tok));
	if (!b)
		return NULL;
	b->is_spm = is_spm;
	b->is_gemma4 = is_gemma4;
	b->unk_id = -1;
	b->bos_id = b->eos_id = -1;
	b->add_bos = 1;
	for (int i = 0; i < 256; i++)
		b->byte_ids[i] = -1;
	b->n_vocab = (int)kt->v.arr.count;
	char **toks = (char **)kt->v.arr.data;
	double tt0 = tok_ms(), tt1 = 0, tt2 = 0;
	b->tokens = toks;
	b->owns_tokens = 0;
	b->ttype = calloc((size_t)b->n_vocab, 1);
	for (int i = 0; i < b->n_vocab; i++)
		b->ttype[i] = 1;
	if (ky && ky->type == GGUF_TYPE_ARRAY && ky->v.arr.count == (uint64_t)b->n_vocab) {
		const int32_t *ty = (const int32_t *)ky->v.arr.data;
		for (int i = 0; i < b->n_vocab; i++)
			b->ttype[i] = (uint8_t)ty[i];
	}
	uint32_t vcap = 4096;
	while (vcap < (uint32_t)b->n_vocab * 2)
		vcap *= 2;
	strtab_init(&b->vocab, vcap);
	for (int i = 0; i < b->n_vocab; i++) {
		int found;
		uint32_t slot = strtab_slot(&b->vocab, b->tokens[i], &found);
		if (!found) {
			b->vocab.keys[slot] = b->tokens[i];
			b->vocab.vals[slot] = (uint32_t)i;
		}
	}
	tt1 = tok_ms();
	if (!is_spm) {
		if (!is_gemma4) {
			const char *pre = gguf_str(g, "tokenizer.ggml.pre");
			if (pre) {
				if (strcmp(pre, "qwen35") == 0)
					b->pre = PRE_QWEN35;
				else if (strcmp(pre, "llama3") == 0 || strcmp(pre, "llama-bpe") == 0)
					b->pre = PRE_LLAMA3;
			} else {
				const char *arch = gguf_str(g, "general.architecture");
				if (arch && strcmp(arch, "llama") == 0)
					b->pre = PRE_LLAMA3;
			}
		}
		uint32_t mcap = 4096;
		while (mcap < km->v.arr.count * 2)
			mcap *= 2;
		pairtab_init(&b->merges, mcap);
		uint32_t expect_sym = (uint32_t)b->n_vocab;
		if (expect_sym < 4096)
			expect_sym = 4096;
		b->symstr = malloc((size_t)expect_sym * sizeof(char *));
		if (!b->symstr) {
			tok_free(b);
			return NULL;
		}
		b->cap_sym = expect_sym;
		uint32_t sc = 4096;
		while ((uint64_t)sc < (uint64_t)expect_sym * 2)
			sc *= 2;
		strtab_init(&b->symbols, sc);
		char **merges = (char **)km->v.arr.data;
		for (uint64_t i = 0; i < km->v.arr.count; i++) {
			char *sp = strchr(merges[i], ' ');
			if (!sp)
				continue;
			*sp = 0;
			uint32_t a = sym_intern(b, merges[i]);
			uint32_t bb = sym_intern(b, sp + 1);
			*sp = ' ';
			pairtab_put(&b->merges, ((uint64_t)a << 32) | bb, (uint32_t)i);
		}
	} else {
		for (int i = 0; i < b->n_vocab; i++) {
			if (b->ttype[i] == 6 &&
			    strlen(b->tokens[i]) == 6 &&
			    memcmp(b->tokens[i], "<0x", 3) == 0) {
				unsigned v;
				if (sscanf(b->tokens[i] + 3, "%x", &v) == 1 && v < 256)
					b->byte_ids[v] = i;
			} else if (b->ttype[i] == 2) {
				b->unk_id = i;
			} else if (b->ttype[i] == 1) {
				int l = (int)strlen(b->tokens[i]);
				if (l > b->spm_maxlen)
					b->spm_maxlen = l;
			}
		}
	}
	b->specials = calloc((size_t)b->n_vocab, sizeof(int32_t));
	for (int i = 0; i < b->n_vocab; i++) {
		if (b->ttype[i] == 3 || b->ttype[i] == 4)
			b->specials[b->n_specials++] = i;
	}
	tt2 = tok_ms();
	uint64_t v;
	if (kv_u64(g, "tokenizer.ggml.bos_token_id", &v))
		b->bos_id = (int32_t)v;
	if (kv_u64(g, "tokenizer.ggml.eos_token_id", &v))
		b->eos_id = (int32_t)v;
	const gguf_kv *kb = gguf_kv_find(g, "tokenizer.ggml.add_bos_token");
	if (kb && kb->type == GGUF_TYPE_BOOL)
		b->add_bos = kb->v.boolean != 0;
	if (getenv("LLM_PHASE"))
		fprintf(stderr, "PHASE tok_counts vocab=%d merges=%llu sym=%u specials=%d prep=%.0f build=%.0f tail=%.0f\n",
			b->n_vocab,
			(unsigned long long)(km ? km->v.arr.count : 0),
			b->n_sym, b->n_specials, tt1 - tt0, tt2 - tt1, tok_ms() - tt2);
	return b;
}

void tok_free(tok *b)
{
	if (!b)
		return;
	if (b->owns_tokens) {
		for (int i = 0; i < b->n_vocab; i++)
			free(b->tokens[i]);
		free(b->tokens);
	}
	free(b->ttype);
	free(b->specials);
	strtab_free(&b->vocab);
	strtab_free(&b->symbols);
	for (uint32_t i = 0; i < b->n_symblk; i++)
		free(b->symblk[i]);
	free(b->symblk);
	free(b->symstr);
	pairtab_free(&b->merges);
	free(b);
}

int tok_n_vocab(const tok *b)
{
	return b->n_vocab;
}

int tok_is_spm(const tok *b)
{
	return b->is_spm;
}

int tok_bos(const tok *b)
{
	return b->add_bos ? b->bos_id : -1;
}

int tok_eos(const tok *b)
{
	return b->eos_id;
}

/* ---------------- gpt2 pre-tokenizer ---------------- */

static int lower_ascii(uint32_t c)
{
	return (c >= 'A' && c <= 'Z') ? (int)(c + 32) : (int)c;
}

/* one pre-token chunk [i, *end); returns 0 at end of input */
static int pretoken_next(const char *s, int len, int i, int *end, enum pretoken_mode pre)
{
	if (i >= len)
		return 0;
	int j = i;
	uint32_t cp = utf8_get(s, len, &j);

	/* alt 1: (?i:'s|'t|'re|'ve|'m|'ll|'d) */
	if (cp == '\'') {
		static const char *suf[] = { "s", "t", "re", "ve", "m", "ll", "d" };
		for (int k = 0; k < 7; k++) {
			int sl = (int)strlen(suf[k]);
			if (j + sl <= len) {
				int ok = 1;
				for (int t = 0; t < sl; t++)
					if (lower_ascii((uint8_t)s[j + t]) != suf[k][t])
						ok = 0;
				if (ok) {
					*end = j + sl;
					return 1;
				}
			}
		}
	}

	/* alt 2: [^\r\n\p{L}\p{N}]?\p{L}+ (qwen35: [\p{L}\p{M}]+ body).
	 * A leading Mark can match the optional prefix in qwen35. Starting
	 * the run at that Mark consumes the same span, even for a lone Mark. */
	{
		int p = i;
		uint32_t c0 = cp;
		int j0 = j;
		if (c0 != '\r' && c0 != '\n' && !is_word_char(c0, pre) && !is_number(c0, pre)) {
			p = j;
			if (p < len)
				c0 = utf8_get(s, len, &j0);
			else
				c0 = 0;
		}
		if (p < len && is_word_char(c0, pre)) {
			int k = j0;
			while (k < len) {
				int k2 = k;
				uint32_t c = utf8_get(s, len, &k2);
				if (!is_word_char(c, pre))
					break;
				k = k2;
			}
			*end = k;
			return 1;
		}
	}

	/* alt 3: \p{N}{1,3} (llama3) or \p{N} (qwen2/gpt-2) */
	if (is_number(cp, pre)) {
		int k = j, cnt = 1, lim = pre == PRE_LLAMA3 ? 3 : 1;
		while (cnt < lim && k < len) {
			int k2 = k;
			uint32_t c = utf8_get(s, len, &k2);
			if (!is_number(c, pre))
				break;
			k = k2;
			cnt++;
		}
		*end = k;
		return 1;
	}

	/* alt 4: ' '?[^\s\p{L}\p{N}]+[\r\n]* (qwen35 also excludes \p{M}) */
	{
		int p = i;
		uint32_t c0 = cp;
		int j0 = j;
		if (c0 == ' ') {
			p = j;
			if (p < len)
				c0 = utf8_get(s, len, &j0);
			else
				c0 = 0;
		}
		if (p < len && c0 && !is_space(c0) &&
		    !is_word_char(c0, pre) && !is_number(c0, pre)) {
			int k = j0;
			while (k < len) {
				int k2 = k;
				uint32_t c = utf8_get(s, len, &k2);
				if (is_space(c) || is_word_char(c, pre) || is_number(c, pre))
					break;
				k = k2;
			}
			while (k < len && (s[k] == '\r' || s[k] == '\n'))
				k++;
			*end = k;
			return 1;
		}
	}

	/* alts 5-7: whitespace runs.  \s*[\r\n]+ matches through the last
	 * newline inside the run.  Otherwise \s+(?!\S) backtracks to leave
	 * one trailing space for the next chunk's optional prefix when the
	 * run is followed by non-space; a lone space falls through to \s+. */
	if (is_space(cp)) {
		int k = j;
		int last_nl = -1;
		if (cp == '\r' || cp == '\n')
			last_nl = j;
		while (k < len) {
			int k2 = k;
			uint32_t c = utf8_get(s, len, &k2);
			if (!is_space(c))
				break;
			if (c == '\r' || c == '\n')
				last_nl = k2;
			k = k2;
		}
		if (last_nl >= 0)
			*end = last_nl;
		else if (k == len || k - i < 2)
			*end = k;
		else
			*end = k - 1;
		return 1;
	}

	/* any other single codepoint (punctuation without the alt-4 run) */
	*end = j;
	return 1;
}

/* ---------------- BPE core ---------------- */

static int bpe_chunk(tok *b, const char *s, int len, int32_t *ids, int max, int *n)
{
	uint32_t *sym = malloc((size_t)len * sizeof(uint32_t));
	if (!sym)
		return -1;
	int ns = 0;
	if (b->is_gemma4) {
		/* Raw UTF-8 codepoints, not GPT-2's byte-to-Unicode alphabet. */
		for (int i = 0; i < len;) {
			uint8_t c = (uint8_t)s[i];
			int ul = c < 0x80 ? 1 : (c & 0xE0) == 0xC0 ? 2 :
				 (c & 0xF0) == 0xE0 ? 3 : (c & 0xF8) == 0xF0 ? 4 : 1;
			if (ul > len - i)
				ul = len - i;
			char u[5];
			memcpy(u, s + i, (size_t)ul);
			u[ul] = 0;
			sym[ns++] = sym_intern(b, u);
			i += ul;
		}
	} else {
		for (int i = 0; i < len; i++) {
			char u[4];
			int ul = utf8_put(u, byte_cp[(uint8_t)s[i]]);
			u[ul] = 0;
			uint32_t id = sym_intern(b, u);
			sym[ns++] = id;
		}
	}
	while (ns > 1) {
		uint32_t best = UINT32_MAX;
		int bestp = -1;
		for (int i = 0; i + 1 < ns; i++) {
			uint32_t rank;
			if (pairtab_get(&b->merges, ((uint64_t)sym[i] << 32) | sym[i + 1], &rank) &&
			    rank < best) {
				best = rank;
				bestp = i;
			}
		}
		if (bestp < 0)
			break;
		size_t la = strlen(b->symstr[sym[bestp]]);
		size_t lb = strlen(b->symstr[sym[bestp + 1]]);
		char *joined = malloc(la + lb + 1);
		if (!joined) {
			free(sym);
			return -1;
		}
		memcpy(joined, b->symstr[sym[bestp]], la);
		memcpy(joined + la, b->symstr[sym[bestp + 1]], lb + 1);
		uint32_t m = sym_intern(b, joined);
		free(joined);
		sym[bestp] = m;
		memmove(&sym[bestp + 1], &sym[bestp + 2],
			(size_t)(ns - bestp - 2) * sizeof(uint32_t));
		ns--;
	}
	int rc = 0;
	for (int i = 0; i < ns; i++) {
		const char *piece = b->symstr[sym[i]];
		int found;
		uint32_t slot = strtab_slot(&b->vocab, piece, &found);
		if (found) {
			if (*n >= max) {
				rc = -1;
				break;
			}
			ids[(*n)++] = (int32_t)b->vocab.vals[slot];
			continue;
		}
		if (!b->is_gemma4) {
			rc = -1;
			break;
		}
		/* Raw UTF-8 BPE falls back to one <0xXX> token per source byte. */
		static const char hex[] = "0123456789ABCDEF";
		for (const uint8_t *p = (const uint8_t *)piece; *p; p++) {
			char byte[6] = { '<', '0', 'x', hex[*p >> 4], hex[*p & 15], '>' };
			char key[7];
			memcpy(key, byte, 6);
			key[6] = 0;
			slot = strtab_slot(&b->vocab, key, &found);
			if (!found || *n >= max) {
				rc = -1;
				break;
			}
			ids[(*n)++] = (int32_t)b->vocab.vals[slot];
		}
		if (rc)
			break;
	}
	free(sym);
	return rc;
}

/* ---------------- SPM core ---------------- */

#define SPM_MARK "\xe2\x96\x81"   /* U+2581 lower one eighth block */

/* escape spaces to the SPM marker and prepend a leading marker */
static char *spm_escape(const char *s, int len, int *out_len)
{
	char *e = malloc((size_t)len * 3 + 3 + 1);
	if (!e)
		return NULL;
	int o = 0;
	if (len == 0 || s[0] != ' ') {
		memcpy(e, SPM_MARK, 3);
		o = 3;
	}
	for (int i = 0; i < len; i++) {
		if (s[i] == ' ') {
			memcpy(e + o, SPM_MARK, 3);
			o += 3;
		} else {
			e[o++] = s[i];
		}
	}
	e[o] = 0;
	*out_len = o;
	return e;
}

static int spm_segment(tok *b, const char *s, int len,
		       int32_t *ids, int max, int *n)
{
	int elen;
	char *e = spm_escape(s, len, &elen);
	if (!e)
		return -1;
	char *probe = malloc((size_t)b->spm_maxlen + 1);
	if (!probe) {
		free(e);
		return -1;
	}
	int rc = 0, i = 0;
	while (i < elen) {
		int lim = elen - i;
		if (lim > b->spm_maxlen)
			lim = b->spm_maxlen;
		int hit = -1, hit_len = 0;
		for (int l = lim; l >= 1; l--) {
			memcpy(probe, e + i, (size_t)l);
			probe[l] = 0;
			int found;
			uint32_t slot = strtab_slot(&b->vocab, probe, &found);
			if (found) {
				uint32_t id = b->vocab.vals[slot];
				if (b->ttype[id] == 1) {
					hit = (int)id;
					hit_len = l;
					break;
				}
			}
		}
		if (hit < 0) {
			/* byte fallback, then unknown */
			hit = b->byte_ids[(uint8_t)e[i]];
			if (hit < 0)
				hit = b->unk_id;
			hit_len = 1;
			if (hit < 0) {
				rc = -1;
				break;
			}
		}
		if (*n >= max) {
			rc = -1;
			break;
		}
		ids[(*n)++] = hit;
		i += hit_len;
	}
	free(probe);
	free(e);
	return rc;
}

/* ---------------- Gemma4 raw UTF-8 BPE ---------------- */

static int gemma4_segment(tok *b, const char *text, int len,
			  int32_t *ids, int max, int *n)
{
	int p = 0;
	while (p < len) {
		int e = p + 1;
		if (text[p] == '\n') {
			while (e < len && text[e] == '\n')
				e++;
			/* A complete newline run may have its own vocabulary entry. */
			char *run = malloc((size_t)(e - p) + 1);
			if (!run)
				return -1;
			memcpy(run, text + p, (size_t)(e - p));
			run[e - p] = 0;
			int found;
			uint32_t slot = strtab_slot(&b->vocab, run, &found);
			free(run);
			if (found) {
				if (*n >= max)
					return -1;
				ids[(*n)++] = (int32_t)b->vocab.vals[slot];
			} else if (bpe_chunk(b, text + p, e - p, ids, max, n)) {
				return -1;
			}
		} else {
			while (e < len && text[e] != '\n')
				e++;
			/* Escape spaces only: unlike legacy SPM, prepend no marker. */
			char *escaped = malloc((size_t)(e - p) * 3 + 1);
			if (!escaped)
				return -1;
			int o = 0;
			for (int i = p; i < e; i++) {
				if (text[i] == ' ') {
					memcpy(escaped + o, SPM_MARK, 3);
					o += 3;
				} else {
					escaped[o++] = text[i];
				}
			}
			escaped[o] = 0;
			int rc = bpe_chunk(b, escaped, o, ids, max, n);
			free(escaped);
			if (rc)
				return -1;
		}
		p = e;
	}
	return 0;
}

/* ---------------- encode ---------------- */

static int encode_segment(tok *b, const char *text, int len,
			  int32_t *ids, int max, int *n)
{
	if (b->is_gemma4)
		return gemma4_segment(b, text, len, ids, max, n);
	if (b->is_spm)
		return spm_segment(b, text, len, ids, max, n);
	int p = 0;
	while (p < len) {
		int e;
		if (!pretoken_next(text, len, p, &e, b->pre) || e <= p)
			return -1;
		if (bpe_chunk(b, text + p, e - p, ids, max, n))
			return -1;
		p = e;
	}
	return 0;
}

int tok_encode(const tok *b, const char *text, int32_t *ids, int max)
{
	tok *bb = (tok *)b;
	int len = (int)strlen(text);
	int n = 0, i = 0;
	int seg_start = 0;
	while (i < len) {
		/* longest added-token match at i */
		int best_id = -1, best_len = 0;
		for (int k = 0; k < b->n_specials; k++) {
			int id = b->specials[k];
			int tl = (int)strlen(b->tokens[id]);
			if (tl > best_len && i + tl <= len &&
			    memcmp(text + i, b->tokens[id], (size_t)tl) == 0) {
				best_id = id;
				best_len = tl;
			}
		}
		if (best_id >= 0) {
			if (i > seg_start &&
			    encode_segment(bb, text + seg_start, i - seg_start,
					   ids, max, &n))
				return -1;
			if (n >= max)
				return -1;
			ids[n++] = best_id;
			i += best_len;
			seg_start = i;
		} else {
			i++;
		}
	}
	if (seg_start < len &&
	    encode_segment(bb, text + seg_start, len - seg_start, ids, max, &n))
		return -1;
	return n;
}

/* ---------------- decode ---------------- */

static int hexval(char c)
{
	if (c >= '0' && c <= '9')
		return c - '0';
	if (c >= 'A' && c <= 'F')
		return c - 'A' + 10;
	if (c >= 'a' && c <= 'f')
		return c - 'a' + 10;
	return -1;
}

int tok_decode(const tok *b, const int32_t *ids, int n, char *out, int cap)
{
	int o = 0;
	for (int i = 0; i < n; i++) {
		int32_t id = ids[i];
		if (id < 0 || id >= b->n_vocab)
			return -1;
		const char *t = b->tokens[id];
		int tl = (int)strlen(t);
		if (b->is_gemma4 && (b->ttype[id] == 3 || b->ttype[id] == 4)) {
			if (o + tl + 1 > cap)
				return -1;
			memcpy(out + o, t, (size_t)tl);
			o += tl;
			continue;
		}
		if (!b->is_spm && !b->is_gemma4) {
			if (b->ttype[id] == 3 || b->ttype[id] == 4) {
				if (o + tl + 1 > cap)
					return -1;
				memcpy(out + o, t, (size_t)tl);
				o += tl;
				continue;
			}
			int j = 0;
			while (j < tl) {
				uint32_t cp = utf8_get(t, tl, &j);
				if (cp >= 512 || cp_byte[cp] < 0)
					return -1;
				if (o + 1 + 1 > cap)
					return -1;
				out[o++] = (char)cp_byte[cp];
			}
			continue;
		}
		/* SPM and Gemma4: raw bytes with U+2581 space unescaping. */
		if (b->ttype[id] == 6 && tl == 6 &&
		    memcmp(t, "<0x", 3) == 0) {
			int h = hexval(t[3]), l = hexval(t[4]);
			if (h >= 0 && l >= 0) {
				if (o + 1 + 1 > cap)
					return -1;
				out[o++] = (char)(h * 16 + l);
				continue;
			}
		}
		int j = 0;
		while (j < tl) {
			if (t[j] == (char)0xe2 && j + 2 < tl &&
			    t[j + 1] == (char)0x96 && t[j + 2] == (char)0x81) {
				if (o + 1 + 1 > cap)
					return -1;
				out[o++] = ' ';
				j += 3;
			} else {
				if (o + 1 + 1 > cap)
					return -1;
				out[o++] = t[j++];
			}
		}
	}
	if (o + 1 > cap)
		return -1;
	out[o] = 0;
	return o;
}

/* ---------------- chat templates ---------------- */

int tok_chat(const tok *b, int style, const tok_msg *msgs, int n,
	     int gen_prompt, char *out, int cap)
{
	(void)b;
	int o = 0;
#define APPEND(s) do { \
		int _l = (int)strlen(s); \
		if (o + _l + 1 > cap) return -1; \
		memcpy(out + o, s, (size_t)_l); \
		o += _l; \
	} while (0)
	switch (style) {
	case TOK_CHAT_LLAMA3:
		APPEND("<|begin_of_text|>");
		for (int i = 0; i < n; i++) {
			APPEND("<|start_header_id|>");
			APPEND(msgs[i].role);
			APPEND("<|end_header_id|>\n\n");
			APPEND(msgs[i].content);
			APPEND("<|eot_id|>");
		}
		if (gen_prompt)
			APPEND("<|start_header_id|>assistant<|end_header_id|>\n\n");
		break;
	case TOK_CHAT_MISTRAL: {
		/* [INST] user [/INST] assistant</s>; a system message is
		 * prepended to the first user turn. */
		APPEND("<s>");
		const char *sys = NULL;
		for (int i = 0; i < n; i++) {
			if (strcmp(msgs[i].role, "system") == 0) {
				sys = msgs[i].content;
				continue;
			}
			if (strcmp(msgs[i].role, "user") == 0) {
				APPEND("[INST] ");
				if (sys) {
					APPEND(sys);
					APPEND("\n\n");
					sys = NULL;
				}
				APPEND(msgs[i].content);
				APPEND(" [/INST]");
			} else {
				APPEND(msgs[i].content);
				APPEND("</s>");
			}
		}
		break;
	}
	case TOK_CHAT_GEMMA: {
		/* <bos><start_of_turn>role\ncontent<end_of_turn>\n;
		 * assistant is named "model"; system folds into first user. */
		APPEND("<bos>");
		const char *sys = NULL;
		for (int i = 0; i < n; i++) {
			if (strcmp(msgs[i].role, "system") == 0) {
				sys = msgs[i].content;
				continue;
			}
			const char *role = strcmp(msgs[i].role, "assistant") == 0 ?
					   "model" : msgs[i].role;
			APPEND("<start_of_turn>");
			APPEND(role);
			APPEND("\n");
			if (sys && strcmp(role, "user") == 0) {
				APPEND(sys);
				APPEND("\n\n");
				sys = NULL;
			}
			APPEND(msgs[i].content);
			APPEND("<end_of_turn>\n");
		}
		if (gen_prompt)
			APPEND("<start_of_turn>model\n");
		break;
	}
	case TOK_CHAT_GEMMA4: {
		APPEND("<bos>");
		for (int i = 0; i < n; i++) {
			const char *role = strcmp(msgs[i].role, "assistant") == 0 ?
					   "model" : msgs[i].role;
			APPEND("<|turn>");
			APPEND(role);
			APPEND("\n");
			APPEND(msgs[i].content);
			APPEND("<turn|>\n");
		}
		if (gen_prompt)
			APPEND("<|turn>model\n");
		break;
	}
	case TOK_CHAT_PHI3:
		for (int i = 0; i < n; i++) {
			APPEND("<|");
			APPEND(msgs[i].role);
			APPEND("|>\n");
			APPEND(msgs[i].content);
			APPEND("<|end|>\n");
		}
		if (gen_prompt)
			APPEND("<|assistant|>\n");
		break;
	default:   /* ChatML */
		for (int i = 0; i < n; i++) {
			APPEND("<|im_start|>");
			APPEND(msgs[i].role);
			APPEND("\n");
			APPEND(msgs[i].content);
			APPEND("<|im_end|>\n");
		}
		if (gen_prompt)
			APPEND("<|im_start|>assistant\n");
		break;
	}
#undef APPEND
	out[o] = 0;
	return o;
}