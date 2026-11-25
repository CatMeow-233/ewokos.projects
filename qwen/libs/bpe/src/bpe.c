/*
 * bpe.c - Qwen3 byte-level BPE tokenizer from GGUF metadata.
 * Pre-tokenizer is a hand scanner equivalent to the tokenizer.json regex
 * (leftmost-first alternation):
 *   (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|
 *   ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
 * \p{L}/\p{N} use unicodedata-exact generated range tables.
 */
#include <bpe.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>
#include "unicode_tables.h"

/* ---------------- hash tables (open addressing) ---------------- */

typedef struct {
	char **keys;
	uint32_t *vals;
	uint32_t cap;   /* power of two */
	uint32_t mask;
} strtab;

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

/* ---------------- vocab ---------------- */

struct bpe {
	char **tokens;      /* id -> string */
	uint8_t *ttype;     /* ggml token type */
	int n_vocab;
	strtab vocab;       /* string -> id */
	strtab symbols;     /* interned BPE symbols */
	char **symstr;
	uint32_t n_sym, cap_sym;
	pairtab merges;
	int32_t *specials;  /* ids of control/user_defined tokens */
	int n_specials;
};

static uint32_t sym_intern(bpe *b, const char *s)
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
	b->symstr[id] = strdup(s);
	b->symbols.keys[slot] = b->symstr[id];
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
	for (int i = 0; i < 256; i++)
		cp_byte[i] = -1;
	for (int i = 256; i < 512; i++)
		cp_byte[i] = -1;
	int extra = 0;
	for (int i = 0; i < n; i++) {
		byte_cp[bs[i]] = (uint32_t)bs[i];
		cp_byte[bs[i]] = bs[i];
	}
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

static int is_letter(uint32_t cp)
{
	return in_ranges(cp, uni_letter_ranges,
			 (int)(sizeof(uni_letter_ranges) / sizeof(uni_letter_ranges[0])));
}

static int is_number(uint32_t cp)
{
	return in_ranges(cp, uni_number_ranges,
			 (int)(sizeof(uni_number_ranges) / sizeof(uni_number_ranges[0])));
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

bpe *bpe_load(const gguf_context *g)
{
	byte_map_init();
	const gguf_kv *kt = gguf_kv_find(g, "tokenizer.ggml.tokens");
	const gguf_kv *km = gguf_kv_find(g, "tokenizer.ggml.merges");
	const gguf_kv *ky = gguf_kv_find(g, "tokenizer.ggml.token_type");
	if (!kt || kt->type != GGUF_TYPE_ARRAY ||
	    kt->v.arr.elem_type != GGUF_TYPE_STRING ||
	    !km || km->type != GGUF_TYPE_ARRAY ||
	    km->v.arr.elem_type != GGUF_TYPE_STRING)
		return NULL;
	bpe *b = calloc(1, sizeof(bpe));
	if (!b)
		return NULL;
	b->n_vocab = (int)kt->v.arr.count;
	b->tokens = calloc((size_t)b->n_vocab, sizeof(char *));
	b->ttype = calloc((size_t)b->n_vocab, 1);
	char **toks = (char **)kt->v.arr.data;
	for (int i = 0; i < b->n_vocab; i++) {
		b->tokens[i] = strdup(toks[i]);
		b->ttype[i] = 1;
	}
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
	uint32_t mcap = 4096;
	while (mcap < km->v.arr.count * 2)
		mcap *= 2;
	pairtab_init(&b->merges, mcap);
	strtab_init(&b->symbols, 4096);
	char **merges = (char **)km->v.arr.data;
	for (uint64_t i = 0; i < km->v.arr.count; i++) {
		char *sp = strchr(merges[i], ' ');
		if (!sp)
			continue;
		*sp = 0;
		uint32_t a = sym_intern(b, merges[i]);
		uint32_t bb = sym_intern(b, sp + 1);
		*sp = ' ';
		size_t la = strlen(merges[i]), lb = strlen(sp + 1);
		char *joined = malloc(la + lb + 1);
		if (joined) {
			memcpy(joined, merges[i], la);
			memcpy(joined + la, sp + 1, lb + 1);
			sym_intern(b, joined);
			free(joined);
		}
		pairtab_put(&b->merges, ((uint64_t)a << 32) | bb, (uint32_t)i);
	}
	b->specials = calloc((size_t)b->n_vocab, sizeof(int32_t));
	for (int i = 0; i < b->n_vocab; i++) {
		if (b->ttype[i] == 3 || b->ttype[i] == 4)
			b->specials[b->n_specials++] = i;
	}
	return b;
}

void bpe_free(bpe *b)
{
	if (!b)
		return;
	for (int i = 0; i < b->n_vocab; i++)
		free(b->tokens[i]);
	free(b->tokens);
	free(b->ttype);
	free(b->specials);
	strtab_free(&b->vocab);
	strtab_free(&b->symbols);
	for (uint32_t i = 0; i < b->n_sym; i++)
		free(b->symstr[i]);
	free(b->symstr);
	pairtab_free(&b->merges);
	free(b);
}

int bpe_n_vocab(const bpe *b)
{
	return b->n_vocab;
}

/* ---------------- pre-tokenizer ---------------- */

static int lower_ascii(uint32_t c)
{
	return (c >= 'A' && c <= 'Z') ? (int)(c + 32) : (int)c;
}

/* one pre-token chunk [i, *end); returns 0 at end of input */
static int pretoken_next(const char *s, int len, int i, int *end)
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

	/* alt 2: [^\r\n\p{L}\p{N}]?\p{L}+ */
	{
		int p = i;
		uint32_t c0 = cp;
		int j0 = j;
		if (c0 != '\r' && c0 != '\n' && !is_letter(c0) && !is_number(c0)) {
			p = j;
			if (p < len)
				c0 = utf8_get(s, len, &j0);
			else
				c0 = 0;
		}
		if (p < len && is_letter(c0)) {
			int k = j0;
			while (k < len) {
				int k2 = k;
				uint32_t c = utf8_get(s, len, &k2);
				if (!is_letter(c))
					break;
				k = k2;
			}
			*end = k;
			return 1;
		}
	}

	/* alt 3: \p{N} */
	if (is_number(cp)) {
		*end = j;
		return 1;
	}

	/* alt 4: ' '?[^\s\p{L}\p{N}]+[\r\n]* */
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
		if (p < len && c0 && !is_space(c0) && !is_letter(c0) && !is_number(c0)) {
			int k = j0;
			while (k < len) {
				int k2 = k;
				uint32_t c = utf8_get(s, len, &k2);
				if (is_space(c) || is_letter(c) || is_number(c))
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

static int bpe_chunk(bpe *b, const char *s, int len, int32_t *ids, int max, int *n)
{
	uint32_t *sym = malloc((size_t)len * sizeof(uint32_t));
	if (!sym)
		return -1;
	int ns = 0;
	for (int i = 0; i < len; i++) {
		char u[4];
		int ul = utf8_put(u, byte_cp[(uint8_t)s[i]]);
		u[ul] = 0;
		uint32_t id = sym_intern(b, u);
		sym[ns++] = id;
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
		int found;
		uint32_t slot = strtab_slot(&b->vocab, b->symstr[sym[i]], &found);
		if (!found || *n >= max) {
			rc = -1;
			break;
		}
		ids[(*n)++] = (int32_t)b->vocab.vals[slot];
	}
	free(sym);
	return rc;
}

int bpe_encode(const bpe *b, const char *text, int32_t *ids, int max)
{
	bpe *bb = (bpe *)b;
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
			if (i > seg_start) {
				int p = seg_start;
				while (p < i) {
					int e;
					if (!pretoken_next(text, i, p, &e) || e <= p)
						break;
					if (bpe_chunk(bb, text + p, e - p, ids, max, &n))
						return -1;
					p = e;
				}
			}
			if (n >= max)
				return -1;
			ids[n++] = best_id;
			i += best_len;
			seg_start = i;
		} else {
			i++;
		}
	}
	if (seg_start < len) {
		int p = seg_start;
		while (p < len) {
			int e;
			if (!pretoken_next(text, len, p, &e) || e <= p)
				break;
			if (bpe_chunk(bb, text + p, e - p, ids, max, &n))
				return -1;
			p = e;
		}
	}
	return n;
}

int bpe_decode(const bpe *b, const int32_t *ids, int n, char *out, int cap)
{
	int o = 0;
	for (int i = 0; i < n; i++) {
		int32_t id = ids[i];
		if (id < 0 || id >= b->n_vocab)
			return -1;
		const char *t = b->tokens[id];
		if (b->ttype[id] == 3 || b->ttype[id] == 4) {
			int tl = (int)strlen(t);
			if (o + tl + 1 > cap)
				return -1;
			memcpy(out + o, t, (size_t)tl);
			o += tl;
			continue;
		}
		int j = 0, tl = (int)strlen(t);
		while (j < tl) {
			uint32_t cp = utf8_get(t, tl, &j);
			if (cp >= 512 || cp_byte[cp] < 0)
				return -1;
			if (o + 1 + 1 > cap)
				return -1;
			out[o++] = (char)cp_byte[cp];
		}
	}
	if (o + 1 > cap)
		return -1;
	out[o] = 0;
	return o;
}

int bpe_chat(const bpe *b, const bpe_msg *msgs, int n, int gen_prompt,
	     char *out, int cap)
{
	(void)b;
	int o = 0;
#define APPEND(s) do { \
		int _l = (int)strlen(s); \
		if (o + _l + 1 > cap) return -1; \
		memcpy(out + o, s, (size_t)_l); \
		o += _l; \
	} while (0)
	for (int i = 0; i < n; i++) {
		APPEND("<|im_start|>");
		APPEND(msgs[i].role);
		APPEND("\n");
		APPEND(msgs[i].content);
		APPEND("<|im_end|>\n");
	}
	if (gen_prompt)
		APPEND("<|im_start|>assistant\n");
#undef APPEND
	out[o] = 0;
	return o;
}