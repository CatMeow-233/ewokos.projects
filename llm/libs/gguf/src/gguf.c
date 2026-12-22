#include <gguf.h>
#include <stdio.h>
#include <sys/stat.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* Measured disk traffic: every tensor byte the engine pulls from the model
 * file goes through gguf_tensor_read, so this is the disk-bandwidth source
 * for the performance report (not an estimate from tensor sizes). */
static unsigned long long gguf_read_bytes_n;
static unsigned long long gguf_read_ns_n;

unsigned long long gguf_read_bytes(void) { return gguf_read_bytes_n; }
unsigned long long gguf_read_ns(void) { return gguf_read_ns_n; }

void gguf_read_account(unsigned long long bytes, unsigned long long ns)
{
	__atomic_add_fetch(&gguf_read_bytes_n, bytes, __ATOMIC_RELAXED);
	__atomic_add_fetch(&gguf_read_ns_n, ns, __ATOMIC_RELAXED);
}

/* GGUF is little-endian on disk; host and all EwokOS targets are LE, so
 * scalar fields are read directly without byte swapping. */

#define GGUF_MAX_KV      (1u << 20)
#define GGUF_MAX_TENSORS (1u << 20)
#define GGUF_MAX_STR     (1u << 30)
#define GGUF_MAX_ARR     (1u << 28)

static const uint32_t kv_scalar_size[GGUF_TYPE_COUNT] = {
	1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8
};

static const struct {
	uint32_t type_size;
	uint32_t block_size;
	const char *name;
} type_traits[GGML_TYPE_TABLE_SIZE] = {
	[GGML_TYPE_F32]     = { 4,   1,   "F32" },
	[GGML_TYPE_F16]     = { 2,   1,   "F16" },
	[GGML_TYPE_Q4_0]    = { 18,  32,  "Q4_0" },
	[GGML_TYPE_Q4_1]    = { 20,  32,  "Q4_1" },
	[GGML_TYPE_Q5_0]    = { 22,  32,  "Q5_0" },
	[GGML_TYPE_Q5_1]    = { 24,  32,  "Q5_1" },
	[GGML_TYPE_Q8_0]    = { 34,  32,  "Q8_0" },
	[GGML_TYPE_Q8_1]    = { 36,  32,  "Q8_1" },
	[GGML_TYPE_Q2_K]    = { 84,  256, "Q2_K" },
	[GGML_TYPE_Q3_K]    = { 110, 256, "Q3_K" },
	[GGML_TYPE_Q4_K]    = { 144, 256, "Q4_K" },
	[GGML_TYPE_Q5_K]    = { 176, 256, "Q5_K" },
	[GGML_TYPE_Q6_K]    = { 210, 256, "Q6_K" },
	[GGML_TYPE_Q8_K]    = { 292, 256, "Q8_K" },
	[GGML_TYPE_IQ2_XXS] = { 66,  256, "IQ2_XXS" },
	[GGML_TYPE_IQ2_XS]  = { 74,  256, "IQ2_XS" },
	[GGML_TYPE_IQ3_XXS] = { 98,  256, "IQ3_XXS" },
	[GGML_TYPE_IQ1_S]   = { 50,  256, "IQ1_S" },
	[GGML_TYPE_IQ4_NL]  = { 18,  32,  "IQ4_NL" },
	[GGML_TYPE_IQ3_S]   = { 110, 256, "IQ3_S" },
	[GGML_TYPE_IQ2_S]   = { 82,  256, "IQ2_S" },
	[GGML_TYPE_IQ4_XS]  = { 136, 256, "IQ4_XS" },
	[GGML_TYPE_I8]      = { 1,   1,   "I8" },
	[GGML_TYPE_I16]     = { 2,   1,   "I16" },
	[GGML_TYPE_I32]     = { 4,   1,   "I32" },
	[GGML_TYPE_I64]     = { 8,   1,   "I64" },
	[GGML_TYPE_F64]     = { 8,   1,   "F64" },
	[GGML_TYPE_IQ1_M]   = { 56,  256, "IQ1_M" },
	[GGML_TYPE_BF16]    = { 2,   1,   "BF16" },
	[GGML_TYPE_TQ1_0]   = { 54,  256, "TQ1_0" },
	[GGML_TYPE_TQ2_0]   = { 66,  256, "TQ2_0" },
	[GGML_TYPE_MXFP4]   = { 17,  32,  "MXFP4" },
};

const char *ggml_type_name(uint32_t type)
{
	if (type < GGML_TYPE_TABLE_SIZE && type_traits[type].name)
		return type_traits[type].name;
	return "UNKNOWN";
}

uint32_t ggml_type_size(uint32_t type)
{
	if (type < GGML_TYPE_TABLE_SIZE)
		return type_traits[type].type_size;
	return 0;
}

uint32_t ggml_block_size(uint32_t type)
{
	if (type < GGML_TYPE_TABLE_SIZE)
		return type_traits[type].block_size;
	return 0;
}

/* EwokOS fread() is an unbuffered read() wrapper, so parsing metadata one
 * scalar at a time costs a device round trip per field -- the tokenizer
 * alone is hundreds of thousands of fields.  Parse from a window refilled
 * with bulk reads instead. */
#define GGUF_META_WINDOW (1u << 20)

typedef struct gguf_strblk {
	struct gguf_strblk *next;
	size_t cap, used;
	char data[];
} gguf_strblk;

typedef struct {
	FILE *fp;
	uint8_t *buf;
	size_t len;
	size_t pos;
	uint64_t base;   /* file offset of buf[0] */
	gguf_strblk *str_arena;
} gguf_src;

static void str_arena_free(gguf_strblk *b)
{
	while (b) {
		gguf_strblk *n = b->next;
		free(b);
		b = n;
	}
}

static int src_fill(gguf_src *s)
{
	if (s->buf == NULL) {
		s->buf = malloc(GGUF_META_WINDOW);
		if (!s->buf)
			return -1;
	}
	s->base += s->len;
	s->len = fread(s->buf, 1, GGUF_META_WINDOW, s->fp);
	s->pos = 0;
	return s->len > 0 ? 0 : -1;
}

static int rd(gguf_src *s, void *buf, uint64_t n)
{
	uint8_t *d = buf;

	while (n > 0) {
		if (s->pos >= s->len) {
			if (n >= GGUF_META_WINDOW) {
				s->base += s->len;
				s->len = 0;
				s->pos = 0;
				if (fread(d, 1, (size_t)n, s->fp) != (size_t)n)
					return 0;
				s->base += n;
				return 1;
			}
			if (src_fill(s) != 0)
				return 0;
		}
		size_t avail = s->len - s->pos;
		size_t take = n < avail ? (size_t)n : avail;
		memcpy(d, s->buf + s->pos, take);
		s->pos += take;
		d += take;
		n -= take;
	}
	return 1;
}

static int rd_u32(gguf_src *fp, uint32_t *v)
{
	return rd(fp, v, 4);
}

static int rd_u64(gguf_src *fp, uint64_t *v)
{
	return rd(fp, v, 8);
}

static char *rd_str(gguf_src *fp)
{
	uint64_t len;
	if (!rd_u64(fp, &len) || len > GGUF_MAX_STR)
		return NULL;
	size_t need = (size_t)len + 1;
	gguf_strblk *b = fp->str_arena;
	if (!b || b->used + need > b->cap) {
		size_t cap = 1u << 20;
		if (need > cap)
			cap = need;
		b = malloc(sizeof(*b) + cap);
		if (!b)
			return NULL;
		b->next = fp->str_arena;
		b->cap = cap;
		b->used = 0;
		fp->str_arena = b;
	}
	char *s = b->data + b->used;
	b->used += need;
	if (len && !rd(fp, s, len))
		return NULL;
	s[len] = 0;
	return s;
}

static void kv_free(gguf_kv *kv)
{
	if (kv->type == GGUF_TYPE_ARRAY)
		free(kv->v.arr.data);
}

static int rd_arr(gguf_src *fp, gguf_kv *kv)
{
	uint32_t et;
	uint64_t count;
	if (!rd_u32(fp, &et) || !rd_u64(fp, &count))
		return -1;
	if (et >= GGUF_TYPE_COUNT || et == GGUF_TYPE_ARRAY || count > GGUF_MAX_ARR)
		return -1;
	kv->v.arr.elem_type = et;
	kv->v.arr.count = count;
	kv->v.arr.data = NULL;
	if (count == 0)
		return 0;
	if (et == GGUF_TYPE_STRING) {
		char **sa = calloc((size_t)count, sizeof(char *));
		if (!sa)
			return -1;
		kv->v.arr.data = sa;
		for (uint64_t i = 0; i < count; i++) {
			sa[i] = rd_str(fp);
			if (!sa[i])
				return -1;
		}
		return 0;
	}
	uint32_t es = kv_scalar_size[et];
	if (es == 0 || count > GGUF_MAX_ARR / es)
		return -1;
	void *data = malloc((size_t)(count * es));
	if (!data)
		return -1;
	kv->v.arr.data = data;
	return rd(fp, data, count * es) ? 0 : -1;
}

static int rd_kv(gguf_src *fp, gguf_kv *kv)
{
	memset(kv, 0, sizeof(*kv));
	kv->key = rd_str(fp);
	if (!kv->key || !rd_u32(fp, &kv->type) || kv->type >= GGUF_TYPE_COUNT)
		return -1;
	switch (kv->type) {
	case GGUF_TYPE_STRING:
		kv->v.str = rd_str(fp);
		return kv->v.str ? 0 : -1;
	case GGUF_TYPE_ARRAY:
		return rd_arr(fp, kv);
	default:
		return rd(fp, &kv->v, kv_scalar_size[kv->type]) ? 0 : -1;
	}
}

gguf_context *gguf_open(const char *path)
{
	FILE *fp = fopen(path, "rb");
	if (!fp)
		return NULL;
	gguf_context *ctx = calloc(1, sizeof(*ctx));
	if (!ctx) {
		fclose(fp);
		return NULL;
	}
	ctx->fp = fp;
	gguf_src src;
	memset(&src, 0, sizeof(src));
	src.fp = fp;

	uint32_t magic;
	if (!rd_u32(&src, &magic) || magic != GGUF_MAGIC)
		goto fail;
	if (!rd_u32(&src, &ctx->version) || ctx->version < 2 || ctx->version > 3)
		goto fail;
	if (!rd_u64(&src, &ctx->n_tensors) || !rd_u64(&src, &ctx->n_kv))
		goto fail;
	if (ctx->n_tensors > GGUF_MAX_TENSORS || ctx->n_kv > GGUF_MAX_KV)
		goto fail;

	ctx->kv = calloc((size_t)ctx->n_kv, sizeof(gguf_kv));
	ctx->tensors = calloc((size_t)ctx->n_tensors, sizeof(gguf_tensor_info));
	if ((ctx->n_kv && !ctx->kv) || (ctx->n_tensors && !ctx->tensors))
		goto fail;
	for (uint64_t i = 0; i < ctx->n_kv; i++) {
		if (rd_kv(&src, &ctx->kv[i]))
			goto fail;
	}
	uint64_t max_end = 0;
	for (uint64_t i = 0; i < ctx->n_tensors; i++) {
		gguf_tensor_info *ti = &ctx->tensors[i];
		ti->name = rd_str(&src);
		if (!ti->name || !rd_u32(&src, &ti->n_dims) || ti->n_dims == 0 || ti->n_dims > 4)
			goto fail;
		uint64_t ne = 1;
		for (uint32_t d = 0; d < ti->n_dims; d++) {
			if (!rd_u64(&src, &ti->dims[d]) || ti->dims[d] == 0)
				goto fail;
			ne *= ti->dims[d];
		}
		if (!rd_u32(&src, &ti->type) || !rd_u64(&src, &ti->offset))
			goto fail;
		if (ggml_type_size(ti->type) == 0)
			goto fail;
		uint64_t nb = ne / ggml_block_size(ti->type) * ggml_type_size(ti->type);
		if (ti->offset + nb > max_end)
			max_end = ti->offset + nb;
	}

	ctx->alignment = 32;
	uint64_t align;
	if (gguf_u64(ctx, "general.alignment", &align) && align > 0 &&
	    align <= 4096 && (align & (align - 1)) == 0)
		ctx->alignment = (uint32_t)align;

	uint64_t pos = src.base + src.pos;
	ctx->data_offset = (pos + ctx->alignment - 1) & ~(uint64_t)(ctx->alignment - 1);
	free(src.buf);
	src.buf = NULL;
	/* EwokOS nfsfsd: lseek(SEEK_END)/fstat return the cached inode size, which is
	 * 0 for a freshly written file. Derive the data extent from the tensor table
	 * instead (data_offset + max(offset+nbytes)); it needs no stat and is exact
	 * for the sanity check below. Tensor reads use SEEK_SET, which nfsfsd handles. */
	ctx->file_size = ctx->data_offset + max_end;
	if (ctx->data_offset > ctx->file_size)
		goto fail;
	ctx->str_arena = src.str_arena;
	src.str_arena = NULL;
	return ctx;

fail:
	free(src.buf);
	str_arena_free(src.str_arena);
	gguf_close(ctx);
	return NULL;
}

void gguf_close(gguf_context *ctx)
{
	if (!ctx)
		return;
	if (ctx->kv) {
		for (uint64_t i = 0; i < ctx->n_kv; i++)
			kv_free(&ctx->kv[i]);
		free(ctx->kv);
	}
	if (ctx->tensors)
		free(ctx->tensors);
	str_arena_free((gguf_strblk *)ctx->str_arena);
	if (ctx->fp)
		fclose(ctx->fp);
	free(ctx);
}

const gguf_kv *gguf_kv_find(const gguf_context *ctx, const char *key)
{
	for (uint64_t i = 0; i < ctx->n_kv; i++) {
		if (strcmp(ctx->kv[i].key, key) == 0)
			return &ctx->kv[i];
	}
	return NULL;
}

const char *gguf_str(const gguf_context *ctx, const char *key)
{
	const gguf_kv *kv = gguf_kv_find(ctx, key);
	if (kv && kv->type == GGUF_TYPE_STRING)
		return kv->v.str;
	return NULL;
}

int gguf_u64(const gguf_context *ctx, const char *key, uint64_t *out)
{
	const gguf_kv *kv = gguf_kv_find(ctx, key);
	if (!kv)
		return 0;
	switch (kv->type) {
	case GGUF_TYPE_UINT8:   *out = kv->v.u8;  return 1;
	case GGUF_TYPE_INT8:    *out = (uint64_t)kv->v.i8;  return 1;
	case GGUF_TYPE_UINT16:  *out = kv->v.u16; return 1;
	case GGUF_TYPE_INT16:   *out = (uint64_t)kv->v.i16; return 1;
	case GGUF_TYPE_UINT32:  *out = kv->v.u32; return 1;
	case GGUF_TYPE_INT32:   *out = (uint64_t)kv->v.i32; return 1;
	case GGUF_TYPE_UINT64:  *out = kv->v.u64; return 1;
	case GGUF_TYPE_INT64:   *out = (uint64_t)kv->v.i64; return 1;
	case GGUF_TYPE_BOOL:    *out = kv->v.boolean; return 1;
	default: return 0;
	}
}

int gguf_f32(const gguf_context *ctx, const char *key, float *out)
{
	const gguf_kv *kv = gguf_kv_find(ctx, key);
	if (!kv)
		return 0;
	switch (kv->type) {
	case GGUF_TYPE_FLOAT32: *out = kv->v.f32; return 1;
	case GGUF_TYPE_FLOAT64: *out = (float)kv->v.f64; return 1;
	case GGUF_TYPE_UINT32:  *out = (float)kv->v.u32; return 1;
	case GGUF_TYPE_INT32:   *out = (float)kv->v.i32; return 1;
	case GGUF_TYPE_UINT64:  *out = (float)kv->v.u64; return 1;
	case GGUF_TYPE_INT64:   *out = (float)kv->v.i64; return 1;
	default: return 0;
	}
}

const gguf_tensor_info *gguf_tensor_find(const gguf_context *ctx, const char *name)
{
	for (uint64_t i = 0; i < ctx->n_tensors; i++) {
		if (strcmp(ctx->tensors[i].name, name) == 0)
			return &ctx->tensors[i];
	}
	return NULL;
}

uint64_t gguf_n_elements(const gguf_tensor_info *ti)
{
	uint64_t n = 1;
	for (uint32_t d = 0; d < ti->n_dims; d++)
		n *= ti->dims[d];
	return n;
}

uint64_t gguf_tensor_nbytes(const gguf_tensor_info *ti)
{
	uint32_t bs = ggml_block_size(ti->type);
	uint32_t ts = ggml_type_size(ti->type);
	if (bs == 0 || ts == 0)
		return 0;
	uint64_t n = gguf_n_elements(ti);
	return (n / bs) * ts;
}

int gguf_tensor_read(const gguf_context *ctx, const gguf_tensor_info *ti,
		     uint64_t off, void *buf, uint64_t n)
{
	struct timespec t0, t1;
	int rc;
	if (off + n > gguf_tensor_nbytes(ti))
		return -1;
	clock_gettime(CLOCK_MONOTONIC, &t0);
	if (fseeko(ctx->fp, (off_t)(ctx->data_offset + ti->offset + off), SEEK_SET))
		return -1;
	rc = fread(buf, 1, (size_t)n, ctx->fp) == (size_t)n ? 0 : -1;
	clock_gettime(CLOCK_MONOTONIC, &t1);
	gguf_read_account(n,
			  (unsigned long long)(t1.tv_sec - t0.tv_sec) * 1000000000ull +
			  (unsigned long long)(t1.tv_nsec - t0.tv_nsec));
	return rc;
}