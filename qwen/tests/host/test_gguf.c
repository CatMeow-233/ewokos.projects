#include <gguf.h>
#include <qwen.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <inttypes.h>

static int n_pass, n_fail;

#define CHECK(cond, ...) do { \
	if (cond) { n_pass++; } \
	else { n_fail++; printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } \
} while (0)

#define CHECK_FEQ(a, b, tol) CHECK(fabsf((a) - (b)) <= (tol), "%g != %g", (double)(a), (double)(b))

static const char *TMP = "test_gguf_tmp.gguf";

static void wr_u32(FILE *f, uint32_t v) { fwrite(&v, 4, 1, f); }
static void wr_u64(FILE *f, uint64_t v) { fwrite(&v, 8, 1, f); }
static void wr_str(FILE *f, const char *s)
{
	uint64_t len = strlen(s);
	wr_u64(f, len);
	fwrite(s, 1, len, f);
}
static void wr_kv_str(FILE *f, const char *k, const char *v)
{
	wr_str(f, k); wr_u32(f, GGUF_TYPE_STRING); wr_str(f, v);
}
static void wr_kv_u32(FILE *f, const char *k, uint32_t v)
{
	wr_str(f, k); wr_u32(f, GGUF_TYPE_UINT32); wr_u32(f, v);
}
static void wr_tensor_info(FILE *f, const char *name, uint32_t nd,
			   uint64_t d0, uint64_t d1, uint32_t type, uint64_t off)
{
	wr_str(f, name);
	wr_u32(f, nd);
	wr_u64(f, d0);
	if (nd > 1) wr_u64(f, d1);
	wr_u32(f, type);
	wr_u64(f, off);
}
static void pad32(FILE *f)
{
	long pos = ftell(f);
	while (pos % 32) { fputc(0, f); pos++; }
}

/* tensor payloads */
static const float f32_data[8] = { 1, 2, 3, 4, 5, 6, 7, 8 };
static const uint16_t f16_data[8] = {
	0x3C00, 0xC000, 0x3800, 0x0000, 0x4100, 0xB400, 0x7BFF, 0x0001
};
static const float f16_expect[8] = {
	1.0f, -2.0f, 0.5f, 0.0f, 2.5f, -0.25f, 65504.0f, 5.9604644775390625e-8f
};

static void fill_q4_k(uint8_t *b, float d, float dmin, const uint8_t *scales, uint8_t qs_val)
{
	uint16_t hd, hm;
	/* exact f16 encodings for the test scales */
	if (d == 1.0f) hd = 0x3C00; else hd = 0;
	if (dmin == 0.0f) hm = 0x0000; else if (dmin == 1.0f) hm = 0x3C00; else hm = 0;
	memcpy(b, &hd, 2);
	memcpy(b + 2, &hm, 2);
	memcpy(b + 4, scales, 12);
	memset(b + 16, qs_val, 128);
}

static void fill_q6_k(uint8_t *b)
{
	memset(b, 0, 210);
	for (int l = 0; l < 32; l++) {
		b[l] = 0x21;
		b[l + 32] = 0x43;
		b[l + 64] = 0x21;
		b[l + 96] = 0x43;
	}
	memset(b + 192, 1, 16); /* scales = 1 */
	uint16_t d = 0x3C00;
	memcpy(b + 208, &d, 2);
}

static void build_file(void)
{
	FILE *f = fopen(TMP, "wb");
	CHECK(f != NULL, "open tmp");
	if (!f) exit(1);

	uint64_t n_kv = 13, n_tensors = 6;
	wr_u32(f, GGUF_MAGIC);
	wr_u32(f, 3);
	wr_u64(f, n_tensors);
	wr_u64(f, n_kv);

	wr_kv_str(f, "general.architecture", "qwen3-test");
	wr_kv_u32(f, "general.alignment", 32);
	wr_str(f, "test.u8"); wr_u32(f, GGUF_TYPE_UINT8); fputc(200, f);
	wr_str(f, "test.i32"); wr_u32(f, GGUF_TYPE_INT32); wr_u32(f, (uint32_t)-12345);
	wr_str(f, "test.u64"); wr_u32(f, GGUF_TYPE_UINT64); wr_u64(f, 0x123456789ABCDEF0ULL);
	wr_str(f, "test.f32"); wr_u32(f, GGUF_TYPE_FLOAT32); float fv = 2.5f; fwrite(&fv, 4, 1, f);
	wr_str(f, "test.f64"); wr_u32(f, GGUF_TYPE_FLOAT64); double dv = 1.25; fwrite(&dv, 8, 1, f);
	wr_str(f, "test.bool"); wr_u32(f, GGUF_TYPE_BOOL); fputc(1, f);
	wr_kv_str(f, "test.str", "hello gguf");
	wr_str(f, "test.arr_u32"); wr_u32(f, GGUF_TYPE_ARRAY);
	wr_u32(f, GGUF_TYPE_UINT32); wr_u64(f, 3);
	wr_u32(f, 10); wr_u32(f, 20); wr_u32(f, 30);
	wr_str(f, "test.arr_str"); wr_u32(f, GGUF_TYPE_ARRAY);
	wr_u32(f, GGUF_TYPE_STRING); wr_u64(f, 2);
	wr_str(f, "alpha"); wr_str(f, "beta");
	wr_str(f, "test.arr_f32"); wr_u32(f, GGUF_TYPE_ARRAY);
	wr_u32(f, GGUF_TYPE_FLOAT32); wr_u64(f, 2);
	float av[2] = { 0.5f, -0.25f }; fwrite(av, 4, 2, f);
	wr_str(f, "test.empty"); wr_u32(f, GGUF_TYPE_ARRAY);
	wr_u32(f, GGUF_TYPE_UINT8); wr_u64(f, 0);

	/* data layout: f32(32B) q4k(288B) q6k(210B->224) q80(34B->64) q40(18B->32) f16(16B->32) */
	uint64_t off_f32 = 0;
	uint64_t off_q4k = 32;
	uint64_t off_q6k = 32 + 288;
	uint64_t off_q80 = 32 + 288 + 224;
	uint64_t off_q40 = 32 + 288 + 224 + 64;
	uint64_t off_f16 = 32 + 288 + 224 + 64 + 32;
	wr_tensor_info(f, "t.f32", 2, 4, 2, GGML_TYPE_F32, off_f32);
	wr_tensor_info(f, "t.q4k", 1, 512, 0, GGML_TYPE_Q4_K, off_q4k);
	wr_tensor_info(f, "t.q6k", 1, 256, 0, GGML_TYPE_Q6_K, off_q6k);
	wr_tensor_info(f, "t.q80", 1, 32, 0, GGML_TYPE_Q8_0, off_q80);
	wr_tensor_info(f, "t.q40", 1, 32, 0, GGML_TYPE_Q4_0, off_q40);
	wr_tensor_info(f, "t.f16", 1, 8, 0, GGML_TYPE_F16, off_f16);
	pad32(f);

	fwrite(f32_data, 4, 8, f);
	pad32(f);
	uint8_t q4k[288];
	const uint8_t sc1[12] = { 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1 };
	const uint8_t sc2[12] = { 2, 2, 2, 2, 3, 3, 3, 3, 0x32, 0x32, 0x32, 0x32 };
	fill_q4_k(q4k, 1.0f, 0.0f, sc1, 0x21);
	fill_q4_k(q4k + 144, 1.0f, 1.0f, sc2, 0x21);
	fwrite(q4k, 1, 288, f);
	pad32(f);
	uint8_t q6k[210];
	fill_q6_k(q6k);
	fwrite(q6k, 1, 210, f);
	pad32(f);
	uint8_t q80[34];
	uint16_t d80 = 0x3800; /* 0.5 */
	memcpy(q80, &d80, 2);
	for (int i = 0; i < 32; i++) q80[2 + i] = (uint8_t)(int8_t)(i - 16);
	fwrite(q80, 1, 34, f);
	pad32(f);
	uint8_t q40[18];
	uint16_t d40 = 0x3C00;
	memcpy(q40, &d40, 2);
	memset(q40 + 2, 0x21, 16);
	fwrite(q40, 1, 18, f);
	pad32(f);
	fwrite(f16_data, 2, 8, f);
	pad32(f);
	fclose(f);
}

static void test_parse(void)
{
	gguf_context *ctx = gguf_open(TMP);
	CHECK(ctx != NULL, "gguf_open");
	if (!ctx) return;
	CHECK(ctx->version == 3, "version %u", ctx->version);
	CHECK(ctx->n_kv == 13, "n_kv %" PRIu64, ctx->n_kv);
	CHECK(ctx->n_tensors == 6, "n_tensors %" PRIu64, ctx->n_tensors);
	CHECK(ctx->alignment == 32, "alignment %u", ctx->alignment);
	CHECK(ctx->data_offset % 32 == 0, "data_offset aligned");

	CHECK(strcmp(gguf_str(ctx, "general.architecture"), "qwen3-test") == 0, "arch str");
	CHECK(strcmp(gguf_str(ctx, "test.str"), "hello gguf") == 0, "str kv");
	uint64_t u = 0;
	CHECK(gguf_u64(ctx, "test.u8", &u) && u == 200, "u8");
	CHECK(gguf_u64(ctx, "test.i32", &u) && (int64_t)u == -12345, "i32 coerce");
	CHECK(gguf_u64(ctx, "test.u64", &u) && u == 0x123456789ABCDEF0ULL, "u64");
	CHECK(gguf_u64(ctx, "test.bool", &u) && u == 1, "bool");
	CHECK(gguf_u64(ctx, "general.alignment", &u) && u == 32, "alignment kv");
	float fl = 0;
	CHECK(gguf_f32(ctx, "test.f32", &fl) && fl == 2.5f, "f32");
	CHECK(gguf_f32(ctx, "test.f64", &fl) && fl == 1.25f, "f64 coerce");
	CHECK(gguf_str(ctx, "test.u8") == NULL, "type mismatch returns NULL");
	CHECK(gguf_kv_find(ctx, "no.such.key") == NULL, "missing key");

	const gguf_kv *arr = gguf_kv_find(ctx, "test.arr_u32");
	CHECK(arr && arr->type == GGUF_TYPE_ARRAY && arr->v.arr.count == 3, "arr_u32 hdr");
	if (arr) {
		uint32_t *d = (uint32_t *)arr->v.arr.data;
		CHECK(d[0] == 10 && d[1] == 20 && d[2] == 30, "arr_u32 data");
	}
	arr = gguf_kv_find(ctx, "test.arr_str");
	CHECK(arr && arr->v.arr.count == 2, "arr_str hdr");
	if (arr) {
		char **s = (char **)arr->v.arr.data;
		CHECK(strcmp(s[0], "alpha") == 0 && strcmp(s[1], "beta") == 0, "arr_str data");
	}
	arr = gguf_kv_find(ctx, "test.arr_f32");
	CHECK(arr && arr->v.arr.count == 2, "arr_f32 hdr");
	if (arr) {
		float *d = (float *)arr->v.arr.data;
		CHECK(d[0] == 0.5f && d[1] == -0.25f, "arr_f32 data");
	}
	arr = gguf_kv_find(ctx, "test.empty");
	CHECK(arr && arr->v.arr.count == 0, "empty arr");

	const gguf_tensor_info *ti = gguf_tensor_find(ctx, "t.f32");
	CHECK(ti && ti->n_dims == 2 && ti->dims[0] == 4 && ti->dims[1] == 2, "f32 dims");
	CHECK(ti && ti->type == GGML_TYPE_F32 && gguf_tensor_nbytes(ti) == 32, "f32 nbytes");
	CHECK(gguf_n_elements(ti) == 8, "n_elements");
	ti = gguf_tensor_find(ctx, "t.q4k");
	CHECK(ti && gguf_tensor_nbytes(ti) == 288, "q4k nbytes 512/256*144");
	ti = gguf_tensor_find(ctx, "t.q6k");
	CHECK(ti && gguf_tensor_nbytes(ti) == 210, "q6k nbytes");
	CHECK(gguf_tensor_find(ctx, "t.nope") == NULL, "missing tensor");

	/* tensor data reads */
	float buf[512];
	ti = gguf_tensor_find(ctx, "t.f32");
	CHECK(gguf_tensor_read(ctx, ti, 0, buf, 32) == 0, "read f32");
	for (int i = 0; i < 8; i++)
		CHECK_FEQ(buf[i], f32_data[i], 0);
	CHECK(gguf_tensor_read(ctx, ti, 0, buf, 36) != 0, "overread rejected");

	ti = gguf_tensor_find(ctx, "t.f16");
	uint16_t h[8];
	CHECK(gguf_tensor_read(ctx, ti, 0, h, 16) == 0, "read f16");
	CHECK(ggml_dequantize(GGML_TYPE_F16, h, buf, 8) == 0, "deq f16");
	for (int i = 0; i < 8; i++)
		CHECK_FEQ(buf[i], f16_expect[i], 1e-12f);

	ti = gguf_tensor_find(ctx, "t.q4k");
	uint8_t raw[288];
	CHECK(gguf_tensor_read(ctx, ti, 0, raw, 288) == 0, "read q4k");
	CHECK(ggml_dequantize(GGML_TYPE_Q4_K, raw, buf, 512) == 0, "deq q4k");
	for (int j = 0; j < 8; j++) {
		float want = (j & 1) ? 2.0f : 1.0f;
		for (int l = 0; l < 32; l++)
			CHECK_FEQ(buf[j * 32 + l], want, 1e-6f);
	}
	for (int j = 0; j < 8; j++) {
		float want = (j & 1) ? 1.0f : -1.0f; /* d=1, min=1, sc=2, m=3 */
		for (int l = 0; l < 32; l++)
			CHECK_FEQ(buf[256 + j * 32 + l], want, 1e-6f);
	}

	ti = gguf_tensor_find(ctx, "t.q6k");
	CHECK(gguf_tensor_read(ctx, ti, 0, raw, 210) == 0, "read q6k");
	CHECK(ggml_dequantize(GGML_TYPE_Q6_K, raw, buf, 256) == 0, "deq q6k");
	for (int n = 0; n < 256; n += 128) {
		for (int l = 0; l < 32; l++) {
			CHECK_FEQ(buf[n + l], -31.0f, 1e-6f);
			CHECK_FEQ(buf[n + l + 32], -29.0f, 1e-6f);
			CHECK_FEQ(buf[n + l + 64], -30.0f, 1e-6f);
			CHECK_FEQ(buf[n + l + 96], -28.0f, 1e-6f);
		}
	}

	ti = gguf_tensor_find(ctx, "t.q80");
	CHECK(gguf_tensor_read(ctx, ti, 0, raw, 34) == 0, "read q80");
	CHECK(ggml_dequantize(GGML_TYPE_Q8_0, raw, buf, 32) == 0, "deq q80");
	for (int i = 0; i < 32; i++)
		CHECK_FEQ(buf[i], 0.5f * (i - 16), 1e-6f);

	ti = gguf_tensor_find(ctx, "t.q40");
	CHECK(gguf_tensor_read(ctx, ti, 0, raw, 18) == 0, "read q40");
	CHECK(ggml_dequantize(GGML_TYPE_Q4_0, raw, buf, 32) == 0, "deq q40");
	for (int l = 0; l < 16; l++) {
		CHECK_FEQ(buf[l], -7.0f, 1e-6f);
		CHECK_FEQ(buf[l + 16], -6.0f, 1e-6f);
	}

	CHECK(ggml_dequantize(GGML_TYPE_Q5_K, raw, buf, 256) == -1, "unsupported type rejected");
	CHECK(ggml_dequantize(GGML_TYPE_Q4_K, raw, buf, 100) == -1, "non-multiple n rejected");

	gguf_close(ctx);
}

static void test_negative(void)
{
	FILE *f = fopen(TMP, "rb");
	CHECK(f != NULL, "reopen");
	if (!f) return;
	uint32_t magic;
	size_t got = fread(&magic, 4, 1, f);
	fclose(f);
	CHECK(got == 1 && magic == GGUF_MAGIC, "magic on disk");

	f = fopen("test_gguf_bad.gguf", "wb");
	wr_u32(f, 0xDEADBEEF);
	fclose(f);
	CHECK(gguf_open("test_gguf_bad.gguf") == NULL, "bad magic rejected");
	remove("test_gguf_bad.gguf");

	f = fopen("test_gguf_trunc.gguf", "wb");
	wr_u32(f, GGUF_MAGIC);
	wr_u32(f, 3);
	fclose(f);
	CHECK(gguf_open("test_gguf_trunc.gguf") == NULL, "truncated rejected");
	remove("test_gguf_trunc.gguf");

	CHECK(gguf_open("test_gguf_nonexistent.gguf") == NULL, "missing file rejected");
}

static void test_spec(void)
{
	static qwen_tensor_spec spec[QWEN3_4B_N_TENSORS];
	int n = qwen3_4b_expected_tensors(spec, QWEN3_4B_N_TENSORS);
	CHECK(n == 398, "expected tensor count %d", n);
	CHECK(strcmp(spec[0].name, "token_embd.weight") == 0 &&
	      spec[0].dims[0] == 2560 && spec[0].dims[1] == 151936, "token_embd spec");
	CHECK(strcmp(spec[1].name, "output_norm.weight") == 0 && spec[1].n_dims == 1, "output_norm spec");
	/* blk.0 starts at index 2 */
	CHECK(strcmp(spec[2].name, "blk.0.attn_norm.weight") == 0, "blk0 attn_norm name");
	CHECK(strcmp(spec[3].name, "blk.0.attn_q.weight") == 0 &&
	      spec[3].dims[0] == 2560 && spec[3].dims[1] == 4096, "attn_q [2560,4096]");
	CHECK(strcmp(spec[4].name, "blk.0.attn_k.weight") == 0 &&
	      spec[4].dims[1] == 1024, "attn_k [2560,1024]");
	CHECK(strcmp(spec[6].name, "blk.0.attn_output.weight") == 0 &&
	      spec[6].dims[0] == 4096 && spec[6].dims[1] == 2560, "attn_output [4096,2560]");
	CHECK(strcmp(spec[7].name, "blk.0.attn_q_norm.weight") == 0 &&
	      spec[7].n_dims == 1 && spec[7].dims[0] == 128, "q_norm [128]");
	CHECK(strcmp(spec[12].name, "blk.0.ffn_down.weight") == 0 &&
	      spec[12].dims[0] == 9728 && spec[12].dims[1] == 2560, "ffn_down [9728,2560]");
	CHECK(strcmp(spec[397].name, "blk.35.ffn_down.weight") == 0, "last tensor name");
	CHECK(qwen3_4b_expected_tensors(spec, 10) == 0, "max guard");

	/* validator must reject a non-Qwen3-4B file */
	gguf_context *ctx = gguf_open(TMP);
	if (ctx) {
		int fails = qwen_validate(ctx, 0);
		CHECK(fails > 0, "validator rejects synthetic file (%d fails)", fails);
		gguf_close(ctx);
	}
}

int main(void)
{
	build_file();
	test_parse();
	test_negative();
	test_spec();
	remove(TMP);
	printf("test_gguf: %d passed, %d failed\n", n_pass, n_fail);
	return n_fail ? 1 : 0;
}