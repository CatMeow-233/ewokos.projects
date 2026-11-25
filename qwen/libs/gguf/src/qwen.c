#include <qwen.h>
#include <stdlib.h>
#include <string.h>
#include <stdarg.h>
#include <math.h>
#include <inttypes.h>

static int n_checks, n_fails;

static void chk(int ok, const char *fmt, ...)
{
	char buf[256];
	va_list ap;
	va_start(ap, fmt);
	vsnprintf(buf, sizeof(buf), fmt, ap);
	va_end(ap);
	n_checks++;
	if (!ok)
		n_fails++;
	printf("[%s] %s\n", ok ? " OK " : "FAIL", buf);
}

static void spec_add(qwen_tensor_spec *s, const char *name, uint32_t nd,
		     uint64_t d0, uint64_t d1)
{
	s->name = name;
	s->n_dims = nd;
	s->dims[0] = d0;
	s->dims[1] = d1;
}

int qwen3_4b_expected_tensors(qwen_tensor_spec *out, int max)
{
	static char names[QWEN3_4B_N_LAYERS][11][40];
	int n = 0;
	if (max < QWEN3_4B_N_TENSORS)
		return 0;
	spec_add(&out[n++], "token_embd.weight", 2, QWEN3_4B_N_EMBD, QWEN3_4B_N_VOCAB);
	spec_add(&out[n++], "output_norm.weight", 1, QWEN3_4B_N_EMBD, 0);
	for (int i = 0; i < QWEN3_4B_N_LAYERS; i++) {
		static const char *suf[11] = {
			"attn_norm.weight", "attn_q.weight", "attn_k.weight",
			"attn_v.weight", "attn_output.weight", "attn_q_norm.weight",
			"attn_k_norm.weight", "ffn_norm.weight", "ffn_gate.weight",
			"ffn_up.weight", "ffn_down.weight"
		};
		for (int k = 0; k < 11; k++)
			snprintf(names[i][k], sizeof(names[i][k]), "blk.%d.%s", i, suf[k]);
		uint64_t q_out = (uint64_t)QWEN3_4B_N_HEAD * QWEN3_4B_HEAD_DIM;
		uint64_t kv_out = (uint64_t)QWEN3_4B_N_HEAD_KV * QWEN3_4B_HEAD_DIM;
		spec_add(&out[n++], names[i][0],  1, QWEN3_4B_N_EMBD, 0);
		spec_add(&out[n++], names[i][1],  2, QWEN3_4B_N_EMBD, q_out);
		spec_add(&out[n++], names[i][2],  2, QWEN3_4B_N_EMBD, kv_out);
		spec_add(&out[n++], names[i][3],  2, QWEN3_4B_N_EMBD, kv_out);
		spec_add(&out[n++], names[i][4],  2, q_out, QWEN3_4B_N_EMBD);
		spec_add(&out[n++], names[i][5],  1, QWEN3_4B_HEAD_DIM, 0);
		spec_add(&out[n++], names[i][6],  1, QWEN3_4B_HEAD_DIM, 0);
		spec_add(&out[n++], names[i][7],  1, QWEN3_4B_N_EMBD, 0);
		spec_add(&out[n++], names[i][8],  2, QWEN3_4B_N_EMBD, QWEN3_4B_N_FF);
		spec_add(&out[n++], names[i][9],  2, QWEN3_4B_N_EMBD, QWEN3_4B_N_FF);
		spec_add(&out[n++], names[i][10], 2, QWEN3_4B_N_FF, QWEN3_4B_N_EMBD);
	}
	return n;
}

static int is_norm_tensor(const char *name)
{
	return strstr(name, "_norm.weight") != NULL ||
	       strcmp(name, "output_norm.weight") == 0;
}

static void check_u64(const gguf_context *ctx, const char *key, uint64_t want)
{
	uint64_t got = 0;
	int found = gguf_u64(ctx, key, &got);
	chk(found && got == want, "%s = %" PRIu64 " (want %" PRIu64 ")", key, got, want);
}

static void check_f32(const gguf_context *ctx, const char *key, float want)
{
	float got = 0;
	int found = gguf_f32(ctx, key, &got);
	float tol = want * 1e-5f;
	if (tol < 1e-12f)
		tol = 1e-12f;
	chk(found && fabsf(got - want) <= tol, "%s = %g (want %g)", key, (double)got, (double)want);
}

static void check_str(const gguf_context *ctx, const char *key, const char *want)
{
	const char *got = gguf_str(ctx, key);
	chk(got && strcmp(got, want) == 0, "%s = \"%s\" (want \"%s\")", key, got ? got : "", want);
}

static int cmp_offset(const void *a, const void *b)
{
	const gguf_tensor_info *ta = *(const gguf_tensor_info *const *)a;
	const gguf_tensor_info *tb = *(const gguf_tensor_info *const *)b;
	return ta->offset < tb->offset ? -1 : (ta->offset > tb->offset ? 1 : 0);
}

int qwen_validate(const gguf_context *ctx, int sample_blocks)
{
	n_checks = n_fails = 0;

	printf("== header ==\n");
	chk(ctx->version >= 2 && ctx->version <= 3, "GGUF version %u", ctx->version);
	chk(ctx->n_tensors == QWEN3_4B_N_TENSORS,
	    "tensor count %" PRIu64 " (want %d)", ctx->n_tensors, QWEN3_4B_N_TENSORS);

	printf("== metadata (Qwen3-4B-Instruct-2507) ==\n");
	check_str(ctx, "general.architecture", "qwen3");
	check_u64(ctx, "qwen3.block_count", QWEN3_4B_N_LAYERS);
	check_u64(ctx, "qwen3.context_length", QWEN3_4B_CTX_LEN);
	check_u64(ctx, "qwen3.embedding_length", QWEN3_4B_N_EMBD);
	check_u64(ctx, "qwen3.feed_forward_length", QWEN3_4B_N_FF);
	check_u64(ctx, "qwen3.attention.head_count", QWEN3_4B_N_HEAD);
	check_u64(ctx, "qwen3.attention.head_count_kv", QWEN3_4B_N_HEAD_KV);
	check_u64(ctx, "qwen3.attention.key_length", QWEN3_4B_HEAD_DIM);
	check_u64(ctx, "qwen3.attention.value_length", QWEN3_4B_HEAD_DIM);
	check_f32(ctx, "qwen3.rope.freq_base", QWEN3_4B_ROPE_THETA);
	check_f32(ctx, "qwen3.attention.layer_norm_rms_epsilon", QWEN3_4B_RMS_EPS);

	printf("== tokenizer ==\n");
	check_str(ctx, "tokenizer.ggml.model", "gpt2");
	const gguf_kv *toks = gguf_kv_find(ctx, "tokenizer.ggml.tokens");
	chk(toks && toks->type == GGUF_TYPE_ARRAY &&
	    toks->v.arr.elem_type == GGUF_TYPE_STRING &&
	    toks->v.arr.count == QWEN3_4B_N_VOCAB,
	    "tokenizer.ggml.tokens array count %" PRIu64 " (want %d)",
	    toks && toks->type == GGUF_TYPE_ARRAY ? toks->v.arr.count : 0, QWEN3_4B_N_VOCAB);
	/* Qwen3 never prepends BOS (chat template starts with <|im_start|>);
	 * the GGUF carries add_bos_token=false instead of a bos_token_id. */
	check_u64(ctx, "tokenizer.ggml.add_bos_token", 0);
	check_u64(ctx, "tokenizer.ggml.eos_token_id", 151645);
	const char *tmpl = gguf_str(ctx, "tokenizer.chat_template");
	chk(tmpl && tmpl[0], "tokenizer.chat_template present (%" PRIu64 " bytes)",
	    tmpl ? (uint64_t)strlen(tmpl) : 0);

	printf("== tensor set ==\n");
	static qwen_tensor_spec expect[QWEN3_4B_N_TENSORS];
	int n_expect = qwen3_4b_expected_tensors(expect, QWEN3_4B_N_TENSORS);
	int missing = 0, shape_bad = 0, norm_bad = 0;
	for (int i = 0; i < n_expect; i++) {
		const gguf_tensor_info *ti = gguf_tensor_find(ctx, expect[i].name);
		if (!ti) {
			if (missing < 8)
				chk(0, "missing tensor %s", expect[i].name);
			missing++;
			continue;
		}
		int shape_ok = ti->n_dims == expect[i].n_dims;
		for (uint32_t d = 0; shape_ok && d < ti->n_dims; d++)
			shape_ok = ti->dims[d] == expect[i].dims[d];
		if (!shape_ok) {
			if (shape_bad < 8)
				chk(0, "shape mismatch %s: [%" PRIu64 ",%" PRIu64 "] want [%" PRIu64 ",%" PRIu64 "]",
				    ti->name, ti->dims[0], ti->n_dims > 1 ? ti->dims[1] : 0,
				    expect[i].dims[0], expect[i].dims[1]);
			shape_bad++;
		}
		if (is_norm_tensor(expect[i].name) && ti->type != GGML_TYPE_F32) {
			if (norm_bad < 8)
				chk(0, "%s type %s (norms must be F32)", ti->name, ggml_type_name(ti->type));
			norm_bad++;
		}
	}
	chk(missing == 0, "all %d expected tensors present (missing %d)", n_expect, missing);
	chk(shape_bad == 0, "all shapes match config.json (%d bad)", shape_bad);
	chk(norm_bad == 0, "all norm tensors F32 (%d bad)", norm_bad);
	chk(gguf_tensor_find(ctx, "output.weight") == NULL,
	    "no output.weight (tie_word_embeddings=true, lm_head shares token_embd)");
	uint64_t extra = 0;
	for (uint64_t i = 0; i < ctx->n_tensors; i++) {
		int found = 0;
		for (int k = 0; k < n_expect && !found; k++)
			found = strcmp(ctx->tensors[i].name, expect[k].name) == 0;
		if (!found) {
			if (extra < 8)
				chk(0, "unexpected tensor %s", ctx->tensors[i].name);
			extra++;
		}
	}
	chk(extra == 0, "no unexpected tensors (%" PRIu64 " extra)", extra);

	printf("== data layout ==\n");
	const gguf_tensor_info **sorted = malloc((size_t)ctx->n_tensors * sizeof(*sorted));
	uint64_t data_sum = 0, data_sum_aligned = 0;
	int align_bad = 0, overlap_bad = 0;
	if (sorted) {
		for (uint64_t i = 0; i < ctx->n_tensors; i++)
			sorted[i] = &ctx->tensors[i];
		qsort(sorted, (size_t)ctx->n_tensors, sizeof(*sorted), cmp_offset);
		uint64_t prev_end = 0;
		for (uint64_t i = 0; i < ctx->n_tensors; i++) {
			const gguf_tensor_info *ti = sorted[i];
			uint64_t nb = gguf_tensor_nbytes(ti);
			if (ti->offset % ctx->alignment != 0)
				align_bad++;
			if (ti->offset < prev_end)
				overlap_bad++;
			prev_end = ti->offset + nb;
			data_sum += nb;
			data_sum_aligned += (nb + ctx->alignment - 1) & ~(uint64_t)(ctx->alignment - 1);
		}
		chk(align_bad == 0, "all tensor offsets aligned to %u (%d bad)", ctx->alignment, align_bad);
		chk(overlap_bad == 0, "no tensor data overlap (%d bad)", overlap_bad);
		chk(ctx->data_offset + prev_end <= ctx->file_size,
		    "data end %" PRIu64 " <= file size %" PRIu64, ctx->data_offset + prev_end, ctx->file_size);
		chk(ctx->data_offset + data_sum_aligned == ctx->file_size,
		    "file size exact: data_offset %" PRIu64 " + aligned tensor bytes %" PRIu64 " == %" PRIu64,
		    ctx->data_offset, data_sum_aligned, ctx->file_size);
		free(sorted);
	}
	printf("     data section: %" PRIu64 " bytes (%.2f GiB), alignment %u\n",
	       data_sum, (double)data_sum / (1024.0 * 1024.0 * 1024.0), ctx->alignment);

	int mix[GGML_TYPE_TABLE_SIZE];
	memset(mix, 0, sizeof(mix));
	for (uint64_t i = 0; i < ctx->n_tensors; i++)
		mix[ctx->tensors[i].type]++;
	printf("     quant mix:");
	for (int t = 0; t < GGML_TYPE_TABLE_SIZE; t++) {
		if (mix[t])
			printf(" %s=%d", ggml_type_name((uint32_t)t), mix[t]);
	}
	printf("\n");

	if (sample_blocks > 0) {
		printf("== weight sampling (%d block(s)/tensor) ==\n", sample_blocks);
		uint64_t sampled_tensors = 0, sampled_elems = 0, unsupported = 0;
		int bad_tensors = 0;
		float g_min = 1e30f, g_max = -1e30f;
		for (uint64_t i = 0; i < ctx->n_tensors; i++) {
			const gguf_tensor_info *ti = &ctx->tensors[i];
			uint32_t ts = ggml_type_size(ti->type);
			uint32_t bs = ggml_block_size(ti->type);
			uint64_t nb = gguf_tensor_nbytes(ti) / ts;
			float block[256];
			uint64_t idx[3];
			int n_idx = 0;
			uint64_t cand[3] = { 0, nb / 2, nb > 0 ? nb - 1 : 0 };
			for (int k = 0; k < 3 && n_idx < sample_blocks; k++) {
				int dup = 0;
				for (int j = 0; j < n_idx; j++)
					dup |= idx[j] == cand[k];
				if (!dup && cand[k] < nb)
					idx[n_idx++] = cand[k];
			}
			float t_min = 1e30f, t_max = -1e30f;
			double sum = 0, sumsq = 0;
			uint64_t cnt = 0;
			int bad = 0, supported = 1;
			for (int k = 0; k < n_idx; k++) {
				uint8_t raw[292];
				if (gguf_tensor_read(ctx, ti, idx[k] * ts, raw, ts)) {
					bad = 1;
					break;
				}
				if (ggml_dequantize(ti->type, raw, block, bs)) {
					supported = 0;
					break;
				}
				for (uint32_t l = 0; l < bs; l++) {
					float x = block[l];
					if (!isfinite(x) || fabsf(x) > 100.0f)
						bad = 1;
					if (x < t_min) t_min = x;
					if (x > t_max) t_max = x;
					sum += x;
					sumsq += (double)x * x;
					cnt++;
				}
			}
			if (!supported) {
				unsupported++;
				continue;
			}
			sampled_tensors++;
			sampled_elems += cnt;
			if (bad) {
				bad_tensors++;
				chk(0, "sample %s: non-finite or |w|>100", ti->name);
			} else {
				double mean = cnt ? sum / (double)cnt : 0;
				double var = cnt ? sumsq / (double)cnt - mean * mean : 0;
				printf("     %-28s %-5s min %9.4f max %9.4f mean %9.5f std %8.5f\n",
				       ti->name, ggml_type_name(ti->type),
				       (double)t_min, (double)t_max, mean,
				       var > 0 ? sqrt(var) : 0);
				if (t_min < g_min) g_min = t_min;
				if (t_max > g_max) g_max = t_max;
			}
		}
		chk(bad_tensors == 0, "all sampled weights finite and |w|<=100 (%d bad tensors)", bad_tensors);
		printf("     sampled %" PRIu64 " tensors, %" PRIu64 " values, range [%g, %g]; %" PRIu64 " tensors with unsupported quant skipped\n",
		       sampled_tensors, sampled_elems, (double)g_min, (double)g_max, unsupported);
	}

	printf("== result: %d checks, %d failed ==\n", n_checks, n_fails);
	return n_fails;
}