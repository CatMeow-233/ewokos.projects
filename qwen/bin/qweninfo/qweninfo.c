#include <gguf.h>
#include <qwen.h>
#include <stdlib.h>
#include <string.h>
#include <inttypes.h>

static void usage(const char *prog)
{
	printf("usage: %s <model.gguf> [--kv] [--tensors] [--no-sample] [--sample N]\n", prog);
	printf("  validates a GGUF against the Qwen3-4B-Instruct-2507 spec\n");
	printf("  --kv         dump metadata keys (tokenizer arrays summarized)\n");
	printf("  --tensors    dump the tensor directory table\n");
	printf("  --no-sample  skip dequantized weight sampling\n");
	printf("  --sample N   sample N blocks per tensor (default 3: first/mid/last)\n");
}

static void dump_kv(const gguf_context *ctx)
{
	printf("== metadata (%" PRIu64 " keys) ==\n", ctx->n_kv);
	for (uint64_t i = 0; i < ctx->n_kv; i++) {
		const gguf_kv *kv = &ctx->kv[i];
		printf("  %-44s ", kv->key);
		switch (kv->type) {
		case GGUF_TYPE_UINT8:   printf("u8   %u", kv->v.u8); break;
		case GGUF_TYPE_INT8:    printf("i8   %d", kv->v.i8); break;
		case GGUF_TYPE_UINT16:  printf("u16  %u", kv->v.u16); break;
		case GGUF_TYPE_INT16:   printf("i16  %d", kv->v.i16); break;
		case GGUF_TYPE_UINT32:  printf("u32  %u", kv->v.u32); break;
		case GGUF_TYPE_INT32:   printf("i32  %d", kv->v.i32); break;
		case GGUF_TYPE_FLOAT32: printf("f32  %g", (double)kv->v.f32); break;
		case GGUF_TYPE_BOOL:    printf("bool %s", kv->v.boolean ? "true" : "false"); break;
		case GGUF_TYPE_UINT64:  printf("u64  %" PRIu64, kv->v.u64); break;
		case GGUF_TYPE_INT64:   printf("i64  %" PRId64, kv->v.i64); break;
		case GGUF_TYPE_FLOAT64: printf("f64  %g", kv->v.f64); break;
		case GGUF_TYPE_STRING: {
			size_t len = strlen(kv->v.str);
			if (len > 72)
				printf("str  \"%.72s...\" (%" PRIu64 " bytes)", kv->v.str, (uint64_t)len);
			else
				printf("str  \"%s\"", kv->v.str);
			break;
		}
		case GGUF_TYPE_ARRAY:
			printf("arr[%u] x %" PRIu64, kv->v.arr.elem_type, kv->v.arr.count);
			if (kv->v.arr.elem_type == GGUF_TYPE_STRING && kv->v.arr.count > 0) {
				char **sa = (char **)kv->v.arr.data;
				printf(" first: \"%.32s\"", sa[0]);
			}
			break;
		default: printf("?"); break;
		}
		printf("\n");
	}
}

static void dump_tensors(const gguf_context *ctx)
{
	printf("== tensors (%" PRIu64 ") ==\n", ctx->n_tensors);
	printf("  %-30s %-6s %-22s %12s %12s\n", "name", "type", "dims", "offset", "bytes");
	for (uint64_t i = 0; i < ctx->n_tensors; i++) {
		const gguf_tensor_info *ti = &ctx->tensors[i];
		char dims[32];
		int off = snprintf(dims, sizeof(dims), "[%" PRIu64, ti->dims[0]);
		for (uint32_t d = 1; d < ti->n_dims; d++)
			off += snprintf(dims + off, sizeof(dims) - (size_t)off, ",%" PRIu64, ti->dims[d]);
		snprintf(dims + off, sizeof(dims) - (size_t)off, "]");
		printf("  %-30s %-6s %-22s %12" PRIu64 " %12" PRIu64 "\n",
		       ti->name, ggml_type_name(ti->type), dims, ti->offset, gguf_tensor_nbytes(ti));
	}
}

int main(int argc, char **argv)
{
	const char *path = NULL;
	int do_kv = 0, do_tensors = 0, sample = 3;
	for (int i = 1; i < argc; i++) {
		if (strcmp(argv[i], "--kv") == 0) {
			do_kv = 1;
		} else if (strcmp(argv[i], "--tensors") == 0) {
			do_tensors = 1;
		} else if (strcmp(argv[i], "--no-sample") == 0) {
			sample = 0;
		} else if (strcmp(argv[i], "--sample") == 0 && i + 1 < argc) {
			sample = atoi(argv[++i]);
			if (sample < 1 || sample > 3)
				sample = 3;
		} else if (argv[i][0] != '-' && !path) {
			path = argv[i];
		} else {
			usage(argv[0]);
			return 1;
		}
	}
	if (!path) {
		usage(argv[0]);
		return 1;
	}

	gguf_context *ctx = gguf_open(path);
	if (!ctx) {
		printf("qweninfo: cannot parse GGUF: %s\n", path);
		return 1;
	}
	const char *name = gguf_str(ctx, "general.name");
	printf("file: %s\n", path);
	printf("name: %s | GGUF v%u | %" PRIu64 " tensors | %" PRIu64 " metadata keys | %.2f GiB\n",
	       name ? name : "?", ctx->version, ctx->n_tensors, ctx->n_kv,
	       (double)ctx->file_size / (1024.0 * 1024.0 * 1024.0));

	if (do_kv)
		dump_kv(ctx);
	if (do_tensors)
		dump_tensors(ctx);

	int fails = qwen_validate(ctx, sample);
	gguf_close(ctx);
	printf("qweninfo: %s\n", fails ? "FAIL" : "PASS");
	return fails ? 1 : 0;
}