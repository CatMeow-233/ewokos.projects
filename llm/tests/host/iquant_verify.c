/* Stage 0 bit-exactness harness: compares the C i-quant dequantizers in
 * libs/gguf against the q4o C++ reference on deterministic random blocks.
 *
 * Build (from /Users/tony/work/ewokos/projects/llm; -ffp-contract=off on both
 * sides so neither compiler fuses multiplies/adds into FMAs):
 *
 *   B=/tmp/iquant_build && mkdir -p $B
 *   Q4O=/Users/tony/work/spark/engine
 *   cc -std=c99 -O2 -ffp-contract=off -Iinclude -c libs/gguf/src/dequant.c -o $B/dequant.o
 *   cc -std=c99 -O2 -ffp-contract=off -Iinclude -c libs/gguf/src/iquant.c  -o $B/iquant.o
 *   cc -std=c99 -O2 -ffp-contract=off -Iinclude -c libs/gguf/src/gguf.c    -o $B/gguf.o
 *   cc -std=c99 -O2 -ffp-contract=off -Iinclude -c tests/host/iquant_verify.c -o $B/iquant_verify.o
 *   clang++ -std=c++17 -O2 -ffp-contract=off -I$Q4O/include -c $Q4O/src/quant.cpp -o $B/quant_ref.o
 *   clang++ -std=c++17 -O2 -ffp-contract=off -I$Q4O/include -c $Q4O/src/gguf.cpp  -o $B/gguf_ref.o
 *   clang++ -std=c++17 -O2 -ffp-contract=off -I$Q4O/include -c tests/host/iquant_ref.cpp -o $B/iquant_ref.o
 *   clang++ -o $B/iquant_verify $B/dequant.o $B/iquant.o $B/gguf.o $B/iquant_verify.o \
 *       $B/quant_ref.o $B/gguf_ref.o $B/iquant_ref.o
 *   $B/iquant_verify
 */
#include <gguf.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Wrapper around q4o::dequantize, defined in iquant_ref.cpp. */
extern int q4o_dequantize_ref(uint32_t type, const void *src, float *dst, uint64_t n);

#define NBLOCKS 32
#define NTRIALS 4

static uint64_t lcg_state;

static void lcg_seed(uint64_t s)
{
	lcg_state = s;
}

static uint8_t lcg_byte(void)
{
	lcg_state = lcg_state * 6364136223846793005ULL + 1442695040888963407ULL;
	return (uint8_t)(lcg_state >> 33);
}

/* Force the block's f16 scale d to a finite value (exponent 0..30): random
 * bytes could make it inf/nan, which is not useful for a diff report. */
static void patch_d_finite(uint8_t *b)
{
	uint16_t h = (uint16_t)((lcg_byte() << 8) | lcg_byte());
	h = (uint16_t)((h & 0x8000u) | ((h % 31u) << 10) | (h & 0x3FFu));
	b[0] = (uint8_t)(h & 0xFF);
	b[1] = (uint8_t)(h >> 8);
}

struct iq_type {
	uint32_t type;
	const char *name;
	uint32_t bs;
	uint32_t ts;
};

static const struct iq_type types[] = {
	{ GGML_TYPE_IQ4_NL,  "IQ4_NL",  32,  18  },
	{ GGML_TYPE_IQ2_XXS, "IQ2_XXS", 256, 66  },
	{ GGML_TYPE_IQ2_XS,  "IQ2_XS",  256, 74  },
	{ GGML_TYPE_IQ2_S,   "IQ2_S",   256, 82  },
	{ GGML_TYPE_IQ3_XXS, "IQ3_XXS", 256, 98  },
	{ GGML_TYPE_IQ3_S,   "IQ3_S",   256, 110 },
	{ GGML_TYPE_IQ1_S,   "IQ1_S",   256, 50  },
	{ GGML_TYPE_IQ1_M,   "IQ1_M",   256, 56  },
	{ GGML_TYPE_IQ4_XS,  "IQ4_XS",  256, 136 },
};

int main(void)
{
	int failures = 0;
	printf("i-quant Stage 0 verification: %d blocks x %d trials per type\n",
	       NBLOCKS, NTRIALS);
	for (size_t t = 0; t < sizeof(types) / sizeof(types[0]); t++) {
		const struct iq_type *ty = &types[t];
		uint64_t n = (uint64_t)NBLOCKS * ty->bs;
		size_t nbytes = (size_t)NBLOCKS * ty->ts;
		uint8_t *blocks = malloc(nbytes);
		float *out_c = malloc((size_t)n * sizeof(float));
		float *out_ref = malloc((size_t)n * sizeof(float));
		if (!blocks || !out_c || !out_ref) {
			printf("OOM\n");
			return 1;
		}
		uint64_t mismatches = 0;
		float maxdiff = 0.0f;
		for (int trial = 0; trial < NTRIALS; trial++) {
			lcg_seed(0x5EED0000ULL + (uint64_t)t * 1000 + (uint64_t)trial);
			for (size_t i = 0; i < nbytes; i++)
				blocks[i] = lcg_byte();
			for (int b = 0; b < NBLOCKS; b++) {
				uint8_t *blk = blocks + (size_t)b * ty->ts;
				if (ty->type == GGML_TYPE_IQ1_M) {
					/* d is reassembled from the top nibbles of sc[0..3];
					 * sc[3] bit 14 becomes d's exponent bit 14. Clear it
					 * so the exponent can never reach 31 (inf/nan). */
					blk[55] &= (uint8_t)~0x40;
				} else {
					patch_d_finite(blk);
				}
			}
			memset(out_c, 0xA5, (size_t)n * sizeof(float));
			memset(out_ref, 0x5A, (size_t)n * sizeof(float));
			int rc = ggml_dequantize(ty->type, blocks, out_c, n);
			int rr = q4o_dequantize_ref(ty->type, blocks, out_ref, n);
			if (rc != 0 || rr != 0) {
				printf("%-8s dispatcher error (C=%d ref=%d)\n", ty->name, rc, rr);
				mismatches += n;
				continue;
			}
			for (uint64_t i = 0; i < n; i++) {
				if (memcmp(&out_c[i], &out_ref[i], sizeof(float)) != 0) {
					mismatches++;
					float diff = fabsf(out_c[i] - out_ref[i]);
					if (diff > maxdiff)
						maxdiff = diff;
				}
			}
		}
		if (mismatches == 0) {
			printf("%-8s PASS  bit-exact (%llu floats, max diff 0)\n",
			       ty->name, (unsigned long long)(n * NTRIALS));
		} else {
			printf("%-8s FAIL  %llu mismatched floats, max diff %g\n",
			       ty->name, (unsigned long long)mismatches, (double)maxdiff);
			failures++;
		}
		free(blocks);
		free(out_c);
		free(out_ref);
	}
	printf("%s\n", failures == 0 ? "ALL TYPES BIT-EXACT" : "VERIFICATION FAILED");
	return failures == 0 ? 0 : 1;
}