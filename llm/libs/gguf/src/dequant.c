#include <gguf.h>
#include <string.h>
#include "iquant.h"

float ggml_f16_to_f32(uint16_t h)
{
	uint32_t sign = (uint32_t)(h >> 15) & 1;
	uint32_t exp = (h >> 10) & 0x1f;
	uint32_t man = h & 0x3ff;
	uint32_t out;
	if (exp == 0) {
		if (man == 0) {
			out = sign << 31;
		} else {
			exp = 127 - 15 + 1;
			while ((man & 0x400) == 0) {
				man <<= 1;
				exp--;
			}
			man &= 0x3ff;
			out = (sign << 31) | (exp << 23) | (man << 13);
		}
	} else if (exp == 31) {
		out = (sign << 31) | 0x7f800000u | (man << 13);
	} else {
		out = (sign << 31) | ((exp - 15 + 127) << 23) | (man << 13);
	}
	float f;
	memcpy(&f, &out, 4);
	return f;
}

static float bggml_f16_to_f32(uint16_t b)
{
	uint32_t bits = (uint32_t)b << 16;
	float f;
	memcpy(&f, &bits, 4);
	return f;
}

static uint16_t rd16(const uint8_t *p)
{
	return (uint16_t)(p[0] | (p[1] << 8));
}

/* Q4_K: 144-byte super-block of 256 weights = f16 d + f16 dmin + 12 bytes of
 * 6-bit packed scales/mins + 128 bytes of 4-bit quants (8 sub-blocks of 32). */
static void deq_q4_k(const uint8_t *b, float *y)
{
	float d = ggml_f16_to_f32(rd16(b));
	float min = ggml_f16_to_f32(rd16(b + 2));
	const uint8_t *sc = b + 4;
	const uint8_t *q = b + 16;
	for (int j = 0; j < 8; j++) {
		uint32_t s, m;
		if (j < 4) {
			s = sc[j] & 63;
			m = sc[j + 4] & 63;
		} else {
			s = (sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4);
			m = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4);
		}
		float ds = d * (float)s;
		float mm = min * (float)m;
		for (int l = 0; l < 32; l++) {
			uint8_t byte = q[(j / 2) * 32 + l];
			uint32_t v = (j & 1) ? (byte >> 4) : (byte & 0xF);
			y[j * 32 + l] = ds * (float)v - mm;
		}
	}
}

/* Q5_K: 176-byte super-block: Q4_K scales/mins, 32 high-bit bytes,
 * then 128 low-nibble bytes. */
static void deq_q5_k(const uint8_t *b, float *y)
{
	float d = ggml_f16_to_f32(rd16(b));
	float min = ggml_f16_to_f32(rd16(b + 2));
	const uint8_t *sc = b + 4;
	const uint8_t *qh = b + 16;
	const uint8_t *ql = b + 48;
	for (int j = 0; j < 8; j++) {
		uint32_t s, m;
		if (j < 4) {
			s = sc[j] & 63;
			m = sc[j + 4] & 63;
		} else {
			s = (sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4);
			m = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4);
		}
		float ds = d * (float)s;
		float mm = min * (float)m;
		for (int l = 0; l < 32; l++) {
			uint8_t byte = ql[(j / 2) * 32 + l];
			uint32_t v = (j & 1) ? (byte >> 4) : (byte & 0xF);
			v |= ((qh[l] >> j) & 1) << 4;
			y[j * 32 + l] = ds * (float)v - mm;
		}
	}
}

/* Q6_K: 210-byte super-block of 256 weights = 128 bytes low nibbles + 64 bytes
 * high 2-bit pairs + 16 int8 scales + f16 d. */
static void deq_q6_k(const uint8_t *b, float *y)
{
	const uint8_t *ql = b;
	const uint8_t *qh = b + 128;
	const int8_t *sc = (const int8_t *)(b + 192);
	float d = ggml_f16_to_f32(rd16(b + 208));
	for (int n = 0; n < 256; n += 128) {
		for (int l = 0; l < 32; l++) {
			int is = l / 16;
			int q1 = (int)((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
			int q2 = (int)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
			int q3 = (int)((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
			int q4 = (int)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
			y[l]      = d * (float)sc[is]     * (float)q1;
			y[l + 32] = d * (float)sc[is + 2] * (float)q2;
			y[l + 64] = d * (float)sc[is + 4] * (float)q3;
			y[l + 96] = d * (float)sc[is + 6] * (float)q4;
		}
		y += 128;
		ql += 64;
		qh += 32;
		sc += 8;
	}
}

static void deq_q8_0(const uint8_t *b, float *y)
{
	float d = ggml_f16_to_f32(rd16(b));
	const int8_t *q = (const int8_t *)(b + 2);
	for (int l = 0; l < 32; l++)
		y[l] = d * (float)q[l];
}

static void deq_q4_0(const uint8_t *b, float *y)
{
	float d = ggml_f16_to_f32(rd16(b));
	const uint8_t *q = b + 2;
	for (int l = 0; l < 16; l++) {
		y[l]      = d * (float)((int)(q[l] & 0xF) - 8);
		y[l + 16] = d * (float)((int)(q[l] >> 4) - 8);
	}
}

static void deq_q4_1(const uint8_t *p, float *y)
{
	float d = ggml_f16_to_f32(rd16(p));
	float m = ggml_f16_to_f32(rd16(p + 2));
	const uint8_t *q = p + 4;
	for (int l = 0; l < 16; l++) {
		y[l]      = d * (float)(q[l] & 0xF) + m;
		y[l + 16] = d * (float)(q[l] >> 4) + m;
	}
}

int ggml_dequantize(uint32_t type, const void *src, float *dst, uint64_t n)
{
	const uint8_t *p = (const uint8_t *)src;
	uint32_t bs = ggml_block_size(type);
	uint32_t ts = ggml_type_size(type);
	if (bs == 0 || ts == 0 || n % bs != 0)
		return -1;
	uint64_t nb = n / bs;
	switch (type) {
	case GGML_TYPE_F32:
		memcpy(dst, src, (size_t)(n * 4));
		return 0;
	case GGML_TYPE_F16:
		for (uint64_t i = 0; i < n; i++)
			dst[i] = ggml_f16_to_f32(rd16(p + i * 2));
		return 0;
	case GGML_TYPE_BF16:
		for (uint64_t i = 0; i < n; i++)
			dst[i] = bggml_f16_to_f32(rd16(p + i * 2));
		return 0;
	case GGML_TYPE_Q4_0:
		for (uint64_t i = 0; i < nb; i++)
			deq_q4_0(p + i * ts, dst + i * bs);
		return 0;
	case GGML_TYPE_Q4_1:
		for (uint64_t i = 0; i < nb; i++)
			deq_q4_1(p + i * ts, dst + i * bs);
		return 0;
	case GGML_TYPE_Q8_0:
		for (uint64_t i = 0; i < nb; i++)
			deq_q8_0(p + i * ts, dst + i * bs);
		return 0;
	case GGML_TYPE_Q4_K:
		for (uint64_t i = 0; i < nb; i++)
			deq_q4_k(p + i * ts, dst + i * bs);
		return 0;
	case GGML_TYPE_Q5_K:
		for (uint64_t i = 0; i < nb; i++)
			deq_q5_k(p + i * ts, dst + i * bs);
		return 0;
	case GGML_TYPE_Q6_K:
		for (uint64_t i = 0; i < nb; i++)
			deq_q6_k(p + i * ts, dst + i * bs);
		return 0;
	case GGML_TYPE_IQ4_NL:
		deq_iq4_nl(p, dst, n);
		return 0;
	case GGML_TYPE_IQ2_XXS:
		deq_iq2_xxs(p, dst, n);
		return 0;
	case GGML_TYPE_IQ2_XS:
		deq_iq2_xs(p, dst, n);
		return 0;
	case GGML_TYPE_IQ2_S:
		deq_iq2_s(p, dst, n);
		return 0;
	case GGML_TYPE_IQ3_XXS:
		deq_iq3_xxs(p, dst, n);
		return 0;
	case GGML_TYPE_IQ3_S:
		deq_iq3_s(p, dst, n);
		return 0;
	case GGML_TYPE_IQ1_S:
		deq_iq1_s(p, dst, n);
		return 0;
	case GGML_TYPE_IQ1_M:
		deq_iq1_m(p, dst, n);
		return 0;
	case GGML_TYPE_IQ4_XS:
		deq_iq4_xs(p, dst, n);
		return 0;
	default:
		return -1;
	}
}