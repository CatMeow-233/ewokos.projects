#ifndef IQUANT_H
#define IQUANT_H

#include <stdint.h>

/* i-quant dequantizers: src holds n weights in canonical GGML blocks
 * (256-weight super-blocks, IQ4_NL 32-weight blocks), dst receives n
 * floats.  n must be a multiple of the block size.  Codebooks live in
 * iquant.c; the arithmetic matches the llama.cpp reference order. */
void deq_iq2_xxs(const uint8_t *src, float *dst, uint64_t n);
void deq_iq2_xs(const uint8_t *src, float *dst, uint64_t n);
void deq_iq2_s(const uint8_t *src, float *dst, uint64_t n);
void deq_iq3_xxs(const uint8_t *src, float *dst, uint64_t n);
void deq_iq3_s(const uint8_t *src, float *dst, uint64_t n);
void deq_iq1_s(const uint8_t *src, float *dst, uint64_t n);
void deq_iq1_m(const uint8_t *src, float *dst, uint64_t n);
void deq_iq4_nl(const uint8_t *src, float *dst, uint64_t n);
void deq_iq4_xs(const uint8_t *src, float *dst, uint64_t n);

#endif