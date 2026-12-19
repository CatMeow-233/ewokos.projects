#ifndef LLAMA_GGUF_H
#define LLAMA_GGUF_H

#include <stdint.h>
#include <stddef.h>
#include <stdio.h>

#define GGUF_MAGIC 0x46554747u /* "GGUF" little-endian */

enum gguf_type {
	GGUF_TYPE_UINT8   = 0,
	GGUF_TYPE_INT8    = 1,
	GGUF_TYPE_UINT16  = 2,
	GGUF_TYPE_INT16   = 3,
	GGUF_TYPE_UINT32  = 4,
	GGUF_TYPE_INT32   = 5,
	GGUF_TYPE_FLOAT32 = 6,
	GGUF_TYPE_BOOL    = 7,
	GGUF_TYPE_STRING  = 8,
	GGUF_TYPE_ARRAY   = 9,
	GGUF_TYPE_UINT64  = 10,
	GGUF_TYPE_INT64   = 11,
	GGUF_TYPE_FLOAT64 = 12,
	GGUF_TYPE_COUNT   = 13
};

/* ggml tensor type ids (fixed by the ggml enum; gaps are unused legacy ids) */
enum ggml_type {
	GGML_TYPE_F32     = 0,
	GGML_TYPE_F16     = 1,
	GGML_TYPE_Q4_0    = 2,
	GGML_TYPE_Q4_1    = 3,
	GGML_TYPE_Q5_0    = 6,
	GGML_TYPE_Q5_1    = 7,
	GGML_TYPE_Q8_0    = 8,
	GGML_TYPE_Q8_1    = 9,
	GGML_TYPE_Q2_K    = 10,
	GGML_TYPE_Q3_K    = 11,
	GGML_TYPE_Q4_K    = 12,
	GGML_TYPE_Q5_K    = 13,
	GGML_TYPE_Q6_K    = 14,
	GGML_TYPE_Q8_K    = 15,
	GGML_TYPE_IQ2_XXS = 16,
	GGML_TYPE_IQ2_XS  = 17,
	GGML_TYPE_IQ3_XXS = 18,
	GGML_TYPE_IQ1_S   = 19,
	GGML_TYPE_IQ4_NL  = 20,
	GGML_TYPE_IQ3_S   = 21,
	GGML_TYPE_IQ2_S   = 22,
	GGML_TYPE_IQ4_XS  = 23,
	GGML_TYPE_I8      = 24,
	GGML_TYPE_I16     = 25,
	GGML_TYPE_I32     = 26,
	GGML_TYPE_I64     = 27,
	GGML_TYPE_F64     = 28,
	GGML_TYPE_IQ1_M   = 29,
	GGML_TYPE_BF16    = 30,
	GGML_TYPE_TQ1_0   = 34,
	GGML_TYPE_TQ2_0   = 35,
	GGML_TYPE_MXFP4   = 39,
	GGML_TYPE_TABLE_SIZE = 40
};

typedef struct {
	char *key;
	uint32_t type; /* enum gguf_type */
	union {
		uint8_t u8;
		int8_t i8;
		uint16_t u16;
		int16_t i16;
		uint32_t u32;
		int32_t i32;
		float f32;
		uint8_t boolean;
		uint64_t u64;
		int64_t i64;
		double f64;
		char *str;
		struct {
			uint32_t elem_type;
			uint64_t count;
			void *data; /* char** for STRING, packed scalars otherwise */
		} arr;
	} v;
} gguf_kv;

typedef struct {
	char *name;
	uint32_t n_dims;
	uint64_t dims[4]; /* ggml ne order: dims[0] = row length */
	uint32_t type;    /* enum ggml_type */
	uint64_t offset;  /* relative to the data section */
} gguf_tensor_info;

typedef struct {
	uint32_t version;
	uint64_t n_tensors;
	uint64_t n_kv;
	gguf_kv *kv;
	gguf_tensor_info *tensors;
	uint32_t alignment;
	uint64_t data_offset;
	uint64_t file_size;
	FILE *fp;
	void *str_arena;
} gguf_context;

/* Parses header + metadata + tensor directory; tensor payloads stay on disk
 * and are read on demand via gguf_tensor_read.  NULL on any format error. */
gguf_context *gguf_open(const char *path);
void gguf_close(gguf_context *ctx);

const gguf_kv *gguf_kv_find(const gguf_context *ctx, const char *key);
const char *gguf_str(const gguf_context *ctx, const char *key);
int gguf_u64(const gguf_context *ctx, const char *key, uint64_t *out);
int gguf_f32(const gguf_context *ctx, const char *key, float *out);
const gguf_tensor_info *gguf_tensor_find(const gguf_context *ctx, const char *name);

uint64_t gguf_n_elements(const gguf_tensor_info *ti);
uint64_t gguf_tensor_nbytes(const gguf_tensor_info *ti);
int gguf_tensor_read(const gguf_context *ctx, const gguf_tensor_info *ti,
		     uint64_t off, void *buf, uint64_t n);
/* measured model-file disk traffic; callers that read the FILE* directly
 * (expert prefetch) add their own via gguf_read_account */
unsigned long long gguf_read_bytes(void);
unsigned long long gguf_read_ns(void);
void gguf_read_account(unsigned long long bytes, unsigned long long ns);

const char *ggml_type_name(uint32_t type);
uint32_t ggml_type_size(uint32_t type);  /* bytes per block */
uint32_t ggml_block_size(uint32_t type); /* elements per block */

/* Dequantizes n elements (multiple of the block size) to float.
 * Supported: F32/F16/BF16/Q4_0/Q8_0/Q4_K/Q5_K/Q6_K and the i-quants
 * IQ4_NL/IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S/IQ1_S/IQ1_M/IQ4_XS.
 * Returns 0 or -1. */
int ggml_dequantize(uint32_t type, const void *src, float *dst, uint64_t n);
float ggml_f16_to_f32(uint16_t h);
/* IQ2_S codebook for upload to the device (iq2s_gemv kernel): 1024 uint64
 * grid entries as little-endian int8 bytes, 8192 bytes.  Same storage the
 * host dequantizer reads, so device and host dequant see identical grids. */
const uint8_t *ggml_iq2s_grid(void);
/* Codebooks for the rest of the i-quant GEMV family, same byte-cast rule:
 * iq2xxs 256 uint64 (2048 B), iq2xs 512 uint64 (4096 B), iq3xxs 256 uint32
 * (1024 B), iq3s 512 uint32 (2048 B), iq1s 2048 uint64 (16384 B, shared by
 * IQ1_S and IQ1_M), ksigns_iq2xs 128 sign-mask bytes, kvalues_iq4nl 16
 * int8 codebook bytes (IQ4_XS / IQ4_NL). */
const uint8_t *ggml_iq2xxs_grid(void);
const uint8_t *ggml_iq2xs_grid(void);
const uint8_t *ggml_iq3xxs_grid(void);
const uint8_t *ggml_iq3s_grid(void);
const uint8_t *ggml_iq1s_grid(void);
const uint8_t *ggml_ksigns_iq2xs(void);
const uint8_t *ggml_kvalues_iq4nl(void);
/* quantize n floats (n % 256 == 0) to Q4_K blocks; returns bytes written */
size_t ggml_quantize_q4_K(const float *src, uint8_t *dst, int64_t n);

#endif