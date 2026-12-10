/*
 * llm_ext.h - EXPERIMENTAL engine extension surface (not part of the stable
 * llm.h API; may change or disappear between commits).
 *
 * The functions below live in llm/experimental/engine/llm_ext.inc, which is
 * compiled in the same translation unit as the stable engine through
 * llm/experimental/engine/llm_ext_unit.c (a "unity" TU: it #includes the
 * unmodified libs/engine/src/llm.c and then llm_ext.inc).  Experimental
 * binaries build llm_ext_unit.c INSTEAD of llm.c; stable binaries never see
 * any of this.  If the engine renames an internal these accessors rely on,
 * only the experimental build breaks, at compile time.
 *
 * All functions return 0 on success and -1 on error unless noted.  `e` must
 * be a live engine returned by llm_load (the engine is a singleton).
 */
#ifndef LLM_EXT_H
#define LLM_EXT_H

#include <stdint.h>
#include <kuda.h>
#include <llm.h>

#ifdef __cplusplus
extern "C" {
#endif

#define LLM_EXT_API_VERSION 1

/* Version the implementation was built with (== LLM_EXT_API_VERSION). */
int llm_ext_api_version(void);

/* Borrowed device handles of the loaded engine.  Valid between llm_load and
 * llm_free.  Never destroy them, never create another context while the
 * engine is loaded, and launch extra kernels only on this stream. */
int llm_ext_device(llm_engine *e, CUcontext *ctx, CUstream *stream);

/* The lm_head tensor: output.weight, or the tied token_embd.weight. */
typedef struct {
    const char *name;       /* GGUF tensor name (owned by the engine) */
    const char *arch;       /* architecture name, e.g. "llama" */
    uint32_t ggml_type;     /* type of the tensor bytes in the FILE */
    uint64_t rows;          /* vocabulary size (GGUF dims[1]) */
    uint64_t cols;          /* hidden size n_embd (GGUF dims[0]) */
    int tied;               /* 1: the head is the token embedding matrix */
    float final_softcap;    /* > 0: logits = cap * tanh(z / cap) after the head */
} llm_ext_head_info;
int llm_ext_head(llm_engine *e, llm_ext_head_info *info);

/* Rows [row0, row0 + nrows) of the head, dequantised from the GGUF bytes to
 * f32 on the host: dst[nrows * cols], row-major.  For a tied head these are
 * the raw token_embd rows (no embedding scale).  -1 when the range is out of
 * bounds or the tensor layout is not supported (e.g. gemma4). */
int llm_ext_head_rows_f32(llm_engine *e, uint64_t row0, uint64_t nrows, float *dst);

/* Run the transformer trunk for token `tok` at position `pos` with the same
 * KV-cache semantics as llm_step(e, tok, pos, NULL), WITHOUT the lm_head.
 * On success *h is a device pointer to the final-normed hidden state
 * (cols f32 values); it is owned by the engine and only valid until the
 * next engine call.  logits = head . h (then the final softcap, if any).
 * -1 when tok/pos are out of range or the architecture is not in the
 * supported list (llama, mistral, qwen2, qwen3, gemma, gemma2, phi3). */
int llm_ext_hidden(llm_engine *e, int tok, int pos, CUdeviceptr *h);

/* After any greedy generation the engine keeps a sticky "greedy" decode
 * state in which llm_step() returns only the argmax and does NOT write the
 * logits buffer.  Call this before using llm_step() logits again. */
void llm_ext_reset_decode_state(llm_engine *e);

#ifdef __cplusplus
}
#endif

#endif /* LLM_EXT_H */
