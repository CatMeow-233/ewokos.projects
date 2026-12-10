/*
 * llm_ext.inc - EXPERIMENTAL engine extension surface (llm_ext.h).
 *
 * This file is NOT a stand-alone source: it is #included by llm_ext_unit.c
 * right after the unmodified libs/engine/src/llm.c, so it sees the engine's
 * file-scope statics (E, e_loaded, ad, cfg, gguf, w_emb, w_output, dxn,
 * stream, ctx_handle, gpu_greedy, ...).  If upstream renames one of them only
 * the experimental build breaks, at compile time.
 *
 * Unity-TU hygiene:
 *   - no system headers here: everything needed is already included by
 *     llm.c (in particular never <unistd.h>: its dup() clashes with the
 *     engine's static `dup` buffer);
 *   - the engine's CHECK macro exits the process, so it is not used; device
 *     errors are reported as -1 instead.  CHECK is not redefined either;
 *   - every name defined here starts with llm_ext_ / ext_ so nothing shadows
 *     an engine static.
 *
 * Rules (DESIGN 2.3):
 *   - llm_ext_hidden validates the token, refuses architectures outside an
 *     explicit allowlist (gemma4 and any architecture added by a later
 *     upstream merge default to unsupported), then goes through the PUBLIC
 *     llm_step(e, tok, pos, NULL) so its bounds check and any bookkeeping it
 *     does (upstream: caches_taken()) are kept.  With logits == NULL the
 *     default graph returns right after the final norm, which always writes
 *     dxn on the last layer.
 *   - head rows are read from the FILE bytes (gguf_tensor_read +
 *     ggml_dequantize), never through weight_host() (which caches the whole
 *     tensor and exits on error) and never with llm.c's row_bytes() (which
 *     describes the device layout, e.g. 4 B per BF16 element).
 *   - nothing here calls exit().
 */

#include "../include/llm_ext.h"

/* Architectures whose default decode graph leaves the final-normed hidden
 * state in dxn when llm_step() runs without logits.  Compared by strcmp on
 * the GGUF architecture name; keep in sync with llm_ext.h. */
static const char *const ext_arch_allow[] = {
    "llama", "mistral", "qwen2", "qwen3", "gemma", "gemma2", "phi3",
};

/* `e` must be the engine singleton returned by llm_load, still loaded. */
static int ext_live(const llm_engine *e)
{
    return e != NULL && e == &E && e_loaded && ad != NULL && cfg != NULL &&
           gguf != NULL;
}

static int ext_arch_ok(void)
{
    for (size_t i = 0; i < sizeof(ext_arch_allow) / sizeof(ext_arch_allow[0]);
         i++)
        if (strcmp(ad->arch, ext_arch_allow[i]) == 0)
            return 1;
    return 0;
}

/* LLM_Q4F re-quantizes tensors on upload and rewrites ti->type in place, so
 * the tensor info no longer describes the bytes in the file.  The engine
 * reads the variable at load time; it is checked here at call time (do not
 * change it while an engine is loaded). */
static int ext_q4f_active(void)
{
    const char *q4f = getenv("LLM_Q4F");
    return q4f != NULL && atoi(q4f) > 0;
}

/* Types ggml_dequantize (libs/gguf/src/dequant.c) can expand to f32. */
static int ext_type_ok(uint32_t t)
{
    switch (t) {
    case GGML_TYPE_F32:
    case GGML_TYPE_F16:
    case GGML_TYPE_BF16:
    case GGML_TYPE_Q4_0:
    case GGML_TYPE_Q8_0:
    case GGML_TYPE_Q4_K:
    case GGML_TYPE_Q5_K:
    case GGML_TYPE_Q6_K:
        return 1;
    default:
        return 0;
    }
}

/* The lm_head tensor exactly as the decode graph picks it (output.weight,
 * else the tied token_embd.weight), or NULL when its layout is not a plain
 * [n_vocab rows x n_embd cols] matrix of a dequantisable type. */
static const gguf_tensor_info *ext_head_ti(int *tied)
{
    const gguf_tensor_info *ti = w_output.ti ? w_output.ti : w_emb.ti;
    if (!ti)
        return NULL;
    if (ti->n_dims != 2 || ti->dims[0] == 0 || ti->dims[1] == 0)
        return NULL;
    if (cfg->n_embd <= 0 || cfg->n_vocab <= 0 ||
        ti->dims[0] != (uint64_t)cfg->n_embd ||
        ti->dims[1] != (uint64_t)cfg->n_vocab)
        return NULL;
    uint32_t bs = ggml_block_size(ti->type);
    if (!ext_type_ok(ti->type) || bs == 0 || ggml_type_size(ti->type) == 0 ||
        ti->dims[0] % bs != 0)
        return NULL;
    if (tied)
        *tied = w_output.ti == NULL;
    return ti;
}

int llm_ext_api_version(void)
{
    return LLM_EXT_API_VERSION;
}

int llm_ext_device(llm_engine *e, CUcontext *ctx, CUstream *strm)
{
    if (!ext_live(e) || !ctx || !strm)
        return -1;
    *ctx = ctx_handle;
    *strm = stream;
    return 0;
}

int llm_ext_head(llm_engine *e, llm_ext_head_info *info)
{
    if (!ext_live(e) || !info || ext_q4f_active())
        return -1;
    int tied = 0;
    const gguf_tensor_info *ti = ext_head_ti(&tied);
    if (!ti)
        return -1;
    info->name = ti->name;
    info->arch = ad->arch;
    info->ggml_type = ti->type;
    info->rows = ti->dims[1];
    info->cols = ti->dims[0];
    info->tied = tied;
    info->final_softcap = E.final_softcap;
    return 0;
}

/* Refusals (bad engine / range / layout / architecture) leave dst untouched;
 * after a read or dequantisation error dst may hold some complete rows. */
int llm_ext_head_rows_f32(llm_engine *e, uint64_t row0, uint64_t nrows,
                          float *dst)
{
    if (!ext_live(e) || !dst || !ext_arch_ok() || ext_q4f_active())
        return -1;
    const gguf_tensor_info *ti = ext_head_ti(NULL);
    if (!ti)
        return -1;
    uint64_t cols = ti->dims[0], rows = ti->dims[1];
    if (row0 > rows || nrows > rows - row0)
        return -1;
    if (nrows == 0)
        return 0;
    /* bytes of one row in the FILE: whole blocks (cols % bs == 0 checked) */
    uint64_t rb = cols / ggml_block_size(ti->type) * ggml_type_size(ti->type);
    uint8_t *buf = malloc((size_t)rb);
    if (!buf)
        return -1;
    int rc = 0;
    for (uint64_t r = 0; r < nrows; r++) {
        if (gguf_tensor_read(gguf, ti, (row0 + r) * rb, buf, rb) != 0 ||
            ggml_dequantize(ti->type, buf, dst + (size_t)(r * cols), cols) != 0) {
            rc = -1;
            break;
        }
    }
    free(buf);
    return rc;
}

int llm_ext_hidden(llm_engine *e, int tok, int pos, CUdeviceptr *h)
{
    if (!ext_live(e) || !h || !ext_arch_ok())
        return -1;
    /* llm_step does not check the token: emb_row would read past the table */
    if (tok < 0 || tok >= cfg->n_vocab)
        return -1;
    if (llm_step(e, tok, pos, NULL) != 0)
        return -1;
    /* the trunk was only queued: make dxn readable by any consumer (a copy
     * on another stream, the host) before handing it out */
    if (kuStreamSynchronize(stream) != KUDA_SUCCESS)
        return -1;
    *h = dxn;
    return 0;
}

void llm_ext_reset_decode_state(llm_engine *e)
{
    if (!ext_live(e))
        return;
    gpu_greedy = 0;
}
