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

/* ------------------------------------------------------------------------
 * Launch profile (additions to version 1).  Changes launch-geometry statics and
 * kernel pointers of the LOADED engine; call after llm_load.  Nothing is
 * changed when a call fails (-1).  Each call first restores the defaults the
 * engine had right after llm_load, then applies `flags`, so
 * llm_ext_profile(e, LLM_EXT_PROFILE_DEFAULT) undoes any earlier profile.
 * With LLM_EXT_PROFILE=sm120 in the environment, llm_load applies
 * LLM_EXT_PROFILE_SM120 itself (plus LLM_EXT_FFN_AN=0 -> NO_FFN_AN,
 * LLM_EXT_GQA3=0 -> NO_GQA3, LLM_EXT_SPEC=1 -> SPEC, LLM_EXT_ROPE=split|fused).
 *
 * SM120: GEMV warp caps (single and multi-column) 2048; the fused
 *        Q4_K q/k/v + rope launch is turned off (k_rope_qk runs after a plain
 *        q4k_gemv3r) when the device has >= 64 multiprocessors.  The rope
 *        bits change (rope_qk computes sin/cos per call, the fused kernel
 *        reads a host-built table): results stay within the engine's 1e-5
 *        relative batch==incr contract, not bit-identical.
 * ROPE_SPLIT / ROPE_FUSED: force that choice regardless of the device.
 * NO_FFN_AN: drop the fused add+norm+gate/up kernels (A/B on the card).
 * NO_GQA3:   drop attention_decode_gqa3 and _hd64 (gqa2 runs instead).
 * SPEC:      speculative greedy decoding through the multi-column kernels:
 *        q4k_gemv2 / q6k_gemv2 / q4k_gemvc3 / q6k_gemvc3 point at their
 *        packed-layout "r" kernels, which opens the engine's draft gate
 *        (llm_params.draft) and allows LLM_SPEC_K=2.  CHANGES THE OUTPUT:
 *        multi-column kernels round differently from the single-column ones,
 *        so greedy tokens agree with plain greedy decoding only within
 *        rounding.  Requires SM120 (the multi-column warp cap) and packed
 *        Q4_K and Q6_K weights; -1 otherwise.
 */
#define LLM_EXT_PROFILE_DEFAULT    0x000u
#define LLM_EXT_PROFILE_SM120      0x001u
#define LLM_EXT_PROFILE_ROPE_SPLIT 0x010u
#define LLM_EXT_PROFILE_ROPE_FUSED 0x020u
#define LLM_EXT_PROFILE_NO_FFN_AN  0x040u
#define LLM_EXT_PROFILE_NO_GQA3    0x080u
#define LLM_EXT_PROFILE_SPEC       0x100u
int llm_ext_profile(llm_engine *e, unsigned flags);

/* What the engine uses now.  Kernel fields: 0 absent (NULL), 1 the engine's
 * own kernel, 2 aliased by the SPEC profile to the packed "r" kernel. */
typedef struct {
    unsigned flags;          /* last flags applied (LLM_EXT_PROFILE_*) */
    int sms;                 /* multiprocessor count of device 0, -1 unknown */
    int gemv_warp_cap;       /* single-column GEMV warp cap */
    int gemv_mx_warp_cap;    /* multi-column GEMV warp cap */
    int q4k_gemv3r_rope;     /* fused Q4_K q/k/v + rope */
    int ffn_an, ffn_an_2560; /* fused add+norm+gate/up */
    int gqa3, gqa3_hd64;
    int q4k_gemv2, q6k_gemv2, q4k_gemvc3, q6k_gemvc3;
    int q4_packed, q6_packed;
} llm_ext_profile_state;
int llm_ext_profile_get(llm_engine *e, llm_ext_profile_state *st);

/* Parses an LLM_EXT_PROFILE value: "" / "0" / "off" -> DEFAULT, "sm120" ->
 * SM120.  -1 for anything else. */
int llm_ext_profile_parse(const char *s, unsigned *flags);

/* ------------------------------------------------------------------------
 * Kernel substitution and launch census (additions to version 1,
 * llm/experimental/engine/llm_hook.inc).
 *
 * Every kernel lookup and launch of the experimental engine goes through a
 * hook.  Without a substitution and without a census the launch hook is a
 * direct call of kuLaunchKernel.
 *
 * Substitution: before llm_load, llm_ext_subst(name, xname, adapter, user)
 * asks that the stable kernel `name` (one of the registered slots, see
 * llm_ext_slot_name; listed in llm/experimental/tune/kernels.geom) be
 * replaced by kernel `xname` of the experimental module ops_x.  When the
 * engine looks `name` up during llm_load and ops_x has `xname`, the engine
 * receives a hook-owned handle (also for names the stable module lacks, so
 * the engine sizes its buffers for the kernel at load).  Each launch of that
 * handle calls the adapter, which may rewrite geometry and parameters and
 * use one hook-owned scratch buffer.  The adapter returns
 *   LLM_EXT_ADAPT_LAUNCH  launch L->f with L's geometry and L->params;
 *   LLM_EXT_ADAPT_STABLE  run the stable kernel unchanged (shape not taken);
 *   < 0                   error: the stable kernel runs.
 * A launch error or an adapter error is recorded and the stable kernel is
 * launched instead with the engine's own arguments; the slot then stays on
 * the stable kernel until the engine is freed.  Kernels whose geometry class
 * is "fixed" (or "regrid1d" with gridDim.y > 1) may get new parameters but
 * not new geometry: a changed geometry counts as an adapter error.
 * Queries of the substituted handle (kuFuncGetAttribute, occupancy) answer
 * for the stable kernel, so the engine's own launch decisions do not change.
 * Without the stable kernel (a name the stable module lacks) a failed
 * launch returns its error to the engine.
 *
 * Environment (read by llm_load): LLM_EXT_SUBST=name=xname[,name=xname...]
 * uses the built-in adapters (x_attn_split, x_q4k_mv, x_q6k_mv, x_argmax,
 * x_q4k_gemm, x_q6k_gemm); when set (also to "" or "0" = none) it is the
 * whole list.  Otherwise LLM_EXT_X_ATTN, LLM_EXT_X_MV, LLM_EXT_X_ARGMAX and
 * LLM_EXT_X_GEMM (0 or 1) turn a group of built-in rows on or off, and
 * LLM_X5090=1 turns on every group whose variable is unset (only for
 * kernels the stable module has, so a failed launch has a way back: not
 * LLM_EXT_X_GEMM, whose slots q4k_gemm / q6k_gemm the stable module lacks).  LLM_X5090=1 also means LLM_EXT_PROFILE=sm120
 * while LLM_EXT_PROFILE is unset; it never sets LLM_EXT_SPEC.
 * LLM_EXT_XMODULE=<ops_x.cubin> sets the module path; without it the first
 * readable one of <dir of the stable cubin>/ops_x.cubin and, for a stable
 * cubin in <P>/kuda/cubin/<arch>/, <P>/llm/build/cubin_<arch>/ops_x.cubin
 * is used.  The sim build loads the built-in sim descriptor of ops_x.
 * LLM_EXT_SAMPLER=stable sends the engine's sampling back to its own
 * sample_token() (default: the bit-identical x5090_sample_token()).
 * Every llm_load prints one line (starting "llm_ext") with the profile,
 * the substituted kernels, the ones the model does not use, what was
 * refused and why, and the sampler.
 */
#define LLM_EXT_MAX_PARAMS 32
#define LLM_EXT_ADAPT_STABLE 0
#define LLM_EXT_ADAPT_LAUNCH 1
typedef struct {
    const char *name;            /* stable kernel name (in) */
    const char *xname;           /* ops_x kernel name (in) */
    CUfunction f;                /* ops_x kernel; must not be changed */
    unsigned grid[3], block[3];  /* in: the engine's geometry; out: launched */
    unsigned shmem;              /* dynamic shared memory bytes (in/out) */
    void **params;               /* in: the engine's array; out: array to launch */
    void *pv[LLM_EXT_MAX_PARAMS];/* room for a rewritten array (valid for the call) */
    CUdeviceptr scratch;         /* hook-owned scratch (0 while scratch_bytes == 0) */
    size_t scratch_bytes;        /* its size; it starts zeroed and is never cleared */
    size_t scratch_need;         /* out: bytes needed; more than scratch_bytes makes
                                  * the hook grow the buffer (zeroed) and call the
                                  * adapter once more */
    void *user;                  /* the pointer given to llm_ext_subst */
} llm_ext_launch;
typedef int (*llm_ext_adapter)(llm_ext_launch *L);

/* Before llm_load only (-1 while an engine is loaded, for a name that is not
 * a registered slot, a NULL adapter or a full table).  A second call for the
 * same name replaces the entry.  Entries stay until llm_ext_subst_clear. */
int llm_ext_subst(const char *name, const char *xname, llm_ext_adapter fn, void *user);
int llm_ext_subst_clear(void);
/* Where ops_x comes from (before llm_load): a cubin path for kuModuleLoad,
 * or, in KUDA_SIM builds only, a sim descriptor (struct kuda_sim_module) for
 * kuModuleLoadData.  NULL, NULL restores the default. */
int llm_ext_subst_module(const char *path, const void *sim_image);

typedef struct {
    int resolved;            /* the engine holds the hook handle for this slot */
    int has_stable;          /* the stable module has the kernel */
    int failed;              /* a launch or adapter error moved it to stable */
    int last_error;          /* CUresult of the failure, or -1 for an adapter error */
    unsigned long launched;  /* launches of the ops_x kernel */
    unsigned long declined;  /* adapter answered LLM_EXT_ADAPT_STABLE */
    unsigned long fallbacks; /* stable launches after an error (incl. after failed) */
} llm_ext_subst_info;
/* -1 when no substitution was requested for name. */
int llm_ext_subst_get(const char *name, llm_ext_subst_info *info);

/* Registered slots (stable kernels the hook knows): index 0..count-1. */
int llm_ext_slot_count(void);
const char *llm_ext_slot_name(int i);
/* abi: one letter per parameter (p pointer, i int, f float); geom: "regrid",
 * "regrid1d" or "fixed".  -1 for an unknown name. */
int llm_ext_slot_info(const char *name, const char **abi, const char **geom);

/* Census: one record per launch while it runs (ring of `cap` records, the
 * oldest dropped).  timing = 1 synchronizes the stream around each launch and
 * records its host-measured time (slow; changes overlap).  Scalars are read
 * only for kernels whose parameter list is known (registered slots).  With
 * LLM_EXT_CENSUS=1 (or =time) llm_load starts a census and llm_free prints
 * a per-kernel summary. */
typedef struct {
    const char *name;        /* stable name ("?" when the handle is unknown) */
    const char *xname;       /* ops_x name when substituted, else NULL */
    unsigned grid[3], block[3], shmem;      /* launched */
    unsigned req_grid[3], req_block[3];     /* as the engine asked */
    int nscalar;             /* -1: parameter list unknown */
    char stype[8];           /* 'i' or 'f' per recorded scalar */
    uint32_t scalar[8];      /* raw bits of the first 8 scalars */
    int result;              /* CUresult returned to the engine */
    double ms;               /* timing mode only, else 0 */
} llm_ext_census_rec;
int llm_ext_census_start(size_t cap, int timing);
void llm_ext_census_stop(void);
void llm_ext_census_clear(void);
unsigned long llm_ext_census_total(void);   /* launches seen since start/clear */
size_t llm_ext_census_count(void);          /* records kept (<= cap) */
int llm_ext_census_get(size_t i, llm_ext_census_rec *rec);  /* 0 = oldest kept */

/* Sampler routing: calls of the engine's sample_token() since the last
 * llm_load, by the sampler that ran them (x5090_sample_token or the stable
 * sample_token).  The census summary (LLM_EXT_CENSUS) prints both. */
void llm_ext_sampler_calls(unsigned long *x5090, unsigned long *stable);

#ifdef __cplusplus
}
#endif

#endif /* LLM_EXT_H */
