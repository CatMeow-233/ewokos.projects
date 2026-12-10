/*
 * syn_models.h - EXPERIMENTAL test helper: the synthetic GGUF models of the
 * stable CLI's selftest (bin/llm/llm.c: fams[], syn_write, syn4_write),
 * reachable from other translation units.
 *
 * Implemented by cli_unit.c, which #includes bin/llm/llm.c with its main()
 * renamed to llm_cli_main (the writers are static there).  Link cli_unit.c
 * as its own TU next to the engine (llm_ext_unit.c or llm.c); never put the
 * two in one TU (DESIGN 2.3/3.6).  cli_unit.c also provides a WEAK
 * llm_server_main stub, so the server sources are not needed; linking
 * llm_server.c overrides it.  The CLI also needs the engine, tok and gguf
 * objects.  Upstream's newer CLI additionally includes <ewoksys/vfsc.h>
 * from the system dir (compile cli_unit.c with INC_LLM before INC_SYS of
 * llm/scripts/host/targets.sh) and references vfs_get_poll_events (link
 * SRC_HOST_SHIM, llm/tests/host/vfs_shim.c).  llm/experimental/build.sh
 * always links SRC_HOST_SHIM and reports these tests as skipped when the
 * CLI cannot compile for lack of the system dir.
 *
 * The models are tiny (n_embd 256, 2 layers, n_vocab 256) and deterministic:
 * every write restarts the CLI's generator from the selftest seed, so the
 * same (index, quantized, ctx) always produces the same bytes.
 *
 * Not thread-safe (the CLI keeps its shape in statics).
 */
#ifndef SYN_MODELS_H
#define SYN_MODELS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Context length the selftest writes into the models and loads them with. */
#define SYN_DEFAULT_CTX 8

/* Number of synthetic families: the CLI's fams[] (dense architectures, in
 * table order) followed by "gemma4" (written by syn4_write). */
int syn_count(void);

/* Architecture name of family i ("llama", "qwen2", ..., "gemma4"),
 * NULL when i is out of range.  Iterate by name, not by index: upstream adds
 * families. */
const char *syn_arch(int i);

/* Index of the family named arch, -1 when there is none. */
int syn_find(const char *arch);

/* 1 when family i writes a separate output.weight (untied head), 0 when the
 * head is the tied token_embd.weight, -1 when i is out of range. */
int syn_untied(int i);

/* Writes family i to path.  quantized = 0: F32 weights (norms always F32);
 * quantized = 1: the selftest's quantised mix (Q4_K / Q6_K, F32 norms).
 * Head types: F32 or, quantised, token_embd Q6_K (gemma4: Q4_K) and the
 * untied output.weight Q4_K.  ctx is the context length written into the
 * file (<= 0: SYN_DEFAULT_CTX); gemma4 always uses 8.  Returns 0 on
 * success, -1 on error (bad index, bad ctx, cannot write). */
int syn_write_model(int i, const char *path, int quantized, int ctx);

/* Rewrites one tensor of a file written by syn_write_model IN PLACE, for
 * tests of head types the writers do not produce: the tensor `name` gets
 * ggml type `type` (gguf.h values), dims[0..n_dims) when dims is not NULL
 * (same number of dimensions), and, when bytes is not NULL, its data region
 * starts with bytes[0..nbytes) (nbytes must be exactly the encoded size of
 * the new type and shape).  The new encoded size must not exceed the old
 * one: no other tensor moves, the rest of the old region stays as slack.
 * The file must have no general.alignment key (32-byte alignment).
 * Returns 0, or -1 (parse error, no such tensor, size mismatch, I/O). */
int syn_patch_tensor(const char *path, const char *name, uint32_t type, const uint64_t *dims,
                     const void *bytes, size_t nbytes);

/* The CLI's own main() (renamed); exported by cli_unit.c. */
int llm_cli_main(int argc, char **argv);

#ifdef __cplusplus
}
#endif

#endif /* SYN_MODELS_H */
