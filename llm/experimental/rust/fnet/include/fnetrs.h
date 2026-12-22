/*
 * fnetrs.h - C interface of the Rust runtime of the "formula" module
 * (llm/experimental/rust/fnet; static library libfnet.a).
 *
 * Results are bit-identical to fnet_eval (fnet.h section 2) in both
 * arithmetic modes; a NaN result is NaN (its sign or payload may differ).
 * The model text is the ".fnet" format of fnet.h section 3; the loader
 * accepts exactly the texts fnet_load_mem accepts and reports the same
 * line and message.
 *
 * Every function accepts NULL for its pointer arguments and then fails
 * (returns NULL, -1 or 0).  No Rust panic crosses this interface.  A
 * loaded model may be used by several threads at once (fnetrs_set_path
 * excepted).  Link with -lfnet and, on Linux, -lpthread -ldl -lm.
 */
#ifndef FNETRS_H
#define FNETRS_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct FnetrsModel fnetrs_model;

/* Loads and compiles a model from len bytes at buf.  NULL on error; then
 * fnetrs_last_error() and fnetrs_last_error_line() describe it. */
fnetrs_model *fnetrs_load_mem(const char *buf, size_t len);
void fnetrs_free(fnetrs_model *m);                 /* NULL is allowed */

/* zh-TW UTF-8 message of the last failed call on this thread ("" if
 * none), valid until the next fnetrs_ call on this thread; the line of a
 * load error (0 when not about a line). */
const char *fnetrs_last_error(void);
int fnetrs_last_error_line(void);

size_t fnetrs_n_in(const fnetrs_model *m);         /* 0 for NULL */
size_t fnetrs_n_out(const fnetrs_model *m);

/* Evaluation path: "scalar", "avx2", "avx512" or "neon".  The default is
 * the fastest path the CPU supports (or the one named by the environment
 * variable FNET_RS_PATH, if available).  set_path: 0 ok, -1 otherwise. */
const char *fnetrs_path(const fnetrs_model *m);
int fnetrs_set_path(fnetrs_model *m, const char *name);

/* mode: 1 (FNET_MODE_FMA) fused, anything else separate.
 * eval: x[n_in] -> y[n_out]; 0 ok, -1 on NULL. */
int fnetrs_eval(const fnetrs_model *m, const float *x, float *y, int mode);

/* count samples, sample s at x[s * n_in], outputs at y[s * n_out].
 * threads: 1 = calling thread only, 0 = all CPUs, n = at most n threads
 * (the results do not depend on it; a part whose thread the system
 * refuses to create runs on the calling thread, so fewer threads may be
 * used).  0 ok, -1 on NULL, size overflow, overlapping x and y or
 * threads < 0. */
int fnetrs_eval_batch(const fnetrs_model *m, const float *x, float *y,
                      size_t count, int mode, int threads);

#ifdef __cplusplus
}
#endif

#endif /* FNETRS_H */
