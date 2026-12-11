/*
 * fnet_int.h - private helpers shared by the fnet_*.c sources (error
 * reports, a growable text buffer, overflow-safe shape arithmetic).
 * Not part of the public interface (include/fnet.h).
 */
#ifndef FNET_INT_H
#define FNET_INT_H

#include <stddef.h>

#include "fnet.h"

/* err may be NULL.  line 0 = not about a line. */
void fnet_seterr_(fnet_error *err, int line, const char *fmt, ...)
#if defined(__GNUC__)
    __attribute__((format(printf, 3, 4)))
#endif
    ;

/* Growable NUL-terminated text.  On allocation failure oom is set and
 * further appends are ignored. */
typedef struct {
    char *p;
    size_t n, cap;
    int oom;
} fnet_sb_;

void fnet_sb_init_(fnet_sb_ *b);
void fnet_sb_puts_(fnet_sb_ *b, const char *s);
void fnet_sb_printf_(fnet_sb_ *b, const char *fmt, ...)
#if defined(__GNUC__)
    __attribute__((format(printf, 2, 3)))
#endif
    ;
void fnet_sb_free_(fnet_sb_ *b);

/* Number of stored floats of one table: D + 2^D*K*(1+s) + sum(nnz).
 * The caller guarantees 0 <= D <= FNET_MAX_DEPTH, 1 <= K <= MAX_OUTPUTS,
 * 0 <= s <= MAX_INPUTS, so this fits easily in long long. */
long long fnet_table_coefs_(int depth, int n_out, int n_support);

/* 1 iff v is a finite float (no math library needed). */
int fnet_isfinite_(float v);

#endif /* FNET_INT_H */
