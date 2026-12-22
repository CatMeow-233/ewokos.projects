/*
 * mma.h - freestanding stub for the kudacc preprocessor.
 *
 * WMMA / tensor-core kernels (the ops/gpu performance kernels) are out of
 * the M1 subset (M3 scope: needs nvcompiler HMMA encoding).  The real
 * nvcuda::wmma API is not declared here: kfe skips the using-declaration
 * and declines the kernels that reference wmma types, so the aggregate TU
 * still compiles its in-subset kernels.  This header exists only so
 * `#include <mma.h>` preprocesses cleanly under -nostdinc.
 */
#ifndef KUDACC_STUB_MMA_H
#define KUDACC_STUB_MMA_H
#endif