/*
 * kudacc freestanding stub <cuda_fp16.h>.
 * M1 supports fp16 only as a storage/bitcast format: __half is the kfe
 * native `half` type and the conversion helpers are kfe builtins.
 * fp16 arithmetic operators are M3 scope.
 */
#ifndef _KUDACC_CUDA_FP16_H
#define _KUDACC_CUDA_FP16_H

#include <stdint.h>

typedef half  __half;
typedef half2 __half2;

float          __half2float(__half h);
__half         __float2half(float f);
__half         __float2half_rn(float f);
__half         __ushort_as_half(unsigned short u);
unsigned short __half_as_ushort(__half h);

__half         __hadd(__half a, __half b);
__half         __hsub(__half a, __half b);
__half         __hmul(__half a, __half b);
__half         __hfma(__half a, __half b, __half c);

__half2        __halves2half2(__half a, __half b);
float          __low2float(__half2 h);
float          __high2float(__half2 h);
__half         __low2half(__half2 h);
__half         __high2half(__half2 h);
__half2        __float22half2_rn(float2 f);
__half2        __float2half2_rn(float f);
float2         __half22float2(__half2 h);
__half2        __hadd2(__half2 a, __half2 b);
__half2        __hsub2(__half2 a, __half2 b);
__half2        __hmul2(__half2 a, __half2 b);
__half2        __hfma2(__half2 a, __half2 b, __half2 c);
__half2        __hneg2(__half2 a);

#endif /* _KUDACC_CUDA_FP16_H */