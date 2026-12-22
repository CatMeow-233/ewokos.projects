/*
 * kudacc freestanding stub <stdint.h>.
 * The kfe frontend recognises the exact-width type names natively
 * (uint8_t .. uint64_t, int8_t .. int64_t, intptr_t, uintptr_t), so this
 * header only has to satisfy the preprocessor and supply limit macros.
 */
#ifndef _KUDACC_STDINT_H
#define _KUDACC_STDINT_H

#define INT8_MIN   (-128)
#define INT16_MIN  (-32768)
#define INT32_MIN  (-2147483647-1)
#define INT64_MIN  (-9223372036854775807LL-1)
#define INT8_MAX   127
#define INT16_MAX  32767
#define INT32_MAX  2147483647
#define INT64_MAX  9223372036854775807LL
#define UINT8_MAX  255
#define UINT16_MAX 65535
#define UINT32_MAX 4294967295U
#define UINT64_MAX 18446744073709551615ULL

#define SIZE_MAX   UINT64_MAX
#define INTPTR_MIN INT64_MIN
#define INTPTR_MAX INT64_MAX
#define UINTPTR_MAX UINT64_MAX

#endif /* _KUDACC_STDINT_H */