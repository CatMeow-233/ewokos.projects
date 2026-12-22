/*
 * kudacc freestanding stub <stddef.h>.
 * size_t / ptrdiff_t are native kfe type names; NULL lowers to integer 0
 * (kernel pointers are byte offsets into the SSBO arena, so 0 is the null
 * offset and pointer-vs-0 comparisons stay well typed).
 */
#ifndef _KUDACC_STDDEF_H
#define _KUDACC_STDDEF_H

#define NULL 0
#define offsetof(type, member) __builtin_offsetof(type, member)

#endif /* _KUDACC_STDDEF_H */