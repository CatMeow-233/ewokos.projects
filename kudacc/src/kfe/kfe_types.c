/*
 * kfe_types.c - type-system helpers for the OpenCL-C subset: element size,
 * alignment, canonical spelling and the float/signed/pointer/vector
 * predicates the interpreter and parser rely on.  Sizes/alignments follow the
 * OpenCL C ABI (3-element vectors round to four lanes; vectors align to their
 * size capped at 16 bytes).
 */
#include "kfe.h"
#include "../kmeta.h"
#include <stdio.h>

static int base_size(kfe_base b)
{
    switch (b) {
    case KFE_VOID:      return 0;
    case KFE_BOOL:
    case KFE_CHAR:
    case KFE_UCHAR:     return 1;
    case KFE_SHORT:
    case KFE_USHORT:
    case KFE_HALF:      return 2;
    case KFE_INT:
    case KFE_UINT:
    case KFE_FLOAT:     return 4;
    case KFE_LONG:
    case KFE_ULONG:     return (int)KMETA_INT64_BYTES;
    case KFE_DOUBLE:    return (int)KMETA_FP64_BYTES;
    case KFE_SIZE_T:
    case KFE_PTRDIFF_T: return (int)KMETA_SIZE_T_BYTES;
    case KFE_SAMPLER_T:
    case KFE_IMAGE2D_T:
    case KFE_IMAGE3D_T: return (int)KMETA_PTR_BYTES;
    default:            return 0;
    }
}

int kfe_type_size(const kfe_type *t)
{
    int bs, lanes;
    if (t->pointer)
        return (int)KMETA_PTR_BYTES;
    if (t->base == KFE_STRUCT)
        return t->str ? t->str->size : 0;
    bs = base_size(t->base);
    lanes = t->vec;
    if (lanes == 3) lanes = 4;
    if (lanes < 1) lanes = 1;
    return bs * lanes;
}

int kfe_type_align(const kfe_type *t)
{
    int sz = kfe_type_size(t);
    if (t->pointer)
        return (int)KMETA_PTR_BYTES;
    if (t->vec > 1) {
        int a = sz;
        if (a > 16) a = 16;
        return a ? a : 1;
    }
    return sz ? sz : 1;
}

int kfe_type_is_float(const kfe_type *t)
{
    return t->base == KFE_FLOAT || t->base == KFE_DOUBLE || t->base == KFE_HALF;
}

int kfe_type_is_signed(const kfe_type *t)
{
    switch (t->base) {
    case KFE_CHAR:
    case KFE_SHORT:
    case KFE_INT:
    case KFE_LONG:
    case KFE_PTRDIFF_T:
        return 1;
    default:
        return 0;
    }
}

int kfe_type_is_pointer(const kfe_type *t)
{
    return t->pointer || t->base == KFE_SAMPLER_T ||
           t->base == KFE_IMAGE2D_T || t->base == KFE_IMAGE3D_T;
}

int kfe_type_is_vector(const kfe_type *t)
{
    return !t->pointer && t->vec > 1;
}

static const char *base_name(kfe_base b)
{
    switch (b) {
    case KFE_VOID:      return "void";
    case KFE_BOOL:      return "bool";
    case KFE_CHAR:      return "char";
    case KFE_UCHAR:     return "uchar";
    case KFE_SHORT:     return "short";
    case KFE_USHORT:    return "ushort";
    case KFE_INT:       return "int";
    case KFE_UINT:      return "uint";
    case KFE_LONG:      return "long";
    case KFE_ULONG:     return "ulong";
    case KFE_FLOAT:     return "float";
    case KFE_DOUBLE:    return "double";
    case KFE_HALF:      return "half";
    case KFE_SIZE_T:    return "size_t";
    case KFE_PTRDIFF_T: return "ptrdiff_t";
    case KFE_SAMPLER_T: return "sampler_t";
    case KFE_IMAGE2D_T: return "image2d_t";
    case KFE_IMAGE3D_T: return "image3d_t";
    default:            return "struct";
    }
}

const char *kfe_type_name(const kfe_type *t)
{
    static char buf[96];
    const char *bn;
    if (t->base == KFE_STRUCT && t->str && t->str->name)
        bn = t->str->name;
    else
        bn = base_name(t->base);

    if (t->pointer) {
        const char *q = "";
        if (t->as == KFE_AS_GLOBAL) q = "";
        snprintf(buf, sizeof(buf), "%s%s*", bn, q);
    } else if (t->vec > 1) {
        snprintf(buf, sizeof(buf), "%s%d", bn, t->vec);
    } else {
        snprintf(buf, sizeof(buf), "%s", bn);
    }
    return buf;
}
