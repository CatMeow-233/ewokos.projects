/*
 * torch_internal.h - CPU implementations consumed by dispatch.c.
 * Not installed; only the libtorch sources include this.
 */
#ifndef TORCH_INTERNAL_H
#define TORCH_INTERNAL_H

#include "torch.h"

enum {
    OP_ADD, OP_SUB, OP_MUL, OP_DIV,
    OP_EQ, OP_NE, OP_LT, OP_LE, OP_GT, OP_GE
};

enum {
    UN_NEG, UN_ABS, UN_EXP, UN_LOG, UN_SQRT, UN_TANH, UN_SIGMOID,
    UN_RELU, UN_GELU, UN_SILU
};

enum { RED_SUM, RED_MEAN, RED_MAX, RED_MIN, RED_ARGMAX };

torch_tensor *torch_cpu_binary(const torch_tensor *a, const torch_tensor *b,
                               int op);
torch_tensor *torch_cpu_unary(const torch_tensor *t, int op);
torch_tensor *torch_cpu_matmul(const torch_tensor *a, const torch_tensor *b);
torch_tensor *torch_cpu_linear(const torch_tensor *x, const torch_tensor *w,
                               const torch_tensor *bias);
torch_tensor *torch_cpu_reduce(const torch_tensor *t, int dim, int keepdim,
                               int op);
torch_tensor *torch_cpu_softmax(const torch_tensor *t, int dim);
torch_tensor *torch_cpu_layer_norm(const torch_tensor *t, int64_t cols,
                                   const torch_tensor *gamma,
                                   const torch_tensor *beta, double eps);
torch_tensor *torch_cpu_rms_norm(const torch_tensor *t,
                                 const torch_tensor *gamma, double eps);

/* read one element as double (dtype-aware) */
double torch_get_elem(const torch_tensor *t, int64_t off);

#endif /* TORCH_INTERNAL_H */