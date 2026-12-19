/*
 * ops_all.cu - aggregation TU for nvcc: one cubin containing every operator
 * kernel (nvcc -cubin takes a single input file).  Each included file is the
 * same single-source kernel the CPU sim compiles as a C twin.
 */
#include "../libs/kuda/ops/vec_add.cu"
#include "../libs/kuda/ops/fence.cu"
#include "../libs/kuda/ops/gemm.cu"
#include "../libs/kuda/ops/layernorm.cu"
#include "../libs/kuda/ops/softmax.cu"
#include "../libs/kuda/ops/gelu.cu"
#include "../libs/kuda/ops/rmsnorm.cu"
#include "../libs/kuda/ops/rope.cu"
#include "../libs/kuda/ops/silu.cu"
#include "../libs/kuda/ops/gemv.cu"
#include "../libs/kuda/ops/vec_mul.cu"
#include "../libs/kuda/ops/attention_decode.cu"
#include "../libs/kuda/ops/q4k_gemv.cu"
#include "../libs/kuda/ops/q6k_gemv.cu"
#include "../libs/kuda/ops/q8_0_gemv.cu"
#include "../libs/kuda/ops/q5k_gemv.cu"
#ifdef KUDACC_PORTABLE
#include "../libs/kuda/ops/q4_0_gemv.cu"
#endif
#ifndef KUDACC_AMDGPU
#include "../libs/kuda/ops/q46k_gemv.cu"
#endif
#include "../libs/kuda/ops/iq2s_gemv.cu"
#include "../libs/kuda/ops/iq2xxs_gemv.cu"
#include "../libs/kuda/ops/iq2xs_gemv.cu"
#include "../libs/kuda/ops/iq3xxs_gemv.cu"
#include "../libs/kuda/ops/iq3s_gemv.cu"
#include "../libs/kuda/ops/iq1s_gemv.cu"
#include "../libs/kuda/ops/iq1m_gemv.cu"
#include "../libs/kuda/ops/iq4xs_gemv.cu"
#include "../libs/kuda/ops/iq4nl_gemv.cu"
#ifndef KUDACC_AMDGPU
#include "../libs/kuda/ops/gemv_an.cu"
#endif
#include "../libs/kuda/ops/q4k_row.cu"
#include "../libs/kuda/ops/q6k_row.cu"
#include "../libs/kuda/ops/q5k_row.cu"
#include "../libs/kuda/ops/scale_f32.cu"
#include "../libs/kuda/ops/rms_add.cu"
#include "../libs/kuda/ops/gelu_mul.cu"
#include "../libs/kuda/ops/rms_add_scale.cu"
#include "../libs/kuda/ops/rms_add_scale_norm.cu"
#include "../libs/kuda/ops/rope_neox.cu"
#include "../libs/kuda/ops/rope_neox_scaled.cu"
#include "../libs/kuda/ops/rope_scaled.cu"
#include "../libs/kuda/ops/attention_decode_gqa.cu"
#include "../libs/kuda/ops/add_rmsnorm.cu"
#include "../libs/kuda/ops/silu_mul.cu"
#include "../libs/kuda/ops/rope_qk.cu"
#include "../libs/kuda/ops/rms_rope_qk.cu"
#include "../libs/kuda/ops/argmax_f32.cu"
#include "../libs/kuda/ops/route_topk.cu"
#include "../libs/kuda/ops/ssm_conv.cu"
#include "../libs/kuda/ops/gated_delta.cu"
#include "../libs/kuda/ops/rope_neox_part.cu"
#include "../libs/kuda/ops/sigmoid_mul.cu"
#include "../libs/kuda/ops/idx_pool.cu"
#include "../libs/kuda/ops/idx_scores.cu"
/* GPU-only performance kernels (shared memory / WMMA): nvcc compiles these,
 * the sim builds sequential C twins from ops/sim_perf.c instead.  Not part of
 * the gfx1151 target: they carry PTX (mma.sync/ldmatrix/cp.async). */
#ifndef KUDACC_AMDGPU
#include "../libs/kuda/ops/gpu/tiled_gemm.cu"
#include "../libs/kuda/ops/gpu/wmma_gemm.cu"
#include "../libs/kuda/ops/gpu/tf32rate_gemm.cu"  /* research rate probe (lossy) */
#include "../libs/kuda/ops/atomic_hist.cu"      /* integer SSBO atomic probe */
#endif
