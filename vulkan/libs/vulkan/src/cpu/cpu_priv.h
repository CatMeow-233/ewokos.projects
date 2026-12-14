/*
 * cpu_priv.h - shared internals of the software (CPU) device back-end.  The
 * back-end executes recorded draw/dispatch commands with the SPIR-V
 * interpreter (src/spirv), optionally accelerated by the aarch64 NEON JIT.
 * Graphics uses its own CPU rasterizer, with per-vertex VS execution and
 * four-lane FS batches when supported. Everything is host-resident and single
 * threaded. The optional JIT shares the GLSL/NIR frontend; rasterization has
 * no PortableGL dependency, and unsupported stages remain interpreted.
 */
#ifndef VULKAN_CPU_PRIV_H
#define VULKAN_CPU_PRIV_H

#include "internal.h"
#include "spirv.h"

#define CPU_MAX_VARYING   SPIRV_MAX_LOCATIONS
#define CPU_MAX_VTX_OUT   4096

/* Resolve the descriptor sets / push constants bound in a draw context into the
 * interpreter's resource table.  Returns 0 on success, -1 if a referenced
 * binding cannot be resolved (the caller declines to the fallback). */
int cpu_fill_bindings(const vk_draw_ctx *dc, spirv_resources *res);

/* Graphics draw entry (cpu_raster.c): runs the pipeline's VS/FS through the
 * software rasterizer into the bound color/depth attachments. */
VkResult cpu_draw(vk_command_buffer *cb, vk_draw_ctx *dc,
                  uint32_t vertexCount, uint32_t firstVertex,
                  uint32_t instanceCount, uint32_t firstInstance,
                  const uint32_t *index_data, VkIndexType index_type);

/* Evaluate the pipeline's VERTEX stage for one vertex and report its
 * framebuffer-space position (cpu_raster.c).  The GPU back-end's fullscreen
 * route uses this to prove a draw really rasterises every pixel of the render
 * target before it replaces the per-triangle rasterizer with a one-invocation-
 * per-pixel kernel, so the positions reported here MUST be the ones cpu_draw
 * would rasterise: same stage lookup, same shade_vertex + transform_vertex.
 * Returns 0 on success, -1 when the pipeline has no usable vertex stage or the
 * interpreter declines this vertex (the caller must then NOT take the route). */
int cpu_vertex_screen(vk_pipeline *p, vk_draw_ctx *dc, const VkViewport *vp,
                      uint32_t vindex, uint32_t instance,
                      float *sx, float *sy);

/* Compute dispatch entry (cpu_backend.c). */
VkResult cpu_dispatch(vk_command_buffer *cb, vk_draw_ctx *dc,
                      uint32_t gx, uint32_t gy, uint32_t gz);

/* Locate the pipeline's GLCompute entry point and its module (cpu_backend.c). */
const spirv_entry *cpu_find_compute(vk_pipeline *p, const spirv_module **mod);

#ifdef VULKAN_NEON_JIT
void cpu_neon_free(vk_pipeline *p);
int cpu_neon_vertex(vk_pipeline *p, spirv_resources *res);
int cpu_neon_dispatch(vk_pipeline *p, const spirv_resources *res,
                       uint32_t gx, uint32_t gy, uint32_t gz);
int cpu_neon_fragments(vk_pipeline *p, vk_draw_ctx *dc, unsigned count,
                        const float fc[4][4], const float vary[4][CPU_MAX_VARYING][4],
                        int front, float rgba[4][4], unsigned *alive);
#endif

#endif /* VULKAN_CPU_PRIV_H */
