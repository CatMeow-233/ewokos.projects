/*
 * cpu_priv.h - shared internals of the software (CPU) device back-end.  The
 * back-end executes recorded draw/dispatch commands with the SPIR-V
 * interpreter (src/spirv), optionally accelerated by the CPU SIMD shader JIT.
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

/* ---- per-draw session ------------------------------------------------------
 * Descriptor/push-constant resolution, the vertex-attribute fetch plan and the
 * JIT uniform pack are invariant for the whole draw (Vulkan forbids updating
 * bound descriptors/push constants while a draw executes), so they are resolved
 * ONCE here instead of per vertex / per 4-pixel span.  `res` doubles as the
 * interpreter's zero-initialised resource template: its location arrays stay
 * zero for the session's lifetime, so a per-invocation memcpy of the template
 * reproduces the old memset+cpu_fill_bindings state exactly. */
typedef struct cpu_attr_plan {
    const uint8_t *base;      /* vb host base + draw offset (NULL = unbound) */
    uint32_t stride;
    uint32_t offset;
    uint32_t location;
    VkFormat format;
} cpu_attr_plan;

typedef struct cpu_draw_sess {
    const vk_draw_ctx *dc;
    spirv_resources res;
    int res_ok;
    cpu_attr_plan attr[VK_MAX_VERTEX_ATTRIBUTES];
    uint32_t num_attrs;
#ifdef VULKAN_SHADER_JIT
    int sjit_vs, sjit_fs;     /* JIT kernels packed & usable for this draw */
#endif
} cpu_draw_sess;

void cpu_sess_init(const vk_draw_ctx *dc, cpu_draw_sess *s);

/* Decode one vertex attribute texel to RGBA floats (cpu_raster.c); unsupported
 * formats leave the {0,0,0,1} default.  Shared with the JIT vertex fetch. */
void cpu_decode_attr(VkFormat f, const uint8_t *p, float *out);

/* ---- vertex output (cpu_raster.c) ----------------------------------------- */
typedef struct {
    float clip[4];                     /* raw clip-space position (VS out)   */
    float sx, sy, sz;                  /* framebuffer-space position         */
    float inv_w;
    float vary[CPU_MAX_VARYING][4];    /* perspective-divided varyings        */
    uint32_t num_vary;                 /* active varying slots the VS wrote   */
    int   valid;
} vtx_out;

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

#ifdef VULKAN_SHADER_JIT
void cpu_sjit_free(vk_pipeline *p);
/* Prepare the pipeline's JIT kernels and pack VS/FS uniforms + resolve the FS
 * sampler table from the session's bindings, once per draw.  Sets s->sjit_vs /
 * s->sjit_fs; a failure leaves the flag 0 (interpreter fallback). */
void cpu_sjit_draw_begin(vk_pipeline *p, cpu_draw_sess *s);
/* VS for one vertex straight into `o` (attribute plan + packed uniforms; no
 * per-vertex binding walk / uniform pack).  Returns 1 on success. */
int cpu_sjit_vertex_s(vk_pipeline *p, const cpu_draw_sess *s,
                      uint32_t vindex, uint32_t instance, vtx_out *o);
int cpu_sjit_dispatch(vk_pipeline *p, const spirv_resources *res,
                       uint32_t gx, uint32_t gy, uint32_t gz);
/* FS for one <=4-pixel batch using the draw's packed uniforms / sampler table.
 * Returns 1 on success (rgba/alive filled), 0 to fall back per lane. */
int cpu_sjit_fragments_s(vk_pipeline *p, const cpu_draw_sess *s, unsigned count,
                         const float fc[4][4], const float vary[4][CPU_MAX_VARYING][4],
                         int front, float rgba[4][4], unsigned *alive);
#endif

#endif /* VULKAN_CPU_PRIV_H */
