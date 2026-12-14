/* In-process CPU shader JIT. All failed compilation/reflection/resource checks
 * return before observable writes, leaving the SPIR-V interpreter available. */
#include "cpu_priv.h"
#ifdef VULKAN_NEON_JIT
#include "neoncompiler.h"
#include "spirv_to_glsl.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

typedef struct {
    struct pglc_program program;
    spirv_glsl_info info[PGLC_STAGE_COUNT];
    void *entry[PGLC_STAGE_COUNT];
    uint32_t *uniforms[PGLC_STAGE_COUNT];
    int attempted;
    unsigned executed;
} cpu_neon_program;

static void note_execution(cpu_neon_program *n, unsigned kind)
{
    if (!(n->executed & (1u << kind))) {
        n->executed |= 1u << kind;
        if (getenv("NEON_JIT_LOG"))
            fprintf(stderr, "NEONJIT Vulkan: executed %s\n",
                    kind == PGLC_STAGE_VERTEX ? "VS" :
                    kind == PGLC_STAGE_FRAGMENT ? "FS" : "CS");
    }
}

static int io_location(const neon_io_map *io, const char *prefix)
{
    size_t n = strlen(prefix);
    char *end;
    long loc;
    if (strncmp(io->name, prefix, n)) return -1;
    loc = strtol(io->name + n, &end, 10);
    return *end || end == io->name + n || loc < 0 || loc >= SPIRV_MAX_LOCATIONS
         ? -1 : (int)loc;
}

static int stage_valid(const struct pglc_stage *st, unsigned kind)
{
    const neon_stage_meta *m = st->backend;
    unsigned i;
    int position = 0;
    if (!st->code_words || !m) return 0;
    /* Samplers are bridged per lane for fragments only (see cpu_sample2D). */
    if (m->num_samplers && kind != PGLC_STAGE_FRAGMENT) return 0;
    /* The CPU rasterizer currently has no fragment-depth output route. */
    if (kind == PGLC_STAGE_FRAGMENT && m->writes_depth) return 0;
    for (i = 0; i < m->num_inputs; i++) {
        const neon_io_map *io = &m->inputs[i];
        if (io->slot >= NEON_MAX_IO || io->num_components > 4 || io->flat) return 0;
        if (kind == PGLC_STAGE_VERTEX) {
            if (io_location(io, "attr") < 0) return 0;
        } else if (io->location != 0 && io->location != 24 &&
                   io_location(io, "vary") < 0) return 0;
    }
    for (i = 0; i < m->num_outputs; i++) {
        const neon_io_map *io = &m->outputs[i];
        if (io->slot >= NEON_MAX_IO || io->num_components > 4) return 0;
        if (kind == PGLC_STAGE_VERTEX) {
            if (io->location == 0 && io->num_components == 4) position = 1;
            else if (io->location == 12 && io->num_components == 1) continue;
            else if (io_location(io, "vary") < 0) return 0;
        } else if (kind == PGLC_STAGE_FRAGMENT &&
                   io->location != 2 && io->location != 4) return 0;
    }
    return kind != PGLC_STAGE_VERTEX || position;
}

static cpu_neon_program *prepare(vk_pipeline *p)
{
    cpu_neon_program *n = p->cpu_neon_data;
    char *src[PGLC_STAGE_COUNT] = {0};
    char err[192] = {0};
    unsigned i;
    if (n) return n;
    n = calloc(1, sizeof(*n));
    if (!n) return NULL;
    p->cpu_neon_data = n;
    n->attempted = 1;
    { const char *enabled = getenv("NEON_JIT");
      if (enabled && !strcmp(enabled, "0")) return n; }
    for (i = 0; i < p->num_stages; i++) {
        const vk_pipeline_stage *st = &p->stages[i];
        unsigned kind, model;
        const spirv_entry *ep;
        if (st->stage == VK_SHADER_STAGE_VERTEX_BIT) {
            kind = PGLC_STAGE_VERTEX; model = SPIRV_EXEC_VERTEX;
        } else if (st->stage == VK_SHADER_STAGE_FRAGMENT_BIT) {
            kind = PGLC_STAGE_FRAGMENT; model = SPIRV_EXEC_FRAGMENT;
        } else if (st->stage == VK_SHADER_STAGE_COMPUTE_BIT) {
            kind = PGLC_STAGE_COMPUTE; model = SPIRV_EXEC_GLCOMPUTE;
        } else goto done;
        if (!st->module || !st->module->module) goto done;
        ep = spirv_find_entry(st->module->module, st->entry[0] ? st->entry : NULL, model);
        if (!ep || src[kind]) goto done;
        src[kind] = spirv_to_glsl_cpu(st->module->module, ep, &n->info[kind], err, sizeof(err));
        if (!src[kind]) goto done;
    }
    if (p->bind_point == VK_PIPELINE_BIND_POINT_COMPUTE) {
        if (!src[PGLC_STAGE_COMPUTE] ||
            !neonc_compile_compute_raw(src[PGLC_STAGE_COMPUTE], &n->program)) goto done;
    } else {
        if (!src[PGLC_STAGE_VERTEX] || !src[PGLC_STAGE_FRAGMENT] ||
            !neonc_compile_glsl(src[PGLC_STAGE_VERTEX], src[PGLC_STAGE_FRAGMENT], &n->program)) goto done;
    }
    for (i = 0; i < PGLC_STAGE_COUNT; i++) {
        struct pglc_stage *st = &n->program.stage[i];
        if (!stage_valid(st, i)) continue;
        n->uniforms[i] = calloc(st->uniform_blob_dwords ? st->uniform_blob_dwords : 1, 4);
        if (n->uniforms[i]) n->entry[i] = neon_jit_load(st->code, st->code_words, NULL, 0);
    }
done:
    if (getenv("NEON_JIT_LOG")) {
        fprintf(stderr, "NEONJIT Vulkan: VS=%d FS=%d CS=%d %s %s\n",
                n->entry[PGLC_STAGE_VERTEX] != NULL,
                n->entry[PGLC_STAGE_FRAGMENT] != NULL,
                n->entry[PGLC_STAGE_COMPUTE] != NULL, err, n->program.log);
    }
    for (i = 0; i < PGLC_STAGE_COUNT; i++) free(src[i]);
    return n;
}

void cpu_neon_free(vk_pipeline *p)
{
    cpu_neon_program *n = p ? p->cpu_neon_data : NULL;
    unsigned i;
    if (!n) return;
    for (i = 0; i < PGLC_STAGE_COUNT; i++) {
        if (n->entry[i]) neon_jit_free(n->entry[i], n->program.stage[i].code_words);
        free(n->uniforms[i]);
    }
    neonc_program_free(&n->program);
    free(n);
    p->cpu_neon_data = NULL;
}

static const spirv_binding *binding(const spirv_resources *r, unsigned set, unsigned index)
{
    unsigned i;
    for (i = 0; i < r->num_bindings; i++)
        if (r->bindings[i].set == set && r->bindings[i].binding == index)
            return &r->bindings[i];
    return NULL;
}

static int pack(cpu_neon_program *n, unsigned kind, const spirv_resources *r)
{
    const struct pglc_stage *st = &n->program.stage[kind];
    const spirv_glsl_info *info = &n->info[kind];
    unsigned i;
    int j;
    for (i = 0; i < st->num_uniform_bindings; i++) {
        const struct pglc_uniform_binding *u = &st->uniform_bindings[i];
        const spirv_glsl_flat *f = NULL;
        const void *data;
        size_t size;
        for (j = 0; j < info->num_flat; j++)
            if (!strcmp(u->name, info->flat[j].name)) { f = &info->flat[j]; break; }
        if (!f || f->comps != u->num_components ||
            u->dword_offset + u->num_components > st->uniform_blob_dwords) return 0;
        if (f->is_push) { data = r->push; size = r->push_size; }
        else {
            const spirv_binding *b = binding(r, f->set, f->binding);
            if (!b || b->kind != SPIRV_RES_UNIFORM_BUFFER) return 0;
            data = b->data; size = b->size;
        }
        if (!data || f->offset > size || (size_t)f->comps * 4 > size - f->offset) return 0;
        memcpy(n->uniforms[kind] + u->dword_offset, (const char *)data + f->offset, f->comps * 4);
    }
    return 1;
}

int cpu_neon_dispatch(vk_pipeline *p, const spirv_resources *r,
                       uint32_t gx, uint32_t gy, uint32_t gz)
{
    cpu_neon_program *n = prepare(p);
    const unsigned kind = PGLC_STAGE_COMPUTE;
    const neon_stage_meta *m;
    void *ssbo[NEON_MAX_SSBOS] = {0};
    uint32_t ids[7] = {0, 0, 0, 0, gx, gy, gz};
    uint64_t count;
    unsigned i;
    int j;
    if (!n || !n->entry[kind] || !pack(n, kind, r)) return 0;
    m = n->program.stage[kind].backend;
    count = (uint64_t)m->local_size[0] * m->local_size[1] * m->local_size[2];
    if (!count || count > 256) return 0;
    for (i = 0; i < m->num_ssbos; i++) {
        unsigned slot = m->ssbo_bindings[i];
        const spirv_binding *b = NULL;
        if (slot >= NEON_MAX_SSBOS) return 0;
        for (j = 0; j < n->info[kind].num_bindings; j++) {
            const spirv_glsl_binding *g = &n->info[kind].bindings[j];
            if (g->kind == SPIRV_RES_STORAGE_BUFFER && g->binding == slot)
                b = binding(r, g->set, g->binding_src);
        }
        if (!b || b->kind != SPIRV_RES_STORAGE_BUFFER || !b->data) return 0;
        ssbo[slot] = b->data;
    }
    for (ids[2] = 0; ids[2] < gz; ids[2]++)
        for (ids[1] = 0; ids[1] < gy; ids[1]++)
            for (ids[0] = 0; ids[0] < gx; ids[0]++)
                for (ids[3] = 0; ids[3] < count; ids[3] += 4) {
                    unsigned lanes = count - ids[3] < 4 ? (unsigned)(count - ids[3]) : 4;
                    ((neon_cs_kernel)n->entry[kind])(n->uniforms[kind], ssbo, NULL, ids, (1u << lanes) - 1);
                }
    if (gx && gy && gz) note_execution(n, kind);
    return 1;
}

int cpu_neon_vertex(vk_pipeline *p, spirv_resources *r)
{
    cpu_neon_program *n = prepare(p);
    const unsigned kind = PGLC_STAGE_VERTEX;
    const neon_stage_meta *m;
    float in[NEON_MAX_IO * 16] = {0}, out[NEON_MAX_IO * 16] = {0};
    unsigned i, c;
    if (!n || !n->entry[kind] || !pack(n, kind, r)) return 0;
    m = n->program.stage[kind].backend;
    for (i = 0; i < m->num_inputs; i++) {
        const neon_io_map *io = &m->inputs[i];
        int loc = io_location(io, "attr");
        for (c = 0; c < io->num_components; c++) in[io->slot * 16 + c * 4] = r->in_loc[loc][c];
    }
    ((neon_vs_kernel)n->entry[kind])(in, n->uniforms[kind], out, 1);
    note_execution(n, kind);
    for (i = 0; i < m->num_outputs; i++) {
        const neon_io_map *io = &m->outputs[i];
        float *dst;
        if (io->location == 0) { dst = r->position; r->wrote_position = 1; }
        else if (io->location == 12) continue; /* Rasterizer ignores point size. */
        else {
            int loc = io_location(io, "vary");
            dst = r->out_loc[loc];
            if ((unsigned)loc + 1 > r->num_out_loc) r->num_out_loc = loc + 1;
        }
        for (c = 0; c < io->num_components; c++) dst[c] = out[io->slot * 16 + c * 4];
    }
    return 1;
}

/* Per-lane texture bridge for JIT fragments.  Mirrors the interpreter's
 * OpImageSampleImplicitLod exactly: truncated nearest texel, clamped to the
 * border, RGBA8 widened by /255 (16-byte formats copied verbatim). */
typedef struct {
    const spirv_resources *res;
    const spirv_glsl_info *info;
} cpu_samp_user;

static void cpu_sample2D(void *user, uint32_t unit, float u, float v, float rgba[4])
{
    const cpu_samp_user *s = user;
    const spirv_binding *b = NULL;
    uint8_t *p;
    size_t off;
    int j, x, y, i;
    rgba[0] = rgba[1] = rgba[2] = rgba[3] = 0.0f;
    for (j = 0; j < s->info->num_bindings; j++) {
        const spirv_glsl_binding *g = &s->info->bindings[j];
        if (g->kind == SPIRV_RES_COMBINED_IMAGE_SAMPLER && g->binding == unit) {
            b = binding(s->res, g->set, g->binding_src);
            break;
        }
    }
    if (!b || !b->data || !b->width || !b->height) return;
    x = (int)(u * (float)b->width);
    y = (int)(v * (float)b->height);
    if (x < 0) x = 0;
    if (y < 0) y = 0;
    if ((uint32_t)x >= b->width) x = (int)b->width - 1;
    if ((uint32_t)y >= b->height) y = (int)b->height - 1;
    off = ((size_t)y * b->width + (size_t)x) * (b->bpp ? b->bpp : 4);
    p = (uint8_t *)b->data + off;
    if (b->bpp == 16) memcpy(rgba, p, 16);
    else for (i = 0; i < 4; i++) rgba[i] = p[i] / 255.0f;
}

int cpu_neon_fragments(vk_pipeline *p, vk_draw_ctx *dc, unsigned count,
                        const float fc[4][4], const float vary[4][CPU_MAX_VARYING][4],
                        int front, float rgba[4][4], unsigned *alive)
{
    cpu_neon_program *n = prepare(p);
    const unsigned kind = PGLC_STAGE_FRAGMENT;
    const neon_stage_meta *m;
    spirv_resources r;
    float in[NEON_MAX_IO * 16] = {0}, out[NEON_MAX_IO * 16] = {0};
    unsigned i, c, l;
    if (!n || !n->entry[kind] || count < 1 || count > 4) return 0;
    memset(&r, 0, sizeof(r));
    if (cpu_fill_bindings(dc, &r) || !pack(n, kind, &r)) return 0;
    m = n->program.stage[kind].backend;
    for (i = 0; i < m->num_inputs; i++) {
        const neon_io_map *io = &m->inputs[i];
        int loc = io_location(io, "vary");
        for (l = 0; l < count; l++)
            for (c = 0; c < io->num_components; c++) {
                float *dst = &in[io->slot * 16 + c * 4 + l];
                if (io->location == 0) *dst = fc[l][c];
                else if (io->location == 24) { uint32_t b = front != 0; memcpy(dst, &b, 4); }
                else *dst = vary[l][loc][c];
            }
    }
    cpu_samp_user su = { &r, &n->info[kind] };
    neon_samp_ctx samp = { &su, cpu_sample2D };
    ((neon_fs_kernel)n->entry[kind])(in, n->uniforms[kind],
                                    m->num_samplers ? &samp : NULL,
                                    out, (1u << count) - 1, alive);
    note_execution(n, kind);
    memset(rgba, 0, 4 * 4 * sizeof(float));
    for (i = 0; i < m->num_outputs; i++)
        for (l = 0; l < count; l++)
            for (c = 0; c < m->outputs[i].num_components; c++)
                rgba[l][c] = out[m->outputs[i].slot * 16 + c * 4 + l];
    return 1;
}
#endif
