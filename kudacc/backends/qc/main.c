/*
 * kudacc-qc - kudacc backend executable: kmeta sidecar -> Adreno 690 image.
 *
 * Compiles each kernel's embedded GLSL ES 3.10 compute shader through the
 * shared pglcompiler frontend + the A690 adrenocompiler (ir3) backend, then
 * packs all kernels into one Adreno image (q8b_kuda_header + records + a6xx
 * adreno_prog_blob_t payloads) that the qcom8gen3 kuda module loader + libkuda
 * consume unchanged - the same container tools/generate.c emits, but driven by
 * kfe metadata instead of a hand-written kernel_spec[] table.
 *
 * Parameter placement mirrors generate.c / the Adreno launch path (backend.c):
 *   pointer arg -> SSBO binding in pointer-ordinal order (UAV slot == linked
 *                  block, remapped through pglc_fe_ssbo_binding); the launcher
 *                  binds the buffer VA by declared binding.
 *   scalar arg  -> default-block uniform "p<ordinal>", reflected to a dword
 *                  offset in the per-draw uniform blob (rec.scalars[]).
 *   param window at param_base 0x160 holds every argument by ordinal so the
 *                  core can pack args (kuda_launch_cfg.params) exactly as the
 *                  cubin path does; rec.params[] records offset/size.
 *
 * gridDim: codegen emits u_gdimx/y/z uniforms (shared with the nv backend).
 * Here, as in kudacc-nv, they are rewritten to load_num_workgroups, which ir3
 * lowers to the IR3_DP_CS(num_work_groups_x) driver param the g2dd daemon
 * already fills from the dispatch grid (adreno_3d.c).  No runtime uniform
 * wiring and no record-format change are needed: the Adreno image stays v1.
 *
 * blockDim: codegen emits u_bdimx/y/z uniforms.  They are rewritten to
 * load_workgroup_size as well, but WITHOUT info.workgroup_size_variable, so
 * nir_lower_compute_system_values() folds them to the shader's declared
 * local_size.  That is the correct value here: the Adreno blob carries a fixed
 * local_size (adreno_backend.c rejects a variable-size variant) and the Adreno
 * launcher reshapes every dispatch to rec->local_size, so the constant is
 * exactly the workgroup size the hardware runs with -- the same value
 * gl_WorkGroupSize produced before.  The u_bdim slots stay reserved in the
 * uniform blob, like u_gdim's.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdarg.h>

#include "kmeta.h"
#include "kcaps.h"
#include "kmeta_contract.h"
#include "pglcompiler.h"
#include "pglcompiler_frontend.h"
#include "adreno_backend.h"
#include "adreno_pglc.h"
#include <adreno/adreno_prog.h>
#include "q8b_kuda_image.h"

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"

static void die(const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    fprintf(stderr, "kudacc-qc: ");
    vfprintf(stderr, fmt, ap);
    fprintf(stderr, "\n");
    va_end(ap);
    exit(1);
}

static uint8_t *read_file(const char *path, size_t *n)
{
    FILE *f = fopen(path, "rb");
    if (!f) die("cannot open %s", path);
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz < 0) die("cannot size %s", path);
    uint8_t *p = (uint8_t *)malloc((size_t)sz + 1);
    if (!p) die("out of memory");
    if (fread(p, 1, (size_t)sz, f) != (size_t)sz) die("short read %s", path);
    fclose(f);
    p[sz] = 0;
    *n = (size_t)sz;
    return p;
}

/* uniform reflection lookup: dword offset of a named scalar uniform, or
 * UINT32_MAX when the kernel never reads it (dead-stripped by the linker) */
static uint32_t unif_dword(const struct pglc_stage *st, const char *name)
{
    for (uint32_t i = 0; i < st->num_uniform_bindings; i++)
        if (!strcmp(st->uniform_bindings[i].name, name))
            return st->uniform_bindings[i].dword_offset;
    return UINT32_MAX;
}

/* Rewrite u_gdim{xyz} uniform loads to load_num_workgroups components (the
 * ir3 driver params the daemon fills from the dispatch grid).  Runs on the
 * linked NIR before the backend clones it.  Identical to kudacc-nv. */
static void lower_grid_dim(nir_shader *nir, const uint32_t byte[3])
{
    nir_foreach_function_impl(impl, nir) {
        nir_builder b = nir_builder_create(impl);
        nir_foreach_block(block, impl) {
            nir_foreach_instr_safe(instr, block) {
                if (instr->type != nir_instr_type_intrinsic)
                    continue;
                nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                if (intr->intrinsic != nir_intrinsic_load_uniform ||
                    intr->def.num_components != 1)
                    continue;
                uint32_t off = nir_intrinsic_base(intr);
                for (int i = 0; i < 3; i++) {
                    if (byte[i] == UINT32_MAX || off != byte[i])
                        continue;
                    b.cursor = nir_before_instr(instr);
                    nir_def *grid = nir_load_num_workgroups(&b);
                    nir_def *comp = nir_channel(&b, grid, i);
                    nir_def_rewrite_uses(&intr->def, comp);
                    nir_instr_remove(instr);
                    break;
                }
            }
        }
    }
}

/* Rewrite u_bdim{xyz} uniform loads to load_workgroup_size components, which
 * nir_lower_compute_system_values() folds to the declared local_size because
 * info.workgroup_size_variable stays false (see the header comment).  Runs on
 * the linked NIR before the backend clones it, like lower_grid_dim. */
static void lower_block_dim(nir_shader *nir, const uint32_t byte[3])
{
    nir_foreach_function_impl(impl, nir) {
        nir_builder b = nir_builder_create(impl);
        nir_foreach_block(block, impl) {
            nir_foreach_instr_safe(instr, block) {
                if (instr->type != nir_instr_type_intrinsic)
                    continue;
                nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                if (intr->intrinsic != nir_intrinsic_load_uniform ||
                    intr->def.num_components != 1)
                    continue;
                uint32_t off = nir_intrinsic_base(intr);
                for (int i = 0; i < 3; i++) {
                    if (byte[i] == UINT32_MAX || off != byte[i])
                        continue;
                    b.cursor = nir_before_instr(instr);
                    nir_def *bdim = nir_load_workgroup_size(&b);
                    nir_def *comp = nir_channel(&b, bdim, i);
                    nir_def_rewrite_uses(&intr->def, comp);
                    nir_instr_remove(instr);
                    break;
                }
            }
        }
    }
}

/* pad the blob stream to an 8-byte boundary (q8b_kuda_record.blob_offset) */
static int align_records(FILE *out, uint32_t *offset)
{
    uint32_t aligned = (*offset + 7u) & ~7u;
    while (*offset < aligned) {
        if (fputc(0, out) == EOF)
            return 0;
        (*offset)++;
    }
    return 1;
}

/* The single capability declaration for this target.  warp_lanes is the CUDA
 * logical warp the source programs against; subgroup_lanes stays 0 until this
 * backend declares its physical wave, so the two are never conflated. */
static void emit_caps(void)
{
    struct kcaps c;
    memset(&c, 0, sizeof c);
    c.target = "qcom8gen3";
    c.arch = "a690";
    c.backend = "kudacc-qc";
    c.container = "q8b";
    c.glsl_profile = "320 es";
    c.pointer_bytes = 8;
    c.param_base = KMETA_PARAM_BASE;
    c.max_params = Q8B_KUDA_MAX_PARAMS;
    c.max_ssbo = Q8B_KUDA_MAX_SSBO;
    c.warp_lanes = 32;
    c.feat[KCAP_INT64].hw = 1;
    c.feat[KCAP_FP64].hw = 1;
    c.feat[KCAP_FP16].hw = 1;
    /* Integer SSBO atomicAdd emits for this target too, but there is no
     * 8gen3 board available, so runtime/tested stay 0. */
    c.feat[KCAP_ATOMICS].hw = 1;
    c.feat[KCAP_ATOMICS].compiler = 1;
    /* __threadfence(): ir3 lowers the device-scope memory barrier itself;
     * no board available, so runtime/tested stay 0. */
    c.feat[KCAP_THREADFENCE].hw = 1;
    c.feat[KCAP_THREADFENCE].compiler = 1;
    /* Divergent-flow shuffle lowering is a configuration decision, not a
     * fixed target property: declare what this build actually does. */
    c.feat[KCAP_DIV_SHFL].hw = 1;
    {
        const char *e = getenv("KUDACC_DIV_SHFL");
        c.feat[KCAP_DIV_SHFL].compiler = (e && e[0] == '1') ? 1 : 0;
    }
    c.feat[KCAP_WARP_SHUFFLE].hw = 1;
    c.feat[KCAP_WARP_SHUFFLE].compiler = 1;
    c.feat[KCAP_WARP_SHUFFLE].runtime = 1;
    kcaps_emit_json(&c, stdout);
}

int main(int argc, char **argv)
{
    const char *inpath = NULL, *outpath = NULL, *reportpath = NULL;
    struct kcap_list report;
    memset(&report, 0, sizeof report);
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--caps")) { emit_caps(); return 0; }
        else if (!strcmp(argv[i], "-o") && i + 1 < argc) outpath = argv[++i];
        else if (!strcmp(argv[i], "--report") && i + 1 < argc)
            reportpath = argv[++i];
        else if (!inpath) inpath = argv[i];
        else die("unexpected argument %s", argv[i]);
    }
    if (!inpath || !outpath)
        die("usage: kudacc-qc <sidecar.kmeta> -o <out.q8b> "
            "[--report <file>] [--caps]");

    size_t sc_n = 0;
    uint8_t *sc = read_file(inpath, &sc_n);
    /* Fail-closed consumer gate: refuse any sidecar violating the kmeta
     * semantic contract (kmeta_contract.h C01..C15) before compiling it. */
    {
        struct kmeta_contract_report rep;
        if (kmeta_contract_check(sc, sc_n, &rep) != 0) {
            char det[256];
            kmeta_contract_format(&rep, det, sizeof det);
            die("kmeta contract violation: %s", det);
        }
    }
    struct kmeta_header h;
    memcpy(&h, sc, sizeof h);
    const uint8_t *payload = sc + sizeof h +
        (size_t)h.kernel_count * sizeof(struct kmeta_kernel);

    struct q8b_kuda_record *records =
        (struct q8b_kuda_record *)calloc(h.kernel_count, sizeof(*records));
    if (!records) die("out of memory");

    FILE *out = fopen(outpath, "w+b");
    if (!out) die("cannot create %s", outpath);
    struct q8b_kuda_header header;
    memset(&header, 0, sizeof header);
    header.magic = Q8B_KUDA_MAGIC;
    header.version = Q8B_KUDA_VERSION;
    header.header_bytes = sizeof header;
    header.kernel_count = h.kernel_count;
    uint32_t offset = sizeof header + h.kernel_count * sizeof(*records);
    fwrite(&header, 1, sizeof header, out);
    fwrite(records, sizeof(*records), h.kernel_count, out);

    pglc_set_version(Q8B_KUDA_ARCH);

    int ok = 1;
    for (uint32_t ki = 0; ki < h.kernel_count && ok; ki++) {
        const struct kmeta_kernel *rp = (const struct kmeta_kernel *)
            (sc + sizeof h + (size_t)ki * sizeof(struct kmeta_kernel));
        struct kmeta_kernel r;
        memcpy(&r, rp, sizeof r);
        char *src = (char *)malloc((size_t)r.glsl_bytes + 1);
        if (!src) die("out of memory");
        memcpy(src, payload + r.glsl_offset, r.glsl_bytes);
        src[r.glsl_bytes] = 0;

        char log[4096] = {0};
        struct pglc_fe_shaders *sh = NULL;
        /* QC profile: GLSL ES 3.20, with the target's declared SSBO limits. */
        if (!pglc_fe_compile_compute_profile(src, adreno_be_nir_options(),
                                             320, true, Q8B_KUDA_MAX_SSBO,
                                             1u << 27, &sh, log, sizeof(log)))
            die("%s: frontend: %s", r.name, log);
        nir_shader *cs = pglc_fe_nir(sh, PGLC_STAGE_COMPUTE);
        if (!cs) die("%s: no compute NIR", r.name);

        struct pglc_stage st;
        memset(&st, 0, sizeof st);
        if (!pglc_fe_build_uniform_bindings(cs, &st))
            die("%s: out of memory reflecting uniforms", r.name);

        uint32_t gdim[3] = { UINT32_MAX, UINT32_MAX, UINT32_MAX };
        if (r.grid_dim_present) {
            const char *gn[3] = { "u_gdimx", "u_gdimy", "u_gdimz" };
            for (int i = 0; i < 3; i++) {
                uint32_t dw = unif_dword(&st, gn[i]);
                gdim[i] = (dw == UINT32_MAX) ? UINT32_MAX : dw * 4u;
            }
            lower_grid_dim(cs, gdim);
        }
        uint32_t bdim[3] = { UINT32_MAX, UINT32_MAX, UINT32_MAX };
        if (r.block_dim_present) {
            const char *bn[3] = { "u_bdimx", "u_bdimy", "u_bdimz" };
            for (int i = 0; i < 3; i++) {
                uint32_t dw = unif_dword(&st, bn[i]);
                bdim[i] = (dw == UINT32_MAX) ? UINT32_MAX : dw * 4u;
            }
            lower_block_dim(cs, bdim);
        }

        struct adreno_be_result be;
        memset(&be, 0, sizeof be);
        if (!adreno_be_compile_compute(cs, &be, log, sizeof(log)))
            die("%s: backend: %s", r.name, log);

        /* SSBO slot i == linked block i -> declared layout(binding): the
         * daemon binds buffers by declared binding (same remap as the nv
         * backend and adreno_pglc.cpp). */
        uint32_t nblk = pglc_fe_num_ssbos(sh);
        for (uint32_t i = 0; i < be.st.num_ssbo; i++)
            be.st.ssbo_binding[i] = (i < nblk) ? pglc_fe_ssbo_binding(sh, i) : i;

        /* Pack the backend result into a neutral pglc_program so the shared
         * adreno_blob.c serializer lays out the adreno_prog_blob_t wire format
         * (mirrors adreno_pglc.cpp pack_stage; ownership of bin + the two
         * snapshot arrays moves into prog, released by pglc_program_free). */
        struct pglc_program prog;
        memset(&prog, 0, sizeof prog);
        struct pglc_stage *ps = &prog.stage[PGLC_STAGE_COMPUTE];
        memcpy(ps->local_size, be.st.local_size, sizeof ps->local_size);
        struct adreno_pglc_stage *ab =
            (struct adreno_pglc_stage *)calloc(1, sizeof *ab);
        if (!ab) die("out of memory");
        *ab = be.st;
        be.st.imm_values = NULL;
        be.st.constant_data = NULL;
        ps->backend = ab;
        ps->code = be.bin;
        ps->code_words = be.bin_words;
        be.bin = NULL;
        be.bin_words = 0;
        ps->uniform_blob_dwords = st.uniform_blob_dwords;
        prog.success = true;

        uint32_t blob_bytes = pglc_program_serialize(&prog, NULL, NULL, NULL, 0);
        uint8_t *blob = blob_bytes ? (uint8_t *)malloc(blob_bytes) : NULL;
        if (!blob || pglc_program_serialize(&prog, NULL, NULL, blob,
                                            blob_bytes) != blob_bytes)
            die("%s: serialization failed", r.name);

        const adreno_prog_blob_t *bh = (const adreno_prog_blob_t *)blob;
        const adreno_prog_kernel_t *ak = &bh->kern[0];
        if (bh->magic != ADRENO_PROG_MAGIC ||
            bh->version != ADRENO_PROG_VERSION ||
            blob_bytes != sizeof(*bh) + bh->payload_bytes ||
            ak->num_ssbo != r.pointer_count || ak->num_samp != 0 ||
            !ps->local_size[0] || !ps->local_size[1] || !ps->local_size[2])
            die("%s: incompatible kernel reflection", r.name);

        /* Build the record from kfe metadata + ir3 reflection (generate.c
         * build_one, with kernel_spec[] replaced by the sidecar). */
        struct q8b_kuda_record *rec = &records[ki];
        memset(rec, 0, sizeof *rec);
        snprintf(rec->name, sizeof rec->name, "%s", r.name);
        rec->nparams = r.nparams;
        rec->param_base = KMETA_PARAM_BASE;
        rec->pointer_count = r.pointer_count;
        rec->uniform_dwords = st.uniform_blob_dwords;
        uint32_t param_offset = 0;
        for (uint32_t pi = 0; pi < r.nparams; pi++) {
            const struct kmeta_param *p = &r.params[pi];
            uint32_t size = p->size;
            param_offset = (param_offset + size - 1u) & ~(size - 1u);
            rec->params[pi].ordinal = p->ordinal;
            rec->params[pi].offset = (uint16_t)param_offset;
            rec->params[pi].size = p->size;
            rec->params[pi].flags =
                (p->flags & KMETA_PARAM_ROWS) ? Q8B_KUDA_PARAM_ROWS : 0;
            param_offset += size;
            if (p->kind == KMETA_ARG_SCALAR) {
                char nm[24];
                snprintf(nm, sizeof nm, "p%u", p->ordinal);
                uint32_t dw = unif_dword(&st, nm);
                if (dw != UINT32_MAX) {
                    rec->scalars[rec->scalar_count].ordinal = p->ordinal;
                    rec->scalars[rec->scalar_count].uniform_dword = (uint16_t)dw;
                    rec->scalar_count++;
                }
            }
        }
        rec->param_total = (uint16_t)((param_offset + 3u) & ~3u);
        for (uint32_t p = 0; p < r.pointer_count; p++)
            rec->pointer_ordinals[p] = (uint8_t)r.pointer_ordinals[p];
        rec->rows_per_group = r.rows_per_group;

        uint32_t nmask = unif_dword(&st, "u_null_mask");
        if (nmask != UINT32_MAX) {
            rec->null_mask_dword = (uint16_t)nmask;
            rec->null_mask_present = 1;
        }
        memcpy(rec->local_size, ps->local_size, sizeof rec->local_size);
        /* ak is the backend's own blob kernel, so this is ir3's true shared
         * requirement -- not the sidecar's source-declared accounting, which
         * omits scratch that lowering adds.  The launcher allocates from here. */
        rec->shared_size = ak->shared_size;
        rec->frame_size = ak->pvtmem_size;
        rec->reg_count = (uint32_t)ak->max_reg + 1u;
        rec->cbank0_size = rec->param_total + rec->uniform_dwords * 4u;

        /* Every reflected uniform must be accounted for: a scalar param, the
         * null mask, or a gridDim/blockDim component (rewritten to driver
         * params / the declared local_size, so present in the frontend
         * reflection but never packed by the launch). */
        uint32_t ngdim = 0;
        if (r.grid_dim_present) {
            if (unif_dword(&st, "u_gdimx") != UINT32_MAX) ngdim++;
            if (unif_dword(&st, "u_gdimy") != UINT32_MAX) ngdim++;
            if (unif_dword(&st, "u_gdimz") != UINT32_MAX) ngdim++;
        }
        uint32_t nbdim = 0;
        if (r.block_dim_present) {
            if (unif_dword(&st, "u_bdimx") != UINT32_MAX) nbdim++;
            if (unif_dword(&st, "u_bdimy") != UINT32_MAX) nbdim++;
            if (unif_dword(&st, "u_bdimz") != UINT32_MAX) nbdim++;
        }
        if (st.num_uniform_bindings !=
                rec->scalar_count + rec->null_mask_present + ngdim + nbdim)
            die("%s: unexpected uniform reflection (%u bindings, %u scalars, "
                "%u null_mask, %u gridDim, %u blockDim)", r.name,
                st.num_uniform_bindings, rec->scalar_count,
                rec->null_mask_present, ngdim, nbdim);
        if (rec->rows_per_group && r.rows_per_group > 0xffffu)
            die("%s: rows_per_group out of range", r.name);

        if (!align_records(out, &offset))
            die("%s: output failure", r.name);
        rec->blob_offset = offset;
        rec->blob_bytes = blob_bytes;
        if (fwrite(blob, 1, blob_bytes, out) != blob_bytes)
            die("%s: short write", r.name);
        offset += blob_bytes;

        printf("%-24s %6u bytes, %u SSBO, %u uniforms, local %ux%ux%u",
               rec->name, blob_bytes, ak->num_ssbo, rec->uniform_dwords,
               rec->local_size[0], rec->local_size[1], rec->local_size[2]);
        if (rec->rows_per_group)
            printf(", %u rows/group", rec->rows_per_group);
        printf("\n");

        free(blob);
        pglc_program_free(&prog);
        adreno_be_result_free(&be);
        free(st.uniform_bindings);
        pglc_fe_shaders_free(sh);
        free(src);
        kcap_list_add(&report, r.name, KCAP_EMIT, -1, NULL);
    }

    header.total_bytes = offset;
    if (ok) {
        rewind(out);
        ok = fwrite(&header, 1, sizeof header, out) == sizeof header &&
             fwrite(records, sizeof(*records), h.kernel_count, out) ==
                 h.kernel_count;
        ok &= fclose(out) == 0;
    } else {
        fclose(out);
    }
    free(records);
    free(sc);
    if (!ok) {
        remove(outpath);
        die("output finalize failed");
    }
    if (reportpath && kcap_report_write(&report, reportpath))
        die("cannot write report %s", reportpath);
    kcap_list_free(&report);
    printf("%s: %u kernels, %u bytes\n", outpath, h.kernel_count, offset);
    return 0;
}