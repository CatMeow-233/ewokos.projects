/*
 * cli_unit.c - EXPERIMENTAL test helper TU: the stable CLI (bin/llm/llm.c)
 * with main() renamed to llm_cli_main, plus thin non-static wrappers around
 * its static synthetic GGUF writers.  Interface: syn_models.h.
 *
 * Keep this TU separate from the engine TU (llm_ext_unit.c / llm.c): the
 * CLI includes <unistd.h> upstream, whose dup() clashes with the engine's
 * static `dup`.
 */
/* gcc -O0 flags a deliberate truncating snprintf in the CLI's dialog code
 * (the stable build of bin/llm/llm.c shows the same diagnostic); it is not
 * ours to change, so it is silenced for this include only. */
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wformat-truncation"
#endif
#define main llm_cli_main
#include "../../bin/llm/llm.c"
#undef main
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif

#include "syn_models.h"

/* The CLI's --server path calls llm_server_main.  Tests do not need the
 * server (and its system-dir dependencies): weak stub, overridden when
 * llm_server.c is linked. */
__attribute__((weak)) int llm_server_main(int argc, char **argv)
{
    (void)argc;
    (void)argv;
    printf("llm_server_main: not linked in this test binary\n");
    return 1;
}

int syn_count(void)
{
    return N_FAM + 1;
}

const char *syn_arch(int i)
{
    if (i < 0 || i > N_FAM)
        return NULL;
    return i < N_FAM ? fams[i].arch : "gemma4";
}

int syn_find(const char *arch)
{
    if (!arch)
        return -1;
    for (int i = 0; i < syn_count(); i++)
        if (strcmp(syn_arch(i), arch) == 0)
            return i;
    return -1;
}

int syn_untied(int i)
{
    if (i < 0 || i > N_FAM)
        return -1;
    return i < N_FAM ? fams[i].untied != 0 : 0;
}

int syn_write_model(int i, const char *path, int quantized, int ctx)
{
    if (i < 0 || i > N_FAM || !path)
        return -1;
    if (ctx <= 0)
        ctx = SYN_DEFAULT_CTX;
    if (ctx > 1 << 20)
        return -1;
    lcg = 777;   /* the selftest seed: same bytes as llm --selftest */
    if (i == N_FAM)
        return syn4_write(path, quantized != 0) ? 0 : -1;
    int saved = T_CTX;
    T_CTX = ctx;
    int ok = syn_write(&fams[i], path, quantized != 0);
    T_CTX = saved;
    return ok ? 0 : -1;
}

/* ---- in-place retyping of one tensor (syn_patch_tensor) ---------------- */

static int syn_rd(FILE *f, void *p, size_t n)
{
    return fread(p, 1, n, f) == n ? 0 : -1;
}

/* Skips one GGUF value of type t (arrays included). */
static int syn_skip_val(FILE *f, uint32_t t, int depth)
{
    static const unsigned char sz[13] = { 1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8 };
    uint64_t n;
    uint32_t et;

    if (t == GGUF_TYPE_STRING) {
        if (syn_rd(f, &n, 8) || n > ((uint64_t)1 << 30))
            return -1;
        return fseek(f, (long)n, SEEK_CUR) ? -1 : 0;
    }
    if (t == GGUF_TYPE_ARRAY) {
        if (depth > 0 || syn_rd(f, &et, 4) || syn_rd(f, &n, 8) || n > ((uint64_t)1 << 30))
            return -1;
        if (et < 13 && sz[et] != 0)
            return fseek(f, (long)(n * sz[et]), SEEK_CUR) ? -1 : 0;
        for (uint64_t i = 0; i < n; i++)
            if (syn_skip_val(f, et, depth + 1))
                return -1;
        return 0;
    }
    if (t >= 13 || sz[t] == 0)
        return -1;
    return fseek(f, (long)sz[t], SEEK_CUR) ? -1 : 0;
}

int syn_patch_tensor(const char *path, const char *name, uint32_t type, const uint64_t *dims,
                     const void *bytes, size_t nbytes)
{
    FILE *f;
    uint32_t magic, ver, nd, t;
    uint64_t nt, nk, dd[4], off, len, ne_old = 1, ne_new = 1;
    long type_pos = -1, dims_pos = -1;
    uint64_t t_off = 0, t_old_bytes = 0;
    uint32_t t_nd = 0;
    char nm[256];
    int rc = -1;

    if (!path || !name)
        return -1;
    f = fopen(path, "r+b");
    if (!f)
        return -1;
    if (syn_rd(f, &magic, 4) || magic != GGUF_MAGIC || syn_rd(f, &ver, 4) || ver != 3 ||
        syn_rd(f, &nt, 8) || syn_rd(f, &nk, 8) || nt > 100000 || nk > 100000)
        goto out;
    for (uint64_t i = 0; i < nk; i++) {
        if (syn_rd(f, &len, 8) || len > 4096 || fseek(f, (long)len, SEEK_CUR) ||
            syn_rd(f, &t, 4) || syn_skip_val(f, t, 0))
            goto out;
    }
    for (uint64_t i = 0; i < nt; i++) {
        long dpos;

        if (syn_rd(f, &len, 8) || len >= sizeof(nm) || syn_rd(f, nm, (size_t)len))
            goto out;
        nm[len] = '\0';
        if (syn_rd(f, &nd, 4) || nd == 0 || nd > 4)
            goto out;
        dpos = ftell(f);
        for (uint32_t d = 0; d < nd; d++)
            if (syn_rd(f, &dd[d], 8))
                goto out;
        if (strcmp(nm, name) == 0) {
            type_pos = ftell(f);
            dims_pos = dpos;
            t_nd = nd;
        }
        if (syn_rd(f, &t, 4) || syn_rd(f, &off, 8))
            goto out;
        if (type_pos >= 0 && dims_pos == dpos) {
            uint32_t bs = ggml_block_size(t), ts = ggml_type_size(t);

            for (uint32_t d = 0; d < nd; d++)
                ne_old *= dd[d];
            if (bs == 0 || ts == 0)
                goto out;
            t_off = off;
            t_old_bytes = ne_old / bs * ts;
        }
    }
    if (type_pos < 0)
        goto out;
    if (dims) {
        for (uint32_t d = 0; d < t_nd; d++) {
            if (dims[d] == 0)
                goto out;
            ne_new *= dims[d];
        }
    } else {
        ne_new = ne_old;
    }
    {
        /* the new bytes must fit into the old data region (no file growth,
         * no other tensor moves); data starts at the 32-byte aligned end of
         * the header (the synthetic writers set no general.alignment) */
        uint32_t bs = ggml_block_size(type), ts = ggml_type_size(type);
        long hdr_end = ftell(f);
        uint64_t data = ((uint64_t)hdr_end + 31) & ~(uint64_t)31;

        if (bs == 0 || ts == 0 || ne_new % bs != 0 || ne_new / bs * ts > t_old_bytes)
            goto out;
        if (bytes && nbytes != ne_new / bs * ts)
            goto out;
        if (fseek(f, type_pos, SEEK_SET) || fwrite(&type, 4, 1, f) != 1)
            goto out;
        if (dims && (fseek(f, dims_pos, SEEK_SET) ||
                     fwrite(dims, 8, t_nd, f) != t_nd))
            goto out;
        if (bytes && (fseek(f, (long)(data + t_off), SEEK_SET) ||
                      fwrite(bytes, 1, nbytes, f) != nbytes))
            goto out;
    }
    rc = 0;
out:
    if (fclose(f) != 0)
        rc = -1;
    return rc;
}

