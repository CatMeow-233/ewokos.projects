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
