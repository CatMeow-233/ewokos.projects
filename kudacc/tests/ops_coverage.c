/*
 * ops_coverage.c - report kfe + GLSL codegen coverage over preprocessed
 * CUDA translation units.  Host tool, not a pass/fail unit test: it prints
 * one line per __global__ kernel (OK <bytes> / DECLINE <reason>) and a
 * per-file summary, establishing the M1 subset boundary over the real
 * ops sources.  Usage: ops_coverage file.i [file.i ...]
 */
#include "../src/codegen/glsl.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static char *slurp(const char *path, size_t *len)
{
    FILE *f = fopen(path, "rb");
    char *buf;
    long n;
    if (!f) { fprintf(stderr, "cannot open %s\n", path); return NULL; }
    fseek(f, 0, SEEK_END);
    n = ftell(f);
    fseek(f, 0, SEEK_SET);
    buf = (char *)malloc((size_t)n + 1);
    if (!buf || fread(buf, 1, (size_t)n, f) != (size_t)n) {
        fprintf(stderr, "cannot read %s\n", path);
        free(buf); fclose(f); return NULL;
    }
    buf[n] = 0;
    fclose(f);
    *len = (size_t)n;
    return buf;
}

int main(int argc, char **argv)
{
    int i, total_ok = 0, total_decl = 0, total_parsefail = 0;
    for (i = 1; i < argc; i++) {
        char err[512];
        size_t len = 0;
        char *src = slurp(argv[i], &len);
        kfe_program *prog;
        int k, nok = 0, ndecl = 0;
        if (!src) { total_parsefail++; continue; }
        prog = kfe_parse(src, err, sizeof err);
        if (!prog) {
            printf("%s: PARSE-FAIL %s\n", argv[i], err);
            total_parsefail++;
            free(src);
            continue;
        }
        for (k = 0; k < prog->nfuncs; k++) {
            kfe_function *fn = prog->funcs[k];
            struct kmeta_kernel meta;
            char *glsl;
            if (!fn->is_kernel || !fn->body) continue;
            err[0] = 0;
            glsl = kudacc_glsl_kernel(prog, fn, &meta, err, sizeof err, KMETA_GLSL_ES310);
            if (glsl) {
                printf("%s: OK %-24s %5zu bytes  params=%d ls=%u\n",
                       argv[i], fn->name, strlen(glsl),
                       meta.nparams, meta.local_size[0]);
                nok++;
                free(glsl);
            } else {
                printf("%s: DECLINE %-20s %s\n", argv[i], fn->name, err);
                ndecl++;
            }
        }
        if (nok + ndecl == 0)
            printf("%s: (no kernels)\n", argv[i]);
        total_ok += nok;
        total_decl += ndecl;
        kfe_program_free(prog);
        free(src);
    }
    printf("== coverage: %d OK, %d declined, %d TU parse failures ==\n",
           total_ok, total_decl, total_parsefail);
    return 0;
}