/*
 * verify_rvmeta.c - standalone checker for an rvmeta sidecar artifact.
 * Runs the full RV semantic contract (rvmeta_contract.h R01..R12) over a
 * .rvmeta file and reports every violation with its rule id; exit 0 iff
 * conforming.  Used by `make check-ops` on the real ops TU sidecar.
 *
 *   verify_rvmeta <file.rvmeta>   check one sidecar
 *   verify_rvmeta --list          print the rule enumeration
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../src/rvmeta_contract.h"

static void list_rules(void)
{
    unsigned i;
    for (i = 0; i < rvmeta_contract_rule_count; i++) {
        const struct rvmeta_contract_rule *r = &rvmeta_contract_rules[i];
        printf("%s  %s\n      spec: %s\n      preserves: %s\n",
               r->id, r->title, r->spec, r->preserves);
    }
}

int main(int argc, char **argv)
{
    FILE *f;
    long sz;
    uint8_t *buf;
    size_t n;
    struct rvmeta_contract_report rep;
    unsigned i, nv;

    if (argc == 2 && !strcmp(argv[1], "--list")) { list_rules(); return 0; }
    if (argc != 2) {
        fprintf(stderr, "usage: verify_rvmeta <file.rvmeta> | --list\n");
        return 2;
    }
    f = fopen(argv[1], "rb");
    if (!f) { fprintf(stderr, "verify_rvmeta: cannot open %s\n", argv[1]); return 2; }
    fseek(f, 0, SEEK_END);
    sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz < 0) { fclose(f); return 2; }
    buf = (uint8_t *)malloc((size_t)sz + 1);
    if (!buf) { fclose(f); return 2; }
    n = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    buf[n] = 0;

    nv = rvmeta_contract_check(buf, n, &rep);
    if (nv == 0) {
        struct rvmeta_header h;
        memcpy(&h, buf, sizeof h);
        printf("%s: CONFORMING (%u kernels, %u rules)\n",
               argv[1], h.kernel_count, rvmeta_contract_rule_count);
        free(buf);
        return 0;
    }
    printf("%s: %u CONTRACT VIOLATIONS\n", argv[1], nv);
    for (i = 0; i < rep.nstored; i++) {
        const struct rvmeta_violation *v = &rep.v[i];
        if (v->kernel[0] && strcmp(v->kernel, "-"))
            printf("  %s %s: %s\n", v->rule, v->kernel, v->detail);
        else
            printf("  %s: %s\n", v->rule, v->detail);
    }
    free(buf);
    return 1;
}