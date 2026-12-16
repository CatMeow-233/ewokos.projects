/*
 * verify_kmeta.c - standalone checker for a kmeta sidecar artifact.
 * Runs the full semantic contract (kmeta_contract.h C01..C15) over a .kmeta
 * file and reports every violation with its rule id; exit 0 iff conforming.
 * Used by `make check-ops` on the real ops TU sidecar.
 *
 *   verify_kmeta <file.kmeta>     check one sidecar
 *   verify_kmeta --list           print the rule enumeration
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../src/kmeta_contract.h"

static void list_rules(void)
{
    unsigned i;
    for (i = 0; i < kmeta_contract_rule_count; i++) {
        const struct kmeta_contract_rule *r = &kmeta_contract_rules[i];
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
    struct kmeta_contract_report rep;
    unsigned i, nv;

    if (argc == 2 && !strcmp(argv[1], "--list")) { list_rules(); return 0; }
    if (argc != 2) {
        fprintf(stderr, "usage: verify_kmeta <file.kmeta> | --list\n");
        return 2;
    }
    f = fopen(argv[1], "rb");
    if (!f) { fprintf(stderr, "verify_kmeta: cannot open %s\n", argv[1]); return 2; }
    fseek(f, 0, SEEK_END);
    sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz < 0) { fclose(f); return 2; }
    buf = (uint8_t *)malloc((size_t)sz + 1);
    if (!buf) { fclose(f); return 2; }
    n = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    buf[n] = 0;

    nv = kmeta_contract_check(buf, n, &rep);
    if (nv == 0) {
        struct kmeta_header h;
        memcpy(&h, buf, sizeof h);
        printf("%s: CONFORMING (%u kernels, %u rules)\n",
               argv[1], h.kernel_count, kmeta_contract_rule_count);
        free(buf);
        return 0;
    }
    printf("%s: %u CONTRACT VIOLATIONS\n", argv[1], nv);
    for (i = 0; i < rep.nstored; i++) {
        const struct kmeta_violation *v = &rep.v[i];
        if (v->kernel[0])
            printf("  %s %s: %s\n", v->rule, v->kernel, v->detail);
        else
            printf("  %s: %s\n", v->rule, v->detail);
    }
    free(buf);
    return 1;
}