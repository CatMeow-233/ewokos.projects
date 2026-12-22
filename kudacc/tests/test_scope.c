/*
 * test_scope.c - regression test for the kfe parser scope model: a declaration
 * in a closed sibling scope must not push later symbols out of the lookup
 * range (the old sym_visible++ bug), and closed scope names must stay hidden.
 */
#include "../src/kfe/kfe.h"
#include <stdio.h>
#include <string.h>

static int g_fail;

static void t(const char *label, const char *body, int want_ok)
{
    char src[4096], err[512];
    kfe_program *p;
    snprintf(src, sizeof src, "extern \"C\" {\n%s\n}\n", body);
    p = kfe_parse(src, err, sizeof err);
    if (!!p == want_ok) {
        printf("  ok:   %s\n", label);
    } else {
        printf("  FAIL: %s: %s\n", label, p ? "parsed but should decline" : err);
        g_fail++;
    }
    if (p) kfe_program_free(p);
}

int main(void)
{
    printf("kudacc scope regression test\n");
    t("decl-then-else-for",
      "__global__ void k(int n){ if (n>0) { int q = 5; } else { for (int j = 0; j < n; j += 1) { } } }", 1);
    t("decl-for-then",
      "__global__ void k(int n){ if (n>0) { int q = 5; for (int j = 0; j < n; j += 1) { } } else { } }", 1);
    t("decl-then-noelse",
      "__global__ void k(int n){ if (n>0) { int q = 5; } for (int j = 0; j < n; j += 1) { } }", 1);
    t("two-decl",
      "__global__ void k(int n){ int q = 5; for (int j = 0; j < n; j += 1) { } }", 1);
    /* a closed-scope name stays unusable: top-level recovery skips the
     * offending kernel with a warning instead of failing the whole TU */
    {
        char src[4096], err[512];
        kfe_program *p;
        snprintf(src, sizeof src,
                 "extern \"C\" {\n__global__ void k(int n){ if (n>0) { int q = 5; } q = 1; }\n}\n");
        p = kfe_parse(src, err, sizeof err);
        if (p && p->warnings && !kfe_program_find_kernel(p, "k")) {
            printf("  ok:   closed-scope-name-hidden (kernel skipped with warning)\n");
        } else {
            printf("  FAIL: closed-scope-name-hidden: %s\n",
                   p ? "kernel survived recovery" : err);
            g_fail++;
        }
        if (p) kfe_program_free(p);
    }
    if (g_fail) { printf("\n%d FAILED\n", g_fail); return 1; }
    printf("\nALL SCOPE CHECKS PASSED\n");
    return 0;
}