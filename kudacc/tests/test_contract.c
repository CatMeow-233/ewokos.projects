/*
 * test_contract.c - the kmeta semantic contract must be checkable, not just
 * documented.  Two obligations, mirroring the §31.10 preservation argument:
 *
 *  1. POSITIVE: real codegen output (a multi-kernel sidecar exercising
 *     pointers/scalars/readonly/shared/null-mask/shuffle/sub-word buffers)
 *     satisfies every rule C01..C15.
 *  2. NEGATIVE (mutation testing): every rule has a targeted counterexample -
 *     a minimal mutation of the conforming blob that the checker reports
 *     under exactly that rule id.  A rule without a live counterexample is
 *     dead documentation; the coverage assertion at the end fails the suite
 *     if any rule in kmeta_contract_rules[] is never exercised.
 *
 * Plus bounded-read robustness: truncations and single-byte mutations of the
 * blob must never crash the checker (it gates hostile input in the backends).
 */
#include "../src/codegen/glsl.h"
#include "../src/kmeta_contract.h"
#include <stdio.h>
#include <string.h>
#include <stdlib.h>

static int g_fail;
static void check(int cond, const char *what)
{
    if (!cond) { printf("  FAIL: %s\n", what); g_fail++; }
    else       printf("  ok:   %s\n", what);
}

/* freestanding typedefs the stub headers provide in the real driver */
static const char *PRE =
    "typedef unsigned long size_t;\n"
    "typedef unsigned long uintptr_t;\n"
    "typedef unsigned int uint32_t;\n"
    "typedef unsigned short uint16_t;\n"
    "typedef short int16_t;\n"
    "typedef unsigned char uint8_t;\n"
    "typedef signed char int8_t;\n";

/* gridDim + blockDim + readonly pointers + int scalar (same as test_codegen) */
static const char *VEC_ADD =
    "extern \"C\" {\n"
    "__global__ void vec_add(const float *a, const float *b, float *c, int n)\n"
    "{\n"
    "    int i = blockIdx.x * blockDim.x + threadIdx.x;\n"
    "    int stride = gridDim.x * blockDim.x;\n"
    "    for (int j = i; j < n; j += stride)\n"
    "        c[j] = a[j] + b[j];\n"
    "}\n"
    "}\n";

/* __shared__ array + device helper taking a shared pointer */
static const char *SHDEV =
    "extern \"C\" {\n"
    "__device__ float sum_red(float *red)\n"
    "{\n"
    "    return red[0] + red[1];\n"
    "}\n"
    "__global__ void shdev(float *y)\n"
    "{\n"
    "    __shared__ float red[32];\n"
    "    red[threadIdx.x] = 1.0f;\n"
    "    __syncthreads();\n"
    "    y[blockIdx.x] = sum_red(red);\n"
    "}\n"
    "}\n";

/* pointer truth tests -> u_null_mask bits */
static const char *GAP_VOID =
    "extern \"C\" {\n"
    "__global__ void gap_void(const float *snap, float *x, int n)\n"
    "{\n"
    "    int i = blockIdx.x * blockDim.x + threadIdx.x;\n"
    "    float lo = x[i];\n"
    "    (void)n;\n"
    "    if (snap && i < n)\n"
    "        lo += snap[i];\n"
    "    if (snap != NULL)\n"
    "        lo += 1.0f;\n"
    "    x[i] = lo;\n"
    "}\n"
    "}\n";

/* warp shuffle in uniform flow */
static const char *SHFL =
    "extern \"C\" {\n"
    "__global__ void shfl_sum(float *x, float *y, int n)\n"
    "{\n"
    "    int i = threadIdx.x;\n"
    "    float v = x[i];\n"
    "    for (int o = 16; o; o >>= 1)\n"
    "        v += __shfl_down_sync(0xffffffffu, v, o);\n"
    "    if (i == 0)\n"
    "        y[blockIdx.x] = v;\n"
    "}\n"
    "}\n";

/* sub-word buffers: uint8 / uint16 SSBO element kinds */
static const char *SUBWORD =
    "extern \"C\" {\n"
    "__global__ void subword(const uint8_t *w, const uint16_t *u16,\n"
    "                        int16_t *h16, float *out, int n)\n"
    "{\n"
    "    int i = blockIdx.x * blockDim.x + threadIdx.x;\n"
    "    if (i >= n) return;\n"
    "    int b = h16[i] + (int)u16[i] + (int)w[i];\n"
    "    h16[i] = (int16_t)b;\n"
    "    out[i] = (float)b;\n"
    "}\n"
    "}\n";

/* ---- blob accessors (memcpy-based: records are packed, not aligned) ------- */

static size_t rec_index(const uint8_t *sc, const char *name)
{
    struct kmeta_header h;
    size_t i;
    memcpy(&h, sc, sizeof h);
    for (i = 0; i < h.kernel_count; i++) {
        struct kmeta_kernel r;
        memcpy(&r, sc + sizeof h + i * sizeof r, sizeof r);
        if (!strcmp(r.name, name)) return i;
    }
    printf("  FAIL: kernel %s not in sidecar\n", name);
    g_fail++;
    return 0;
}

static void get_rec(const uint8_t *sc, const char *name, struct kmeta_kernel *r)
{
    size_t i = rec_index(sc, name);
    memcpy(r, sc + sizeof(struct kmeta_header) + i * sizeof *r, sizeof *r);
}

static void put_rec(uint8_t *sc, const char *name, const struct kmeta_kernel *r)
{
    size_t i = rec_index(sc, name);
    memcpy(sc + sizeof(struct kmeta_header) + i * sizeof *r, r, sizeof *r);
}

static char *glsl_text(uint8_t *sc, const char *name)
{
    struct kmeta_header h;
    struct kmeta_kernel r;
    memcpy(&h, sc, sizeof h);
    get_rec(sc, name, &r);
    return (char *)sc + sizeof h + (size_t)h.kernel_count * sizeof r +
           r.glsl_offset;
}

/* ---- one targeted counterexample per rule --------------------------------- */

static void m_c01(uint8_t *sc, size_t n) { (void)n; sc[0] ^= 0xffu; }

static void m_c02(uint8_t *sc, size_t n)
{
    struct kmeta_kernel r;
    (void)n;
    get_rec(sc, "shdev", &r);
    r.glsl_offset += 4;              /* breaks the running stride */
    put_rec(sc, "shdev", &r);
}

static void m_c03(uint8_t *sc, size_t n)
{
    struct kmeta_kernel a, b;
    (void)n;
    get_rec(sc, "vec_add", &a);
    get_rec(sc, "shdev", &b);
    memcpy(b.name, a.name, sizeof b.name);   /* duplicate identity */
    put_rec(sc, "shdev", &b);
}

static void m_c04(uint8_t *sc, size_t n)
{
    struct kmeta_kernel r;
    (void)n;
    get_rec(sc, "vec_add", &r);
    r.params[3].offset += 4;         /* scalar n misaligned in the window */
    put_rec(sc, "vec_add", &r);
}

static void m_c05(uint8_t *sc, size_t n)
{
    struct kmeta_kernel r;
    (void)n;
    get_rec(sc, "vec_add", &r);
    r.pointer_ordinals[0] = 1;       /* inverse map no longer inverted */
    put_rec(sc, "vec_add", &r);
}

static void m_c06(uint8_t *sc, size_t n)
{
    struct kmeta_kernel r;
    (void)n;
    get_rec(sc, "vec_add", &r);
    r.params[0].elem_base = 99;      /* undefined element kind */
    put_rec(sc, "vec_add", &r);
}

static void m_c07(uint8_t *sc, size_t n)
{
    struct kmeta_kernel r;
    (void)n;
    get_rec(sc, "vec_add", &r);
    r.params[3].flags |= KMETA_PARAM_READONLY;   /* READONLY on a scalar */
    put_rec(sc, "vec_add", &r);
}

static void m_c08(uint8_t *sc, size_t n)
{
    struct kmeta_kernel r;
    (void)n;
    get_rec(sc, "vec_add", &r);
    r.local_size[0] = 2048;          /* over the CUDA block ceiling */
    put_rec(sc, "vec_add", &r);
}

static void m_c09(uint8_t *sc, size_t n)
{
    struct kmeta_kernel r;
    (void)n;
    get_rec(sc, "vec_add", &r);
    r.local_size[1] = 2;             /* meta shape != GLSL layout */
    put_rec(sc, "vec_add", &r);
}

static void m_c10(uint8_t *sc, size_t n)
{
    struct kmeta_kernel r;
    (void)n;
    get_rec(sc, "vec_add", &r);
    r.params[0].flags &= (uint16_t)~KMETA_PARAM_READONLY;  /* const a writable */
    put_rec(sc, "vec_add", &r);
}

static void m_c11(uint8_t *sc, size_t n)
{
    struct kmeta_kernel r;
    (void)n;
    get_rec(sc, "vec_add", &r);
    r.params[3].elem_base = KMETA_ELEM_FLOAT;  /* int n declared float */
    put_rec(sc, "vec_add", &r);
}

static void m_c12(uint8_t *sc, size_t n)
{
    struct kmeta_kernel r;
    (void)n;
    get_rec(sc, "vec_add", &r);
    r.grid_dim_present = 0;          /* kernel reads gridDim, flag says no */
    put_rec(sc, "vec_add", &r);
}

static void m_c13(uint8_t *sc, size_t n)
{
    char *t, *p;
    (void)n;
    t = glsl_text(sc, "gap_void");
    p = strstr(t, "u_null_mask & 0x");
    if (!p) { printf("  FAIL: C13 mutation site missing\n"); g_fail++; return; }
    p[16] = '9';                     /* bit 3 outside the 2-pointer domain */
}

static void m_c14(uint8_t *sc, size_t n)
{
    struct kmeta_kernel r;
    (void)n;
    get_rec(sc, "shdev", &r);
    r.shared_size += 4;              /* budget != declared shared bytes */
    put_rec(sc, "shdev", &r);
}

static void m_c15(uint8_t *sc, size_t n)
{
    struct kmeta_kernel r;
    (void)n;
    get_rec(sc, "shfl_sum", &r);
    r.uses_shuffle = 0;              /* shuffle calls present, flag says no */
    put_rec(sc, "shfl_sum", &r);
}

struct mutation {
    const char *rule;
    void (*fn)(uint8_t *sc, size_t n);
};

static const struct mutation mutations[] = {
    { "C01", m_c01 }, { "C02", m_c02 }, { "C03", m_c03 }, { "C04", m_c04 },
    { "C05", m_c05 }, { "C06", m_c06 }, { "C07", m_c07 }, { "C08", m_c08 },
    { "C09", m_c09 }, { "C10", m_c10 }, { "C11", m_c11 }, { "C12", m_c12 },
    { "C13", m_c13 }, { "C14", m_c14 }, { "C15", m_c15 },
};

static int report_has(const struct kmeta_contract_report *rep, const char *id)
{
    unsigned i;
    for (i = 0; i < rep->nstored; i++)
        if (!strcmp(rep->v[i].rule, id)) return 1;
    return 0;
}

int main(void)
{
    char src[16384], err[512];
    kfe_program *p;
    uint8_t *sc, *mut;
    size_t n = 0, i;
    struct kmeta_contract_report rep;
    unsigned hit[64];

    printf("kudacc kmeta semantic-contract test (%u rules)\n",
           kmeta_contract_rule_count);
    for (i = 0; i < kmeta_contract_rule_count; i++)
        printf("  %s %-28s preserves: %s\n", kmeta_contract_rules[i].id,
               kmeta_contract_rules[i].title, kmeta_contract_rules[i].preserves);

    snprintf(src, sizeof src, "%s%s%s%s%s%s",
             PRE, VEC_ADD, SHDEV, GAP_VOID, SHFL, SUBWORD);
    p = kfe_parse(src, err, sizeof err);
    if (!p) { printf("  FAIL: parse: %s\n", err); return 1; }
    sc = kudacc_glsl_sidecar(p, &n, err, sizeof err);
    if (!sc) { printf("  FAIL: sidecar: %s\n", err); kfe_program_free(p); return 1; }

    /* 1. positive: real codegen output conforms to every rule */
    check(kmeta_contract_check(sc, n, &rep) == 0,
          "codegen sidecar satisfies C01..C15");
    if (rep.nviolations) {
        char det[256];
        kmeta_contract_format(&rep, det, sizeof det);
        printf("        first: %s\n", det);
    }
    check(kmeta_contract_check(sc, n, NULL) == 0, "NULL-report path conforms");

    /* 2. negative: each rule rejects its targeted counterexample */
    memset(hit, 0, sizeof hit);
    for (i = 0; i < sizeof mutations / sizeof mutations[0]; i++) {
        const struct mutation *m = &mutations[i];
        char what[96];
        mut = (uint8_t *)malloc(n);
        if (!mut) { printf("  FAIL: out of memory\n"); g_fail++; break; }
        memcpy(mut, sc, n);
        m->fn(mut, n);
        snprintf(what, sizeof what, "%s counterexample rejected", m->rule);
        check(kmeta_contract_check(mut, n, &rep) != 0 &&
              report_has(&rep, m->rule), what);
        if (report_has(&rep, m->rule)) {
            unsigned j;
            for (j = 0; j < kmeta_contract_rule_count; j++)
                if (!strcmp(kmeta_contract_rules[j].id, m->rule)) hit[j] = 1;
        }
        free(mut);
    }

    /* coverage: no rule may exist without a live counterexample */
    for (i = 0; i < kmeta_contract_rule_count; i++) {
        char what[96];
        snprintf(what, sizeof what, "rule %s exercised by a counterexample",
                 kmeta_contract_rules[i].id);
        check(hit[i], what);
    }

    /* 3. robustness: truncation + single-byte flips must never crash */
    {
        static const size_t cuts[] = { 0, 1, 15, 31, 32, 33, 100, 512 };
        size_t c;
        for (c = 0; c < sizeof cuts / sizeof cuts[0]; c++)
            if (cuts[c] <= n) kmeta_contract_check(sc, cuts[c], &rep);
        srand(1234);
        for (c = 0; c < 2000; c++) {
            size_t pos = (size_t)rand() % n;
            mut = (uint8_t *)malloc(n);
            if (!mut) break;
            memcpy(mut, sc, n);
            mut[pos] ^= (uint8_t)(1u << (rand() % 8));
            kmeta_contract_check(mut, n, &rep);
            free(mut);
        }
        check(1, "truncation + 2000 single-byte mutations survived");
    }

    free(sc);
    kfe_program_free(p);
    if (g_fail) { printf("\n%d FAILED\n", g_fail); return 1; }
    printf("\nALL CONTRACT CHECKS PASSED\n");
    return 0;
}