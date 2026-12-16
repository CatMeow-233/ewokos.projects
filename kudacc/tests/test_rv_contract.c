/*
 * test_rv_contract.c - the rvmeta semantic contract must be checkable, not
 * just documented.  Mirrors test_contract.c for the RV path (§31.10):
 *
 *  1. POSITIVE: real rv_c codegen output (grid-stride SPMD, shared+barrier
 *     SM, warp shuffle, split-reduction argmax) satisfies every rule
 *     R01..R12.  Built for spacemit.k3 so the IME2 include is present and
 *     the R10 precision-declaration rule has something to bite on.
 *  2. NEGATIVE (mutation testing): every rule has a targeted counterexample
 *     that the checker reports under exactly that rule id; the coverage
 *     assertion fails the suite if any rule in rvmeta_contract_rules[] is
 *     never exercised.
 *
 * Plus bounded-read robustness: truncations and single-byte mutations of the
 * blob must never crash the checker (it gates hostile input in kudacc-rv).
 */
#include "../src/codegen/rv_c.h"
#include "../src/rvmeta_contract.h"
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

/* grid-stride SPMD kernel: pointers + int scalar */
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

/* __shared__ + barrier + device helper: SM state-machine pass */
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

/* warp shuffle in uniform flow.  The name must not contain a shuffle marker
 * substring ("_shfl"), or the R12 mutation would erase the entry definition
 * itself and trip R08 instead. */
static const char *SHFL =
    "extern \"C\" {\n"
    "__global__ void warp_sum(float *x, float *y, int n)\n"
    "{\n"
    "    int i = threadIdx.x;\n"
    "    float v = x[i];\n"
    "    for (int o = 16; o; o >>= 1)\n"
    "        v += __shfl_down_sync(0xffffffffu, v, o);\n"
    "    if (i == 0)\n"
    "        y[blockIdx.x] = v;\n"
    "}\n"
    "}\n";

/* the shipping argmax shape: barrier + shared tree reduction, no shuffle /
 * atomics -> block_argmax_red split-reduction (RVK_FLAG_SPLIT_RED) */
static const char *ARGMAX =
    "extern \"C\" {\n"
    "__global__ void argmax_f32(const float *x, int n, int *out)\n"
    "{\n"
    "    __shared__ float sv[1024];\n"
    "    __shared__ int si[1024];\n"
    "    int tid = threadIdx.x;\n"
    "    float bv = -3.402823466e38f;\n"
    "    int bi = 0x7fffffff;\n"
    "    typedef struct { float x, y, z, w; } f4;\n"
    "    const f4 *x4 = (const f4 *)x;\n"
    "    int n4 = n >> 2;\n"
    "    for (int i = tid; i < n4; i += blockDim.x) {\n"
    "        f4 v = x4[i];\n"
    "        int base = i * 4;\n"
    "        if (v.x > bv || (v.x == bv && base < bi)) { bv = v.x; bi = base; }\n"
    "        if (v.y > bv || (v.y == bv && base + 1 < bi)) { bv = v.y; bi = base + 1; }\n"
    "        if (v.z > bv || (v.z == bv && base + 2 < bi)) { bv = v.z; bi = base + 2; }\n"
    "        if (v.w > bv || (v.w == bv && base + 3 < bi)) { bv = v.w; bi = base + 3; }\n"
    "    }\n"
    "    for (int i = (n4 << 2) + tid; i < n; i += blockDim.x) {\n"
    "        float v = x[i];\n"
    "        if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }\n"
    "    }\n"
    "    sv[tid] = bv;\n"
    "    si[tid] = bi;\n"
    "    __syncthreads();\n"
    "    for (int s = blockDim.x >> 1; s; s >>= 1) {\n"
    "        if (tid < s) {\n"
    "            float ov = sv[tid + s];\n"
    "            int oi = si[tid + s];\n"
    "            if (ov > sv[tid] || (ov == sv[tid] && oi < si[tid])) {\n"
    "                sv[tid] = ov;\n"
    "                si[tid] = oi;\n"
    "            }\n"
    "        }\n"
    "        __syncthreads();\n"
    "    }\n"
    "    if (tid == 0)\n"
    "        *out = si[0] == 0x7fffffff ? 0 : si[0];\n"
    "}\n"
    "}\n";

/* ---- blob accessors (memcpy-based: records are packed, not aligned) ------- */

static size_t rec_index(const uint8_t *sc, const char *name)
{
    struct rvmeta_header h;
    size_t i;
    memcpy(&h, sc, sizeof h);
    for (i = 0; i < h.kernel_count; i++) {
        struct rvk_kernel_record r;
        memcpy(&r, sc + sizeof h + i * sizeof r, sizeof r);
        if (!strcmp(r.name, name)) return i;
    }
    printf("  FAIL: kernel %s not in sidecar\n", name);
    g_fail++;
    return 0;
}

static void get_rec(const uint8_t *sc, const char *name,
                    struct rvk_kernel_record *r)
{
    size_t i = rec_index(sc, name);
    memcpy(r, sc + sizeof(struct rvmeta_header) + i * sizeof *r, sizeof *r);
}

static void put_rec(uint8_t *sc, const char *name,
                    const struct rvk_kernel_record *r)
{
    size_t i = rec_index(sc, name);
    memcpy(sc + sizeof(struct rvmeta_header) + i * sizeof *r, r, sizeof *r);
}

static char *c_text(uint8_t *sc)
{
    struct rvmeta_header h;
    memcpy(&h, sc, sizeof h);
    return (char *)sc + h.c_offset;
}

/* replace the first byte of every occurrence of needle with 'x' */
static void patch_all(uint8_t *sc, size_t n, const char *needle)
{
    struct rvmeta_header h;
    char *text;
    size_t len, nl = strlen(needle), i;
    memcpy(&h, sc, sizeof h);
    text = c_text(sc);
    len = strnlen(text, n - h.c_offset);
    for (i = 0; i + nl <= len; i++)
        if (!memcmp(text + i, needle, nl)) text[i] = 'x';
}

/* ---- one targeted counterexample per rule --------------------------------- */

static void m_r01(uint8_t *sc, size_t n) { (void)n; sc[0] ^= 0xffu; }

static void m_r02(uint8_t *sc, size_t n)
{
    (void)n;
    c_text(sc)[10] = 0;              /* embedded NUL inside the prologue */
}

static void m_r03(uint8_t *sc, size_t n)
{
    struct rvk_kernel_record a, b;
    (void)n;
    get_rec(sc, "vec_add", &a);
    get_rec(sc, "shdev", &b);
    memcpy(b.name, a.name, sizeof b.name);   /* duplicate identity */
    put_rec(sc, "shdev", &b);
}

static void m_r04(uint8_t *sc, size_t n)
{
    struct rvk_kernel_record r;
    (void)n;
    get_rec(sc, "vec_add", &r);
    r.params[3].offset += 4;         /* scalar n misaligned in the window */
    put_rec(sc, "vec_add", &r);
}

static void m_r05(uint8_t *sc, size_t n)
{
    struct rvk_kernel_record r;
    (void)n;
    get_rec(sc, "vec_add", &r);
    r.entry_offset = 16;             /* forged entry: backend authority */
    put_rec(sc, "vec_add", &r);
}

static void m_r06(uint8_t *sc, size_t n)
{
    struct rvk_kernel_record r;
    (void)n;
    get_rec(sc, "vec_add", &r);
    r.flags |= 0x80u;                /* unknown flag bit */
    put_rec(sc, "vec_add", &r);
}

static void m_r07(uint8_t *sc, size_t n)
{
    struct rvk_kernel_record r;
    (void)n;
    get_rec(sc, "shdev", &r);
    r.flags &= ~RVK_FLAG_USES_SMEM;  /* hidden shared use */
    put_rec(sc, "shdev", &r);
}

static void m_r08(uint8_t *sc, size_t n)
{
    struct rvk_kernel_record r;
    (void)n;
    get_rec(sc, "vec_add", &r);
    snprintf(r.name, sizeof r.name, "ghost_kernel");  /* no such entry */
    put_rec(sc, "vec_add", &r);
}

static void m_r09(uint8_t *sc, size_t n)
{
    char *text = c_text(sc);
    char *p;
    (void)n;
    p = strstr(text, "_pb + 0, 8");
    if (p) p[6] = '8';               /* code reads param0 at the wrong slot */
    else { printf("  FAIL: m_r09 anchor absent\n"); g_fail++; }
}

static void m_r10(uint8_t *sc, size_t n)
{
    struct rvmeta_header h;
    (void)n;
    memcpy(&h, sc, sizeof h);
    h.flags |= RVMETA_FLAG_STRICT_FP32;   /* claims strict, emits IME2 */
    memcpy(sc, &h, sizeof h);
}

static void m_r11(uint8_t *sc, size_t n)
{
    /* the phase-1 tag is tested at every split point (twice in argmax):
     * corrupt every occurrence, not just the first */
    patch_all(sc, n, "0x80000001u");
}

static void m_r12(uint8_t *sc, size_t n)
{
    /* erase every shuffle-lowering marker family in the TU */
    patch_all(sc, n, "_shfl");
    patch_all(sc, n, "kfe_rvv_warp");
    patch_all(sc, n, "__riscv_v");
    patch_all(sc, n, "vfred");
}

struct mutation {
    const char *rule;
    void (*fn)(uint8_t *sc, size_t n);
};

static const struct mutation mutations[] = {
    { "R01", m_r01 }, { "R02", m_r02 }, { "R03", m_r03 }, { "R04", m_r04 },
    { "R05", m_r05 }, { "R06", m_r06 }, { "R07", m_r07 }, { "R08", m_r08 },
    { "R09", m_r09 }, { "R10", m_r10 }, { "R11", m_r11 }, { "R12", m_r12 },
};

static int report_has(const struct rvmeta_contract_report *rep, const char *id)
{
    unsigned i;
    for (i = 0; i < rep->nstored; i++)
        if (!strcmp(rep->v[i].rule, id)) return 1;
    return 0;
}

int main(void)
{
    char src[16384], err[512], warn[4096];
    kfe_program *p;
    uint8_t *sc, *mut;
    size_t n = 0, i;
    struct rvmeta_contract_report rep;
    unsigned hit[64];

    printf("kudacc rvmeta semantic-contract test (%u rules)\n",
           rvmeta_contract_rule_count);
    for (i = 0; i < rvmeta_contract_rule_count; i++)
        printf("  %s %-28s preserves: %s\n", rvmeta_contract_rules[i].id,
               rvmeta_contract_rules[i].title, rvmeta_contract_rules[i].preserves);

    snprintf(src, sizeof src, "%s%s%s%s%s", PRE, VEC_ADD, SHDEV, SHFL, ARGMAX);
    p = kfe_parse(src, err, sizeof err);
    if (!p) { printf("  FAIL: parse: %s\n", err); return 1; }
    /* spacemit.k3 (non-strict): the prologue carries the IME2 include, so
     * R10 has a real declaration to check against. */
    kudacc_rv_set_target("spacemit.k3");
    kudacc_rv_set_strict_fp32(0);
    sc = kudacc_rv_sidecar(p, &n, err, sizeof err, warn, sizeof warn);
    if (!sc) { printf("  FAIL: sidecar: %s\n", err); kfe_program_free(p); return 1; }
    if (warn[0]) printf("  (codegen warnings:\n%s)\n", warn);

    /* fixture sanity: the passes we rely on actually fired */
    {
        struct rvk_kernel_record r;
        get_rec(sc, "shdev", &r);
        check((r.flags & RVK_FLAG_HAS_BARRIER) && (r.flags & RVK_FLAG_USES_SMEM),
              "shdev took the SM barrier/shared path");
        get_rec(sc, "warp_sum", &r);
        check((r.flags & RVK_FLAG_HAS_SHUFFLE) != 0, "warp_sum declares shuffle");
        get_rec(sc, "argmax_f32", &r);
        check((r.flags & RVK_FLAG_SPLIT_RED) != 0, "argmax_f32 took split-reduction");
    }

    /* 1. positive: real codegen output conforms to every rule */
    check(rvmeta_contract_check(sc, n, &rep) == 0,
          "rv_c sidecar satisfies R01..R12");
    if (rep.nviolations) {
        char det[256];
        rvmeta_contract_format(&rep, det, sizeof det);
        printf("        first: %s\n", det);
    }
    check(rvmeta_contract_check(sc, n, NULL) == 0, "NULL-report path conforms");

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
        check(rvmeta_contract_check(mut, n, &rep) != 0 &&
              report_has(&rep, m->rule), what);
        if (report_has(&rep, m->rule)) {
            unsigned j;
            for (j = 0; j < rvmeta_contract_rule_count; j++)
                if (!strcmp(rvmeta_contract_rules[j].id, m->rule)) hit[j] = 1;
        }
        free(mut);
    }

    /* coverage: no rule may exist without a live counterexample */
    for (i = 0; i < rvmeta_contract_rule_count; i++) {
        char what[96];
        snprintf(what, sizeof what, "rule %s exercised by a counterexample",
                 rvmeta_contract_rules[i].id);
        check(hit[i], what);
    }

    /* 3. robustness: truncation + single-byte flips must never crash */
    {
        static const size_t cuts[] = { 0, 1, 15, 31, 32, 33, 100, 512 };
        size_t c;
        for (c = 0; c < sizeof cuts / sizeof cuts[0]; c++)
            if (cuts[c] <= n) rvmeta_contract_check(sc, cuts[c], &rep);
        srand(1234);
        for (c = 0; c < 2000; c++) {
            size_t pos = (size_t)rand() % n;
            mut = (uint8_t *)malloc(n);
            if (!mut) break;
            memcpy(mut, sc, n);
            mut[pos] ^= (uint8_t)(1u << (rand() % 8));
            rvmeta_contract_check(mut, n, &rep);
            free(mut);
        }
        check(1, "truncation + 2000 single-byte mutations survived");
    }

    free(sc);
    kfe_program_free(p);
    if (g_fail) { printf("\n%d FAILED\n", g_fail); return 1; }
    printf("\nALL RV CONTRACT CHECKS PASSED\n");
    return 0;
}