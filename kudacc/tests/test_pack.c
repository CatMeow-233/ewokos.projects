/*
 * test_pack.c - host roundtrip test for the kudacc container writers against
 * the libkuda loaders: kfatbin pack -> probe/select, NVIDIA fatbin wrap ->
 * fatbin_select, plus truncated/malformed negatives.
 */
#include "../src/kfatbin_pack.h"
#include "kfatbin.h"
#include "fatbin.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_fail;
static void check(int cond, const char *what)
{
    if (!cond) { printf("  FAIL: %s\n", what); g_fail++; }
    else       printf("  ok:   %s\n", what);
}

int main(void)
{
    uint8_t cubin[101], q8b[57];   /* odd sizes exercise 8-byte alignment */
    struct kudacc_image images[2];
    uint8_t *packed, *wrapped;
    size_t pn = 0, wn = 0;
    const uint8_t *sel;
    size_t sel_n = 0;
    unsigned i;

    printf("kudacc pack test\n");
    for (i = 0; i < sizeof cubin; i++) cubin[i] = (uint8_t)(i * 7 + 1);
    for (i = 0; i < sizeof q8b; i++)   q8b[i] = (uint8_t)(i * 13 + 2);

    images[0].arch = 87;  images[0].kind = KFATBIN_KIND_CUBIN;
    images[0].data = cubin; images[0].size = sizeof cubin;
    images[1].arch = 690; images[1].kind = KFATBIN_KIND_Q8B;
    images[1].data = q8b; images[1].size = sizeof q8b;

    packed = kudacc_kfatbin_pack(images, 2, &pn);
    check(packed != NULL, "kfatbin pack");
    if (!packed) return 1;
    check(kfatbin_probe(packed, pn) == 1, "kfatbin probe");
    check(kfatbin_image_size(packed) == pn, "kfatbin image_size");
    check(kfatbin_entry_count(packed) == 2, "kfatbin entry_count");
    check(kfatbin_select(packed, pn, 87, &sel, &sel_n) == KFATBIN_OK &&
          sel_n == sizeof cubin && !memcmp(sel, cubin, sel_n),
          "kfatbin select sm_87 payload");
    check(kfatbin_select(packed, pn, 690, &sel, &sel_n) == KFATBIN_OK &&
          sel_n == sizeof q8b && !memcmp(sel, q8b, sel_n),
          "kfatbin select q8b payload");
    check(kfatbin_select(packed, pn, 80, &sel, &sel_n) == KFATBIN_ERR_NO_BINARY,
          "kfatbin missing arch");
    check(kfatbin_select(packed, pn - 1, 87, &sel, &sel_n) == KFATBIN_ERR_IMAGE,
          "kfatbin truncated");
    packed[0] ^= 0xff;
    check(kfatbin_select(packed, pn, 87, &sel, &sel_n) == KFATBIN_ERR_IMAGE,
          "kfatbin bad magic");
    packed[0] ^= 0xff;
    /* entry offset misalignment must be rejected */
    packed[12 + 8] |= 1;
    check(kfatbin_select(packed, pn, 87, &sel, &sel_n) == KFATBIN_ERR_IMAGE,
          "kfatbin unaligned entry offset");
    free(packed);

    check(kudacc_kfatbin_pack(images, 0, &pn) == NULL, "kfatbin empty rejected");
    images[1].size = 0;
    check(kudacc_kfatbin_pack(images, 2, &pn) == NULL, "kfatbin zero payload rejected");
    images[1].size = sizeof q8b;

    wrapped = kudacc_fatbin_wrap(cubin, sizeof cubin, 87, &wn);
    check(wrapped != NULL, "fatbin wrap");
    if (!wrapped) return 1;
    check(fatbin_probe(wrapped, wn) == 1, "fatbin probe");
    check(fatbin_image_size(wrapped) == wn, "fatbin image_size");
    check(fatbin_select(wrapped, wn, 87, &sel, &sel_n) == FATBIN_OK &&
          sel_n == ((sizeof cubin + 7) & ~(size_t)7) &&
          !memcmp(sel, cubin, sizeof cubin), "fatbin select sm_87 payload");
    check(fatbin_select(wrapped, wn, 90, &sel, &sel_n) == FATBIN_ERR_NO_BINARY,
          "fatbin other SM major");
    check(fatbin_select(wrapped, wn - 1, 87, &sel, &sel_n) == FATBIN_ERR_IMAGE,
          "fatbin truncated");
    free(wrapped);

    if (g_fail) { printf("\n%d FAILED\n", g_fail); return 1; }
    printf("\nALL PACK CHECKS PASSED\n");
    return 0;
}