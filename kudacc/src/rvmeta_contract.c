/*
 * rvmeta_contract.c - rule table R01..R12 + checker for the .rvmeta sidecar.
 *
 * The RV path lowers the kfe AST to freestanding C99/RVV with native 64-bit
 * pointers and a block-level entry ABI (rvk_image.h), so its contract differs
 * from kmeta's SSBO/uniform waist: argument correspondence is the natural-
 * aligned params window unpacked via `_pb + offset, size`, buffer
 * correspondence is native pointer pass-through, and the thread-index space
 * is the caller-supplied kuda_rv_dim_t.  The rules below pin exactly the
 * recorded facts the kudacc-rv backend and the K3 runtime rely on; each has a
 * targeted counterexample in tests/test_rv_contract.c.
 *
 * SPDX-License-Identifier: MIT
 */
#include "rvmeta_contract.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

const struct rvmeta_contract_rule rvmeta_contract_rules[] = {
    { "R01", "header and framing",
      "magic == RVMETA_MAGIC, version == RVMETA_VERSION, header_bytes == "
      "sizeof(rvmeta_header), 1 <= kernel_count <= RVK_MAX_KERNELS, all "
      "records inside the buffer, c_offset == header_bytes + kernel_count * "
      "sizeof(rvk_kernel_record), c_bytes > 0, total_bytes == c_offset + "
      "c_bytes == buffer extent",
      "artifact identity and framing" },
    { "R02", "C payload integrity",
      "the embedded C TU contains no NUL byte, opens with the kudacc (rv_c) "
      "prologue marker and includes kudacc_rv_rt.h",
      "the TU the cross-compiler receives is the TU the producer emitted" },
    { "R03", "kernel names",
      "each name is NUL-terminated within RVK_NAME_MAX, non-empty, unique, "
      "and consists of identifier characters only",
      "name-based entry-symbol lookup is injective" },
    { "R04", "parameter window",
      "params in ordinal order; kind base in {POINTER, SCALAR}, WRITABLE only "
      "on pointers; pointers 8 bytes, scalars >= 1 byte; offset == "
      "align-to-min(size,16) of the running end; param_total == align4(end); "
      "nparams <= RVK_MAX_PARAMS",
      "argument correspondence: libkuda pack_params and the record compute "
      "the same window" },
    { "R05", "entry offsets unset",
      "every record's entry_offset == 0 in the sidecar stage",
      "the backend ELF symbol table is the sole authority for entry offsets" },
    { "R06", "flag well-formedness",
      "low flag bits subset of RVK_FLAG_* (0x7f); nonzero upper-16 SoA bytes "
      "implies COMPACT_SOA; at most one of GRID_STRIDE / LINEAR_1D / "
      "SPLIT_RED",
      "launch partition strategy and shared-layout decisions are unambiguous" },
    { "R07", "shared budget declaration",
      "a record without USES_SMEM has shared_size == 0",
      "no hidden shared-memory use beyond the recorded budget" },
    { "R08", "entry correspondence",
      "the C TU defines exactly one void __kuda_rv_entry_<name>( per record "
      "and the total entry-definition count equals kernel_count",
      "name-to-code correspondence: every record resolves to exactly one "
      "compiled block function" },
    { "R09", "window/code agreement",
      "inside each kernel's entry body, every recorded parameter appears as "
      "a `_pb + <offset>, <size>` unpack matching the record",
      "the code reads each argument at exactly the recorded window position" },
    { "R10", "precision declaration",
      "RVMETA_FLAG_STRICT_FP32 implies the C TU does not include the "
      "SpacemiT IME2 quantized-activation header",
      "the declared FP32 precision contract matches the emitted lowering" },
    { "R11", "split-reduction declaration",
      "RVK_FLAG_SPLIT_RED implies the entry body tests both phase tags "
      "0x80000001u and 0x80000002u on _dim->grid[2]",
      "the two-phase split-reduction protocol the launcher drives is present" },
    { "R12", "shuffle declaration",
      "RVK_FLAG_HAS_SHUFFLE implies the entry body contains a shuffle "
      "lowering marker (_shfl state-machine fields, kfe_rvv_warp RVV helper "
      "calls, __riscv_v RVV intrinsics or vfred reductions)",
      "warp shuffle semantics are lowered, never silently dropped" },
};

const unsigned rvmeta_contract_rule_count =
    (unsigned)(sizeof rvmeta_contract_rules / sizeof rvmeta_contract_rules[0]);

/* ---- report helpers ------------------------------------------------------- */

static void viol(struct rvmeta_contract_report *rep, const char *rule,
                 const char *kernel, const char *fmt, ...)
{
    va_list ap;
    if (!rep) return;
    rep->nviolations++;
    if (rep->nstored >= RVMETA_CONTRACT_MAX_VIOLATIONS) return;
    {
        struct rvmeta_violation *v = &rep->v[rep->nstored++];
        snprintf(v->rule, sizeof v->rule, "%s", rule);
        snprintf(v->kernel, sizeof v->kernel, "%s", kernel ? kernel : "-");
        va_start(ap, fmt);
        vsnprintf(v->detail, sizeof v->detail, fmt, ap);
        va_end(ap);
    }
}

void rvmeta_contract_format(const struct rvmeta_contract_report *rep,
                            char *buf, size_t bufsz)
{
    if (!buf || !bufsz) return;
    if (!rep || rep->nviolations == 0) {
        snprintf(buf, bufsz, "conforming");
        return;
    }
    snprintf(buf, bufsz, "%s [%s] %s (%u violation%s total)",
             rep->v[0].rule, rep->v[0].kernel, rep->v[0].detail,
             rep->nviolations, rep->nviolations == 1 ? "" : "s");
}

/* ---- bounded blob accessors ----------------------------------------------- */

static void get_rec(const uint8_t *sc, uint32_t i, struct rvk_kernel_record *r)
{
    memcpy(r, sc + sizeof(struct rvmeta_header) +
           (size_t)i * sizeof(struct rvk_kernel_record), sizeof *r);
}

static size_t count_occurs(const char *hay, const char *needle)
{
    size_t n = 0, nl = strlen(needle);
    const char *p = hay;
    if (!nl) return 0;
    while ((p = strstr(p, needle)) != NULL) { n++; p += nl; }
    return n;
}

static uint16_t align_up(uint16_t off, uint16_t al)
{
    if (al <= 1) return off;
    return (uint16_t)((off + al - 1u) & ~(al - 1u));
}

static int ident_char(char ch)
{
    return (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') ||
           (ch >= '0' && ch <= '9') || ch == '_';
}

/* Entry-body slice for one kernel: [definition of its entry .. next entry
 * definition or end of TU).  Returns NULL when the definition is absent
 * (R08 already reports that). */
static const char *entry_slice(const char *text, const char *name,
                               size_t *len_out)
{
    char pat[RVK_NAME_MAX + 32];
    const char *start, *end;
    snprintf(pat, sizeof pat, "void __kuda_rv_entry_%s(", name);
    start = strstr(text, pat);
    if (!start) return NULL;
    end = strstr(start + 1, "void __kuda_rv_entry_");
    *len_out = end ? (size_t)(end - start) : strlen(start);
    return start;
}

static int slice_has(const char *slice, size_t len, const char *needle)
{
    size_t nl = strlen(needle);
    size_t i;
    if (nl > len) return 0;
    for (i = 0; i + nl <= len; i++)
        if (!memcmp(slice + i, needle, nl)) return 1;
    return 0;
}

/* ---- the checker ---------------------------------------------------------- */

unsigned rvmeta_contract_check(const uint8_t *sc, size_t n,
                               struct rvmeta_contract_report *rep)
{
    struct rvmeta_header h;
    struct rvk_kernel_record r;
    struct rvmeta_contract_report local;
    char *text = NULL;
    size_t rec_end;
    uint32_t k;

    if (!rep) rep = &local;
    memset(rep, 0, sizeof *rep);
    if (!sc) { viol(rep, "R01", NULL, "null buffer"); return 1; }

    /* R01: header + framing.  Bail out early when the record walk or the
     * payload window would be unsafe. */
    if (n < sizeof h) { viol(rep, "R01", NULL, "truncated header"); return 1; }
    memcpy(&h, sc, sizeof h);
    if (h.magic != RVMETA_MAGIC)
        viol(rep, "R01", NULL, "bad magic 0x%08x", (unsigned)h.magic);
    if (h.version != RVMETA_VERSION)
        viol(rep, "R01", NULL, "bad version %u", (unsigned)h.version);
    if (h.header_bytes != sizeof h)
        viol(rep, "R01", NULL, "header_bytes %u != %u",
             (unsigned)h.header_bytes, (unsigned)sizeof h);
    if (h.kernel_count == 0 || h.kernel_count > RVK_MAX_KERNELS)
        viol(rep, "R01", NULL, "kernel_count %u out of [1,%u]",
             (unsigned)h.kernel_count, (unsigned)RVK_MAX_KERNELS);
    rec_end = sizeof h + (size_t)h.kernel_count * sizeof r;
    if (h.kernel_count == 0 || h.kernel_count > RVK_MAX_KERNELS ||
        rec_end > n || h.c_offset != rec_end || h.c_bytes == 0 ||
        (size_t)h.c_offset + h.c_bytes > n ||
        h.total_bytes != h.c_offset + h.c_bytes || h.total_bytes != n) {
        viol(rep, "R01", NULL, "framing: c_offset=%u c_bytes=%u total=%u n=%u",
             (unsigned)h.c_offset, (unsigned)h.c_bytes,
             (unsigned)h.total_bytes, (unsigned)n);
        return rep->nviolations;
    }
    if (h.flags & ~RVMETA_FLAG_STRICT_FP32)
        viol(rep, "R01", NULL, "unknown header flags 0x%08x", (unsigned)h.flags);

    /* R02: C payload integrity (NUL-free, prologue markers). */
    text = (char *)malloc((size_t)h.c_bytes + 1);
    if (!text) { viol(rep, "R02", NULL, "out of memory"); return 1; }
    memcpy(text, sc + h.c_offset, h.c_bytes);
    text[h.c_bytes] = 0;
    if (memchr(sc + h.c_offset, 0, h.c_bytes))
        viol(rep, "R02", NULL, "embedded NUL in C payload");
    if (strncmp(text, "/* Generated by kudacc (rv_c)", 29) != 0)
        viol(rep, "R02", NULL, "missing rv_c prologue marker");
    if (!strstr(text, "#include \"kudacc_rv_rt.h\""))
        viol(rep, "R02", NULL, "missing kudacc_rv_rt.h include");

    /* R10: strict-fp32 declaration vs IME2 quantized-activation include. */
    if ((h.flags & RVMETA_FLAG_STRICT_FP32) &&
        strstr(text, "kudacc_spacemit_ime2.h"))
        viol(rep, "R10", NULL,
             "STRICT_FP32 sidecar includes the IME2 quantized header");

    /* R08 (total): entry-definition count == kernel_count. */
    {
        size_t ndef = count_occurs(text, "void __kuda_rv_entry_");
        if (ndef != h.kernel_count)
            viol(rep, "R08", NULL, "%u entry definitions != %u records",
                 (unsigned)ndef, (unsigned)h.kernel_count);
    }

    for (k = 0; k < h.kernel_count; k++) {
        const char *slice;
        size_t slen = 0;
        uint16_t p, off = 0;
        uint32_t low, part;
        get_rec(sc, k, &r);
        r.name[RVK_NAME_MAX - 1] = 0;

        /* R03: names. */
        {
            size_t j;
            int ok = 1;
            if (!r.name[0]) {
                viol(rep, "R03", r.name, "empty kernel name");
                ok = 0;
            }
            for (j = 0; j < RVK_NAME_MAX && r.name[j]; j++)
                if (!ident_char(r.name[j])) {
                    viol(rep, "R03", r.name, "non-identifier character");
                    ok = 0;
                    break;
                }
            if (ok) {
                uint32_t k2;
                for (k2 = 0; k2 < k; k2++) {
                    struct rvk_kernel_record r2;
                    get_rec(sc, k2, &r2);
                    r2.name[RVK_NAME_MAX - 1] = 0;
                    if (!strcmp(r2.name, r.name)) {
                        viol(rep, "R03", r.name, "duplicate kernel name");
                        break;
                    }
                }
            }
        }

        /* R04: parameter window (same arithmetic as rv_init_kernel_record
         * and the libkuda RV packer). */
        if (r.nparams > RVK_MAX_PARAMS)
            viol(rep, "R04", r.name, "nparams %u > %u",
                 (unsigned)r.nparams, (unsigned)RVK_MAX_PARAMS);
        for (p = 0; p < r.nparams && p < RVK_MAX_PARAMS; p++) {
            const struct rvk_param *pp = &r.params[p];
            uint16_t al, base;
            if (pp->ordinal != p)
                viol(rep, "R04", r.name, "param %u ordinal %u",
                     (unsigned)p, (unsigned)pp->ordinal);
            base = (uint16_t)(pp->kind & 0xffu);
            if ((pp->kind & ~0x101u) != 0 ||
                (base != RVK_ARG_POINTER && base != RVK_ARG_SCALAR))
                viol(rep, "R04", r.name, "param %u bad kind 0x%x",
                     (unsigned)p, (unsigned)pp->kind);
            if ((pp->kind & RVK_ARG_WRITABLE) && base != RVK_ARG_POINTER)
                viol(rep, "R04", r.name, "param %u WRITABLE scalar", (unsigned)p);
            if (base == RVK_ARG_POINTER && pp->size != 8)
                viol(rep, "R04", r.name, "param %u pointer size %u != 8",
                     (unsigned)p, (unsigned)pp->size);
            if (base == RVK_ARG_SCALAR && pp->size == 0)
                viol(rep, "R04", r.name, "param %u zero-sized scalar", (unsigned)p);
            al = pp->size > 16 ? 16 : pp->size;
            if (pp->offset != align_up(off, al))
                viol(rep, "R04", r.name, "param %u offset %u != aligned %u",
                     (unsigned)p, (unsigned)pp->offset,
                     (unsigned)align_up(off, al));
            off = (uint16_t)(pp->offset + pp->size);
        }
        if (r.nparams <= RVK_MAX_PARAMS && r.param_total != align_up(off, 4))
            viol(rep, "R04", r.name, "param_total %u != align4(%u)",
                 (unsigned)r.param_total, (unsigned)off);

        /* R05: entry offsets are the backend's authority. */
        if (r.entry_offset != 0)
            viol(rep, "R05", r.name, "entry_offset %u preset in sidecar",
                 (unsigned)r.entry_offset);

        /* R06: flag well-formedness. */
        low = r.flags & 0xffffu;
        if (low & ~0x7fu)
            viol(rep, "R06", r.name, "unknown flag bits 0x%x",
                 (unsigned)(low & ~0x7fu));
        if ((r.flags >> RVK_FLAGS_SOA_SHIFT) != 0 &&
            !(low & RVK_FLAG_COMPACT_SOA))
            viol(rep, "R06", r.name, "SoA bytes without COMPACT_SOA");
        part = low & (RVK_FLAG_GRID_STRIDE | RVK_FLAG_LINEAR_1D |
                      RVK_FLAG_SPLIT_RED);
        if (part && (part & (part - 1)))
            viol(rep, "R06", r.name, "conflicting partition flags 0x%x",
                 (unsigned)part);

        /* R07: no hidden shared use. */
        if (!(low & RVK_FLAG_USES_SMEM) && r.shared_size != 0)
            viol(rep, "R07", r.name, "shared_size %u without USES_SMEM",
                 (unsigned)r.shared_size);

        /* R08 (per kernel): exactly one entry definition under this name. */
        {
            char pat[RVK_NAME_MAX + 32];
            snprintf(pat, sizeof pat, "void __kuda_rv_entry_%s(", r.name);
            if (count_occurs(text, pat) != 1)
                viol(rep, "R08", r.name, "entry definition count != 1");
        }

        slice = entry_slice(text, r.name, &slen);
        if (!slice) continue;   /* R08 already reported the missing body */

        /* R09: every recorded parameter is unpacked at its recorded window
         * position inside this kernel's body. */
        for (p = 0; p < r.nparams && p < RVK_MAX_PARAMS; p++) {
            char pat[64];
            snprintf(pat, sizeof pat, "_pb + %u, %u",
                     (unsigned)r.params[p].offset, (unsigned)r.params[p].size);
            if (!slice_has(slice, slen, pat))
                viol(rep, "R09", r.name, "param %u unpack `%s` absent",
                     (unsigned)p, pat);
        }

        /* R11: split-reduction phase protocol present when declared. */
        if ((low & RVK_FLAG_SPLIT_RED) &&
            (!slice_has(slice, slen, "0x80000001u") ||
             !slice_has(slice, slen, "0x80000002u")))
            viol(rep, "R11", r.name, "SPLIT_RED without both phase tags");

        /* R12: shuffle lowering present when declared. */
        if ((low & RVK_FLAG_HAS_SHUFFLE) &&
            !slice_has(slice, slen, "_shfl") &&
            !slice_has(slice, slen, "kfe_rvv_warp") &&
            !slice_has(slice, slen, "__riscv_v") &&
            !slice_has(slice, slen, "vfred"))
            viol(rep, "R12", r.name, "HAS_SHUFFLE without a shuffle lowering");
    }

    free(text);
    return rep->nviolations;
}