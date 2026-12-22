/*
 * kcaps.c - shared implementation of the capability declaration, the
 * per-kernel compile report and the expected-kernel manifest.
 *
 * Built into the driver (C) and both backends (C++), so it stays valid under
 * both languages: explicit casts, no VLAs, no designated initializers.
 *
 * SPDX-License-Identifier: MIT
 */
#include "kcaps.h"

#include <stdlib.h>
#include <string.h>
#include <ctype.h>

static const char *const feat_names[KCAP_FEATURE_COUNT] = {
    "shared_cap", "ssbo_abi", "warp_sync", "warp_shuffle", "inline_ptx",
    "wmma", "int64", "fp64", "fp16", "atomics", "templates", "references",
    "device_malloc", "dynamic_parallelism", "printf", "rdc", "recursion",
    "indirect_call", "aggregate_ptr", "dynamic_shared", "pointer_model",
    "fp_residual", "divergent_shuffle", "threadfence", "preprocess"
};

const char *kcap_feature_name(int f)
{
    if (f < 0 || f >= KCAP_FEATURE_COUNT) return "unknown";
    return feat_names[f];
}

int kcap_feature_id(const char *name)
{
    int i;
    for (i = 0; i < KCAP_FEATURE_COUNT; i++)
        if (!strcmp(name, feat_names[i])) return i;
    return -1;
}

int kcap_feature_from_reason(const char *reason)
{
    if (!reason) return -1;
    if (strstr(reason, "shuffle in divergent")) return KCAP_WARP_SHUFFLE;
    if (strstr(reason, "warp_shuffle"))         return KCAP_WARP_SHUFFLE;
    if (strstr(reason, "too many buffer args")) return KCAP_SSBO_ABI;
    if (strstr(reason, "unknown buffer binding")) return KCAP_POINTER_MODEL;
    if (strstr(reason, "(printf)"))            return KCAP_PRINTF;
    if (strstr(reason, "(device_malloc)"))       return KCAP_DEVICE_MALLOC;
    if (strstr(reason, "(dynamic_parallelism)")) return KCAP_DYNAMIC_PARALLELISM;
    if (strstr(reason, "(atomics)"))             return KCAP_ATOMICS;
    if (strstr(reason, "syncwarp"))             return KCAP_WARP_SYNC;
    if (strstr(reason, "inline asm"))           return KCAP_INLINE_PTX;
    if (strstr(reason, "needs prmt"))           return KCAP_INLINE_PTX;
    return -1;
}

void kcaps_emit_json(const struct kcaps *c, FILE *out)
{
    int i;
    fprintf(out, "{\"kcaps_version\":%u,\"target\":\"%s\",\"arch\":\"%s\","
                 "\"backend\":\"%s\",\"container\":\"%s\",",
            KCAPS_VERSION, c->target, c->arch, c->backend, c->container);
    fprintf(out, "\"language\":{\"glsl_profile\":\"%s\"},", c->glsl_profile);
    if (c->hardware_profile)
        fprintf(out, "\"hardware_profile\":{\"name\":\"%s\",\"version\":%u},",
                c->hardware_profile, c->hardware_profile_version);
    fprintf(out, "\"layout\":{\"pointer_bytes\":%u,\"param_base\":%u,"
                 "\"max_params\":%u,\"max_ssbo\":%u,\"cb0_bytes\":%u},",
            c->pointer_bytes, c->param_base, c->max_params, c->max_ssbo,
            c->cb0_bytes);
    fprintf(out, "\"resources\":{\"shared_bytes\":%u,\"warp_lanes\":%u,"
                 "\"subgroup_lanes\":%u},",
            c->shared_bytes, c->warp_lanes, c->subgroup_lanes);
    fprintf(out, "\"features\":{");
    for (i = 0; i < KCAP_FEATURE_COUNT; i++) {
        const struct kcap_status *s = &c->feat[i];
        fprintf(out, "%s\"%s\":{\"hw\":%u,\"compiler\":%u,\"runtime\":%u,"
                     "\"tested\":%u}",
                i ? "," : "", feat_names[i],
                s->hw, s->compiler, s->runtime, s->tested);
    }
    fprintf(out, "}}\n");
}

/* ---- lists ---------------------------------------------------------------- */

void kcap_list_free(struct kcap_list *l)
{
    free(l->e);
    l->e = NULL;
    l->n = l->cap = 0;
}

const struct kcap_entry *kcap_list_find(const struct kcap_list *l,
                                        const char *name)
{
    uint32_t i;
    for (i = 0; i < l->n; i++)
        if (!strcmp(l->e[i].name, name)) return &l->e[i];
    return NULL;
}

int kcap_list_add(struct kcap_list *l, const char *name, int state,
                  int feature, const char *msg)
{
    struct kcap_entry *e;
    if (l->n == l->cap) {
        uint32_t nc = l->cap ? l->cap * 2 : 64;
        struct kcap_entry *ne = (struct kcap_entry *)realloc(
            l->e, (size_t)nc * sizeof(*ne));
        if (!ne) return -1;
        l->e = ne;
        l->cap = nc;
    }
    e = &l->e[l->n++];
    memset(e, 0, sizeof *e);
    snprintf(e->name, sizeof e->name, "%s", name);
    e->state = state;
    e->feature = feature;
    if (msg) snprintf(e->msg, sizeof e->msg, "%s", msg);
    return 0;
}

int kcap_report_write(const struct kcap_list *l, const char *path)
{
    FILE *f = fopen(path, "w");
    uint32_t i;
    if (!f) return -1;
    for (i = 0; i < l->n; i++) {
        const struct kcap_entry *e = &l->e[i];
        if (e->state == KCAP_EMIT)
            fprintf(f, "emit %s\n", e->name);
        else
            fprintf(f, "decline %s %s %s\n", e->name,
                    kcap_feature_name(e->feature), e->msg);
    }
    fclose(f);
    return 0;
}

int kcap_report_read(struct kcap_list *l, const char *path,
                     char *err, size_t errsz)
{
    FILE *f = fopen(path, "r");
    char line[KCAP_NAME_MAX + KCAP_MSG_MAX + 64];
    if (!f) {
        if (err && errsz) snprintf(err, errsz, "cannot read report %s", path);
        return -1;
    }
    while (fgets(line, sizeof line, f)) {
        char verb[16], name[KCAP_NAME_MAX], feat[32], msg[KCAP_MSG_MAX];
        int nf;
        msg[0] = 0;
        nf = sscanf(line, "%15s %127s %31s %255[^\n]", verb, name, feat, msg);
        if (nf < 2) continue;
        if (!strcmp(verb, "emit")) {
            if (kcap_list_add(l, name, KCAP_EMIT, -1, NULL)) break;
        } else if (!strcmp(verb, "decline") && nf >= 3) {
            int id = kcap_feature_id(feat);
            if (id < 0) {
                if (err && errsz)
                    snprintf(err, errsz, "report %s: unknown feature '%s'",
                             path, feat);
                fclose(f);
                return -1;
            }
            if (kcap_list_add(l, name, KCAP_DECLINE, id, nf >= 4 ? msg : ""))
                break;
        }
    }
    fclose(f);
    return 0;
}

/* ---- manifest ------------------------------------------------------------- */

void kcap_manifest_free(struct kcap_manifest *m)
{
    free(m->e);
    m->e = NULL;
    m->n = m->cap = 0;
}

const struct kcap_expect *kcap_manifest_find(const struct kcap_manifest *m,
                                             const char *name)
{
    uint32_t i;
    for (i = 0; i < m->n; i++)
        if (!strcmp(m->e[i].name, name)) return &m->e[i];
    return NULL;
}

/* "emit" or "decline:<feature>"; returns state, sets *feature */
static int parse_status(const char *tok, int *feature, char *err, size_t errsz,
                        const char *path, int lineno)
{
    *feature = -1;
    if (!strcmp(tok, "emit")) return KCAP_EMIT;
    if (!strncmp(tok, "diverge:", 8)) {
        int id = kcap_feature_id(tok + 8);
        if (id >= 0) { *feature = id; return KCAP_DIVERGE; }
    }
    if (!strncmp(tok, "decline:", 8)) {
        int id = kcap_feature_id(tok + 8);
        if (id >= 0) {
            *feature = id;
            return KCAP_DECLINE;
        }
    }
    if (err && errsz)
        snprintf(err, errsz, "%s:%d: bad status '%s' (emit | decline:<feature>)",
                 path, lineno, tok);
    return -1;
}

int kcap_manifest_load(struct kcap_manifest *m, const char *path,
                       char *err, size_t errsz)
{
    FILE *f = fopen(path, "r");
    char line[512];
    int lineno = 0;
    if (!f) {
        if (err && errsz) snprintf(err, errsz, "cannot read manifest %s", path);
        return -1;
    }
    while (fgets(line, sizeof line, f)) {
        char name[KCAP_NAME_MAX], nv[64], qc[64];
        struct kcap_expect *e;
        lineno++;
        if (line[0] == '#' || line[0] == '\n') continue;
        if (sscanf(line, "%127s %63s %63s", name, nv, qc) != 3) {
            if (err && errsz)
                snprintf(err, errsz, "%s:%d: expected '<kernel> <nv> <qc>'",
                         path, lineno);
            goto fail;
        }
        if (kcap_manifest_find(m, name)) {
            if (err && errsz)
                snprintf(err, errsz, "%s:%d: duplicate kernel '%s'",
                         path, lineno, name);
            goto fail;
        }
        if (m->n == m->cap) {
            uint32_t nc = m->cap ? m->cap * 2 : 64;
            struct kcap_expect *ne = (struct kcap_expect *)realloc(
                m->e, (size_t)nc * sizeof(*ne));
            if (!ne) goto fail;
            m->e = ne;
            m->cap = nc;
        }
        e = &m->e[m->n];
        memset(e, 0, sizeof *e);
        snprintf(e->name, sizeof e->name, "%s", name);
        e->nv_state = parse_status(nv, &e->nv_feature, err, errsz, path, lineno);
        if (e->nv_state < 0) goto fail;
        e->qc_state = parse_status(qc, &e->qc_feature, err, errsz, path, lineno);
        if (e->qc_state < 0) goto fail;
        m->n++;
    }
    fclose(f);
    return 0;
fail:
    fclose(f);
    kcap_manifest_free(m);
    return -1;
}

/* ---- independent __global__ scan ------------------------------------------ */

/* Next token from preprocessed CUDA text, skipping comments, string/char
 * literals and linemarkers.  Returns token length, 0 at end of input.
 * Identifiers and punctuation only; the scanner never interprets types. */
static size_t next_token(const char *p, const char **tok, int *is_ident)
{
    const char *s = p;
    for (;;) {
        while (*s && isspace((unsigned char)*s)) s++;
        if (s[0] == '/' && s[1] == '/') {
            while (*s && *s != '\n') s++;
            continue;
        }
        if (s[0] == '/' && s[1] == '*') {
            s += 2;
            while (*s && !(s[0] == '*' && s[1] == '/')) s++;
            if (*s) s += 2;
            continue;
        }
        if (s[0] == '#' && (s == p || s[-1] == '\n')) {
            while (*s && *s != '\n') s++;
            continue;
        }
        break;
    }
    if (!*s) { *tok = s; *is_ident = 0; return 0; }
    if (isalpha((unsigned char)*s) || *s == '_') {
        const char *b = s;
        while (isalnum((unsigned char)*s) || *s == '_') s++;
        *tok = b;
        *is_ident = 1;
        return (size_t)(s - b);
    }
    if (*s == '"' || *s == '\'') {
        const char *b = s;
        char q = *s++;
        while (*s && *s != q) { if (*s == '\\' && s[1]) s++; s++; }
        if (*s) s++;
        *tok = b;
        *is_ident = 0;
        return (size_t)(s - b);   /* opaque literal: skipped, never a name */
    }
    *tok = s;
    *is_ident = 0;
    return 1;
}

static int tok_eq(const char *tok, size_t n, const char *lit)
{
    return strlen(lit) == n && !strncmp(tok, lit, n);
}

/* skip a balanced (...) run starting at the '(' token */
static const char *skip_parens(const char *p)
{
    int depth = 0;
    for (;;) {
        const char *t;
        int ident;
        size_t n = next_token(p, &t, &ident);
        if (!n) return t;
        if (!ident && *t == '(') depth++;
        else if (!ident && *t == ')') {
            depth--;
            if (depth == 0) return t + 1;
        }
        p = t + n;
    }
}

int kcap_scan_kernels(const char *src, char (*names)[KCAP_NAME_MAX], int max)
{
    const char *p = src;
    int count = 0;
    for (;;) {
        const char *t;
        int ident;
        size_t n = next_token(p, &t, &ident);
        if (!n) break;
        p = t + n;
        if (!ident || !tok_eq(t, n, "__global__")) continue;

        /* __global__ [void] [__launch_bounds__(...)] [__attribute__((...))]
         * <name> '(' */
        for (;;) {
            const char *q;
            int qid;
            size_t qn = next_token(p, &q, &qid);
            if (!qn) break;
            if (qid && (tok_eq(q, qn, "void") || tok_eq(q, qn, "__launch_bounds__")
                        || tok_eq(q, qn, "__attribute__"))) {
                p = q + qn;
                if (!tok_eq(q, qn, "void")) p = skip_parens(p);
                continue;
            }
            if (qid) {
                const char *a;
                int aid;
                size_t an;
                if (count >= max) return -1;
                if (qn >= KCAP_NAME_MAX) qn = KCAP_NAME_MAX - 1;
                memcpy(names[count], q, qn);
                names[count][qn] = 0;
                an = next_token(q + qn, &a, &aid);
                if (an == 1 && !aid && *a == '(') count++;
                p = q + qn;
            }
            break;
        }
    }
    return count;
}