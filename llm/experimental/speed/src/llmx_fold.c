/*
 * llmx_fold.c - RMSNorm weight folding of a GGUF file (llmx_speed.h, 3.1).
 *
 *   Linear_W(RMSNorm_g(x)) == (W diag(g)) (x / sqrt(mean(x^2) + eps))
 *
 * GGUF orientation: dims[0] is the row length = input features, so every
 * consumer row is multiplied element-wise by g (W[r][j] *= g[j]) and the norm
 * weight is then stored as 1.0.  Fold plan per layer L (names as bound by
 * weights_bind() in libs/engine/src/llm.c):
 *   blk.L.attn_norm.weight -> blk.L.attn_q/attn_k/attn_v.weight
 *                             (phi3: the fused blk.L.attn_qkv.weight)
 *   blk.L.ffn_norm.weight  -> blk.L.ffn_gate/ffn_up.weight
 *                             (phi3: the fused gate+up blk.L.ffn_up.weight)
 *   output_norm.weight     -> output.weight, only when that tensor exists
 *                             (never into a tied token_embd.weight)
 * Biases are added after the GEMV and are untouched; QK-norms and post-norms
 * are not followed by a Linear and are never folded.
 *
 * All-or-nothing per norm: folded iff the norm is F32, 1-D, of length
 * n_embd, and every consumer exists, is F32, 2-D with dims[0] == n_embd;
 * otherwise the norm and all its consumers stay byte-identical.  A norm that
 * is already all 1.0 is left alone (folding again changes nothing).
 *
 * The output is a streamed copy of the input (never the whole file in
 * memory, tensors processed one row block at a time) with only the payloads
 * of the folded tensors rewritten; header, metadata, offsets, padding and
 * every other byte are copied verbatim, and this is verified by re-reading
 * both files before the temporary output is renamed onto out_path.
 */
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

#include <gguf.h>
#include <llmx_speed.h>

#define FOLD_BUF (1u << 20)        /* streaming buffer, bytes */
#define FOLD_MAX_CONS 3
#define FOLD_NAME 96
#define FOLD_MAX_LAYERS 4096       /* generous bound on block_count */

static const char *const fold_archs[] = { "llama", "mistral", "qwen2", "qwen3", "phi3" };

typedef struct {
    char norm[FOLD_NAME];
    char cons[FOLD_MAX_CONS][FOLD_NAME];
    int nc;
    const gguf_tensor_info *tn;
    const gguf_tensor_info *tc[FOLD_MAX_CONS];
    float *g;                       /* norm values when folded */
    int fold;
} fold_plan;

/* one rewritten payload, in absolute file offsets */
typedef struct {
    uint64_t start, end;
    const fold_plan *p;             /* plan the tensor belongs to */
    int is_norm;
} fold_patch;

typedef struct {
    llmx_log_fn log;
    void *user;
} fold_log;

static void say(const fold_log *lg, const char *fmt, ...)
{
    char line[512];
    va_list ap;

    if (!lg->log)
        return;
    va_start(ap, fmt);
    vsnprintf(line, sizeof(line), fmt, ap);
    va_end(ap);
    lg->log(lg->user, line);
}

static int arch_supported(const char *arch)
{
    size_t i;

    for (i = 0; i < sizeof(fold_archs) / sizeof(fold_archs[0]); i++)
        if (strcmp(arch, fold_archs[i]) == 0)
            return 1;
    return 0;
}

static int has_suffix(const char *s, const char *suf)
{
    size_t a = strlen(s), b = strlen(suf);

    return a >= b && strcmp(s + a - b, suf) == 0;
}

static int name_cmp(const void *a, const void *b)
{
    return strcmp(*(const char *const *)a, *(const char *const *)b);
}

static int patch_cmp(const void *a, const void *b)
{
    const fold_patch *x = (const fold_patch *)a, *y = (const fold_patch *)b;

    return x->start < y->start ? -1 : (x->start > y->start ? 1 : 0);
}

typedef struct {
    uint64_t start, end;
    int patched;
} span;

static int span_cmp(const void *a, const void *b)
{
    const span *x = (const span *)a, *y = (const span *)b;

    return x->start < y->start ? -1 : (x->start > y->start ? 1 : 0);
}

/* Absolute byte range of a tensor payload; 0 when outside the file.
 * fsize is the size of the file on disk: gguf_context.file_size is only the
 * extent of the tensor data (data_offset + the largest tensor end), so it
 * cannot tell a truncated payload from a complete one. */
static int tensor_span(const gguf_context *g, uint64_t fsize, const gguf_tensor_info *ti,
                       uint64_t *start, uint64_t *end)
{
    uint64_t nb = gguf_tensor_nbytes(ti), s;

    if (ti->offset > UINT64_MAX - g->data_offset)
        return 0;
    s = g->data_offset + ti->offset;
    if (nb > UINT64_MAX - s || s + nb > fsize)
        return 0;
    *start = s;
    *end = s + nb;
    return 1;
}

/* Fill in plan p (names already set): decide whether it can be folded. */
static int plan_decide(gguf_context *g, fold_plan *p, uint64_t n_embd,
                       const char *ambiguous, const fold_log *lg,
                       llmx_fold_report *rep)
{
    const gguf_tensor_info *tn = gguf_tensor_find(g, p->norm);
    uint64_t j;
    int i, ones = 1;

    p->tn = tn;
    if (!tn) {
        say(lg, "略過 %s：檔案中沒有此張量", p->norm);
        return 0;
    }
    if (tn->type != GGML_TYPE_F32) {
        say(lg, "略過 %s：norm 型別為 %s（只折疊 F32）", p->norm, ggml_type_name(tn->type));
        goto skip;
    }
    if (tn->n_dims != 1 || tn->dims[0] != n_embd) {
        say(lg, "略過 %s：形狀不符（應為 1 維、長度 %llu）", p->norm,
            (unsigned long long)n_embd);
        goto skip;
    }
    if (ambiguous && gguf_tensor_find(g, ambiguous)) {
        say(lg, "略過 %s：同時存在 %s，張量配置與引擎綁定方式不一致", p->norm, ambiguous);
        goto skip;
    }
    for (i = 0; i < p->nc; i++) {
        const gguf_tensor_info *tc = gguf_tensor_find(g, p->cons[i]);
        p->tc[i] = tc;
        if (!tc) {
            say(lg, "略過 %s：缺少消費者 %s", p->norm, p->cons[i]);
            goto skip;
        }
        if (tc->type != GGML_TYPE_F32) {
            say(lg, "略過 %s：消費者 %s 為 %s（非 F32，需重新量化，並非無損；整組不折疊）",
                p->norm, p->cons[i], ggml_type_name(tc->type));
            goto skip;
        }
        if (tc->n_dims != 2 || tc->dims[0] != n_embd) {
            say(lg, "略過 %s：消費者 %s 形狀不符（應為 2 維且 dims[0] = %llu）",
                p->norm, p->cons[i], (unsigned long long)n_embd);
            goto skip;
        }
    }
    p->g = (float *)malloc((size_t)n_embd * sizeof(float));
    if (!p->g || gguf_tensor_read(g, tn, 0, p->g, n_embd * sizeof(float))) {
        say(lg, "錯誤：無法讀取 %s", p->norm);
        free(p->g);
        p->g = NULL;
        return -1;
    }
    for (j = 0; j < n_embd; j++) {
        if (!isfinite(p->g[j])) {
            say(lg, "略過 %s：含有非有限值（NaN/Inf）", p->norm);
            free(p->g);
            p->g = NULL;
            goto skip;
        }
        if (p->g[j] != 1.0f)
            ones = 0;
    }
    if (ones) {
        say(lg, "略過 %s：數值已全為 1.0（已折疊過），內容不變", p->norm);
        free(p->g);
        p->g = NULL;
        goto skip;
    }
    p->fold = 1;
    rep->norms_folded++;
    rep->linears_folded += p->nc;
    if (p->nc == 1)
        say(lg, "折疊 %s → %s", p->norm, p->cons[0]);
    else if (p->nc == 2)
        say(lg, "折疊 %s → %s、%s", p->norm, p->cons[0], p->cons[1]);
    else
        say(lg, "折疊 %s → %s、%s、%s", p->norm, p->cons[0], p->cons[1], p->cons[2]);
    return 0;
skip:
    rep->norms_skipped++;
    return 0;
}

static int copy_bytes(FILE *in, FILE *out, uint64_t n, unsigned char *buf)
{
    while (n) {
        size_t k = n < FOLD_BUF ? (size_t)n : FOLD_BUF;
        if (fread(buf, 1, k, in) != k || fwrite(buf, 1, k, out) != k)
            return -1;
        n -= k;
    }
    return 0;
}

/* Write the patched payload of one tensor; `in` is positioned at its start. */
static int write_patch(FILE *in, FILE *out, const fold_patch *pt, unsigned char *buf,
                       const fold_log *lg)
{
    uint64_t n = pt->p->tn->dims[0];          /* row length */
    uint64_t bytes = pt->end - pt->start, done = 0;
    size_t row_bytes = (size_t)n * sizeof(float);
    size_t rows_blk = FOLD_BUF / row_bytes, r, j;
    float *f = (float *)buf;

    if (pt->is_norm) {
        size_t per = FOLD_BUF / sizeof(float);
        for (j = 0; j < per; j++)
            f[j] = 1.0f;
        while (done < bytes) {
            uint64_t k = bytes - done < FOLD_BUF ? bytes - done : FOLD_BUF;
            if (fwrite(buf, 1, (size_t)k, out) != (size_t)k)
                return -1;
            done += k;
        }
        return fseeko(in, (off_t)pt->end, SEEK_SET) ? -1 : 0;
    }
    if (rows_blk == 0)
        return -1;                  /* row longer than the buffer (n_embd checked earlier) */
    while (done < bytes) {
        uint64_t left = (bytes - done) / row_bytes;
        size_t nr = left < rows_blk ? (size_t)left : rows_blk;
        if (nr == 0)
            return -1;              /* payload is not a whole number of rows */
        if (fread(buf, 1, nr * row_bytes, in) != nr * row_bytes)
            return -1;
        /* refuse a product that overflows f32 (finite W, finite g, |W g| too
         * large): the folded file would not be equivalent.  Non-finite values
         * already present in W stay non-finite, as W * g does. */
        for (r = 0; r < nr * (size_t)n; r++) {
            float g = pt->p->g[r % (size_t)n];
            if (isfinite(f[r]) && !isfinite((float)((double)f[r] * (double)g))) {
                say(lg, "錯誤：%s 乘上 norm 後超出 f32 範圍", pt->p->norm);
                return -1;
            }
        }
        llmx_fold_cols_f32(f, nr, (size_t)n, pt->p->g);
        if (fwrite(buf, 1, nr * row_bytes, out) != nr * row_bytes)
            return -1;
        done += (uint64_t)nr * row_bytes;
    }
    return 0;
}

/* Re-read input and output: equal outside the patches, norms == 1.0. */
static int verify_copy(const char *in_path, const char *tmp, const fold_patch *pt, size_t np,
                       uint64_t size, unsigned char *b1, unsigned char *b2)
{
    FILE *a = fopen(in_path, "rb"), *b = fopen(tmp, "rb");
    uint64_t pos = 0;
    size_t i = 0;
    int rc = -1;

    if (!a || !b)
        goto out;
    if (fseeko(b, 0, SEEK_END) || (uint64_t)ftello(b) != size || fseeko(b, 0, SEEK_SET))
        goto out;
    while (pos < size) {
        uint64_t stop = i < np ? pt[i].start : size;
        while (pos < stop) {
            size_t k = stop - pos < FOLD_BUF ? (size_t)(stop - pos) : FOLD_BUF;
            if (fread(b1, 1, k, a) != k || fread(b2, 1, k, b) != k || memcmp(b1, b2, k))
                goto out;
            pos += k;
        }
        if (i < np) {
            if (pt[i].is_norm) {
                uint64_t n = (pt[i].end - pt[i].start) / sizeof(float), j;
                float one = 1.0f, v;
                for (j = 0; j < n; j++) {
                    if (fread(&v, sizeof(v), 1, b) != 1 || memcmp(&v, &one, sizeof(v)))
                        goto out;
                }
            } else if (fseeko(b, (off_t)pt[i].end, SEEK_SET)) {
                goto out;
            }
            if (fseeko(a, (off_t)pt[i].end, SEEK_SET))
                goto out;
            pos = pt[i].end;
            i++;
        }
    }
    rc = (fgetc(a) == EOF && fgetc(b) == EOF) ? 0 : -1;
out:
    if (a)
        fclose(a);
    if (b)
        fclose(b);
    return rc;
}

/* Create a fresh temporary file next to out_path (same directory, so the
 * final rename is atomic).  Mode 0666 & ~umask, like fopen. */
static FILE *tmp_create(const char *out_path, char *name, size_t cap)
{
    unsigned k;

    for (k = 0; k < 100; k++) {
        int fd;
        FILE *f;
        if ((size_t)snprintf(name, cap, "%s.tmp.%ld.%u", out_path, (long)getpid(), k) >= cap)
            return NULL;
        fd = open(name, O_WRONLY | O_CREAT | O_EXCL, 0666);
        if (fd < 0) {
            if (errno == EEXIST)
                continue;
            return NULL;
        }
        f = fdopen(fd, "wb");
        if (!f) {
            close(fd);
            remove(name);
        }
        return f;
    }
    return NULL;
}

int llmx_fold_gguf(const char *in_path, const char *out_path,
                   llmx_fold_report *rep, llmx_log_fn log, void *user)
{
    llmx_fold_report dummy;
    fold_log lg;
    struct stat si, so;
    gguf_context *g = NULL;
    const char *arch;
    char key[160], *tmp = NULL;
    const char **names = NULL;
    fold_plan *plans = NULL;
    fold_patch *pt = NULL;
    span *sp = NULL;
    unsigned char *buf = NULL, *buf2 = NULL;
    FILE *in = NULL, *out = NULL;
    uint64_t nl = 0, n_embd = 0, i, pos, fsize;
    size_t np_plan = 0, npt = 0, k;
    int c, rc = -1;
    size_t tmp_cap;

    lg.log = log;
    lg.user = user;
    if (!rep)
        rep = &dummy;
    memset(rep, 0, sizeof(*rep));
    if (!in_path || !out_path || !*in_path || !*out_path) {
        say(&lg, "錯誤：輸入或輸出路徑為空");
        return -1;
    }
    if (strcmp(in_path, out_path) == 0) {
        say(&lg, "錯誤：輸入與輸出為同一個檔案（%s），拒絕原地改寫", in_path);
        return -1;
    }
    if (stat(in_path, &si)) {
        say(&lg, "錯誤：無法讀取輸入檔 %s", in_path);
        return -1;
    }
    if (stat(out_path, &so) == 0 && so.st_dev == si.st_dev && so.st_ino == si.st_ino) {
        say(&lg, "錯誤：輸出 %s 與輸入是同一個檔案（連結），拒絕原地改寫", out_path);
        return -1;
    }
    /* The whole input is copied; its size comes from the file system, not
     * from gguf_open (see tensor_span). */
    fsize = (uint64_t)si.st_size;
    g = gguf_open(in_path);
    if (!g) {
        say(&lg, "錯誤：%s 不是有效的 GGUF 檔", in_path);
        return -1;
    }
    if (g->data_offset > fsize) {
        say(&lg, "錯誤：%s 不是有效的 GGUF 檔", in_path);
        goto out;
    }

    arch = gguf_str(g, "general.architecture");
    if (arch)
        snprintf(rep->arch, sizeof(rep->arch), "%s", arch);
    if (!arch || !arch_supported(arch)) {
        rep->refused = 1;
        say(&lg, "拒絕：架構 %s 不支援折疊（僅支援 llama、mistral、qwen2、qwen3、phi3），未建立輸出檔",
            arch ? arch : "（缺少 general.architecture）");
        goto out;
    }
    snprintf(key, sizeof(key), "%s.block_count", arch);
    if (!gguf_u64(g, key, &nl)) {
        say(&lg, "錯誤：缺少或無效的 %s", key);
        goto out;
    }
    /* a real model has several tensors per layer: a larger count is a
     * corrupt or crafted header (and would only make the plan big) */
    if (nl > FOLD_MAX_LAYERS || nl > g->n_tensors) {
        say(&lg, "錯誤：%s = %llu 不合理（張量只有 %llu 個，上限 %u 層）", key,
            (unsigned long long)nl, (unsigned long long)g->n_tensors, (unsigned)FOLD_MAX_LAYERS);
        goto out;
    }
    snprintf(key, sizeof(key), "%s.embedding_length", arch);
    if (!gguf_u64(g, key, &n_embd) || n_embd == 0) {
        say(&lg, "錯誤：缺少或無效的 %s", key);
        goto out;
    }
    if (n_embd > FOLD_BUF / sizeof(float)) {
        say(&lg, "錯誤：n_embd = %llu 超出本工具的串流緩衝區上限 %u",
            (unsigned long long)n_embd, (unsigned)(FOLD_BUF / sizeof(float)));
        goto out;
    }
    rep->n_layers = (int)nl;
    say(&lg, "架構 %s，%llu 層，n_embd = %llu，張量 %llu 個", arch, (unsigned long long)nl,
        (unsigned long long)n_embd, (unsigned long long)g->n_tensors);

    /* tensor directory sanity: unique names, payloads inside the file */
    names = (const char **)malloc((size_t)(g->n_tensors ? g->n_tensors : 1) * sizeof(*names));
    sp = (span *)malloc((size_t)(g->n_tensors ? g->n_tensors : 1) * sizeof(*sp));
    if (!names || !sp)
        goto out;
    for (i = 0; i < g->n_tensors; i++)
        names[i] = g->tensors[i].name;
    qsort(names, (size_t)g->n_tensors, sizeof(*names), name_cmp);
    for (i = 1; i < g->n_tensors; i++) {
        if (strcmp(names[i - 1], names[i]) == 0) {
            say(&lg, "錯誤：張量名稱重複：%s", names[i]);
            goto out;
        }
    }
    for (i = 0; i < g->n_tensors; i++) {
        if (!tensor_span(g, fsize, &g->tensors[i], &sp[i].start, &sp[i].end)) {
            say(&lg, "錯誤：張量 %s 超出檔案範圍", g->tensors[i].name);
            goto out;
        }
        sp[i].patched = 0;
    }

    /* fold plan, in file order of the decisions: layers, then the head */
    np_plan = (size_t)nl * 2 + 1;
    plans = (fold_plan *)calloc(np_plan, sizeof(*plans));
    if (!plans)
        goto out;
    for (i = 0; i < nl; i++) {
        int phi3 = strcmp(arch, "phi3") == 0;
        fold_plan *pa = &plans[2 * i], *pf = &plans[2 * i + 1];
        char amb_a[FOLD_NAME], amb_f[FOLD_NAME];

        snprintf(pa->norm, FOLD_NAME, "blk.%llu.attn_norm.weight", (unsigned long long)i);
        snprintf(pf->norm, FOLD_NAME, "blk.%llu.ffn_norm.weight", (unsigned long long)i);
        if (phi3) {
            pa->nc = 1;
            snprintf(pa->cons[0], FOLD_NAME, "blk.%llu.attn_qkv.weight", (unsigned long long)i);
            snprintf(amb_a, FOLD_NAME, "blk.%llu.attn_q.weight", (unsigned long long)i);
            pf->nc = 1;
            snprintf(pf->cons[0], FOLD_NAME, "blk.%llu.ffn_up.weight", (unsigned long long)i);
            snprintf(amb_f, FOLD_NAME, "blk.%llu.ffn_gate.weight", (unsigned long long)i);
        } else {
            pa->nc = 3;
            snprintf(pa->cons[0], FOLD_NAME, "blk.%llu.attn_q.weight", (unsigned long long)i);
            snprintf(pa->cons[1], FOLD_NAME, "blk.%llu.attn_k.weight", (unsigned long long)i);
            snprintf(pa->cons[2], FOLD_NAME, "blk.%llu.attn_v.weight", (unsigned long long)i);
            snprintf(amb_a, FOLD_NAME, "blk.%llu.attn_qkv.weight", (unsigned long long)i);
            pf->nc = 2;
            snprintf(pf->cons[0], FOLD_NAME, "blk.%llu.ffn_gate.weight", (unsigned long long)i);
            snprintf(pf->cons[1], FOLD_NAME, "blk.%llu.ffn_up.weight", (unsigned long long)i);
            amb_f[0] = 0;
        }
        if (plan_decide(g, pa, n_embd, amb_a, &lg, rep) ||
            plan_decide(g, pf, n_embd, amb_f[0] ? amb_f : NULL, &lg, rep))
            goto out;
    }
    {
        fold_plan *po = &plans[np_plan - 1];
        snprintf(po->norm, FOLD_NAME, "output_norm.weight");
        if (!gguf_tensor_find(g, "output.weight")) {
            if (gguf_tensor_find(g, "output_norm.weight")) {
                say(&lg, "略過 output_norm.weight：輸出頭與 token_embd.weight 共用（tied），不折疊");
                rep->norms_skipped++;
            } else {
                say(&lg, "略過 output_norm.weight：檔案中沒有此張量");
            }
        } else {
            po->nc = 1;
            snprintf(po->cons[0], FOLD_NAME, "output.weight");
            if (plan_decide(g, po, n_embd, NULL, &lg, rep))
                goto out;
        }
    }
    /* every other *_norm.weight is not followed by a Linear here */
    for (i = 0; i < g->n_tensors; i++) {
        const char *nm = g->tensors[i].name;
        int planned = 0;
        if (!has_suffix(nm, "_norm.weight"))
            continue;
        for (k = 0; k < np_plan && !planned; k++)
            planned = plans[k].norm[0] && strcmp(plans[k].norm, nm) == 0;
        if (planned)
            continue;
        if (strstr(nm, "attn_q_norm") || strstr(nm, "attn_k_norm"))
            say(&lg, "略過 %s：QK-norm 位於投影之後，不接 Linear，永不折疊", nm);
        else if (strstr(nm, "post"))
            say(&lg, "略過 %s：後置 norm 不接 Linear，永不折疊", nm);
        else
            say(&lg, "略過 %s：不在折疊計畫內", nm);
        rep->norms_skipped++;
    }

    /* patches: payloads of folded norms and their consumers */
    pt = (fold_patch *)malloc(np_plan * (FOLD_MAX_CONS + 1) * sizeof(*pt));
    if (!pt)
        goto out;
    for (k = 0; k < np_plan; k++) {
        fold_plan *p = &plans[k];
        if (!p->fold)
            continue;
        for (c = -1; c < p->nc; c++) {
            const gguf_tensor_info *ti = c < 0 ? p->tn : p->tc[c];
            fold_patch *q = &pt[npt++];
            tensor_span(g, fsize, ti, &q->start, &q->end);
            q->p = p;
            q->is_norm = c < 0;
            sp[ti - g->tensors].patched = 1;
        }
    }
    qsort(pt, npt, sizeof(*pt), patch_cmp);
    /* a rewritten payload must not share bytes with any other tensor */
    /* One sweep over the start-sorted non-empty spans: every overlapping
     * pair is seen when its later-starting member is visited, as the largest
     * end so far (of any span / of a patched span) reaching past its start.
     * Zero-length spans share no bytes and are skipped.  O(n log n). */
    qsort(sp, (size_t)g->n_tensors, sizeof(*sp), span_cmp);
    {
        uint64_t max_end_all = 0, max_end_pat = 0;
        for (i = 0; i < g->n_tensors; i++) {
            if (sp[i].start >= sp[i].end)
                continue;
            if ((sp[i].patched && max_end_all > sp[i].start) ||
                (!sp[i].patched && max_end_pat > sp[i].start)) {
                say(&lg, "錯誤：要改寫的張量與其他張量的資料區重疊，無法安全折疊");
                goto out;
            }
            if (sp[i].end > max_end_all)
                max_end_all = sp[i].end;
            if (sp[i].patched && sp[i].end > max_end_pat)
                max_end_pat = sp[i].end;
        }
    }

    /* streamed copy into a temporary file next to out_path */
    buf = (unsigned char *)malloc(FOLD_BUF);
    buf2 = (unsigned char *)malloc(FOLD_BUF);
    tmp_cap = strlen(out_path) + 64;
    tmp = (char *)malloc(tmp_cap);
    if (!buf || !buf2 || !tmp)
        goto out;
    in = fopen(in_path, "rb");
    if (!in) {
        say(&lg, "錯誤：無法開啟 %s", in_path);
        goto out;
    }
    out = tmp_create(out_path, tmp, tmp_cap);
    if (!out) {
        say(&lg, "錯誤：無法在輸出位置建立暫存檔（%s）", out_path);
        free(tmp);
        tmp = NULL;
        goto out;
    }
    pos = 0;
    for (k = 0; k < npt; k++) {
        if (copy_bytes(in, out, pt[k].start - pos, buf) || write_patch(in, out, &pt[k], buf, &lg))
            goto io_fail;
        pos = pt[k].end;
    }
    if (copy_bytes(in, out, fsize - pos, buf) || fgetc(in) != EOF)
        goto io_fail;
    fclose(in);
    in = NULL;
    if (fflush(out) || fsync(fileno(out))) {
        fclose(out);
        out = NULL;
        goto io_fail;
    }
    if (fclose(out)) {
        out = NULL;
        goto io_fail;
    }
    out = NULL;
    if (verify_copy(in_path, tmp, pt, npt, fsize, buf, buf2)) {
        say(&lg, "錯誤：輸出檢查失敗（改寫區以外的位元組與輸入不同）");
        goto io_fail;
    }
    if (rename(tmp, out_path)) {
        say(&lg, "錯誤：無法將暫存檔改名為 %s", out_path);
        goto io_fail;
    }
    free(tmp);
    tmp = NULL;
    say(&lg, "完成：折疊 %d 個 norm、%d 個線性層，略過 %d 個 norm，輸出 %s",
        rep->norms_folded, rep->linears_folded, rep->norms_skipped, out_path);
    rc = 0;
    goto out;

io_fail:
    say(&lg, "錯誤：寫入 %s 失敗，已刪除不完整的輸出", out_path);
out:
    if (in)
        fclose(in);
    if (out)
        fclose(out);
    if (tmp) {
        remove(tmp);
        free(tmp);
    }
    if (plans) {
        for (k = 0; k < np_plan; k++)
            free(plans[k].g);
        free(plans);
    }
    free(pt);
    free(sp);
    free(names);
    free(buf);
    free(buf2);
    gguf_close(g);
    return rc;
}
