/*
 * llm_x5090.inc - EXPERIMENTAL additions for the RTX 5090 (sm_120) path.
 *
 * Sampler part: x5090_sample_token(), an exact replacement of the stable
 * engine's sample_token() (libs/engine/src/llm.c, section "sampling").
 *
 * This file is NOT a stand-alone source.  It is #included after a
 * translation unit that already provides, with the stable engine's exact
 * definitions:
 *   - llm_params (include/llm.h), rng_next(), argmax(),
 *     sort_logit_indices() and sample_token();
 *   - <stdint.h>, <stdlib.h>, <string.h> and <math.h>.
 * That is either the unmodified libs/engine/src/llm.c (the unity unit
 * llm_ext_unit.c: there the stable function is renamed
 * llmx_stable_sample_token, `sample_token` is #defined to that name around
 * this include, and every call of sample_token() in llm.c is routed to
 * x5090_sample_token(); see llm_ext_unit.c) or
 * sampler/tests/test_sampler_exact.c, which carries a verbatim copy of the
 * sampling block and checks the copy against llm.c.  No system
 * header is included here (see the unity-TU hygiene notes in llm_ext.inc).
 * Every name defined here starts with x5090_.
 *
 * Contract: for every input (any n, any float values including -0.0, NaN
 * and +-inf, any llm_params, any rng state) x5090_sample_token() returns the
 * same token as sample_token(), consumes the same rng_next() draws, and
 * leaves the same bits in logits[] (both divide logits[] by the temperature
 * in place).  The greedy path (temperature <= 0) is argmax() itself.
 *
 * Why it is exact:
 *   1. Order.  sample_token() heap-sorts indices with logit_index_worse():
 *      a is worse than b iff l[a] < l[b] or (l[a] == l[b] and a > b).
 *      Without NaN this is a strict total order on distinct indices, so
 *      every correct sort yields the same permutation.  Here each index i
 *      becomes the 64-bit item (key(l[i]) << 32) | i, where key() maps a
 *      float to an unsigned integer that DEcreases as the float increases,
 *      with -0.0 first canonicalized to +0.0 (the comparator treats them as
 *      equal).  Ascending item order is then exactly "best first, ties by
 *      ascending index"; items are unique, so the order is unique.
 *   2. NaN.  With a NaN anywhere in logits[] (after the division) the
 *      comparator is not an order and the heap's result depends on
 *      positions.  Such inputs are handed to the engine's own
 *      sort_logit_indices() on the identity permutation, exactly as
 *      sample_token() does; only the speed differs.
 *   3. top_k.  Only the first m = top_k entries of the order are ever read,
 *      so a partial selection is enough: one histogram over the top 11 key
 *      bits finds the bucket that holds the m-th item; every item in a
 *      lower bucket ranks ahead of every item in that bucket, so sorting
 *      the items of buckets <= that one and keeping the first m gives the
 *      first m entries of the full order.
 *   4. Arithmetic.  Every exp((double)(l - mx)) is the same expression with
 *      the same operands as in sample_token(); it is computed once per
 *      entry and reused (exp is a pure function).  All double sums run
 *      serially in the same (sorted, or index) order, so they are
 *      bit-identical.
 *
 * Buffers are kept between calls and only grow.  Like sample_token(), the
 * function uses process-wide state (rng_state, and here the buffers), so it
 * is not reentrant.
 *
 * X5090_SAMPLER_MUTANT (compile-time, default 0) selects deliberately wrong
 * variants used only to show that sampler/tests/test_sampler_exact.c detects them;
 * see that file.  Production builds never define it.
 */

#ifndef X5090_SAMPLER_MUTANT
#define X5090_SAMPLER_MUTANT 0
#endif

#define X5090_RADIX_BITS 11
#define X5090_RADIX_SIZE (1u << X5090_RADIX_BITS)

static uint64_t *x5090_items;     /* (key << 32) | index */
static uint64_t *x5090_items_tmp; /* radix ping-pong buffer */
static int *x5090_order;          /* sorted indices, best first */
static double *x5090_expv;        /* exp((double)(l - mx)) per entry */
static size_t x5090_cap;          /* entries allocated in each buffer */

/* Grows all buffers to hold n entries.  Returns 0 on allocation failure;
 * the buffers allocated so far stay valid. */
static int x5090_reserve(size_t n)
{
    if (n <= x5090_cap)
        return 1;
    uint64_t *a = realloc(x5090_items, n * sizeof(*a));
    if (!a)
        return 0;
    x5090_items = a;
    uint64_t *b = realloc(x5090_items_tmp, n * sizeof(*b));
    if (!b)
        return 0;
    x5090_items_tmp = b;
    int *o = realloc(x5090_order, n * sizeof(*o));
    if (!o)
        return 0;
    x5090_order = o;
    double *e = realloc(x5090_expv, n * sizeof(*e));
    if (!e)
        return 0;
    x5090_expv = e;
    x5090_cap = n;
    return 1;
}

/* Order key: smaller key = larger float.  -0.0 is mapped to +0.0 first,
 * because logit_index_worse() compares them equal.  Not used for NaN. */
static uint32_t x5090_key(float v)
{
    uint32_t u;
#if X5090_SAMPLER_MUTANT != 1
    if (v == 0.0f)
        v = 0.0f;
#endif
    memcpy(&u, &v, sizeof(u));
    /* monotone map of IEEE bits to an ascending unsigned order */
    u = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    return ~u;
}

/* Stable LSD radix sort of n items on bits 32..63 (the key), 11+11+10 bits.
 * Input in ascending index order keeps equal keys in index order (they
 * cannot occur twice for one index anyway: items are unique).  Passes whose
 * digit is the same for every item are skipped.  Returns the buffer that
 * holds the result. */
static uint64_t *x5090_radix_sort(uint64_t *a, uint64_t *t, size_t n)
{
    static uint32_t hist[3][X5090_RADIX_SIZE];
    static const int shift[3] = { 32, 32 + X5090_RADIX_BITS,
                                  32 + 2 * X5090_RADIX_BITS };
    memset(hist, 0, sizeof(hist));
    for (size_t i = 0; i < n; i++) {
        uint64_t v = a[i];
        hist[0][(v >> shift[0]) & (X5090_RADIX_SIZE - 1)]++;
        hist[1][(v >> shift[1]) & (X5090_RADIX_SIZE - 1)]++;
        hist[2][(v >> shift[2]) & (X5090_RADIX_SIZE - 1)]++;
    }
#if X5090_SAMPLER_MUTANT == 8
    for (int p = 0; p < 2; p++) {
#else
    for (int p = 0; p < 3; p++) {
#endif
        uint32_t *h = hist[p];
        uint32_t sum = 0;
        int trivial = 0;
        for (uint32_t d = 0; d < X5090_RADIX_SIZE; d++) {
            uint32_t c = h[d];
            if (c == n)
                trivial = 1;
            h[d] = sum;
            sum += c;
        }
        if (trivial)
            continue;
        for (size_t i = 0; i < n; i++) {
            uint64_t v = a[i];
            t[h[(v >> shift[p]) & (X5090_RADIX_SIZE - 1)]++] = v;
        }
        uint64_t *s = a;
        a = t;
        t = s;
    }
    return a;
}

static int x5090_sample_token(float *logits, int n, const llm_params *p)
{
    if (p->temperature <= 0)
        return argmax(logits, n);
    /* n < 1 is outside the engine's use; keep its exact behaviour.  The
     * buffers are reserved before logits[] is touched, so an allocation
     * failure can still hand the untouched input to the stable code. */
    if (n < 1 || !x5090_reserve((size_t)n))
        return sample_token(logits, n, p);
    float T = p->temperature;
#if X5090_SAMPLER_MUTANT == 7
    float rT = 1.0f / T;
    for (int i = 0; i < n; i++)
        logits[i] *= rT;
#else
    for (int i = 0; i < n; i++)
        logits[i] /= T;
#endif
    int need_sort = (p->top_k > 0 && p->top_k < n) ||
                    (p->top_p > 0 && p->top_p < 1.0f);
    int use_topp = p->top_p > 0 && p->top_p < 1.0f;
    double *ev = x5090_expv;
    int m = n;
    if (!need_sort) {
        /* same as sample_token(): no order, index order sums */
        float mx = logits[argmax(logits, n)];
        double sum = 0;
        for (int i = 0; i < n; i++) {
            ev[i] = exp((double)(logits[i] - mx));
            sum += ev[i];
        }
        double r = rng_next() * sum, acc = 0;
        int pick = n - 1;
        for (int i = 0; i < n; i++) {
            acc += ev[i];
            if (acc >= r) {
                pick = i;
                break;
            }
        }
        return pick;
    }
    if (p->top_k > 0 && p->top_k < m)
        m = p->top_k;

    /* ---- order: first m entries, best first ---- */
    int *ord = x5090_order;
    uint64_t *it = x5090_items;
    int has_nan = 0;
    for (int i = 0; i < n; i++) {
        float v = logits[i];
        if (v != v) {
            has_nan = 1;
            break;
        }
        it[i] = ((uint64_t)x5090_key(v) << 32) | (uint32_t)i;
    }
#if X5090_SAMPLER_MUTANT == 2
    if (has_nan) {
        for (int i = 0; i < n; i++) {
            float v = logits[i];
            uint32_t u;
            memcpy(&u, &v, sizeof(u));
            it[i] = ((uint64_t)u << 32) | (uint32_t)i;
        }
        has_nan = 0;
    }
#endif
    if (has_nan) {
        /* the heap is not an order here: run the engine's own sort */
        for (int i = 0; i < n; i++)
            ord[i] = i;
        sort_logit_indices(ord, n, logits);
    } else {
        size_t c = (size_t)n;
        if (m < n) {
            /* partial selection: histogram of the top digit */
            static uint32_t h[X5090_RADIX_SIZE];
            const int sh = 64 - X5090_RADIX_BITS;
            memset(h, 0, sizeof(h));
            for (int i = 0; i < n; i++)
                h[it[i] >> sh]++;
            uint32_t cum = 0, b = 0;
            for (b = 0; b < X5090_RADIX_SIZE; b++) {
                cum += h[b];
                if (cum >= (uint32_t)m)
                    break;
            }
            /* keep buckets <= b, in index order */
            size_t k = 0;
            for (int i = 0; i < n; i++)
#if X5090_SAMPLER_MUTANT == 5
                if ((uint32_t)(it[i] >> sh) < b)
#else
                if ((uint32_t)(it[i] >> sh) <= b)
#endif
                    it[k++] = it[i];
            c = k;
        }
#if X5090_SAMPLER_MUTANT == 3
        for (size_t i = 0; i < c / 2; i++) {
            uint64_t t = it[i];
            it[i] = it[c - 1 - i];
            it[c - 1 - i] = t;
        }
#endif
        uint64_t *s = x5090_radix_sort(it, x5090_items_tmp, c);
#if X5090_SAMPLER_MUTANT == 5
        if (c < 1)
            c = 1;
        if (c < (size_t)m)
            m = (int)c;
#endif
        for (int i = 0; i < m; i++)
            ord[i] = (int)(uint32_t)s[i];
    }

    /* ---- top_p cut and the pick, sums in sorted order ---- */
    float mx = logits[ord[0]];
    int have = 0; /* entries of ev[] already computed */
    if (use_topp) {
        double sum = 0;
        for (int i = 0; i < m; i++) {
#if X5090_SAMPLER_MUTANT == 6
            ev[i] = (double)expf(logits[ord[i]] - mx);
#else
            ev[i] = exp((double)(logits[ord[i]] - mx));
#endif
            sum += ev[i];
        }
        have = m;
        double acc = 0;
        int keep = m;
        for (int i = 0; i < m; i++) {
            acc += ev[i] / sum;
            if (acc >= (double)p->top_p) {
                keep = i + 1;
                break;
            }
        }
        m = keep;
    }
    double sum = 0;
#if X5090_SAMPLER_MUTANT == 4
    for (int i = m - 1; i >= 0; i--) {
        if (i >= have)
            ev[i] = exp((double)(logits[ord[i]] - mx));
        sum += ev[i];
    }
#else
    for (int i = 0; i < m; i++) {
        if (i >= have)
            ev[i] = exp((double)(logits[ord[i]] - mx));
        sum += ev[i];
    }
#endif
    double r = rng_next() * sum, acc = 0;
    int pick = ord[m - 1];
    for (int i = 0; i < m; i++) {
        acc += ev[i];
        if (acc >= r) {
            pick = ord[i];
            break;
        }
    }
    return pick;
}
