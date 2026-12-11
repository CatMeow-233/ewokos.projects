/*
 * fnetc.c - command-line tool of the "formula" module (fnet.h):
 *
 *   fnetc check <model.fnet>
 *   fnetc emit  <model.fnet> -o <header.h> [--name NAME] [--fma]
 *   fnetc eval  <model.fnet> [--fma] <x0> <x1> ...
 *   fnetc gen   --inputs N --outputs K --tables M --gates D --support S
 *               [--gate-nnz Z] [--seed U] [-o <model.fnet>]
 *   fnetc bench <model.fnet> [--iters N] [--fma]
 *
 * Exit status: 0 success, 1 failure (also when writing to standard output
 * fails, e.g. a full disk), 2 usage error.  Messages in zh-TW.
 */
#define _POSIX_C_SOURCE 199309L
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "fnet.h"

static const char *usage_text =
    "用法：\n"
    "  fnetc check <模型.fnet>                      檢查模型並印出摘要\n"
    "  fnetc emit <模型.fnet> -o <標頭.h> [--name 名稱] [--fma]\n"
    "                                               產生一個自足的 C 標頭（預設名稱 fnet_model_eval）\n"
    "  fnetc eval <模型.fnet> [--fma] <x0> <x1> ...  印出 float 求值器與 double 參考的輸出\n"
    "  fnetc gen --inputs N --outputs K --tables M --gates D --support S\n"
    "            [--gate-nnz Z] [--seed U] [-o <模型.fnet>]\n"
    "                                               寫出一個決定性的隨機模型（預設寫到標準輸出；\n"
    "                                               Z 預設 min(N, 4)，U 預設 1）\n"
    "                                               整數選項只能是十進位數字（開頭的 0 不代表八進位；\n"
    "                                               --seed 另外可以寫成 0x 開頭的十六進位）\n"
    "  fnetc bench <模型.fnet> [--iters N] [--fma]   量 fnet_eval 每次求值的時間（只代表這台主機）\n"
    "  fnetc --help\n"
    "數字可以寫成十進位或十六進位浮點數（eval 另外接受 nan、inf、-inf）。\n"
    "--fma：用融合乘加（預設是分開的乘法與加法）。\n"
    "結束碼：0 成功、1 失敗、2 用法錯誤。\n";

static int usage(const char *why)
{
    if (why)
        fprintf(stderr, "fnetc：%s\n", why);
    fputs(usage_text, stderr);
    return 2;
}

/* Every numeric option is plain decimal digits: no blanks, no sign, and
 * a leading 0 is still decimal (strtol alone would skip blanks and take a
 * sign; base 0 would read "010" as octal). */
static int all_digits(const char *s, const char *digits)
{
    return *s && strspn(s, digits) == strlen(s);
}

static int get_int_arg(const char *s, int lo, int hi, int *out)
{
    char *end;
    long v;

    if (!all_digits(s, "0123456789"))
        return -1;
    errno = 0;
    v = strtol(s, &end, 10);
    if (*end || errno || v < lo || v > hi)
        return -1;
    *out = (int)v;
    return 0;
}

static fnet_model *load(const char *path)
{
    fnet_error err;
    fnet_model *m = fnet_load_file(path, &err);

    if (!m)
        fprintf(stderr, "fnetc：%s：%s\n", path, err.msg);
    return m;
}

static int cmd_check(int argc, char **argv)
{
    fnet_model *m;
    int t, dmin = FNET_MAX_DEPTH, dmax = 0, smax = 0;

    if (argc != 1)
        return usage("check 需要剛好一個模型檔");
    m = load(argv[0]);
    if (!m)
        return 1;
    for (t = 0; t < m->n_tables; t++) {
        const fnet_table *tb = &m->tables[t];

        dmin = tb->depth < dmin ? tb->depth : dmin;
        dmax = tb->depth > dmax ? tb->depth : dmax;
        smax = tb->n_support > smax ? tb->n_support : smax;
    }
    if (m->n_tables == 0)
        dmin = 0;
    printf("格式正確：inputs %d、outputs %d、tables %d、係數 %ld 個、depth %d 到 %d、support 最多 %d 個\n",
           m->n_in, m->n_out, m->n_tables, m->n_coefs, dmin, dmax, smax);
    fnet_model_free(m);
    return 0;
}

static int cmd_emit(int argc, char **argv)
{
    const char *in = NULL, *outp = NULL, *name = "fnet_model_eval";
    int mode = FNET_MODE_SEPARATE, i, rc = 1;
    fnet_model *m;
    fnet_error err;
    char *txt;
    size_t n;
    FILE *f;

    for (i = 0; i < argc; i++) {
        if (!strcmp(argv[i], "-o") && i + 1 < argc)
            outp = argv[++i];
        else if (!strcmp(argv[i], "--name") && i + 1 < argc)
            name = argv[++i];
        else if (!strcmp(argv[i], "--fma"))
            mode = FNET_MODE_FMA;
        else if (argv[i][0] == '-' || in)
            return usage("emit 的參數不對");
        else
            in = argv[i];
    }
    if (!in || !outp)
        return usage("emit 需要模型檔與 -o <標頭.h>");
    m = load(in);
    if (!m)
        return 1;
    if (fnet_emit_c(m, name, mode, &txt, &n, &err)) {
        fprintf(stderr, "fnetc：產生程式碼失敗：%s\n", err.msg);
        fnet_model_free(m);
        return 1;
    }
    f = fopen(outp, "wb");
    if (!f)
        fprintf(stderr, "fnetc：無法寫入 %s\n", outp);
    else if (fwrite(txt, 1, n, f) != n || fclose(f) != 0)
        fprintf(stderr, "fnetc：寫入 %s 失敗\n", outp);
    else {
        printf("已寫出 %s：函式 %s（%s）\n", outp, name,
               mode == FNET_MODE_FMA ? "融合乘加" : "分開乘加");
        rc = 0;
    }
    free(txt);
    fnet_model_free(m);
    return rc;
}

static int parse_x(const char *s, float *v)
{
    if (!strcmp(s, "nan")) {
        *v = NAN;
        return 0;
    }
    if (!strcmp(s, "inf") || !strcmp(s, "+inf")) {
        *v = INFINITY;
        return 0;
    }
    if (!strcmp(s, "-inf")) {
        *v = -INFINITY;
        return 0;
    }
    return fnet_parse_float(s, v);
}

static int cmd_eval(int argc, char **argv)
{
    const char *in = NULL;
    int mode = FNET_MODE_SEPARATE, i, nx = 0, o, rc = 0;
    fnet_model *m;
    float *x, *y;
    double *xd, *yd;
    char h[40];

    if (argc < 1)
        return usage("eval 需要模型檔與輸入值");
    in = argv[0];
    x = (float *)malloc((size_t)(argc + 1) * sizeof(float));
    if (!x)
        return 1;
    for (i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--fma"))
            mode = FNET_MODE_FMA;
        else if (parse_x(argv[i], &x[nx++])) {
            free(x);
            fprintf(stderr, "fnetc：輸入值「%s」不是數字\n", argv[i]);
            return 2;
        }
    }
    m = load(in);
    if (!m) {
        free(x);
        return 1;
    }
    if (nx != m->n_in) {
        fprintf(stderr, "fnetc：模型有 %d 個輸入，卻給了 %d 個值\n", m->n_in, nx);
        free(x);
        fnet_model_free(m);
        return 2;
    }
    y = (float *)malloc((size_t)m->n_out * sizeof(float));
    xd = (double *)malloc((size_t)m->n_in * sizeof(double));
    yd = (double *)malloc((size_t)m->n_out * sizeof(double));
    if (!y || !xd || !yd) {
        fprintf(stderr, "fnetc：記憶體不足\n");
        rc = 1;
    } else {
        for (i = 0; i < m->n_in; i++)
            xd[i] = x[i];
        fnet_eval(m, x, y, mode);
        fnet_eval_ref(m, xd, yd);
        printf("# 模式：%s；每行：輸出編號、float 求值器（十進位與十六進位）、double 參考\n",
               mode == FNET_MODE_FMA ? "融合乘加" : "分開乘加");
        for (o = 0; o < m->n_out; o++) {
            fnet_format_hex(y[o], h);
            printf("y[%d] = %.9g (%s)  ref = %.17g\n", o, (double)y[o], h, yd[o]);
        }
    }
    free(x);
    free(y);
    free(xd);
    free(yd);
    fnet_model_free(m);
    return rc;
}

static int cmd_gen(int argc, char **argv)
{
    fnet_shape sh;
    fnet_error err;
    fnet_model *m;
    const char *outp = NULL;
    unsigned long long seed = 1;
    int i, have = 0, nnz = -1, rc = 0;

    memset(&sh, 0, sizeof sh);
    for (i = 0; i < argc; i++) {
        const char *a = argv[i];
        int *dst = NULL, lo = 0, hi = INT_MAX, bit = 0;

        if (i + 1 >= argc)
            return usage("gen 的參數少了值");
        if (!strcmp(a, "--inputs")) {
            dst = &sh.n_in; lo = 1; hi = FNET_MAX_INPUTS; bit = 1;
        } else if (!strcmp(a, "--outputs")) {
            dst = &sh.n_out; lo = 1; hi = FNET_MAX_OUTPUTS; bit = 2;
        } else if (!strcmp(a, "--tables")) {
            dst = &sh.n_tables; hi = FNET_MAX_TABLES; bit = 4;
        } else if (!strcmp(a, "--gates")) {
            dst = &sh.depth; hi = FNET_MAX_DEPTH; bit = 8;
        } else if (!strcmp(a, "--support")) {
            dst = &sh.support; hi = FNET_MAX_INPUTS; bit = 16;
        } else if (!strcmp(a, "--gate-nnz")) {
            dst = &nnz; hi = FNET_MAX_INPUTS;
        } else if (!strcmp(a, "-o")) {
            outp = argv[++i];
            continue;
        } else if (!strcmp(a, "--seed")) {
            const char *s = argv[++i];
            char *end;
            int base = 10;

            /* decimal digits, or 0x / 0X and hexadecimal digits */
            if ((s[0] == '0' && (s[1] == 'x' || s[1] == 'X'))) {
                s += 2;
                base = 16;
            }
            if (!all_digits(s, base == 16 ? "0123456789abcdefABCDEF" : "0123456789"))
                return usage("--seed 要是非負整數（十進位，或 0x 開頭的十六進位）");
            errno = 0;
            seed = strtoull(s, &end, base);
            if (*end || errno)
                return usage("--seed 要是非負整數（十進位，或 0x 開頭的十六進位）");
            continue;
        } else
            return usage("gen 不認得這個參數");
        if (get_int_arg(argv[++i], lo, hi, dst))
            return usage("gen 的數值超出範圍");
        have |= bit;
    }
    if (have != 31)
        return usage("gen 需要 --inputs --outputs --tables --gates --support");
    sh.gate_nnz = nnz >= 0 ? nnz : (sh.n_in < 4 ? sh.n_in : 4);
    if (sh.support > sh.n_in || sh.gate_nnz > sh.n_in)
        return usage("--support 與 --gate-nnz 不能大於 --inputs");
    m = fnet_model_random(&sh, seed, &err);
    if (!m) {
        fprintf(stderr, "fnetc：%s\n", err.msg);
        return 1;
    }
    if (outp) {
        if (fnet_save_file(m, outp, &err)) {
            fprintf(stderr, "fnetc：%s\n", err.msg);
            rc = 1;
        }
    } else {
        char *txt;
        size_t n;

        if (fnet_write_mem(m, &txt, &n, &err)) {
            fprintf(stderr, "fnetc：%s\n", err.msg);
            rc = 1;
        } else {
            if (fwrite(txt, 1, n, stdout) != n)
                rc = 1;
            free(txt);
        }
    }
    fnet_model_free(m);
    return rc;
}

static double now_ns(void)
{
    struct timespec ts;

    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}

static int cmd_bench(int argc, char **argv)
{
    const char *in = NULL;
    int mode = FNET_MODE_SEPARATE, iters = 1000000, i, it, o;
    enum { NV = 256 };
    fnet_model *m;
    float *xs, *y;
    double t0, t1, sink = 0;
    unsigned long long st = 12345;

    for (i = 0; i < argc; i++) {
        if (!strcmp(argv[i], "--fma"))
            mode = FNET_MODE_FMA;
        else if (!strcmp(argv[i], "--iters") && i + 1 < argc) {
            if (get_int_arg(argv[++i], 1, INT_MAX, &iters))
                return usage("--iters 要是正整數");
        } else if (argv[i][0] == '-' || in)
            return usage("bench 的參數不對");
        else
            in = argv[i];
    }
    if (!in)
        return usage("bench 需要模型檔");
    m = load(in);
    if (!m)
        return 1;
    xs = (float *)malloc((size_t)NV * m->n_in * sizeof(float));
    y = (float *)malloc((size_t)m->n_out * sizeof(float));
    if (!xs || !y) {
        free(xs);
        free(y);
        fnet_model_free(m);
        fprintf(stderr, "fnetc：記憶體不足\n");
        return 1;
    }
    for (i = 0; i < NV * m->n_in; i++) {
        st = st * 6364136223846793005ULL + 1442695040888963407ULL;
        xs[i] = (float)((long)(st >> 40) - 8388608L) * (1.0f / 8388608.0f);
    }
    for (it = 0; it < 1000 && it < iters; it++)
        fnet_eval(m, xs + (size_t)(it % NV) * m->n_in, y, mode);
    t0 = now_ns();
    for (it = 0; it < iters; it++) {
        fnet_eval(m, xs + (size_t)(it % NV) * m->n_in, y, mode);
        sink += y[0];
    }
    t1 = now_ns();
    for (o = 0; o < m->n_out; o++)
        sink += y[o];
    printf("fnet_eval（%s）：inputs %d、outputs %d、tables %d：每次 %.1f ns（%d 次）\n",
           mode == FNET_MODE_FMA ? "融合乘加" : "分開乘加", m->n_in, m->n_out, m->n_tables,
           (t1 - t0) / iters, iters);
    printf("注意：這只量這台主機上的這一次執行，不代表其他機器（校驗值 %g）\n", sink);
    free(xs);
    free(y);
    fnet_model_free(m);
    return 0;
}

static int run_cmd(int argc, char **argv)
{
    if (argc < 2)
        return usage(NULL);
    if (!strcmp(argv[1], "--help") || !strcmp(argv[1], "-h")) {
        fputs(usage_text, stdout);
        return 0;
    }
    if (!strcmp(argv[1], "check"))
        return cmd_check(argc - 2, argv + 2);
    if (!strcmp(argv[1], "emit"))
        return cmd_emit(argc - 2, argv + 2);
    if (!strcmp(argv[1], "eval"))
        return cmd_eval(argc - 2, argv + 2);
    if (!strcmp(argv[1], "gen"))
        return cmd_gen(argc - 2, argv + 2);
    if (!strcmp(argv[1], "bench"))
        return cmd_bench(argc - 2, argv + 2);
    return usage("不認得的子命令");
}

int main(int argc, char **argv)
{
    int rc = run_cmd(argc, argv);

    /* Standard output is buffered: a write error (full disk, closed
     * descriptor) shows up only here.  It is a failure, not a success. */
    if (fflush(stdout) != 0 || ferror(stdout)) {
        fprintf(stderr, "fnetc：寫入標準輸出失敗\n");
        if (rc == 0)
            rc = 1;
    }
    return rc;
}
