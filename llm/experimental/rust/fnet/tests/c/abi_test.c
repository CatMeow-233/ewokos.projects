/*
 * abi_test.c - checks the C interface (include/fnetrs.h) against the C
 * module (llm/experimental/formula): bit identity of fnetrs_eval and
 * fnetrs_eval_batch with fnet_eval on every available path, both modes,
 * random models with special inputs; loader messages and lines equal to
 * fnet_load_mem's; NULL handling.  Built and run by tests/run.sh.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "fnet.h"
#include "fnetrs.h"

static int n_fail, n_ok;

static void check(int ok, const char *what)
{
    if (ok) {
        n_ok++;
    } else {
        n_fail++;
        if (n_fail <= 20)
            fprintf(stderr, "不一致：%s\n", what);
    }
}

static uint64_t rs = 0x1234567;

static uint64_t rnd(void)
{
    uint64_t z = (rs += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static float input(void)
{
    static const float sp[] = {0.0f, -0.0f, 1.0f, -1.0f, 1e-40f, -1e-45f, 3e38f, 0.5f};
    uint64_t r = rnd();
    if (r % 8 == 0)
        return NAN;
    if (r % 8 == 1)
        return (r >> 8) % 2 ? INFINITY : -INFINITY;
    if (r % 8 == 2)
        return sp[(r >> 8) % 8];
    return (float)((int64_t)(r >> 40) - 8388608) / 4194304.0f;
}

static int same(float a, float b)
{
    uint32_t x, y;
    memcpy(&x, &a, 4);
    memcpy(&y, &b, 4);
    return x == y || (a != a && b != b);
}

static const char *paths[] = {"scalar", "avx2", "avx512", "neon"};

static void t_eval(void)
{
    static const int shapes[][6] = {
        /* n, K, M, D, S, gate nnz */
        {16, 1, 8, 4, 4, 4}, {16, 9, 8, 4, 4, 4}, {64, 3, 16, 6, 8, 4}, {1, 1, 1, 0, 1, 0},
        {3, 2, 5, 2, 0, 3}, {33, 17, 3, 5, 7, 9}, {100, 5, 2, 9, 2, 100}, {8, 64, 2, 3, 8, 8},
        {5, 4, 0, 0, 0, 0}, {40, 1, 300, 4, 2, 2},
    };
    size_t si;

    for (si = 0; si < sizeof shapes / sizeof shapes[0]; si++) {
        fnet_shape sh;
        fnet_error err;
        fnet_model *cm;
        fnetrs_model *rm;
        char *txt;
        size_t len, count = 1 + si * 7 % 41, s, i;
        float *x, *yc, *yr, *yb;
        int mode, p;

        sh.n_in = shapes[si][0];
        sh.n_out = shapes[si][1];
        sh.n_tables = shapes[si][2];
        sh.depth = shapes[si][3];
        sh.support = shapes[si][4];
        sh.gate_nnz = shapes[si][5];
        cm = fnet_model_random(&sh, 1000 + si, &err);
        if (!cm || fnet_write_mem(cm, &txt, &len, &err)) {
            fprintf(stderr, "無法產生模型：%s\n", err.msg);
            exit(1);
        }
        rm = fnetrs_load_mem(txt, len);
        check(rm != NULL, "fnetrs_load_mem 拒絕了 fnet_write_mem 的輸出");
        free(txt);
        if (!rm) {
            fnet_model_free(cm);
            continue;
        }
        check(fnetrs_n_in(rm) == (size_t)sh.n_in && fnetrs_n_out(rm) == (size_t)sh.n_out, "n_in／n_out");
        x = malloc(count * sh.n_in * sizeof *x);
        yc = malloc(count * sh.n_out * sizeof *yc);
        yr = malloc(sh.n_out * sizeof *yr);
        yb = malloc(count * sh.n_out * sizeof *yb);
        for (i = 0; i < count * sh.n_in; i++)
            x[i] = input();
        for (mode = 0; mode <= 1; mode++) {
            for (s = 0; s < count; s++)
                fnet_eval(cm, x + s * sh.n_in, yc + s * sh.n_out, mode);
            for (p = 0; p < 4; p++) {
                int threads;

                if (fnetrs_set_path(rm, paths[p]) != 0)
                    continue;
                check(strcmp(fnetrs_path(rm), paths[p]) == 0, "fnetrs_path");
                for (s = 0; s < count; s++) {
                    check(fnetrs_eval(rm, x + s * sh.n_in, yr, mode) == 0, "fnetrs_eval 失敗");
                    for (i = 0; i < (size_t)sh.n_out; i++)
                        check(same(yr[i], yc[s * sh.n_out + i]), "fnetrs_eval 與 fnet_eval 的位元");
                }
                for (threads = 0; threads <= 2; threads++) {
                    memset(yb, 0xff, count * sh.n_out * sizeof *yb);
                    check(fnetrs_eval_batch(rm, x, yb, count, mode, threads) == 0, "fnetrs_eval_batch 失敗");
                    for (i = 0; i < count * sh.n_out; i++)
                        check(same(yb[i], yc[i]), "fnetrs_eval_batch 與 fnet_eval 的位元");
                }
            }
        }
        free(x);
        free(yc);
        free(yr);
        free(yb);
        fnetrs_free(rm);
        fnet_model_free(cm);
    }
}

static void t_errors(void)
{
    static const char *bad[] = {
        "",
        "fnet 2\n",
        "fnet 1\ninputs 0\n",
        "fnet 1\ninputs 2\noutputs 1\ntables 1\ntable 0 depth 1 support 0\ngate 0 0x1p0 1 3 1\n",
        "fnet 1\ninputs 2\noutputs 1\ntables 0\nend\nx\n",
        "# only\n#comments\n",
        "fnet 1\ninputs 2\noutputs 1\ntables 1\ntable 0 depth 0 support 1\nsupport 1\nrow 0 1 1e39\nend\n",
    };
    size_t i;

    for (i = 0; i < sizeof bad / sizeof bad[0]; i++) {
        fnet_error err;
        fnet_model *cm = fnet_load_mem(bad[i], strlen(bad[i]), &err);
        fnetrs_model *rm = fnetrs_load_mem(bad[i], strlen(bad[i]));

        check(cm == NULL && rm == NULL, "壞檔案被接受");
        check(strcmp(err.msg, fnetrs_last_error()) == 0, "錯誤訊息不同");
        check(err.line == fnetrs_last_error_line(), "錯誤行號不同");
        fnet_model_free(cm);
        fnetrs_free(rm);
    }
}

static void t_null(void)
{
    float v[4] = {0}, w[1] = {0};
    const char *ok = "fnet 1\ninputs 1\noutputs 1\ntables 0\nend\n";
    fnetrs_model *m = fnetrs_load_mem(ok, strlen(ok));

    check(fnetrs_load_mem(NULL, 5) == NULL, "NULL 緩衝區");
    check(fnetrs_load_mem(NULL, 0) == NULL, "NULL 空緩衝區（空檔案）");
    fnetrs_free(NULL);
    check(fnetrs_n_in(NULL) == 0 && fnetrs_n_out(NULL) == 0, "NULL 模型的大小");
    check(strcmp(fnetrs_path(NULL), "") == 0, "NULL 模型的路徑");
    check(fnetrs_set_path(NULL, "scalar") == -1 && fnetrs_set_path(m, NULL) == -1, "NULL set_path");
    check(fnetrs_set_path(m, "nope") == -1, "不認得的路徑");
    check(fnetrs_eval(NULL, v, v + 1, 0) == -1 && fnetrs_eval(m, NULL, v, 0) == -1 &&
              fnetrs_eval(m, v, NULL, 0) == -1, "NULL eval");
    check(fnetrs_eval_batch(m, NULL, v, 1, 0, 1) == -1 && fnetrs_eval_batch(NULL, v, v, 1, 0, 1) == -1,
          "NULL eval_batch");
    check(fnetrs_eval_batch(m, v, v, 1, 0, 1) == -1, "重疊的 eval_batch");
    check(fnetrs_eval_batch(m, NULL, NULL, 0, 0, 1) == 0, "count 0");
    check(fnetrs_eval_batch(m, v, w, 1, 0, -7) == -1 &&
              strcmp(fnetrs_last_error(), "執行緒數不能是負數") == 0,
          "負的執行緒數");
    check(fnetrs_eval_batch(m, v, v + 1, (size_t)-1 / 2, 0, 1) == -1, "溢位的 count");
    v[0] = 1.0f;
    check(fnetrs_eval(m, v, v, 1) == 0 && v[0] == 0.0f, "重疊的 eval（M = 0 時 y = +0）");
    fnetrs_free(m);
}

int main(void)
{
    t_eval();
    t_errors();
    t_null();
    printf("C 介面測試：%d 項通過、%d 項不一致\n", n_ok, n_fail);
    return n_fail ? 1 : 0;
}
