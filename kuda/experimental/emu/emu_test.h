/*
 * emu_test.h - small helpers shared by the emulator tests
 * (kuda/experimental/ops/tests/test_*.cpp): pass/fail counting in the format
 * llm/experimental/tests/run.sh reads, error-kind expectations for emulator
 * launches, and a deterministic random generator.
 *
 *   EMU_CHECK(cond, fmt, ...)        one check; a failure prints "FAIL  ..."
 *   emu_expect_ok(r, what)           the launch ran without an emulator error
 *   emu_expect_err(r, kind, what)    the launch stopped with that error kind
 *   emu_expect_err2(r, k1, k2, what) ... with one of two kinds
 *   emu_skip(fmt, ...)               a sub-check this host cannot run
 *                                    (printed as "略過 ...", run.sh lists it)
 *   emu_summary(name)                prints "<name>: N passed, M failed" and
 *                                    returns the exit status
 *
 * It includes simt_emu.h (define KUDA_EMU_STABLE before it when the test
 * emulates a stable kernel).  Messages are Traditional Chinese.
 */
#ifndef KUDA_EMU_TEST_H
#define KUDA_EMU_TEST_H

#include "simt_emu.h"

#include <stdio.h>
#include <stdarg.h>
#include <string.h>
#include <stdint.h>

static int g_emu_pass = 0, g_emu_fail = 0, g_emu_verbose = 0;

[[gnu::format(printf, 2, 3)]] static inline int emu_check(int ok, const char *fmt, ...)
{
    char buf[2048];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    if (ok) {
        g_emu_pass++;
        if (g_emu_verbose)
            printf("通過  %s\n", buf);
    } else {
        g_emu_fail++;
        printf("FAIL  %s\n", buf);
    }
    fflush(stdout);
    return ok;
}
#define EMU_CHECK(cond, ...) emu_check((cond) ? 1 : 0, __VA_ARGS__)

[[gnu::format(printf, 1, 2)]] static inline void emu_skip(const char *fmt, ...)
{
    char buf[1024];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    printf("略過 %s\n", buf);
}

static inline int emu_expect_ok(const emu::Result &r, const char *what)
{
    return emu_check(r.ok, "%s：模擬器沒有回報錯誤%s%s", what, r.ok ? "" : "；卻回報 ", r.msg.c_str());
}
static inline int emu_expect_err(const emu::Result &r, int kind, const char *what)
{
    int ok = !r.ok && r.err == kind;
    return emu_check(ok, "%s：模擬器回報「%s」（實際：%s）", what, emu::err_name(kind),
                     r.ok ? "沒有錯誤" : r.msg.c_str());
}
/* either kind: a race shows as an uninitialised read when the reader
 * happens to run before the writer */
static inline int emu_expect_err2(const emu::Result &r, int k1, int k2, const char *what)
{
    int ok = !r.ok && (r.err == k1 || r.err == k2);
    return emu_check(ok, "%s：模擬器回報「%s」或「%s」（實際：%s）", what, emu::err_name(k1), emu::err_name(k2),
                     r.ok ? "沒有錯誤" : r.msg.c_str());
}

struct EmuRng {
    uint64_t s;
    explicit EmuRng(uint64_t seed) : s(seed * 0x9e3779b97f4a7c15ull + 1) {}
    uint64_t u64()
    {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return s;
    }
    uint32_t u32() { return (uint32_t)(u64() >> 32); }
    /* uniform in [0, 1) with 24 random bits */
    float unit() { return (float)(u32() >> 8) * (1.0f / 16777216.0f); }
    /* roughly normal (sum of 4 uniforms, centred) */
    float normal()
    {
        return (unit() + unit() + unit() + unit() - 2.0f) * 1.7320508f;
    }
};

static inline int emu_summary(const char *name)
{
    printf("%s: %d passed, %d failed\n", name, g_emu_pass, g_emu_fail);
    return g_emu_fail ? 1 : 0;
}

#endif /* KUDA_EMU_TEST_H */
