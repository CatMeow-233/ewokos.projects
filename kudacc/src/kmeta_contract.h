/*
 * kmeta_contract.h - the checkable semantic contract of the kmeta sidecar.
 *
 * kmeta.h defines the *engineering* contract (struct layout); this header
 * enumerates the *semantic* contract: a finite rule set C01..C15 such that,
 * if a sidecar satisfies every rule and a backend honors the rules' backend
 * obligations, the frontend lowering preserves the CUDA source semantics of
 * every in-subset kernel (argument correspondence, thread-index space, memory
 * views, builtin values, shared budget, shuffle lanes).  The argument is
 * written out in docs/wiki/31-kudacc.md §31.10; each rule below carries the
 * observable it preserves.
 *
 * The rules are data (kmeta_contract_rules[]) so the same enumeration drives
 * the checker, the mutation test suite (tests/test_contract.c: every rule must
 * have a counterexample) and the documentation.  Enforcement is fail-closed at
 * BOTH ends of the sidecar process boundary:
 *   - producer: kudacc_glsl_sidecar() refuses to emit a non-conforming blob;
 *   - consumers: kudacc-nv / kudacc-qc / kudacc-v3d refuse to compile one.
 *
 * Freestanding like kmeta.h (stdint/stddef/string/stdio only) and valid as
 * both C99 and C++17, so the code generator and every backend include and
 * link it identically.
 */
#ifndef KUDACC_KMETA_CONTRACT_H
#define KUDACC_KMETA_CONTRACT_H

#include <stddef.h>
#include <stdint.h>
#include "kmeta.h"

/* One contract rule.  `spec` is the normative statement; `preserves` names
 * the source-semantics observable the rule protects (the proof partition in
 * §31.10).  ids are stable: tests and docs reference them. */
struct kmeta_contract_rule {
    const char *id;
    const char *title;
    const char *spec;
    const char *preserves;
};

extern const struct kmeta_contract_rule kmeta_contract_rules[];
extern const unsigned kmeta_contract_rule_count;

#define KMETA_CONTRACT_MAX_VIOLATIONS 64u

struct kmeta_violation {
    char rule[8];                    /* rule id, e.g. "C04"                  */
    char kernel[KMETA_NAME_MAX];     /* kernel name, or "" for blob-level    */
    char detail[192];
};

struct kmeta_contract_report {
    unsigned nviolations;            /* total found (may exceed the stored)  */
    unsigned nstored;
    struct kmeta_violation v[KMETA_CONTRACT_MAX_VIOLATIONS];
};

/* Run every rule over a sidecar blob.  Returns the violation count
 * (0 = conforming).  Safe on hostile/truncated input: all reads are bounded.
 * `rep` may be NULL. */
unsigned kmeta_contract_check(const uint8_t *sc, size_t n,
                              struct kmeta_contract_report *rep);

/* Format the first violation as "Cxx kernel: detail" for die()/err paths. */
void kmeta_contract_format(const struct kmeta_contract_report *rep,
                           char *buf, size_t bufsz);

#endif /* KUDACC_KMETA_CONTRACT_H */