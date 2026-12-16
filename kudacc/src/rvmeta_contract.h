/*
 * rvmeta_contract.h - the rvmeta semantic contract: an enumerable rule set
 * (R01..R12) plus a machine checker, mirroring kmeta_contract.h for the RV
 * path.  Each rule preserves one observable of the source kernel under the
 * block-function ABI (rvk_image.h); the checker is enforced fail-closed at
 * BOTH ends of the sidecar (producer kudacc_rv_sidecar, consumer kudacc-rv),
 * so the four kudacc targets share one contract discipline.  See wiki §31.10.
 *
 * SPDX-License-Identifier: MIT
 */
#ifndef KUDACC_RVMETA_CONTRACT_H
#define KUDACC_RVMETA_CONTRACT_H

#include <stddef.h>
#include <stdint.h>
#include "codegen/rv_c.h"

struct rvmeta_contract_rule {
    const char *id;         /* "R01" .. */
    const char *title;      /* short human name */
    const char *spec;       /* normative statement (what must hold) */
    const char *preserves;  /* which source observable the rule protects */
};

extern const struct rvmeta_contract_rule rvmeta_contract_rules[];
extern const unsigned rvmeta_contract_rule_count;

#define RVMETA_CONTRACT_MAX_VIOLATIONS 64u

struct rvmeta_violation {
    char rule[8];
    char kernel[RVK_NAME_MAX];
    char detail[192];
};

struct rvmeta_contract_report {
    unsigned nviolations;   /* total found (may exceed nstored) */
    unsigned nstored;
    struct rvmeta_violation v[RVMETA_CONTRACT_MAX_VIOLATIONS];
};

/* Check a whole .rvmeta sidecar byte buffer.  Returns 0 when conforming.
 * Bounded reads only: safe on truncated/hostile input.  rep may be NULL. */
unsigned rvmeta_contract_check(const uint8_t *sc, size_t n,
                               struct rvmeta_contract_report *rep);

/* Format the first violation (or "conforming") into buf. */
void rvmeta_contract_format(const struct rvmeta_contract_report *rep,
                            char *buf, size_t bufsz);

#endif /* KUDACC_RVMETA_CONTRACT_H */