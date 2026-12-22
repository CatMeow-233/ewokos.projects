#!/usr/bin/env python3
"""
check_rv_passes.py - CI Pass-Hit & ABI-Contract Assertion Suite for kudacc RV64.

Prevents silent performance regressions where a kernel accidentally falls back
to scalar M0_LOOP / M1_SM while still passing numerical tests, and guards
soundness/ABI contracts:
  1. Positive pass-hit assertions on ops_all.cu and test_rv_custom.cu
     (--target spacemit.k3 --trace-passes):
       - Built-in & custom quantized / INT8 / __dp4a / bsum4 kernels MUST hit IME2
       - FP32 warp-per-row GEMV kernels MUST hit warp_row_dot
       - Argmax / argmin kernels MUST hit block_argmax_red
       - Col-first / guarded GEMM MUST hit M0_ROWCHUNK
  2. Negative soundness assertions:
       - Mutated / aliased / i64-shift / warp-unit-loop / non-const-W kernels MUST NOT hit IME2
       - Non-const weight pointer MUST report "non-const weight pointer" rejection
  3. Target isolation & ABI contract assertions:
       - --target riscv64 MUST emit 0 IME2 / spacemit symbols
       - --target spacemit.k3 MUST use v5 _rt->hw_caps (0 occurrences of 0x80000000)
       - inline_body IME2 extractors MUST compute real _tspans (0 hardcoded _tspans[i] = 0u)
"""
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KUDACC = ROOT / "bin" / "kudacc"
OPS_ALL = ROOT.parent / "kuda" / "scripts" / "ops_all.cu"
CUSTOM_CU = ROOT / "tests" / "test_rv_custom.cu"


def run_trace(cu_path: Path, target: str, extra_args=None, keep_c=False):
    extra_args = extra_args or []
    with tempfile.TemporaryDirectory(prefix="kudacc_pass_chk_") as td:
        out_path = Path(td) / "out.kfatbin"
        cmd = [str(KUDACC), "--target", target, "--trace-passes"] + extra_args
        if keep_c:
            cmd.append("-keep")
        cmd += ["-o", str(out_path), str(cu_path)]
        proc = subprocess.run(cmd, cwd=td, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if proc.returncode != 0:
            print(f"FAIL: {' '.join(cmd)}\n{proc.stderr}", file=sys.stderr)
            sys.exit(1)
        traces = {}
        for line in proc.stderr.splitlines():
            m = re.match(r"^\[rv_c\]\s+([A-Za-z0-9_]+):\s+(.*)$", line)
            if m:
                traces[m.group(1)] = m.group(2)
        c_src = ""
        if keep_c:
            c_file = Path(td) / "kudacc_rv_kernels.c"
            if c_file.exists():
                c_src = c_file.read_text()
        return traces, c_src


def check_expect(traces, name, substr, desc):
    if name not in traces:
        raise AssertionError(f"missing trace entry for kernel '{name}' ({desc})")
    if substr not in traces[name]:
        raise AssertionError(
            f"kernel '{name}' ({desc}) expected '{substr}', got: {traces[name]}"
        )


def check_forbid(traces, name, substr, desc):
    if name not in traces:
        raise AssertionError(f"missing trace entry for kernel '{name}' ({desc})")
    if substr in traces[name]:
        raise AssertionError(
            f"kernel '{name}' ({desc}) MUST NOT contain '{substr}', got: {traces[name]}"
        )


def main():
    errors = []

    def run_check(fn, *args):
        try:
            fn(*args)
        except AssertionError as e:
            errors.append(str(e))

    # 1. ops_all.cu under spacemit.k3
    ops_k3, ops_c = run_trace(OPS_ALL, "spacemit.k3", keep_c=True)
    for k, exp in [
        ("vec_add",   "matched SPMD"),
        ("q4_0_gemv", "target=spacemit.k3/IME2"),
        ("q8_0_gemv", "target=spacemit.k3/IME2"),
        ("q4k_gemv",  "target=spacemit.k3/IME2"),
        ("q5k_gemv",  "target=spacemit.k3/IME2"),
        ("q6k_gemv",  "target=spacemit.k3/IME2"),
        ("gemv",      "matched warp_row_dot"),
        ("argmax_f32","matched block_argmax_red"),
        ("rmsnorm",   "matched SPMD"),
        ("layernorm", "matched SPMD"),
        ("softmax",   "matched SPMD"),
        ("attention_decode",     "matched SPMD"),
        ("attention_decode_gqa", "matched SPMD"),
        ("attention_decode_gqa3","matched SPMD"),
    ]:
        run_check(check_expect, ops_k3, k, exp, "ops_all spacemit.k3")

    if len(ops_k3) != 58:
        errors.append(f"expected 58 traced kernels in ops_all.cu, got {len(ops_k3)}")
    cust_k3, cust_c = run_trace(CUSTOM_CU, "spacemit.k3", keep_c=True)
    must_ime2 = [
        ("custom_strided_qdot",           "qdot=I8, loop=BLOCK, target=spacemit.k3/IME2"),
        ("custom_inline_i4_gemv",         "qdot=I4, loop=BLOCK, target=spacemit.k3/IME2"),
        ("custom_inline_i5_gemv",         "qdot=I8, loop=BLOCK, target=spacemit.k3/IME2"),
        ("custom_affine_awq_u4_gemv",     "qdot=I4, loop=BLOCK, target=spacemit.k3/IME2"),
        ("custom_bor_range_qgemv",        "qdot=I8, loop=BLOCK, target=spacemit.k3/IME2"),
        ("custom_inline_i4_scaled_gemv",  "qdot=I4, loop=BLOCK, target=spacemit.k3/IME2"),
        ("custom_q4_one_thr_row_bsum_fma","map=ONE_THR_ROW, qdot=I4, loop=BLOCK, target=spacemit.k3/IME2"),
        ("custom_q4_warp_per_row",        "map=ONE_WARP_ROW, qdot=I4, loop=BLOCK, target=spacemit.k3/IME2"),
        ("custom_q8_warp_stride_epilogue","map=GRID_STRIDE, qdot=I8, loop=BLOCK, target=spacemit.k3/IME2"),
        ("custom_dp4a_q8_gemv",           "qdot=DP4A_I8, loop=BLOCK, target=spacemit.k3/IME2"),
        ("custom_i8_scalar_block_gemv",   "qdot=DP4A_I8, loop=BLOCK, target=spacemit.k3/IME2"),
        ("custom_dp4a_unrolled_gemv",     "qdot=DP4A_I8, loop=UNROLLED, target=spacemit.k3/IME2"),
        ("custom_i8_flat_loop_gemv",      "qdot=DP4A_I8, loop=FLAT, target=spacemit.k3/IME2"),
        ("custom_dp4a_flat_warp_gemv",    "map=ONE_WARP_ROW, qdot=DP4A_I8, loop=FLAT, target=spacemit.k3/IME2"),
        ("custom_p0_2_mixed_bsum_acc",    "qdot=I8, loop=BLOCK, target=spacemit.k3/IME2"),
        ("custom_p0_4_unrolled_reuse_w",  "qdot=DP4A_I8, loop=UNROLLED, target=spacemit.k3/IME2"),
        ("custom_p0_5_dp4a_local_sx",     "qdot=DP4A_I8, loop=BLOCK, target=spacemit.k3/IME2"),
        ("custom_p0_6a_n0_postguard",     "qdot=I8, loop=BLOCK, target=spacemit.k3/IME2"),
        ("custom_p1_2_i32_exact_gt24",    "qdot=DP4A_I8, loop=FLAT, target=spacemit.k3/IME2"),
        ("custom_p1_3_multi_bsum4",       "qdot=I8, loop=BLOCK, target=spacemit.k3/IME2"),
    ]
    for k, exp in must_ime2:
        run_check(check_expect, cust_k3, k, exp, "custom IME2 hit")

    must_other = [
        ("custom_argmin_offset",       "matched block_argmax_red (argmin"),
        ("custom_direct_argmax_1stmt", "matched block_argmax_red (argmax"),
        ("custom_argmax_slice_base",   "matched block_argmax_red (argmax"),
        ("custom_argmax_rhs_expr",     "matched block_argmax_red (argmax"),
        ("custom_argmax_empty_sv",     "matched block_argmax_red (argmax"),
        ("custom_warp_dot_bias",       "matched warp_row_dot"),
        ("custom_direct_warp_dot",     "matched warp_row_dot"),
        ("custom_warp_dot_post_scale", "matched warp_row_dot"),
        ("custom_col_first_gemm",      "matched M0_ROWCHUNK"),
        ("custom_guarded_gemm",        "matched M0_ROWCHUNK"),
        ("custom_nonconst_w_nocache",  "non-const weight pointer"),
        ("custom_nonconst_w_nocache",  "target=spacemit.k3/RVV"),
    ]
    for k, exp in must_other:
        run_check(check_expect, cust_k3, k, exp, "custom pass hit")

    must_not_ime2 = [
        "custom_p0_1_warp_unit_loop",
        "custom_p0_3_i64_shift_range",
        "custom_p0_6b_mut_shared",
        "custom_nonconst_w_nocache",
    ]
    for k in must_not_ime2:
        run_check(check_forbid, cust_k3, k, "/IME2", "soundness guard")

    for k in ["custom_gemm_inplace_b", "custom_gemm_alias_local_ptr"]:
        run_check(check_forbid, cust_k3, k, "M0_ROWCHUNK", "alias soundness guard")
    for k in ["custom_warp_dot_alias_local_ptr", "custom_warp_dot_post_mut_pre_u"]:
        run_check(check_forbid, cust_k3, k, "warp_row_dot", "alias/mut soundness guard")

    # 3. ABI contract assertions on generated C
    if "0x80000000" in ops_c or "0x80000000" in cust_c:
        errors.append("ABI violation: legacy vlenb & 0x80000000 bit hack found in generated C")
    if "hw_caps" not in ops_c or "hw_caps" not in cust_c:
        errors.append("ABI violation: expected v5 _rt->hw_caps checks in generated C")
    hardcoded_zero_span = re.findall(r"_tkeys\[\d+\] = \(const void \*\)s\d+; _tspans\[\d+\] = 0u;", cust_c)
    if hardcoded_zero_span:
        errors.append(f"Tile cache safety violation: {len(hardcoded_zero_span)} inline_body keys still emit _tspans=0u")

    # 4. Pure portable --target riscv64 MUST emit zero vendor symbols
    cust_gen, gen_c = run_trace(CUSTOM_CU, "riscv64", keep_c=True)
    for k, v in cust_gen.items():
        if "/IME2" in v:
            errors.append(f"--target riscv64 kernel '{k}' leaked IME2: {v}")
    if "spacemit" in gen_c.lower() or "ime2" in gen_c.lower():
        errors.append("--target riscv64 generated C leaked spacemit/ime2 vendor identifier")

    if errors:
        print(f"PASS-HIT CI ASSERTIONS FAILED ({len(errors)}):", file=sys.stderr)
        for e in errors:
            print(f"  FAIL: {e}", file=sys.stderr)
        sys.exit(1)

    print(
        f"  ok: pass-hit CI assertions passed "
        f"(ops_all={len(ops_k3)} kernels, custom={len(cust_k3)} kernels, "
        f"{len(must_ime2)} IME2 hits, {len(must_not_ime2)} soundness guards, "
        f"0 vlenb-hack, 0 inline tspan=0, 0 riscv64 vendor leaks)"
    )


if __name__ == "__main__":
    main()
