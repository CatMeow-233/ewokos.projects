#!/bin/sh
# api_lock.sh - 穩定 API 的鎖定檢查：kuda.h、llm.h、gguf.h、tok.h 只能「新增」，不能改動或移除。
#
# 用法：sh llm/scripts/host/api_lock.sh [選項]
#   （不帶選項）      檢查目前的標頭是否仍然包含鎖定檔裡的每一項（允許新增）
#   --update          用目前的標頭改寫鎖定檔（刻意改動 API 時才用，並在提交說明裡交代）
#   --root <目錄>     到這個目錄底下找標頭（結構同 projects：kuda/include/kuda.h 等），
#                     例如拿上游較新的標頭來檢查；預設是這個 projects 檢出
#   --locks <目錄>    鎖定檔所在的目錄（預設是同目錄的 locks/）
#   --print <標頭檔>  只印出某個標頭抽取出來的項目（除錯用）
#   --selftest        驗證這個檢查本身：在暫存目錄寫出自己的小型測試標頭與鎖定檔，
#                     跑各種會失敗與會通過的改法（不讀目前的標頭，所以上游改了標頭
#                     也不影響自我測試的結果）
#   -h, --help        顯示這段說明
#
# 抽取規則（DESIGN 1.7）：去掉註解；#ifdef __cplusplus 區塊與 extern "C" 當成不存在，
# 其他前置處理行只取 #define；在大括號深度 0 以分號切出宣告，空白正規化。每一項是一行：
#   decl <宣告>                  函式原型、typedef 等（參數名稱不計，改名不算破壞）
#   define <名稱> <值>           #define（整數字面值一律換成十進位；沒有值的不鎖）
#   enum <名稱> = <值>           列舉常數（沒寫值的照 C 規則推算）
#   struct <型別> #<序號> <成員> 結構成員：成員只能加在最後面（前綴規則）
# 檢查通過的條件：鎖定檔的每一行都還在（多出來的不管）。
#
# 結束碼：0 通過；1 有項目被改動或移除（或自我測試失敗）；2 用法錯誤。

set -u
HOST_DIR=$(cd "$(dirname "$0")" && pwd)
SELF=$HOST_DIR/api_lock.sh
DEF_ROOT=$(cd "$HOST_DIR/../../.." && pwd)
HEADERS="kuda/include/kuda.h llm/include/llm.h llm/include/gguf.h llm/include/tok.h"

usage() {
    sed -n '2,/^$/s/^# \{0,1\}//p' "$SELF"
}

# ---------------------------------------------------------------------------
# extract <header>: prints the lock items of one C header, sorted, one per line.
# Pure POSIX awk (no gawk extensions).
extract() {
    awk '
BEGIN { SQ = sprintf("%c", 39); DQ = "\"" }
{ src = src $0 "\n" }

# ---- comments --------------------------------------------------------------
function nl_of(s,    n, r) { n = gsub(/\n/, "", s); r = ""; while (n-- > 0) r = r "\n"; return r }
function strip_comments(s,    out, i, len, rest, c, j) {
    out = ""; len = length(s); i = 1
    while (i <= len) {
        rest = substr(s, i)
        if (!match(rest, /[\/"\047]/)) { out = out rest; break }
        out = out substr(rest, 1, RSTART - 1); i += RSTART - 1
        c = substr(s, i, 1)
        if (c == "/" && substr(s, i + 1, 1) == "*") {
            j = index(substr(s, i + 2), "*/")
            if (j == 0) { out = out " " nl_of(substr(s, i + 2)); break }
            out = out " " nl_of(substr(s, i + 2, j - 1)); i += j + 3
        } else if (c == "/" && substr(s, i + 1, 1) == "/") {
            j = index(substr(s, i), "\n")
            if (j == 0) break
            i += j - 1
        } else if (c == DQ || c == SQ) {
            j = i + 1
            while (j <= len) {
                if (substr(s, j, 1) == "\\") { j += 2; continue }
                if (substr(s, j, 1) == c || substr(s, j, 1) == "\n") break
                j++
            }
            out = out substr(s, i, j - i + 1); i = j + 1
        } else { out = out c; i++ }
    }
    return out
}

# ---- tokens ----------------------------------------------------------------
function tokenize(str, T,    n, i, len, c, j, d) {
    split("", T); n = 0; len = length(str); i = 1
    while (i <= len) {
        c = substr(str, i, 1)
        if (c ~ /[ \t\r\f\n\v]/) { i++; continue }
        if (c ~ /[A-Za-z_]/) {
            j = i + 1; while (j <= len && substr(str, j, 1) ~ /[A-Za-z0-9_]/) j++
            T[++n] = substr(str, i, j - i); i = j; continue
        }
        if (c ~ /[0-9]/ || (c == "." && substr(str, i + 1, 1) ~ /[0-9]/)) {
            j = i + 1; while (j <= len && substr(str, j, 1) ~ /[A-Za-z0-9_.]/) j++
            T[++n] = substr(str, i, j - i); i = j; continue
        }
        if (substr(str, i, 3) == "...") { T[++n] = "..."; i += 3; continue }
        if (c == DQ || c == SQ) {
            j = i + 1
            while (j <= len) {
                d = substr(str, j, 1)
                if (d == "\\") { j += 2; continue }
                if (d == c) break
                j++
            }
            T[++n] = substr(str, i, j - i + 1); i = j + 1; continue
        }
        T[++n] = c; i++
    }
    return n
}
function is_ident(t) { return t ~ /^[A-Za-z_][A-Za-z0-9_]*$/ }
function is_word(t) { return t ~ /^[A-Za-z0-9_.]/ || substr(t, 1, 1) == DQ || substr(t, 1, 1) == SQ }
function is_qual(t) { return t ~ /^(const|volatile|restrict|__restrict|__restrict__|struct|union|enum|register|static|inline|extern)$/ }
function is_typekw(t) { return t ~ /^(void|char|short|int|long|float|double|signed|unsigned|_Bool|_Complex)$/ }

# Integer literals in decimal so 0x10, 16 and 16u compare equal.
function normnum(t,    v, k, h, ds) {
    if (t ~ /^0[xX][0-9A-Fa-f]+[uUlL]*$/) {
        h = t; sub(/^0[xX]/, "", h); sub(/[uUlL]+$/, "", h); sub(/^0+/, "", h)
        if (h == "") return "0"
        if (length(h) > 13) return "0x" tolower(h)
        v = 0
        for (k = 1; k <= length(h); k++) v = v * 16 + index("0123456789abcdef", tolower(substr(h, k, 1))) - 1
        return sprintf("%.0f", v)
    }
    if (t ~ /^[0-9]+[uUlL]*$/) {
        ds = t; sub(/[uUlL]+$/, "", ds)
        if (ds ~ /^0[0-7]+$/ && length(ds) < 18) {
            v = 0
            for (k = 2; k <= length(ds); k++) v = v * 8 + substr(ds, k, 1)
            return sprintf("%.0f", v)
        }
        sub(/^0+/, "", ds)
        return ds == "" ? "0" : ds
    }
    return t
}

function render(O, n,    out, k, a, b, sp) {
    out = (n >= 1) ? O[1] : ""
    for (k = 2; k <= n; k++) {
        a = O[k - 1]; b = O[k]; sp = 0
        if (is_word(a) && is_word(b)) sp = 1
        else if (a == "," || a == ";") sp = 1
        else if (b == "*" && (is_word(a) || a == ")")) sp = 1
        else if (b == "(" && is_word(a) && O[k + 1] == "*") sp = 1
        else if (a == "{" || b == "{" || b == "}" || a == "}") sp = 1
        else if (a == "=" || b == "=") sp = 1
        out = out (sp ? " " : "") b
    }
    return out
}

function close_of(T, i, b,    d, k, o, c) {
    o = T[i]; c = (o == "(") ? ")" : (o == "[") ? "]" : "}"
    d = 0
    for (k = i; k <= b; k++) {
        if (T[k] == o) d++
        else if (T[k] == c) { d--; if (d == 0) return k }
    }
    return b
}

# Copy tokens a..b to O (skipping index skip), stripping parameter names
# inside every parameter list.
function emit_range(T, a, b, O, n, skip,    i, c) {
    i = a
    while (i <= b) {
        if (i == skip) { i++; continue }
        if (T[i] == "(") {
            c = close_of(T, i, b)
            if (T[i + 1] == "*" || T[i + 1] == "^" || i == a || !(is_ident(T[i - 1]) || T[i - 1] == ")")) {
                O[++n] = "("; n = emit_range(T, i + 1, c - 1, O, n, skip); O[++n] = ")"
            } else {
                O[++n] = "("; n = emit_params(T, i + 1, c - 1, O, n); O[++n] = ")"
            }
            i = c + 1; continue
        }
        O[++n] = normnum(T[i]); i++
    }
    return n
}
function emit_params(T, a, b, O, n,    i, p, d, first) {
    p = a; d = 0; first = 1
    for (i = a; i <= b + 1; i++) {
        if (i <= b && (T[i] == "(" || T[i] == "[")) d++
        else if (i <= b && (T[i] == ")" || T[i] == "]")) d--
        else if (i > b || (T[i] == "," && d == 0)) {
            if (!first) O[++n] = ","
            n = emit_param(T, p, i - 1, O, n); first = 0; p = i + 1
        }
    }
    return n
}
function has_type_before(T, p, r,    k) {
    for (k = p; k <= r; k++) if (is_ident(T[k]) && !is_qual(T[k])) return 1
    return 0
}
function emit_param(T, p, q, O, n,    k, c, j, nm, e) {
    if (q < p) return n
    nm = 0
    for (k = p; k <= q; k++) if (T[k] == "(") break
    if (k <= q && T[k + 1] == "*") {
        # function pointer parameter: drop the name inside (*name)
        c = close_of(T, k, q)
        for (j = c - 1; j > k; j--) if (is_ident(T[j]) && !is_qual(T[j])) { nm = j; break }
    } else if (k > q) {
        e = q
        while (e >= p && T[e] == "]") {
            for (j = e; j >= p && T[j] != "["; j--) ;
            e = j - 1
        }
        if (e >= p && is_ident(T[e]) && !is_typekw(T[e]) && !is_qual(T[e]) && has_type_before(T, p, e - 1)) nm = e
    }
    return emit_range(T, p, q, O, n, nm)
}
function canon(T, a, b,    O, n) { split("", O); n = emit_range(T, a, b, O, 0, 0); return render(O, n) }

# Plain normalised text (defines, enum values): numbers normalised, nothing stripped.
function canon_plain(T, a, b,    O, n, k) {
    split("", O); n = 0
    for (k = a; k <= b; k++) O[++n] = normnum(T[k])
    return render(O, n)
}

# ---- preprocessor ----------------------------------------------------------
function skipping(    k) { for (k = 1; k <= sp; k++) if (sk[k]) return 1; return 0 }
function directive(line,    kw, arg, nm, body, P, np) {
    sub(/^[ \t]*#[ \t]*/, "", line)
    kw = line; sub(/[ \t(].*$/, "", kw)
    arg = substr(line, length(kw) + 1); sub(/^[ \t]+/, "", arg); sub(/[ \t]+$/, "", arg)
    if (kw == "ifdef" || kw == "ifndef" || kw == "if") {
        sp++; ty[sp] = "o"; sk[sp] = 0
        if ((kw == "ifdef" && arg == "__cplusplus") || (kw == "if" && arg ~ /^(defined[ \t]*\(?[ \t]*__cplusplus[ \t]*\)?|__cplusplus)$/)) { ty[sp] = "c"; sk[sp] = 1 }
        else if ((kw == "ifndef" && arg == "__cplusplus") || (kw == "if" && arg ~ /^![ \t]*defined[ \t]*\(?[ \t]*__cplusplus[ \t]*\)?$/)) { ty[sp] = "c"; sk[sp] = 0 }
        return
    }
    if (kw == "else" || kw == "elif") { if (sp > 0 && ty[sp] == "c") sk[sp] = !sk[sp]; return }
    if (kw == "endif") { if (sp > 0) sp--; return }
    if (kw != "define" || skipping()) return
    if (!match(arg, /^[A-Za-z_][A-Za-z0-9_]*/)) return
    nm = substr(arg, 1, RLENGTH); body = substr(arg, RLENGTH + 1)
    if (substr(body, 1, 1) != "(") sub(/^[ \t]+/, "", body)
    if (body == "") return            # include guards and flags without a value
    np = tokenize(body, P)
    print "define " nm " " canon_plain(P, 1, np)
}

# ---- declarations ----------------------------------------------------------
function do_enum(a, b,    i, p, d, nm, val, prev_num, prev_expr, k) {
    prev_num = -1; prev_expr = ""; k = 0; p = a; d = 0
    for (i = a; i <= b + 1; i++) {
        if (i <= b && T[i] == "(") { d++; continue }
        if (i <= b && T[i] == ")") { d--; continue }
        if (i <= b && !(T[i] == "," && d == 0)) continue
        if (i - 1 >= p && is_ident(T[p])) {
            nm = T[p]
            if (i - 1 >= p + 2 && T[p + 1] == "=") {
                val = canon_plain(T, p + 2, i - 1)
                if (val ~ /^-?[0-9]+$/ && length(val) < 16) { prev_num = val + 0; prev_expr = "" }
                else { prev_expr = val; k = 0 }
            } else if (prev_expr == "") {
                prev_num = prev_num + 1; val = sprintf("%.0f", prev_num)
            } else {
                k++; val = "(" prev_expr ")+" k
            }
            print "enum " nm " = " val
        }
        p = i + 1
    }
}
function do_struct(key, a, b,    i, p, d, idx) {
    p = a; d = 0; idx = 0
    for (i = a; i <= b; i++) {
        if (T[i] == "(" || T[i] == "[" || T[i] == "{") d++
        else if (T[i] == ")" || T[i] == "]" || T[i] == "}") d--
        else if (T[i] == ";" && d == 0) { idx = member(key, p, i - 1, idx); p = i + 1 }
    }
}
# One member declaration; "int a, *b;" expands to "int a" and "int *b".
function member(key, a, b, idx,    i, d, plain, nc, C, k, j, s, base, BO, nb, r, t, star) {
    if (b < a) return idx
    plain = 1; d = 0; nc = 0
    for (i = a; i <= b; i++) {
        t = T[i]
        if (t == "(" || t == "[" || t == "{") { if (d == 0 && t != "[") plain = 0; d++ }
        else if (t == ")" || t == "]" || t == "}") d--
        else if (t == ":") plain = 0
        else if (t == "," && d == 0) C[++nc] = i
    }
    if (!plain || nc == 0) {
        printf "struct %s #%03d %s\n", key, ++idx, canon(T, a, b)
        return idx
    }
    # declarator of the first piece: name, trailing [..], leading * (+ qualifiers after a *)
    s = C[1] - 1
    while (s >= a && T[s] == "]") { for (j = s; j >= a && T[j] != "["; j--) ; s = j - 1 }
    k = s
    j = k - 1; star = 0
    while (j >= a && (T[j] == "*" || is_qual(T[j]))) { if (T[j] == "*") star = j; j-- }
    if (star) k = star
    split("", BO); nb = 0
    for (j = a; j < k; j++) BO[++nb] = T[j]
    base = render(BO, nb)
    r = a
    for (i = 1; i <= nc + 1; i++) {
        s = (i <= nc) ? C[i] - 1 : b
        if (i == 1) printf "struct %s #%03d %s\n", key, ++idx, canon(T, a, s)
        else printf "struct %s #%03d %s %s\n", key, ++idx, base, canon(T, r, s)
        r = s + 2
    }
    return idx
}
function item(a, b,    k, fb, cb, kind, tag, tdef, key, TL, nt, t) {
    if (b < a) return
    if (T[a] == "extern" && T[a + 1] == DQ "C" DQ) a += 2
    if (b < a) return
    fb = 0
    for (k = a; k <= b; k++) if (T[k] == "{") { fb = k; break }
    if (fb == 0) { print "decl " canon(T, a, b); return }
    cb = close_of(T, fb, b)
    tdef = (T[a] == "typedef")
    kind = ""; tag = ""
    for (k = a; k < fb; k++) if (T[k] ~ /^(struct|union|enum)$/) { kind = T[k]; if (k + 1 < fb && is_ident(T[k + 1])) tag = T[k + 1]; break }
    if (kind == "") return
    t = (cb < b) ? canon(T, cb + 1, b) : ""
    if (kind == "enum") do_enum(fb + 1, cb - 1)
    else {
        key = (tdef && t != "") ? t : (tag != "" ? kind " " tag : "")
        if (key != "") do_struct(key, fb + 1, cb - 1)
    }
    if (tdef && t != "") print "decl typedef " kind " " (tag != "" ? tag : "{}") " " t
    else if (!tdef && tag != "") print "decl " kind " " tag
}

END {
    s = strip_comments(src)
    gsub(/\\\n/, " ", s)
    n = split(s, L, "\n"); code = ""; sp = 0
    for (i = 1; i <= n; i++) {
        if (L[i] ~ /^[ \t]*#/) { directive(L[i]); continue }
        if (!skipping()) code = code " " L[i]
    }
    nt = tokenize(code, T)
    depth = 0; start = 1; fbr = 0; xc = 0
    for (i = 1; i <= nt; i++) {
        t = T[i]
        if (depth == 0 && t == "extern" && T[i + 1] == DQ "C" DQ && T[i + 2] == "{") { xc++; i += 2; start = i + 1; continue }
        if (t == "{") { if (depth == 0) fbr = i; depth++; continue }
        if (t == "}") {
            if (depth == 0) { if (xc > 0) xc--; start = i + 1; continue }
            depth--
            if (depth == 0 && fbr > start && T[fbr - 1] == ")") { item(start, fbr - 1); start = i + 1; fbr = 0 }
            continue
        }
        if (t == ";" && depth == 0) { item(start, i - 1); start = i + 1; fbr = 0 }
    }
    item(start, nt)
}' "$1" | LC_ALL=C sort -u
}

# ---------------------------------------------------------------------------
write_lock() { # <rel header> <header file> <lock file>
    {
        echo "# $(basename "$1") 的 API 鎖定清單（$1）"
        echo "# 由 llm/scripts/host/api_lock.sh --update 產生，請不要手動修改。"
        echo "# 每一行都必須在標頭裡找得到（允許新增）。格式見 api_lock.sh 開頭的說明。"
        extract "$2"
    } > "$3.tmp.$$" && mv "$3.tmp.$$" "$3"
}

check_one() { # <rel header> <header file> <lock file>; sets BROKEN
    if [ ! -f "$3" ]; then
        if [ -f "$2" ]; then
            echo "  注意  $1 沒有鎖定檔（$3），沒有檢查；要鎖定請用 --update"
        fi
        return 0
    fi
    if [ ! -f "$2" ]; then
        echo "  失敗  $1：標頭不見了（$2），但鎖定檔還在"
        BROKEN=1
        return 0
    fi
    extract "$2" > "$WORK/cur"
    grep -v '^#' "$3" | grep -v '^[ 	]*$' | LC_ALL=C sort -u > "$WORK/locked"
    LC_ALL=C comm -23 "$WORK/locked" "$WORK/cur" > "$WORK/missing"
    if [ -s "$WORK/missing" ]; then
        echo "  失敗  $1：下列鎖定的項目被改動或移除了（$(wc -l < "$WORK/missing" | tr -d ' ') 項）"
        sed 's/^/          /' "$WORK/missing"
        BROKEN=1
    else
        echo "  通過  $1（鎖定 $(wc -l < "$WORK/locked" | tr -d ' ') 項，目前 $(wc -l < "$WORK/cur" | tr -d ' ') 項）"
    fi
}

# ---------------------------------------------------------------------------
# write_fixture <dir>: small synthetic stand-ins for the four locked headers,
# at the same relative paths.  The selftest runs every case against these
# fixed texts, never against the live headers, so its result does not depend
# on what upstream adds to kuda.h / llm.h / gguf.h / tok.h.  The fixtures
# carry the constructs the extractor must handle: include guards,
# #ifdef __cplusplus / extern "C", function-like and alias #defines, line
# continuations, comments and strings that look like code, enums with and
# without values (and expressions), structs with comma declarators, function
# pointer members, arrays, nested unions and anonymous typedef structs.
write_fixture() {
    mkdir -p "$1/kuda/include" "$1/llm/include" || return 1
    cat > "$1/kuda/include/kuda.h" <<'EOF_FIX'
/* kuda.h - selftest fixture (not the real header) */
#ifndef KUDA_H
#define KUDA_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define KUDA_VERSION 12000
#define KUDA_FLAG_MASK 0x10
#define KUDA_ALIGN(x, a) (((x) + (a) - 1) & ~((a) - 1))
#define KUDA_LONG_MACRO(a, b) \
    ((a) * (b))

typedef int CUdevice;
typedef unsigned long long CUdeviceptr;
typedef struct CUctx_st *CUcontext;
typedef void (*CUhostFn)(void *userData);

typedef enum kudaError_enum {
    KUDA_SUCCESS                  = 0,
    KUDA_ERROR_INVALID_VALUE      = 1,
    KUDA_ERROR_NOT_READY          = 600,
    KUDA_ERROR_UNKNOWN            = 999
} CUresult;

#define KU_LAUNCH_PARAM_END            ((void *)0x00)
#define KU_LAUNCH_PARAM_BUFFER_POINTER ((void *)0x01)

CUresult kuInit(unsigned int Flags);
CUresult kuDeviceGet(CUdevice *device, int ordinal);
CUresult kuMemcpyHtoD_v2(CUdeviceptr dstDevice, const void *srcHost, size_t ByteCount);
CUresult kuMemAlloc_v2(CUdeviceptr *dptr, size_t bytesize);
CUresult kuLaunchHostFunc(CUcontext ctx, CUhostFn fn, void *userData);
const char *kuName(void); /* "a ; b" in a comment: int fake(void); */

#define kuMemAlloc       kuMemAlloc_v2
#define kuMemcpyHtoD     kuMemcpyHtoD_v2

#ifdef __cplusplus
}
#endif
#endif /* KUDA_H */
EOF_FIX
    cat > "$1/llm/include/llm.h" <<'EOF_FIX'
// llm.h - selftest fixture (not the real header)
#ifndef LLM_H
#define LLM_H
#include <stdint.h>

typedef struct llm_engine llm_engine;

struct llm_cfg {
	int n_vocab;
	int n_layers, n_embd, n_ff;
	char arch[32];
	float rope_theta, rms_eps;
};

struct llm_params {
	int max_tokens;
	float temperature;
	/* draft() may write up to max_toks tokens */
	int (*draft)(void *user, const int *hist, int n, int *toks, int max_toks);
	void *draft_user;
};

struct llm_stats {
	int prompt_tokens;
	int gen_tokens;
	int decode_steps;
	double prefill_ms, decode_ms;
	int spec_drafts, spec_accepted;
};

llm_engine *llm_load(const char *path, const struct llm_cfg *cfg);
int llm_ctx(const llm_engine *e);
int llm_step(llm_engine *e, int tok, int pos, float *logits);
const char *llm_banner(void) ; const char *llm_arch(const llm_engine *e);
int llm_ref_forward(llm_engine *e, const int *toks, int T, double *logits);

#endif
EOF_FIX
    cat > "$1/llm/include/gguf.h" <<'EOF_FIX'
/* gguf.h - selftest fixture (not the real header) */
#ifndef GGUF_H
#define GGUF_H
#include <stdint.h>

#define GGUF_MAGIC 0x46554747
#define GGUF_NAME "gguf /* not a comment */"

enum ggml_type {
	GGML_TYPE_F32     = 0,
	GGML_TYPE_F16     = 1,
	GGML_TYPE_Q4_K    = 12,
	GGML_TYPE_BF16    = 30,
	GGML_TYPE_TABLE_SIZE = 40
};

struct gguf_tensor_info {
	char name[64];
	uint32_t n_dims;
	uint64_t dims[4];
	enum ggml_type type;
	uint64_t offset;
};

struct gguf_kv {
	char key[64];
	int type;
	union {
		uint8_t u8;
		int32_t i32;
		float f32;
	} v;
};

typedef struct {
	uint32_t version;
	uint64_t n_tensors;
} gguf_header;

int gguf_find(const struct gguf_tensor_info *ti, int n, const char *name);

#endif
EOF_FIX
    cat > "$1/llm/include/tok.h" <<'EOF_FIX'
/* tok.h - selftest fixture (not the real header) */
#ifndef TOK_H
#define TOK_H

enum tok_chat {
	TOK_CHAT_CHATML = 0,
	TOK_CHAT_LLAMA3,
	TOK_CHAT_MISTRAL,
	TOK_CHAT_PHI3
};

enum { TOK_BASE = 1 << 4, TOK_NEXT, TOK_LAST };

int tok_encode(const char *s, int *ids, int max_ids);

#endif
EOF_FIX
}

selftest() {
    ST=$WORK/st
    mkdir -p "$ST/locks" || return 1
    write_fixture "$ST/base" || { echo "  失敗  無法寫出測試用的標頭"; return 1; }
    SPASS=0
    SFAIL=0
    sok()  { SPASS=$((SPASS + 1)); echo "  通過  $1"; }
    sbad() { SFAIL=$((SFAIL + 1)); echo "  失敗  $1"; }

    if sh "$SELF" --update --root "$ST/base" --locks "$ST/locks" > "$ST/update.log" 2>&1 &&
        [ "$(ls "$ST/locks" | wc -l | tr -d ' ')" = 4 ]; then
        sok "用測試標頭產生鎖定檔（4 個）"
    else
        sbad "用測試標頭產生鎖定檔"; sed 's/^/        /' "$ST/update.log"
    fi
    if sh "$SELF" --root "$ST/base" --locks "$ST/locks" > "$ST/base.log" 2>&1; then
        sok "沒改過的標頭通過"
    else
        sbad "沒改過的標頭應該通過"; sed 's/^/        /' "$ST/base.log"
    fi
    # Extractor spot checks on the fixture: one item per construct.
    sh "$SELF" --print "$ST/base/llm/include/gguf.h" > "$ST/print.txt" 2>&1
    sh "$SELF" --print "$ST/base/kuda/include/kuda.h" >> "$ST/print.txt" 2>&1
    sh "$SELF" --print "$ST/base/llm/include/tok.h" >> "$ST/print.txt" 2>&1
    sh "$SELF" --print "$ST/base/llm/include/llm.h" >> "$ST/print.txt" 2>&1
    for want in 'define GGUF_MAGIC 1179993927' 'define KUDA_FLAG_MASK 16' \
                'define GGUF_NAME "gguf /* not a comment */"' 'enum TOK_NEXT = (1<<4)+1' \
                'struct struct llm_stats #005 double decode_ms' 'struct gguf_header #001 uint32_t version' \
                'decl int llm_ctx(const llm_engine *)' 'decl const char *llm_arch(const llm_engine *)' \
                'struct struct gguf_kv #003 union { uint8_t u8; int32_t i32; float f32; } v'; do
        if grep -qxF "$want" "$ST/print.txt"; then
            sok "抽取結果含「$want」"
        else
            sbad "抽取結果應該含「$want」"
        fi
    done
    if grep -Eq 'fake|__cplusplus|^define (KUDA|LLM|GGUF|TOK)_H$' "$ST/print.txt"; then
        sbad "註解裡的宣告、include guard 不應該變成鎖定項目"
        grep -E 'fake|__cplusplus|^define (KUDA|LLM|GGUF|TOK)_H$' "$ST/print.txt" | sed 's/^/        /'
    else
        sok "註解裡的宣告、include guard 沒有變成鎖定項目"
    fi

    # case_ <pass|fail> <description> <rel header> <from> <to>: replace the first
    # occurrence of the literal text <from> by <to> (awk -v turns \n and \t in
    # <to> into newline and tab), then run the check against the original locks.
    # <from> = @DELETE@ removes the whole header instead.
    case_() {
        expect=$1 what=$2 rel=$3
        rm -rf "$ST/m"
        cp -R "$ST/base" "$ST/m"
        if [ "$4" = @DELETE@ ]; then
            rm -f "$ST/m/$rel"
        else
            awk -v from="$4" -v to="$5" '
                !done && (i = index($0, from)) > 0 {
                    $0 = substr($0, 1, i - 1) to substr($0, i + length(from)); done = 1
                }
                { print }' "$ST/base/$rel" > "$ST/m/$rel"
            if cmp -s "$ST/base/$rel" "$ST/m/$rel"; then
                sbad "$what（改法沒有作用：自我測試的標頭與改法對不上）"
                return
            fi
        fi
        sh "$SELF" --root "$ST/m" --locks "$ST/locks" > "$ST/case.log" 2>&1
        rc=$?
        if [ "$expect" = fail ] && [ "$rc" = 1 ]; then
            hit=$(grep '^          ' "$ST/case.log" | head -n 1)
            [ -n "$hit" ] || hit=$(grep '^  失敗' "$ST/case.log" | head -n 1)
            sok "$what → 偵測到：$(printf '%s' "$hit" | sed 's/^ *//')"
        elif [ "$expect" = pass ] && [ "$rc" = 0 ]; then
            sok "$what → 照樣通過"
        else
            sbad "$what（預期 ${expect}，結束碼 ${rc}）"
            sed 's/^/        /' "$ST/case.log" | head -12
        fi
    }

    K=kuda/include/kuda.h
    H=llm/include/llm.h
    G=llm/include/gguf.h
    T=llm/include/tok.h
    echo "-- 必須失敗的改法"
    case_ fail "移除函式 kuInit" $K 'CUresult kuInit(unsigned int Flags);' ''
    case_ fail "改參數型別（kuDeviceGet 的 ordinal：int → long）" $K 'kuDeviceGet(CUdevice *device, int ordinal)' 'kuDeviceGet(CUdevice *device, long ordinal)'
    case_ fail "改回傳型別（llm_ctx：int → long）" $H 'int llm_ctx(' 'long llm_ctx('
    case_ fail "改函式指標成員的參數型別（llm_params.draft）" $H 'int *toks, int max_toks);' 'int *toks, long max_toks);'
    case_ fail "改 #define 的值（KUDA_VERSION）" $K '#define KUDA_VERSION 12000' '#define KUDA_VERSION 12001'
    case_ fail "改 #define 的值（KU_LAUNCH_PARAM_END）" $K '((void *)0x00)' '((void *)0x03)'
    case_ fail "移除列舉常數（KUDA_ERROR_NOT_READY）" $K 'KUDA_ERROR_NOT_READY          = 600,' ''
    case_ fail "改列舉常數的值（GGML_TYPE_BF16）" $G 'GGML_TYPE_BF16    = 30' 'GGML_TYPE_BF16    = 31'
    case_ fail "在沒寫值的列舉中間插入常數（後面的值都變了）" $T 'TOK_CHAT_LLAMA3,' 'TOK_CHAT_NEW,\n\tTOK_CHAT_LLAMA3,'
    case_ fail "在結構中間插入成員（llm_stats）" $H 'int decode_steps;' 'int inserted;\n\tint decode_steps;'
    case_ fail "移除結構成員（llm_stats.decode_steps）" $H 'int decode_steps;' ''
    case_ fail "改結構成員型別（gguf_tensor_info.n_dims）" $G 'uint32_t n_dims;' 'uint64_t n_dims;'
    case_ fail "改逗號宣告裡的成員名稱（llm_cfg.n_embd）" $H 'int n_layers, n_embd, n_ff' 'int n_layers, n_embed, n_ff'
    case_ fail "移除 typedef（CUdevice）" $K 'typedef int CUdevice;' ''
    case_ fail "移除函式別名 #define（kuMemAlloc）" $K '#define kuMemAlloc       kuMemAlloc_v2' ''
    case_ fail "改巢狀 union 裡的成員（gguf_kv.v）" $G 'int32_t i32;' 'int64_t i32;'
    case_ fail "改陣列成員的長度（llm_cfg.arch）" $H 'char arch[32];' 'char arch[16];'
    case_ fail "拿掉參數的 const（kuMemcpyHtoD_v2）" $K 'const void *srcHost' 'void *srcHost'
    case_ fail "改函式指標 typedef（CUhostFn）" $K 'typedef void (*CUhostFn)(void *userData);' 'typedef int (*CUhostFn)(void *userData);'
    case_ fail "改函式式巨集的內容（KUDA_ALIGN）" $K '& ~((a) - 1))' '& ~(a))'
    case_ fail "在匿名 typedef 結構中間插入成員（gguf_header）" $G 'uint32_t version;' 'uint32_t magic;\n\tuint32_t version;'
    case_ fail "改列舉中由運算式推算的值（TOK_BASE）" $T 'TOK_BASE = 1 << 4' 'TOK_BASE = 1 << 5'
    case_ fail "同一行的第二個宣告被移除（llm_arch）" $H ' const char *llm_arch(const llm_engine *e);' ''
    case_ fail "整個標頭不見了（tok.h，鎖定檔還在）" $T @DELETE@ ''
    echo "-- 必須通過的改法"
    case_ pass "追加函式" $H 'int llm_ref_forward(' 'int llm_new_api(llm_engine *e, int x);\nint llm_ref_forward('
    case_ pass "在結構最後追加成員（llm_stats）" $H 'int spec_drafts, spec_accepted;' 'int spec_drafts, spec_accepted;\n\tint appended_member;'
    case_ pass "在逗號宣告最後追加成員（llm_cfg）" $H 'float rope_theta, rms_eps;' 'float rope_theta, rms_eps, appended;'
    case_ pass "新增 #define" $K '#define KUDA_VERSION 12000' '#define KUDA_VERSION 12000\n#define KUDA_NEW_FLAG 0x40'
    case_ pass "在列舉最後追加常數" $G 'GGML_TYPE_TABLE_SIZE = 40' 'GGML_TYPE_TABLE_SIZE = 40,\n\tGGML_TYPE_NEW = 41'
    case_ pass "改註解、空白與換行" $K 'CUresult kuDeviceGet(CUdevice *device, int ordinal);' '/* moved */ CUresult   kuDeviceGet( CUdevice*device ,\n        int ordinal ) ; // trailing'
    case_ pass "註解裡出現看起來像宣告的文字" $H 'int llm_ctx(' '/* int llm_ctx(long x); #define LLM_LOOKUP_MAX 9 */ int llm_ctx('
    case_ pass "改參數名稱" $K 'kuDeviceGet(CUdevice *device, int ordinal)' 'kuDeviceGet(CUdevice *dev_out, int index)'
    case_ pass "整數寫法 0x00 改成 0" $K '((void *)0x00)' '((void *)0)'
    case_ pass "整數寫法 0x10 改成 16" $K '#define KUDA_FLAG_MASK 0x10' '#define KUDA_FLAG_MASK 16'
    case_ pass "在匿名 typedef 結構最後追加成員（gguf_header）" $G 'uint64_t n_tensors;' 'uint64_t n_tensors;\n\tuint64_t n_kv;'
    case_ pass "新增結構型別" $G 'int gguf_find(' 'struct gguf_new {\n\tint a;\n};\nint gguf_find('
    case_ pass "改函式指標成員的參數名稱（llm_params.draft）" $H 'int *toks, int max_toks);' 'int *out, int cap);'
    case_ pass "#ifdef __cplusplus 區塊裡的改動不算" $K 'extern "C" {' 'extern "C" {\nint cxx_only(int);'
    echo
    echo "自我測試：通過 ${SPASS}、失敗 $SFAIL"
    [ "$SFAIL" -eq 0 ]
}

# ---------------------------------------------------------------------------
MODE=check
ROOT=$DEF_ROOT
LOCKS=$HOST_DIR/locks
PRINT=
while [ $# -gt 0 ]; do
    case $1 in
        --update) MODE=update ;;
        --selftest) MODE=selftest ;;
        --root|--locks|--print)
            if [ $# -lt 2 ] || [ -z "$2" ]; then
                echo "api_lock：$1 後面要接一個路徑" >&2
                exit 2
            fi
            case $1 in
                --root) ROOT=$2 ;;
                --locks) LOCKS=$2 ;;
                --print) PRINT=$2; MODE=print ;;
            esac
            shift
            ;;
        -h|--help) usage; exit 0 ;;
        *)
            echo "api_lock：不認得的參數「$1」（用 --help 看用法）" >&2
            exit 2
            ;;
    esac
    shift
done

WORK=$(mktemp -d "${TMPDIR:-/tmp}/api_lock.XXXXXX") || exit 2
trap 'rm -rf "$WORK"' EXIT
trap 'exit 2' HUP INT TERM

case $MODE in
    print)
        if [ ! -f "$PRINT" ]; then echo "api_lock：找不到 $PRINT" >&2; exit 2; fi
        extract "$PRINT"
        exit 0
        ;;
    selftest)
        echo "== api_lock.sh 自我測試（在暫存複本上）"
        selftest
        exit $?
        ;;
esac

if [ ! -d "$ROOT" ]; then
    echo "api_lock：找不到 --root 指定的目錄：$ROOT" >&2
    exit 2
fi

if [ "$MODE" = update ]; then
    mkdir -p "$LOCKS" || exit 2
    for rel in $HEADERS; do
        if [ -f "$ROOT/$rel" ]; then
            write_lock "$rel" "$ROOT/$rel" "$LOCKS/$(basename "$rel").lock" || exit 2
            echo "已更新 $LOCKS/$(basename "$rel").lock（$(grep -vc '^#' "$LOCKS/$(basename "$rel").lock") 項）"
        fi
    done
    exit 0
fi

echo "== API 鎖定檢查（標頭：$ROOT；鎖定檔：$LOCKS）"
BROKEN=0
for rel in $HEADERS; do
    check_one "$rel" "$ROOT/$rel" "$LOCKS/$(basename "$rel").lock"
done
if [ "$BROKEN" = 0 ]; then
    echo "結果：通過（只有新增，沒有破壞）"
    exit 0
fi
echo "結果：失敗（穩定 API 被改動；刻意的改動請用 --update 更新鎖定檔並說明原因）"
exit 1
