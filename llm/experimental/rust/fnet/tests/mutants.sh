#!/bin/sh
# mutants.sh - 變異測試：在 crate 的副本裡一次放進一個刻意的錯誤（變異體），確認測試會失敗。
# 每個變異體都應該被「抓到」（測試失敗）；沒被抓到的表示測試有漏洞。
#
# 用法：sh llm/experimental/rust/fnet/tests/mutants.sh <fnetc 的路徑> [--out <目錄>] [--only N]
#   --out   暫存目錄（預設 llm/build/fnet_rs_mutants，git 不追蹤）；副本與它的 target 都放在這裡
#   --only  只跑第 N 個變異體
# 每個變異體：編譯（release、不用 LTO）後跑縮小規模的測試（模組內測試、所有路徑對純量路徑
# 80 個模型、和 fnetc 的差分 40 個模型與 3000 個變異檔）。
# 結束碼：0 每個變異體都被抓到；1 有變異體沒被抓到、沒套用或無法編譯；2 用法錯誤。
set -u

CRATE=$(cd "$(dirname "$0")/.." && pwd)
PROJS=$(cd "$CRATE/../../../.." && pwd)
OUT=$PROJS/llm/build/fnet_rs_mutants
ONLY=0
FNETC=

usage() {
    echo "用法：sh $0 <fnetc 的路徑> [--out <目錄>] [--only N]" >&2
    exit 2
}

while [ $# -gt 0 ]; do
    case $1 in
        --out) [ $# -ge 2 ] || usage; OUT=$2; shift 2 ;;
        --only) [ $# -ge 2 ] || usage; ONLY=$2; shift 2 ;;
        -*) usage ;;
        *) [ -z "$FNETC" ] || usage; FNETC=$1; shift ;;
    esac
done
[ -n "$FNETC" ] && [ -x "$FNETC" ] || usage
case $ONLY in ''|*[!0-9]*) usage ;; esac
FNETC=$(cd "$(dirname "$FNETC")" && pwd)/$(basename "$FNETC")
mkdir -p "$OUT" || { echo "mutants.sh：無法建立 $OUT" >&2; exit 1; }
OUT=$(cd "$OUT" && pwd)
COPY=$OUT/fnet
export CARGO_TARGET_DIR=$OUT/target
export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-2}"

# One mutant per line: description@file@fixed text that finds the line@
# occurrence@sed substitution applied to that line.
MUTANTS=$(cat <<'EOF'
純量路徑：閘的比較改成 >=@src/model.rs@k |= ((g > 0.0) as usize) << d;@2@s/g > 0\.0/g >= 0.0/
純量路徑：第一個子表也做加法（-0 變 +0）@src/model.rs@y[o] = if t == 0 { v } else { y[o] + v };@1@s/{ v }/{ v + 0.0 }/
純量路徑：分開模式被融合@src/model.rs@        s + p@1@s/s + p/a.mul_add(x, s)/
載入：十進位長度上限 64 改成 65@src/parse.rs@if n > 64 {@1@s/64/65/
載入：十六進位接受 2^-150@src/parse.rs@if bits > 24 || ex < -149@1@s/-149/-150/
載入：support 只要求遞增@src/parse.rs@if idx <= prev {@1@s/<=/</
載入：閘的輸入索引重複不再拒絕@src/parse.rs@if mark[idx] == stamp {@1@s/== stamp/== stamp + 1/
輸出格式：%g 的指數界限@src/cfmt.rs@if x < -4 || x >= p as i32 {@1@s/-4/-5/
向量路徑：分開模式被融合@src/simd/mod.rs@I::add(g, I::mul(a, x))@1@s/I::add(g, I::mul(a, x))/I::fma(a, x, g)/
單筆路徑：閘位元的位置@src/simd/mod.rs@bits[lb / 64] |= I::mask_gt0(g) << (lb % 64);@1@s/(lb % 64)/((lb + 1) % 64)/
單筆路徑：跨字的位元抽取@src/simd/mod.rs@(63 - sh)@1@s/(63 - sh)/(62 - sh)/
單筆路徑：補位的通道不遮罩@src/simd/mod.rs@g = if m == full { gn } else { I::select(m, gn, g) };@1@s/if m == full { gn } else { I::select(m, gn, g) }/gn/
單筆路徑：少加一個子表@src/simd/mod.rs@        for t in t0..seg.t1 {@1@s/t0\.\.seg/t0 + 1..seg/
AVX2：兩暫存器查表的選擇位元@src/simd/x86.rs@_mm256_blendv_ps(lo, hi, _mm256_castsi256_ps(_mm256_slli_epi32::<28>(k)))@1@s/<28>/<29>/
AVX-512：批次閘比較改成 >=@src/simd/x86.rs@let m = _mm512_cmp_ps_mask::<_CMP_GT_OQ>(g, _mm512_setzero_ps());@1@s/_CMP_GT_OQ/_CMP_GE_OQ/
AVX-512：單筆閘比較讓 NaN 得 1@src/simd/x86.rs@_mm512_cmp_ps_mask::<_CMP_GT_OQ>(g, _mm512_setzero_ps()) as u64@1@s/_CMP_GT_OQ/_CMP_NLE_UQ/
AVX-512：四暫存器查表的選擇位元@src/simd/x86.rs@_mm512_test_epi32_mask(k, _mm512_set1_epi32(32))@1@s/32))/16))/
單筆路徑：長閘的尾段被略過@src/simd/mod.rs@g = tails::<I, FUSED>(c, gb, r0 as usize, r1 as usize, x, g);@1@s/g = tails::/let _: I::F = tails::/
單筆路徑：尾段的分開模式被融合@src/simd/mod.rs@v = madd::<FUSED>(*ga.add(e)@1@s/madd::<FUSED>/madd::<true>/
編譯形式：閘區塊補到最長的閘@src/compiled.rs@    if fits(e_max) {@1@s/if fits(e_max)/if true || fits(e_max)/
編譯形式：一開始就建好每種通道寬度@src/compiled.rs@self.gblocks(p.lanes());@1@s/self.gblocks(p.lanes());/for l in [16, 8, 4] { self.gblocks(l); }/
平行批次：執行緒建立失敗時 panic@src/compiled.rs@        Err(_) => {@1@s/Err(_) => {/Err(e) => { panic!("{}", e);/
EOF
)

TOTAL=0 KILLED=0 BAD=0
i=0
printf '%s\n' "$MUTANTS" > "$OUT/list.txt"
while IFS='@' read -r desc file pat occ expr; do
    i=$((i + 1))
    [ "$ONLY" -eq 0 ] || [ "$ONLY" -eq "$i" ] || continue
    TOTAL=$((TOTAL + 1))
    [ -d "$COPY" ] && find "$COPY" -mindepth 1 -delete
    mkdir -p "$COPY" && cp -R "$CRATE/." "$COPY/" || { echo "mutants.sh：無法複製 crate" >&2; exit 1; }
    printf '\n[workspace]\n\n[profile.release]\nlto = false\ncodegen-units = 16\n' >> "$COPY/Cargo.toml"
    fixed=$pat
    line=$(grep -nF -- "$fixed" "$COPY/$file" | sed -n "${occ}p" | cut -d: -f1)
    if [ -z "$line" ]; then
        echo "  沒套用  $i. $desc（找不到「$fixed」）"
        BAD=$((BAD + 1))
        continue
    fi
    cp "$COPY/$file" "$OUT/orig.rs"
    sed "${line}${expr}" "$OUT/orig.rs" > "$COPY/$file"
    if cmp -s "$OUT/orig.rs" "$COPY/$file"; then
        echo "  沒套用  $i. $desc（替換沒有改變第 $line 行）"
        BAD=$((BAD + 1))
        continue
    fi
    log=$OUT/mutant_$i.log
    if ! (cd "$COPY" && cargo build --release --offline --tests) > "$log" 2>&1; then
        echo "  無法編譯  $i. $desc（記錄：$log）"
        BAD=$((BAD + 1))
        continue
    fi
    if (cd "$COPY" && FNETC=$FNETC FNET_DIFF_OUT=$OUT/diff FNET_TEST_MODELS=80 FNET_DIFF_MODELS=40 \
        FNET_DIFF_MUTANTS=3000 cargo test --release --offline -- --test-threads=1) >> "$log" 2>&1; then
        echo "  沒抓到  $i. $desc（記錄：$log）"
    else
        echo "  抓到    $i. $desc"
        KILLED=$((KILLED + 1))
    fi
done < "$OUT/list.txt"

echo "變異測試：$TOTAL 個變異體，抓到 $KILLED 個，沒套用或無法編譯 $BAD 個"
[ "$KILLED" -eq "$TOTAL" ] && [ "$BAD" -eq 0 ]
