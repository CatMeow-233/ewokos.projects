#!/bin/sh
# selftest_sim.sh - 在 CPU 模擬上跑 llm --selftest，並和記錄下來的基準比對。
#
# 用法：sh llm/scripts/host/selftest_sim.sh [選項]
#   （不帶選項）    建置模擬版的 llm，跑自我測試，和基準比對
#   --update        跑完之後用這次的結果改寫基準檔（確認新結果是對的再用）；只接受跑完的
#                   結果（有摘要行、沒有 load failed），基準裡已接受的中止記錄會被拿掉
#   --update --accept-abort
#                   這次的自我測試提早中止（沒有摘要行）時，把它記錄成「已接受的中止」：
#                   中止原因與中止前的各區段寫進基準。只能在人審查過輸出、確認原因在上游
#                   之後使用，並在提交說明裡寫明；這次沒有中止時會拒絕
#   --keep-env      不清掉引擎會讀的 LLM_* 環境變數（見下面）；結果會註明，不能和 --update 合用
#   --image <路徑>  自我測試用的核心檔：目錄（預設 projects/kuda/cubin）、ops.cubin 或 ops.fatbin
#                   （預設的描述表模式不讀它，見下面的說明）
#   --image-fill    補齊模式：讀核心檔，核心檔缺少、但有 C 對應版本的核心補上（見下面的說明）
#   --image-strict  嚴格模式：讀核心檔，核心檔裡沒有的核心就是沒有（不補齊；也會清掉繼承來的
#                   KUDA_SIM_FILL_TWINS）
#                   兩者都不加是描述表模式（預設）；--image-fill 與 --image-strict 只能選一個
#   --tree <目錄>   拿另一份 projects 檢出（例如同一個上游 commit 的乾淨上游樹）來建置與
#                   執行，用這裡的主機腳本與模擬接合層，和這裡的基準比對；用來分辨新的
#                   失敗項目是上游在這台主機上的差異，還是 fork 的退步（不能和 --update 合用）
#   --baseline <檔> 改用另一個基準檔（預設是同目錄的 selftest_sim.baseline）
#   --log <檔>      測試用：不建置也不執行，直接拿這份自我測試的輸出和基準比對
#   --selftest      驗證比對邏輯本身：用合成的輸出與基準（暫存目錄）跑各種會失敗與會通過的情況
#   -h, --help      顯示這段說明
#
# 比對規則（DESIGN 1.4）：
#   1. 輸出裡一定要有「selftest: N passed, M failed」這一行；
#   2. N 不得少於基準記錄的通過項數，M 不得多於基準記錄的失敗項數；
#   3. 這次失敗的項目必須是基準失敗項目的子集（不能有新的失敗），而且每個失敗鍵出現的
#      次數不得多於基準記錄的次數；
#   4. 基準記錄的每個區段（「== ... ==」標題，數字換成 #）都要出現，通過數不得變少；
#      基準裡沒有的新區段只列為「資訊」；
#   5. 含「[PASS]」／「[FAIL]」的行數必須等於摘要行的 N／M；看起來是失敗（含「[FAIL]」
#      或單字 FAIL）卻不是「  [FAIL] <檢查名稱>」格式、整理不出鍵的行一律算失敗；
#   6. 輸出裡出現「load failed」一律算失敗；程式被訊號中止也算失敗。
#   基準裡失敗、這次卻通過的項目只列為「資訊」，並提示可以用 --update 更新基準。
#   失敗項目的鍵是「<區段標題> :: <檢查名稱>」，兩者裡的數字都換成 #；同名的區段合併計數。
#   出現新的失敗項目或通過數變少時，會印出怎麼分辨上游造成的差異與 fork 退步的步驟。
#   這個比對刻意不檢查的兩件事（已知的限制）：
#   a. 失敗鍵不含位置（數字都換成 #），只比對每個鍵的次數：已知的失敗換到同一個鍵的另一個
#      位置（例如原本通過的 token pos 3 改成失敗、原本失敗的 token pos 7 改成通過），次數
#      不變時不會被發現；
#   b. 不記錄已知失敗項目的數值（max_diff 等）：已知的失敗在數值上變得更糟也不會被發現。
#   原因：有幾個已知的失敗只差在捨入誤差，會隨編譯器與主機換位置，記錄位置或數值會讓基準
#   時好時壞；通過的檢查已經由引擎自己的容許誤差判定。
#
# 已接受的中止（基準裡最多一行「abort <原因>」，只由 --update --accept-abort 寫入）：
#   原因是：模型載入失敗時「load failed: <模型檔>; kernels not supplied: <補不上的核心，排序>」
#   （核心取自引擎的 needs kernel 行與接合層的 not filled 行）；其他中止時是最後一行
#   「llm: ...」診斷（數字換成 #、路徑只留檔名）。中止的位置是基準裡最後一個區段。
#   有這筆記錄時：這次必須在同一個區段之後、因同樣的原因中止；中止前的區段照規則 3、4、5
#   比對，摘要行的規則（1、2 與行數核對）不用；通過時印出「已接受的例外：<原因>」。
#   這次跑完了（有摘要行），或中止的原因、位置不同，都算失敗：已接受的例外不再相符，要審查。
#   跑完了的話用 --update 重新記錄基準（上游修好之後，閘門就這樣重新生效）；還是中止、只是
#   原因或位置不同的話，確認原因在上游之後用 --update --accept-abort 重新記錄。
#
# 環境變數 LLM_*：引擎與命令列程式會讀一些 LLM_* 環境變數（例如 LLM_PB、LLM_SPEC_*），
#   它們會改變自我測試實際執行的內容。執行前會掃描受測那份樹的 llm/libs 與 llm/bin 原始碼
#   裡的 getenv("LLM_...")，清掉其中有設定的變數，並用一行「注意」列出來；--keep-env 保留它們。
#
# 三種模式（基準檔會記錄產生它的模式）：
# 描述表模式 ops（預設）：執行 llm 時設 LLM_SIM_OPS=1。引擎不讀核心檔，改載入
#   ops/sim_kernels.c 的 C 描述表（kuda_sim_module_ops），也就是上游
#   llm/scripts/run_sim_selftest.sh 在 LLM_SIM_OPS=1 時的做法。模擬器只執行得了有 C 對應
#   版本的核心；上游提交的預建核心檔（kuda/cubin/ops.cubin，sm_87）可能缺少最新的核心，
#   也可能含有沒有 C 對應版本的核心（引擎找得到它、啟動時模擬器卻找不到，自我測試就中止）。
#   描述表模式兩種情況都不會發生，引擎看到的核心就是模擬器跑得動的核心。上游的自我測試
#   有幾項只在 LLM_SIM_OPS 設定時才檢查。
# 補齊模式 fill（--image-fill）：讀核心檔，執行 llm 時設 KUDA_SIM_FILL_TWINS=1。主機的模擬
#   接合層（kuda/backends/sim_host/sim_image_host.c）在這個模式下會把核心檔缺少、但有 C
#   對應版本的核心補進模組的核心表（上限 KUDA_MAX_KERNELS，上游 kuda/libs/kuda/src/internal.h），
#   參數版面和核心本身對描述表模組的做法相同。腳本會列出核心檔缺少的核心。
#   另外設 KUDA_SIM_DROP_UNTWINNED=1：核心檔裡有、但沒有 C 對應版本的核心（模擬器跑不動，
#   留著的話第一次發射就會讓自我測試中止）從模組拿掉，引擎改走缺少這個核心時的退路；
#   腳本會列出這些核心，它們在這個模式下沒有被檢查到。
#   模擬自我測試裡只有這個模式讓引擎對著上游提交的核心檔查核心名稱與參數版面。
#   只有主機接合層有補齊模式：設了 HOST_SIM_IMAGE=bsp（targets.sh 改用機器 BSP 的 image.c）
#   時沒有作用（會提示）。
# 嚴格模式 strict（--image-strict）：讀核心檔，不補齊。
#
# 基準檔格式（--update 產生；# 開頭是註解）：
#   passed <N>                通過項數
#   failed <M>                失敗項數
#   section <通過> <失敗> <區段標題>   依出現順序
#   fail <次數> <鍵>          已知的失敗鍵與出現次數，依字典序（舊格式「fail <鍵>」不檢查次數）
#   abort <原因>              已接受的中止（最多一行）
#
# 結束碼：0 通過；1 退步（或拒絕用有問題的結果更新基準）；2 用法錯誤或基準檔有問題；
#         3 建置失敗；4 缺少前置條件（system 目錄或核心檔不存在）。
#
# 環境變數：CC（預設 cc）、HOST_OPT（預設 -O2）、CFLAGS_EXTRA、EWOKOS_SYS、
#           OUT_DIR（建置與執行的目錄，預設 projects/llm/build/selftest_sim）、
#           KUDA_SIM_FILL_TWINS、KUDA_SIM_DROP_UNTWINNED（由這支腳本設定：補齊模式 1，其他模式清掉）、
#           LLM_*（執行 llm 前清掉，見上面；--keep-env 保留；描述表模式另外設 LLM_SIM_OPS=1）。
# 自我測試會在目前目錄寫暫存的 GGUF，所以一律在 $OUT_DIR/run 裡執行，不會寫進程式碼庫。

set -u
HOST_DIR=$(cd "$(dirname "$0")" && pwd)
PROJS=$(cd "$HOST_DIR/../../.." && pwd)
. "$HOST_DIR/targets.sh" || exit 2

usage() {
    sed -n '2,/^$/s/^# \{0,1\}//p' "$HOST_DIR/selftest_sim.sh"
}

# ---- --selftest: the comparator against synthetic logs (no build, no run) ----
selftest() {
    W=$(mktemp -d "${TMPDIR:-/tmp}/selftest_sim.XXXXXX") || exit 2
    trap 'rm -rf "$W"' EXIT
    cat > "$W/base.log" <<'EOF_LOG'
== famA F32: famA embd=256 L=2 heads=4/2 ==
  [PASS] logits pos 0 vs double ref         max_diff=1.000e-06 (tol 2.0e-03)
  [PASS] logits pos 1 vs double ref         max_diff=1.000e-06 (tol 2.0e-03)
  [PASS] greedy generate~=logits argmax
== famB F32: famB embd=256 L=8 heads=2/2 ==
  [FAIL] logits pos 0 vs double ref         max_diff=1.729e+00 (tol 2.0e-03)
  [FAIL] logits pos 1 vs double ref         max_diff=1.999e+00 (tol 2.0e-03)
  [PASS] batch==incr pos 1                  max_diff=0.000e+00 (tol 1.0e-05)
  [FAIL] token pos 3 vs ref argmax
selftest: 4 passed, 3 failed
EOF_LOG
    SPASS=0
    SFAIL=0
    run() { # <expected rc> <description> <log> [grep pattern that must appear]
        OUT_DIR="$W/o" sh "$HOST_DIR/selftest_sim.sh" --baseline "${RB:-$W/baseline}" --log "$3" > "$W/out" 2>&1
        rc=$?
        if [ "$rc" = "$1" ] && { [ -z "${4:-}" ] || grep -q "$4" "$W/out"; }; then
            SPASS=$((SPASS + 1)); echo "  通過  $2（結束碼 ${rc}）"
        else
            SFAIL=$((SFAIL + 1)); echo "  失敗  $2（預期結束碼 ${1}，實際 ${rc}）"; sed 's/^/        /' "$W/out"
        fi
    }
    # mutate <name> <awk program> [source log]: derive a doctored log (default from base.log)
    mutate() { awk "$2" "${3:-$W/base.log}" > "$W/$1.log"; }
    # check <description> <command...>: one case decided by the command's status
    check() {
        d=$1; shift
        if "$@"; then
            SPASS=$((SPASS + 1)); echo "  通過  $d"
        else
            SFAIL=$((SFAIL + 1)); echo "  失敗  $d"; sed 's/^/        /' "$W/out"
        fi
    }
    # st <args...>: the script on canned logs, output in $W/out, status in $rc
    st() { OUT_DIR="$W/o" sh "$HOST_DIR/selftest_sim.sh" "$@" > "$W/out" 2>&1; rc=$?; }

    if OUT_DIR="$W/o" sh "$HOST_DIR/selftest_sim.sh" --update --baseline "$W/baseline" --log "$W/base.log" > "$W/out" 2>&1 \
            && grep -q '^passed 4$' "$W/baseline" && grep -q '^failed 3$' "$W/baseline" \
            && [ "$(grep -c '^fail ' "$W/baseline")" = 2 ] && grep -q '^fail 2 famB F32: .* :: logits pos # vs double ref$' "$W/baseline" \
            && [ "$(grep -c '^section ' "$W/baseline")" = 2 ] && grep -q '^section 1 3 famB F32: famB embd=# L=# heads=#/#$' "$W/baseline"; then
        SPASS=$((SPASS + 1)); echo "  通過  --update 產生基準（passed 4、failed 3、2 個失敗鍵與次數、2 個區段）"
    else
        SFAIL=$((SFAIL + 1)); echo "  失敗  --update 產生基準"; sed 's/^/        /' "$W/out" "$W/baseline" 2>/dev/null
    fi
    check "--update 在基準開頭寫明比對不會發現的情況（位置、數值）" eval 'grep -q "^# 比對不會發現的情況" "$W/baseline" && grep -q "^#   - 失敗鍵不含位置" "$W/baseline" && grep -q "^#   - 不記錄已知失敗的數值" "$W/baseline"'
    run 0 "和基準相同" "$W/base.log"
    mutate newkey '/greedy generate/ { sub(/PASS/, "FAIL") } /^selftest:/ { $0 = "selftest: 3 passed, 4 failed" } { print }'
    run 1 "新的失敗項目（通過數也少了）" "$W/newkey.log" "基準裡沒有的失敗項目"
    mutate swap '/famA/ { a = 1 } /famB/ { a = 0 } a && /logits pos 1/ { sub(/PASS/, "FAIL") } !a && /logits pos 1/ { sub(/FAIL/, "PASS") } { print }'
    run 1 "新的失敗項目（通過數不變）" "$W/swap.log" "基準裡沒有的失敗項目"
    mutate nosum '!/^selftest:/'
    run 1 "沒有摘要行" "$W/nosum.log" "摘要行"
    mutate loadfail '/^== famB/ { print "load failed: llm_selftest_famB.gguf"; next } { print }'
    run 1 "出現 load failed" "$W/loadfail.log" "load failed"
    mutate fewer '/^selftest:/ { $0 = "selftest: 3 passed, 3 failed" } { print }'
    run 1 "通過數少於基準" "$W/fewer.log" "少於基準"
    mutate better '/token pos 3/ { sub(/FAIL/, "PASS") } /^selftest:/ { $0 = "selftest: 5 passed, 2 failed" } { print }'
    run 0 "原本失敗的項目通過了（只列資訊）" "$W/better.log" "資訊.*--update"
    mutate renum '{ sub(/logits pos 0 vs double ref/, "logits pos 5 vs double ref") } { print }'
    run 0 "只有數字不同的失敗項目算同一個鍵" "$W/renum.log"
    cp "$W/baseline" "$W/baseline.keep"
    OUT_DIR="$W/o" sh "$HOST_DIR/selftest_sim.sh" --update --baseline "$W/baseline" --log "$W/nosum.log" > "$W/out" 2>&1
    rc=$?
    if [ "$rc" = 1 ] && cmp -s "$W/baseline" "$W/baseline.keep" && grep -q -- '--update --accept-abort' "$W/out" \
            && grep -q '人審查' "$W/out"; then
        SPASS=$((SPASS + 1)); echo "  通過  提早中止的結果不能拿來 --update（結束碼 1，基準沒動，指向 --accept-abort 與人工審查）"
    else
        SFAIL=$((SFAIL + 1)); echo "  失敗  提早中止的結果不能拿來 --update（結束碼 ${rc}）"; sed 's/^/        /' "$W/out"
    fi
    run 1 "新的失敗項目時印出分辨上游差異與 fork 退步的步驟" "$W/newkey.log" "selftest_sim.sh --tree"
    mutate filled '/^== famA/ { print "kuda sim: KUDA_SIM_FILL_TWINS=1: image (sm_87) lacks kernels that have C twins; filled: k_new k_two" } { print }'
    run 0 "補齊模式：列出核心檔缺少、已補上的核心" "$W/filled.log" "已用 C 對應版本補上.*k_new k_two"
    if OUT_DIR="$W/o" sh "$HOST_DIR/selftest_sim.sh" --update --baseline "$W/b2" --log "$W/filled.log" > "$W/out" 2>&1 \
            && grep -q '^# 產生時的模式：unknown' "$W/b2" && grep -q '^# 核心檔缺少、由 C 對應版本補上的核心：k_new k_two$' "$W/b2"; then
        SPASS=$((SPASS + 1)); echo "  通過  --update 在基準開頭記錄模式與補上的核心"
    else
        SFAIL=$((SFAIL + 1)); echo "  失敗  --update 在基準開頭記錄模式與補上的核心"; sed 's/^/        /' "$W/out" "$W/b2" 2>/dev/null
    fi
    mutate full '/^== famB/ { print "kuda sim: KUDA_SIM_FILL_TWINS=1: not filled (kernel table full or invalid twin descriptor): k_late"; print "llm: famB needs kernel k_late, absent from ops.cubin"; print "load failed: llm_selftest_famB.gguf"; exit } { print }'
    run 1 "核心表已滿、補不上而載入失敗：說明原因" "$W/full.log" "格（KUDA_MAX_KERNELS"
    mutate absent '/^== famB/ { print "llm: famB needs kernel k_gone, absent from ops.cubin"; print "load failed: llm_selftest_famB.gguf"; exit } { print }'
    run 1 "缺少沒有 C 對應版本的核心而載入失敗" "$W/absent.log" "k_gone"
    OUT_DIR="$W/o" sh "$HOST_DIR/selftest_sim.sh" --tree "$W" --update > "$W/out" 2>&1
    rc=$?
    if [ "$rc" = 2 ]; then
        SPASS=$((SPASS + 1)); echo "  通過  --tree 不能和 --update 合用（結束碼 2）"
    else
        SFAIL=$((SFAIL + 1)); echo "  失敗  --tree 不能和 --update 合用（結束碼 ${rc}）"
    fi
    OUT_DIR="$W/o" sh "$HOST_DIR/selftest_sim.sh" --tree "$W" > "$W/out" 2>&1
    rc=$?
    if [ "$rc" = 2 ] && grep -q '不是 projects 目錄' "$W/out"; then
        SPASS=$((SPASS + 1)); echo "  通過  --tree 指向不是 projects 的目錄（結束碼 2）"
    else
        SFAIL=$((SFAIL + 1)); echo "  失敗  --tree 指向不是 projects 的目錄（結束碼 ${rc}）"
    fi

    # ---- stronger comparator (failed count, per-key counts, sections, line counts)
    mutate failup '/token pos 3/ { print; print "  [FAIL] token pos 4 vs ref argmax"; next } /^selftest:/ { $0 = "selftest: 4 passed, 4 failed" } { print }'
    run 1 "失敗項數多於基準" "$W/failup.log" "失敗項數 4 多於基準的 3"
    run 1 "已知失敗鍵的出現次數變多" "$W/failup.log" "出現次數變多"
    mutate unkfmt '/greedy generate/ { print; print "FAIL: famA kv reuse mismatch"; next } { print }'
    run 1 "看不懂格式的失敗行（FAIL: ...）" "$W/unkfmt.log" "看不懂的失敗行"
    mutate indent '/greedy generate/ { print; print "    [FAIL] famA odd indent"; next } /^selftest:/ { $0 = "selftest: 4 passed, 4 failed" } { print }'
    run 1 "看不懂格式的失敗行（縮排不同的 [FAIL]）" "$W/indent.log" "看不懂的失敗行"
    mutate miscount '/^selftest:/ { $0 = "selftest: 5 passed, 3 failed" } { print }'
    run 1 "檢查結果行數和摘要行對不起來" "$W/miscount.log" "對不起來"
    mutate secgone '/^== famA/ { skip = 1; next } /^== famB/ { skip = 0; print; print "  [PASS] x1"; print "  [PASS] x2"; print "  [PASS] x3"; next } skip { next } { print }'
    run 1 "基準記錄的區段不見了（總通過數不變）" "$W/secgone.log" "（不見了）famA"
    mutate secless '/^== famB/ { print; print "  [PASS] greedy generate~=logits argmax"; next } /^== famA/ { a = 1 } a && /greedy/ { a = 0; next } { print }'
    run 1 "區段的通過數變少（總通過數不變）" "$W/secless.log" "（通過數變少）famA"
    mutate secnew '/^selftest:/ { print "== famZ new 1 =="; print "  [PASS] z check"; print "selftest: 5 passed, 3 failed"; next } { print }'
    run 0 "新的區段只列為資訊" "$W/secnew.log" "新區段"

    # ---- accepted abort (--update --accept-abort)
    mutate abort '/^selftest:/ { print "llm: famC needs kernel k_late, absent from /x/y/ops.cubin"; print "load failed: llm_selftest_famC.gguf"; print "---- stderr ----"; print "kuda sim: KUDA_SIM_FILL_TWINS=1: not filled (kernel table full or invalid twin descriptor): k_late k_other"; exit } { print }'
    run 1 "提早中止、基準沒有記錄：失敗並指向 --tree 與 --update --accept-abort" "$W/abort.log" "update --accept-abort"
    cp "$W/baseline" "$W/ba"
    st --update --accept-abort --baseline "$W/ba" --log "$W/abort.log"
    check "--update --accept-abort 記錄中止原因（模型檔與補不上的核心）" eval '[ "$rc" = 0 ] && grep -q "^abort load failed: llm_selftest_famC.gguf; kernels not supplied: k_late k_other$" "$W/ba" && [ "$(grep -c "^abort " "$W/ba")" = 1 ]'
    RB=$W/ba
    run 0 "已接受的中止：同樣原因、同樣位置" "$W/abort.log" "^已接受的例外：load failed: llm_selftest_famC.gguf; kernels not supplied: k_late k_other$"
    mutate abortk '{ sub(/k_late k_other$/, "k_late k_third") } { print }' "$W/abort.log"
    run 1 "已接受的中止，但原因不同（補不上的核心變了）" "$W/abortk.log" "已接受的例外不再相符（中止的原因不同"
    check "原因不同：重新記錄要用 --update --accept-abort（先確認是上游造成的）" grep -q '上游造成的.*再用 --update --accept-abort 重新記錄' "$W/out"
    mutate aborte '/^llm: famC/ { print "llm: famC verify step of 8 tokens > 4"; exit } { print }' "$W/abort.log"
    run 1 "已接受的中止，但原因不同（換成引擎中止）" "$W/aborte.log" "已接受的例外不再相符"
    run 1 "已接受的中止，但這次跑完了（上游修好了）" "$W/base.log" "已接受的例外不再相符（這次自我測試跑完了.*--update"
    check "跑完了：重新記錄只用 --update（不提 --accept-abort）" eval 'grep -q "再用 --update 重新記錄（sh .*selftest_sim.sh --update）" "$W/out" && ! grep -q "accept-abort" "$W/out"'
    mutate abortreg '/greedy generate/ { sub(/PASS/, "FAIL") } { print }' "$W/abort.log"
    run 1 "已接受的中止，但中止前的區段退步了" "$W/abortreg.log" "基準裡沒有的失敗項目"
    mutate abortearly '/^== famB/ { s = 1 } s && /^llm: famC/ { s = 0 } s { next } { print }' "$W/abort.log"
    run 1 "已接受的中止，但中止在別的區段" "$W/abortearly.log" "中止的位置不同"
    check "位置不同：重新記錄要用 --update --accept-abort" grep -q '中止的位置不同.*再用 --update --accept-abort 重新記錄' "$W/out"
    RB=
    mutate abortn '/^selftest:/ { print "llm: famC verify step of 8 tokens > 4"; exit } { print }'
    cp "$W/baseline" "$W/bn"
    st --update --accept-abort --baseline "$W/bn" --log "$W/abortn.log"
    check "--update --accept-abort 記錄引擎中止的診斷行（數字換成 #）" eval '[ "$rc" = 0 ] && grep -q "^abort llm: famC verify step of # tokens > #$" "$W/bn"'
    mutate abortn2 '{ sub(/of 8 tokens/, "of 9 tokens") } { print }' "$W/abortn.log"
    RB=$W/bn
    run 0 "已接受的引擎中止：只有數字不同算同一個原因" "$W/abortn2.log" "^已接受的例外：llm: famC verify step of # tokens > #$"
    RB=
    cp "$W/baseline" "$W/bc"
    st --update --accept-abort --baseline "$W/bc" --log "$W/base.log"
    check "--update --accept-abort 拒絕跑完的結果（結束碼 1，基準沒動）" eval '[ "$rc" = 1 ] && cmp -s "$W/bc" "$W/baseline"'
    st --update --baseline "$W/ba" --log "$W/base.log"
    check "--update 用跑完的結果重新記錄時拿掉中止記錄" eval '[ "$rc" = 0 ] && ! grep -q "^abort" "$W/ba"'
    st --accept-abort --baseline "$W/baseline" --log "$W/abort.log"
    check "--accept-abort 不和 --update 一起用（結束碼 2）" eval '[ "$rc" = 2 ]'
    st --update --keep-env --baseline "$W/bc" --log "$W/base.log"
    check "--keep-env 不能和 --update 一起用（結束碼 2）" eval '[ "$rc" = 2 ]'
    st --image-fill --image-strict --baseline "$W/baseline" --log "$W/base.log"
    check "--image-fill 與 --image-strict 只能選一個（結束碼 2）" eval '[ "$rc" = 2 ]'
    st --keep-env --baseline "$W/baseline" --log "$W/base.log"
    check "--keep-env 的比對結果會註明" eval '[ "$rc" = 0 ] && grep -q "^結果：通過（沒有退步；--keep-env" "$W/out"'
    printf 'abort a\nabort b\n' >> "$W/bc"
    RB=$W/bc
    run 2 "基準檔有兩行 abort" "$W/base.log"
    RB=
    echo "garbage line" >> "$W/baseline"
    run 2 "基準檔格式不對" "$W/base.log"
    echo
    echo "自我測試：通過 ${SPASS}、失敗 $SFAIL"
    [ "$SFAIL" -eq 0 ]
}

UPDATE=0
IMAGE=$HOST_KUDA/cubin
IMAGE_SET=0
BASELINE=$HOST_DIR/selftest_sim.baseline
LOG=
SIMMODE=
TREE=
ACCEPT_ABORT=0
KEEP_ENV=0
while [ $# -gt 0 ]; do
    case $1 in
        --update) UPDATE=1 ;;
        --accept-abort) ACCEPT_ABORT=1 ;;
        --keep-env) KEEP_ENV=1 ;;
        --image-fill|--image-strict)
            _m=${1#--image-}
            if [ -n "$SIMMODE" ] && [ "$SIMMODE" != "$_m" ]; then
                echo "selftest_sim：--image-fill 與 --image-strict 只能選一個" >&2
                exit 2
            fi
            SIMMODE=$_m
            ;;
        --image|--baseline|--log|--tree)
            if [ $# -lt 2 ] || [ -z "$2" ]; then
                echo "selftest_sim：$1 後面要接一個路徑" >&2
                exit 2
            fi
            case $1 in
                --image) IMAGE=$2; IMAGE_SET=1 ;;
                --baseline) BASELINE=$2 ;;
                --log) LOG=$2 ;;
                --tree) TREE=$2 ;;
            esac
            shift
            ;;
        --selftest)
            echo "== selftest_sim.sh 自我測試（合成的輸出，不建置也不執行 llm）"
            selftest
            exit $?
            ;;
        -h|--help) usage; exit 0 ;;
        *)
            echo "selftest_sim：不認得的參數「$1」（用 --help 看用法）" >&2
            exit 2
            ;;
    esac
    shift
done
SIMMODE=${SIMMODE:-ops}
case $SIMMODE in
    fill) MODE_ARG=" --image-fill" ;;
    strict) MODE_ARG=" --image-strict" ;;
    *) MODE_ARG= ;;
esac
# Kernel table size of the module (upstream internal.h), for the messages.
KMAX=$(sed -n 's/^#define[ \t]*KUDA_MAX_KERNELS[ \t]*\([0-9][0-9]*\).*/\1/p' \
    "$HOST_KUDA/libs/kuda/src/internal.h" 2>/dev/null | head -n 1)
KMAX=${KMAX:-?}
if [ "$ACCEPT_ABORT" = 1 ] && [ "$UPDATE" = 0 ]; then
    echo "selftest_sim：--accept-abort 只能和 --update 一起用（sh $HOST_DIR/selftest_sim.sh --update --accept-abort）" >&2
    exit 2
fi
if [ "$KEEP_ENV" = 1 ] && [ "$UPDATE" = 1 ]; then
    echo "selftest_sim：--keep-env 不能和 --update 一起用：基準必須在清掉 LLM_* 環境變數的情況下產生" >&2
    exit 2
fi

OUT_DIR=${OUT_DIR:-$HOST_LLM/build/selftest_sim}
mkdir -p "$OUT_DIR" || exit 2
OUT_DIR=$(cd "$OUT_DIR" && pwd)
case $BASELINE in /*) ;; *) BASELINE=$(pwd)/$BASELINE ;; esac

# ---- --tree：在另一份檢出上跑（這裡的主機腳本與接合層，這裡的基準）---------------
if [ -n "$TREE" ]; then
    if [ "$UPDATE" = 1 ] || [ -n "$LOG" ]; then
        echo "selftest_sim：--tree 不能和 --update 或 --log 一起用" >&2
        exit 2
    fi
    if [ ! -d "$TREE/kuda" ] || [ ! -d "$TREE/llm" ]; then
        echo "selftest_sim：--tree 指定的不是 projects 目錄（要含 kuda/ 與 llm/）：$TREE" >&2
        exit 2
    fi
    TREE=$(cd "$TREE" && pwd)
    if [ "$TREE" = "$HOST_PROJS" ]; then
        echo "selftest_sim：--tree 指向這份檢出本身；直接執行就好" >&2
        exit 2
    fi
    host_require_sys || exit 4
    TW=$OUT_DIR/tree
    echo "== 複製 $TREE 的 kuda/ 與 llm/ 到 $TW（加上這裡的主機腳本與模擬接合層）"
    rm -rf "$TW" "$OUT_DIR/tree_out"
    mkdir -p "$TW" || exit 2
    cp -R "$TREE/kuda" "$TREE/llm" "$TW/" || exit 2
    rm -rf "$TW/llm/build"
    mkdir -p "$TW/llm/scripts/host" "$TW/kuda/backends/sim_host" || exit 2
    for f in targets.sh build.sh selftest_sim.sh; do
        cp "$HOST_DIR/$f" "$TW/llm/scripts/host/$f" || exit 2
    done
    cp "$HOST_KUDA/backends/sim_host/sim_image_host.c" "$TW/kuda/backends/sim_host/" || exit 2
    set -- --baseline "$BASELINE"
    # shellcheck disable=SC2086
    [ -z "$MODE_ARG" ] || set -- "$@" $MODE_ARG
    [ "$KEEP_ENV" = 0 ] || set -- "$@" --keep-env
    [ "$IMAGE_SET" = 0 ] || set -- "$@" --image "$(cd "$(dirname "$IMAGE")" && pwd)/$(basename "$IMAGE")"
    SELFTEST_SIM_TREE_RUN=1 OUT_DIR=$OUT_DIR/tree_out EWOKOS_SYS=$HOST_SYS \
        sh "$TW/llm/scripts/host/selftest_sim.sh" "$@"
    rc=$?
    echo "（以上是 $TREE 的結果：原始碼與核心檔來自那份檢出，主機腳本、模擬接合層與基準來自 $HOST_PROJS）"
    exit $rc
fi

# The fill mode lives in the host glue only; targets.sh links the machine BSP
# parser instead only when HOST_SIM_IMAGE=bsp asks for it (HOST_SIM_IMAGE_KIND).
# The descriptor mode does not parse an image at all (LLM_SIM_OPS=1 makes the
# engine load kuda_sim_module_ops), so the parser does not matter there.
GLUE=0
[ "${HOST_SIM_IMAGE_KIND:-}" = glue ] && GLUE=1
FILL=0
if [ "$SIMMODE" = ops ]; then
    MODE=ops
    MODE_NOTE="ops（描述表模式：LLM_SIM_OPS=1，引擎載入 ops/sim_kernels.c 的 C 對應版本，不讀核心檔）"
elif [ "$SIMMODE" = fill ] && [ "$GLUE" = 1 ]; then
    FILL=1
    MODE=fill
    MODE_NOTE="fill（補齊模式：KUDA_SIM_FILL_TWINS=1、KUDA_SIM_DROP_UNTWINNED=1）"
elif [ "$SIMMODE" = fill ]; then
    FILL=1
    MODE=strict
    MODE_NOTE="strict（HOST_SIM_IMAGE=bsp：用的是機器 BSP 的 image.c，沒有補齊模式）"
else
    MODE=strict
    MODE_NOTE="strict（嚴格模式：--image-strict）"
fi

# ---- 1. 取得自我測試的輸出 ----------------------------------------------------
RC=0
ENV_SET=
FROM_LOG=0
if [ -n "$LOG" ]; then
    FROM_LOG=1
    if [ ! -f "$LOG" ]; then
        echo "selftest_sim：找不到 --log 指定的檔案：$LOG" >&2
        exit 2
    fi
    echo "== 比對指定的輸出：$LOG"
else
    host_require_sys || exit 4
    if [ ! -e "$IMAGE" ]; then
        echo "selftest_sim：找不到核心檔：$IMAGE" >&2
        exit 4
    fi
    IMAGE=$(cd "$(dirname "$IMAGE")" && pwd)/$(basename "$IMAGE")

    echo "== 建置模擬版 llm（${CC}，${HOST_OPT}）→ $OUT_DIR/llm"
    if ! OUT_DIR=$OUT_DIR sh "$HOST_DIR/build.sh" sim llm > "$OUT_DIR/build.log" 2>&1; then
        echo "selftest_sim：建置失敗，完整紀錄在 $OUT_DIR/build.log" >&2
        grep -i "error\|undefined" "$OUT_DIR/build.log" | head -8 | sed 's/^/    /' >&2
        exit 3
    fi

    if [ "$FILL" = 1 ] && [ "$GLUE" = 0 ]; then
        echo "  注意  因為設了 HOST_SIM_IMAGE=bsp，這次連結的是機器 BSP 的 image.c（$HOST_ORIN_BSP），"
        echo "        補齊模式只存在於主機接合層 kuda/backends/sim_host/sim_image_host.c，所以這次等於嚴格模式"
        echo "        （不設 HOST_SIM_IMAGE 就用主機接合層）。"
    fi
    # Fill mode also leaves out the image kernels without a C twin
    # (KUDA_SIM_DROP_UNTWINNED, sim_image_host.c): the sim cannot run them,
    # so kept in the module their first launch would stop the selftest.
    if [ "$FILL" = 1 ] && [ "$GLUE" = 1 ]; then
        KUDA_SIM_FILL_TWINS=1
        KUDA_SIM_DROP_UNTWINNED=1
        export KUDA_SIM_FILL_TWINS KUDA_SIM_DROP_UNTWINNED
    else
        unset KUDA_SIM_FILL_TWINS KUDA_SIM_DROP_UNTWINNED
    fi
    # LLM_* knobs the engine and the CLI of the tree under test read: derived
    # from their sources (getenv("LLM_...")), never from a fixed list.
    ENV_NAMES=$(find "$HOST_LLM/libs" "$HOST_LLM/bin" -type f \( -name '*.c' -o -name '*.h' \) \
            -exec cat {} + 2>/dev/null | awk '{
        s = $0
        while (match(s, /getenv[ \t]*\([ \t]*"LLM_[A-Za-z0-9_]*"/)) {
            m = substr(s, RSTART, RLENGTH); s = substr(s, RSTART + RLENGTH)
            sub(/^[^"]*"/, "", m); sub(/"$/, "", m); print m
        } }' | LC_ALL=C sort -u)
    for n in $ENV_NAMES; do
        eval "isset=\${$n+1}"
        [ -n "$isset" ] || continue
        ENV_SET="$ENV_SET $n"
        [ "$KEEP_ENV" = 1 ] || unset "$n"
    done
    ENV_SET=${ENV_SET# }
    if [ "$KEEP_ENV" = 1 ]; then
        echo "  注意  --keep-env：沒有清掉引擎會讀的 LLM_* 環境變數；有設定的：${ENV_SET:-（無）}（這次的結果不能拿來當基準）"
    elif [ -n "$ENV_SET" ]; then
        echo "  注意  已清掉這些會改變自我測試內容的環境變數（引擎或命令列程式會讀）：$ENV_SET（要保留請加 --keep-env）"
    fi
    # Set after the LLM_* sweep above, which would otherwise clear it.  The
    # image modes always clear it, also with --keep-env: an inherited
    # LLM_SIM_OPS would make the engine load the descriptor table instead of
    # the image while the mode line says fill or strict.
    if [ "$MODE" = ops ]; then
        LLM_SIM_OPS=1
        export LLM_SIM_OPS
    elif [ -n "${LLM_SIM_OPS+1}" ]; then
        unset LLM_SIM_OPS
        [ "$KEEP_ENV" = 0 ] || echo "  注意  --keep-env 也不保留 LLM_SIM_OPS：$MODE 模式要讀核心檔（已清掉）"
    fi
    echo "== 執行 llm --selftest $IMAGE（目錄 $OUT_DIR/run；模式 $MODE_NOTE）"
    mkdir -p "$OUT_DIR/run" || exit 2
    rm -f "$OUT_DIR/run"/llm_selftest_*.gguf
    LOG=$OUT_DIR/selftest.log
    # stdout (block-buffered into the file) and stderr (unbuffered: the
    # glue's fill notice, engine errors) go to separate files, so a stderr
    # line can never land inside a check line; stderr is appended after.
    (cd "$OUT_DIR/run" && "$OUT_DIR/llm" --selftest "$IMAGE") > "$LOG" 2> "$OUT_DIR/stderr.log"
    RC=$?
    if [ -s "$OUT_DIR/stderr.log" ]; then
        { echo "---- stderr ----"; cat "$OUT_DIR/stderr.log"; } >> "$LOG"
    fi
    unset KUDA_SIM_FILL_TWINS KUDA_SIM_DROP_UNTWINNED
    [ "$MODE" != ops ] || unset LLM_SIM_OPS
    echo "   輸出存在 $LOG（結束碼 $RC）"
fi
[ "$FROM_LOG" = 0 ] || { MODE=unknown; MODE_NOTE="unknown（不明：結果取自 --log 指定的輸出）"; }

# Kernels the glue filled / could not fill (its one-line stderr notice, once
# per module load) and kernels the engine reported missing.
FILLED=$(awk '/^kuda sim: KUDA_SIM_FILL_TWINS=1: / {
    n = split($0, seg, ";")
    for (i = 1; i <= n; i++) {
        s = seg[i]
        if (s ~ /not filled/) continue
        if ((k = index(s, "filled:")) > 0) print substr(s, k + 7)
    } }' "$LOG" | tr ' ' '\n' | sed '/^$/d' | LC_ALL=C sort -u | tr '\n' ' ' | sed 's/ $//')
UNFILLED=$(awk '/^kuda sim: KUDA_SIM_FILL_TWINS=1: / {
    n = split($0, seg, ";")
    for (i = 1; i <= n; i++) if (seg[i] ~ /not filled/) { s = seg[i]; sub(/^.*: /, "", s); print s }
    }' "$LOG" | tr ' ' '\n' | sed '/^$/d' | LC_ALL=C sort -u | tr '\n' ' ' | sed 's/ $//')
DROPPED=$(awk '/^kuda sim: KUDA_SIM_DROP_UNTWINNED=1: / {
    s = $0; sub(/^.*left out of the module:/, "", s); print s }' "$LOG" \
    | tr ' ' '\n' | sed '/^$/d' | LC_ALL=C sort -u | tr '\n' ' ' | sed 's/ $//')
ABSENT=$(sed -n 's/.*needs kernel \([A-Za-z0-9_]*\), absent from.*/\1/p' "$LOG" | LC_ALL=C sort -u | tr '\n' ' ' | sed 's/ $//')
if [ -n "$FILLED" ]; then
    echo "  注意  核心檔缺少這些核心，已用 C 對應版本補上（補齊模式）：$FILLED"
fi
if [ -n "$DROPPED" ]; then
    echo "  注意  核心檔裡有、但沒有 C 對應版本的核心，模擬器跑不動，已從模組拿掉（引擎改走缺少這個核心時的退路，所以這些核心沒有被檢查到）：$DROPPED"
fi
if [ -n "$UNFILLED" ]; then
    echo "  注意  核心檔缺少這些核心，但補不上（核心表已滿：上限 KUDA_MAX_KERNELS＝$KMAX，或對應版本的描述不合法）：$UNFILLED"
fi

# ---- 2. 從輸出整理出摘要、區段與失敗項目的鍵 ------------------------------------
# Key = "<section header> :: <check label>", numbers replaced by '#'.  A
# "number" is a digit run (with optional fraction/exponent) that does not
# continue a word, so names like F32, Q4_K or gemma4 stay intact.  Section
# names are normalised the same way.
norm_numbers() {
    sed -E -e ':a' -e 's/(^|[^A-Za-z0-9_#.])[0-9]+([.][0-9]+)?([eE][-+]?[0-9]+)?/\1#/' -e 'ta'
}
# One tab-separated record per interesting line: S <section> (header),
# P/F <section> (a line containing [PASS]/[FAIL]), K <key> (a keyable
# "  [FAIL] " line), U <line> (FAIL-looking but not keyable).
PARSED=$OUT_DIR/parsed.txt
awk '
/^== .* ==$/ { sec = substr($0, 4, length($0) - 6); print "S\t" sec; next }
{
    s = (sec == "" ? "(no section)" : sec)
    p = index($0, "[PASS]") > 0
    f = index($0, "[FAIL]") > 0
    if (p) print "P\t" s
    if (f) print "F\t" s
    if (f || $0 ~ /(^|[^A-Za-z0-9_])FAIL([^A-Za-z0-9_]|$)/) {
        if (!p && $0 ~ /^  \[FAIL\] /) {
            l = substr($0, 10)
            sub(/ +max_diff=.*$/, "", l)
            sub(/ +$/, "", l)
            print "K\t" s " :: " l
        } else
            print "U\t" $0
    }
}' "$LOG" | norm_numbers > "$PARSED"

# Sections in order of first appearance: "<pass>\t<fail>\t<name>".
SECS=$OUT_DIR/sections.txt
awk -F '\t' '
$1 == "S" || $1 == "P" || $1 == "F" {
    if (!($2 in seen)) { seen[$2] = 1; order[++n] = $2; np[$2] = 0; nf[$2] = 0 }
    if ($1 == "P") np[$2]++
    if ($1 == "F") nf[$2]++
}
END { for (i = 1; i <= n; i++) print np[order[i]] "\t" nf[order[i]] "\t" order[i] }' "$PARSED" > "$SECS"
# Known-failure keys with their counts: "<count>\t<key>", sorted by key.
KEYS=$OUT_DIR/fail_keys.txt
sed -n 's/^K	//p' "$PARSED" | LC_ALL=C sort | awk '
$0 != prev { if (n) print n "\t" prev; prev = $0; n = 0 }
{ n++ }
END { if (n) print n "\t" prev }' > "$KEYS"
NP_LINES=$(grep -c '^P	' "$PARSED")
NF_LINES=$(grep -c '^F	' "$PARSED")
LASTSEC=$(sed -n 's/^S	//p' "$PARSED" | tail -n 1)
UNKEYED=$(sed -n 's/^U	//p' "$PARSED")

SUMMARY=$(grep -E '^selftest: [0-9]+ passed, [0-9]+ failed$' "$LOG" | tail -n 1)
NPASS=
NFAIL=
if [ -n "$SUMMARY" ]; then
    NPASS=$(echo "$SUMMARY" | sed -E 's/^selftest: ([0-9]+) passed.*/\1/')
    NFAIL=$(echo "$SUMMARY" | sed -E 's/.* ([0-9]+) failed$/\1/')
fi

# Reason of an early end (no summary line): for a model load failure the
# model file plus the kernels that could not be supplied; otherwise the last
# "llm: ..." diagnostic of stdout (the engine prints there), else of stderr,
# with numbers normalised and directories stripped.
REASON=
if [ -z "$SUMMARY" ]; then
    LFMODEL=$(sed -n 's/^.*load failed: *\([^ ]*\).*$/\1/p' "$LOG" | head -n 1)
    if [ -n "$LFMODEL" ]; then
        # shellcheck disable=SC2086
        MISSK=$(printf '%s\n' $ABSENT $UNFILLED | sed '/^$/d' | LC_ALL=C sort -u | tr '\n' ' ' | sed 's/ $//')
        REASON="load failed: $LFMODEL"
        [ -z "$MISSK" ] || REASON="$REASON; kernels not supplied: $MISSK"
    else
        REASON=$(awk '/^---- stderr ----$/ { err = 1; next }
            /^llm: / { if (err) e = $0; else o = $0 }
            END { print (o != "" ? o : e) }' "$LOG" |
            sed -E 's#(^|[ ="(])/([^ ]*/)?#\1#g' | norm_numbers)
        [ -n "$REASON" ] || REASON="(no llm: line)"
    fi
fi

BAD=0
problem() { BAD=1; echo "  失敗  $1"; }
# Re-arm advice: a completed run is recorded with --update; a run that still
# aborts (other reason or position) is refused by --update and needs a new
# reviewed --accept-abort record.
REARM_RUN="基準要重新審查，再用 --update 重新記錄（sh $HOST_DIR/selftest_sim.sh --update$MODE_ARG）"
REARM_ABORT="基準要重新審查：先確認新的中止是上游造成的（例如用 --tree <乾淨的上游檢出> 比對），再用 --update --accept-abort 重新記錄（sh $HOST_DIR/selftest_sim.sh --update --accept-abort$MODE_ARG）"

# ---- 3. 讀基準（比對時）---------------------------------------------------------
ABORT_REC=
if [ "$UPDATE" = 0 ]; then
    if [ ! -f "$BASELINE" ]; then
        echo "selftest_sim：找不到基準檔 $BASELINE（第一次請用 --update 產生）" >&2
        exit 2
    fi
    if ! awk '
    /^[ \t]*(#|$)/ { next }
    $1 == "passed" && NF == 2 && $2 ~ /^[0-9]+$/ { np++; next }
    $1 == "failed" && NF == 2 && $2 ~ /^[0-9]+$/ { next }
    $1 == "fail" && NF >= 2 { next }
    $1 == "section" && NF >= 4 && $2 ~ /^[0-9]+$/ && $3 ~ /^[0-9]+$/ { next }
    $1 == "abort" && NF >= 2 { na++; next }
    { print "  第 " NR " 行看不懂：" $0 > "/dev/stderr"; bad = 1 }
    END { exit (bad || np != 1 || na > 1) }' "$BASELINE"; then
        echo "selftest_sim：基準檔格式不對：$BASELINE（要剛好一行 passed <N>，abort 最多一行）" >&2
        exit 2
    fi
    BPASS=$(awk '$1 == "passed" { print $2 }' "$BASELINE")
    BFAIL=$(awk '$1 == "failed" { print $2 }' "$BASELINE")
    BKEYS=$OUT_DIR/baseline_keys.txt
    # "fail <count> <key>"; the old form "fail <key>" has no count ("-").
    # Keys never start with a bare number (numbers are '#').
    awk '$1 == "fail" {
        l = $0; sub(/^fail[ \t]+/, "", l)
        if ($2 ~ /^[0-9]+$/ && NF >= 3) { n = $2; sub(/^[0-9]+[ \t]+/, "", l) } else n = "-"
        print n "\t" l }' "$BASELINE" | LC_ALL=C sort -t '	' -k 2 > "$BKEYS"
    BSECS=$OUT_DIR/baseline_sections.txt
    awk '$1 == "section" { l = $0; sub(/^section[ \t]+[0-9]+[ \t]+[0-9]+[ \t]+/, "", l); print $2 "\t" $3 "\t" l }' \
        "$BASELINE" > "$BSECS"
    BLAST=$(sed -n '$s/^[0-9]*	[0-9]*	//p' "$BSECS")
    ABORT_REC=$(awk '$1 == "abort" { l = $0; sub(/^[ \t]*abort[ \t]+/, "", l); print l }' "$BASELINE")
fi

echo "== 檢查輸出"
if [ -n "$UNKEYED" ]; then
    problem "看不懂的失敗行（像是失敗，但不是「  [FAIL] <檢查名稱>」格式，整理不出鍵）："
    echo "$UNKEYED" | head -8 | sed 's/^/          /'
fi
if [ -n "$SUMMARY" ]; then
    if [ "$NP_LINES" != "$NPASS" ] || [ "$NF_LINES" != "$NFAIL" ]; then
        problem "含 [PASS]／[FAIL] 的檢查結果行數（通過 ${NP_LINES}、失敗 ${NF_LINES}）和摘要行（通過 ${NPASS}、失敗 ${NFAIL}）對不起來"
    fi
fi
ACCEPTED=0
ABORT_NEW=0
if [ -n "$ABORT_REC" ] && [ -z "$SUMMARY" ]; then
    # A recorded, reviewed abort: it must happen again, the same way.
    if [ "$REASON" != "$ABORT_REC" ]; then
        problem "已接受的例外不再相符（中止的原因不同：這次「${REASON}」，基準記錄的是「${ABORT_REC}」）：$REARM_ABORT"
    elif [ "$LASTSEC" != "$BLAST" ]; then
        problem "已接受的例外不再相符（中止的位置不同：這次停在區段「${LASTSEC:-（沒有區段）}」之後，基準記錄的是「${BLAST:-（沒有區段）}」之後）：$REARM_ABORT"
    else
        ACCEPTED=1
    fi
elif [ -n "$ABORT_REC" ]; then
    problem "已接受的例外不再相符（這次自我測試跑完了，有摘要行；基準記錄的中止「${ABORT_REC}」沒有再發生）：$REARM_RUN"
elif [ -z "$SUMMARY" ] && [ "$ACCEPT_ABORT" = 1 ]; then
    ACCEPTED=1
    echo "  注意  自我測試提早中止（--accept-abort）：$REASON；最後一個區段：${LASTSEC:-（沒有區段）}"
elif [ -z "$SUMMARY" ]; then
    ABORT_NEW=1
    problem "輸出裡沒有「selftest: N passed, M failed」摘要行（程式沒有跑完？）"
    echo "        原因：$REASON；中止在區段「${LASTSEC:-（沒有區段）}」之後"
fi
if [ "$ACCEPTED" = 0 ] && grep -q 'load failed' "$LOG"; then
    problem "輸出裡有「load failed」（模型載入失敗）："
    grep 'load failed' "$LOG" | head -3 | sed 's/^/          /'
    if [ -n "$ABSENT" ]; then
        echo "        原因：引擎需要的核心不在核心檔裡：$ABSENT"
        for k in $ABSENT; do
            case " $UNFILLED " in
                *" $k "*)
                    echo "        $k：補齊模式也補不上，因為核心檔已經用完模組核心表的 $KMAX 格（KUDA_MAX_KERNELS，"
                    echo "        上游的 kuda/libs/kuda/src/internal.h）。這不是 fork 的程式造成的；要等上游提高上限"
                    echo "        或更新核心檔，或改用描述表模式（不加 --image-fill、--image-strict）。"
                    echo "        處理方法見下面「怎麼處理提早中止的自我測試」。"
                    ;;
                *)
                    case " $FILLED " in
                        *" $k "*) ;;
                        *)
                            if [ "$MODE" = strict ]; then
                                echo "        $k：這次是嚴格模式；改用 --image-fill（補齊模式）或描述表模式（預設）可以用 C 對應版本補上有對應版本的核心。"
                            else
                                echo "        $k：ops/sim_kernels.c 裡也沒有這個核心的 C 對應版本。"
                            fi
                            ;;
                    esac
                    ;;
            esac
        done
    fi
fi
if [ "$RC" -ge 128 ]; then
    problem "llm 被訊號中止（結束碼 ${RC}）"
fi

# ---- 4a. --update：改寫基準 ---------------------------------------------------
if [ "$UPDATE" = 1 ]; then
    if [ "$ACCEPT_ABORT" = 1 ] && [ -n "$SUMMARY" ]; then
        echo "selftest_sim：這次自我測試跑完了（有摘要行），不需要 --accept-abort；確認結果之後用 --update（基準檔沒有改動）。" >&2
        exit 1
    fi
    if [ "$ACCEPT_ABORT" = 1 ]; then
        # Everything except the early end itself must be clean.
        if [ -n "$UNKEYED" ] || [ "$RC" -ge 128 ]; then
            echo "selftest_sim：這次的結果有問題，不能拿來當基準（基準檔沒有改動）。" >&2
            exit 1
        fi
    elif [ -z "$SUMMARY" ]; then
        echo "selftest_sim：這次的自我測試提早中止（沒有摘要行；原因：${REASON}），--update 不接受（基準檔沒有改動）。" >&2
        echo "  要把它記錄成已接受的中止，必須先由人審查這次的輸出（$LOG），確認原因在上游" >&2
        echo "  （例如用 --tree <乾淨的上游檢出> 比對），再用 --update --accept-abort 記錄，並在提交說明裡寫明。" >&2
        exit 1
    elif [ "$BAD" = 1 ]; then
        echo "selftest_sim：這次的結果有問題，不能拿來當基準（基準檔沒有改動）。" >&2
        exit 1
    fi
    case $IMAGE in
        "$HOST_PROJS"/*) IMG_NOTE=${IMAGE#"$HOST_PROJS"/} ;;
        *) IMG_NOTE=$IMAGE ;;
    esac
    if [ "$FROM_LOG" = 1 ]; then IMG_NOTE="（不明：結果取自 --log 指定的輸出）"; fi
    UPASS=${NPASS:-$NP_LINES}
    UFAIL=${NFAIL:-$NF_LINES}
    TMPB=$BASELINE.tmp.$$
    {
        echo "# selftest_sim.baseline - CPU 模擬自我測試（llm --selftest）的基準。"
        echo "# 由 llm/scripts/host/selftest_sim.sh --update 產生，請不要手動修改。"
        echo "# 格式："
        echo "#   passed <N>     通過項數：之後的執行不得少於這個數"
        echo "#   failed <M>     失敗項數：之後的執行不得多於這個數"
        echo "#   section <p> <f> <區段標題>"
        echo "#                  自我測試的區段（「== ... ==」標題，數字換成 #），依出現順序，附通過數 p"
        echo "#                  與失敗數 f；之後每個區段都要出現，通過數不得少於 p。新的區段只列為資訊。"
        echo "#   fail <n> <鍵>  已知的失敗項目與出現次數 n，鍵是「<區段標題> :: <檢查名稱>」，數字換成 #；"
        echo "#                  之後的失敗項目必須是這些的子集，次數不得多於 n。依字典序排列。"
        echo "#   abort <原因>   （最多一行）已接受的提早中止，只由 --update --accept-abort 寫入；"
        echo "#                  之後必須在最後一個 section 之後、因同樣的原因中止，否則比對失敗。"
        echo "# 比對不會發現的情況（刻意的限制）："
        echo "#   - 失敗鍵不含位置、只比對次數：已知的失敗換到同一個鍵的另一個位置，次數不變時不會被發現；"
        echo "#   - 不記錄已知失敗的數值（max_diff 等）：已知的失敗在數值上變得更糟不會被發現。"
        echo "#   原因：有幾個已知的失敗只差在捨入誤差，會隨編譯器與主機換位置；通過的檢查由引擎自己的"
        echo "#   容許誤差判定。"
        echo "# 產生時的核心檔：$IMG_NOTE"
        echo "# 產生時的模式：$MODE_NOTE"
        echo "# 核心檔缺少、由 C 對應版本補上的核心：${FILLED:-（無）}"
        [ "$MODE" != fill ] || echo "# 核心檔裡有、沒有 C 對應版本而從模組拿掉的核心（沒有被檢查到）：${DROPPED:-（無）}"
        echo "# 產生時已清掉引擎與命令列程式會讀的 LLM_* 環境變數。"
        if [ "$ACCEPT_ABORT" = 1 ]; then
            echo "# 這次的自我測試提早中止（沒有摘要行），經人審查後用 --accept-abort 記錄："
            echo "# passed／failed 是中止前數到的檢查行數；section 只列到中止前的區段。"
        fi
        echo "passed $UPASS"
        echo "failed $UFAIL"
        awk -F '\t' '{ print "section " $1 " " $2 " " $3 }' "$SECS"
        awk -F '\t' '{ print "fail " $1 " " $2 }' "$KEYS"
        [ "$ACCEPT_ABORT" = 0 ] || echo "abort $REASON"
    } > "$TMPB" && mv "$TMPB" "$BASELINE" || { rm -f "$TMPB"; echo "selftest_sim：寫不進 $BASELINE" >&2; exit 2; }
    echo "已更新基準：$BASELINE（通過 ${UPASS}、失敗 ${UFAIL}、已知失敗鍵 $(wc -l < "$KEYS" | tr -d ' ') 個、區段 $(wc -l < "$SECS" | tr -d ' ') 個）"
    if [ "$ACCEPT_ABORT" = 1 ]; then
        echo "  注意  基準記錄了已接受的提早中止：$REASON（最後一個區段：${LASTSEC:-（沒有區段）}）；請在提交說明裡寫明審查的結果。"
    fi
    exit 0
fi

# ---- 4b. 和基準比對 -----------------------------------------------------------
echo "== 和基準比對（$BASELINE）"
if [ -n "$SUMMARY" ]; then
    echo "   這次：通過 ${NPASS}、失敗 ${NFAIL}；基準：通過 ${BPASS}、失敗 ${BFAIL}"
else
    echo "   這次：通過 ?、失敗 ?（中止前數到：通過 ${NP_LINES}、失敗 ${NF_LINES}）；基準：通過 ${BPASS}、失敗 ${BFAIL}$( [ -n "$ABORT_REC" ] && printf '（中止前）' )"
fi
BMODE=$(sed -n 's/^# 產生時的模式：\([a-z]*\).*/\1/p' "$BASELINE" | head -n 1)
if [ -n "$BMODE" ] && [ "$MODE" != unknown ] && [ "$BMODE" != "$MODE" ]; then
    echo "  注意  基準是用 $BMODE 模式產生的，這次是 $MODE 模式；結果不同時請先用相同的模式再跑一次"
fi

if [ -n "$SUMMARY" ]; then
    if [ "$NPASS" -lt "$BPASS" ]; then
        problem "通過項數 $NPASS 少於基準的 $BPASS"
    fi
    if [ "$NFAIL" -gt "$BFAIL" ]; then
        problem "失敗項數 $NFAIL 多於基準的 $BFAIL"
    fi
fi

# Sections: every recorded one must be there with at least its passes.
SECDIFF=$OUT_DIR/section_diff.txt
awk -F '\t' 'FILENAME == ARGV[1] { bp[$3] = $1; border[++nb] = $3; next }
    { rp[$3] = $1; if (!($3 in bp)) print "N\t" $3 "\t" $1 }
    END { for (i = 1; i <= nb; i++) { s = border[i]
            if (!(s in rp)) print "M\t" s "\t" bp[s]
            else if (rp[s] < bp[s]) print "L\t" s "\t" bp[s] "\t" rp[s] } }' "$BSECS" "$SECS" > "$SECDIFF"
LESSSEC=$(awk -F '\t' '$1 == "M" { print "（不見了）" $2 "（基準：通過 " $3 "）" }
    $1 == "L" { print "（通過數變少）" $2 "（基準：通過 " $3 "，這次 " $4 "）" }' "$SECDIFF")
if [ -n "$LESSSEC" ]; then
    problem "基準記錄的區段不見了，或區段的通過數變少："
    echo "$LESSSEC" | sed 's/^/          /'
fi

# Keys: no new key, no key more often than recorded.
KEYDIFF=$OUT_DIR/key_diff.txt
awk -F '\t' 'FILENAME == ARGV[1] { bn[$2] = $1; next }
    { rn[$2] = $1
      if (!($2 in bn)) print "N\t" $2
      else if (bn[$2] != "-" && $1 + 0 > bn[$2] + 0) print "G\t" $2 "\t" bn[$2] "\t" $1
      else if (bn[$2] != "-" && $1 + 0 < bn[$2] + 0) print "D\t" $2 "\t" bn[$2] "\t" $1 }
    END { for (k in bn) if (!(k in rn)) print "X\t" k }' "$BKEYS" "$KEYS" | LC_ALL=C sort > "$KEYDIFF"
NEW=$(sed -n 's/^N	//p' "$KEYDIFF")
if [ -n "$NEW" ]; then
    problem "出現基準裡沒有的失敗項目："
    echo "$NEW" | sed 's/^/          /'
fi
GROWN=$(awk -F '\t' '$1 == "G" { print $2 "（基準 " $3 " 次，這次 " $4 " 次）" }' "$KEYDIFF")
if [ -n "$GROWN" ]; then
    problem "已知失敗項目的出現次數變多："
    echo "$GROWN" | sed 's/^/          /'
fi

ENV_NOTE=
[ "$KEEP_ENV" = 0 ] || ENV_NOTE="；--keep-env，沒有清掉的 LLM_* 環境變數：${ENV_SET:-（無）}"
NEWSEC=$(awk -F '\t' '$1 == "N" { print $2 "（通過 " $3 "）" }' "$SECDIFF")
FIXED=$(sed -n 's/^X	//p' "$KEYDIFF")
FEWER=$(awk -F '\t' '$1 == "D" { print $2 "（基準 " $3 " 次，這次 " $4 " 次）" }' "$KEYDIFF")
if [ "$BAD" = 0 ]; then
    if [ -n "$NEWSEC" ]; then
        echo "  資訊  基準裡沒有的新區段（不算失敗）："
        echo "$NEWSEC" | sed 's/^/          /'
    fi
    if [ -n "$FIXED" ]; then
        echo "  資訊  基準裡失敗的這些項目這次通過了："
        echo "$FIXED" | sed 's/^/          /'
    fi
    if [ -n "$FEWER" ]; then
        echo "  資訊  這些已知失敗項目的出現次數變少了："
        echo "$FEWER" | sed 's/^/          /'
    fi
    if [ -n "$FIXED" ] || [ -n "$FEWER" ] || { [ -n "$NPASS" ] && [ "$NPASS" -gt "$BPASS" ]; }; then
        echo "  資訊  結果比基準好；確認無誤後可以用 --update 更新基準：sh $HOST_DIR/selftest_sim.sh --update$MODE_ARG"
    fi
    if [ "$ACCEPTED" = 1 ]; then
        echo "已接受的例外：$ABORT_REC"
        echo "  注意  自我測試在區段「${LASTSEC:-（沒有區段）}」之後中止，之後的區段都沒有執行（基準只記錄到中止前的區段，無法列出後面的區段名稱）；摘要行的規則這次不檢查"
    fi
    echo "結果：通過（沒有退步$ENV_NOTE）"
    exit 0
fi
if [ -n "${SELFTEST_SIM_TREE_RUN:-}" ]; then
    echo "   （--tree 的比對：同樣的失敗鍵如果也出現在 fork 的樹上，就是來自那份檢出，不是 fork 的退步）"
elif [ -n "$NEW" ] || [ -n "$GROWN" ] || [ -n "$LESSSEC" ] || { [ -n "$NPASS" ] && [ "$NPASS" -lt "$BPASS" ]; }; then
    cat <<EOF_TRIAGE
== 怎麼處理新的失敗項目／變少的通過數
   這些數字是這台主機（CPU、編譯器、最佳化選項）上的結果。先分清楚來源再動基準：
   1. 用同一個上游 commit 的乾淨上游樹（不含 fork 的修改）跑同樣的檢查，例如：
        git -C $HOST_PROJS worktree add <暫存目錄> <上游 commit>
        sh $HOST_DIR/selftest_sim.sh --tree <暫存目錄>$MODE_ARG
      （用完用 git -C $HOST_PROJS worktree remove <暫存目錄> 移除）
      乾淨上游樹也出現同樣的失敗鍵 → 是上游的程式在這台主機上的差異，不是 fork 的退步。
   2. 或和 fork 合併上游之前的 HEAD 比：在那個 commit 用同一個編譯器跑一次；合併前沒有、
      合併後才有，而且 fork 沒有改過相關的引擎檔（git diff <上游 commit> HEAD -- llm/libs kuda/libs）
      → 來自上游。
   3. 只有 fork 的樹出現 → fork 的退步，要先修好。
   4. 確認來自上游、而且可以接受之後，用 --update 記錄審查過的新基準（基準檔受版本控制，
      請在提交說明裡寫明原因與上面比對的結果）：
        sh $HOST_DIR/selftest_sim.sh --update$MODE_ARG
      --update 只接受有摘要行、沒有 load failed 的結果；提早中止的執行見 --update --accept-abort。
EOF_TRIAGE
fi
if [ -z "${SELFTEST_SIM_TREE_RUN:-}" ] && [ "$ABORT_NEW" = 1 ]; then
    cat <<EOF_ABORT
== 怎麼處理提早中止的自我測試
   1. 先用同一個上游 commit 的乾淨上游樹確認原因在哪一邊：
        sh $HOST_DIR/selftest_sim.sh --tree <乾淨的上游檢出>$MODE_ARG
      乾淨上游樹也在同一個區段之後、因同樣的原因中止 → 原因在上游；只有 fork 的樹中止 → fork 的退步，要先修好。
   2. 原因在上游時，審查中止前各區段的結果，再把這次的中止記錄成已接受的例外（基準最多一筆），
      並在提交說明裡寫明原因與上面比對的結果：
        sh $HOST_DIR/selftest_sim.sh --update --accept-abort$MODE_ARG
      之後同樣原因、同樣位置的中止會通過並印出「已接受的例外：…」；跑完了，或原因、位置改變時
      比對會失敗，提醒重新審查：跑完了用 --update 記錄基準，還是中止就再用 --update --accept-abort。
EOF_ABORT
fi
echo "結果：失敗（和基準相比有退步$ENV_NOTE）"
exit 1
