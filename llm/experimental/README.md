# llm 實驗層（`llm/experimental/`）

這份文件是 llm 實驗層的入口：它是什麼、承諾什麼、怎麼建置與測試、目前有的三個演算法與兩個
自足的實驗模組（`formula`、`ceql`）、怎麼新增一個演算法，以及已知的限制。

相關文件：

- [DESIGN.md](DESIGN.md)：設計約定（規則 C1–C7，以及程式註解與工具輸出裡寫的「DESIGN x.y」各節）。
- [kuda/experimental/README.md](../../kuda/experimental/README.md)：實驗核心（`ops_x` 模組）的規則與新增核心的步驟。
- [kuda/backends/README.md](../../kuda/backends/README.md)：兩個主機後端（真顯卡的 `cuda_driver_b1` 與模擬器的 `sim_host`）。
- [README_5090.md](../../kuda/backends/cuda_driver_b1/README_5090.md)：RTX 5090 上機指南（穩定版的部分）。
- [llm/scripts/README.md](../scripts/README.md)：主機腳本與離線總檢查 `check_host.sh`。
- [CLAUDE.md](../../CLAUDE.md)：給下一位維護者的簡介（擁有權、規則、每次提交前的檢查）。

本文所有命令都在 projects 的根目錄執行。文中的數字都是在一台 x86-64 Linux 主機
（gcc 13、clang 18）上、用 CPU 模擬器量到的，旁邊附上量測的命令。
**沒有任何東西在 GPU 上跑過，全部未在 RTX 5090 上驗證。**

幾個名詞：

- **CPU 模擬器**（簡稱模擬器、sim）：libkuda 內建的模擬後端，在 CPU 上執行核心的 C 對應版本（見第 2 節）。
- **路線 B1**（真顯卡版）：在連結時把 libkuda 的 `ku*` 函式換成呼叫 NVIDIA 官方 CUDA Driver API 的轉接層
  （`kuda/backends/cuda_driver_b1/`），RTX 5090 走這條路。它的測試用一個「假驅動」代替真的 libcuda，
  假驅動的核心什麼都不做。見 [kuda/backends/README.md](../../kuda/backends/README.md)。
- **總檢查**：`llm/scripts/check_host.sh`，一次跑完全部離線檢查（步驟 `b1 selftest simimg api x abi rust`）。

---

## 1. 這一層是什麼

### 1.1 穩定核心與實驗層

- **穩定核心**：`kuda/include/kuda.h`、`llm/include/llm.h`（以及 `gguf.h`、`tok.h`）、穩定核心檔
  `ops.cubin`、現有的執行檔（`llm`、`llm_server`）和已經寫在文件裡的腳本。這些只能「加」，不能改或刪。
- **實驗層**：`llm/experimental/` 與 `kuda/experimental/` 底下的全部東西。它有自己的標頭、
  自己的核心模組 `ops_x`（實驗核心的集合；真顯卡上是 `ops_x.cubin`）、自己的執行檔 `llm_x`、自己的測試。

### 1.2 加法原則

實驗層只新增檔案，不改穩定核心的行為或介面：

- 穩定版的建置（`llm/scripts/host/build.sh`、上游的 Makefile）不會編譯實驗層的任何檔案；
  `llm`、`llm_server` 與板子的建置都不含實驗程式。
- 實驗層要用引擎的內部狀態時，不改 `llm/libs/engine/src/llm.c`，而是用一個「單一編譯單元」
  `engine/llm_ext_unit.c`：它 `#include` 原封不動的 `llm.c`，再 `#include` `engine/llm_ext.inc`。
  實驗執行檔編這個檔，**取代** `llm.c`；穩定版執行檔從來不編它。上游改了某個內部名稱時，
  只有實驗層的建置會失敗，而且是在編譯時。
- 這條原則由離線總檢查 `llm/scripts/check_host.sh` 機械地檢查：
  `api` 步驟鎖住穩定標頭（只准新增），`selftest` 步驟把穩定引擎的模擬自我測試和記錄下來的基準比對，
  `b1` 步驟檢查全部使用端只呼叫真顯卡轉接層提供的 `ku*` 函式。各步驟的細節見
  [llm/scripts/README.md](../scripts/README.md)。

### 1.3 有版本號的實驗介面

| 標頭 | 版本巨集 | 執行期查詢 | 內容 |
|---|---|---|---|
| `llm/experimental/speed/include/llmx_speed.h` | `LLMX_SPEED_API_VERSION`（目前 1） | `llmx_speed_api_version()` | 三個演算法的主機參考實作與裝置路徑 |
| `llm/experimental/include/llm_ext.h` | `LLM_EXT_API_VERSION`（目前 1） | `llm_ext_api_version()` | 引擎擴充介面：借用引擎的 context／stream、讀 lm_head、取隱藏狀態 |
| `llm/experimental/formula/include/fnet.h` | `FNET_API_VERSION`（目前 1） | `fnet_api_version()` | 無分支分段稀疏公式網路：模型容器、`.fnet` 讀寫、求值器、C 程式碼產生器（4.5） |
| `llm/experimental/ceql/include/ceql.h` | `CEQL_API_VERSION`（目前 1） | `ceql_api_version()` | CEQL 基底 phi_inv／phi_log、它們的導數與神經元形式（4.6） |

`llm_x selftest` 檢查前兩個版本號和實作一致；`llm_x ce` 在引擎擴充介面版本不符時拒絕執行。
後兩個由各自模組的測試（`test_formula`、`test_ceql`）檢查。這四個標頭都**不在** API 鎖的範圍裡。

### 1.4 「實驗」承諾什麼、不承諾什麼

承諾：

- 不改變穩定核心的行為與介面（1.2）。
- `llm/experimental/tests/run.sh` 的全部測試在 CPU 模擬器上通過，gcc 與 clang 都一樣。
- 真顯卡版（路線 B1）能編譯、能和假驅動連結，而且只用轉接層提供的 24 個 `ku*` 函式。

不承諾：

- 介面穩定：實驗介面在兩次提交之間可能改變或消失（改的時候應該調版本號）。
- 真顯卡上的正確性與速度：未在 RTX 5090 上驗證。
- 效能：實驗核心是「參考等級」，正確、簡單、沒有調校（沒有 tensor core、沒有 tiling）。

升級成穩定版是另外一個、刻意的變更，不在這一層的範圍裡。

---

## 2. 目錄結構

```
llm/experimental/
  build.sh                    建置 llm_x（sim／cuda）與 sim 版的全部測試程式
  include/llm_ext.h           引擎擴充介面（LLM_EXT_API_VERSION）
  engine/llm_ext_unit.c       單一編譯單元：#include 穩定版 llm.c，再 #include llm_ext.inc
  engine/llm_ext.inc          llm_ext.h 的實作（看得到引擎的檔案層級靜態變數）
  speed/include/llmx_speed.h  三個演算法的介面（LLMX_SPEED_API_VERSION）
  speed/src/llmx_ref.c        主機參考實作（double）
  speed/src/llmx_fold.c       GGUF 折疊工具（llmx_fold_gguf）
  speed/src/llmx_dev.c        裝置路徑（f32，用 ops_x 模組）
  speed/src/llmx_host.h       參考實作與裝置路徑共用的逐列計算
  bin/llm_x/llm_x.c           實驗命令列工具 llm_x
  formula/include/fnet.h      formula 模組的介面（FNET_API_VERSION；運算順序與 .fnet 格式的規範）
  formula/src/fnet_*.c        模型、讀寫、求值器、C 程式碼產生器（只用 C 標準函式庫）
  formula/bin/fnetc.c         formula 模組的命令列工具 fnetc（見 4.5）
  formula/py/fnetpy.py        formula 模組的 Python 橋接：寫出、讀入、檢查、求值 .fnet 模型（見 4.5；不必建置）
  formula/py/.gitignore       讓 git 忽略不加 -B 匯入時留下的 __pycache__ 與 *.pyc
  formula/tests/test_formula.c  formula 模組的測試
  formula/bench.sh            量 fnet_eval 與產生的程式碼在這台主機上的求值時間
  ceql/include/ceql.h         ceql 模組的介面（CEQL_API_VERSION；導數、定義域、精度）
  ceql/src/ceql.c             CEQL 基底（只用 C 標準函式庫與 libm）
  ceql/tests/test_ceql.c      ceql 模組的測試
  rust/fnet/                  formula 模組的 Rust 執行環境（SIMD、批次；和 C 版逐位元相同）
  rust/kuda-cuda/             B1 轉接層的 Rust 版（KUDA_CUDA_IMPL=rust 選用）
  rust/tests/run.sh           兩個 crate 的全部測試（總檢查的 rust 步驟；見 rust/README.md）
  tests/run.sh                建置並執行全部實驗測試
  tests/test_*.c              測試程式（見 3.3）
  tests/mksyn.c               寫出合成模型的小工具（測試與範例用）
  tests/cli_unit.c, syn_models.h  把穩定版 CLI 的合成模型產生器包成獨立編譯單元

kuda/experimental/ops/
  x_<名稱>.cu                 實驗核心，一個檔一個核心；nvcc 編成 CUDA，模擬器編成 C 對應版本
  x_common.h                  共用輔助
  xkernels.h                  C 對應版本的原型與 kuda_sim_module_ops_x 的宣告
  sim_xkernels.c              模擬器的描述表：核心名稱、參數大小、參數解包函式
  manifest                    ops_x 的核心清單（全部是 optional）
  x_mv_ring.h                 x_q4k_mv／x_q6k_mv 與多欄的 x_q4k_gemm／x_q6k_gemm 共用的排程與環形緩衝
  tests/test_xkernels.c       每個核心對 double 參考的測試
  tests/abi_check.sh          參數版面檢查（clang 產生 PTX，對照描述表）
```

「C 對應版本」指同一份 `.cu` 原始碼用 `cc -x c -DKUDA_SIM` 編成的 C 函式，CPU 模擬器執行的就是它。
核心的規則見 [kuda/experimental/README.md](../../kuda/experimental/README.md)。

---

## 3. 建置與測試

### 3.1 建置：`build.sh`

```sh
sh llm/experimental/build.sh sim            # CPU 模擬版 llm_x → llm/build/x_sim/llm_x，模組工具 → llm/build/x_sim/<工具>
sh llm/experimental/build.sh sim --tests    # 再加上全部測試程式與 mksyn（只限 sim）
sh llm/experimental/build.sh cuda           # 真顯卡版（路線 B1，需要 CUDA Toolkit）→ llm/build/x_cuda/llm_x
CUDA_MOCK=1 sh llm/experimental/build.sh cuda   # 沒有 CUDA Toolkit：用 B1 假驅動，只檢查編譯與連結 → llm/build/x_cuda_mock/
```

- 模擬版的實驗核心一律用內建的 `ops_x` 描述模組（`kuModuleLoadData`）；真顯卡版用 `kuModuleLoad`
  載入 `kuda/scripts/build_cubins_sm120.sh` 產生的 `ops_x.cubin`。
- 環境變數：`CC CFLAGS_EXTRA OUT_DIR HOST_OPT EWOKOS_SYS`；cuda 專用 `CUDA_HOME`（預設 `/usr/local/cuda`）、
  `CUDA_INC`、`CUDA_LINK`（設成空字串＝不連結 libcuda）、`CUDA_MOCK=1`；`LLMX_NO_WRAP=1`（見 3.2）。
  細節在 `llm/scripts/host/targets.sh` 的開頭。
- 所有產出都在 git 不追蹤的 `llm/build/` 底下（`OUT_DIR` 可以改）。
- 實驗模組的命令列工具（`llm/experimental/<模組>/bin/<工具>.c`，見第 6 節）：`sim`（有沒有 `--tests` 都一樣）
  把每個工具建成 `<OUT_DIR>/<工具>`，連結的東西和模組測試相同；`cuda` 只編譯、不連結。每次 sim 建置都會重寫
  `<OUT_DIR>/targets.status`，工具的結果記成 `tool:<工具>|ok|` 或 `tool:<工具>|fail|<原因>`。一個工具失敗時印
  `工具 <工具>：建置失敗（<原因>）`，其他目標照建，結束碼 1。
- 結束碼：0 成功；1 建置失敗；2 用法錯誤。
- 主倉庫的 `system/` 目錄：`llm_x` 與大部分測試程式不需要。`test_ext`、`test_e2e`、`mksyn` 會編進穩定版 CLI
  `llm/bin/llm/llm.c` 的合成模型產生器；合併上游 `f79e78c` 之後這個 CLI 需要 `system/` 的標頭
  （`<ewoksys/vfsc.h>`），所以沒有 `system/` 的話這三個列為「略過」。用 `EWOKOS_SYS=<主倉庫>/system` 指定。

### 3.2 測試：`tests/run.sh`

```sh
sh llm/experimental/tests/run.sh                 # 建置並執行全部實驗測試，最後印總表
sh llm/experimental/tests/run.sh --cc clang      # 換編譯器
sh llm/experimental/tests/run.sh --keep          # 通過了也保留建置與執行目錄
```

它做四件事：`build.sh sim --tests`；在各自的空目錄裡執行每個測試程式；`llm_x` 的煙霧測試；
真顯卡版的假驅動檢查。結束碼：0 全部通過（可能有「略過」）；1 有失敗；2 用法錯誤。

每個測試程式（以及煙霧測試與假驅動檢查的命令）都拿到三個環境變數：

- `X_MOD_BIN`：放模擬版建好的模組工具的目錄（絕對路徑）；工具 `<名稱>` 就是 `$X_MOD_BIN/<名稱>`。
- `X_MOD_SRC`：受測這棵樹的 `llm/experimental` 目錄（絕對路徑）。測試程式用它找模組裡不必建置的檔案
  （例如 `$X_MOD_SRC/formula/py/fnetpy.py`）；只能讀，不能往裡面寫東西。
- `X_TEST_CC`：這次用的 C 編譯器（等於 `CC`）。它可能含參數（例如 `gcc -pipe`），使用時要照 shell 的規則
  拆成多個字，不要當成一個字加引號，例如不加引號地交給 `system()`。

沒建好的工具在總表各列一列失敗的 `tool:<名稱>`；建好的工具不另外列。

| 選項／環境變數 | 預設 | 作用 |
|---|---|---|
| `--keep` | 不保留 | 全部通過時也保留建置與執行目錄（有失敗時一律保留） |
| `--cc <編譯器>`、`CC` | `cc` | C 編譯器 |
| `HOST_OPT`、`CFLAGS_EXTRA`、`EWOKOS_SYS` | 見 targets.sh | 傳給 `build.sh` |
| `X_TESTS_OUT` | `llm/build/x_tests_run` | 建置與執行目錄。`run.sh` 在它建立或接手（原本是空的）的目錄裡寫標記檔 `.x_tests_run`；已存在、不是空的、又沒有標記檔的目錄一律拒絕（結束碼 2）。清理時只刪它自己產生的東西 |
| `X_TEST_TIMEOUT` | `1800`（秒） | 每個測試程式與每個煙霧測試命令的時間上限；`0` 表示不設上限；系統沒有 `timeout` 指令時不設上限。超過算失敗 |
| `LLMX_NO_WRAP=1` | 不設 | `test_dev` 不用 GNU ld 的 `--wrap` 建置，少跑故障注入與裝置記憶體帳目檢查；總表多一列 `test_dev_wrap 略過`，結果不會是「全部通過」 |
| `LLM_SIM_OPS` | 一律設成 `1` | 不管原本的值。模擬版引擎因此載入 C 描述表，不讀核心檔：上游提交的 `kuda/cubin/ops.cubin` 有沒有 C 對應版本的核心（例如 `rms_rope_qk`），引擎讀核心檔就會選用它，模擬器發射時找不到而中止（合併上游 `f79e78c` 之後）。測試程式照樣收到 `kuda/cubin` 的路徑；真顯卡版（假驅動）的檢查不受影響 |

通用的 `OUT_DIR` 不會被 `run.sh` 讀取。沒有設 `LLMX_NO_WRAP` 時，`build.sh` 先用一個小程式試連結
`-Wl,--wrap`，連結器不支援才改用不含記憶體帳的版本。

### 3.3 總表的每一列

在目前的樹上量到（gcc，`EWOKOS_SYS` 指向主倉庫的 `system/`，經由總檢查的 `x` 步驟）：

```sh
sh llm/experimental/tests/run.sh
```

| 項目 | 通過 | 檢查的內容 |
|---|---|---|
| `build_sim` | 1 | `build.sh sim --tests`；每個測試程式各自建置，一個失敗不影響其他 |
| `test_xkernels` | 331 | 每個 `x_*` 核心對 double 參考（fp32 誤差界）；穩定模組與 `ops_x` 共存在同一個 context；描述表合理性。需要 `kuda/cubin/ops.cubin` |
| `test_ref` | 151 | 主機參考實作（double）：折疊恆等式、分塊 CE＝不分塊 CE、KL 的各個恆等式、有限差分梯度 |
| `test_fold` | 114 | GGUF 折疊工具：位元層級的結果、其餘位元組不變、拒絕與錯誤路徑、冪等 |
| `test_dev` | 10042 | 裝置路徑（f32）對 FP64 參考：大量形狀組合（預設模式與 `LLMX_DEV_STORE_Z`＋`LLMX_DEV_FUSED_P1`＋分塊各一次）、錯誤路徑、統計值、分塊 GEMM、`LLMX_DEV_KEEP`、`LLMX_DEV_STORE_Z` 逐位元相同；`--wrap` 版另外檢查記憶體洩漏、峰值與故障注入 |
| `test_ext` | 249 | 引擎擴充介面：lm_head 列 × 隱藏狀態＝`llm_step` 的 logits、拒絕條件、KV 記帳不受影響、貪婪解碼的黏滯狀態。需要 `kuda/cubin/ops.cubin` |
| `test_e2e` | 311 | 三個演算法接上穩定引擎（見第 4 節各小節），以及 `ce --check` 接受的 lm_head 型別。需要 `kuda/cubin/ops.cubin` |
| `llm_x_selftest` | 59 | `llm_x selftest` |
| `test_ceql` | 85 | `ceql` 模組：CEQL 基底的數值、導數、定義域、神經元前向與反向，以及 `-ffast-math` 等旗標被拒絕（4.6） |
| `test_formula` | 346 | `formula` 模組：求值器對 double 參考、邊界語意、讀寫、產生的程式碼逐位元相同與組合語言檢查、`fnetc`、Python 橋接 `fnetpy.py`（4.5）。需要 `X_MOD_BIN` 裡的 `fnetc`；Python 橋接的 6 項需要 `X_MOD_SRC` 與 3.8 以上的 `python3` |
| `test_hook` | 166 | 發射與查找的掛鉤（`engine/llm_hook.inc`）：取代、發射統計、退路（`hook` 模組） |
| `test_profile` | 47 | 發射設定檔（4.7） |
| `test_sampler_exact` | 2 | 快速取樣器 `x5090_sample_token` 對穩定版 `sample_token` 逐位元相同（`sampler` 模組；逐字副本的檢查＋隨機案例） |
| `test_x_attn_e2e` | 12 | `x_attn_split` 經掛鉤接上引擎（`xattn` 模組） |
| `test_x_gemm_e2e` | 21 | `x_xquant`＋`x_q4k_gemm`／`x_q6k_gemm` 經掛鉤填進多欄槽位 `q4k_gemm`／`q6k_gemm`（`xgemm` 模組，4.8）；T＝2、3 改跑穩定版；沒有穩定版核心時的錯誤訊息 |
| `test_x_gemm_plan` | 55 | `engine/llm_x_gemm_plan.h` 的分段數模型對 8B 形狀的選擇（T＝128 與較短的 T、每個 SM 的 CTA 數、以 sector 計的數位流量；純函式，不用裝置；`xgemm` 模組） |
| `test_x_mv_e2e` | 17 | `x_q4k_mv`、`x_q6k_mv`、`x_argmax` 經掛鉤接上引擎（`xmv` 模組） |
| `test_emu` | 146 | SIMT 模擬器本身（`kuda/experimental/emu`）的原語與檢查 |
| `test_emu_stable` | 44 | 模擬器對穩定版 `q4k_gemvr`、`q6k_gemvr` 的 GPU 本體校準 |
| `test_x_argmax_emu` | 160 | `x_argmax` 的 GPU 本體在模擬器裡 |
| `test_x_attn_emu` | 411 | `x_attn_split` 的 GPU 本體在模擬器裡 |
| `test_x_ce_p1_emu` | 55 | `x_ce_p1_tile`、`x_lse_fold` 的 GPU 本體在模擬器裡，對 `x_ce_p1.h` 的順序逐位元比較（部分和表、z[y]、存下的 logits、併入後的狀態） |
| `test_x_gemm_tile_emu` | 108 | 三個分塊 GEMM 的 GPU 本體在模擬器裡，對主機上的 fma 規則逐位元比較 |
| `test_x_gemm_emu` | 32 | `x_xquant`、`x_q4k_gemm`、`x_q6k_gemm` 的 GPU 本體在模擬器裡：每一欄和 `x_q4k_mv`／`x_q6k_mv` 逐位元相同（含 Q6_K 先算好的零點項） |
| `test_x_mv_bulk_emu` | 61 | `x_q4k_mv`／`x_q6k_mv` 的 bulk 環形緩衝版本在模擬器裡 |
| `test_x_mv_emu` | 98 | `x_q4k_mv`、`x_q6k_mv` 的 GPU 本體在模擬器裡 |
| `smoke` | 50 | `llm_x` 的用法錯誤、`fold`→`ce --check` 的一致性、`gemma` 拒絕、`bench` 小尺寸、`bench` 的 GEMM 模式一行與兩種模式（以及空的 `LLMX_DEV_TILED`）的梯度摘要相同。需要 `kuda/cubin/ops.cubin` 與 `mksyn` |
| `cuda_mock` | 7 | `CUDA_MOCK=1 build.sh cuda` 能編譯連結；假驅動的嚴格模式回報 `named symbol not found`、寬鬆模式跑完不當掉（結果沒有意義） |
| `engine_ab` | 46 | `llm`／`llm_server` 的穩定版與實驗版引擎（`LLM_ENGINE=ext`）的 A/B（4.8）。需要主倉庫的 `system/`；在第 2 步開始時於背景執行 |

最後兩行是 `合計：29 項，檢查通過 13227、失敗 0` 與 `結果：全部通過`（總檢查的 `x` 步驟，gcc 與 clang 相同；
`EWOKOS_SYS=<主倉庫>/system sh llm/scripts/check_host.sh --only x,abi`，再加 `--cc clang` 跑一次，兩次結束碼 0；
加 `LLMX_DEV_KEEP`／`_STORE_Z`／`_FUSED_P1` 之前的樹是完整閘門的 `28 項，檢查通過 8212`）。`engine_ab` 在背景跑
（那兩次量到 380 秒與 374 秒，和其他列重疊；更早一次是 292 秒）。它讓 `x` 步驟多花多少時間，在這台主機（4 個 CPU，和別的工作共用）上量不出來：
緊接著先後各跑一次 `--only x`，沒有 `engine_ab` 的樹 365 秒、有的樹 349 秒（各一次，差別在主機負載的雜訊之內）；
`engine_ab` 單獨跑約 187 秒。CPU 少、或主機很忙時，它和其他列搶 CPU，步驟會變長。
`test_ceql` 與 `test_formula` 是兩個實驗模組的測試（依模組名稱排序，排在 `llm_x_selftest` 之後）。
另外可能出現的列：`test_dev_wrap`（見 3.2）、之後新增的實驗模組的 `test_<名稱>`、沒建好的模組工具
`tool:<名稱>`（失敗，見 3.2）、有原始碼或工具卻沒有測試的模組 `mod:<名稱> 略過`（見第 6 節），以及模組測試
有小項因為主機缺少條件而略過時的 `test_<名稱>_skips 略過`（例如沒有 C++ 編譯器、clang、`python3` 或 numpy 時的
`test_formula_skips`）。`_skips` 列的備註寫著幾行，執行時在這一列下面印出前 10 行；超過 10 行時再印一行
`…另外 N 行沒有印出：見 <X_TESTS_OUT>/logs/<測試>.log（…）`（沒有失敗時這個記錄會被刪掉，要保留請加 `--keep`）。
有 `_skips` 列時結果是 `結果：通過（1 項略過）`，不是「全部通過」，但結束碼仍是 0。
缺少前置條件（例如 `kuda/cubin/ops.cubin`）的列為「略過」，不算失敗。

**沒有 `python3` 或 numpy 的主機。** 在這台主機上把 `python3` 從 `PATH` 拿掉再跑總檢查：`test_formula` 是
340 通過（少了 Python 橋接的 6 項），多一列 `test_formula_skips 略過`，`x` 的結果是
`結果：通過（1 項略過）（13 項，檢查通過 6486、失敗 0）`；`x` 那一列仍是「通過」，但算作部分略過，最後一行是
`結果：通過（1 項部分略過：x）`，結束碼 0。`PATH` 上的 `python3` 是沒有 numpy 的 Python 3.12 時跑 `tests/run.sh`：`test_formula`
仍是 346，`test_formula_skips` 那一列轉印橋接自我測試的 `略過 fnetpy：numpy 部分（…）`，`合計：13 項，檢查通過 6492、失敗 0`，
結果是 `結果：通過（1 項略過）`。所以要得到
「全部通過」，主機上要有 3.8 以上的 `python3` 與 numpy、C++ 編譯器、能產生 AArch64 組合語言的 clang、FMA 指令與
`/dev/full`（見 4.5 與第 7 節）；少了其中一樣，結果是「通過（1 項略過）」，這是預期的，不是失敗。
這一段的列數與檢查數是在 12 列的舊樹上量的，沒有重量。現在沒有 `python3`（3.8 以上）時 `engine_ab` 也會印一行
`略過 文字生成與伺服器的比較：…`，所以另外多一列 `engine_ab_skips 略過`；沒有主倉庫的 `system/` 時 `engine_ab` 整列「略過」。

### 3.4 總檢查的 `x` 步驟

`llm/scripts/check_host.sh` 的 `x` 步驟就是執行 `tests/run.sh`，建置目錄是 `<CHECK_HOST_OUT>/x_work`；
執行前它會清掉 `LLMX_NO_WRAP`（並印出注意），所以總檢查一定跑完整的 `test_dev`。
`abi` 步驟執行 `kuda/experimental/ops/tests/abi_check.sh`，`rust` 步驟執行 `rust/tests/run.sh`（不屬於 `x`）。

```sh
EWOKOS_SYS=<主倉庫>/system CHECK_HOST_OUT=llm/build/check_host sh llm/scripts/check_host.sh
EWOKOS_SYS=<主倉庫>/system CHECK_HOST_OUT=llm/build/check_host sh llm/scripts/check_host.sh --only x,abi
```

`x` 那一列在目前的樹上是 `實驗層測試：結果：全部通過（29 項，檢查通過 13227、失敗 0）`（gcc 與 clang 相同，`--only x,abi`）。
總檢查的選項、狀態與結束碼見 [llm/scripts/README.md](../scripts/README.md)。

---

## 4. 演算法與實驗模組

4.1–4.4 是 `speed` 的三個訓練用演算法；4.5 與 4.6 是兩個自足的實驗模組（只用 C 標準函式庫，不用引擎與裝置）。4.7 是實驗引擎的發射設定檔與推測解碼（只在實驗引擎裡，穩定版引擎不受影響）。

符號：N 個位置、詞彙量 V、隱藏維度 E；H[N×E]、W[V×E] 都是逐列存放（row-major）；
第 n 個位置的 logits 是 z_n = W · h_n；`chunk`（C）是每一步處理的 W 列數。
LSE（log-sum-exp）是 log Σ exp(·)。損失與梯度都是對 N 取**平均**。
`llmx_ref_*` 是主機參考實作（double，測試的標準答案）；`llmx_dev_*` 是裝置路徑（f32，用 `ops_x`）。
回傳 `int` 的函式成功回 0、錯誤回 -1。

先建好模擬版與合成模型，下面的範例都用它們：

```sh
sh llm/experimental/build.sh sim --tests
mkdir -p llm/build/x_demo
llm/build/x_sim/mksyn llama f32 llm/build/x_demo/llama.gguf 16
```

`mksyn <架構> <f32|quant> <輸出.gguf> [ctx]` 寫出穩定版自我測試用的小型合成模型
（架構：llama、mistral、qwen2、qwen3、gemma、gemma2、phi3、gemma4）。合併上游 `f79e78c` 之後的 CLI 需要 `system/` 才能建出
`mksyn`（3.1），所以 `system/` 不在 projects 旁邊時，在命令前加 `EWOKOS_SYS=<主倉庫>/system`。設計上的細節在 [DESIGN.md](DESIGN.md) 3.1–3.5。

### 4.1 RMSNorm 權重折疊

**算什麼。** RMSNorm 後面接線性層時：

```
Linear_W(RMSNorm_g(x)) = (W · diag(g)) · (x / sqrt(mean(x²) + eps))
```

所以把 norm 的權重 g 乘進讀它的線性層（W[r][j] *= g[j]，GGUF 裡 dims[0] 是輸入維度），
再把 g 設成 1.0，模型在數學上不變。

**介面**（`llmx_speed.h`）：`llmx_fold_cols_f64`、`llmx_fold_cols_f32`（對一個矩陣）、
`llmx_fold_gguf(in_path, out_path, &report, log, user)`（對整個 GGUF 檔，報告是 `llmx_fold_report`）。

**規則。**

- 支援的架構：llama、mistral、qwen2、qwen3、phi3。gemma 系列與其他架構一律拒絕（回傳 -1、
  `report.refused = 1`），**不產生**輸出檔。
- 每一層：`attn_norm` → `attn_q`、`attn_k`、`attn_v`（phi3 是合併的 `attn_qkv`）；`ffn_norm` → `ffn_gate`、`ffn_up`
  （phi3 是合併 gate＋up 的 `ffn_up`）；`output_norm` → `output.weight`，只在有獨立的 `output.weight` 時
  （lm_head 和 `token_embd` 共用時略過）。post-norm 與 QK-norm 不折疊（後面沒有線性層）。
  已經全部是 1.0 的 norm 不動，所以再折疊一次不會改變任何東西。
- 全有或全無：norm 和它**全部**的消費者都是 F32、長度相符才折疊；否則整組原封不動，並說明原因
  （量化、F16、BF16 的權重要重新量化，不是無損的）。
- 張量大小、型別、位移與中繼資料都不變；逐塊串流處理，不把整個檔讀進記憶體。
  輸出先寫成同一個目錄的暫存檔 `<輸出>.tmp.<行程編號>.<n>`，檢查無誤才改名；中斷時這個暫存檔可能留下，可以刪掉。
- 輸入和輸出是同一個檔（含硬連結、符號連結、另一種寫法的同一路徑）時拒絕。
- 沒有可以折疊的 norm 時回傳 0，輸出是輸入的完整複本。

**命令列（模擬器上可以直接跑）：**

```sh
llm/build/x_sim/llm_x fold llm/build/x_demo/llama.gguf llm/build/x_demo/llama.folded.gguf
```

在合成 llama（共用嵌入的 lm_head）上的輸出摘要：
`架構 llama，2 層：折疊 4 個 norm、改寫 10 個線性層、略過 1 個 norm。`
（略過的是 `output_norm.weight`：`輸出頭與 token_embd.weight 共用（tied），不折疊`。）
用 `mksyn qwen2 quant ...` 寫出的量化模型則是折疊 0 個、略過 5 個，輸出檔是完整複本。

**測試實際檢查的條件**（沒有退而求其次的指標）：

- `test_ref`：`llmx_fold_cols_f64` 的結果和 W[r][j]·g[j] 完全相等；折疊前後 RMSNorm→Linear 的輸出相對誤差
  max|dy|/max|y| ≤ 1e-14；`llmx_fold_cols_f32` 和 IEEE f32 乘法逐位元相同。
- `test_fold`（自己寫的小型 GGUF，五種架構）：每個被改寫的權重等於 `(float)(W·g)`（逐位元）、
  norm 是 1.0、檔案其餘的每個位元組（中繼資料、張量目錄、填補、沒折疊的張量、檔尾）都不變；
  報告的計數；拒絕時沒有輸出檔；錯誤路徑；再折疊一次不變；張量資料重疊的檔案。
- `test_e2e`（d）：llama、mistral、qwen2、qwen3、phi3 的 F32 合成模型折疊後，
  - 引擎的 double 參考前向（`llm_ref_forward`）logits：max|dz|/max|z| ≤ 1e-6，量到最大 8.11e-08（qwen3）；
  - 裝置前向（`llm_step`，模擬器）logits：≤ 1e-5，量到最大 9.67e-07（qwen3）；
  - argmax 相同：參考前向比一個位置，裝置前向比每一個位置；top-2 差距不超過 1e-4·max|z| 的位置不算
    （量到 0 個不同）；
  - 折疊過的檔再折疊一次，輸出逐位元相同；量化模型什麼都不折疊、輸出逐位元相同、logits 相同；
  - gemma、gemma2、gemma4 拒絕且沒有輸出檔。
- `smoke`：llama 與 qwen2 的 F32 合成模型，原檔與折疊檔各跑一次 `ce --check`，兩者都和 `llm_step` 一致，
  而且兩個 CE 相差 ≤ 1e-5·max(1, CE)。

上面的「量到」來自 `sh llm/experimental/tests/run.sh --keep` 之後的 `<X_TESTS_OUT>/logs/test_e2e.log`。

**速度。** 這個引擎**不會**因為折疊而少做任何事：解碼時 norm 的核心（`rmsnorm`、`add_rmsnorm`，
以及把 add＋norm 融合進 gate／up 的路徑）照樣執行、照樣乘上 g，只是 g 變成 1.0。
所以在這個引擎裡預期解碼速度不變；這裡沒有量過速度。這個工具的價值是一個精確的轉換：
產生數學上等價、norm 權重全為 1 的 GGUF 檔。

**限制。** 只處理 F32 的消費者（量化模型實際上什麼都不會折疊）；架構清單固定；f32 儲存的乘積有一次捨入，
所以折疊檔和原檔的 logits 不是逐位元相同（誤差見上）。

### 4.2 分塊交叉熵（線上 log-sum-exp）

**算什麼。**

```
L = (1/N) · Σ_n ( LSE_v(z_n) − z_n[y_n] )
dL/dz_n = (softmax(z_n) − onehot(y_n)) / N
gH = dL/dH = Σ_塊 P_b · W_b        gW_b = P_b^T · H
```

這裡 W_b 是第 b 塊的 W 列，P_b 是這一塊的 dL/dz（N × 這一塊的列數）。

LSE 沿著詞彙分塊「線上」累加，所以 N×V 的 logits 從來不會整個存在。每一列的狀態是 (m, s)：
開始 m = −∞、s = 0；遇到一塊 logits 時，cm = 這塊的最大值（cm = −∞ 就不動）；mn = max(m, cm)；
s = s·exp(m − mn) + Σ exp(z − mn)；m = mn。最後 LSE = m + log(s)（s = 0 時是 −∞）。

**介面。** `llmx_ref_ce_full`（展開 N×V 的基準）、`llmx_ref_ce_chunked`（主機分塊版）、
`llmx_dev_ce(d, H, W, y, N, V, E, chunk, &loss, gH, cb, user, &stats)`（裝置版）。
裝置版的 H、W、gH 是裝置記憶體；`gH == 0` 而且 `cb == NULL` 時只跑第 1 遍（只算損失）；
`cb` 每一塊被呼叫一次，拿到那一塊的 dL/dW（裝置緩衝區，只在呼叫期間有效）。
`llmx_dev_open(ctx, stream, module_path)` 建立 handle：ctx 與 stream 是借來的（例如 `llm_ext_device` 的），
模擬版忽略 `module_path`，真顯卡版要給 `ops_x.cubin` 的路徑。y 必須在 [0, V)，否則回傳 -1。

裝置版每一塊的步驟：第 1 遍 `x_gemm_nt`（Z = H·W_b^T）→ 有限值檢查 → `x_lse_acc` → `x_gather`（取 z[y]）；
主機用 double 算 LSE 與損失；第 2 遍 `x_gemm_nt` → `x_softmax_scale` → `x_scatter_add`（減 1/N）→
`x_gemm_nn_acc`（累加 gH），要 gW 時再 `x_gemm_tn` 並呼叫 `cb`。有限值檢查是把每一列 logits 加總：
H 或 W 只要有一個非有限值，就會讓某個 logit 非有限，函式回傳 -1（和參考實作拒絕的輸入相同）。

**分塊 GEMM（選用：`LLMX_DEV_TILED`）。** 預設照舊用上面三個參考等級的 GEMM（一個執行緒一個輸出）。
`llmx_dev_open` 讀一次環境變數：`LLMX_DEV_TILED=1`（沒有設這個變數時，`LLM_X5090=1` 也算）讓兩遍裡的三個大
GEMM——logits 的 `x_gemm_nt`、gH 的 `x_gemm_nn_acc`、gWb 的 `x_gemm_tn`——改用 `x_gemm_nt_tile`、
`x_gemm_nn_acc_tile`、`x_gemm_tn_tile`，每個輸出分塊一個 256 執行緒的 CTA（分塊大小 64×32、32×32、64×64）；
有限值檢查（只有一行輸出）仍用 `x_gemm_nn_acc`。`LLMX_DEV_TILED=0` 強制用未分塊的核心；有設但是空字串
（`LLMX_DEV_TILED=`）也是關，和其他 `LLM_X5090` 部分的變數相同（即使同時設了 `LLM_X5090=1`）；其他值讓
`llmx_dev_open` 失敗。`llmx_dev_tiled(d)` 回報這個 handle 用哪一種；`llm_x` 的 `ce`、`bench`、`selftest` 都印一行
`GEMM 模式：分塊…` 或 `GEMM 模式：未分塊…`。排程、緩衝區、`llmx_dev_stats` 與發射次數都不變。`LLMX_DEV_TILED=1` 而 `ops_x.cubin`
裡沒有這三個核心時 `llmx_dev_open` 失敗（訊息要你重新產生 `ops_x.cubin`）；只靠 `LLM_X5090=1` 時改印一行說明，
照用未分塊的核心。

每個輸出仍是一個 fp32 累加器、從 +0 開始、k 由小到大用 fma 累加（規則寫在 `kuda/experimental/ops/x_gemm_tile.h`）。
nvcc 13.5 把未分塊核心的 `acc += a[k]*b[k]` 編成 FFMA（sm_120 的反組譯裡只有 FFMA、沒有 FMUL），所以真卡上
兩種模式的結果**應該**逐位元相同：**未在 RTX 5090 上驗證**。這個預期假設 nvcc 用預設的 `--fmad=true`，而且
`NVCC_FLAGS` 裡沒有改變 FMA 合併的參數（例如 `--fmad=false`）：分塊版明寫 `__fmaf_rn`，未分塊版靠 nvcc 合併，
關掉合併時未分塊版變成 FMUL＋FADD，兩種模式就不再逐位元相同。主機上檢查到的：分塊版的 GPU 本體在 SIMT 模擬器裡
和主機上的 fma 規則逐位元相同（`test_x_gemm_tile_emu`，含不整除分塊的形狀、K = 0、乘積全部下溢成 −0 的情形、
inf 與 NaN，以及 4 個會被抓到的變異）；CPU 模擬器上兩種模式跑同一份 C 對應版本，`test_dev` 檢查損失、gH、
每一塊 gW 逐位元相同、發射次數相同；`--wrap` 版另外逐次檢查兩遍的每一個發射：每個大 GEMM（第 1 遍與第 2 遍的
logits `x_gemm_nt`、寫進 gH 的 `x_gemm_nn_acc`、gWb 的 `x_gemm_tn`）都換成 `_tile` 版本、grid 是分塊數，C、M、N、K
和預設模式相同，有限值檢查的 `x_gemm_nn_acc`（N = 1）沒有換，其他發射和預設模式相同。因為模擬器上兩種模式算出
同樣的位元，GPU 本體只在 SIMT 模擬器裡檢查過；真卡上要靠第 5 節步驟 6。
nvcc 13.5（sm_120）：三個核心 55、48、62 個暫存器，沒有溢出，共享記憶體 13312、9216、17408 位元組。

速度只有估計（分析，不是量測）：N = 64、V = 152064、E = 3584 時，四個 GEMM 遍從約 79–126 ms 降到約 7–14 ms，
完整梯度的 CE 從約 81–136 ms 降到約 9–22 ms；`x_gemm_nn_acc_tile` 只有 2×2 的輸出、讀共享記憶體的次數相對多，
是三個裡最慢的。待 RTX 5090 實測（第 5 節步驟 6）。

**另外三個選用部分（`LLMX_DEV_KEEP`、`LLMX_DEV_STORE_Z`、`LLMX_DEV_FUSED_P1`）。** 同樣在 `llmx_dev_open` 讀一次；
`1` 是開，`0`、空字串或沒設是關，其他值讓 `llmx_dev_open` 失敗。`LLM_X5090=1` 不會打開它們（只打開分塊 GEMM）。
`llmx_dev_modes(d)` 回報這個 handle 開了哪些（`LLMX_DEV_MODE_*` 位元）；有開時 `llm_x` 的 `ce`、`bench`、`selftest`
在 `GEMM 模式` 那一行下面多印一行 `其他選用部分：…`，都沒開時輸出和以前一樣。

- `LLMX_DEV_KEEP=1`：裝置暫存區留在 handle 裡，下一次呼叫沿用；只會變大（每一種緩衝區一格，太小時在需要它的那次
  呼叫開頭先釋放再配置，所以峰值不會同時有新舊兩塊）。結果逐位元相同。代價是呼叫之間暫存區一直佔著（gWb 是
  C·E·4 位元組，chunk = 8192、E = 3584 時約 117 MB）；`llmx_dev_trim(d)` 把它還回去（回傳釋放的位元組數），
  `llmx_dev_close` 也會。
- `LLMX_DEV_STORE_Z=1`：要梯度（兩遍）時，第 1 遍把每一塊的 logits 寫進一塊 N×V 的緩衝區（第 b 塊放在 N·row0 的位置，
  排列和分塊緩衝區相同），第 2 遍直接用，不再跑 `x_gemm_nt`。第 2 遍重算出來的本來就是同一個核心對同樣輸入的結果，
  KL 第 1 遍在 id 位置寫的 −∞ 也正好被第 2 遍的 `x_scatter_set` 蓋掉，所以損失、gH、gW 逐位元相同。代價是 N·V·4 位元組：
  超過 `LLMX_DEV_STORE_Z_MB`（MiB，預設 1024）而且不只一塊時，這次呼叫照原來的兩遍排程跑。`llmx_dev_stats` 的
  `stored_logits` 說這次用了哪一種（1 時 `peak_logit_bytes` 是 N·V·4）。只算損失（一遍）時不存。
- `LLMX_DEV_FUSED_P1=1`：CE 的第 1 遍（只有 `llmx_dev_ce`；KL 的排程不變）每一塊改成兩個發射：`x_ce_p1_tile` 一邊
  分塊算 logits（規則和 `x_gemm_nt_tile` 相同），一邊在收尾時把每一列、每 32 欄的最大值、exp 總和與有限值旗標寫進
  一張表（3·N·⌈C/32⌉ 個 float，放在 logits 緩衝區裡；存 logits 時另外配置），也順便取出 z[y]；`x_lse_fold` 每一列
  一個 CTA，用固定的樹狀順序把表併進線上 LSE 狀態。取代的是有限值檢查、`x_lse_acc`、`x_gather` 三個（前兩個是一個
  執行緒走完一整列）。**會改變 fp32 的捨入**：總和的順序不同（順序寫在 `kuda/experimental/ops/x_ce_p1.h`），所以損失
  與第 2 遍用的 lse 和預設模式只在 fp32 誤差內一致，不是逐位元相同。有限值檢查變成旗標（+0 或 NaN）：一列 logits
  每個都有限、只是加總起來超過 FLT_MAX 時，預設模式拒絕、這個模式接受；H 或 W 有 NaN／Inf 時兩者回傳同樣的錯誤。

主機上檢查到的：`test_dev` 對 `LLMX_DEV_KEEP` 與 `LLMX_DEV_STORE_Z`（也試了 1 MiB 的上限，會退回兩遍排程）在變大又
變小的形狀上和預設 handle 逐位元比較損失、gH、每一塊 gW；`--wrap` 版另外確認 `LLMX_DEV_KEEP` 重複同樣的呼叫時不再
配置、`llmx_dev_trim` 把每個位元組還回去，`LLMX_DEV_STORE_Z` 少了每塊一次發射、真的配置了 N×V 的緩衝區，並且在這幾個
組合上對每一個 ku* 呼叫做故障注入。整個 FP64 形狀矩陣再用 `LLMX_DEV_STORE_Z`＋`LLMX_DEV_FUSED_P1`＋`LLMX_DEV_TILED`
跑一次，容許誤差和預設模式相同（發射次數、統計值與記憶體上限照這些模式的排程檢查）。兩個新核心的 GPU 本體在 SIMT
模擬器裡和 `x_ce_p1.h` 的順序逐位元相同（`test_x_ce_p1_emu`），C 對應版本跑的是同一個順序，所以模擬器上的測試涵蓋的就是
GPU 的排程。`x_gemm_tile.h` 為了收尾函式改寫過；三個分塊 GEMM 用 nvcc 13.5（sm_120）編出的機器碼和改寫前逐行相同。
nvcc 13.5（sm_120）：`x_ce_p1_tile` 55 個暫存器、`x_lse_fold` 34 個，都沒有溢出，共享記憶體 13312 與 3072 位元組。
**未在 RTX 5090 上驗證。**

速度只有估計（分析，不是量測），N = 64、V = 152064、E = 3584、分塊 GEMM 已開：`LLMX_DEV_FUSED_P1` 省掉第 1 遍逐列的
核心（約 1.4–6.8 ms）、每塊兩次發射（約 0.1–0.3 ms）和第 1 遍 logits 的寫入再讀回，只算損失時約從 3.5–12 ms 降到
1.8–3.6 ms（兩個數字出自同一份分析；之後的數字是分塊 nt GEMM 加上 `x_lse_fold` 的時間，那份分析假設一次發射涵蓋整個
V、用 64×64 的分塊，這裡是每塊一次發射、用 `x_gemm_nt_tile` 的 64×32 分塊，可能比它慢）；`LLMX_DEV_STORE_Z` 省掉第 2 遍的
`x_gemm_nt`（一次 2.18 GB 的 W 讀取），約 1.0–3.5 ms，多用 38.9 MB；`LLMX_DEV_KEEP` 省掉每次呼叫十幾次的
`kuMemAlloc`／`kuMemFree`，約 0.1–0.6 ms。全部待 RTX 5090 實測（第 5 節步驟 7）。沒有做的：KL 的融合第 1 遍
（要在分塊裡套用 top-K 遮罩）與線上累加 gH 的單次讀 W 排程（要另一種累加順序，而且收益取決於 L2 是否留得住 W 的一塊）。

**峰值記憶體。** 裝置上唯一的 logits 緩衝區是 N × min(C, V) 個 float，也就是
`N·min(C,V)·4` 位元組；不分塊需要 `N·V·4`。兩個數字都在 `llmx_dev_stats` 的
`peak_logit_bytes`、`full_logit_bytes` 裡（由大小計算，不是查詢裝置）。其他的暫存都是 O(N)、O(N·K) 或 O(C)，
要 gW 時再加一塊 C·E。`test_dev` 的 `--wrap` 版檢查（這裡 C = min(chunk, V)，CE 時 K = 1）：
一次呼叫額外的裝置記憶體峰值 ≤ 4·(N·C + 8N + C + 3N·K + C·E〔有 cb 時〕) 位元組、沒有洩漏，
而且單一配置不超過 4·max(N·C, N·K, C, C·E〔有 cb 時〕) 位元組，所以 chunk < V 時不會配置 N×V 的 logits。
舉例（由公式計算，不是量測）：N = 2048、V = 152064 時，不分塊要 1,245,708,288 位元組，
chunk = 4096 時是 33,554,432 位元組。
選用部分改變的地方：`LLMX_DEV_STORE_Z` 存 logits 時 logits 緩衝區是 N·V（這正是它的用途，有上限，見上面）；
`LLMX_DEV_FUSED_P1` 不配置 `ones[C]`，部分和表放在 logits 緩衝區裡（緩衝區至少 3·N·⌈C/32⌉ 個 float；存 logits 時另外配置
這張表）；`LLMX_DEV_KEEP` 的暫存區在呼叫之間留著，所以「呼叫結束時沒有洩漏」改成「`llmx_dev_trim` 之後沒有洩漏」。

**命令列（模擬器）：**

```sh
llm/build/x_sim/llm_x ce llm/build/x_demo/llama.gguf --cubin kuda/cubin \
    --ids 1,7,42,3,99,200,5,17 --chunk 64 --check
```

`ce` 用引擎算位置 0..n−2 的隱藏狀態（`llm_ext_hidden`），把 lm_head 以 F32 上傳，再用 `llmx_dev_ce` 算
預測 `ids[1..n-1]` 的平均交叉熵。在模擬器上的輸出（節錄）：

```
平均交叉熵 CE = 5.765076027
logits 緩衝區峰值：1792 位元組（N×min(chunk,V)×4）；不分塊需要 7168 位元組（N×V×4）
對照（穩定版 llm_step 的 logits）CE = 5.765076030
差距 |ΔCE| = 2.473e-09（容許 5.8e-05）：一致
```

選項：`--cubin <ops.cubin|目錄>`（必填，和 `llm --cubin` 相同）、`--ids`（至少 2 個）、
`--chunk <C>`（預設 4096）、`--ctx <n>`（KV 長度，預設＝ids 的個數）、`--module <ops_x.cubin>`（模擬版忽略並印注意）、
`--check`（另外用穩定版 `llm_step` 的 logits 算一次 CE；差距超過 1e-5·max(1,CE)〔F32 lm_head〕或
1e-4·max(1,CE)〔其他型別〕時結束碼 1）。結束碼：0 成功、1 失敗、2 用法錯誤。

**測試實際檢查的條件。**

- `test_ref`（double）：分塊＝不分塊，chunk ∈ {1, 2, 5, 7, V−1, V, V+11, 1000}，損失與梯度 ≤ 1e-13；
  中央有限差分（h = 1e-6）的梯度絕對誤差 ≤ 1e-7。
- `test_dev`（裝置 f32 對 FP64）：|dL| ≤ 1e-5·max(1, |L|)；梯度逐範數 max|dev − ref| / max|ref| ≤ 3e-5。
  沒有達到這個指標的梯度可以經由兩個**計數且有上限**的退而求其次指標通過（見 4.4）。
  形狀：N ∈ {1, 3, 64} × V ∈ {1, 2, 53, 257, 1000} × E ∈ {1, 8, 256} × 兩種 logit 尺度 ×
  chunk ∈ {1, 7, 64, V−1, V, V+5, 4096}，外加剛好落在塊邊界的目標、各種模式（只算損失、只要 gH、只要 cb、兩者都要）、
  cb 中止、統計值與發射次數、每一條錯誤路徑。量到的最大誤差（直接達到主要指標的情形）：
  損失 1.17e-06、gH 5.98e-06、gW 6.06e-06（`test_dev.log` 的 `worst device-vs-FP64 errors` 段落）。
- `test_e2e`（b）：llama、mistral、qwen2、qwen3、phi3，F32 與量化，chunk ∈ {1, 7, 64, V−1, V, V+11}：
  `llm_x` 的 `ce` 程式路徑算的 CE 和用穩定版 `llm_step` logits 算的 CE 相差 ≤ 1e-5·max(1,CE)（F32 lm_head）或
  1e-4·max(1,CE)（量化）。另外每個模型用 chunk = 7 算一次 gH，對照 (softmax − onehot)/N 乘 lm_head 列，
  容許 3e-5（F32）／1e-4（量化）。量到的最大 |ΔCE| 是 4.75e-06（qwen3 量化，CE ≈ 68.75，容許 6.9e-03），
  gH 最大 1.88e-06（mistral 量化）。

**限制。**

- `ce` 只支援 `llm_ext_hidden` 允許的架構（llama、mistral、qwen2、qwen3、gemma、gemma2、phi3），而且
  lm_head 之後不能有 softcap：GGUF 帶有 `final_logit_softcapping`（大於 0）的檔會被拒絕，一般的 gemma、gemma2
  都是；位置數不能超過 KV 長度。
- lm_head 的檔案型別要是 `llm_ext_head_rows_f32` 能讀的：F32、F16、BF16、Q4_0、Q8_0、Q4_K、Q5_K、Q6_K。
  `--check` 只接受 F32、BF16、Q8_0、Q4_K、Q6_K（原因見第 7 節）。設了 `LLM_Q4F` 時 lm_head 介面回報錯誤。
- 裝置路徑全部是 f32；`lse` 以 f32 傳給核心，梯度有約 2^-24·max(1,|lse|)/N 的絕對解析度下限。

### 4.3 Top-K＋尾桶 KL 蒸餾損失

**算什麼。** 白箱蒸餾、老師和學生用同一套詞彙。老師每個位置只給 K 個 token（集合 S）的 logits、
整列的 logZ_T（全詞彙的 LSE），以及可選的尾桶機率 log p_T(tail)。其餘 V−K 個 token 合成一個「尾桶」：

```
p_T(v)    = exp(z_T[v] − logZ_T)            v ∈ S
p_T(tail) = exp(log_ptail)，沒給時 = max(0, 1 − Σ_S p_T)
q_tail    = p_S(tail) = 學生在 S 以外的機率總和
KL_tail   = Σ_{v∈S} p_T(v)·log(p_T(v)/p_S(v)) + p_T(tail)·log(p_T(tail)/q_tail)
```

**它到底是什麼。** KL_tail **正好**是老師和學生都「粗化」成 K+1 個結果（K 個保留的 token＋一個尾桶）之後的
KL 散度。它是全詞彙 KL 的**下界**：

```
KL_full = KL_tail + p_T(tail) · KL( p_T(·|tail) ‖ p_S(·|tail) )  ≥  KL_tail
```

只有在兩個分布於尾桶內部的形狀（條件分布）相同時才相等。它**不是**全詞彙 KL 本身。
和「只在 S 上重新正規化」的 top-K KL 相比，它沒有正規化的偏差：
KL_tail = KL_bin(P_T(S) ‖ P_S(S)) + P_T(S)·KL_renorm。

**梯度**（對學生 logits，平均於 N）：u ∈ S 時是 p_S(u) − p_T(u)；u ∉ S 時是 p_S(u)·(1 − r)，
r = p_T(tail)/q_tail。數值上不夾值：log q_tail 用第二個、遮掉 S 的線上 LSE 算（LSE_tail − LSE），
不用 1 − Σ p_S；裝置路徑在 P_S(S) ≤ 1/2 時改用 LSE + log1p(−P_S(S))。p_T(tail) ≤ 0 時尾桶項與 r 都是 0。

**介面。** `llmx_topk`（老師資料）、`llmx_topk_from_logits`（從完整的老師 logits 建資料：每列取最大的 K 個，
同分時 id 小的優先，logZ 與 log_ptail 用 double 和遮罩 LSE 算）、`llmx_ref_kl_tail`（H、W 形式）、
`llmx_ref_kl_tail_logits`、`llmx_ref_kl_full_logits`、`llmx_ref_kl_topk_renorm_logits`（分析用基準）、
`llmx_dev_kl_tail`（裝置版，參數同 `llmx_dev_ce`，y 換成 `llmx_topk`）。

**老師資料格式**（`llmx_topk`，陣列都是呼叫端擁有的主機陣列）：

| 欄位 | 大小 | 內容 |
|---|---|---|
| `K` | — | 每個位置的 id 數，1 ≤ K ≤ V |
| `ids` | N·K 個 `int` | 同一列不重複，每個都在 [0, V) |
| `logit` | N·K 個 `double` | 老師在這些 id 的 logits |
| `logZ` | N 個 `double` | 老師整列（全詞彙）的 LSE |
| `log_ptail` | N 個 `double` 或 `NULL` | log p_T(tail)，可以是 −∞；`NULL` 時由 1 − Σ_S p_T 推出（尾桶很小時會失去精度） |

**驗證規則**（主機參考與裝置路徑相同；違反時回傳 -1，裝置路徑在 `llmx_dev_error` 指出哪一列）。
除了上表的結構規則（重複 id、超出範圍、NaN、+∞ 的 logit 或 log_ptail、非有限的 logZ），
以 p_T(i) = exp(logit[i] − logZ)（double，−∞ 算機率 0）計算，一列在下列情形被拒絕，
`LLMX_TEACHER_TOL` = 1e-2：

- 某個 logit[i] − logZ > `LLMX_TEACHER_TOL`（某個桶明顯大於 1）；
- 有給 log_ptail，而且 log_ptail > `LLMX_TEACHER_TOL`；
- 有給 log_ptail，而且 |Σ_S p_T(i) + exp(log_ptail) − 1| > `LLMX_TEACHER_TOL`；
- 沒給 log_ptail，而且 Σ_S p_T(i) > 1 + `LLMX_TEACHER_TOL`；
- K == V、有給 log_ptail，而且 exp(log_ptail) > `LLMX_TEACHER_TOL`；
- K == V、沒給 log_ptail，而且 |Σ_S p_T(i) − 1| > `LLMX_TEACHER_TOL`（沒有尾桶能接住少掉的質量；結果和給 log_ptail = −∞ 相同）。

**K == V 的規則。** 學生的尾桶是空的，所以老師的尾桶項被丟掉：通過上面規則的 log_ptail（尾桶質量最多
`LLMX_TEACHER_TOL`，例如別的工具留下的捨入殘值 log(1e-16)）一律當成 0，主機參考與裝置路徑一致；
損失與梯度和 log_ptail = −∞（或 `NULL`）時相同。K < V 時學生尾桶一定有質量：學生 logits 必須是有限值
（有非有限值時回傳 -1），而 log q_tail 在對數域裡算，不會變成 −∞，所以學生尾桶極小時損失很大，但仍是有限值。

老師資料**不會**被重新正規化。在容許範圍內，損失就是上面的公式套在給定的桶上；回傳的梯度只在
「資料不一致」的程度內等於 d loss / d z：它省略了每個詞彙項上的 p_S(u)·(Σ_S p_T(i) + p_T(tail) − 1)/N
（用 `llmx_topk_from_logits` 建的資料只有捨入等級的差）。

**命令列。** `llm_x` 沒有專門的 KL 子命令；裝置版 KL 由 `llm_x selftest` 與 `llm_x bench` 執行：

```sh
llm/build/x_sim/llm_x selftest
llm/build/x_sim/llm_x bench --n 8 --v 300 --e 32 --k 4 --chunk 64 --iters 1
```

`selftest` 最後一行是 `llm_x selftest: 59 passed, 0 failed`；裡面有下面的算例和一組對抗性案例
（K == V、學生尾桶 < 1e-7、r 接近 1、log r > 88、chunk = 1、H 有 NaN、W 有 +Inf 或 NaN）。
`bench` 印出四項（CE／KL × 只算損失／損失＋梯度）的每次耗時、發射次數與 logits 峰值；
在模擬器上量到的是 CPU 模擬器本身的耗時，和 GPU 效能無關。

算例（V = 3、K = 2，老師 logits (0, 0, 0)，學生 (0, 0, −5)，S = {0, 1}）：KL_renorm = 0，
KL_tail = KL_full = 1.2645648698（尾桶只有一個 token，所以兩者相等），梯度 (0.164988, 0.164988, −0.329976)。

**測試實際檢查的條件。**

- `test_ref`（double）：KL_tail 等於直接算的 (K+1) 桶 KL（200 組，相對誤差 ≤ 1e-13）；
  200 組隨機案例 KL_tail ≤ KL_full；上面的分解式；條件尾桶相同時 KL_tail == KL_full；
  和 renorm KL 的關係式（≤ 1e-12）；有限差分梯度（h = 1e-6，≤ 1e-7）；K == V 與 logits ±700 的邊界案例；算例。
- `test_dev`（裝置 f32 對 FP64）：容許誤差同 4.2，也適用 4.4 的退而求其次指標。K ∈ {1, 2, 8, 32, V}，
  有給與沒給 log_ptail，老師 id 打亂順序跨過塊邊界；老師＝學生時梯度為 0；刻意做出 q_tail < 1e-7 的案例；
  r 接近 1 的案例**只用主要指標**（不允許退而求其次）；每一條驗證規則剛好在邊界內外各測一次。
  量到的最大誤差（直接達到主要指標的情形）：損失 5.00e-06、gH 3.00e-05（印到三位有效數字時等於容許值）、
  gW 2.02e-05。
- `test_e2e`：學生用模型自己的 lm_head 與 `llm_ext_hidden`，老師資料由同一家族另一種精度的模型的
  `llm_step` logits 經 `llmx_topk_from_logits` 建出，K ∈ {1, 8, V}，對照 `llmx_ref_kl_tail_logits`
  套在學生 `llm_step` logits 上；老師＝學生時損失與梯度約為 0。量到 gH 最大 3.17e-06。

**限制。** 老師與學生必須用同一套詞彙；KL_tail 是下界，不是全詞彙 KL；`llm_x` 沒有從真實模型算 KL 的子命令；
裝置路徑是 f32，限制同 4.2。

**品質：不能宣稱有優勢。** 負責人自己的隔離主張清單（quarantined claims）的 C6 項記載：在一次比較裡，尾桶這一組輸給了
有偏的 top-k 那一組，而那次比較本身已經標成無效、必須重跑；所以不能宣稱尾桶損失在品質上有任何優勢（這裡的 C6 是那份清單的
編號，不是規則 C6）。

### 4.4 裝置測試接受的退而求其次指標

`test_dev` 對裝置路徑的梯度先用主要指標 max|dev − ref| / max|ref| ≤ 3e-5。沒達到的，可以經由下面兩個指標之一通過；
每一次都會被計數並印在 `test_dev.log` 的量測段落，最後再用上限檢查（數量或最大值超過就失敗）：

| 指標 | 意義 | 上限 | 量到 |
|---|---|---|---|
| 抵銷尺度 | 改用 Σ\|G\|·\|W\|（gH）或 Σ\|G\|·\|H\|（gW）當分母，仍是 3e-5。f32 內積的誤差和各項絕對值的總和成正比，結果本身因為 G 每列加總為 0 而互相抵銷時特別小 | 次數 ≤ 130；這些次數用主要指標算的最大值 ≤ 1e-3 | 120 次；對抵銷尺度最大 2.77e-05；主要指標最大 7.05e-04 |
| f32 解析度下限 | `lse` 以 f32 傳給核心，每個梯度項有約 2^-24·max(1,\|lse\|)/N 的絕對誤差（幾乎收斂的列梯度就這麼小）；誤差在這個下限的 4 倍內就接受 | 次數 ≤ 45；誤差／下限 ≤ 0.40；主要指標最大值 ≤ 8e-3 | 39 次；誤差／下限 0.32；主要指標最大 6.04e-03 |

另外，參考梯度整個低於 f32 正規數範圍（max|ref| < FLT_MIN）的情形改用 FLT_MIN 當分母；這次量到 0 次。
測試資料用固定種子，所以這些數字對同一個建置是固定的；精度退步會表現成次數變多或誤差變大。
量測命令：`sh llm/experimental/tests/run.sh --keep`，再看 `<X_TESTS_OUT>/logs/test_dev.log` 最後的段落。

### 4.5 無分支分段稀疏公式網路（`formula` 模組）

**算什麼。** 一個小網路（例如控制、價值或策略的頭）寫成 M 個子表的和；輸入 x[0..n-1]，輸出 o = 0..K-1：

```
f_o(x) = Σ_m ( b[m][k_m(x)][o] + Σ_{j∈S_m} w[m][k_m(x)][o][j] · x[j] )
k_m(x) = Σ_{d<D_m} 2^d · 1[ <a[m][d], x> + c[m][d] > 0 ]      ∈ {0, …, 2^D_m − 1}
```

子表 m 有 D_m 個共用的超平面閘（「oblivious」：每個閘都一定會算，D_m 個符號位元組成桶的編號）、一個稀疏的
支撐集 S_m，以及 2^D_m 個桶，每個桶是支撐集上的仿射函數。K > 1 時同一個子表的全部輸出共用同一個桶編號。
求值不需要依資料而走的分支、除法或超越函數：閘是比較轉成位元，桶是查表，其餘是乘加。

**出處與範圍。** 這個模組算的是這個 fork 的作者的研究裡分段公式網路的函數形式（形式的出處是「Piecewise FormulaNet V5」）。
它是照上面的公式寫的參考實作，不是原始研究的程式碼。這裡**沒有**附任何訓練好的模型、訓練器，也沒有把現有模型檔
轉成 `.fnet` 的轉換器；要用時，模型由呼叫端自己的程式產生（例如用下面的 Python 橋接寫出）。其他機器上的量測
都沒有在這裡重現，這份文件也沒有引用；本節的數字全部是這台主機上量的。

**介面**（[formula/include/fnet.h](formula/include/fnet.h)，以它為準）：

- 模型容器：`fnet_model_new`／`fnet_model_free`／`fnet_model_validate`；決定性的隨機模型 `fnet_model_random`。
- `.fnet` 文字格式的讀寫：`fnet_load_mem`／`fnet_load_file`（全部驗證；錯誤回報行號與正體中文原因，空的文字沒有行號：`檔案是空的（第一行應該是「fnet 1」）`）、
  `fnet_write_mem`／`fnet_save_file`（十六進位浮點數，寫出再讀回逐位元相同）。格式與上限在 fnet.h 第 3 節。
- 求值：`fnet_eval`（float，照 fnet.h 第 2 節規定的運算順序；`FNET_MODE_SEPARATE` 分開乘加或 `FNET_MODE_FMA`
  融合乘加）、`fnet_bucket`（某個子表的桶編號）、`fnet_eval_ref`（double 參考）。
- `fnet_emit_c`：產生一個自足的 C 標頭，定義 `static inline void NAME(const float *x, float *y)`（K = 1 時另有
  `NAME_scalar`），常數都寫死在裡面，做的運算和 `fnet_eval` 同一模式完全相同。函式本體沒有 if、?:、&&、||、
  迴圈、除法或函式呼叫。用 `-ffp-contract=off` 編譯才保證和 `fnet_eval` 逐位元相同（gcc 的 GNU 模式預設會在
  有 FMA 的目標上合併乘加）。

**工具 `fnetc`**（`build.sh sim` 建成 `llm/build/x_sim/fnetc`；子命令 `check`、`emit`、`eval`、`gen`、`bench`，
`fnetc --help` 印用法；結束碼 0 成功、1 失敗、2 用法錯誤）。在這台主機上實際執行的結果：

```sh
sh llm/experimental/build.sh sim
mkdir -p llm/build/fnet_demo
llm/build/x_sim/fnetc gen --inputs 4 --outputs 2 --tables 2 --gates 2 --support 2 --seed 7 -o llm/build/fnet_demo/small.fnet
llm/build/x_sim/fnetc check llm/build/fnet_demo/small.fnet
```

```text
格式正確：inputs 4、outputs 2、tables 2、係數 68 個、depth 2 到 2、support 最多 2 個
```

```sh
llm/build/x_sim/fnetc eval llm/build/fnet_demo/small.fnet 0.5 -1 0.25 2
```

```text
# 模式：分開乘加；每行：輸出編號、float 求值器（十進位與十六進位）、double 參考
y[0] = 3.175704 (0x1.967d78p+1)  ref = 3.1757040023803711
y[1] = 1.37043619 (0x1.5ed4e8p+0)  ref = 1.3704361915588379
```

產生 C 標頭，再用一個小程式呼叫它：

```sh
llm/build/x_sim/fnetc emit llm/build/fnet_demo/small.fnet -o llm/build/fnet_demo/small.h --name small
```

```text
已寫出 llm/build/fnet_demo/small.h：函式 small（分開乘加）
```

```c
/* llm/build/fnet_demo/demo.c */
#include <stdio.h>
#include "small.h"

int main(void)
{
    const float x[4] = { 0.5f, -1.0f, 0.25f, 2.0f };
    float y[2];

    small(x, y);
    printf("y[0] = %.9g (%a)\ny[1] = %.9g (%a)\n", y[0], y[0], y[1], y[1]);
    return 0;
}
```

```sh
cc -std=c99 -O2 -Wall -Wextra -ffp-contract=off -I llm/build/fnet_demo llm/build/fnet_demo/demo.c -o llm/build/fnet_demo/demo
llm/build/fnet_demo/demo
```

```text
y[0] = 3.175704 (0x1.967d78p+1)
y[1] = 1.37043619 (0x1.5ed4e8p+0)
```

輸出和 `fnetc eval` 的 float 結果逐位元相同（gcc 與 clang 都一樣）。

**從 Python 帶入模型（`formula/py/fnetpy.py`）。** 訓練程式手上有模型的陣列時，用這個檔把它寫成 `fnetc` 接受的
`.fnet`，也可以用它讀、檢查、求值，和 C 工具互相比對。它是一個檔，不必建置；Python 3.8 以上，只用標準函式庫，
numpy 可有可無（見下面）。完整的說明在檔案開頭的英文 docstring（以它為準）。用 `python3 -B` 執行，或在 import
它之前設 `PYTHONDONTWRITEBYTECODE=1`，這樣原始碼目錄裡不會出現 `__pycache__`。

匯出的程式必須遵守的約定（和 fnet.h 第 1、2 節相同）：

- 閘是 `c + Σ a_i·x_i > 0`，**嚴格**大於：閘的值剛好是 0（+0 或 −0）或 NaN 時那一位是 0。
- 桶編號的第 d 位是第 d 個閘：第 0 個閘是**最低**位。
- `bias` 的索引是 [桶][輸出]；`weight` 的索引是 [桶][輸出][支撐集裡的位置]（不是輸入編號）。
- 閘的各項照列出的順序相加，順序是模型的一部分；係數為 0 而有列出的項照樣保留、照樣計算。
- 每個值都是 IEEE binary32：讀進來時捨入到 binary32（最近偶數）；非有限值或超出 binary32 範圍是錯誤。
- 上限同 fnet.h 第 3 節（輸入 65536、輸出 1024、子表 65536、depth 16、存放的浮點數總數 2^24、文字 2^30 位元組）。

模型是一般的 Python 資料：

```text
{"n_in": n, "n_out": K,
 "tables": [{"gates": [(c, [(i, a), ...]), ...],   # D = len(gates)
             "support": [i0, i1, ...],             # 嚴格遞增
             "bias": B,                            # B[2^D][K]
             "weight": W}, ...]}                   # W[2^D][K][len(support)]
```

不認得或缺少的鍵都是錯誤；索引要是整數（bool 與 float 拒絕）；值可以是 int、float、numpy 的純量或陣列、
`fractions.Fraction`、`decimal.Decimal`（每一個都從它的值精確地捨入一次）。介面（細節見 docstring）：

- `FnetError`（`ValueError` 的子類別；文字錯誤時 `.line` 是行號，否則 0）。
- `normalize`／`validate`：檢查 fnet.h 第 3 節的每一條規則，錯誤訊息用正體中文指出子表、閘、項、列（桶）與輸出。
- `dumps`／`write`：寫出和 `fnet_write_mem` 對同一個模型完全相同的位元組；`loads`／`read`：讀入 fnet.h 第 3 節的完整語法，
  錯誤訊息和 C 讀入器相同（`第 N 行：…`）。
- `from_dense(n_in, n_out, tables)`：從稠密陣列建模型。每個子表是 `gate_c` c[D]、`gate_a` A[D][n]（D = 0 時可省略）、
  `bias` B[2^D][K]、`weight` W[2^D][K][n]（對全部輸入的稠密陣列），可選 `support`。閘的項是捨入後係數不為 0 的輸入
  （依編號遞增）；沒給 `support` 時，支撐集是在任何桶、任何輸出有非零權重的輸入；給了 `support` 而它外面有非零權重
  是錯誤，不會悄悄丟掉。
- `eval_ref(model, x)`：binary64，順序同 `fnet_eval_ref`；`eval_f32(model, x, fma=False)`：fnet.h 第 2 節的 binary32
  順序（x 先捨入到 binary32）；`bucket(model, t, x, mode)`，mode 是 `"separate"`、`"fma"` 或 `"ref"`。
- `load_npz`／`save_npz`：下面的 npz 版面。
- `round_f32`、`format_hex`、`parse_float`、`count_coefs`、`main`。

**npz 版面**是這個模組自己的約定（不是任何現有模型檔的格式），訓練程式可以直接用 `numpy.savez` 存成這樣。
陣列名稱（m 是子表編號，十進位、不加前導零；其他名稱一律是錯誤；用 `allow_pickle=False` 讀，object 陣列拒絕）：

| 名稱 | 形狀 | 內容 |
|---|---|---|
| `n_in`、`n_out`、`n_tables` | `()` 或 `(1,)` | 整數純量 |
| `t<m>_gate_c` | [D] | 閘的常數（D 可以是 0） |
| `t<m>_gate_a` | [D][n_in] | 稠密的閘：係數為 0 的丟掉，其餘依輸入編號遞增相加 |
| `t<m>_gate_nnz`、`t<m>_gate_idx`、`t<m>_gate_coef` | [D]、[Σnnz]、[Σnnz] | 稀疏的閘（三個一起給）：每個閘的項數、輸入編號、係數；照列出的順序保留（含 0）與相加 |
| `t<m>_support` | [s] | 可選；嚴格遞增 |
| `t<m>_bias` | [2^D][n_out] | 偏差 |
| `t<m>_weight` | [2^D][n_out][n_in] 或 [2^D][n_out][s] | 稠密（沒給 `t<m>_support` 時支撐集是有非零權重的輸入）；有 `t<m>_support` 時也可以是緊湊的 [s]，或支撐集外都是 0 的稠密形狀 |

D > 0 時閘要剛好用一種形式給（D = 0 時不用給）。浮點陣列可以是任何實數浮點或整數 dtype，整數陣列可以是任何整數
dtype；bool、複數、字串與 object 陣列拒絕。`save_npz` 寫稀疏的閘、有 `t<m>_support` 與緊湊的權重。

命令列（訊息是正體中文；結束碼 0 成功、1 失敗、2 用法錯誤）：

```sh
python3 -B llm/experimental/formula/py/fnetpy.py check <模型.fnet>              # 同 fnetc check 的摘要行
python3 -B llm/experimental/formula/py/fnetpy.py eval <模型.fnet> [--fma] <x0> ...  # 同 fnetc eval 的格式
python3 -B llm/experimental/formula/py/fnetpy.py from-npz <輸入.npz> -o <輸出.fnet>
python3 -B llm/experimental/formula/py/fnetpy.py selftest [--fnetc <路徑>] [--work <目錄>]
python3 -B llm/experimental/formula/py/fnetpy.py --help
```

一個算例（在這台主機上實際執行；先照上面建好 `fnetc` 並建立 `llm/build/fnet_demo`）。`llm/build/fnet_demo/export.py`：

```python
import sys
sys.path.insert(0, "llm/experimental/formula/py")
import fnetpy

# 3 inputs, 2 outputs; table 0 has one gate (2 buckets), table 1 none
m = fnetpy.from_dense(3, 2, [
    {"gate_c": [-0.5], "gate_a": [[1.0, 0.0, 0.25]],
     "bias": [[0.0, 1.0], [2.0, -1.0]],
     "weight": [[[0.5, 0.0, 0.0], [0.0, 0.0, -1.0]],
                [[1.5, 0.0, 0.0], [0.0, 0.0, 2.0]]]},
    {"gate_c": [], "bias": [[0.1, 0.0]],
     "weight": [[[0.0, 3.0, 0.0], [0.0, 0.0, 0.0]]]},
])
fnetpy.write(m, "llm/build/fnet_demo/ex.fnet")
x = [1.0, 2.0, -1.0]
print(fnetpy.bucket(m, 0, x, mode="fma"))
print(fnetpy.eval_ref(m, x))
print(fnetpy.eval_f32(m, x, fma=True))
```

```sh
python3 -B llm/build/fnet_demo/export.py
```

```text
1
[9.600000001490116, -3.0]
[9.600000381469727, -3.0]
```

x = (1, 2, −1) 時第 0 個子表的閘是 −0.5 + 1 − 0.25 = 0.25 > 0，所以是桶 1。寫出的 `ex.fnet`：

```text
fnet 1
inputs 3
outputs 2
tables 2
table 0 depth 1 support 2
gate 0 -0x1p-1 2 0 0x1p+0 2 0x1p-2
support 0 2
row 0 0x0p+0 0x1p+0 0x1p-1 0x0p+0 0x0p+0 -0x1p+0
row 1 0x1p+1 -0x1p+0 0x1.8p+0 0x0p+0 0x0p+0 0x1p+1
table 1 depth 0 support 1
support 1
row 0 0x1.99999ap-4 0x0p+0 0x1.8p+1 0x0p+0
end
```

`from_dense` 丟掉了係數為 0 的閘項（輸入 1），支撐集是 {0, 2} 與 {1}。C 工具與 Python 讀到的是同一個模型：

```sh
llm/build/x_sim/fnetc check llm/build/fnet_demo/ex.fnet
python3 -B llm/experimental/formula/py/fnetpy.py check llm/build/fnet_demo/ex.fnet
```

```text
格式正確：inputs 3、outputs 2、tables 2、係數 19 個、depth 0 到 1、support 最多 2 個
格式正確：inputs 3、outputs 2、tables 2、係數 19 個、depth 0 到 1、support 最多 2 個
```

`llm/build/x_sim/fnetc eval llm/build/fnet_demo/ex.fnet 1 2 -1` 與
`python3 -B llm/experimental/formula/py/fnetpy.py eval llm/build/fnet_demo/ex.fnet 1 2 -1` 印出相同的三行：

```text
# 模式：分開乘加；每行：輸出編號、float 求值器（十進位與十六進位）、double 參考
y[0] = 9.60000038 (0x1.333334p+3)  ref = 9.6000000014901161
y[1] = -3 (-0x1.8p+1)  ref = -3
```

（加 `--fma` 時兩邊的數值也相同，標題寫「融合乘加」。）同一個模型用 npz 交換，`llm/build/fnet_demo/save_npz.py`：

```python
import numpy as np

np.savez("llm/build/fnet_demo/ex.npz",
         n_in=3, n_out=2, n_tables=2,
         t0_gate_c=[-0.5], t0_gate_a=[[1.0, 0.0, 0.25]],
         t0_bias=[[0.0, 1.0], [2.0, -1.0]],
         t0_weight=[[[0.5, 0.0, 0.0], [0.0, 0.0, -1.0]],
                    [[1.5, 0.0, 0.0], [0.0, 0.0, 2.0]]],
         t1_gate_c=np.zeros(0), t1_bias=[[0.1, 0.0]],
         t1_weight=[[[0.0, 3.0, 0.0], [0.0, 0.0, 0.0]]])
```

```sh
python3 -B llm/build/fnet_demo/save_npz.py
python3 -B llm/experimental/formula/py/fnetpy.py from-npz llm/build/fnet_demo/ex.npz -o llm/build/fnet_demo/ex2.fnet
cmp llm/build/fnet_demo/ex.fnet llm/build/fnet_demo/ex2.fnet
```

```text
已寫出 llm/build/fnet_demo/ex2.fnet：inputs 3、outputs 2、tables 2、係數 19 個
```

`cmp` 沒有輸出：兩個檔逐位元組相同。錯誤的例子：支撐集的索引超出範圍時兩邊的訊息相同（只差前綴），結束碼都是 1：

```sh
printf 'fnet 1\ninputs 3\noutputs 1\ntables 1\ntable 0 depth 0 support 3\nsupport 0 1 5\n' > llm/build/fnet_demo/bad.fnet
python3 -B llm/experimental/formula/py/fnetpy.py check llm/build/fnet_demo/bad.fnet
llm/build/x_sim/fnetc check llm/build/fnet_demo/bad.fnet
```

```text
fnetpy：llm/build/fnet_demo/bad.fnet：第 6 行：support 的索引 5 超出範圍（0 到 2）
fnetc：llm/build/fnet_demo/bad.fnet：第 6 行：support 的索引 5 超出範圍（0 到 2）
```

**從自己的訓練程式匯出。** 容易出錯的是約定，不是格式。匯出前對照這幾點：

- 閘：匯出的閘一律是硬的 `c + Σ a_i·x_i > 0`。訓練時用 `>=` 的，只在閘值剛好是 0 時不同；訓練時用 sigmoid 之類
  軟閘的，匯出的是它的硬版本，要拿硬閘的前向來比對，不是訓練時的軟輸出。
- 位元順序：訓練程式把第 0 個閘當成**最高**位時，把閘的順序反過來（`gate_c[::-1]`、`gate_a[::-1]`），桶的列不用動。
- 權重的最後一維：`from_dense` 要對全部輸入的稠密 W[2^D][K][n_in]；手上是對支撐集的緊湊陣列 W[2^D][K][s] 時，
  直接寫 Python 資料（`support` 加 `weight`）或 npz 的 `t<m>_support` 加緊湊的 `t<m>_weight`。
- 稀疏與稠密的閘：`from_dense` 與 npz 的 `t<m>_gate_a` 會丟掉捨入後是 0 的閘項；要保留特定的項與順序時用 Python 資料的
  `(i, a)` 清單或 npz 的 `t<m>_gate_nnz`／`_idx`／`_coef`。
- 匯出之後在隨機輸入上拿訓練程式自己的前向和 `eval_ref` 比對。所有值都捨入成 binary32，所以差應該在 binary32 捨入的
  大小；差到和輸出同一個量級，通常是位元順序或索引順序錯了。

例子（`llm/build/fnet_demo/trained.py`；陣列用亂數代替訓練好的值）：

```python
import sys
import numpy as np
sys.path.insert(0, "llm/experimental/formula/py")
import fnetpy

# Stand-in for a trained network: one table, 2 gates (4 buckets), 5 inputs, 2 outputs.
rng = np.random.default_rng(0)
n, K, D = 5, 2, 2
A = rng.standard_normal((D, n))
c = rng.standard_normal(D)
B = rng.standard_normal((2 ** D, K))
W = rng.standard_normal((2 ** D, K, n))

def my_forward(x):
    # The training program's own forward pass (gate 0 is the least significant bit).
    k = sum(1 << d for d in range(D) if c[d] + A[d] @ x > 0)
    return B[k] + W[k] @ x

m = fnetpy.from_dense(n, K, [{"gate_c": c, "gate_a": A, "bias": B, "weight": W}])
fnetpy.write(m, "llm/build/fnet_demo/trained.fnet")

# Compare the exported model with the training program on random inputs.
worst = 0.0
for _ in range(1000):
    x = rng.standard_normal(n)
    got = np.array(fnetpy.eval_ref(m, x))
    worst = max(worst, float(np.max(np.abs(got - my_forward(x)))))
print("max |difference| =", worst)
```

```sh
python3 -B llm/build/fnet_demo/trained.py
llm/build/x_sim/fnetc check llm/build/fnet_demo/trained.fnet
```

```text
max |difference| = 2.0916046761243479e-07
格式正確：inputs 5、outputs 2、tables 1、係數 60 個、depth 2 到 2、support 最多 5 個
```

（這台主機、Python 3.13 加 numpy 2.5.3。）把 `my_forward` 改成第 0 個閘是最高位（`1 << (D - 1 - d)`）而匯出不變時，
同一支程式印 `max |difference| = 10.691402385840675`；再把 `gate_c`、`gate_a` 改成 `c[::-1]`、`A[::-1]` 交給 `from_dense`，
印 `max |difference| = 1.768368600996162e-07`。之後就和上面一樣用 `fnetc check`／`eval`／`emit`。

**numpy 與 Python 版本。** 只有三件事需要 numpy：`eval_f32`／`bucket` 的分開乘加模式（用 `numpy.float32`）、
`load_npz`／`save_npz`，以及 `from-npz`。融合乘加模式不需要 numpy：每一步 fmaf 用有理數精確算出、只捨入一次。
沒有 numpy 時 `eval` 的分開乘加只印 double 參考（`y[0] = -  ref = 9.6000000014901161`，標題註明「沒有 numpy」），
`from-npz` 印 `fnetpy：讀 npz 需要 numpy，但這個 Python 找不到 numpy`、結束碼 1。這裡實際跑過的是 Python 3.11、3.12
與 3.13（3.13 有 numpy 2.5.3）；3.8 只用語法檢查確認過，沒有實際執行。

**它不接受什麼。** 讀入器只接受 fnet.h 第 3 節的語法：`nan`／`inf`、有正負號的整數、寫在其他東西後面的 `#`、
垂直定位字元、換頁字元、行中間的 CR、缺少 `support` 行、順序錯亂的列／閘／子表、超過上限、NUL 位元組都是錯誤
（附行號）。模型描述裡不認得的鍵、非整數的索引、非有限值或超出 binary32 範圍的值、重複的閘項、支撐集外的非零權重
都是錯誤。npz 裡不認得的陣列名稱、object／bool／複數／字串陣列、不是 `.npy` 的成員、重複的成員名稱（同一個名稱出現兩次，
或 `n_in` 與 `n_in.npy` 並存；訊息是 `<路徑>：成員名稱重複：<名稱>`）都是錯誤。這個橋接不讀任何其他
框架的模型檔，也不訓練。

**自我測試。** `python3 -B llm/experimental/formula/py/fnetpy.py selftest --fnetc llm/build/x_sim/fnetc` 不需要任何
檔案，最後一行是 `fnetpy: 7674 passed, 0 failed`（這台主機、Python 3.13 加 numpy；約 1.5 到 1.8 秒）；不給 `--fnetc`
時多一行 `略過 與 fnetc 的比對：沒有指定 --fnetc`，最後是 `fnetpy: 7141 passed, 0 failed`（約 0.8 秒）。它比對
binary32 捨入與數字格式、`dumps`→`loads` 的恆等、`from_dense`、35 種不合規則的描述與 70 段文字、`eval_f32` 對
`eval_ref`、npz 往返與重複的成員名稱，給了 `--fnetc` 時再拿 217 組模型與輸入和 `fnetc check`／`eval`（兩種模式）逐位元比對，並確認
`fnetc gen` 寫的檔重新寫出逐位元組相同、70 段文字的接受與否和 `fnetc check` 相同。這是正確性檢查，不是速度量測。
暫存檔放在 `--work` 指定的目錄（目錄原本不存在時，由它建立、用完整個刪掉；原本就存在時只刪它自己寫的檔），或一個用完就刪的
暫存目錄。收到 SIGTERM 或 SIGINT 時也會刪，訊號落在建立目錄的時候或刪除的過程中也一樣；處理常式只作用一次（之後的訊號
忽略到自我測試結束），SIGTERM 的結束碼是 143，SIGINT 照 Python 的方式結束（`KeyboardInterrupt`，結束碼 130）。SIGKILL
無法處理，暫存目錄會留下。其中「讀 400000 個 0 的十六進位數字」那一項限制的是 CPU 時間（`time.process_time`，5 秒），
不是經過的時間：主機很忙時經過的時間可能遠大於 CPU 時間，用經過的時間會讓測試無故失敗。

**量時間**（只代表執行它的主機）：`fnetc bench <模型> [--iters N] [--fma]` 量 `fnet_eval`；
`sh llm/experimental/formula/bench.sh [--cc <編譯器>]` 對三種形狀（每個閘 4 項）量 `fnet_eval` 與產生的程式碼，
分開乘加與融合乘加各一列（融合乘加列的程式加 `-mfma` 編譯，主機沒有 FMA 時略過；建置目錄預設
`llm/build/formula_bench`）。這台主機（x86-64，4 個虛擬 CPU，Intel Xeon 2.30GHz）上 gcc 與 clang 各跑兩次
`sh llm/experimental/formula/bench.sh --cc <gcc|clang> --out llm/build/formula_bench_<gcc|clang>`，每次求值的 ns
（範圍是兩次之間的差；這台主機的計時起伏很大，只引用範圍）：

| 形狀 | 算術 | gcc：`fnet_eval` | gcc：產生的程式 | clang：`fnet_eval` | clang：產生的程式 |
|---|---|---|---|---|---|
| 16→1（M=8 D=4 S=4） | 分開乘加 | 95.8–96.2 | 43.0–44.3 | 90.6–93.8 | 44.2–45.4 |
| 16→1 | 融合乘加 | 108.6–109.5 | 37.0–39.6 | 92.3–92.4 | 30.9–31.6 |
| 16→9（M=8 D=4 S=4） | 分開乘加 | 271.5–277.8 | 105.1–106.0 | 202.3–207.8 | 91.1–95.2 |
| 16→9 | 融合乘加 | 234.0–237.5 | 139.1–139.4 | 215.5–217.6 | 79.2–80.0 |
| 64→3（M=16 D=6 S=8） | 分開乘加 | 430.8–431.1 | 317.4–320.6 | 402.2–405.4 | 182.0–182.4 |
| 64→3 | 融合乘加 | 439.2–443.9 | 231.0–235.6 | 421.6–431.3 | 164.9–165.2 |

`build.sh` 建的 `fnetc` 沒有加 `-mfma`，在 x86-64 上它的融合乘加模式每一項都是 libm 的 `fmaf` 呼叫（結果正確，
但慢）。同一台主機上：

```sh
llm/build/x_sim/fnetc gen --inputs 16 --outputs 1 --tables 8 --gates 4 --support 4 --seed 1 -o llm/build/fnet_demo/m16.fnet
llm/build/x_sim/fnetc bench llm/build/fnet_demo/m16.fnet          # 三次：每次 97.1–99.1 ns
llm/build/x_sim/fnetc bench llm/build/fnet_demo/m16.fnet --fma    # 一次：每次 316.9 ns
```

這些數字不是任何其他機器的結果，也不能用來推論其他機器。這張表與上面三行是在目前的求值器與程式碼產生器
（`fnet_eval.c`、`fnet_emit.c`、`fnet.h`）上量的；之後這幾個檔與 `bench.sh` 都沒有改過，`fnetc.c` 只改了整數選項的解析，
所以沒有重量。

**測試實際檢查的條件**（`test_formula`，346 項；這台主機上 gcc 與 clang 都是 346 通過、0 失敗）：

- 手算的小模型；分開乘加與融合乘加只在 fnet.h 第 2 節說的地方不同。
- 隨機模型上 `fnet_eval`（兩種模式）對 `fnet_eval_ref`：某個閘的 double 值離 0 在 1e-5 ×（|c| + Σ|a·x|）以內的
  輸入排除並計數；其餘輸入的桶編號必須相同，每個輸出的誤差在 1e-5 ×（各子表 |b| + Σ|w·x| 的和）以內。
- 邊界語意（+0、−0、NaN、±Inf；D = 0、空支撐集、K > 1、n = 1、M = 0）與上限。
- 寫出→讀回逐位元相同；數字語法（fnet.h 第 3 節，包括 `+`、只有一邊有數字的小數點、整數的前導零、十進位數字
  最多 64 個字元）；讀入器對格式錯誤的文字回報正確的行號與原因。
- 產生的程式碼用 `$X_TEST_CC -ffp-contract=off` 編譯，對多個輸入、多種形狀、兩種模式（融合乘加只在主機有 FMA 時）
  和 `fnet_eval` 逐位元相同（NaN 只要求兩邊都是 NaN）；找得到 C++ 編譯器時另外以 C++ 編譯一次。
- 名稱規則：C／C++ 關鍵字、`main`、編譯器在 GNU 方言下預先定義成巨集的名稱（`linux`、`unix`、`i386`、`sun`、`sparc`、`mips`、`vax`）、保留的名稱（`__…`、`_` 加大寫字母）拒絕；include guard 保留名稱的大小寫，
  `net` 與 `NET` 的標頭可以一起 include。
- 組合語言檢查：產生的函式本體沒有條件分支、函式呼叫、間接跳躍或除法（主機的編譯器在 `-O0`、`-Og`、`-O2`；
  有 clang 時另外用 `--target=aarch64-linux-gnu` 與 `--target=arm64-apple-macos11` 在 `-O2` 各檢查一次，各 29 項，
  只看 clang 產生的組合語言，沒有在 AArch64 或 Mac 上執行）；每種錯誤各有一個反例必須被抓到，包括 gcc 用
  `notrack jmp *%rax` 分派的跳躍表。融合乘加模式的函式（模型有乘積時）必須含有融合乘加指令，分開乘加模式的不能有；
  AArch64 算進去的有純量的 `fmadd`／`fmsub`／`fnmadd`／`fnmsub`、向量與逐元素的 `fmla`／`fmls`（含加寬的 `fmlal`
  與 `bfmla`）以及 SVE 的 `fmad`／`fmsb`／`fnmad`／`fnmsb`／`fnmla`／`fnmls`。另有兩個只用在組語檢查的形狀（n=8、K=2 與
  K=16、M=2、D=0、S=2），clang `-O2` 為 AArch64 把它們向量化成 `fmla`。掃描器本身另有 26 個手寫的例子（`;` 分隔的
  多個指令、與函式標籤同一行或在標籤後面的指令、x86 前綴、字元常數或字串裡的 `#`、AArch64 的 PAC 分支、`bc.` 與
  `cb` 系列分支、SVE 除法、Mach-O 語法）與 6 個融合乘加計數的例子。已知的漏洞：帶 `rep` 前綴的字串指令不會被當成迴圈
  抓出來（產生器不會產生它們）；非區域的標籤（例如 gcc 的 `fm.cold:`）會結束掃描，gcc 把這種冷區塊放在函式主體之後，
  跳過去的分支照樣被數到。gcc 在 `-O0`／`-Og` 會把寫在大運算式裡的比較編成
  條件跳躍，所以產生的程式碼把每個閘的比較寫成獨立的一行 `b = (g > 0.0f);`。
- `$X_MOD_BIN/fnetc` 的 gen、check、emit、eval 和程式庫一致，以及結束碼（用法錯誤要印出用法，工具路徑含單引號
  也能執行；標準輸出寫入失敗時，例如導到 `/dev/full`，結束碼 1）。整數選項只收十進位數字（前面的空白、`+`、`-` 是
  用法錯誤）；`--seed` 開頭的 0 仍是十進位（`010` = 10），`0x` 開頭是十六進位。
- Python 橋接（6 項）：`python3 -B $X_MOD_SRC/formula/py/fnetpy.py selftest --fnetc $X_MOD_BIN/fnetc` 結束碼 0、
  最後一行 `fnetpy: N passed, 0 failed`；`fnetpy` 能用 `python3 -B` 當模組 import；標準輸出關閉時 `--help` 結束碼 1
  而且沒有 Traceback；標準錯誤關閉時用法錯誤（`bogus`、沒有參數）結束碼仍是 2；訊號（1 項，9 種情況）：自我測試用測試
  掛鉤 `FNETPY_TEST_KILL`（`made`、`run`、`clean`，逗號分隔）與 `FNETPY_TEST_SIGNAL`（`TERM` 或 `INT`）在固定的點對
  自己送訊號（建立暫存目錄之後、記下名稱之前；第一組檢查之後；兩次刪除各自開始時），暫存目錄用 `TMPDIR` 與 `--work`
  兩種，每種情況都要 SIGTERM 結束碼 143 或 SIGINT 結束碼 130，而且目錄是空的，不靠等待時間決定結果（SIGTERM 或
  SIGINT 在執行測試的地方被忽略時，改印略過）；這次測試沒有在 `formula/py` 留下 `__pycache__` 或 `.pyc`。自我測試印的每一行 `略過 …` 轉印成 `略過 fnetpy：…`。

主機上缺少某個條件（沒有 `X_MOD_BIN` 或 `X_MOD_SRC`、沒有 FMA 指令、沒有 C++ 編譯器、沒有 clang 或它不能產生
AArch64／arm64-apple-macos 組合語言、沒有 `/dev/full`、`PATH` 上沒有 `python3`、`python3` 無法執行或比 3.8 舊、
`python3` 沒有 numpy）時，那個小項印一行以「略過」開頭的訊息，不算通過，所以通過數可能比 346 少（沒有 numpy 時
通過數不變，因為缺的部分在橋接的自我測試裡面）；`tests/run.sh` 這時另外列一列 `test_formula_skips 略過`，結果不會是
「全部通過」。`formula/py` 在測試前就有 `__pycache__` 或 `.pyc`（例如有人沒加 `-B` 跑過它）時也一樣：那一項改印一行
略過，指出目錄；刪掉那些檔就好。

**限制。** 位元相同的前提是 `FLT_EVAL_METHOD == 0`（x86-64 SSE、AArch64）；這裡只在 x86-64 上執行過，AArch64 只檢查了
clang 產生的組合語言。產生的程式碼在 gcc 的 GNU 模式下要加 `-ffp-contract=off`（文件寫明，沒有強制）；clang 的
`-ffp-contract=fast` 會無視 `fnet_eval.c` 裡關掉合併的 pragma。K 大時產生的程式碼也大（沒有大小上限，只有模型的上限）。
沒有訓練或蒸餾；C 函式庫沒有 SIMD 版本（SIMD 與批次求值在 Rust 的 [rust/fnet](rust/fnet/README.md)：AVX2、AVX-512
與 NEON 路徑，和 C 版逐位元相同；NEON 路徑沒有在 AArch64 上執行過）；沒有把其他格式的模型轉成 `.fnet` 的轉換器（Python 橋接只讀自己約定的 npz 版面
與 Python 資料）。Python 橋接每次求值都重新檢查整個模型（O(模型大小)），適合檢查，不適合對大模型大量求值；它的
`selftest` 被 SIGKILL 中斷時可能留下暫存目錄。

### 4.6 CEQL 基底（`ceql` 模組）

**算什麼。** 方程式學習器的基底函數，經複數平面正則化：令 u = w·x + b、δ ≥ 0、z = u + iδ，

```
phi_inv(u; δ) = Re( 1 / (u + iδ) ) = u / (u² + δ²)
phi_log(u; δ) = log | u + iδ |    = ½ · log(u² + δ²)
```

δ > 0 時兩者處處平滑；δ → 0 時（u ≠ 0）趨近 1/u 與 log|u|。**只放基底**（數值、精確的導數、神經元的前向與反向）；
原始研究裡的樹狀執行器、多起點搜尋與訓練器沒有實作。

**出處與範圍。** 這個模組算的是這個 fork 的作者的研究裡 CEQL 基底的函數形式。它是照上面的公式寫的參考實作，不是原始研究的
程式碼；這裡**沒有**附任何訓練好的模型或訓練器。其他機器上的量測都沒有在這裡重現，這份文件也沒有引用。

**介面**（[ceql/include/ceql.h](ceql/include/ceql.h)，以它為準；導數的推導、定義域、極限與誤差界都寫在裡面）：

- 純量：`ceql_inv_*`、`ceql_inv_du_*`、`ceql_inv_dd_*`、`ceql_inv_duu_*`、`ceql_log_*`、`ceql_log_du_*`、
  `ceql_log_dd_*`、`ceql_log_duu_*`，各有 `_f64` 與 `_f32`（f32 是原生 float 運算，不是 double 算完再捨入；唯一的例外是 d²/du² phi_inv 的因子
  u² − 3δ²：它在 double 裡算，u 與 δ 的指數相差不超過 1 時（包括抵消區）是精確的，其他地方捨入一次，而那一次捨入
  改變不了它的正負號，所以 `_f32` 的正負號一定對；`_f64` 的這個因子有捨入，見 ceql.h 的 Accuracy）；
  依種類分派的 `ceql_phi_*`、`ceql_phi_du_*`、`ceql_phi_dd_*`（`CEQL_INV`、`CEQL_LOG`）。
- 神經元 y = phi(w·x + b; δ)：內積以函式本身的精度（`_f64` 用 double、`_f32` 用 float）依索引 0..n−1 的順序累加，
  每個乘積先捨入再相加，最後才加 b。`ceql_neuron_*`、反向 `ceql_neuron_bwd_*`（累加到輸出，不覆寫；任何一個梯度輸出可以是
  NULL），以及批次版本 `ceql_neuron_batch_*`、`ceql_neuron_batch_bwd_*`。奇異點 u = 0、δ = 0 上有一個導數是 +inf，
  這時 gy = 0 會得到 NaN（0 × inf），批次的總和也跟著變 NaN：要遮掉的列請不要放進批次，不要用 gy = 0。
- 定義域：δ ≥ 0；δ = −0.0 當成 +0.0，結果和 δ = +0.0 逐位元相同（包括零結果的正負號）；δ < 0 回 NaN；任何 NaN 輸入回 NaN；
  (0, 0) 回沿 u = 0、δ → 0+ 的極限；無限大輸入回極限值。
  輸入先以 2 的冪次縮放，所以只要數學上的結果能表示，就不會有多餘的上溢或下溢。

**測試實際檢查的條件**（`test_ceql`，85 項；這台主機上 gcc 與 clang 都是 85 通過、0 失敗）：f64 對 long double
參考、f32 對 f64 函式，誤差在 ceql.h 寫的容許範圍內（例如 phi_inv 相對誤差 ≤ 3 eps）；單位圓附近 phi_log 的相對誤差，
包括 u = fl(√(1−δ²)) 與它前後 3 個 ulp 這種有效位數全滿的輸入（參考值用 long double 的精確展開算 q − 1）；
d²/du² phi_inv（f32）在 |u| ≈ √3 δ 的抵消區、結果超出 float 範圍時的正負號；對 C99 複數運算的比對；有限差分；
對稱性（逐位元，包括 ±0）、上下界與 δ → 0 的極限；定義域的每一條；神經元反向（f64 對有限差分，f32 對同一組輸入的
f64 導數，批次版含 dX）、累加與 NULL 輸出（f32 反向另外檢查：預先填了值的 dw、dx、db、dδ 加上的量等於從 0 開始時的量，
誤差在一次 float 捨入內；批次反向的 dw、db、dδ 總和和逐列參考值的 double 總和一致）、內積的順序（依索引、每個乘積先捨入、
最後加 b，逐位元；融合乘加會改變結果的輸入也在內）、δ = −0.0 與 +0.0 的結果逐位元相同（8 個函式、f64 與 f32，416 個比較）、
不合法的種類、奇異點上 gy = 0 的 NaN；`ceql.c` 用 `$X_TEST_CC -fsyntax-only` 編得過，加 `-ffast-math` 或 `-ffinite-math-only`
時被拒絕（訊息含 `needs IEEE arithmetic`；不寫出任何檔；單獨執行、沒有 `X_TEST_CC` 或 `X_MOD_SRC` 時這一項印略過，
其餘 84 項照跑）。long double 不比 double 寬的平台上，
對 long double 的比對印一行以「略過」開頭的訊息，總表多一列 `test_ceql_skips 略過`。

**限制。** x86-64 沒有 `-mfma` 時，phi_log 在單位圓附近用的 `fma`／`fmaf` 是 libm 的軟體呼叫（正確，但沒有量過時間，
也不宣稱任何速度）。只在 x86-64 上執行過；沒有產生 AArch64 的組合語言（`ceql.c` 需要 libc 的 `math.h`）。
`ceql.c` 在編譯時用 `#error` 擋下 `-ffast-math`，以及 `__FINITE_MATH_ONLY__` 不是 0、或定義了 `__NO_SIGNED_ZEROS__`／
`__ASSOCIATIVE_MATH__` 的建置。gcc 為 `-ffinite-math-only`、`-fno-signed-zeros`、`-funsafe-math-optimizations` 定義這些巨集，
所以這台主機的 gcc 13 這三個都被擋下；clang 只定義 `__FINITE_MATH_ONLY__`，所以 clang 18 只擋下 `-ffinite-math-only` 與
`-ffast-math`，`-fno-signed-zeros` 與 `-funsafe-math-optimizations` 只能靠 `test_ceql` 在執行時抓到（這台主機上用
`clang -std=gnu99 -O2 <旗標> -I llm/experimental/ceql/include llm/experimental/ceql/src/ceql.c llm/experimental/ceql/tests/test_ceql.c -lm`
單獨建成 `test_ceql` 執行：加這兩個旗標分別是 83 通過、1 失敗與 62 通過、22 失敗；不加旗標是 84 通過，第 85 項印略過）。
`-freciprocal-math` 沒有擋，`test_ceql` 加它照樣通過。它用 pragma 關掉乘加合併：gcc 在任何 `-ffp-contract` 下都遵守，
clang 在預設與 `-ffp-contract=fast-honor-pragmas` 下遵守，但 clang 的 `-ffp-contract=fast` 會無視它、在有 FMA 的目標上
合併；沒有巨集能在編譯時偵測，只有 `test_ceql` 的內積順序檢查會失敗（這台主機上照上面的方式單獨建置，旗標是
`-march=x86-64-v3 -ffp-contract=fast` 時是 83 通過、1 失敗，第 85 項印略過），所以不要那樣編。

### 4.7 發射設定檔與推測解碼（`llm_ext_profile`）

**是什麼。** 實驗引擎（`engine/llm_ext_unit.c`：未修改的穩定版 `llm.c` 加上實驗介面）在 `llm_load` 之後可以改的發射參數與
核心選擇。改的只有引擎在每次發射時才讀的靜態變數（GEMV 的 warp 上限）與核心指標（設成 NULL＝引擎走它原本的退路）；
穩定版的 `llm.c` 與穩定版執行檔（`llm`、`llm_server`）不受影響。沒有設定檔時什麼都不改。

**介面**（[include/llm_ext.h](include/llm_ext.h)，以它為準；只有新增，`LLM_EXT_API_VERSION` 仍是 1）：`llm_ext_profile(e, 旗標)`、`llm_ext_profile_get`
（讀回目前的狀態）、`llm_ext_profile_parse`。每次呼叫先還原載入時的預設，再套用旗標，所以 `LLM_EXT_PROFILE_DEFAULT`
就是還原；被拒絕的呼叫（回 -1）什麼都不改。設定檔只影響目前載入的引擎：下一次 `llm_load` 從引擎的預設開始。

| 旗標 | 做什麼 | 結果 |
| --- | --- | --- |
| `SM120` | GEMV 的 warp 上限（單欄與多欄）改成 2048；裝置有 64 個以上的多處理器時，Q4_K 的 q/k/v 不再用合併 rope 的 `q4k_gemv3r_rope`，改成 `q4k_gemv3r` 之後跑 `rope_qk` | 在引擎 batch==incr 的 1e-5 相對誤差內；不保證逐位元相同 |
| `ROPE_SPLIT`／`ROPE_FUSED` | 不管多處理器數，強制分開或合併 | 同上 |
| `NO_FFN_AN` | 不用合併 add＋norm＋gate/up 的 `q4k_ffn_an`、`q4k_ffn_an_2560`（真顯卡上做 A/B 用） | 同上 |
| `NO_GQA3` | 不用 `attention_decode_gqa3`、`_hd64`，改跑 gqa2（A/B 用） | 同上 |
| `SPEC` | 推測解碼：`q4k_gemv2`、`q6k_gemv2`、`q4k_gemvc3`、`q6k_gemvc3` 指到封裝排列的 `*r` 核心，打開引擎的草稿閘門（`llm_params.draft`），並允許 `LLM_SPEC_K=2`。需要 `SM120`，也需要 Q4_K 與 Q6_K 都是封裝排列，否則回 -1 | **輸出會變**：多欄核心的捨入和單欄不同，貪婪解碼的 token 只在捨入範圍內和純貪婪一致 |

環境變數（`llm_load` 自己套用，所以連結實驗引擎的每個執行檔都有效）：`LLM_EXT_PROFILE=sm120` 打開 `SM120`；
同時設 `LLM_EXT_FFN_AN=0`、`LLM_EXT_GQA3=0`、`LLM_EXT_SPEC=1`、`LLM_EXT_ROPE=split|fused` 加上對應的旗標
（`LLM_EXT_FFN_AN=1`、`LLM_EXT_GQA3=1`、`LLM_EXT_SPEC=0` 與空字串等於沒設）。設定檔或這四個變數有不認得的值時
印一行說明、記在載入那一行的「拒絕」裡，整個設定檔都不套用；沒有套用設定檔（沒設 `LLM_EXT_PROFILE`，也沒有
`LLM_X5090=1`，或 `LLM_EXT_PROFILE=0`）卻設了這四個變數時，同樣印一行並記為拒絕。設定檔會蓋掉 `KUDA_GEMV_WARPS`。不改程式碼也能在真顯卡上打開推測解碼的
做法是穩定版本來就有的 `LLM_SPEC_FORCE=1`（同樣會改變輸出）。

**測試實際檢查的條件**（`hook/tests/test_profile.c`，照慣例建置；CPU 模擬）：沒有設定檔時讀回引擎預設（512／256、
合併核心都在）；被拒絕的呼叫什麼都不改；`DEFAULT` 還原全部；設定檔不會留到下一次載入；8B 形狀的測試模型
（E 3072、一層 Q4_K v、一層 Q6_K v）上，`SM120|ROPE_SPLIT` 對沒有設定檔 64 步貪婪：ids 相同、
max|Δlogit|／max|logit| ≤ 1e-5，發射統計看得到 rope 真的分開了（少一次 `q4k_gemv3r_rope`、多一次 `rope_qk`、
分開的 q/k/v 用 288 個 warp）；環境變數與 API 呼叫逐位元相同；`NO_FFN_AN`、`NO_GQA3` 換了核心而且在 1e-5 內；
`SPEC` 打開閘門、`LLM_SPEC_K=2` 才用三欄驗證核心、`DEFAULT` 關回閘門。模擬器上這幾種設定給出的 logits 與預設
逐位元相同（相對差 0）、`SPEC` 的貪婪 token 與純貪婪 64/64 一致；這是模擬器 C 對應版本的結果，不代表顯卡：
真顯卡上 rope 的位元與推測解碼的一致率都待 RTX 5090 實測。

**速度。** 沒有量過。所有效果都待 RTX 5090 實測（用同一個模型、同一個提示，比較 `LLM_EXT_PROFILE` 設與不設）。

**相關：發射掛鉤。** 實驗引擎的核心查詢與發射都經過 `engine/llm_hook.inc`。沒有取代、沒有統計時，發射就是直接
呼叫 `kuLaunchKernel`。`LLM_EXT_CENSUS=1`（或 `=time`，每次發射前後同步並計時，會改變重疊）讓 `llm_load` 開始記錄、
`llm_free` 印出每個核心的次數與 grid／block。`llm_server` 從不呼叫 `llm_free`（被訊號結束），所以伺服器開著
`LLM_EXT_CENSUS` 也印不出統計（`=time` 還會一直同步拖慢它）：要看執行了哪些核心，用 `llm`（例如 `--gen-ids`）跑。取代介面（`llm_ext_subst`）讓實驗核心換掉穩定版核心；
登記的槽位見 [tune/kernels.geom](tune/kernels.geom)，內建的轉接函式（`x_attn_split`、`x_q4k_mv`、`x_q6k_mv`、
`x_argmax`）用 `LLM_EXT_SUBST`、`LLM_EXT_X_*` 或 `LLM_X5090=1` 打開（4.8）；`hook/tests/test_hook.c` 用測試用的
假核心檢查這套機制。

### 4.8 `llm` 與 `llm_server` 用實驗版引擎（`LLM_ENGINE=ext`）與 `LLM_X5090`

**是什麼。** 主機建置腳本 `llm/scripts/host/build.sh`（`sim` 與 `cuda`）與 `llm/scripts/build_linux_5090.sh` 多一個選項
`LLM_ENGINE`：`stable`（預設，和以前完全一樣）或 `ext`。`ext` 時 `llm` 與 `llm_server` 編 `engine/llm_ext_unit.c`
取代 `llm.c`，加上 `llm/experimental` 的 include 路徑；`sim` 另外編進 `kuda/experimental/ops` 的模擬核心
（`x_*.cu`、`sim_xkernels.c`）。可以和 `KUDA_CUDA_IMPL=rust` 一起用。其他值是用法錯誤（結束碼 2）。

```sh
LLM_ENGINE=ext sh llm/scripts/host/build.sh sim                       # → llm/build/host_sim/{llm,llm_server}
LLM_ENGINE=ext OUT_DIR="$(pwd)/llm/build/linux_5090_ext" sh llm/scripts/build_linux_5090.sh   # 真顯卡（OUT_DIR 從 projects/llm 算起，寫絕對路徑）
CUDA_MOCK=1 LLM_ENGINE=ext sh llm/scripts/host/build.sh cuda          # 沒有 CUDA Toolkit：只檢查連結
```

上機的步驟、`ops_x.cubin` 的找法、載入時那一行的樣子、每一部分的變數與結果是否逐位元相同的表，以及在卡上
做 A/B 的順序，都在 [README_5090.md](../../kuda/backends/cuda_driver_b1/README_5090.md) 的步驟 6。這裡只記機制與測試。

**`LLM_X5090=1`。** 總開關（`engine/llm_hook.inc` 的 `llmx_load_reset` 與 `engine/llm_ext.inc` 的 `ext_env_profile`
在 `llm_load` 時讀）：沒設 `LLM_EXT_PROFILE` 時套用 `sm120`；沒設 `LLM_EXT_SUBST` 時，對每一組內建的轉接函式
（`LLM_EXT_X_ATTN`、`LLM_EXT_X_MV`、`LLM_EXT_X_ARGMAX`；不含沒有退路的 `LLM_EXT_X_GEMM`）沒設那組的變數就打開。只取代穩定版模組也有的核心
（失敗時有退路）。永遠不打開推測解碼（`LLM_EXT_SPEC`）。不設 `LLM_X5090` 時實驗版引擎跑的核心與設定和穩定版相同。
每次載入印一行 `llm_ext：引擎 ext；LLM_X5090=…；設定檔 …；已登記的取代 …；引擎沒有查詢 …；拒絕 …；取樣器 …`。
「已登記的取代」是載入時換好的核心，不代表執行過（引擎載入時查詢所有核心）；真的執行了哪些，看 `LLM_EXT_CENSUS=1`
的發射統計。各部分的變數設成空字串也算「有設」，意思是關（`LLM_EXT_PROFILE`、`LLM_EXT_SUBST`、`LLM_EXT_X_*` 一樣）。

**多欄 prefill 核心（`LLM_EXT_X_GEMM=1`）。** 穩定版的引擎本來就有一次讀權重算 T 欄的路徑（`llm.c` 的 `w_gemvN` 用槽位
`q4k_gemm`／`q6k_gemm`，參數 `(W, x, y, T, N, K)`），兩個槽位都有核心時把 prefill 的欄數上限從 8 提高到 128（`n_embd` 大於 512、
不是 gemma4；gemma4 是 32），載入時照這個上限配置 KV 與暫存區；但 `kuda/libs` 沒有這兩個核心，這條路一直沒用到。實驗層補上
`kuda/experimental/ops/x_xquant.cu`（把 T 欄的 x 量化成 `x_q4k_mv` 用的定點數位，每欄每個超區塊一個 1280 位元組的槽）與
`x_q4k_gemm.cu`、`x_q6k_gemm.cu`（共用 `x_mv_ring.h` 的「多欄外殼」：每個權重項目只解碼一次 A 片段與縮放，用在一個單位的 8 欄；
Q4_K 一次 MMA 算兩欄，Q6_K 一欄一次；`x_q6k_mv` 每次多做的零點項 MMA（-32 乘以 B 的欄和，只跟數位有關）由 `x_xquant`
先算好放在槽的填充位元組裡，`x_q6k_gemm` 讀進來當累加器的初值，同樣的整數，IMMA 從每欄每項 16 個減成 8 個）。轉接函式在 `engine/llm_x_mv.inc` 的最後：先自己發射一次 `x_xquant`（數位放在掛鉤配給
這個槽位的暫存區，T＝128、K＝14336 時約 9 MB），再把掛鉤的那次發射換成多欄核心。只在穩定版模組有 packed 版面的 GEMV
（`q4k_gemvr` 等六個，`llm.c` 的 `q4_packed`／`q6_packed`）時交出槽位，所以多欄核心看到的權重一定是 packed 版面；K 不是 256 的倍數、
沒有對齊 16 位元組時改成每欄一次穩定版 `q4k_gemvr`／`q6k_gemvr`，再把掛鉤那次換成空發射。T＝2、3（推測解碼的驗證步、
提示最後幾欄）也不交給多欄核心（一個單位一律算 8 欄，T＝2 時 3/4 白做）：轉接函式照 `w_gemvN` 沒有這個槽位時的選擇與
排法發射穩定版 `q4k_gemv2r`／`q4k_gemvc3r`、`q6k_gemv2r`／`q6k_gemvc3r`，所以解碼與推測解碼的驗證步保持穩定版的數值；
`LLM_EXT_X_GEMM_SMALL=1` 讓它們也走多欄核心（給卡上的 A/B，待 RTX 5090 實測）。
因為這兩個槽位沒有穩定版的核心，多欄核心發射失敗時沒有退路（訊息是「…沒有穩定版核心，錯誤交回引擎」，引擎接著停下）：`LLM_X5090=1` **不**打開這一組（`engine/llm_hook.inc` 的
`llmx_env_subst`），只有 `LLM_EXT_X_GEMM=1` 或 `LLM_EXT_SUBST=q4k_gemm=x_q4k_gemm,q6k_gemm=x_q6k_gemm` 明確指定才打開。
`llm.c` 一個字都沒改。數值：每一欄和 `x_q4k_mv`／`x_q6k_mv` 在同一個 ks 下逐位元相同（模擬器上的 GPU 本體，
`kuda/experimental/ops/tests/test_x_gemm_emu.cpp`，32 項，含 10 個變異，其中 3 個針對零點項），所以也在 `x_q4k_mv` 的推導誤差界內；
和穩定版不逐位元相同。模擬器上 C 對應版本照穩定版的順序逐欄計算；`x_xquant` 的 C 對應版本在每個槽寫一個檢查標記（步長與 x 的雜湊），
多欄核心的 C 對應版本對不上標記的那一欄整欄給 NaN，所以數位暫存區的指標、`x_xquant` 的發射與 grid 在模擬器上也受端對端測試檢查。
`xgemm/tests/test_x_gemm_e2e.c` 確認兩個開關都裝上核心、`LLM_X5090=1` 單獨不打開、
200 個 token 的提示真的以 T＝128 發射，接下來的貪婪 token 與提示之後一步的 logits 和穩定版相同（模擬器上差是 0，穩定版那一步的
max|logit| 約 31.5）。`llm_generate_ids` 在測試裡用 `LLM_HOST_ARGMAX=1` 跑：用裝置上的 argmax 時它之後的 `llm_step` 不把 logits 讀回來，
以前的版本因此比較的是兩個全是 0 的向量（現在另外要求 max|logit| 大於 0）。selftest 模型各用 11 與 12 個 token 的提示，prefill 分成 8＋2 與 8＋3，
所以 T＝2 與 T＝3 都真的發射過，並且改跑穩定版（T＝3 是 `*_gemvc3r`）；每次多欄核心接下的發射前面剛好一次 `x_xquant`。
在轉接函式裡把數位指標移 16 位元組、或 T＝3 改用兩欄的 `*_gemv2r` 的變異，這個測試都會失敗（手動跑過，不在閘門裡）；轉接函式出錯與發射失敗時印的是「沒有穩定版核心，錯誤交回引擎」。閘門之外另外手動跑過一次
`LLM_EXT_X_GEMM=1 LLM_EXT_CENSUS=1 LLM_SIM_OPS=1 llm --selftest kuda/cubin`（實驗版 sim 建置）：35 個模型都裝上了兩個多欄核心、
發射統計裡有它們，結果是 `selftest: 1582 passed, 0 failed`，和不開時相同（含 pair==incr、triple==incr；模擬器，不是顯卡）。真卡上的速度、
張量核心效率與 L2 是否留住權重都待 RTX 5090 實測（估計與量法見 README_5090 步驟 6 的 A/B 第 3 步第 6 項）。估計要分權重型別：
每個有用的乘加，Q4_K 是 4 個 MMA 乘加，Q6_K 是 8 個；8B Q4_K_M 的 512 個 token 的線性層只算張量核心時估計約 87–185 ms；逐項目和穩定版每 8 欄讀一次權重的路徑比，在假設的
0.21–0.45 張量核心效率的低端，Q4_K（低於約 0.24）和 Q6_K（低於約 0.33）兩個型別都可能比穩定版慢（指令發射的上限本身比穩定版快）。
另外一個 warp 項目要從數位暫存區讀 8 KB（Q4_K）或 9 KB（Q6_K）的 B 片段；80 位元組的數位列跨 32 位元組的 sector，
所以兩個型別從 L2 搬的都是整個 8 個數位槽，10240 位元組。ks＝4 時一個 CTA 的 4 個 warp 讀的位元組互不相同，
512 個 token 的 prefill 從 L2 送到 SM 約 1.1 TB。每個項目另外用 `cp.async.cg`（略過 L1）從 L2 複製自己的權重區塊
（Q4_K 2304、Q6_K 3360 位元組，和 ks 無關），權重也從 L2 送到 SM 64 次，約 0.27 TB。分段數由 `engine/llm_x_gemm_plan.h` 的模型選，
它把數位（以 sector 計）與權重的流量都算進去（假設 L2 到 SM 每個 SM 每時脈 16 位元組；RTX 5090 的 L2 頻寬沒有公開），
並以最忙的 SM 的工作量比較分段數（grid 小於 C 時各分段數放在一個 SM 上的 CTA 數不同）。T＝128 時 Q4_K 選 ks＝1，
Q6_K 選 ks＝1（N 1024）或 2（`ffn_down`）（讀同一段數位的 warp 可能在 L1 命中，沒有保證）；較短的 T 選擇會變（README_5090 步驟 6）。
在這個假設下 Q4_K 的 ks＝1 項目（4864 位元組，304 時脈）也受 L2 限制，比效率 0.45 的張量核心時間（284 時脈）長。
L2 到 SM 的總量約 0.58 TB（數位命中）到 1.38 TB（不命中）。要比穩定版的理想值（約 149 ms）快，L2 持續頻寬要高於約 3.9–9.3 TB/s，
做到 87 ms 要約 6.7–15.9 TB/s；在假設的 6.6 TB/s 下光是 L2 流量就要約 88–210 ms（上一版以請求的位元組計，寫成 0.53–1.18 TB、
80–180 ms；再上一版只算數位，寫成 3.5–6 TB/s，漏了權重）。另外沒有算進去的有每次多欄發射前的 `x_xquant`（8B、512 個 token
共 896 次發射，約 3.2 GB 的數位寫入加約 2.6 GB 的 x 讀取，大多留在 L2），估計幾 ms 以內。所以整個 prefill 是約 140 ms 起、
低端是沒有增益（穩定版約 330–620 ms）。單位、數字與量法（`ncu` 的 L2 流量與 L1 命中率、`LLM_EXT_MV_KS=1|2|4` 各量一次）見
README_5090 步驟 6，全部待 RTX 5090 實測。`xgemm/tests/test_x_gemm_plan.c` 檢查這個模型對 8B 形狀的選擇（T＝128 與幾個較短的 T，並對 T＝1–128 和測試自己的模型副本比；
不用顯卡；只檢查模型，不檢查速度），拿掉數位、權重或每個 SM 的 CTA 數那一項時，測試自己的副本選出不同的分段數，檢查會失敗。

**`KUDA_B1_PDL=1`：讓 `x_q4k_mv`／`x_q6k_mv` 的權重預取真的和前一個核心重疊。** 這是 C 版 B1 轉接層的變數（預設關，
`LLM_X5090` 不打開它，Rust 轉接層忽略它）。兩個核心在 `griddepcontrol.wait` 之前只發出權重的 `cp.async`，但以前轉接層用
`cuLaunchKernel` 發射，那些指令沒有作用。打開之後轉接層只對這兩個把手改用 `cuLaunchKernelEx` 加
programmatic stream serialization，而且要等第一個同步點之後（`k3_prepack` 與 `kuModuleLoad` 之後再等一次），其他核心照舊。
計算不變，只改排隊，所以 token 應該完全相同。主機上的檢查（假驅動的單元測試與反向驗證、`llm/scripts/host/pdl_sass_check.sh`
看 sm_120 機器碼裡每一條沒有等待的路上只有從全域到共享的 `LDGSTS`、個數等於權重複製的預期個數、沒有提早結束；N＝0 的空發射也先等待再結束）、估計（P＝512 每個 token 約 0.06–0.18 ms，可能沒有增益）與量法見 README_5090 步驟 6
A/B 第 3 步第 7 項，全部待 RTX 5090 實測。

**精確的快速取樣器接進引擎。** `llm_ext_unit.c` 在 `#include llm.c` 之前定義一個函式型巨集 `sample_token(a, b, c)`，
把第一個引數的第一個記號接在 `LLMX_SAMPLE_` 後面：定義裡那個記號是 `float`（`float *logits`），展開成
`llmx_stable_sample_token(float *logits, …)`，也就是穩定版的函式改名後原樣保留；呼叫裡是 `logits`，展開成
`llmx_sample_route(__COUNTER__, logits, …)`，它呼叫 `x5090_sample_token`（`LLM_EXT_SAMPLER=stable` 時呼叫穩定版）。
`llm.c` 一個字都沒改。編譯期檢查：至少有一個呼叫被轉走（`__COUNTER__` 的差）；`llmx_stable_sample_token`、`rng_next`、
`argmax`、`sort_logit_indices`、`rng_state` 的型別和快速取樣器對照的一樣；第一個記號不是 `float`／`logits` 時留下沒定義的
`LLMX_SAMPLE_<記號>`，編譯失敗。函式本體的改動由 `build.sh`（`LLM_ENGINE=ext` 時比對取樣程式碼和
`sampler/tests/test_sampler_exact.c` 的逐字副本，不同就停止）與 `sampler_exact` 測試抓到。
`llmx_sample_route` 依實際執行的取樣器計數（`llm_ext_sampler_calls`，`llm_load` 時歸零）；`LLM_EXT_CENSUS=1` 時
`llm_free` 在發射統計後印 `llm_ext：取樣器呼叫：x5090 N 次，穩定版 M 次`。兩個取樣器的 token 照設計相同，所以只有
這個計數看得出哪一個真的在跑。以 `-ffast-math` 或 `-ffinite-math-only` 編譯（`__FAST_MATH__`、`__FINITE_MATH_ONLY__`）時
逐位元相同的根據（NaN 判斷、帶號的零、加總順序）不成立，`llmx_sample_route` 一律用穩定版，載入那一行寫出原因。

**閘門裡的檢查**：`tests/engine_ab.sh`（總表的 `engine_ab` 一列，在 `tests/run.sh` 第 2 步開始時於背景執行、總表前收回；
需要主倉庫的 `system/`，沒有時「略過」）。三個建置（穩定版 sim、實驗版 sim 的 `llm` 與 `llm_server`、實驗版真顯卡設定
連結假驅動）同時跑，接著：

- 實驗版 `llm --selftest` 的「N passed, M failed」和穩定版相同（取自 `llm/scripts/host/selftest_sim.baseline`；不同時再跑一次穩定版來比）；
- 合成的量化模型（`llm --synth`）上貪婪與五種取樣設定的 `--gen-ids`：實驗版、實驗版加 `LLM_EXT_SAMPLER=stable`、
  實驗版加 `LLM_X5090=1` 的 token 都和穩定版相同；每一種取樣設定換成 seed + 1 結果都會變（這個模型很尖：溫度 0.7 加
  top_p 0.9、或溫度 1.2 加 top_k 5 加 top_p 0.8 時只剩一個候選，任何 seed 都得到貪婪的結果，什麼都比不到，所以沒有用這些
  設定）；取樣器呼叫的計數：預設全部由 x5090 執行、`LLM_EXT_SAMPLER=stable` 全部由穩定版執行（把
  `llmx_sample_route` 改成一律走穩定版時，其他 45 項照樣通過，只有這一項失敗）；載入那一行的內容；各部分的變數蓋過 `LLM_X5090`；
- `tests/engine_ab.py` 寫的有分詞器的小模型（位元組詞彙、固定的隨機權重）：`--raw` 取樣五種設定與一次 `--stop`，
  三種引擎的文字、結束原因、token 數相同，其中有因 EOS 結束的；伺服器（穩定版 `llm -s`、實驗版 `llm_server`、
  實驗版加 `LLM_X5090=1`）對 13 個請求逐字相同，同一個 seed 連續三次、預設 seed 兩次的結果在同一份裡也相同；
- 假驅動：`ops_x.cubin` 的三種找法與找不到時的說明；
- 編譯期：四種改壞的 `llm.c` 副本（改名、多一個參數、呼叫的引數加括號、回傳型別）都讓實驗版引擎編譯失敗。

`LLM_X5090=1` 在模擬器上用了實驗核心（`x_q4k_mv` 等的 C 對應版本），它們的加總順序和穩定版不同：這裡要求這個固定
合成模型上 token 相同，數值的界限由 `xmv`、`xattn` 的端對端測試把關（1e-5、1e-4 乘 max|logit|）。閘門之外另外手動跑過一次
`LLM_X5090=1 LLM_SIM_OPS=1 llm --selftest kuda/cubin`（實驗版 sim 建置）：35 個模型都載入了取代的核心，結果也是
`selftest: 1582 passed, 0 failed`（模擬器，不是顯卡）。

Rust 轉接層的測試（`rust/kuda-cuda/tests/run.sh` [6]）另外把實驗版引擎連結 Rust 版，在 graph 模式跑同一個 `--gen-ids`：
開著發射統計（掛鉤走慢路徑、看得到每一次發射）時 token 與裝置記憶體雜湊和 C 轉接層的穩定版相同、graph 真的重播；
加 `LLM_X5090=1` 時 token 相同、graph 真的重播。

**沒有檢查到的。** [6] 那裡沒有 `ops_x` 模組（會執行的假驅動不接受 sm_120 的映像），所以那兩次重播的全是穩定版核心：
`x_*` 取代在 graph 模式下（掛鉤的暫存區、`x_attn_split`／`x_argmax` 跨重播的引數）沒有任何測試。真顯卡設定的 `x_*`
轉接函式也從來沒有經過真的驅動模組執行過（只在模擬建置裡、經由內建的描述表執行過）；有分詞器的小模型是 F32，`--raw`
與伺服器的比較碰不到 `x_q4k_mv`、`x_q6k_mv`。實驗核心「發射失敗時改回穩定版」只涵蓋 `kuLaunchKernel` 在呼叫當下回報的錯誤，
不涵蓋核心執行中的錯誤，也不涵蓋 `KUDA_RS_MODE=graph` 延後送出的發射。找到的 `ops_x.cubin` 不檢查版本：只確認核心名稱存在，
更新樹之後要重新產生（README_5090 步驟 6）。

**主機上每個 token 的成本（這台主機上量的，不是顯卡）。** 量法：`LLM_ENGINE=stable` 與 `ext` 各建一份
`build.sh cuda llm`，`CUDA_INC` 指向 CUDA 13.5 的 `cuda.h`，`CUDA_LINK` 指向
`rust/kuda-cuda/tests/fake/null_cuda.c` 編成的空驅動（所有呼叫立刻成功，核心什麼都不做；
`cc -O2 -fPIC -shared -Wl,-soname,libcuda.so.1 null_cuda.c -o <目錄>/libcuda.so.1 -lm`，執行時 `LD_LIBRARY_PATH=<目錄>`）；模型
`SYN_L=32 SYN_E=512 SYN_KV=8 SYN_HD=64 SYN_FF=1024 SYN_V=128256 SYN_CTX=512 llm --synth m32.gguf`；
`LLM_PHASE=1 llm --gen-ids m32.gguf 1,2,3,4 128 --cubin kuda/cubin/ops.cubin --ctx 512 <設定> --seed 1`，每個 token 的時間＝
（`PHASE gen` 的 total − prefill）／128，每種設定跑 5 次取中位數。主機有 4 個 CPU，同時有別的工作在跑。
空驅動預設不寫讀回的緩衝區，引擎看到的 logits 是主機緩衝區原本的內容（多半是 0，全部相同）；
`NULL_CUDA_FILL=3` 時 64 KiB 以上的讀回填入固定的一組常態分布亂數（標準差 3），每個 token 都一樣。

| 讀回的 logits | 設定 | 穩定版 | 實驗版 | 實驗版加 `LLM_EXT_SAMPLER=stable` | 實驗版加 `LLM_X5090=1` |
|---|---|---|---|---|---|
| 不寫（預設） | 貪婪 | 0.012 ms | 0.012 ms | 0.012 ms | 0.012 ms |
| 不寫（預設） | `--temp 0.7 --top-p 0.9` | 13.93 ms | 1.99 ms | 14.04 ms | 2.14 ms |
| 不寫（預設） | `--temp 0.7 --top-k 40` | 12.70 ms | 0.72 ms | 13.17 ms | 0.72 ms |
| `NULL_CUDA_FILL=3` | 貪婪 | 0.012 ms | 0.012 ms | 0.013 ms | 0.012 ms |
| `NULL_CUDA_FILL=3` | `--temp 0.7 --top-p 0.9` | 20.82 ms | 2.63 ms | 19.52 ms | 2.72 ms |
| `NULL_CUDA_FILL=3` | `--temp 0.7 --top-k 40` | 19.98 ms | 1.00 ms | 19.85 ms | 1.00 ms |

（中位數，每個 token。）`PHASE` 的總時間只有 0.1 ms 的解析度，除以 128 之後貪婪那幾格是 ±0.001 ms：0.012 與 0.013
沒有量得出的差別。貪婪時引擎自己的主機時間（32 層、每個 token 約 251 次發射，prefill 算進去平均 256.5 次，含 C 轉接層與
空驅動的呼叫）約 0.012 ms，兩個引擎沒有量得出的差別；取樣時主機的時間幾乎都在取樣器。空驅動上沒有核心時間與真的讀回時間；
真卡上一個 token 的時間待 RTX 5090 實測。`LLM_X5090=1` 這一列在空驅動上找不到 `ops_x.cubin`，只多了設定檔 `sm120`。
`NULL_CUDA_FILL=3` 時四種執行檔的 16 個取樣 token 相同；不寫讀回時 `LLM_X5090=1` 那一列的 token 和別列不同（每個 id
都差 20），原因在空驅動：logits 是沒有被寫過的主機記憶體，內容跟著配置的順序變，所以那幾列只能當時間看，不能當正確性的比較。
之前另一次量測（同一台主機、另一個時段）不寫讀回的那幾格和這張表差不到 10%（例如穩定版 top_p 14.16 ms、實驗版 2.09 ms）；
那次的另一組用的是沒有提交的空驅動變體，數字不能重現，已經換成上表 `NULL_CUDA_FILL=3` 的那幾列。

---

## 5. 真顯卡檢查清單（RTX 5090）

這一節的命令都**未在 RTX 5090 上驗證**。這裡只用假驅動確認過它們能編譯、連結、跑完不當掉
（假驅動的核心什麼都不做，所以那些執行的數字沒有意義）。
穩定版的上機步驟（驅動、`llm` 本身）見 [README_5090.md](../../kuda/backends/cuda_driver_b1/README_5090.md)。

1. 產生核心檔。穩定版寫到 `kuda/cubin/sm_120/ops.cubin`，實驗模組寫到 `llm/build/cubin_sm_120/ops_x.cubin`
   （實驗模組編不過不影響結束碼，摘要裡另外回報）。用 nvcc 13.5.79 跑過，全部通過；產生的檔沒有在顯卡上執行過：

   ```sh
   sh kuda/scripts/build_cubins_sm120.sh
   ```

2. 建置真顯卡版 `llm_x`（`llm/build/x_cuda/llm_x`）：

   ```sh
   sh llm/experimental/build.sh cuda
   ```

3. 自我檢查。真顯卡版一定要給 `--module`（沒給是用法錯誤）；全部通過時結束碼 0：

   ```sh
   llm/build/x_cuda/llm_x selftest --module llm/build/cubin_sm_120/ops_x.cubin
   ```

4. 用真模型算 CE，並和穩定版 `llm_step` 對照。不給 `--module` 時依序找
   「穩定核心檔所在目錄的 `ops_x.cubin`」，再找（穩定核心檔在 `kuda/cubin/<架構>/` 時）
   `llm/build/cubin_<架構>/ops_x.cubin`；都找不到是用法錯誤（結束碼 2）。`kuda/cubin/sm_120/` 裡沒有
   `ops_x.cubin` 時，下面兩行等價：

   ```sh
   llm/build/x_cuda/llm_x ce model.gguf --cubin kuda/cubin/sm_120/ops.cubin --ids 1,7,42,3,99,200 --check
   llm/build/x_cuda/llm_x ce model.gguf --cubin kuda/cubin/sm_120/ops.cubin --ids 1,7,42,3,99,200 --check \
       --module llm/build/cubin_sm_120/ops_x.cubin
   ```

   `model.gguf` 換成要測的模型；ids 要是它詞彙裡的 token；架構、softcap 與 lm_head 型別的限制見 4.2。

5. 量時間：

   ```sh
   llm/build/x_cuda/llm_x bench --n 64 --v 152064 --e 3584 --k 32 --chunk 8192 \
       --module llm/build/cubin_sm_120/ops_x.cubin
   ```

   主機上同時存在的陣列最多 2 GiB，超過時結束碼 2（縮小 `--n`／`--v`／`--k`／`--e`）。

6. 分塊 GEMM（4.2）：同樣的 `bench` 各跑一次 `LLMX_DEV_TILED=0` 與 `LLMX_DEV_TILED=1`，`--chunk` 用 8192 與 1024；
   再用步驟 4 的 `ce` 各跑一次。每次輸出的開頭有一行 `GEMM 模式：…`，先確認它和設定相符。預期兩種模式逐位元相同
   （前提是 `ops_x.cubin` 用預設的 nvcc `--fmad=true` 編、`NVCC_FLAGS` 沒有改變 FMA 合併，見 4.2），所以下面三樣
   在同一個 `--chunk` 下都應該一字不差，不同就是要回報的錯誤：
   - `ce` 印出的 CE（第 1 遍，只用 `x_gemm_nt_tile`）；
   - `bench` 的 `損失（…）：CE …，KL_tail …` 一行（第 1 遍）；
   - `bench` 的兩行 `梯度摘要（CE|KL_tail，FNV-1a 64）：gH …，gW …`：計時之後另外跑一次 CE 與 KL 的完整梯度，
     把 gH 與每一塊 gWb 讀回主機算摘要，所以這兩行才檢查到第 2 遍的 `x_gemm_nn_acc_tile` 與 `x_gemm_tn_tile`
     （計時的那幾次不讀回梯度）。

   ```sh
   for t in 0 1; do for c in 8192 1024; do
       LLMX_DEV_TILED=$t llm/build/x_cuda/llm_x bench --n 64 --v 152064 --e 3584 --k 32 --chunk $c \
           --module llm/build/cubin_sm_120/ops_x.cubin
   done; done
   LLMX_DEV_TILED=1 llm/build/x_cuda/llm_x selftest --module llm/build/cubin_sm_120/ops_x.cubin
   ```

   最後一行用分塊模式跑自我檢查：裝置上的 gH、gW 對 FP64 參考（在 fp32 容許誤差內，不是逐位元比較），
   最後一行要是 `llm_x selftest: N passed, 0 failed`。

7. 另外三個選用部分（4.2）：分塊模式下，`bench` 再各跑一次 `LLMX_DEV_KEEP=1`、`LLMX_DEV_STORE_Z=1`、`LLMX_DEV_FUSED_P1=1`
   與三個一起開，`--chunk` 用 8192 與 1024，先確認 `其他選用部分：…` 一行和設定相符。`LLMX_DEV_KEEP` 與
   `LLMX_DEV_STORE_Z` 單獨開時，`損失（…）` 一行與兩行 `梯度摘要（…）` 要和步驟 6 的分塊模式一字不差（`STORE_Z` 的
   發射次數每塊少 1）；`LLMX_DEV_FUSED_P1` 改變 fp32 捨入，所以只比 `selftest`（FP64 容許誤差內），CE 的發射次數第 1 遍
   每塊 2 次。把每次的耗時填進結果表。`bench` 的每次耗時是所有重複的平均，四組設定依序用同一個 handle；
   `LLMX_DEV_KEEP` 開著時，每組的第一次仍要配置或加大暫存區（CE 梯度要 gWb，存 logits 時 Z 變成 N×V，KL 要 mt／st
   與較大的 N·K 緩衝區），所以下面用 `--iters 20`，讓第一次的配置只占平均的一小部分。

   ```sh
   for v in LLMX_DEV_KEEP LLMX_DEV_STORE_Z LLMX_DEV_FUSED_P1; do for c in 8192 1024; do
       env LLMX_DEV_TILED=1 $v=1 llm/build/x_cuda/llm_x bench --n 64 --v 152064 --e 3584 --k 32 --chunk $c \
           --iters 20 --module llm/build/cubin_sm_120/ops_x.cubin
   done; done
   for c in 8192 1024; do
       LLMX_DEV_TILED=1 LLMX_DEV_KEEP=1 LLMX_DEV_STORE_Z=1 LLMX_DEV_FUSED_P1=1 \
           llm/build/x_cuda/llm_x bench --n 64 --v 152064 --e 3584 --k 32 --chunk $c \
           --iters 20 --module llm/build/cubin_sm_120/ops_x.cubin
   done
   LLMX_DEV_TILED=1 LLMX_DEV_KEEP=1 LLMX_DEV_STORE_Z=1 LLMX_DEV_FUSED_P1=1 \
       llm/build/x_cuda/llm_x selftest --module llm/build/cubin_sm_120/ops_x.cubin
   ```

   比較 `LLMX_DEV_KEEP` 的耗時時，步驟 6 的分塊模式也用同樣的 `--iters 20` 再跑一次，兩邊的平均才可比。

真顯卡的結果預期和模擬器在同樣的 fp32 容許誤差內一致，但不會逐位元相同（FMA 合併、裝置的 `expf`）。

**結果表**（量到之後填）：

| 項目 | 命令 | 結果 |
|---|---|---|
| `llm_x selftest` 通過／失敗 | 步驟 3 | 待 RTX 5090 實測 |
| `ce --check` 的 \|ΔCE\| 與容許值 | 步驟 4 | 待 RTX 5090 實測 |
| `ce` 的總耗時 | 步驟 4 | 待 RTX 5090 實測 |
| CE 只算損失，每次 (ms) | 步驟 5 | 待 RTX 5090 實測 |
| CE 損失＋梯度，每次 (ms) | 步驟 5 | 待 RTX 5090 實測 |
| KL 只算損失，每次 (ms) | 步驟 5 | 待 RTX 5090 實測 |
| KL 損失＋梯度，每次 (ms) | 步驟 5 | 待 RTX 5090 實測 |
| 裝置記憶體用量（分塊 vs 不分塊） | 步驟 5 | 待 RTX 5090 實測 |
| 分塊 GEMM：CE／KL 每次 (ms)，chunk 8192 與 1024 | 步驟 6 | 待 RTX 5090 實測 |
| 分塊 GEMM：兩種模式的 CE 一字不差 | 步驟 6 | 待 RTX 5090 實測 |
| 分塊 GEMM：兩種模式的梯度摘要（gH、gW，CE 與 KL）一字不差 | 步驟 6 | 待 RTX 5090 實測 |
| 分塊 GEMM：`LLMX_DEV_TILED=1 llm_x selftest` 全部通過 | 步驟 6 | 待 RTX 5090 實測 |
| `LLMX_DEV_KEEP`／`LLMX_DEV_STORE_Z`／`LLMX_DEV_FUSED_P1`：CE／KL 每次 (ms)，chunk 8192 與 1024 | 步驟 7 | 待 RTX 5090 實測 |
| `LLMX_DEV_KEEP`、`LLMX_DEV_STORE_Z`：損失與梯度摘要和分塊模式一字不差 | 步驟 7 | 待 RTX 5090 實測 |
| 四個一起開的 `llm_x selftest` 全部通過 | 步驟 7 | 待 RTX 5090 實測 |
| 折疊前後的解碼速度（tokens/s） | `llm` 分別載入原檔與折疊檔 | 待 RTX 5090 實測 |

---

## 6. 新增一個實驗演算法（檢查清單）

實驗模組是 `llm/experimental/<名稱>/` 這樣的一個目錄，照慣例被找到，不必改任何清單。
下面的步驟在這棵樹較早的版本（沒有 `toy` 時 `tests/run.sh` 是 12 項、檢查通過 6470）的一份副本上照字面走過一次：一個小模組 `toy`，有標頭 `include/toy.h`、
`src/toy.c`（照步驟 3 載入 `ops_x`，呼叫新加的玩具核心 `x_toy_scale`；核心照
[kuda/experimental/README.md](../../kuda/experimental/README.md) 的步驟加入，`test_xkernels.c` 裡加了 3 項數值測試）、
一個工具 `bin/toyc.c`，以及一個測試 `tests/test_toy.c`（自己建 context 呼叫模組，再從 `$X_MOD_BIN/toyc` 執行工具）。
結果：`tests/run.sh` 用 gcc 與 clang 都是 `合計：13 項，檢查通過 6480、失敗 0`、`結果：全部通過`
（多了 `test_toy 通過 4 0`，`test_xkernels` 從 124 變成 130）；總檢查（gcc）的 `x` 是 `13 項，檢查通過 6480`、`abi` 是
`9 個核心檔`，最後一行是 `結果：全部通過`；`b1` 第 [2] 段的使用端清單裡有 `X_MODS` 與 `X_MOD_TOOLS`。
同一個測試多印一行 `略過 …` 時，總表多一列 `test_toy_skips 略過`，結果變成 `結果：通過（1 項略過）`。
現有的兩個模組 `formula`（有工具 `fnetc`）與 `ceql` 也是照這份清單加入的，見 4.5 與 4.6。

1. **開目錄。** `<名稱>` 不能是 `engine`、`bin`、`include`、`tests`（`speed`、`formula`、`ceql` 是現有的模組）。

   ```
   llm/experimental/<名稱>/include/<名稱>.h   自動加進 include 路徑
   llm/experimental/<名稱>/src/*.c            sim 與 cuda 兩種建置都用 speed 的旗標編譯
   llm/experimental/<名稱>/tests/test_*.c     每個檔是一個測試程式
   llm/experimental/<名稱>/bin/<工具>.c       每個檔是一個命令列工具（可以沒有）
   ```

   只有 `bin/` 的目錄也算一個模組。

   `src/*.c` 編不過就是建置失敗（`build.sh` 結束碼 1）。模組**不會**連結進 `llm_x`；要加子命令就得改
   `bin/llm_x/llm_x.c` 與 `build.sh` 的連結行。

2. **只用允許的介面。** 模組只透過 `llm.h`、`llm_ext.h`、`llmx_speed.h`、`kuda.h`（和自己的標頭）使用引擎與裝置；
   唯一的例外是步驟 3 的 `#ifdef KUDA_SIM` 分支，那裡另外引入 `kuda_sim.h` 與 `xkernels.h`。include 路徑不會擋住
   別的標頭，這是規則，不是編譯器的限制。
   `ku*` 只能用真顯卡轉接層提供的 24 個（清單在 [DESIGN.md](DESIGN.md) 的 C6），`kuModuleLoadData` 只能寫在
   `#ifdef KUDA_SIM` 裡。只有總檢查的 `b1` 步驟（第 [2] 段，使用端清單裡的 `X_MODS` 與模組工具的 `X_MOD_TOOLS`）
   會檢查每個模組與工具用到的 `ku*`：`build.sh cuda` 只編譯模組與工具、不連結它們，所以 `tests/run.sh` 的
   `cuda_mock` 列抓不到這種錯。不需要引擎與裝置的模組（例如 `formula`、`ceql`）可以只用 C 標準函式庫。

3. **載入實驗核心模組。** 只需要 CE 或 KL 時直接用 `llmx_dev_open`。要自己呼叫 `ops_x` 的核心時照
   `speed/src/llmx_dev.c` 的寫法：

   ```c
   #ifdef KUDA_SIM
   #include <kuda_sim.h>
   #include "xkernels.h"          /* 宣告 kuda_sim_module_ops_x */
       r = kuModuleLoadData(&mod, &kuda_sim_module_ops_x);   /* 模擬器：內建描述模組 */
   #else
       r = kuModuleLoad(&mod, module_path);   /* 真顯卡：ops_x.cubin，例如 llm/build/cubin_sm_120/ops_x.cubin */
   #endif
       r = kuModuleGetFunction(&fn, mod, "x_gemm_nt");
   ```

   `kuLaunchKernel` 的每個參數指標要指向**型別完全相同**的主機物件（指標用 `CUdeviceptr` 區域變數，
   整數用 `int` 區域變數）；一維發射、block 256。卸載模組前先 `kuStreamSynchronize`。

4. **context 規則。** 載入引擎時，用 `llm_ext_device` 借來的 context 與 stream，不要自己建 context、
   不要銷毀借來的 stream。不載入引擎的測試可以自己 `kuInit`／`kuCtxCreate`／`kuStreamCreate`，
   但在同一個行程裡 `llm_load` 之前要先銷毀。引擎是單例：模型一次載入一個。

5. **寫測試（與工具）。** `tests/test_<x>.c` 建成測試程式 `test_<x>`：
   - 最後一行要印 `<x>: N passed, M failed`（`<x>` 是檔名去掉 `test_` 與 `.c`）；結束碼 0、M = 0、N > 0 才算通過；
     沒有這一行時那一列失敗，備註裡有 `沒有摘要行（最後要印出「<x>: N passed, M failed」）`。
   - 在自己的空目錄裡執行，唯一的參數是 `kuda/cubin` 目錄的路徑；結束時目錄要是空的（暫存檔自己刪），否則失敗。
   - 連結的東西：這個測試、全部編譯成功的模組、speed、實驗引擎單元、tok、gguf、模擬器後端與實驗核心的 C 對應版本。
     不含穩定版 CLI，所以拿不到 `mksyn` 的合成模型產生器，也不需要 `system/`。
   - 只在模擬器上執行（`build.sh --tests` 只限 sim）。
   - 檔名不能和現有的測試程式同名（`test_xkernels test_ref test_fold test_dev test_ext test_e2e test_formula test_ceql mksyn llm_x`）。
   - 有 `src/*.c` 或 `bin/*.c` 卻沒有測試的模組在總表列一列 `mod:<名稱> 略過`，結果不會是「全部通過」。
   - 因為主機缺少條件（例如沒有某個編譯器）而沒有執行的小項，不算通過，要各印一行以 `略過 `（「略過」加一個空白）
     開頭的訊息；記錄裡有這種行時，總表另外列一列 `test_<x>_skips 略過`（執行時在下面印出前 10 行），結果不會是「全部通過」。
   - 要用模組工具時，從 `$X_MOD_BIN/<工具>` 執行；要編譯東西時用 `$X_TEST_CC`（可能含參數，要拆字，見 3.2）；要讀模組裡
     不必建置的檔案（例如腳本）時，從 `$X_MOD_SRC/<名稱>/…` 讀，不要往那裡寫東西（暫存檔放在測試自己的目錄）。

   - **工具（可以沒有）。** `bin/<工具>.c` 是一個命令列工具，名稱就是檔名去掉 `.c`：
     - `build.sh sim` 把它和模組測試連結的同一組東西（不含測試本身）連結成 `<OUT_DIR>/<工具>`；
       `build.sh cuda` 只編譯它。`targets.sh` 把原始檔列在 `SRC_X_MOD_TOOLS`、名稱列在 `X_MOD_TOOL_NAMES`（同樣順序）。
     - 名稱不能和別的工具、`llm_x`、`mksyn`、任何測試程式、`obj`、`targets.status` 相同；撞名時訊息指出兩邊，
       那個工具建置失敗（`llm_x` 與測試程式照建、不會被蓋掉）。
     - 建不起來的工具在 `tests/run.sh` 的總表列一列失敗的 `tool:<名稱>`。
       編譯不過的工具也會讓 `cuda_mock` 那一列失敗（cuda 也編譯工具）。

6. **需要新的核心時**，照 [kuda/experimental/README.md](../../kuda/experimental/README.md) 做：
   新檔 `kuda/experimental/ops/x_<名稱>.cu`，再改四個地方（`manifest`、`xkernels.h`、`sim_xkernels.c`、
   `tests/test_xkernels.c`），然後跑 `sh kuda/experimental/ops/tests/abi_check.sh`。
   - 在 `test_xkernels.c` 為新核心寫數值測試。沒有任何檢查會要求它，而呼叫函式裡參數位移寫錯時，
     只有數值測試會失敗（`abi_check.sh` 照樣通過）。
   - 模組自己用 `kuModuleGetFunction` 取新核心（步驟 3）；`speed/src/llmx_dev.c` 的核心清單 `fn_names[]`
     只在 speed 自己要用這個核心時才要改。
   - 真顯卡上要重新產生 `ops_x.cubin`（第 5 節步驟 1）；舊的 `ops_x.cubin` 裡沒有新核心，
     `kuModuleGetFunction` 會失敗。

7. **跑檢查。**

   ```sh
   sh llm/experimental/tests/run.sh
   sh llm/experimental/tests/run.sh --cc clang
   EWOKOS_SYS=<主倉庫>/system CHECK_HOST_OUT=llm/build/check_host sh llm/scripts/check_host.sh
   EWOKOS_SYS=<主倉庫>/system CHECK_HOST_OUT=llm/build/check_host sh llm/scripts/check_host.sh --cc clang
   ```

   改到 shell 腳本時再跑 `dash -n <腳本>`。總檢查的最後一行要是 `結果：全部通過`。主機缺少 `python3`（3.8 以上）、
   numpy、C++ 編譯器或 clang 時，`formula` 的對應小項只能略過，最後一行會是 `結果：通過（1 項部分略過：x）`：
   這不是你的模組造成的，但也表示那些項目沒有檢查過（見 3.3 與第 7 節）。

8. **遵守設計規則**（全文見 [DESIGN.md](DESIGN.md)）：
   - C1：不移動、不改名、不修改上游擁有的檔案；新東西放在 fork 自有的目錄。
   - C2：已經寫在文件裡的命令照舊能用（參數、輸出、訊息、結束碼）。
   - C3：這裡沒有 GPU；需要真顯卡的東西標成「待 RTX 5090 實測」，不能寫成量過。
   - C4：建置產出只放在 `llm/build/` 底下，不寫進受追蹤的路徑。
   - C5：程式註解用英文；fork 自有檔案的使用者訊息與說明用正體中文。
   - C6：只用轉接層提供的 24 個 `ku*` 函式；載入引擎時借用它的 context 與 stream。
   - C7：主倉庫的 `system/` 目錄用 `EWOKOS_SYS` 指定。

9. **寫文件。** 在這份 README 的第 4 節加一小節（算什麼、介面、命令、測試實際檢查的條件、限制），
   在第 5 節的結果表加列（格子寫「待 RTX 5090 實測」；只在 CPU 上跑的模組，例如 `formula`、`ceql`，不用加）。
   如果改了實驗介面，調版本號。

---

## 7. 已知限制

- **核心參數的位移只有間接檢查。** `sim_xkernels.c` 裡每個核心的參數解包位移是手寫的。
  `abi_check.sh` 只比對 clang（sm_90）產生的 PTX 參數寬度和描述表的 `param_size[]`；位移本身只由
  `test_xkernels` 在模擬器上間接驗證（位移錯了結果就錯），而且只對有數值測試的核心有效：沒有數值測試的核心
  位移寫錯也不會被發現。nvcc 13.5.79 為 sm_120 產生的參數大小與位移（cubin 裡的 `KPARAM_INFO`）和描述表比對過一次：
  8 個實驗核心與 82 個有 C 對應版本的穩定核心都相同。那是一次性的檢查，不在閘門裡。
- **實驗核心模組是全有或全無。** `build_cubins_sm120.sh` 把全部實驗核心合成一個 `ops_x_all.cu` 編譯，
  這一步失敗就不產生 `ops_x.cubin`（不會拿掉某個核心再試）；`llmx_dev_open` 找不到 8 個核心中的任何一個就失敗。
  一個壞核心會讓全部裝置路徑都不能用。
- **取隱藏狀態的掛鉤只在模擬器的核心組合下驗證過。** `llm_ext_hidden` 依賴引擎在 `llm_step(..., NULL)` 時把
  最後一層 norm 之後的隱藏狀態留在固定的緩衝區。引擎會依載入的核心檔選擇不同的計算路徑；數值只在模擬器上驗證，
  真顯卡版只用假驅動確認能跑完（核心什麼都不做，結果沒有意義）。
- **穩定核心的分類寫在兩個地方。** `kuda/scripts/kernels.manifest` 與 `build_cubins_sm120.sh` 內建的備用分組
  （找不到清單檔時才用）要手動保持一致；`b1` 步驟的第 [7] 段檢查兩者一致。合併上游加了核心檔時兩邊都要補。
- **穩定引擎對某些 lm_head 型別算錯，所以 `ce --check` 拒絕它們。** 穩定版的矩陣向量乘法只對 F32、BF16、
  Q8_0、Q4_K、Q6_K 的 lm_head 算出正確的 logits；其他量化型別（例如 Q5_K）會被送到 Q6_K 的核心而讀錯位元組。
  這是穩定引擎的問題，這裡沒有修。`ce` 不加 `--check` 時照樣可以算（lm_head 由實驗層自己反量化）。
- **真顯卡上的行為未驗證。** 所有數值與正確性結果都來自 CPU 模擬器；真顯卡版只用 B1 假驅動檢查過編譯、連結與
  不當掉。實驗核心沒有調校，效能數字要等 RTX 5090 實測。
- **一個模組連結不起來，全部模組測試與工具都失敗。** 每個模組測試與工具都連結「全部編譯成功的模組」的目的檔
  （步驟 5）。所以某個模組的 `src/*.c` 編得過、卻用了沒有定義的符號時，總表裡**每一個**模組測試與每一個工具都是
  `連結失敗`（在樹的副本裡給 `toy` 加一個呼叫未定義函式的檔：`test_ceql`、`test_formula`、`test_toy`、`tool:fnetc`、
  `tool:toyc` 全部失敗，`build_sim` 也失敗），列的備註不指出是哪個模組；要看 `<X_TESTS_OUT>/logs/build_sim.log` 裡的
  `undefined reference`。
- **「全部通過」需要主機上的幾樣東西。** `test_formula` 有些小項只在主機有條件時才跑，缺了就印「略過」、多一列
  `test_formula_skips`，總檢查的最後一行變成 `結果：通過（1 項部分略過：x）`：`PATH` 上 3.8 以上的 `python3`（Python 橋接
  的 6 項）與 numpy（橋接自我測試裡的分開乘加與 npz 部分）、C++ 編譯器（產生的標頭以 C++ 編譯）、clang 而且能產生
  `aarch64-linux-gnu` 與 `arm64-apple-macos11` 組合語言（各 29 項的組語檢查）、主機有 FMA 指令、`/dev/full`。
  `test_ceql` 在 long double 不比 double 寬的平台上同樣會列 `test_ceql_skips`。
- **Python 橋接只在這台主機的 Python 上跑過。** 實際執行過的是 Python 3.11、3.12（沒有 numpy）與 3.13（numpy 2.5.3），
  都在 x86-64 Linux；3.8 只做了語法檢查，3.9 與 3.10 沒有試過。收到訊號時的清理（`FNETPY_TEST_KILL` 的各個點、SIGTERM 與 SIGINT、
  `TMPDIR` 與 `--work`）在 3.11、3.12、3.13 上都試過；它依賴 CPython 只在呼叫與往回跳的地方處理訊號，3.8 到 3.10 在
  理論上可能有一個指令的空隙，沒有測試能刻意打到那一點，也沒有在那些版本上執行過。它求值時每次都重新檢查整個模型，
  不適合對大模型大量求值。
- **`ceql.c` 與 `-ffp-contract=fast`。** clang 的 `-ffp-contract=fast` 會無視 `ceql.c` 關掉乘加合併的 pragma，沒有辦法在
  編譯時擋下；只有 `test_ceql` 會失敗（4.6）。`-ffast-math` 與 `-ffinite-math-only` 由 `#error` 擋下；gcc 另外擋下
  `-fno-signed-zeros` 與 `-funsafe-math-optimizations`，clang 不定義對應的巨集，這兩個只能靠 `test_ceql`（4.6）。
- **組語掃描器的已知漏洞。** `test_formula` 的組語檢查不會把帶 `rep` 前綴的字串指令當成迴圈抓出來；產生器不會產生它們（4.5）。
- **其他。** 折疊只支援固定的架構清單與 F32 消費者；`ce` 不支援 softcap 與清單外的架構（含 gemma4）；
  KL 需要同一套詞彙，而且是全詞彙 KL 的下界；模擬器上的 `bench` 耗時只反映模擬器本身。
