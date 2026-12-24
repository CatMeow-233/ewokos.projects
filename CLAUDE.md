# 給接手維護這個 fork 的人

這是 ewokos.projects 的 fork，上游是 `MisaZhu/ewokos.projects`。fork 只在 `kuda/` 與 `llm/` 裡加東西
（另外就是根目錄的這個檔），其餘目錄和上游相同。下面的路徑都相對於這個目錄（projects 根目錄）；`<主倉庫>` 指包含 `system/` 的
ewokos 主倉庫檢出。

## fork 加了什麼

- **RTX 5090 路線（路線 B1）**：`kuda/backends/cuda_driver_b1/` 是一層轉接，在連結時取代 libkuda，把 llm
  用到的 24 個 `ku*` 函式轉給 NVIDIA 官方的 CUDA Driver API。sm_120 核心用
  `kuda/scripts/build_cubins_sm120.sh` 編，真顯卡版 `llm` 用 `llm/scripts/build_linux_5090.sh` 建置。
  **未在 RTX 5090 上驗證**：轉接層只在假驅動上執行過；核心用真的 nvcc 13.5.79 編過（全部編得成 sm_120），沒有在顯卡上執行過。
- **實驗版引擎給 `llm` 與 `llm_server`**：建置時 `LLM_ENGINE=ext`（`llm/scripts/host/build.sh`、`llm/scripts/build_linux_5090.sh`；
  預設 `stable` 完全照舊）讓它們連結 `llm/experimental/engine/llm_ext_unit.c`。執行時 `LLM_X5090=1` 打開給這張卡的部分
  （設定檔 `sm120`、穩定版模組也有的核心換成 `ops_x` 的實驗核心；不碰推測解碼），每一部分另有自己的變數且優先；
  prefill 的多欄核心 `x_q4k_gemm`／`x_q6k_gemm` 沒有穩定版的退路，只有 `LLM_EXT_X_GEMM=1` 打開（`LLM_X5090=1` 不開）；
  精確的快速取樣器在實驗版引擎裡預設就開（逐位元相同，`LLM_EXT_SAMPLER=stable` 改回）。載入時印一行
  `llm_ext：引擎 ext；…`（`LLM_EXT_CENSUS=1` 才看得到真的執行了哪些取代、取樣器各呼叫幾次；統計在 `llm_free` 時印出，
  `llm_server` 從不呼叫 `llm_free`，所以只有 `llm` 看得到）。`build_linux_5090.sh` 的
  `OUT_DIR` 從 `projects/llm` 算起，另外指定時寫絕對路徑。說明在 [README_5090.md](kuda/backends/cuda_driver_b1/README_5090.md) 步驟 6 與
  [llm/experimental/README.md](llm/experimental/README.md) 4.8。**未在 RTX 5090 上驗證**。
- **主機閘門**：`llm/scripts/check_host.sh` 一次跑完七項離線檢查（B1 自檢、模擬自我測試與基準、模擬器
  映像載入、API 鎖、實驗層測試、實驗核心 ABI、Rust 工作區）。不需要顯卡，也不需要 CUDA Toolkit。
- **實驗層**：`llm/experimental/` 與 `kuda/experimental/`。三個訓練用的演算法（RMSNorm 權重折疊、分塊
  交叉熵、top-K 加尾桶的 KL 蒸餾損失）與它們的實驗核心模組 `ops_x`。只新增，不改穩定版的行為與 API。
  另有兩個只用 C 標準函式庫的自足模組：`llm/experimental/formula/`（無分支分段稀疏公式網路，工具 `fnetc`，
  Python 橋接 `formula/py/fnetpy.py`）與 `llm/experimental/ceql/`（CEQL 基底，只有基底，沒有樹狀執行器與訓練器）。
  兩個都是照公式寫的參考實作，沒有附訓練好的模型、訓練器或模型轉換器；見 [llm/experimental/README.md](llm/experimental/README.md) 4.5、4.6。
  模組的命令列工具放在 `llm/experimental/<模組>/bin/<工具>.c`，同樣靠慣例建置。
- **Rust 工作區**：`llm/experimental/rust/`，兩個不依賴外部套件的 crate。`fnet` 是 formula 模組的 SIMD 執行環境（和 C 版逐位元相同）；
  `kuda-cuda` 是 B1 轉接層的 Rust 版，多一個把整串發射併成少數幾次 `cuGraphLaunch` 的模式，建置時用 `KUDA_CUDA_IMPL=rust` 選用，
  預設仍是 C 版。見 [llm/experimental/rust/README.md](llm/experimental/rust/README.md)。

## 檔案歸屬

| 類別 | 路徑 | 規則 |
| --- | --- | --- |
| 上游的 | `kuda/libs`、`kuda/include`、`kuda/cubin`、`kuda/README.md`、`llm/libs`、`llm/include`、`llm/bin`、`llm/tests`、`llm/README.md`、`llm/docs`、所有 Makefile、`kuda/` 與 `llm/` 以外的一切；`llm/scripts/` 的 `run_sim_selftest.sh`、`build_host_llm.sh`、`build_host_server.sh`、`run_host_tests.sh` 與伺服器 HTTP 介面的測試腳本（那裡唯一的 `test_*.sh`） | 不改、不搬、不改名 |
| fork 的 | `kuda/backends/**`、`kuda/experimental/**`、`kuda/scripts/kernels.manifest`、`kuda/scripts/build_cubins_sm120.sh`、`llm/experimental/**`、`llm/scripts/check_host.sh`、`llm/scripts/build_linux_5090.sh`、`llm/scripts/host/**`、`llm/scripts/README.md`、這個檔 | 可以改；改完跑閘門 |

唯一的例外：上游的 `llm/libs/engine/src/llm.c` 帶著 fork 的 `LLM_REAL_CUDA`／`LLM_HOST_UNIFIED_PTR` 拆分
（`LLM_HOST` 只代表「在一般主機上編譯」，「裝置指標就是主機指標」改由 `LLM_HOST_UNIFIED_PTR` 代表，只在模擬建置
自動開啟；真顯卡建置用 `-DLLM_HOST -DLLM_REAL_CUDA`）。fork 以前照上游原文移植的兩個修正（`weights_bind()` 的
`ALLOC`、`generate_ids()` 的 `E.tok &&`）已經在上游 `f79e78c` 裡，不再是 fork 的修改。
不要再往這個檔加東西。細節見 [DESIGN 1.1](llm/experimental/DESIGN.md)。

## 規則 C1–C7

全文與理由在 [llm/experimental/DESIGN.md](llm/experimental/DESIGN.md) 第 0 節。

- **C1** 上游的檔不搬、不改名、不修改（上表）。
- **C2** 已經寫在文件裡的指令（`build_cubins_sm120.sh`、`build_linux_5090.sh`、`run_selfcheck.sh`）照舊可用：同樣的環境變數、產出、訊息與結束碼。
- **C3** 需要真顯卡才能確認的事，一律標成「待 RTX 5090 實測」，不當成量測結果。
- **C4** 建置產物只放在 `llm/build/**` 或呼叫者指定的目錄，不寫進受版本控制的路徑。
- **C5** C 原始碼註解用英文；fork 腳本的說明、印出的訊息與使用文件用正體中文。
- **C6** 實驗層只呼叫 B1 轉接層實作的 24 個 `ku*` 函式（清單在 DESIGN C6）；`kuModuleLoadData` 只能寫在 `#ifdef KUDA_SIM` 裡。
- **C7** 需要主倉庫 `system/` 的建置一律用 `SYS=${EWOKOS_SYS:-$(dirname "$PROJS")/system}` 找它；找不到時需要它的項目列為「略過」。

## 每次提交前

```sh
EWOKOS_SYS=<主倉庫>/system sh llm/scripts/check_host.sh
EWOKOS_SYS=<主倉庫>/system sh llm/scripts/check_host.sh --cc clang
```

- 一次要跑十幾分鐘以上：selftest 把上游完整的自我測試跑兩次（描述表模式與讀 `kuda/cubin` 的補齊模式）。
  gcc 與 clang 可以用不同的 `CHECK_HOST_OUT` 同時跑（[llm/scripts/README.md](llm/scripts/README.md) 2.7）。
- 兩次都要以「通過」結束（結束碼 0）。fork 的樹上應該是 `結果：全部通過`。最後一行是 `結果：通過（…）`
  時，看括號：略過、部分略過、未執行的項目等於沒有檢查；沒有 `system/` 不算檢查過。
- `x` 的「部分略過」通常是一列 `test_<模組>_skips`：模組測試有小項因為主機缺東西沒跑（`formula` 要 3.8 以上的
  `python3` 與 numpy、C++ 編譯器、能產生 AArch64 組語的 clang 等）。在缺這些的主機上這是預期的，但那些項目沒檢查到；
  提交前要在東西齊全的主機上看到 `結果：全部通過`。細節見 [llm/experimental/README.md](llm/experimental/README.md) 3.3。
- `rust` 需要 cargo（含 clippy 與 `aarch64-unknown-linux-gnu` 目標）；沒有 cargo 時整項略過。
- 不要用 `--skip` 讓閘門變綠。
- 改過的 shell 腳本用 `dash -n <腳本>` 檢查語法。
- `git status` 不應出現建置產物：它們只能在 `llm/build/` 底下（git 不追蹤）。`fnetpy.py` 一律用 `python3 -B` 執行
  （import 時設 `PYTHONDONTWRITEBYTECODE=1`）。`llm/experimental/formula/py/.gitignore` 讓 `git status` 看不到那裡的
  `__pycache__` 與 `.pyc`，但 `test_formula` 看得到：`formula/py` 裡已經有位元組碼時它改印略過，刪掉就好。

某一項紅了：看 `llm/build/check_host/<項目>.log`（或 `CHECK_HOST_OUT` 指定的目錄）。各項的意思、常見原因
與處理方向見 [llm/scripts/README.md](llm/scripts/README.md) 第 2.8 節。原則：先分清楚是 fork 的改動還是上游
造成的；fork 的退步先修好，不要拿更新基準或鎖定檔來讓它變綠。

## 產生的檔：不手動修改

| 檔案 | 怎麼重新產生 | 什麼時候可以 |
| --- | --- | --- |
| `llm/scripts/host/selftest_sim.baseline`（描述表模式） | `sh llm/scripts/host/selftest_sim.sh --update`；提早中止的結果用 `--update --accept-abort` | 查明差異來自上游、或結果變好之後；先讀 `git diff`，提交說明寫原因 |
| `llm/scripts/host/selftest_sim.fill.baseline`（讀 `kuda/cubin` 的補齊模式） | `sh llm/scripts/host/selftest_sim.sh --image-fill --update --baseline llm/scripts/host/selftest_sim.fill.baseline` | 同上；檔頭第一行固定寫 `selftest_sim.baseline -`，那是工具的寫法，不是錯 |
| `llm/scripts/host/locks/*.lock` | `sh llm/scripts/host/api_lock.sh --update` | 只有上游新增或改了穩定 API 時；diff 裡每一行 `-` 都要說得出原因 |

審查的要求見 [llm/scripts/README.md](llm/scripts/README.md) 第 4.6 與 5.4 節。fork 自己的改動不應該讓
鎖定檔出現 `-` 行。

## 要加東西時

- 新的實驗演算法：[llm/experimental/README.md](llm/experimental/README.md) 第 6 節（檢查清單）。新的模組目錄
  `llm/experimental/<模組>/` 靠慣例自動被建置與測試，不必改清單。
- 新的實驗核心：[kuda/experimental/README.md](kuda/experimental/README.md) 第 5 節（新檔加四個地方）。
- 兩個主機後端：[kuda/backends/README.md](kuda/backends/README.md)。
- 在 RTX 5090 上把整套跑起來：[kuda/backends/cuda_driver_b1/README_5090.md](kuda/backends/cuda_driver_b1/README_5090.md)。

## 合併上游之後

步驟在 [llm/scripts/README.md](llm/scripts/README.md) 第 6 節：先合併、跑閘門，逐項找出紅的原因（上游改了什麼、
fork 的哪個檔要跟著改），修 fork 的檔，再做產生的檔的步驟（分類新的核心檔、更新 API 鎖、重新產生兩份基準），
最後跑閘門並把文件裡的數字更新成量到的。第 6 節以 `f79e78c` 這次合併為例。主倉庫那邊只會在子模組指標
`projects` 上衝突；`llm.c` 這次有一處衝突（6.2）。

## 寫結果時的誠實規則

- 這裡沒有 GPU。沒在真顯卡上跑過的事，一律寫「未在 RTX 5090 上驗證」；
  真顯卡的速度、記憶體、每秒 token 數，在有人實測之前寫「待 RTX 5090 實測」。
- 只引用量到的數字，並附上產生它的指令。模擬器與假驅動上的數字不是顯卡的結果。
- 尾桶 KL 是把老師與學生都併成 K+1 個結果（K 個保留的 token 加一個尾桶）之後的精確 KL，是完整詞彙 KL 的
  **下界**；只有兩個分佈在尾巴裡的形狀相同時才相等。不要稱它為完整的 KL。負責人自己的隔離主張清單的 C6 項
  （那份清單的編號）記載尾桶這一組在一次比較裡輸給有偏的 top-k 組，而那次比較本身已標成無效、要重跑：不能宣稱它在品質上有優勢。
- 不寫沒量過的加速。

## 慣例

- 腳本與工具印出的訊息用正體中文；改既有檔時沿用它原本的註解語言。
- 腳本是 POSIX sh，要能在 dash 與 mawk 下執行（不用 bash 或 gawk 的擴充）。
- 建置產物不進檢出：只寫進 `llm/build/` 或指定的輸出目錄。
- 文件裡的路徑寫成相對於 projects 根目錄；不寫個人的主目錄或暫存路徑。
