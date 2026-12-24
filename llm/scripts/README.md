# llm/scripts：主機腳本與離線閘門

這個目錄放在主機（Linux 或 macOS）上建置與檢查 `kuda` 與 `llm` 的腳本。大部分不需要顯卡，也不需要
CUDA Toolkit：它們在 CPU 模擬器（libkuda 的 CPU sim）或 B1 測試用的假驅動上跑。

這份文件寫的是「怎麼用」：選項、環境變數、預設值、結束碼、輸出，以及合併上游之後的步驟。
規則與設計理由在 [llm/experimental/DESIGN.md](../experimental/DESIGN.md)（文中「DESIGN x.y」指那裡同號的一節）。

**未在 RTX 5090 上驗證。** 這裡的每個結果都來自 CPU 模擬器或假驅動；核心只以 C 對應版本（C twin，
`.cu` 檔當成 C 編譯）跑過。文中引用的數字都附上產生它的指令，是在一台 x86-64 Linux 主機（gcc 13、
clang 18、dash、mawk）上量到的，不是顯卡的結果。

所有指令都在 projects 根目錄（含 `kuda/` 與 `llm/` 的那一層）執行。`<主倉庫>` 指包含 `system/` 的
ewokos 主倉庫檢出；projects 是它的子模組時，`system/` 就在 projects 旁邊，不必設 `EWOKOS_SYS`。

## 目錄

1. [這個目錄裡有什麼](#1-這個目錄裡有什麼)
2. [check_host.sh：每次提交前的離線閘門](#2-check_hostsh每次提交前的離線閘門)
3. [targets.sh 與 build.sh：主機建置](#3-targetssh-與-buildsh主機建置)
4. [selftest_sim.sh：模擬自我測試與基準](#4-selftest_simsh模擬自我測試與基準)
5. [api_lock.sh：穩定 API 的鎖](#5-api_locksh穩定-api-的鎖)
6. [合併上游之後](#6-合併上游之後)
7. [sass_audit_sm120.sh 與 get_nvcc.sh：不需要顯卡的 sm_120 機器碼稽核](#7-sass_audit_sm120sh-與-get_nvccsh不需要顯卡的-sm_120-機器碼稽核)

相關文件：

| 想做的事 | 文件 |
| --- | --- |
| 實驗層是什麼、怎麼加一個演算法 | [llm/experimental/README.md](../experimental/README.md) |
| 寫實驗核心（ops_x） | [kuda/experimental/README.md](../../kuda/experimental/README.md) |
| 兩個主機後端（真顯卡轉接層、模擬器的映像載入） | [kuda/backends/README.md](../../kuda/backends/README.md) |
| 在 RTX 5090 上把整套跑起來 | [README_5090.md](../../kuda/backends/cuda_driver_b1/README_5090.md) |
| 接手維護的人先看的摘要 | [CLAUDE.md](../../CLAUDE.md) |

---

## 1. 這個目錄裡有什麼

| 檔案 | 歸屬 | 用途 |
| --- | --- | --- |
| `check_host.sh` | fork | 一次跑完七項離線檢查（第 2 節） |
| `build_linux_5090.sh` | fork | 在裝了 NVIDIA 官方驅動的 Linux 上建置真顯卡版 `llm` 與 `llm_server`（見 [README_5090.md](../../kuda/backends/cuda_driver_b1/README_5090.md)） |
| `host/targets.sh` | fork | 主機建置唯一的原始檔與旗標清單（第 3 節） |
| `host/build.sh` | fork | 建置模擬版或真顯卡版的 `llm`、`llm_server`（第 3 節） |
| `host/selftest_sim.sh` | fork | 模擬自我測試，和基準比對（第 4 節） |
| `host/selftest_sim.baseline` | fork，產生的檔 | 描述表模式的自我測試基準；只用 `selftest_sim.sh --update` 改寫 |
| `host/selftest_sim.fill.baseline` | fork，產生的檔 | 補齊模式（讀 `kuda/cubin`）的自我測試基準；只用 `selftest_sim.sh --image-fill --update --baseline host/selftest_sim.fill.baseline` 改寫（4.6） |
| `host/api_lock.sh` | fork | 穩定 API 的鎖定檢查（第 5 節） |
| `host/locks/*.lock` | fork，產生的檔 | 五個穩定標頭的鎖定清單；只用 `api_lock.sh --update` 改寫 |
| `host/sass_audit_sm120.sh`、`host/probe_sm120.cu` | fork | 用 nvcc 與 cuobjdump 記錄 sm_120 的機器碼（第 7 節）；需要 nvcc，不需要顯卡 |
| `host/get_nvcc.sh` | fork | 在你指定的目錄裡從 PyPI 安裝 NVIDIA 的編譯器套件（第 7 節）；只有你親自執行時才下載 |
| `host/tests/test_sass_audit.sh`、`host/tests/sass_fixture_*.txt` | fork | 稽核腳本的測試與固定資料（不需要 nvcc） |
| `run_sim_selftest.sh`、`build_host_llm.sh`、`build_host_server.sh`、`run_host_tests.sh`，以及伺服器 HTTP 介面的測試腳本（這個目錄裡唯一的 `test_*.sh`） | 上游 | 照原樣保留，不修改 |

上游的四個腳本會把執行檔寫進 `llm/tests/` 底下（伺服器測試腳本經由 `build_host_server.sh`），其中
`llm/tests/llm_selftest.bin`、`llm/tests/llm_server_host.bin` 受版本控制（DESIGN C4）。不要在檢出裡直接
執行它們；改用 `host/` 的對應腳本：建置用 `host/build.sh`，自我測試用 `host/selftest_sim.sh`。

所有 fork 的腳本都是 POSIX sh，在 dash 與 mawk 下執行；印出的訊息是正體中文。建置產物只寫進
`llm/build/` 底下（git 不追蹤）或呼叫者指定的目錄。

---

## 2. check_host.sh：每次提交前的離線閘門

「閘門」指每次提交前都要通過的離線檢查。每次提交前用預設編譯器和 clang 各跑一次，兩次都要以「通過」
結束：

```sh
EWOKOS_SYS=<主倉庫>/system sh llm/scripts/check_host.sh
EWOKOS_SYS=<主倉庫>/system sh llm/scripts/check_host.sh --cc clang
```

腳本可以從任何目錄執行，它從自己的位置找到 projects 目錄。合併上游 `f79e78c` 之後，selftest 要把上游的完整自我測試
跑兩次（4.1），一次完整的執行在這台主機上要十幾分鐘以上；時間主要看主機忙不忙。不帶選項、依序跑六項（`cc` 是 gcc 13）
量到共 993 秒（b1 153、selftest 557、simimg 16、api 50、x 211、abi 1），最後一行 `結果：全部通過`；那時這台 4 個 CPU 的主機上
另有別的工作，負載平均從個位數變到 80 左右。合併之前約 100 秒。現在的樹（七項，加了實驗核心、`engine_ab` 與 `rust`）在新的複本上
同時跑 gcc 與 `--cc clang` 兩次：gcc 共 1293 秒（b1 77、selftest 265、simimg 9、api 12、x 330、abi 5、rust 594），
clang 共 1194 秒（b1 72、selftest 211、simimg 7、api 12、x 328、abi 5、rust 559），兩次最後一行都是 `結果：全部通過`、結束碼 0。也可以把四組項目分開同時跑（`--only b1`、`--only selftest`、
`--only simimg,api,abi`、`--only x`，各用自己的 `CHECK_HOST_OUT`，2.7），2.6 的秒數就是這樣量的（負載平均約 70 到 125，所以比較慢）。

### 2.1 七個項目

依序執行。每一項的完整輸出存在 `<輸出目錄>/<項目>.log`。

| 項目 | 執行什麼 | 需要什麼 | 什麼時候列為「略過」 |
| --- | --- | --- | --- |
| `b1` | `kuda/backends/cuda_driver_b1/tests/run_selfcheck.sh`：路線 B1 轉接層的自檢（假驅動） | C 編譯器；其中 [2] 的 CLI／SERVER 元件、[6] 的完整連結、[8] 的煙霧測試另外需要 `system/` | 這一項本身不會略過。沒有 `system/` 時，需要它的小項各自略過，這一項算「部分略過」 |
| `selftest` | `llm/scripts/host/selftest_sim.sh` 兩次：描述表模式（比 `selftest_sim.baseline`）與讀 `kuda/cubin` 的補齊模式（`--image-fill`，比 `selftest_sim.fill.baseline`）；再跑 `selftest_sim.sh --selftest`（比對邏輯本身的測試） | `system/`、`kuda/cubin/` 的核心檔 | 兩次都沒有失敗、至少一次回報缺少前置條件（結束碼 4），而且比對邏輯的測試通過 |
| `simimg` | `kuda/backends/sim_host/tests/run.sh`：模擬器映像載入接合層的測試 | C 編譯器、`kuda/cubin/ops.cubin`、`kuda/cubin/vectorAdd.sm_87.cubin`（`ops.fatbin`、`ops.kfatbin` 存在時也測）；不需要 `system/` | `kuda/backends/sim_host` 整個不存在，或測試腳本回報缺少前置條件（結束碼 4） |
| `api` | `llm/scripts/host/api_lock.sh`，再跑 `api_lock.sh --selftest` | 只要 sh 與 awk | 不會略過 |
| `x` | `llm/experimental/tests/run.sh --cc <編譯器>`：實驗層的全部測試 | C 編譯器；用到穩定版 CLI 的小項（test_ext、test_e2e、smoke、cuda_mock 的一小項）需要 `system/`。`test_formula` 的一部分小檢查另外需要 PATH 上的 `python3`（3.8 以上，部分要 numpy）、C++ 編譯器（`c++`、`g++` 或 `clang++`）與 `clang`；缺了只略過那些小檢查（2.8） | `llm/experimental` 整個不存在。小項略過時算「部分略過」 |
| `abi` | `kuda/experimental/ops/tests/abi_check.sh`：實驗核心的參數版面檢查 | 支援 CUDA 的 clang | `kuda/experimental` 整個不存在，或 clang 不能編 CUDA |
| `rust` | `llm/experimental/rust/tests/run.sh --cc <編譯器>`：`fnet`（和 C 的 fnetc 差分比對）與 `kuda-cuda`（B1 轉接層的 Rust 版，對會執行的假驅動和 C 版比對） | cargo、C 編譯器、binutils；引擎的比對需要 `system/`；clippy、rustup 的 `aarch64-unknown-linux-gnu` 目標；`CUDA_INC` 指到真的 `cuda.h` 時多一項比對 | `llm/experimental/rust` 整個不存在，或沒有 cargo。缺 clippy、AArch64 目標或 `system/` 時算「部分略過」 |

目錄還在、裡面的測試腳本卻不見了（例如 `llm/experimental` 在、`llm/experimental/tests/run.sh` 不在），
算「失敗」，不是「略過」。

### 2.2 選項

| 選項 | 意思 |
| --- | --- |
| `--only <清單>` | 只跑這些項目。清單用逗號分隔，例如 `--only api,x`；也可以寫成 `--only=api,x` |
| `--skip <清單>` | 跳過這些項目（寫法同上） |
| `--cc <編譯器>` | 指定 C 編譯器，等同 `CC=<編譯器>`；預設 `cc` |
| `--image-fill` | selftest 只跑讀核心檔的補齊模式（比 `selftest_sim.fill.baseline`），傳給 `selftest_sim.sh` |
| `--image-strict` | selftest 只跑嚴格模式（讀核心檔，不補也不拿；比 `selftest_sim.baseline`），傳給 `selftest_sim.sh`。和 `--image-fill` 只能選一個（結束碼 2）。合併上游 `f79e78c` 之後這一項一定失敗：嚴格模式在 `qwen3 F32` 之後中止（`kuLaunchKernel(...) -> named item not found`，原因在上游，4.1），又是和描述表模式的基準比；只用來查問題 |
| `--list` | 印出七個項目的名稱後結束 |
| `-h`、`--help` | 印出腳本開頭的說明 |

不認得的項目名稱（例如 `--only foo`）是用法錯誤，結束碼 2。

### 2.3 環境變數

| 變數 | 預設 | 意思 |
| --- | --- | --- |
| `EWOKOS_SYS` | projects 旁邊的 `system/` | 主倉庫的 `system/` 目錄（tinyjson、mstr）。相對路徑以執行時的目前目錄為準，傳給各項之前換成絕對路徑 |
| `CHECK_HOST_OUT` | `llm/build/check_host` | 輸出目錄。相對路徑以目前目錄為準。無法建立時結束碼 2 |
| `CHECK_HOST_STEP_TIMEOUT` | `3600` | 每一項的時間上限（秒）；`0` 表示不設上限。超過的項目列為失敗。沒有 `timeout` 指令時不設上限。不是非負整數時結束碼 2 |
| `CC` | `cc` | C 編譯器；`--cc` 優先 |
| `LLMX_NO_WRAP` | 不設定 | 閘門不用它：跑 `x` 之前如果有設定，會清掉並印一行 `注意  已清掉環境變數 LLMX_NO_WRAP（原本是「…」）…`，因為它會讓 test_dev 少跑錯誤注入與記憶體帳目的檢查 |
| `CUDA_INC`、`CUDA_HOME` | 不設定 | 只有 `rust` 用：找得到真的 `cuda.h` 時多一項比對（Rust 版轉接層手寫的宣告）。其他項目一律用假驅動的標頭，不受影響 |

projects、`system/` 與輸出目錄的路徑都不能含空白（結束碼 2）。

### 2.4 每一項的狀態

| 狀態 | 意思 |
| --- | --- |
| `通過` | 這一項跑完而且通過 |
| `失敗` | 這一項失敗、超過時間上限，或它的目錄還在、測試腳本卻不見了 |
| `略過` | 缺少前置條件（見 2.1 的表） |
| `未執行` | 被 `--only` 或 `--skip` 排除；說明欄寫 `依要求沒有執行（--only）` 或 `（--skip）` |

另外兩種情況，那一列仍是「通過」，但最後一行不會是「全部通過」：

- **部分略過**：這一項通過，但裡面有小項略過。b1 的記錄裡有「略過」訊息時，說明欄加上
  `（其中有 N 行略過訊息，見記錄）`；x 的結果是 `結果：通過（N 項略過）` 時也算。
- **已接受的例外**：模擬自我測試用了基準裡審查過的中止記錄（4.5）。說明欄開頭是
  `已接受的例外：<原因>（用了基準裡審查過的例外，不是乾淨的通過）`。目前兩份基準都沒有中止記錄。

### 2.5 最後一行與結束碼

| 最後一行 | 意思 | 結束碼 |
| --- | --- | --- |
| `結果：全部通過` | 七項都跑了而且都通過，沒有略過、部分略過、未執行或已接受的例外。只有這一種是乾淨的全綠 | 0 |
| `結果：通過（<…>）` | 沒有失敗。括號裡依序列出有的部分，以「；」分隔：`N 項略過`、`N 項部分略過：<項目>`、`N 項未執行：<項目>`、`N 項用了已接受的例外：selftest` | 0 |
| `結果：有 N 項失敗（記錄在 <輸出目錄>）` | 至少一項失敗 | 1 |
| （沒有總表） | 用法錯誤、路徑含空白、輸出目錄無法建立、`CHECK_HOST_STEP_TIMEOUT` 不是非負整數、`--only`／`--skip` 沒選到任何項目、腳本所在的位置不是 projects 檢出（例如經由符號連結或複製到別處執行） | 2 |

這台主機上實際看到的幾種最後一行（前兩列是合併上游 `f79e78c` 之後量的，其餘是合併之前量的；那些情況的判定邏輯沒有變）：

| 情況 | 最後一行 |
| --- | --- |
| fork 的樹，有 `system/`（gcc 與 clang） | `結果：全部通過` |
| fork 的樹，`EWOKOS_SYS` 指向不存在的目錄 | 量到的是 `結果：通過（1 項略過；2 項部分略過：b1 x）`（合併之前是 `1 項部分略過：b1`：現在的穩定版 CLI 需要 `system/`，x 也有三列略過）；那次還沒有 rust 這一項。現在有 cargo 的主機上 rust 的 [6] 也會略過，最後一行應該是 `結果：通過（1 項略過；3 項部分略過：b1 x rust）`，沒有 cargo 時是 `結果：通過（2 項略過；2 項部分略過：b1 x）`（這兩行是從程式推出來的，沒有重新量） |
| 基準裡有已接受的中止時 | `結果：通過（1 項用了已接受的例外：selftest）` |
| fork 的樹，有 `system/`，PATH 上沒有 `python3` | `結果：通過（1 項部分略過：x）` |
| 沒有 cargo（其他都有） | `結果：通過（1 項略過）`（略過的是 rust） |
| fork 的樹，有 `system/`，PATH 上沒有 `python3`、C++ 編譯器與 `clang` | `結果：通過（1 項略過；1 項部分略過：x）`（略過的是 abi） |
| `--only b1` | `結果：通過（6 項未執行：selftest simimg api x abi rust）` |
| `--skip b1,x` | `結果：通過（2 項未執行：b1 x）` |
| `CHECK_HOST_STEP_TIMEOUT=3 … --only b1,api` | `結果：有 2 項失敗（記錄在 <輸出目錄>）`；兩列的說明都是 `超過時間上限 3 秒（CHECK_HOST_STEP_TIMEOUT），被中止；記錄：…` |

結束碼 0 不等於全綠。提交前要看最後一行：沒有 `system/` 時略過的項目等於沒有檢查。主機少了 `python3`、
numpy、C++ 編譯器或 `clang` 時，最後一行也不會是 `結果：全部通過`：這是預期的，那些小檢查在這台主機上
沒有做（2.8）。提交前要在有這些東西的主機上跑到 `結果：全部通過`。

### 2.6 輸出長什麼樣

fork 的樹（合併上游 `f79e78c` 之後）、有 `system/`、gcc。下面的六列取自分開同時跑的四次 `--only`（第 2 節開頭說的那種跑法，
每次結束碼 0）。不帶選項一次跑完六項時，各列的說明欄和這裡完全相同，只有秒數不同，最後一行是 `結果：全部通過`、結束碼 0：

```text
  b1        通過   427 秒  B1 轉接層自檢：共 53 項：通過 53、失敗 0
  selftest  通過   940 秒  模擬自我測試與基準：描述表模式 這次：通過 1582、失敗 0；基準：通過 1582、失敗 0；補齊模式（讀 kuda/cubin）這次：通過 1551、失敗 0；基準：通過 1551、失敗 0；核心檔缺少、已補上的核心：q6k_gemvw q6k_roww vadd；沒有 C 對應版本、沒有檢查到的核心：atomic_hist attention_decode_gqa2w attention_decode_gqa3_hd64 fence_probe gemv_f32_gelu rms_rope_qk rms_rope_qkv tf32rate_gemm；比對邏輯 自我測試：通過 47、失敗 0
  simimg    通過    39 秒  主機模擬接合層：sim_image: 2192 passed, 0 failed
  api       通過    97 秒  API 鎖：結果：通過（只有新增，沒有破壞）；鎖定邏輯 自我測試：通過 95、失敗 0
  x         通過   491 秒  實驗層測試：結果：全部通過（12 項，檢查通過 6492、失敗 0）
  abi       通過     3 秒  實驗核心 ABI：abi_check：全部通過（8 個核心檔，clang sm_90）
```

（上面是加實驗核心之前的樹；現在 abi 那一列是 `abi_check：全部通過（12 個核心檔，clang sm_90）`，另外多一列
`rust  通過  594 秒  Rust 工作區：rust: 46 passed, 0 failed, 0 skipped`；`CUDA_INC` 指向真的 `cuda.h` 時多比對一項，是 47。）

秒數是主機很忙時量的（2 節開頭）。selftest 那一列的兩份名單：`核心檔缺少、已補上的核心` 是上游提交的 `kuda/cubin/ops.cubin`
沒有、補齊模式用 C 對應版本補上的核心；`沒有 C 對應版本、沒有檢查到的核心` 是核心檔裡有、模擬器跑不了、補齊模式從模組拿掉的
核心（4.3）。後者在模擬器上**沒有被檢查到**；兩份基準都是 `失敗 0`，沒有已知的失敗。

`--cc clang`（同樣分開跑四次 `--only`，每次結束碼 0）各列的狀態與說明欄和上面完全相同，秒數是 b1 506、selftest 713、
simimg 55、api 109、abi 4、x 519。

上面 x 那一列是加實驗核心與 `engine_ab` 之前（12 列）的。現在的樹（完整的一次 `check_host.sh`，gcc 與
`--cc clang` 各一次，結束碼 0，主機同時有別的工作在跑）是 `x  通過  411 秒  實驗層測試：結果：全部通過（28 項，檢查通過 8212、失敗 0）`
（clang 也是 8212，398 秒），b1 是 `共 61 項：通過 61、失敗 0`，`abi` 是 `abi_check：全部通過（18 個核心檔，clang sm_90）`。x 的 28 列（`x.log` 的總表，gcc 與 clang 相同）：
`build_sim` 1、`test_xkernels` 316、`test_ref` 151、`test_fold` 114、`test_dev` 5097、`test_ext` 249、`test_e2e` 311、
`llm_x_selftest` 59、`test_ceql` 85、`test_formula` 346、`test_hook` 166、`test_profile` 47、`test_sampler_exact` 2、
`test_x_attn_e2e` 12、`test_x_gemm_e2e` 21、`test_x_gemm_plan` 55、`test_x_mv_e2e` 17、`test_emu` 146、`test_emu_stable` 44、`test_x_argmax_emu` 160、`test_x_attn_emu` 411、
`test_x_gemm_tile_emu` 108、`test_x_gemm_emu` 32、`test_x_mv_bulk_emu` 61、`test_x_mv_emu` 98、`smoke` 50、`cuda_mock` 7、`engine_ab` 46
（以前的樹：加分塊 GEMM 之前的完整一次是 24 項、7786；只加分塊 GEMM 是 25 項、8066）。
之後加了 `llmx_dev` 的三個選用部分（`LLMX_DEV_KEEP`、`LLMX_DEV_STORE_Z`、`LLMX_DEV_FUSED_P1`）與兩個核心，完整閘門再跑一次
（gcc 與 `--cc clang`，兩次結束碼 0）：x 是 `29 項，檢查通過 13227、失敗 0`（gcc 446 秒、clang 591 秒，主機同時有別的工作在跑），abi 是
`abi_check：全部通過（20 個核心檔，clang sm_90）`；變的列是 `test_xkernels` 331、`test_dev` 10042，多一列 `test_x_ce_p1_emu` 55。`engine_ab`
（[llm/experimental/README.md](../experimental/README.md) 4.8）在 `tests/run.sh` 的第 2 步開始時於背景執行，總表前收回
（最近一次完整閘門它的一列是 422 秒（gcc）與 561 秒（clang），更早一次是 298 秒，和別的列重疊）；它單獨跑時約 187 秒（`sh llm/experimental/tests/engine_ab.sh <空目錄>`，同一台主機，
那時是 40 項；後來加的 6 項是每一種取樣設定換 seed 的檢查與取樣器呼叫的計數，多 7 次小模型的執行，每次不到 0.1 秒）。緊接著先後各跑一次
`--only x`：沒有 `engine_ab` 的樹 365 秒、有的樹 349 秒，所以它多花的時間在這台主機（4 個 CPU）上量不出來（各一次，
在負載的雜訊之內）；CPU 少或主機很忙時會變長。

沒有 `system/` 時（`EWOKOS_SYS` 指向不存在的目錄，用 `cc`，結束碼 0）：b1 是 `共 55 項：通過 55、失敗 0（其中有 4 行略過訊息，見記錄）`，
selftest 是 `略過`，x 是 `結果：通過（3 項略過）（12 項，檢查通過 5891、失敗 0）`（12 列的舊樹上量的；現在另外多一列 `engine_ab` 略過；合併之後的穩定版 CLI 需要 `system/` 的標頭
`<ewoksys/vfsc.h>`，所以 test_ext、test_e2e、smoke 略過，`cuda_mock` 裡要用 mksyn 的一小項也略過，是 5 項），最後一行是
`結果：通過（1 項略過；2 項部分略過：b1 x）`。那次量的時候還沒有 rust 這一項；現在 rust 的 [6]（真的引擎）沒有 `system/`
也會略過，所以有 cargo 的主機上最後一行應該是 `結果：通過（1 項略過；3 項部分略過：b1 x rust）`，沒有 cargo 時 rust
整項略過，是 `結果：通過（2 項略過；2 項部分略過：b1 x）`（從 `check_host.sh` 與 rust 測試腳本推出來的，沒有重新量）。

### 2.7 記錄放在哪裡

全部在輸出目錄（`CHECK_HOST_OUT`，預設 `llm/build/check_host`）底下：

| 路徑 | 內容 |
| --- | --- |
| `<輸出目錄>/<項目>.log` | 每一項的完整輸出，開頭一行是執行的指令 |
| `<輸出目錄>/table.txt` | 總表的原始資料（每列 `項目`、`狀態`、`秒`、`說明`，以直線符號分隔） |
| `<輸出目錄>/<項目>_work/` | 建置與執行目錄（`b1_work`、`selftest_work`、補齊模式那次的 `selftest_fill_work`、`simimg_work`、`x_work`、`abi_work`）。b1、selftest、simimg 通過時整個刪掉，失敗時留著供查看；x 的測試腳本全部通過時清掉自己的檔，有失敗時留著；abi 的 PTX 暫存檔一律刪掉（要保留就設 `ABI_KEEP=1`） |

各項只寫進輸出目錄（另外只用 `mktemp` 建的暫存目錄），所以同一份檢出可以用不同的 `CHECK_HOST_OUT`
同時跑兩次，例如 gcc 與 clang 一起跑：

```sh
CHECK_HOST_OUT=llm/build/check_gcc sh llm/scripts/check_host.sh &
CHECK_HOST_OUT=llm/build/check_clang sh llm/scripts/check_host.sh --cc clang
```

### 2.8 某一項紅了怎麼辦

失敗的項目在畫面上會多印幾行摘要，並指向它的記錄。先看記錄，再照下表找方向：

| 項目 | 先看 | 常見的原因 |
| --- | --- | --- |
| `b1` | `b1.log` 裡標了「失敗」的小項 | [7] `kernels.manifest 沒有涵蓋全部核心檔`：上游加了核心檔，要分類（記錄的 [7] 寫了分組的意思與判斷方法；合併上游時見 6.5）。[2]：實驗層（含實驗模組與模組工具 `X_MOD_TOOLS`）用了轉接層沒有的 ku* 函式（DESIGN C6）；合併上游之後，也可能是上游的引擎開始用轉接層沒有的函式（6.4）。[2] 裡以「註：」開頭的行（例如樹上沒有實驗模組的工具 `llm/experimental/<模組>/bin/*.c` 時）只是說明，不算略過 |
| `selftest` | `selftest.log` 的「失敗」行與最後的處理說明（補齊模式那次的輸出接在描述表模式那次後面） | 新的失敗鍵、通過數變少、提早中止。先用 `--tree` 分清是上游還是 fork 造成的（4.4）。合併上游之後的建置失敗（結束碼 3，看 `selftest_work/build.log`）通常是 `targets.sh` 少了上游新加的原始檔（6.4） |
| `simimg` | `simimg.log` 的 `FAIL` 行 | 改了 `kuda/backends/sim_host/sim_image_host.c`，或上游換了核心檔、改了核心載入映像的方式（6.4） |
| `api` | `api.log` 裡「失敗」後面列出的項目 | 穩定標頭的項目被改動或移除（第 5 節） |
| `x` | `x.log` 的總表與 `FAIL` 行；有失敗時建置與執行目錄 `<輸出目錄>/x_work` 留著，每一列的記錄在 `x_work/logs/<列>.log` | 見下面的「x 的失敗列與略過列」與 [llm/experimental/README.md](../experimental/README.md) |
| `rust` | `rust.log` 裡標了「失敗」的行；失敗時建置與執行目錄 `rust_work` 留著 | 改了 formula 的 C 程式卻沒有同步 `rust/fnet`（差分比對不同）；B1 的 C 轉接層或上游引擎多用了 `ku*` 函式（公開符號不是那 24 個、或引擎缺符號）；結構或簽名和真的 `cuda.h` 不一致 |
| `abi` | `abi.log` | 實驗核心的參數寬度和描述表不一致、manifest 少一行、檔名不合規則；見 [kuda/experimental/README.md](../../kuda/experimental/README.md)。沒有支援 CUDA 的 `clang` 時這一項是「略過」（`略過：找不到 clang（clang），無法離線檢查 PTX 參數版面。`） |

**x 的失敗列與略過列。** 實驗模組（`llm/experimental/<模組>/`）照慣例被建置與測試，所以 x 的總表除了 2.6 列出的 24 列
（其中模組測試與模擬器測試的列照慣例跟著目錄增減），還可能出現下面這些列。略過列不算失敗，但 x 的結果變成 `結果：通過（N 項略過）`，閘門那一列算
「部分略過」，最後一行就不是 `結果：全部通過`。

| 列 | 狀態 | 什麼時候出現 | 怎麼處理 |
| --- | --- | --- | --- |
| `tool:<名稱>` | 失敗 | 模組工具 `llm/experimental/<模組>/bin/<名稱>.c` 編譯或連結失敗。說明欄指向記錄（編譯失敗時是 `x_work/sim/obj/tool_<名稱>.cc.log`）。同一次裡 `build_sim` 也失敗；`cuda_mock` 也失敗，因為 `CUDA_MOCK=1 build.sh cuda` 同樣會編譯工具；用到這個工具的模組測試（例如 `test_formula` 用 `fnetc`）也有失敗的小檢查 | 先修好工具，其他幾列跟著恢復。在一份副本裡故意讓 `fnetc.c` 編不過時，看到 `build_sim` 0/1、`test_formula` 319/2、`tool:fnetc`、`cuda_mock` 0/1，`結果：有 4 項失敗` |
| `mod:<名稱>` | 略過 | 模組有 `src/*.c` 或 `bin/*.c`，卻沒有 `tests/test_*.c`；說明是 `沒有測試：模組 llm/experimental/<名稱> 有 src/*.c，但沒有 tests/test_<名稱>.c（…）` | 補上測試程式，見 [llm/experimental/README.md](../experimental/README.md) 第 6 節 |
| `<測試>_skips` | 略過 | 模組測試印了以「略過 」開頭的行：這台主機缺少某個條件，那些小檢查沒有做（不算通過）。執行時在這一列下面印出前 10 行；超過 10 行時另印一行 `…另外 N 行沒有印出：見 <記錄>（…）` | 看印出的原因，在主機上補齊後重跑；補不齊時，提交前換一台有這些東西的主機跑閘門 |
| `test_dev_wrap` | 略過 | `test_dev` 沒有用 `--wrap` 建置（連結器不支援；閘門會清掉 `LLMX_NO_WRAP`） | 換支援 `--wrap` 的連結器 |
| `engine_ab` | 略過 | 找不到主倉庫的 `system/`（`llm` 與 `llm_server` 需要它；C7） | 用 `EWOKOS_SYS=<主倉庫>/system` 指定 |
| `engine_ab` | 失敗 | 穩定版與實驗版引擎（`LLM_ENGINE=ext`）的 A/B 有一項不同，或三個建置之一失敗。`x_work/logs/engine_ab.log` 列出每一項，失敗的那一項指向 `x_work/engine/` 底下的記錄（建置記錄 `build_*.log`、每次執行的輸出 `run/*.txt`、伺服器的 `run/srv_*.json` 與 `*.server.log`、編譯期檢查的 `mut/<名稱>.log`） | 實驗版和穩定版不同：先看是不是上游改了 `llm.c` 的取樣程式碼（`build_ext.log` 會說），再看 `llm_x5090.inc`、`llm_hook.inc`、`llm_ext.inc` 的改動；只有 `LLM_X5090=1` 那幾項不同時，看 `x_q4k_mv`／`x_q6k_mv`／`x_attn_split` 的改動與 `test_x_mv_e2e`、`test_x_attn_e2e` 那兩列。編譯期檢查「卻編譯成功」：取樣器的轉接被改壞了（`llm_ext_unit.c`） |

目前會出現 `test_formula_skips` 的情況（這台主機上用拿掉某些指令的 PATH 實際看到的）：

| 缺少的東西 | `略過` 行 | x 與閘門的結果 |
| --- | --- | --- |
| PATH 上沒有 `python3` | `略過 fnetpy（Python 橋接）：PATH 上找不到 python3` | `test_formula` 340；`結果：通過（1 項略過）（13 項，檢查通過 6486、失敗 0）`；閘門 `結果：通過（1 項部分略過：x）` |
| `python3` 不能執行，或比 3.8 舊 | `略過 fnetpy（Python 橋接）：python3 無法執行（結束碼 N，沒有印出版本）` 或 `…：python3 比 3.8 舊（X.Y）` | 這台主機沒有重現（訊息取自 `test_formula.c`）；只少了 Python 橋接的小檢查，應該和上一列相同 |
| `python3` 找不到 numpy | `略過 fnetpy：numpy 部分（eval_f32 分開乘加、bucket 分開乘加、npz、from-npz）：這個 Python 找不到 numpy` | `test_formula` 346（其餘部分照跑）；`tests/run.sh` 是 `結果：通過（1 項略過）`（13 項，6492） |
| 沒有 `python3`、C++ 編譯器與 `clang` | 第一列那一行，加上：`略過 產生的程式碼以 C++ 編譯：找不到 C++ 編譯器`、`略過 組語檢查（AArch64）：找不到 clang` | `test_formula` 278；x `結果：通過（1 項略過）（13 項，檢查通過 6424、失敗 0）`；abi 也略過；閘門 `結果：通過（1 項略過；1 項部分略過：x）` |

`clang` 在、卻不能產生 aarch64 或 arm64-apple-macos 組語時，略過行是 `組語檢查（AArch64）：clang 不能產生 aarch64 組語`
或 `組語檢查（Mach-O AArch64）：clang 不能產生 arm64-apple-macos 組語`。原始碼目錄 `llm/experimental/formula/py`
在測試前就有 `__pycache__` 或 `.pyc` 時，也會有一行略過（訊息寫出那個目錄）：刪掉那些檔再跑。
`python3` 要裝在 PATH 上；C++ 編譯器先從 `--cc` 推（`gcc`→`g++`、`clang`→`clang++`、`cc`→`c++`），推出來的不能用時再依序試
`c++`、`g++`、`clang++`。

不要用 `--skip` 讓閘門變綠再提交：`未執行` 會寫在最後一行，等於那一項沒有檢查。

---

## 3. targets.sh 與 build.sh：主機建置

### 3.1 targets.sh

`llm/scripts/host/targets.sh` 是主機建置唯一的原始檔與旗標清單。它只被 `.`（source）載入，不直接執行；
載入時不切目錄、不編譯、不寫檔，只設定變數與函式。使用它的有 `host/build.sh`、`host/selftest_sim.sh`、
B1 自檢、`kuda/backends/sim_host/tests/run.sh`，以及實驗層的 `llm/experimental/build.sh` 與
`llm/experimental/tests/run.sh`（`build_linux_5090.sh` 不直接載入它，而是轉呼叫 `host/build.sh`）。

```sh
PROJS=$(pwd); . llm/scripts/host/targets.sh
```

讀的變數（細節在檔案開頭的註解）：

| 變數 | 預設 | 意思 |
| --- | --- | --- |
| `PROJS` | 必填 | projects 目錄的絕對路徑；沒有或不對時載入失敗（return 1） |
| `EWOKOS_SYS` | projects 旁邊的 `system/` | 主倉庫的 `system/` |
| `CC` | `cc` | C 編譯器 |
| `HOST_OPT` | `-O2` | 最佳化旗標 |
| `CFLAGS_EXTRA` | 空 | 額外的編譯旗標，放在最後 |
| `EXTRA_SRCS` | 空 | 另外一起連結的原始檔（B1 自檢用來加入假驅動） |
| `CUDA_HOME` | `/usr/local/cuda` | CUDA Toolkit 目錄 |
| `CUDA_INC` | `$CUDA_HOME/include` | `cuda.h` 所在的目錄 |
| `CUDA_LINK` | 沒設定時 `-L$CUDA_HOME/lib64/stubs -L$CUDA_HOME/lib64 -lcuda` | 連結 libcuda 的參數；設成空字串表示不連結（假驅動建置） |
| `CUDA_MOCK` | 不設定 | `1` 表示真顯卡版改用 B1 測試的假驅動建置，只檢查編譯與連結 |
| `HOST_SIM_IMAGE` | `glue` | 模擬器連結哪個映像載入器：`glue` 是 `kuda/backends/sim_host/sim_image_host.c`（只有它有補齊模式）；`bsp` 是主倉庫 hardwares 子模組裡機器 BSP 的 `image.c`，沒有那個檔就載入失敗。其他值也載入失敗。沒有閘門建置 `bsp` |

它設定的路徑、旗標與原始檔清單（`SRC_ENGINE`、`SRC_KUDA_SIM`、`SRC_X_*` 等）和函式
（`host_have_sys`、`host_require_sys`、`host_select`、`host_obj_name`、`host_compile_objs`）的說明也在
檔案開頭。新的實驗模組（`llm/experimental/<模組>/`）靠目錄慣例自動進入 `SRC_X_MODS`、`X_MOD_TESTS` 與（有 `bin/*.c` 時）
`SRC_X_MOD_TOOLS`／`X_MOD_TOOL_NAMES`，
不必改這個檔。路徑不能含空白。

### 3.2 build.sh

```sh
sh llm/scripts/host/build.sh sim          # CPU 模擬版：llm/build/host_sim/{llm,llm_server}
sh llm/scripts/host/build.sh cuda         # 真顯卡版（路線 B1，連結官方 libcuda）
CUDA_MOCK=1 sh llm/scripts/host/build.sh cuda   # 沒有 CUDA Toolkit：用假驅動檢查編譯與連結
```

用法：`sh llm/scripts/host/build.sh <sim|cuda> [llm|llm_server|all]`；第二個參數只建其中一個執行檔，
預設兩個都建。輸出目錄 `OUT_DIR`，預設 `llm/build/host_<sim|cuda>`。其他環境變數同 3.1。需要 `system/`。

結束碼：0 完成；2 用法錯誤；找不到 `cuda.h`、缺少原始檔或 `system/` 時 1；編譯失敗時是編譯器的結束碼
（腳本用 `set -e`）。

`LLM_ENGINE`：`stable`（預設；不設或空字串也是）時一切照舊。`ext` 時 `llm` 與 `llm_server` 改編實驗版引擎
`llm/experimental/engine/llm_ext_unit.c`（取代 `llm.c`），加上 `INC_X`；`sim` 另外編進 `SRC_X_KERNELS_SIM`。
編譯前先比對 `llm.c` 的取樣程式碼與 `llm/experimental/sampler/tests/test_sampler_exact.c` 的逐字副本，不同時結束碼 1。
建置訊息多一行 `== 引擎：ext（…）==`，最後多幾行說明。其他值結束碼 2。`build_linux_5090.sh` 原樣傳下去，
也可以和 `KUDA_CUDA_IMPL=rust` 一起用。執行時的開關（`LLM_X5090=1` 等）見
[README_5090.md](../../kuda/backends/cuda_driver_b1/README_5090.md) 步驟 6 與 [llm/experimental/README.md](../experimental/README.md) 4.8。

`build_linux_5090.sh` 是給 RTX 5090 用的既有入口：它先檢查 `cuda.h`、轉接層原始檔與 `system/`，再以
`OUT_DIR` 預設 `llm/build/linux_5090` 轉呼叫 `build.sh cuda`。用法見
[README_5090.md](../../kuda/backends/cuda_driver_b1/README_5090.md)。真顯卡版在這裡只用假驅動建置過，
未在 RTX 5090 上驗證。

---

## 4. selftest_sim.sh：模擬自我測試與基準

### 4.1 它做什麼

建置模擬版 `llm`，在 `$OUT_DIR/run` 裡執行 `llm --selftest <核心檔>`，再和受版本控制的基準比對（預設
`llm/scripts/host/selftest_sim.baseline`，`--baseline` 可以換）。`llm --selftest` 是上游引擎內建的自我測試：每種模型
架構用一個合成的小 GGUF，比對 logits 與雙精度參考值等。

它有三種模式（細節在 4.3）：

| 模式 | 怎麼選 | 引擎載入什麼 | 閘門用的基準 |
| --- | --- | --- | --- |
| 描述表 `ops`（預設） | 不加選項 | `ops/sim_kernels.c` 的 C 描述表（`LLM_SIM_OPS=1`），不讀核心檔 | `selftest_sim.baseline` |
| 補齊 `fill` | `--image-fill` | `kuda/cubin` 的核心檔，缺的核心用 C 對應版本補上，沒有 C 對應版本的核心拿掉 | `selftest_sim.fill.baseline` |
| 嚴格 `strict` | `--image-strict` | 核心檔，不補也不拿 | 閘門不用 |

模擬器只跑得了有 C 對應版本的核心。合併上游 `f79e78c` 之後，上游提交的 `kuda/cubin/ops.cubin` 有 8 個核心沒有 C 對應版本
（例如 `rms_rope_qk`）；引擎讀核心檔就會選用它，模擬器發射時找不到，自我測試在 `qwen3 F32` 區段之後中止（嚴格模式就是這樣，
乾淨的上游樹也一樣）。所以預設改成描述表模式（上游自己的 `run_sim_selftest.sh` 也用 `LLM_SIM_OPS=1`），而補齊模式把那 8 個
核心拿掉、讓引擎走退路，這樣也能跑完。只有補齊模式讓引擎對著上游提交的核心檔查核心名稱與參數版面，所以閘門兩種都跑。

基準把穩定引擎在這台主機上的行為固定下來：實驗層或 fork 腳本的改動，都不能讓結果變差。上游的引擎在
模擬器上本來就有一些檢查失敗；這些「已知的失敗」記錄在基準裡，不算退步。

```sh
EWOKOS_SYS=<主倉庫>/system sh llm/scripts/host/selftest_sim.sh
```

```sh
EWOKOS_SYS=<主倉庫>/system sh llm/scripts/host/selftest_sim.sh --image-fill --baseline llm/scripts/host/selftest_sim.fill.baseline
```

fork 的樹（合併上游 `f79e78c` 之後，gcc）上，第一行的結果是 `這次：通過 1582、失敗 0；基準：通過 1582、失敗 0`、
`結果：通過（沒有退步）`；第二行是 `這次：通過 1551、失敗 0；基準：通過 1551、失敗 0`、`結果：通過（沒有退步）`，另有兩行「注意」
列出補上的核心（`q6k_gemvw q6k_roww vadd`）與拿掉的核心。兩種模式差 31 項：補齊模式裡 `qwen4exp expert pool` 區段是 140 項
（描述表模式 170 項）、`qwen4exp long top_k` 區段是 19 項（20 項），其餘區段相同。合併之前（`dd822b8`）預設是補齊模式，
結果是 `通過 569、失敗 25`（25 項是當時上游引擎在模擬器上本來就失敗的檢查）。

### 4.2 比對的模型：記錄什麼、什麼算失敗、什麼只是資訊

**失敗鍵**：`<區段標題> :: <檢查名稱>`，兩者裡的數字都換成 `#`。區段是輸出裡 `== ... ==` 的標題。

**基準記錄的東西**（檔案格式，`#` 開頭是註解）：

| 行 | 意思 |
| --- | --- |
| `passed <N>` | 通過項數：之後不得少於 N |
| `failed <M>` | 失敗項數：之後不得多於 M |
| `section <p> <f> <區段標題>` | 每個區段的通過數 p 與失敗數 f，依出現順序 |
| `fail <n> <鍵>` | 已知的失敗鍵與出現次數，依字典序 |
| `abort <原因>` | 最多一行：已接受的提早中止（4.5） |

檔案開頭的註解另外記錄產生時的核心檔、模式（`ops`、`fill` 或 `strict`）與補上的核心；補齊模式另外記錄拿掉的核心。
這兩份名單只是註解，比對時不看（上游新加一個沒有 C 對應版本的核心時，補齊模式會悄悄拿掉它，只有通過數可能改變）。
fork 的兩份基準（合併上游 `f79e78c` 之後）：

| 基準 | `passed` | `failed` | `section` | `fail` 鍵 | `abort` |
| --- | --- | --- | --- | --- | --- |
| `selftest_sim.baseline`（`ops`） | 1582 | 0 | 47 | 0 | 沒有 |
| `selftest_sim.fill.baseline`（`fill`） | 1551 | 0 | 47 | 0 | 沒有 |

合併之前的基準是 `passed 569`、`failed 25`、18 個 `section`、4 個 `fail` 鍵（都是 gemma4 的），沒有 `abort`；合併之後已知的失敗是 0 個。

**算失敗**（任何一條就失敗，結束碼 1）：

- 輸出裡沒有 `selftest: N passed, M failed` 摘要行；
- 通過數比基準少，或失敗數比基準多；
- 出現基準裡沒有的失敗鍵，或某個已知鍵的次數變多；
- 基準裡的區段不見了，或區段的通過數變少；
- 含 `[PASS]`／`[FAIL]` 的行數和摘要行對不起來；看起來是失敗、卻不是 `  [FAIL] <檢查名稱>` 格式的行；
- 輸出裡有 `load failed`，或 `llm` 被訊號中止。

**只是資訊**（印 `資訊`，不算失敗）：新的區段；基準裡失敗、這次通過的鍵；已知鍵的次數變少；通過數變多。
結果比基準好時，腳本提示可以用 `--update` 更新基準。

**比對抓不到的事**（刻意的限制，基準檔開頭也寫著）：

- 失敗鍵不含位置，只比次數。已知的失敗換到同一個鍵的另一個位置、次數不變時，不會被發現。
- 不記錄已知失敗的數值（例如 `max_diff`）。已知的失敗在數值上變得更糟，不會被發現。
- 有已接受的中止時，中止之後的區段沒有執行，也就沒有比對。
- 結果只代表這台主機的 CPU、編譯器與最佳化選項；和速度無關，也不代表顯卡上的結果。

前兩條的原因：有幾個已知的失敗只差在捨入誤差，會隨編譯器與主機換位置；記錄位置或數值會讓基準時好時壞。
通過的檢查由引擎自己的容許誤差判定。

### 4.3 選項、環境變數、結束碼

| 選項 | 意思 |
| --- | --- |
| （不帶選項） | 建置、執行、和基準比對 |
| `--update` | 用這次的結果改寫基準。只接受跑完的結果（有摘要行、沒有 `load failed`、沒有其他問題）；基準裡的 `abort` 記錄會被拿掉 |
| `--update --accept-abort` | 這次提早中止時，把它記錄成已接受的中止（4.5）。這次跑完了就拒絕（結束碼 1，基準不動）。`--accept-abort` 單獨用是用法錯誤 |
| `--keep-env` | 不清掉 `LLM_*` 環境變數；結果會註明。不能和 `--update` 合用（結束碼 2） |
| `--image <路徑>` | 核心檔：目錄（預設 `kuda/cubin`）、`ops.cubin` 或 `ops.fatbin`。描述表模式不讀它 |
| `--image-fill` | 補齊模式：讀核心檔，設 `KUDA_SIM_FILL_TWINS=1` 與 `KUDA_SIM_DROP_UNTWINNED=1`，清掉 `LLM_SIM_OPS` |
| `--image-strict` | 嚴格模式：讀核心檔，核心檔裡沒有的核心就是沒有；清掉繼承來的 `KUDA_SIM_FILL_TWINS`、`KUDA_SIM_DROP_UNTWINNED` 與 `LLM_SIM_OPS`。和 `--image-fill` 只能選一個（結束碼 2） |
| `--tree <目錄>` | 拿另一份 projects 檢出（例如同一個上游 commit 的乾淨樹）建置與執行，用這裡的主機腳本、接合層與基準比對。不能和 `--update` 或 `--log` 合用，也不能指向這份檢出本身（結束碼 2） |
| `--baseline <檔>` | 改用另一個基準檔 |
| `--log <檔>` | 測試用：不建置也不執行，拿這份輸出和基準比對 |
| `--selftest` | 用合成的輸出與基準測試比對邏輯本身（不建置、不執行 `llm`）。結果：`自我測試：通過 47、失敗 0` |
| `-h`、`--help` | 印出腳本開頭的說明 |

**描述表模式**（預設）：執行 `llm` 時設 `LLM_SIM_OPS=1`（在清掉 `LLM_*` 之後才設）。上游 `llm.c` 在模擬建置裡看到它時，
用 `kuModuleLoadData` 載入 `ops/sim_kernels.c` 的描述表模組，不讀核心檔；上游的自我測試另外有幾項「path active」檢查只在
它設定時才做。

**補齊模式**（`--image-fill`）：執行 `llm` 時設 `KUDA_SIM_FILL_TWINS=1` 與 `KUDA_SIM_DROP_UNTWINNED=1`。上游提交的
`kuda/cubin/ops.cubin`（sm_87）常常比 C 對應版本舊；模擬接合層在這個模式下，把核心檔缺少、但有 C 對應版本的核心補進模組的核心表
（上限 `KUDA_MAX_KERNELS`，合併 `f79e78c` 之後是 128；訊息裡的數字從上游 `internal.h` 讀出），並把核心檔裡有、沒有 C 對應版本的核心
從表裡拿掉（[kuda/backends/README.md](../../kuda/backends/README.md) 第 2 節）。拿掉的核心沒有被檢查到；腳本用一行「注意」列出它們。
`HOST_SIM_IMAGE=bsp` 時沒有補齊模式（腳本會提示，這次等於嚴格模式）。

基準記錄產生它的模式；這次的模式和基準不同時，印一行「注意」。補齊與嚴格模式即使加了 `--keep-env` 也清掉 `LLM_SIM_OPS`
（印一行「注意」），否則引擎會載入描述表，模式那一行卻寫著讀核心檔。

**`LLM_*` 環境變數**：引擎與命令列程式會讀一些 `LLM_*` 變數（例如 `LLM_PB`、`LLM_SPEC_*`），它們會改變
自我測試實際跑的內容。執行前，腳本從受測那份樹的 `llm/libs`、`llm/bin` 原始碼找出 `getenv("LLM_...")`，
清掉有設定的，並用一行「注意」列出。

| 環境變數 | 預設 | 意思 |
| --- | --- | --- |
| `CC` | `cc` | C 編譯器 |
| `HOST_OPT` | `-O2` | 最佳化旗標 |
| `CFLAGS_EXTRA` | 空 | 額外的編譯旗標 |
| `EWOKOS_SYS` | projects 旁邊的 `system/` | 主倉庫的 `system/` |
| `OUT_DIR` | `llm/build/selftest_sim` | 建置與執行目錄。自我測試在目前目錄寫暫存 GGUF，所以一律在 `$OUT_DIR/run` 裡執行 |
| `KUDA_SIM_FILL_TWINS`、`KUDA_SIM_DROP_UNTWINNED` | 由腳本設定 | 補齊模式設 `1`，其他模式清掉 |
| `LLM_*` | 清掉 | 見上面；`--keep-env` 保留。描述表模式另外設 `LLM_SIM_OPS=1`；補齊與嚴格模式一律清掉 `LLM_SIM_OPS` |

| 結束碼 | 意思 |
| --- | --- |
| 0 | 通過（沒有退步），或 `--update` 成功 |
| 1 | 退步；或拒絕用有問題的結果更新基準（基準不動） |
| 2 | 用法錯誤，或基準檔格式不對 |
| 3 | 建置失敗（記錄在 `$OUT_DIR/build.log`） |
| 4 | 缺少前置條件：`system/` 或核心檔不存在 |

### 4.4 出現新的失敗時：先分清楚來源

失敗時，記錄最後會印出處理步驟（`== 怎麼處理新的失敗項目／變少的通過數`、`== 怎麼處理提早中止的自我測試`）。
步驟是：

1. 在同一個上游 commit 的乾淨上游樹上跑同樣的檢查：

   ```sh
   git worktree add --detach <暫存目錄> <上游 commit>
   EWOKOS_SYS=<主倉庫>/system sh llm/scripts/host/selftest_sim.sh --tree <暫存目錄>
   git worktree remove <暫存目錄>
   ```

   乾淨的上游樹也出現同樣的失敗鍵（或在同一個區段之後、因同樣的原因中止）→ 來自上游在這台主機上的
   行為，不是 fork 的退步。
2. 只有 fork 的樹出現 → fork 的退步，先修好，不要更新基準。

### 4.5 已接受的中止

合併上游之後，自我測試可能跑不到摘要行（例如某個模型載入失敗）。查明原因在上游之後，可以把這次的中止
記成基準裡唯一的一行 `abort <原因>`：

- 原因的寫法：模型載入失敗時是 `load failed: <模型檔>; kernels not supplied: <補不上的核心>`；其他中止是
  最後一行 `llm: ...` 診斷（數字換成 `#`、路徑只留檔名）。中止的位置是基準裡最後一個區段。
- 之後每次執行，必須在同一個區段之後、因同樣的原因中止。中止前的區段照常比對失敗鍵、區段通過數，以及
  整理不出鍵的失敗行；摘要行的規則（通過數、失敗數、`[PASS]`／`[FAIL]` 行數的核對）不用，`load failed`
  也不再算失敗（它就是記錄下來的原因）。`llm` 被訊號中止仍然算失敗。通過時印出 `已接受的例外：<原因>`，
  閘門的最後一行也會註明（2.5）。
- 記錄會自己失效：這次跑完了、或中止的原因或位置不同，都算失敗，訊息是
  `已接受的例外不再相符（…）：…`，後面接下列兩種說明之一：
  - 跑完了：`基準要重新審查，再用 --update 重新記錄（sh …/selftest_sim.sh --update）`；
  - 還是中止，只是原因或位置不同：`基準要重新審查：先確認新的中止是上游造成的（例如用 --tree <乾淨的上游檢出> 比對），再用 --update --accept-abort 重新記錄（sh …/selftest_sim.sh --update --accept-abort）`。

  補齊或嚴格模式下，兩種說明的指令後面都會加上 ` --image-fill` 或 ` --image-strict`（用另一份基準時，自己再加 `--baseline <檔>`）。

### 4.6 負責任地更新基準

基準受版本控制，它是「什麼算退步」的定義。改寫它就是改寫閘門，所以每次都要有人審查。兩份基準各用自己的指令改寫：

```sh
EWOKOS_SYS=<主倉庫>/system sh llm/scripts/host/selftest_sim.sh --update
EWOKOS_SYS=<主倉庫>/system sh llm/scripts/host/selftest_sim.sh --image-fill --update --baseline llm/scripts/host/selftest_sim.fill.baseline
```

第二份的檔頭第一行也寫著 `selftest_sim.baseline -`：那是工具固定的寫法，不是用錯了檔。在合併上游 `f79e78c` 之後的樹的副本上，
兩行最後分別印 `已更新基準：<…>/selftest_sim.baseline（通過 1582、失敗 0、已知失敗鍵 0 個、區段 47 個）` 與
`已更新基準：<…>/selftest_sim.fill.baseline（通過 1551、失敗 0、已知失敗鍵 0 個、區段 47 個）`（結束碼 0），寫出的檔和提交的兩份逐位元組相同。

**用 `--update` 之前**（結果變好，或查明新的失敗來自上游）：

- 執行的人：先不帶選項跑一次，讀完「失敗」與「資訊」行。新的失敗鍵或變少的通過數，要先用 `--tree`
  確認來自上游（4.4）。不要在設了 `LLM_*` 變數的 shell 裡想辦法繞過（`--keep-env` 不能和 `--update` 合用）。
- 更新後讀 `git diff llm/scripts/host/selftest_sim.baseline`：`passed`／`failed`、每個 `section` 的數字、
  每個新增或拿掉的 `fail` 鍵都要說得出原因。
- 提交說明寫：為什麼改、`--tree` 比對的結果、上游 commit（如果和合併有關）。
- 審查提交的人：確認 diff 裡沒有說不出原因的新失敗鍵，也沒有不見的區段。

**用 `--update --accept-abort` 之前**（標準更高，因為中止之後的區段都不再檢查）：

- 在同一個上游 commit 的乾淨樹上用 `--tree` 跑一次：必須在同一個區段之後、因同樣的原因中止，失敗鍵也
  相同。只有 fork 的樹中止，就是 fork 的問題，不能記錄。
- 讀這次的 `原因：` 行、中止前的區段與新的失敗鍵。
- 更新後讀 diff：應該只有中止前的區段、新的 `abort` 行與檔頭註解的變化。
- 提交說明寫：上游 commit、中止的原因、`--tree` 比對的結果、新的失敗鍵。
- 上游修好之後，記錄會自己失效（4.5），這時重做這一節。

---

## 5. api_lock.sh：穩定 API 的鎖

### 5.1 它鎖什麼

「只新增」的機械定義：五個穩定標頭的公開項目只能增加，不能改動或移除。

| 標頭 | 鎖定檔 | 項目數（合併上游 `f79e78c` 之後） |
| --- | --- | --- |
| `kuda/include/kuda.h` | `llm/scripts/host/locks/kuda.h.lock` | 191 |
| `kuda/include/kuda_sim.h` | `llm/scripts/host/locks/kuda_sim.h.lock` | 14 |
| `llm/include/llm.h` | `llm/scripts/host/locks/llm.h.lock` | 94 |
| `llm/include/gguf.h` | `llm/scripts/host/locks/gguf.h.lock` | 98 |
| `llm/include/tok.h` | `llm/scripts/host/locks/tok.h.lock` | 20 |

每個鎖定項目是一行：

| 項目 | 內容 |
| --- | --- |
| `decl <宣告>` | 函式原型、typedef 等；參數名稱不計（改名不算破壞） |
| `define <名稱> <值>` | 有值的 `#define`；整數字面值一律換成十進位（`0x10` 和 `16` 相同）；沒有值的不鎖 |
| `enum <名稱> = <值>` | 列舉常數；沒寫值的照 C 規則推算 |
| `struct <型別> #<序號> <成員>` | 結構成員，帶序號：成員只能加在最後面 |
| `cond <條件> <項目>` | 在 `#if`／`#ifdef` 等條件裡的項目（include guard 與 `__cplusplus` 區塊不算條件） |

抽取規則的細節（註解、接行、條件編譯、include guard）在 DESIGN 1.7 與腳本開頭。

### 5.2 什麼算破壞

檢查通過的條件：鎖定檔的每一行都還在目前的標頭裡（多出來的不管），而且沒有巨集遮蓋。下列都算失敗
（結束碼 1）：

- 改了宣告的型別、改了 define 或列舉的值、刪掉項目、在結構中間插入或刪除成員；
- 把鎖定的項目移進新的條件編譯裡（算「被移除」）；
- `#undef` 鎖定的 define，或不先 `#undef` 就換值重新 `#define`（用同一個值重新定義沒有影響）；
- 巨集遮蓋：任何一個鎖定標頭裡的 `#define` 或 `#undef`，名稱和鎖定的宣告、typedef、列舉常數、結構的
  標籤或成員相同；在別的標頭用不同的內容 `#define` 鎖定的 define；在 guard 那一行以外 `#define` 某個
  鎖定標頭的 guard 名稱；
- 標頭存在卻沒有鎖定檔、鎖定檔裡一項都沒有、或標頭不見了但鎖定檔還在。

**只是資訊**：新增的項目不列出；`kuda/libs/kuda/include/kuda_sim.h` 和 `kuda/include/kuda_sim.h` 內容不同時
印一行「注意」，不算失敗（主機建置只看 `kuda/include` 那份；上游只改了其中一份時，回報上游）。

限制：鎖的是文字形式，不檢查語意；行為由第 4 節的基準把關。另外兩個已知的漏洞：鎖定的標頭新加一行 `#include`，被引入的檔（不是那五個鎖定的標頭之一）裡的 `#define` 遮蓋了鎖定的名稱或改了鎖定的值，檢查看不到，因為只讀那五個標頭的 `#define`／`#undef`；新加的 `#pragma`（例如 `#pragma pack(push,1)` 改了結構版面）也看不到，因為除了 guard 前面的 `#pragma once` 之外不讀 `#pragma`。兩種都還是通過（結束碼 0）；審查上游的標頭 diff 時要自己看新的 `#include` 與 `#pragma`。

### 5.3 選項與結束碼

| 選項 | 意思 |
| --- | --- |
| （不帶選項） | 檢查。通過時最後一行 `結果：通過（只有新增，沒有破壞）` |
| `--update` | 用目前的標頭改寫全部鎖定檔，這也是建立鎖定檔唯一的方法 |
| `--root <目錄>` | 到這個目錄底下找標頭（結構同 projects），例如拿上游較新的標頭來檢查；預設是這份檢出。和 `--update` 一起用時，用那裡的標頭寫鎖定檔 |
| `--locks <目錄>` | 鎖定檔所在的目錄，預設 `llm/scripts/host/locks` |
| `--print <標頭檔>` | 只印出這個標頭抽取出來的項目（除錯用） |
| `--selftest` | 在暫存目錄寫自己的小標頭與鎖定檔，跑應該失敗與應該通過的改法（不讀目前的標頭）。結果：`自我測試：通過 95、失敗 0` |
| `-h`、`--help` | 印出腳本開頭的說明 |

結束碼：0 通過；1 有項目被改動或移除，或自我測試失敗；2 用法錯誤。

每個標頭的結果一行，例如 `  通過  kuda/include/kuda.h（鎖定 191 項，目前 191 項）`。失敗時列出不見的
鎖定項目，最後一行 `結果：失敗（穩定 API 被改動；刻意的改動請用 --update 更新鎖定檔並說明原因）`。

### 5.4 負責任地更新鎖定檔

fork 的規則是只新增（DESIGN C1、G2）：fork 自己的改動不應該需要 `--update`。會用到它的只有兩種情況：

- **合併上游之後，上游新增了穩定項目**：檢查照樣通過，`--update` 只是把新項目也鎖起來（6.5 的步驟 2）。
- **上游刻意改了 API**：檢查會失敗。先確認改動真的來自上游（例如 `--root <乾淨的上游檢出>`），而 fork 的
  程式（實驗層、轉接層）跟著改好了，再 `--update`。

審查：

- 執行的人：讀 `git diff llm/scripts/host/locks/`。只有 `+` 行是新增；每一行 `-` 都是一個被改動或移除的
  穩定項目，要說得出是哪個上游 commit 改的。
- 提交說明寫：為什麼更新、上游 commit、diff 裡每一行 `-` 的原因。
- 審查提交的人：fork 自己的改動帶著鎖定檔的 `-` 行，就是違反只新增的原則，退回。
- 鎖定檔開頭寫著「請不要手動修改」：一律用 `--update` 產生。

---

## 6. 合併上游之後

fork 會定期合併上游。這一節是合併之後讓閘門重新變綠的步驟。每一步後面的「這次」是合併上游 projects `f79e78c`
（fork 合併前是 `dd822b8`，合併基底 `dcdca25`，合併 commit `41e526a`）實際遇到的事，當成下一次的範例；上游再前進之後，
檔名與數字會不同，但順序一樣。

### 6.1 開始之前

- 先把 fork 這邊要提交的改動提交好，閘門在 fork 的樹上是 `結果：全部通過`。
- 舊版 `llm/experimental/tests/run.sh` 留下的工作目錄（沒有 `.x_tests_run` 標記檔）會被拒絕（結束碼 2）。
  手動刪掉一次，或用新的 `CHECK_HOST_OUT`。
- 先看一眼上游改了什麼，之後才知道每一項紅的原因該去哪裡找：

  ```sh
  git fetch upstream
  git log --oneline HEAD..upstream/main -- kuda llm
  git diff HEAD...upstream/main --stat -- kuda llm
  ```

  這次是 126 個碰到 `kuda/`、`llm/` 的上游 commit，`kuda/`、`llm/` 底下有 122 個檔變了（約 3 萬行新增），其中 `kuda/libs/kuda/ops/`
  新加了 28 個 `.cu` 與 2 個標頭。

### 6.2 合併的順序

兩個倉庫：主倉庫（ewokos，含 `system/`）與它的子模組 projects（這個倉庫）。上游分別是
`https://github.com/MisaZhu/ewokos.git`（分支 `master`）與 `https://github.com/MisaZhu/ewokos.projects.git`
（分支 `main`）。

順序：先開始主倉庫的合併（為了拿到合併後的 `system/`），再在 projects 裡合併、修、檢查、提交，最後回到
主倉庫，把子模組指標指向合併後的 projects commit，完成主倉庫的合併。

1. 主倉庫，開始合併：

   ```sh
   git remote add upstream https://github.com/MisaZhu/ewokos.git    # 第一次才需要
   git fetch upstream
   git merge upstream/master
   ```

   唯一的衝突是子模組指標 `projects`（`git status` 顯示 `UU projects`）。`.gitmodules` 會自動合併：上游
   新加的子模組照收，fork 的 projects 網址不變。先不要解決這個衝突；`system/` 已經是合併後的內容。
   這次也是這樣（上游主倉庫 `c6101e9`；之後上游又多了一個只改 `system/xwin` 的 commit `5123d62`，不影響 projects 與閘門）。

2. projects（在主倉庫的 `projects/` 目錄裡）：

   ```sh
   git remote add upstream https://github.com/MisaZhu/ewokos.projects.git    # 第一次才需要
   git fetch upstream
   git merge upstream/main
   ```

   fork 只改 fork 自己的檔（DESIGN C1），所以衝突只可能出在 `llm/libs/engine/src/llm.c`（DESIGN 1.1 的拆分）。
   解法：取上游的版本，再把拆分放回去：檔頭那段 `LLM_HOST_UNIFIED_PTR`／`LLM_REAL_CUDA` 的定義要在第一次使用之前，
   每個「只在主機上、而且直接讀寫裝置指標」的 `#ifdef LLM_HOST`／`#ifndef LLM_HOST` 改成 `LLM_HOST_UNIFIED_PTR`，
   其他一律照上游。**這次**有一處衝突，就在 `llm.c`；以前照上游原文移植的兩個修正（`weights_bind()` 的 `ALLOC`、`generate_ids()` 的
   `E.tok &&`）上游已經有了，所以 fork 只剩拆分。上游新加或改寫的 `#ifdef LLM_HOST`／`#ifndef LLM_HOST` 有模擬器標頭
   `kuda_sim.h` 的引入、`kuda_setup()` 裡 `LLM_SIM_OPS` 的分支、改寫過的 `g4_ple_prepare()` 的兩處與 `kv_alloc()` 裡它的暫存緩衝區，
   都改成 `LLM_HOST_UNIFIED_PTR`（合併之前已有的 `k_scale` 與 gemma4 的核心檢查照舊）；B1 自檢 [5] 檢查其中幾處。

3. 在 projects 跑閘門（6.3），逐項查明並修好（6.4），做產生的檔（6.5），再跑閘門並更新文件（6.6），然後提交。

4. 回到主倉庫，把指標指向剛才的 projects commit，完成合併：

   ```sh
   git add projects
   git commit
   ```

`system/` 不在預設位置時，閘門要加 `EWOKOS_SYS=<合併後的主倉庫>/system`。這次是在獨立的檢出裡做的（主倉庫的合併停在
衝突狀態、projects 另外合併）；在子模組目錄裡直接操作的流程沒有實際跑過。

### 6.3 合併後第一次跑閘門

```sh
EWOKOS_SYS=<主倉庫>/system sh llm/scripts/check_host.sh
EWOKOS_SYS=<主倉庫>/system sh llm/scripts/check_host.sh --cc clang
```

先別急著修：記下每一項紅的地方，再一項一項找原因。**這次**看到的（`cc`，分開跑的四次 `--only`；b1、selftest、simimg、x 失敗）：

```text
  b1        失敗    42 秒  B1 轉接層自檢：結束碼 1；共 43 項：通過 39、失敗 4；記錄：<輸出目錄>/b1.log
  selftest  失敗    22 秒  模擬自我測試與基準：自我測試 結束碼 3（），比對邏輯 結束碼 0；記錄：<輸出目錄>/selftest.log
  simimg    失敗     6 秒  主機模擬接合層：結束碼 1；sim_image: 533 passed, 1 failed；記錄：<輸出目錄>/simimg.log
  api       通過    15 秒  API 鎖：結果：通過（只有新增，沒有破壞）；鎖定邏輯 自我測試：通過 95、失敗 0
  x         失敗    28 秒  實驗層測試：結束碼 1；結果：有 12 項失敗（…）；記錄：<輸出目錄>/x.log（…）
  abi       通過     1 秒  實驗核心 ABI：abi_check：全部通過（8 個核心檔，clang sm_90）
```

b1 的四個失敗是 [2] `符號檢查不通過（轉接層 21 個、kuda.h 宣告 60 個、使用端用到 24 個）`、[6] `build_linux_5090.sh 建置失敗`、
[7] `kernels.manifest 沒有涵蓋全部核心檔。未分類的檔：…`（28 個）與 [8] `沒有 [6] 連結出的 …/llm，無法做煙霧測試`。selftest 的結束碼 3
是建置失敗，simimg 的 1 個失敗是 `建置 test_real`，x 的 12 項失敗是 `build_sim` 與 `cuda_mock` 建置失敗、其他 10 列因此沒有執行。

### 6.4 逐項查明原因，修 fork 的檔

原則：上游的檔不改；先分清楚是上游改了什麼、fork 的哪個檔要跟著改；不要拿基準或鎖定檔讓它變綠。
建置失敗先修（它會擋住後面所有的檢查），再看數字。這次的原因與修法，依出現的順序：

| 看到的 | 原因（上游改了什麼） | fork 怎麼改 |
| --- | --- | --- |
| selftest、x、b1 [6] 連結失敗：`undefined reference to 'ggml_iq2xxs_grid'` 等 | 上游加了 `llm/libs/gguf/src/iquant.c`（i-quant 的碼本），`llm.c` 用到 | `targets.sh` 的 `SRC_GGUF` 改成 `llm/libs/gguf/src/*.c`（和上游的 Makefile 同一個 glob）；`build_linux_5090.sh` 的前置檢查加上 `iquant.c` |
| simimg、selftest 連結失敗：`fence.cu: undefined reference to '__threadfence'`、`__syncthreads`（clang 是編譯失敗） | 上游加了板上用的探針 `ops/fence.cu`，它呼叫 C 對應版本的墊片沒有的函式；上游自己的 `build_host_llm.sh` 在 Linux 上也因此連結失敗 | `targets.sh` 新增手動清單 `HOST_KUDA_OPS_DEVICE_ONLY="fence.cu"`，`SRC_KUDA_SIM` 不收它（`sim_kernels.c` 沒有它的 C 對應版本，模擬器不會發射它） |
| b1 [2]：使用端用到 24 個、轉接層只有 21 個 | 合併後的 `llm.c` 用了 `kuCtxSynchronize`、`kuFuncGetAttribute`、`kuOccupancyMaxActiveBlocksPerMultiprocessor` | 轉接層 `kuda_cuda.c`、`cuda_bridge.c/.h` 實作這三個（[README_5090.md](../../kuda/backends/cuda_driver_b1/README_5090.md) 的「幾個關鍵設計」）；假驅動加上暫存器數與 occupancy 模型；單元測試與 [4] 的反向驗證跟著加 |
| b1 [7]：28 個未分類的檔 | 上游新加的核心檔 | 分類（6.5 步驟 1） |
| simimg 載入 `ops.fatbin`、`ops.kfatbin` 失敗（`NO_BINARY_FOR_GPU`） | 上游的 `module.c` 現在自己拆開 fatbin／kfatbin 容器，依裝置的運算能力挑一份；弱定義的裝置模型回報 0.0 | 模擬接合層 `sim_image_host.c` 提供 sm_87 的裝置模型 `kuda_sim_device_attr`；`test_sim_image.c` 加測兩個容器 |
| selftest 連結之後：讀 `kuda/cubin` 的自我測試在 `qwen3 F32` 之後中止，`kuLaunchKernel(...) -> named item not found` | 上游提交的 `ops.cubin` 有 8 個沒有 C 對應版本的核心（例如 `rms_rope_qk`），引擎選用它，模擬器跑不了。乾淨的上游樹用 `--tree --image-fill` 也一樣中止 | `selftest_sim.sh` 預設改成描述表模式（`LLM_SIM_OPS=1`，上游自己的開關）；補齊模式另外設 `KUDA_SIM_DROP_UNTWINNED=1`，接合層把那 8 個核心拿掉；閘門兩種都跑（4.1） |
| x：`test_ext`、`test_e2e` 同樣停在 `rms_rope_qk` | 同上 | `llm/experimental/tests/run.sh` 一律設 `LLM_SIM_OPS=1` |
| x：`test_fold` 失敗 33 項 | 上游 `gguf_open()` 的 `file_size` 改成「資料區的結尾」（最後一個張量的結尾），不再是檔案大小 | `llmx_fold.c` 的檔案大小改用 `stat()` |
| （閘門沒有紅，是讀上游腳本看到的）上游新的逐位元比對檢查要求乘與加各自捨入 | 上游的 `build_host_llm.sh` 用 `-ffp-contract=off`；預設會把 `a*b+c` 合併成 FMA 的編譯器（例如 arm64 的 `-O2`）會讓那些檢查失敗。這台 x86-64 主機沒有 arm64 可以試 | `targets.sh` 的 `HOST_CFLAGS` 加上 `-ffp-contract=off` |

閘門抓不到、要讀上游的 diff 才找得到的三件事（這次都補了檢查）：

- **上游 `CHECK()` 把 719 當成提醒繼續跑**（Orin 的變通）。官方驅動的 719 是 context 已失效。轉接層把 719 改成 `KUDA_ERROR_UNKNOWN`；
  B1 自檢 [3]、[4] (f)、[8] 有對應的檢查。
- **`rms_add` 的最後退路在 `y == r` 時蓋掉殘差**，gemma4 會算錯卻照樣載入。`rms_add.cu` 改列 `required`，[7] 檢查它編不過時建置失敗。
- **`ops_all.cu` 有了條件編譯**（`#ifdef KUDACC_PORTABLE`、`#ifndef KUDACC_AMDGPU`）。`build_cubins_sm120.sh` 的彙總檔原本只抄
  `#include` 行，會把上游 nvcc 建置不含的 `q4_0_gemv.cu` 編進 sm_120 的 `ops.cubin`；現在連條件編譯一起抄，[7] 核對。

讀 diff 時值得看的地方：`kuda.h` 新的函式與 `llm.c` 開始呼叫的 `ku*`（轉接層要不要跟）；`llm.c` 的 `CHECK(...)`、錯誤處理與
`kuda_setup()` 的核心表（manifest 的分組）；`ops_all.cu` 的前置處理行；上游自己的主機建置腳本換了哪些旗標與原始檔；
`gguf.h` 等穩定標頭欄位的意思（`file_size` 那種名字不變、意思變了的改動，API 鎖抓不到）。

### 6.5 產生的檔

這些檔只用工具改寫；每一個的 diff 都要讀過，提交說明寫原因。

**步驟 1：分類新的核心檔（b1 [7]）。** 每個未分類的檔在 `kuda/scripts/kernels.manifest` 加一行 `<分組> <檔名.cu> [相依檔...]`，
再把同樣的行（不含註解，順序相同）加進 `kuda/scripts/build_cubins_sm120.sh` 的 `FALLBACK_MANIFEST`；[7] 逐行比對兩者。
判斷方法：讀上游 `llm.c` 的 `kuda_setup()`，看核心怎麼取用。

- 用 `CHECK(kuModuleGetFunction(...))` 取用 → `required`。
- 在選用表裡、缺了有退路 → `optional`；缺了某個架構拒絕載入的，也是 `optional`，在註解寫出架構。例外：退路會算錯的 → `required`
  （這次的 `rms_add.cu`）。
- `ops_all.cu` 有、`llm` 不找 → `other`；`ops/gpu/` 底下 → `gpu`。
- 單獨編不過、要先引入別的檔的，把那些檔寫成相依檔。

這次的 28 個檔：`required` 1 個（`rms_add.cu`）、`optional` 25 個、`other` 2 個（`fence.cu`、`atomic_hist.cu`）；每個檔的理由寫在
`kernels.manifest` 的註解裡，摘要在 [README_5090.md](../../kuda/backends/cuda_driver_b1/README_5090.md) 的「合併上游 main 之後」。
做完之後 manifest 是 56 行（14 個 `required`、32 個 `optional`、7 個 `other`、3 個 `gpu`），`sh llm/scripts/check_host.sh --only b1`
是 `共 53 項：通過 53、失敗 0`（[7] 裡 `FALLBACK_MANIFEST … 一致（56 行）`）。

**步驟 2：更新 API 鎖。**

```sh
sh llm/scripts/host/api_lock.sh --update
git diff llm/scripts/host/locks/
```

它改寫全部五個鎖定檔（這次是 191、14、94、98、20 項），更新前後檢查都通過；這一步讓鎖保持最新。diff 裡出現 `-` 行時，照 5.4 處理。**這次**只有 `+` 行，共 84 行：`gguf.h.lock` 12 行
（i-quant 的碼本 `ggml_iq*_grid`、`ggml_ksigns_iq2xs`、`ggml_kvalues_iq4nl`，`gguf_read_bytes`、`gguf_read_ns`、`gguf_read_account`，
`struct gguf_context` 的新欄位 `#010 void *str_arena`）、`kuda.h.lock` 42 行（graph 與 stream capture 的 API、它們的型別、列舉與
`KUDA_KERNEL_NODE_PARAMS` 的欄位）、`llm.h.lock` 30 行（`llm_draft_mtp` 等 MTP 函式、`llm_q4e_*`、`llm_launches` 等統計，
`struct llm_stats #009 int prompt_cached`）。`kuda_sim.h.lock`、`tok.h.lock` 沒有變。

**步驟 3：重新產生兩份基準。** 先確認差異的來源（4.4、4.6）：

```sh
git worktree add --detach <暫存目錄> upstream/main
EWOKOS_SYS=<主倉庫>/system sh llm/scripts/host/selftest_sim.sh --tree <暫存目錄>
EWOKOS_SYS=<主倉庫>/system sh llm/scripts/host/selftest_sim.sh --tree <暫存目錄> --image-fill --baseline llm/scripts/host/selftest_sim.fill.baseline
git worktree remove <暫存目錄>
```

再用工具記錄（指令在 4.6）。**這次**：乾淨的上游樹 `f79e78c` 用這裡的腳本與接合層跑描述表模式，和 fork 的樹結果相同，
所以 fork 的 `llm.c` 拆分沒有改變模擬的結果；`--image-fill` 在加上拿掉模式之前，fork 的樹與乾淨的上游樹都在
`qwen3 F32` 之後、因 `named item not found` 中止，原因在上游。改了模式之後，乾淨的上游樹用上面兩行指令是 `通過 1582、失敗 0` 與
`通過 1551、失敗 0`（都是 `結果：通過（沒有退步）`），和 fork 的樹相同。兩份基準的變化：

- `selftest_sim.baseline`：模式從 `fill` 換成 `ops`。`passed 569` → `1582`、`failed 25` → `0`、區段 18 → 47 個（新的是上游新加的
  qwen35、qwen4exp、MTP、提示重用等區段），四個 gemma4 的失敗鍵沒了（`gemma4 F32` 23/13 → 36/0、`gemma4 quantized` 24/12 → 36/0）；
  其他舊區段都還在，通過數沒有變少。沒有 `abort`。
- `selftest_sim.fill.baseline`（新檔）：`passed 1551`、`failed 0`、47 個區段，檔頭記錄補上的 `q6k_gemvw q6k_roww vadd` 與拿掉的 8 個核心。
  補齊模式的 gemma4 也是 0 個失敗，所以舊的 gemma4 失敗消失不只是因為換了模式，而是上游的引擎或核心改了（沒有追到是哪個 commit）。

做完三個步驟，產生的檔改了：`kuda/scripts/kernels.manifest`、`kuda/scripts/build_cubins_sm120.sh`（`FALLBACK_MANIFEST`）、
`llm/scripts/host/locks/{gguf,kuda,llm}.h.lock`、`llm/scripts/host/selftest_sim.baseline`，新增 `llm/scripts/host/selftest_sim.fill.baseline`。

### 6.6 再跑閘門，更新文件

```sh
EWOKOS_SYS=<主倉庫>/system sh llm/scripts/check_host.sh
EWOKOS_SYS=<主倉庫>/system sh llm/scripts/check_host.sh --cc clang
```

兩次都要是 `結果：全部通過`。**這次** gcc 與 clang 的各列是 2.6 的樣子。也在沒有 `system/` 的情況跑一次，確認略過的項目和預期相同
（2.6 最後一段）。

然後把文件裡的數字換成量到的：轉接層的函式個數（projects 根目錄給接手的人看的說明檔、DESIGN C6 與 2.4、[llm/experimental/README.md](../experimental/README.md)、
[kuda/backends/README.md](../../kuda/backends/README.md)、[README_5090.md](../../kuda/backends/cuda_driver_b1/README_5090.md)、
[kuda/experimental/README.md](../../kuda/experimental/README.md)，主倉庫 wiki 的 `docs/wiki/kuda-host-experimental*.md`）、b1 的項數、
基準的數字、simimg 的數字、必備核心的個數、這一節的範例。引用的指令都要在新的副本上重跑一次，比對輸出。

### 6.7 上游那一側的已知行為

這些都在上游的檔裡（`kuda/libs`、`kuda/cubin`、`llm/libs`、`llm/bin`、`llm/scripts` 的上游腳本），fork 依 DESIGN C1 不修改；應該回報上游。
fork 這邊的處理寫在括號裡。

- `llm.c` 的 `CHECK()` 把 `KUDA_ERROR_LAUNCH_FAILED`（719）當成提醒繼續跑。（轉接層改碼。）
- `k_rms_add` 的最後退路在 `y == r` 時蓋掉殘差，gemma4 的層尾正是這樣呼叫。（`rms_add.cu` 列為 `required`。）
- 提交的 `kuda/cubin/ops.cubin` 有 8 個核心在 `sim_kernels.c` 沒有 C 對應版本：`atomic_hist attention_decode_gqa2w
  attention_decode_gqa3_hd64 fence_probe gemv_f32_gelu rms_rope_qk rms_rope_qkv tf32rate_gemm`；其中 5 個是 `llm` 會用的。讀這份核心檔的
  模擬自我測試會中止。（描述表模式；補齊模式拿掉它們。這 5 個在主機上都沒有被檢查到。）
- `attention_decode_gqa3_hd64` 在指標沒有對齊時直接返回、不寫 `out[]`（讀程式碼看到的，沒有重現）。
- 只在除錯變數（例如 `LLM_DBG`）下執行的幾個 `ku*` 呼叫沒有檢查回傳值。
- `llm/scripts/build_host_llm.sh` 在 Linux 上連結不起來（gcc：`fence.cu` 的 `__threadfence`、`__syncthreads`；clang：編譯失敗），
  用主倉庫 hardwares 子模組的機器 BSP 試過。（`targets.sh` 的 `HOST_KUDA_OPS_DEVICE_ONLY`。）
- 合併之前寫在這裡的兩件事：(a) 核心表已滿（`KUDA_MAX_KERNELS` 64）讓 qwen35 在模擬器上載入失敗——上游把上限提高到 128，
  已經不會發生；(b) `llm: qwen35 verify step of N tokens > 4` 會結束行程——那行程式碼還在，但這次合併後的模擬自我測試與 B1 自檢 [8]
  都沒有碰到它，[8] 的允許清單照舊保留。

**之後上游改了這些時**：上游加了 C 對應版本，補齊模式的「拿掉」名單會變短、通過數可能變多（`資訊` 行），照 4.6 用 `--update` 記錄；
上游修好 719 的處理，轉接層的改碼可以留著（對其他碼沒有影響），但要重新讀一次 `CHECK()`。

---

## 7. sass_audit_sm120.sh 與 get_nvcc.sh：不需要顯卡的 sm_120 機器碼稽核

有些問題只要編譯器就能回答，不需要顯卡：sm_120 有沒有原生的 u4.s4 矩陣指令、核心用了幾個暫存器、有沒有
溢出、熱迴圈每一輪有幾個載入、TMA（`cp.async.bulk`）與 PDL（`griddepcontrol`）組不組得過。
`host/sass_audit_sm120.sh` 把這些記錄成可以重現的文字檔，換一版工具鏈重跑一次就能比較。

```sh
sh llm/scripts/host/sass_audit_sm120.sh                     # 建置後稽核，輸出在 llm/build/sass_audit/
sh llm/scripts/host/sass_audit_sm120.sh --cubin <ops.cubin> [--xcubin <ops_x.cubin>]   # 稽核現成的映像
sh llm/scripts/host/tests/test_sass_audit.sh                # 稽核腳本自己的測試（不需要 nvcc）
```

`host/pdl_sass_check.sh` 是同一類的小檢查，給 B1 轉接層的 `KUDA_B1_PDL=1`：把 `x_q4k_mv.cu`、`x_q6k_mv.cu` 各自編成 sm_120
（或用 `--cubin` 讀現成的 `ops_x.cubin`、`--parse` 讀 `cuobjdump -sass` 的輸出），確認每個核心在第一個 `ACQBULK`
（`griddepcontrol.wait`）沿控制流走：每一條沒有經過等待就走得到的路上，存取全域記憶體的只有從全域到共享的非同步複製
（`LDGSTS`、`UBLKCP.S.G`），沒有其他碰全域記憶體的指令（看名稱開頭：`LDG`、`STG`、泛用的 `LD`／`ST`、`ATOM`／`ATOMG`、
`RED`／`REDG`、`SU`、`UTMA`、其他的 `UBLK`（包括寫回全域的 `UBLKCP.G.S`）、`CCTL`），
沒有 `EXIT`／`RET`（有條件的也算：沒等待就結束的 grid 會讓下一個核心提早開始），也沒有間接分支或呼叫；
而且這些複製的個數（靜態的指令數）要等於 `PDL_COPIES` 的預期值（預設 `x_q4k_mv=10 x_q6k_mv=14`：序幕複製兩個項目的權重，
每個項目 ceil(wb／16／32) 輪）。機器碼分不出複製的來源是權重還是 x，所以是用個數擋：把 x 的複製（每個項目 2 個）移到等待之前，
個數就變成 12 或 16 而不通過；個數不變而把權重複製換成 x 的複製，這個檢查看不出來。
沒有 nvcc 或 cuobjdump 時印「略過」、結束碼 0；產物在 `llm/build/pdl_sass_check/`。不在閘門裡（閘門不需要 CUDA Toolkit）。
`--selftest` 用手寫的小段機器碼測這個檢查本身（27 個情況，不需要 nvcc）。
nvcc 13.5 的結果：兩個都通過，等待之前 `x_q4k_mv` 10 個、`x_q6k_mv` 14 個 `LDGSTS`，和預期相同（`sh llm/scripts/host/pdl_sass_check.sh`）。
在副本裡把 `xmv_prologue` 第一個 `xmv_copy_x` 移到等待之前再編，檢查回報 `x_q4k_mv` 12 個、不通過；
一個在等待之前做 `atomicAdd` 與 `cp.async.bulk.global.shared::cta` 的小核心（`REDG`、`UBLKCP.G.S`）也不通過。
上一版的檢查只比對完整的指令名稱、也不比個數，這兩個都回報通過。
上一版的兩個核心在 N＝0 時沒有等待就 `EXIT`，上一版的檢查只看分支、沒看 `EXIT`，所以沒抓到；現在的檢查對那份機器碼回報不通過。
改了 `x_mv_ring.h` 的序幕或轉接層的允許清單（`kuda_cuda.c` 的 `g_pdl_names`，和腳本的 `PDL_KERNELS` 要相同）之後要重跑。

- 建置交給 `kuda/scripts/build_cubins_sm120.sh`（`OUT_DIR`、`X_OUT_DIR` 指到輸出目錄底下），不動 `kuda/cubin/`。
- `audit.txt` 依序是：工具鏈版本與兩個映像的 cksum；`host/probe_sm120.cu` 的七個探測（每個單獨編譯）；
  摘要（原生或模擬 u4.s4 的核心、溢出、暫存器超過 64、靜態共享記憶體超過 48 KB）；名稱符合
  `AUDIT_LOOP_RE` 的核心的細節。`audit.tsv` 是每個核心一行的表。
- 「模擬」的意思：機器碼裡沒有 U4 的 IMMA，而是 CALL 一段內含 IMMA 的子程式（編譯器產生的軟體常式）。
- 迴圈的「LDG 結果」是只看暫存器名稱的啟發式：載入的結果在同一輪被讀、先交給子程式、留到下一輪，
  或沒用就被覆寫。「留到下一輪」是跨迭代預取的跡象，不是量測；實際的重疊程度待 RTX 5090 實測。
- 沒有 nvcc 或 cuobjdump 時印出「略過」，結束碼 0。結束碼 1 是建置或 cuobjdump 失敗，2 是用法錯誤。

沒有 CUDA Toolkit 時，`host/get_nvcc.sh <目錄>` 在那個目錄裡建一個獨立的 Python 環境，從 PyPI 安裝固定版本的
NVIDIA 編譯器套件（`--list` 列出版本），最後印出要自己執行的 `export PATH=…`。它會下載 NVIDIA 的軟體，依
NVIDIA 自己的授權條款使用；不需要顯卡；拒絕放進 projects 檢出裡的目錄（包括 `llm/build/`）；沒有任何腳本會
自動呼叫它。
