# kuda-cuda：Rust 版的 RTX 5090 驅動轉接層

`kuda/backends/cuda_driver_b1/`（`kuda_cuda.c` + `cuda_bridge.c`，以下稱「C 轉接層」）的替代品：
同樣把 llm 引擎用到的 `ku*` 函式轉給 NVIDIA 官方的 CUDA Driver API，在連結時取代 C 轉接層。
多出來的是一個可以在執行時選用的 **graph 模式**：把一串發射、裝置內複製、記憶體設定與小上傳先記下來，
到同步點才一次送出；同樣結構的序列第二次出現時建成 CUDA graph，之後只更新引數有變的節點，再用
**一次** `cuGraphLaunch` 送出整串。

**未在 RTX 5090 上驗證。** 這裡沒有顯卡。下面所有執行過的測試都是對「會執行的假驅動」（`tests/fake/fake_cuda.c`）
跑的。`src/sys.rs` 手寫的宣告（結構的記憶體配置、常數、屬性編號、函式簽名、帶版本的符號名稱）則和 NVIDIA 真的
`cuda.h`（CUDA 13.5，`CUDA_VERSION` 13050）比對過，完全一致：見 `tests/c/check_cuda_h.c`。真顯卡上的正確性、
速度、每秒 token 數一律「待 RTX 5090 實測」。

## 1. 公開的符號

正好是引擎用到的 24 個函式，名稱照 `kuda.h` 的對應（帶 `_v2` 的就是 `_v2`）：

```
kuInit kuDeviceGetCount kuDeviceGet kuDeviceGetName kuDeviceGetAttribute
kuCtxCreate_v2 kuCtxDestroy_v2 kuCtxSynchronize
kuStreamCreate kuStreamDestroy_v2 kuStreamSynchronize
kuModuleLoad kuModuleUnload kuModuleGetFunction
kuFuncGetAttribute kuOccupancyMaxActiveBlocksPerMultiprocessor
kuMemAlloc_v2 kuMemFree_v2 kuMemsetD32_v2 kuMemcpyHtoD_v2 kuMemcpyDtoH_v2 kuMemcpyDtoD_v2
kuLaunchKernel kuGetErrorString
```

和 C 轉接層的 24 個相同。行為規則也相同（見 `src/lib.rs` 開頭的說明）：

- **context 每條執行緒各一份**：每個需要 context 的呼叫先確認這條執行緒綁的是目前這一代的 context，
  不是才呼叫 `cuCtxSetCurrent`（llm_server 在主執行緒載入、在連線執行緒推論）。
- **719 不原樣交給引擎**：驅動回報 `CUDA_ERROR_LAUNCH_FAILED`（719，context 已失效）時改回 `KUDA_ERROR_UNKNOWN`，並在錯誤字串裡
  說出原本的 719。引擎的 `CHECK()` 把 719 當成提醒、會繼續跑（Orin 的權宜做法），在官方驅動上那樣只會拿舊資料繼續產生 token。
- **單一 stream 的順序**：所有工作都排在傳統的預設 stream，不論呼叫端給哪個 stream 把手。

## 2. 建置與連結

平常不必手動做這一節：`KUDA_CUDA_IMPL=rust sh llm/scripts/build_linux_5090.sh` 會核對 `cuda.h`、建置、打包並連結
（`build_lib.sh` 做建置與打包）。

需要 Rust 1.70 以上（`OnceLock`）；只用 std，不需要網路。實際只用 1.97 建置與測試過。

```sh
cd llm/experimental/rust
CARGO_TARGET_DIR=<輸出目錄>/target cargo build --release -p kuda-cuda
```

產出的 `libkuda_cuda.a` 含有整個 Rust 標準函式庫的全域符號，和另一個 Rust 靜態函式庫一起連結時會撞名。
`tests/run.sh` 的第 [2] 步把它打包成 `libkuda_cuda_rs.a`：`ld -r` 併成一個目的檔，再用
`objcopy --keep-global-symbols` 只留下 24 個 `ku*` 為全域符號。連結 llm 時用它取代 C 轉接層的兩個 .c 檔：

```sh
cc <引擎的目的檔> libkuda_cuda_rs.a -ldl -lm -lpthread -o llm
```

不需要 `-lcuda`：libcuda 在 `kuInit` 時用 `dlopen` 載入（預設 `libcuda.so.1`）。找不到時 `kuInit` 在 stderr
印一行說明並回傳 `CUDA_ERROR_NO_DEVICE`（100）。

`cargo check --target aarch64-unknown-linux-gnu -p kuda-cuda` 可以通過；程式碼沒有平台相關的部分。

## 3. 模式與環境變數

全部在 `kuInit` 第一次被呼叫時讀一次。

| 變數 | 預設 | 意思 |
| --- | --- | --- |
| `KUDA_RS_MODE` | `direct` | `direct`：和 C 轉接層一樣，每個 `ku*` 呼叫一次驅動；`graph`：記錄後批次送出 |
| `KUDA_RS_LIBCUDA` | `libcuda.so.1` | 要載入的驅動程式庫（測試時指向假驅動） |
| `KUDA_RS_STAGING` | graph 為 1，direct 為 0 | 小上傳改走鎖頁暫存環＋非同步複製 |
| `KUDA_RS_STAGING_BYTES` | 4194304 | 暫存環大小（分成兩半） |
| `KUDA_RS_STAGING_MAX` | 65536 | 走暫存環的單次上傳上限，超過就同步上傳（graph 模式先送出記錄的工作） |
| `KUDA_RS_GRAPH_MIN_SEEN` | 2 | 同一結構出現幾次才建 graph（1：第一次出現就建） |
| `KUDA_RS_GRAPH_MIN_OPS` | 2 | 比這短的序列直接發射（一次 `cuGraphLaunch` 取代不了更少的呼叫） |
| `KUDA_RS_GRAPH_UPDATE_MAX` | 50 | 要更新的節點超過這個百分比時，這一次改成直接發射 |
| `KUDA_RS_GRAPH_MAX_OPS` | 8192 | 記錄的序列超過這個長度就先送出 |
| `KUDA_RS_GRAPH_CACHE` | 16 | 記住幾種結構（最久沒用的先丟） |
| `KUDA_RS_PARAMS` | `auto` | 引數大小的來源：`auto`、`driver`、`cubin`、`none`（測試用） |
| `KUDA_RS_STATS` | 不設 | `1`：結束時把統計印到 stderr；其他值：寫到那個檔案 |
| `KUDA_RS_STATS_TIMING` | 1 | 統計開著時是否量驅動呼叫內的主機時間（設 0 關掉） |

### graph 模式的細節

- **同步點**（送出記錄的工作）：裝置讀回、`kuStreamSynchronize`、`kuCtxSynchronize`、`kuModuleUnload`、
  `kuMemFree`、`kuCtxDestroy`、放不進暫存環的上傳、暫存環換半邊、序列太長，以及不能延後的呼叫
  （帶 `extra` 的發射、某一維是 0、引數大小不明的函式、0 位元組的複製）。
- **結構**：函式、grid 與 block 形狀、共享記憶體、複製與設定的大小。第一次看到：直接發射並記住（`KUDA_RS_GRAPH_MIN_SEEN=1` 時第一次就建 graph）；
  第 `KUDA_RS_GRAPH_MIN_SEEN` 次：建 graph（每個操作一個節點，每個節點依賴前一個，順序和 stream 完全一樣）、
  instantiate、launch；之後：只對引數變了的節點呼叫 `cuGraphExec*NodeSetParams`，再一次 `cuGraphLaunch`。
- **更新太多時**：更新與發射哪個便宜，沒有在顯卡上量過，所以門檻可以設定，兩種結果都計數，另外記一個
  「這次有多少百分比的節點要更新」的直方圖（`graph update_pct_hist`，每 10% 一格）。在顯卡上用統計決定門檻。
  被拒絕的那一次不改 graph 裡的參數（graph 的狀態必須和裡面真的參數一致），所以引數在兩組值之間輪流、而且
  每次變的節點超過門檻時（例如雙緩衝），graph 一直停在建圖時那一組：同一組的那一半原樣重播，另一半一律直接發射。
  這種型態要把門檻設成 100（每次都更新節點），或接受一半直接發射；哪個比較快待 RTX 5090 實測。
- **引數大小**：`kuLaunchKernel` 不知道每個引數幾個位元組，記錄時必須複製引數，所以要從核心的中介資料找：
  驅動有 `cuFuncGetParamInfo`（CUDA 12.4 起）就問驅動；否則讀 `kuModuleLoad` 那個 cubin 的
  `.nv.info.<核心>` 段落裡的 `EIATTR_KPARAM_INFO`（樹上 sm_87 的檔與 nvcc 13.5.79 編的 sm_120 檔都讀得出來；
  新的編譯器在指標引數多填了「指到的位址空間」，不影響版面，解析時忽略）。兩邊都有但不一致、或兩邊都沒有：那個函式一律直接發射，
  **不猜**（統計 `functions_unknown_params`、`functions_param_conflict`、`launches_not_deferred`）。
- **上傳的順序**：小上傳複製進暫存環，記成序列裡的一個節點；大上傳先送出已記錄的工作再同步上傳。
  兩種情況都不會跑到「讀舊內容的已記錄發射」前面。
- **暫存環**：鎖頁記憶體分成兩半。離開一半時記一個 event，要重用另一半前等它上次離開時記的 event，
  所以還可能被讀的位置不會被覆寫；裝置讀回或同步之後兩半都空出來，每個 token 的上傳因此落在同樣的位址，
  不必更新複製節點。
- **晚到的錯誤**：記錄的操作在呼叫當下回傳成功。送出時每個記錄的操作都會發出，前面有一個被驅動拒絕也照樣
  發出後面的（發射設定的錯誤，例如每個 block 的執行緒太多，不是黏著性錯誤，stream 會繼續執行之後的工作，
  和 C 轉接層一樣）。送出時的第一個錯誤留給下一個**同步呼叫**回報：裝置讀回、`kuStreamSynchronize`、
  `kuCtxSynchronize`、`kuMemFree`、`kuModuleUnload`、`kuCtxDestroy`，也就是驅動回報非同步錯誤的地方。
  同步呼叫自己有錯時回傳自己的錯，留著的錯誤等下一個同步呼叫（依序，最多留 16 個）。不同步的呼叫一律回傳
  自己的結果，所以 `kuModuleGetFunction` 的 NOT_FOUND、`kuMemAlloc` 這類寫出結果的呼叫的成功都不會被蓋掉。
  因此記錄的操作自己的設定錯誤會晚到下一個同步呼叫才回報，而且只回報一次。沒有呼叫能回報的錯誤（超過 16 個，
  或銷毀 context 時還留著的）記在統計的 `errors_dropped`。graph 的節點更新或 `cuGraphLaunch` 被拒絕時，
  那一段改成直接發射，記錄的操作不會遺失。
- **快取失效**：`kuModuleUnload` 丟掉所有 graph；`kuMemFree` 丟掉含複製或設定節點的 graph。驅動對這些節點的
  exec 更新要求新的運算元和原本的來自同一個 context，而且原本運算元的映射改變時回傳 `CUDA_ERROR_INVALID_VALUE`；
  釋放記憶體會改變映射，所以在釋放時就丟掉是保守的做法（之後再出現時重建）。

## 4. 統計

`KUDA_RS_STATS=<檔案>` 時，程式結束寫出（每行開頭是英文鍵，方便腳本處理）：

| 行 | 內容 |
| --- | --- |
| `call <進入點> <次數> <ns>` | 每個驅動進入點的呼叫次數與呼叫內的主機時間 |
| `driver_calls_total <次數> <ns>` | 合計 |
| `flush <同步點> <送出次數> <送出的操作數> <沒有東西可送的次數> <ns>` | 每種同步點；最後一欄是送出時（含其中的驅動呼叫）的主機時間 |
| `graph launches_recorded` 等 | 記錄的發射、複製、設定、上傳數 |
| `graph graphs_instantiated`、`replays`、`replay_nodes` | 建了幾個 graph、重播幾次、重播涵蓋的節點數 |
| `graph nodes_updated_kernel／memcpy／memset` | 更新的節點數 |
| `graph replays_rejected_too_many_updates`、`update_pct_hist` | 因為更新太多而直接發射的次數、更新比例的直方圖 |
| `staging uploads／wraps／waits／wait_ns` | 暫存環的使用、換半邊、等待次數與時間 |
| `graph graph_build_failures`、`update_failures`、`graph_launch_failures` | 驅動拒絕建圖、節點更新、`cuGraphLaunch` 的次數（那一段都改成直接發射；正常應為 0） |
| `deferred_errors` | 晚一步（由之後的同步呼叫）才回報的錯誤數 |
| `errors_dropped` | 沒有呼叫能回報而丟掉的錯誤數（排隊超過 16 個，或銷毀 context 時還留著） |

在顯卡上量測時，用同一個模型與提示詞跑兩種長度，相減再除以 token 數，就是每個 token 的驅動呼叫數與
驅動內的主機時間（`tests/run.sh` 第 [6] 步就是這樣用假驅動的計數算的）。

## 5. 測試

```sh
sh llm/experimental/rust/kuda-cuda/tests/run.sh [projects 根目錄]
```

輸出寫到 `llm/build/kuda_cuda/`（或 `KUDA_CUDA_OUT`）。沒有 cargo、C 編譯器或 binutils 時印「略過：…」並以
結束碼 4 結束；需要主倉庫 `system/` 的第 [6] 步找不到它時印「略過」那一行（`EWOKOS_SYS` 可以指定）。

- **會執行的假驅動**（`tests/fake/fake_cuda.c`）：把 KUDA 的 CPU 模擬器編進一個 `libcuda.so.1` 替身（模擬器的
  `ku*` 符號用 `-fvisibility=hidden` 藏起來，只公開 `cu*`），真的執行核心、graph、節點更新、非同步複製、
  event 與鎖頁記憶體。它只做 CUDA 文件保證的事，而且刻意挑最不利的做法：非同步的工作拖到 API 規定必須完成時
  才做；從鎖頁記憶體的非同步上傳在執行時才讀來源；發射引數在呼叫時複製；graph 節點在依賴允許的範圍內先跑
  最後加入的；目前 context 每條執行緒各一份。結束時寫出各進入點的呼叫次數、讀回資料的雜湊，以及每次讀回時
  全部裝置記憶體的雜湊（`FAKE_CUDA_STATE_DIGEST=N`：每 N 次讀回算一次）。在真顯卡會默默出錯的地方它刻意更嚴格，讓轉接層的錯
  變成看得到的錯誤：直接呼叫或 graph 節點裡的設定與複製，裝置運算元都必須落在還活著的配置裡；graph 複製節點的
  主機端必須是鎖頁記憶體、裝置端不能是主機記憶體；節點在 instantiate 時的運算元被釋放之後，那個節點的 exec 更新
  回傳 INVALID_VALUE；複製或設定節點用到已釋放的配置時（即使新配置拿到同一個位址）`cuGraphLaunch` 回傳
  INVALID_VALUE；超過 48 KiB 的動態共享記憶體被拒絕。
- **和真的 `cuda.h` 比對**（`tests/c/check_cuda_h.c`）：只編譯、不連結也不執行。標頭裡的結構配置、常數、屬性編號、
  函式簽名或帶版本的符號名稱和 `src/sys.rs` 不同時就編譯失敗；Rust 端由單元測試 `sys::tests::layout` 釘住同一組數字。
  `CUDA_INC`（或 `CUDA_HOME/include`）裡有 `cuda.h` 時 `run.sh` 會跑它，沒有時印一行說明，不算略過。
- **空驅動**（`tests/fake/null_cuda.c`）：每個呼叫都立刻成功，用來量轉接層本身的主機時間。`NULL_CUDA_FILL=<標準差>` 時 64 KiB 以上的裝置到主機複製填入固定的一組常態分布亂數（用來量取樣器的主機成本，[llm/experimental/README.md](../../README.md) 4.8）；不設時讀回的緩衝區不被寫。
- `tests/c/test_layer.c`：同一份測試對 C 轉接層與 Rust 層的各種模式執行（基本、上傳順序、暫存環繞回、
  graph 重播與節點更新、晚到的錯誤、核心出錯（719）、被拒絕的發射之後的工作照樣執行、有錯誤排隊時呼叫自己的結果不被蓋掉、
  釋放前記錄的工作先執行、釋放並重新配置運算元之後不用舊的 graph、grid／block／共享記憶體屬於結構、跨執行緒、
  卸載模組、錯誤路徑）。graph 模式另外檢查統計：沒有任何建圖、節點更新或 graph 發射被驅動拒絕。
- **反向驗證**：`--features fault-inject` 的版本可以用 `KUDA_RS_FAULT` 故意弄壞一條規則
  （`raw_719` 把驅動的 719 原樣交出去、`order` 上傳跑到已記錄的發射前面、`ring_wait` 暫存環不等、`arg_size` 最後一個引數少記一個位元組、
  `node_update` 跳過一次節點更新、`bind` 不綁執行緒、`stop_at_error` 送出時遇到錯誤就停、`keep_copy_graphs`
  釋放記憶體時不丟掉含複製或設定節點的 graph），對應的測試必須失敗（`keep_copy_graphs` 看統計裡被拒絕的次數）。
  正式建置不含這些開關。
- **真的引擎**：以 `-DLLM_REAL_CUDA` 編譯的 `llm` 跑 `--selftest` 與一個合成模型的 `--gen-ids`，經 C 轉接層與
  Rust 的各模式執行，標準輸出、token、兩種雜湊與執行的核心數都必須和 C 轉接層完全相同。自我測試預設跑 direct、graph 與
  「graph，引數大小只來自 cubin」；另外三種設定要 `KUDA_CUDA_FULL=1`，改 `src/` 之後要跑一次。

## 6. 在 RTX 5090 上要確認的事（待 RTX 5090 實測）

1. `src/sys.rs` 和那台主機上的 `cuda.h` 一致。`build_linux_5090.sh` 選 Rust 版時會自動用找到的標頭編譯
   `tests/c/check_cuda_h.c`，不一致就停止；CUDA 13.5 的標頭在這裡已經比對過。
2. `KUDA_RS_MODE=direct` 與 `graph` 產生的 token 和 C 轉接層相同（同一個模型、`--gen-ids`、溫度 0）。
3. 用 `KUDA_RS_STATS` 量每個 token 的驅動呼叫數、`cuGraphLaunch` 次數、節點更新數與驅動內的主機時間，
   以及實際的每秒 token 數，三種設定（C 轉接層、direct、graph）各跑幾次取範圍。
4. 依 `update_pct_hist` 與量到的時間決定 `KUDA_RS_GRAPH_UPDATE_MAX`。
5. `cuFuncGetParamInfo` 的結果和 cubin 的 `KPARAM_INFO` 一致（`functions_param_conflict` 應為 0）。
