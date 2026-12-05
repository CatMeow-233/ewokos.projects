# 在 RTX 5090 上跑 projects/llm：官方驅動轉接包（路線 B1）

這個目錄讓 `projects/llm` 在裝了 NVIDIA 官方驅動的 Linux 主機上，直接用真的顯卡推論。
做法是用一層薄轉接，把 llm 用到的 21 個 `ku*` 函式轉給官方的 CUDA Driver API。
不經 libkuda 的核心，不需要 EwokOS，也不需要自己寫顯卡驅動。

**目前的狀態：程式寫完、在 Mac 上用假驅動驗證過，還沒有在真的 RTX 5090 上跑過。**
哪些已經驗證、哪些要等真機，見最後兩節。

## 四個步驟

以下指令都在 `projects/` 目錄下執行。需要：NVIDIA 官方驅動、CUDA Toolkit 13.x（最低 12.8）、一個 C 編譯器。
步驟 2 需要完整的 ewokos 檢出（主倉庫加上 `projects` 子模組），因為伺服器會編譯主倉庫 `system/` 底下的 tinyjson 與 mstr。

### 步驟 1：試編核心（約 30 分鐘內有答案）

```sh
sh kuda/scripts/build_cubins_sm120.sh
```

它會逐檔把核心編成 `sm_120`，分組回報，最後產生 `kuda/cubin/sm_120/ops.cubin`。看結束碼：

| 結束碼 | 意思 | 接下來 |
|---|---|---|
| 0 | `ops.cubin` 已產生 | 做步驟 2 |
| 1 | 有必備核心編不過 | 看 `kuda/cubin/sm_120/logs/` 同名的記錄。如果指向行內 PTX 的 `mma` 指令，代表 sm_120 不支援那個指令，要改寫該核心 |
| 2 | 工具鏈太舊或找不到 nvcc | 換 CUDA Toolkit 13.x，或用 `NVCC=` 指定路徑。這不是核心的問題 |
| 3 | 必備核心逐檔都過，但合併失敗 | 看 `logs/ops_llm.log` |

`ops/gpu/` 底下三個檔（`tiled_gemm`、`wmma_gemm`、`tf32rate_gemm`）llm 用不到，它們編不過不影響結果。
「加速」組的核心編不過時，腳本會拿掉它們再合併一次，llm 會退回較慢的路徑。

最值得留意的是 `q4k_gemv.cu` 與 `q6k_gemv.cu`：它們用行內 PTX 寫了 4 位元與 8 位元整數的張量核心指令，
這類指令在 sm_120 上能不能用，目前沒有查到一手文件，要靠這一步實測。

可調的環境變數：`NVCC`、`CUDA_ARCH`（預設 `sm_120`）、`OUT_DIR`、`NVCC_FLAGS`。

輸出目錄裡只有 `ops.cubin`（與 `ops_full.cubin`）值得提交。腳本會在那裡放一份 `.gitignore`，擋掉試編的中間產物、記錄，以及含本機絕對路徑的 `ops_llm.cu`。

### 步驟 2：建置 llm 與 llm_server

```sh
sh llm/scripts/build_linux_5090.sh
```

產出 `llm/build/linux_5090/llm` 與 `llm/build/linux_5090/llm_server`。

CUDA 不在 `/usr/local/cuda` 時用 `CUDA_HOME=` 指定。
連結找不到 `libcuda` 時用 `CUDA_LINK=` 指定，例如 `CUDA_LINK="-L/usr/lib/x86_64-linux-gnu -lcuda"`。

### 步驟 3：推論與對拍

```sh
# 先跑一次生成，確認有輸出
llm/build/linux_5090/llm --gen <模型.gguf> --cubin kuda/cubin/sm_120/ops.cubin --prompt "從 1 數到 30"

# 內建自檢：各模型家族的小型合成模型，GPU 的輸出對照引擎內建的雙精度參考實作
llm/build/linux_5090/llm --selftest kuda/cubin/sm_120/ops.cubin
```

建議先用 Llama-3.2-1B 的 Q4_K_M 量化檔，`llm/docs/handover.md` 的數字也是用它量的。

關於自檢結果：`handover.md` 記載在 Orin 的真 GPU 上是 273 項通過、39 項失敗，失敗的都是批次與逐步結果的容差問題。
所以在 5090 上看到一批同類的失敗不代表轉接層有錯，要看失敗的是哪一類。

同時建議在同一台機器上用現成的推論程式跑同一個模型，記下每秒 token 數當對照。

### 步驟 4：兩台主機各跑一個服務

`llm_server` 提供 OpenAI 相容的 HTTP 介面，但一次只處理一個請求。兩台主機各跑一個，就是兩路並行：

```sh
# 兩台主機各自執行
llm/build/linux_5090/llm_server <模型.gguf> kuda/cubin/sm_120/ops.cubin --port 8080
```

前面放任何 HTTP 負載平衡即可。以 nginx 為例：

```nginx
upstream llm_pool {
    least_conn;                 # 送給目前連線最少的那一台
    server 192.168.1.11:8080;   # 第一台 5090 主機
    server 192.168.1.12:8080;   # 第二台 5090 主機
}
server {
    listen 8000;
    location / {
        proxy_pass http://llm_pool;
        proxy_buffering off;    # 串流回應不要被緩衝
        proxy_read_timeout 600s;
    }
}
```

兩台主機之間不共用顯存，每台各自載入一份完整的模型。

## 這次新增與修改的檔案

路徑相對於 `projects/`。

**新增**

| 檔案 | 用途 |
|---|---|
| `kuda/backends/cuda_driver_b1/kuda_cuda.c` | 轉接層：21 個 `ku*` 函式，含跨執行緒綁定 context 與單一 stream 的策略 |
| `kuda/backends/cuda_driver_b1/cuda_bridge.c` | 實際呼叫 `cu*` 的那一半，只引入 `<cuda.h>` |
| `kuda/backends/cuda_driver_b1/cuda_bridge.h` | 上面兩個檔之間的私有介面，只用 C 的基本型別 |
| `kuda/backends/cuda_driver_b1/README_5090.md` | 這份說明 |
| `kuda/backends/cuda_driver_b1/tests/run_selfcheck.sh` | 本機自檢，不需要顯卡 |
| `kuda/backends/cuda_driver_b1/tests/test_kuda_cuda.c` | 轉接層的單元測試 |
| `kuda/backends/cuda_driver_b1/tests/fake_nvcc.sh` | 假的 nvcc，只用來測試試編腳本的流程 |
| `kuda/backends/cuda_driver_b1/tests/mock_cuda/cuda.h` | 假的 CUDA 標頭，只給自檢用 |
| `kuda/backends/cuda_driver_b1/tests/mock_cuda/mock_cuda.c` | 假的 CUDA 驅動，只給自檢用 |
| `kuda/backends/cuda_driver_b1/tests/mock_cuda/mock_ctl.h` | 測試讀取假驅動狀態的介面 |
| `kuda/scripts/build_cubins_sm120.sh` | 步驟 1 的試編腳本 |
| `llm/scripts/build_linux_5090.sh` | 步驟 2 的建置腳本 |

**修改**

| 檔案 | 改了什麼 |
|---|---|
| `llm/libs/engine/src/llm.c` | 把 `LLM_HOST` 身兼的兩個意思拆開，共 3 處條件編譯加 1 段巨集定義，新增 21 行、改動 3 行 |

`llm.c` 的修改說明：

- 原本 `LLM_HOST` 同時代表「在一般主機上編譯」與「裝置指標就是主機指標，可以直接讀寫」。後者只在 CPU 模擬時成立，接真顯卡會當掉。
- 新增 `LLM_HOST_UNIFIED_PTR` 代表後者。只定義 `LLM_HOST` 時它會自動開啟，所以既有的模擬建置完全不變。
- 真顯卡的主機建置用 `-DLLM_HOST -DLLM_REAL_CUDA`，這時不會開啟 `LLM_HOST_UNIFIED_PTR`。
- 改了 3 處而不是 2 處：除了 `k_scale` 與 `g4_ple_prepare`，還有載入模型時對 gemma4 的核心檢查（原本寫成 `#ifndef LLM_HOST`）。不一起改的話，真顯卡建置會跳過這個檢查，載入缺核心的 gemma4 之後當掉。

沒有動到：EwokOS 核心、libkuda 的核心（`kuda/libs/kuda/`）、Orin 與 Adreno 的既有檔案。

## 兩個關鍵設計

**轉接層為什麼拆成兩個檔。**
`kuda.h` 沿用 NVIDIA 的型別名稱（`CUdevice`、`CUcontext`、`CUresult` 等），所以同一個 `.c` 不能同時引入 `kuda.h` 和真的 `<cuda.h>`。
`kuda_cuda.c` 只引入前者，`cuda_bridge.c` 只引入後者，兩邊都能對自己的標頭做完整的型別檢查。

**跨執行緒的 context。**
官方驅動的「目前 context」是每個執行緒各一份。`llm_server` 在主執行緒載入模型，卻在每個連線各自的執行緒裡推論。
轉接層在每個需要 context 的函式開頭檢查這條執行緒有沒有綁定目前的 context，沒有就呼叫 `cuCtxSetCurrent`。
已經綁過的執行緒只多一次整數比較。context 被銷毀再重建時，舊執行緒也會自動改綁。

**單一 stream。**
llm 引擎假設「同步的讀回與複製會等前面排隊的發射做完」。
轉接層把所有發射都排在 CUDA 的預設 stream，同步的複製本來就在這條 stream 上，所以兩者一定照呼叫順序執行。
`kuStreamCreate` 交出去的只是一個把手，不會真的建立另一條 stream。

**context 用的是 primary context。**
`cuCtxCreate` 的簽章在 CUDA 12 與 13 之間不同（實際查過真標頭：12.9 對應 `_v2`，13.5 對應 `_v4`）。
轉接層改用 `cuDevicePrimaryCtxRetain`／`Release`，兩個版本的簽章相同。

## 本機自檢

```sh
sh kuda/backends/cuda_driver_b1/tests/run_selfcheck.sh
```

不需要顯卡與 CUDA，Mac 與 Linux 都能跑，所有產物寫到暫存目錄。共 27 項，2026-12-05 在 macOS（Apple clang 21）上全部通過：

| 類別 | 內容 |
|---|---|
| 編譯 | 轉接層兩個檔在 `-Wall -Wextra -Werror` 下無警告 |
| 符號 | 轉接層剛好定義 21 個 `ku*` 符號，與 llm 原始碼用到的 21 個完全一致 |
| 單元測試 | 117 項檢查：裝置查詢、上傳與讀回、發射後直接讀回、錯誤碼、把手檢查、資源釋放、跨執行緒自動綁定、重建 context |
| 反向驗證 | 故意拿掉跨執行緒綁定、故意把發射排到別條 stream，測試都會失敗 |
| `llm.c` 開關 | 模擬建置的預設行為不變；真顯卡建置編進去的引擎程式碼與板端相同 |
| 連結 | 用 `build_linux_5090.sh` 對假驅動建出 `llm` 與 `llm_server`，沒有缺少的符號 |
| 試編腳本 | 用假的 nvcc 測六種情況的摘要與結束碼，以及輸出目錄的 `.gitignore` |

另外做過、但沒有放進腳本的檢查：

- 單元測試在 ThreadSanitizer 與 AddressSanitizer 下都沒有回報問題。
- `cuda_bridge.c` 對**真的** `cuda.h` 做語法檢查（`-Wall -Wextra -Werror`），CUDA 12.9.79 與 13.5.37 兩個版本都通過。標頭取自 NVIDIA 在 PyPI 發佈的 `nvidia-cuda-runtime` 套件。
- `kuda.h` 裡 72 個常數（錯誤碼、裝置屬性、函式屬性、旗標）的數值，與這兩版真標頭逐一比對，全部相同。
- `llm.c` 修改前後，模擬建置與板端建置的前處理輸出逐位元組比對：除了錯誤訊息裡的行號平移 19 行，完全相同。
- 試編腳本另外在 dash 下跑過。
- 核心名稱不會被 C++ 改編：`.cu` 檔用 `extern "C"` 包住，既有的 `cubin/ops.cubin` 符號表裡是 `q4k_gemv` 這樣的原名，所以官方驅動按名稱找得到。
- 新增的 12 個檔在 `projects` 的忽略規則下都不會被忽略（用暫存的 git 倉庫模擬過）；既有的 Makefile 只會進 `libs` 與 `bin`，不會編到 `backends/`。

## 既有的 CPU 模擬建置（這次沒有改，但實際跑過）

`llm/scripts/run_sim_selftest.sh` 與 `build_host_server.sh` 在這份程式碼快照裡**本來就跑不起來**，和這次的修改無關。
把腳本裡的編譯指令原樣搬到暫存目錄執行，用修改前與修改後的 `llm.c` 各做一次，結果相同：

1. 編譯失敗，13 個錯誤都在 `kuda/libs/kuda/src/backend_orin.c` 與 `ga10b.c`。這兩個檔（加上 `backend_ga10b.c`）是還沒移植完的舊後端，libkuda 自己的 Makefile 有排除它們，但腳本用 `src/*.c` 全部編進去了。
2. 排除這三個檔之後，連結失敗：少了 `ggml_quantize_q4_K`，因為腳本沒有編 `llm/libs/gguf/src/quant.c`。
3. 兩個都修掉之後可以連結，但 `--selftest` 一開始就停在 `kuModuleLoad ... operation not supported`：CPU 模擬這邊沒有載入 cubin 檔的實作。

修改前後的差別只有錯誤訊息裡的行號（`llm.c` 多了 19 行）。這三個問題不在這次的範圍內，沒有動。

## 待真機驗證

這些在沒有 RTX 5090 的機器上無法確認：

1. **核心能不能編成 sm_120**，尤其是 `q4k_gemv.cu`、`q6k_gemv.cu` 的整數張量核心指令。步驟 1 會回答。
2. **各 `.cu` 檔能不能單獨編譯**。試編腳本逐檔編譯時假設可以；如果某個檔其實依賴別的檔先被引入，逐檔會顯示失敗，但合併的結果才算數（腳本已經這樣處理）。
3. **連結 `libcuda`**。預設的搜尋路徑是 `$CUDA_HOME/lib64/stubs` 與 `$CUDA_HOME/lib64`，實際位置依發行版而不同。
4. **真的驅動的行為是否和假驅動模擬的一致**：預設 stream 上的同步複製是否確實等到先前的發射完成；跨執行緒 `cuCtxSetCurrent` 之後是否一切正常。
5. **推論結果是否正確**。步驟 3 的對拍會回答。
6. **速度**。核心的區塊大小等常數是針對 Orin 的 GA10B 調的（例如 `llm.c` 的 `gemv_warp_cap`），5090 上需要重調。每步大約有 84 次小型發射，瓶頸可能在主機端。
7. **Linux 上的編譯**。建置腳本在 macOS 上對假驅動編過；glibc 與 gcc 下是否有額外的警告或缺少的宣告，還沒試過。

## 已知限制

- 只實作 llm 用到的 21 個函式。其他程式若用到 `kuda.h` 的別的函式，連結時會報缺少符號。
- 同一時間只支援一個 context。
- 不替呼叫端做並行保護：兩條執行緒不可以同時呼叫 `ku*` 函式。`llm_server` 用全域鎖讓推論一次只跑一個，符合這個條件。
- `ops/` 裡約有 17 個可選核心沒有 CUDA 原始碼（只存在 Adreno 的 shader）。後果是 gemma4 在真顯卡上會被拒絕載入、投機解碼會自動停用。這不是轉接層造成的，原本在 Orin 上也一樣。
- 沒有非同步傳輸與鎖頁記憶體，上傳權重是同步的。
- 建置時會出現 6 個警告，都來自 `system/basic/libs/tinyjson/src/tinyjson.c`，不在這次修改的範圍內。
