# 在 RTX 5090 上跑 projects/llm：官方驅動轉接包（路線 B1）

這個目錄讓 `projects/llm` 在裝了 NVIDIA 官方驅動的 Linux 主機上，直接用真的顯卡推論。
做法是用一層薄轉接，把 llm 用到的 21 個 `ku*` 函式轉給官方的 CUDA Driver API。
不經 libkuda 的核心，不需要 EwokOS，也不需要自己寫顯卡驅動。
兩個主機後端（這個轉接層與模擬器的映像載入）的總覽在 [kuda/backends/README.md](../README.md)。

**目前的狀態：程式寫完，只在沒有顯卡的 Linux 主機上用假驅動與假 nvcc 驗證過，未在 RTX 5090 上驗證。**
沒有用真的 nvcc 編過任何核心，這個目錄裡也沒有任何 sm_120 的核心檔。
哪些已經驗證、哪些要等真機，見「本機自檢」與「待真機驗證」兩節。

以下指令都在 `projects/` 目錄下執行。`<主倉庫>` 是 ewokos 主倉庫的檢出（`projects` 是它的子模組）。

## 上機之前：在主機上跑一次閘門

出發前，在任何一台 Linux 主機（不需要顯卡）上跑一次完整的離線檢查：

```sh
EWOKOS_SYS=<主倉庫>/system sh llm/scripts/check_host.sh
```

它依序跑六項：b1（這個目錄的本機自檢）、selftest（CPU 模擬自我測試與基準比對）、simimg（模擬器的映像載入）、
api（穩定標頭的 API 鎖）、x（實驗層的測試）、abi（實驗核心的參數版面）。
大約 100 秒。最後一行要是 `結果：全部通過`，結束碼 0。
選項、輸出目錄、各種最後一行的意思見 [llm/scripts/README.md](../../../llm/scripts/README.md)。

在這份樹的一份乾淨副本上（Linux，用 gcc 13 與 clang 18 各跑一次，後者加 `--cc clang`）兩次都是 `結果：全部通過`。

## 需要的東西

- NVIDIA 官方驅動、CUDA Toolkit（`sm_120` 需要 12.8 以上，建議 13.x）、一個 C 編譯器。
- 完整的 ewokos 檢出（主倉庫加上 `projects` 子模組）：`llm_server` 會編譯主倉庫 `system/` 底下的 tinyjson 與 mstr。
  `system/` 不在 `projects` 旁邊時，用 `EWOKOS_SYS=<主倉庫>/system` 指定。

## 上機順序

### 步驟 1：試編核心

```sh
sh kuda/scripts/build_cubins_sm120.sh
```

它會：

1. 用一個最小的核心確認 nvcc 認得 `sm_120`；
2. 依 `kuda/scripts/kernels.manifest` 的分組逐檔試編 `kuda/libs/kuda/ops/` 的核心（分組見下一節）；
3. 另外試編 `ops/gpu/` 的純 GPU 效能核心（llm 不需要，編不過不算數）；
4. 合併成 llm 要載入的單一檔 `kuda/cubin/sm_120/ops.cubin`；「加速」或「其他」組有檔編不過時，拿掉它們再合併一次；
5. 另外依 `kuda/experimental/ops/manifest` 建實驗模組 `llm/build/cubin_sm_120/ops_x.cubin`（見步驟 4）。

看結束碼：

| 結束碼 | 意思 | 接下來 |
|---|---|---|
| 0 | `ops.cubin` 已產生 | 做步驟 2 |
| 1 | 有必備核心單獨編不過，而且合併也失敗 | 看 `kuda/cubin/sm_120/logs/` 同名的記錄。如果指向行內 PTX 的 `mma` 這類指令，代表 sm_120 不支援那個指令，要改寫該核心 |
| 2 | 工具鏈有問題（找不到 nvcc，或它不認得 `sm_120`）；或輸出目錄不能用；或找不到核心原始檔目錄、`ops_all.cu` | 換 CUDA Toolkit，或用 `NVCC=` 指定路徑。訊息是 unsupported GNU version 時，用 `NVCC_FLAGS="-ccbin <支援的 gcc>"` |
| 3 | 必備核心逐檔都過，但合併失敗 | 看 `kuda/cubin/sm_120/logs/ops_llm.log` |

必備核心單獨編不過、合併卻編得過時，以合併的結果為準：結束碼 0，結論後面多一行註明是哪幾個檔。
結束碼 1 或 3 時，輸出目錄裡不會有 `ops.cubin`（上一次建好的也會先刪掉，以免被誤用）。
純 GPU 核心都編得過時，另外產生含全部核心的 `ops_full.cubin`；否則不留 `ops_full.cubin`。
實驗模組編不過不影響結束碼。它也是先逐檔試編、再合併：合併失敗就沒有 `ops_x.cubin`，摘要寫「失敗」；
合併編得過就有 `ops_x.cubin`，即使某個檔單獨試編失敗，這時摘要仍寫「通過」，要看上面逐檔的那幾行。

最值得留意的是 `q4k_gemv.cu` 與 `q6k_gemv.cu`：它們用行內 PTX 寫了 4 位元與 8 位元整數的張量核心指令，
這類指令在 sm_120 上能不能用，目前沒有查到一手文件，要靠這一步實測。

| 環境變數 | 預設 | 作用 |
|---|---|---|
| `NVCC` | `nvcc` | nvcc 的指令，可以帶參數（例如 `"ccache nvcc"`） |
| `CUDA_ARCH` | `sm_120` | 目標架構 |
| `OUT_DIR` | `kuda/cubin/<架構>` | `ops.cubin` 的輸出目錄 |
| `NVCC_FLAGS` | 空 | 額外傳給 nvcc 的參數 |
| `X_OUT_DIR` | `llm/build/cubin_<架構>` | 實驗模組 `ops_x.cubin` 的輸出目錄（git 不追蹤） |

另有測試用的 `KERNELS_MANIFEST`、`OPS_DIR`、`OPS_ALL`、`X_OPS_DIR`，平常不必設定。

輸出目錄裡只有 `ops.cubin`（與 `ops_full.cubin`）值得提交。腳本會在 `OUT_DIR` 放一份 `.gitignore`，
擋掉試編的中間產物（`trial/`）、記錄（`logs/`），以及含本機絕對路徑的 `ops_llm.cu`；
`X_OUT_DIR` 也有一份。原本的 `kuda/cubin/ops.cubin`（sm_87）不會被動到。

產出的位置：

| 檔案 | 位置 | 誰用 |
|---|---|---|
| `ops.cubin` | `kuda/cubin/sm_120/ops.cubin` | `llm`、`llm_server`、`llm_x ce --cubin` |
| `ops_full.cubin` | `kuda/cubin/sm_120/ops_full.cubin` | 沒有程式需要；只在純 GPU 核心也都編得過時產生 |
| `ops_x.cubin` | `llm/build/cubin_sm_120/ops_x.cubin` | `llm_x`（實驗層） |

### 步驟 2：建置 llm 與 llm_server

```sh
sh llm/scripts/build_linux_5090.sh
```

產出 `llm/build/linux_5090/llm` 與 `llm/build/linux_5090/llm_server`。

| 環境變數 | 預設 | 作用 |
|---|---|---|
| `CUDA_HOME` | `/usr/local/cuda` | CUDA Toolkit 的位置 |
| `CUDA_INC` | `$CUDA_HOME/include` | `cuda.h` 所在的目錄 |
| `CUDA_LINK` | `-L$CUDA_HOME/lib64/stubs -L$CUDA_HOME/lib64 -lcuda` | 連結 libcuda 的參數。找不到時例如 `CUDA_LINK="-L/usr/lib/x86_64-linux-gnu -lcuda"` |
| `EWOKOS_SYS` | projects 旁邊的 `system/` | 主倉庫的 `system/`（相對路徑以執行時的目錄為準） |
| `CC` | `cc` | C 編譯器 |
| `OUT_DIR` | `llm/build/linux_5090` | 輸出目錄 |
| `CFLAGS_EXTRA` | 空 | 額外的編譯參數 |
| `EXTRA_SRCS` | 空 | 額外一起編譯的原始檔（本機自檢用來換成假驅動，平常不用） |

實際的原始檔清單與編譯參數在 `llm/scripts/host/targets.sh`，這支腳本做完檢查後轉呼叫 `llm/scripts/host/build.sh cuda`。

### 步驟 3：推論與對拍

```sh
# 先跑一次生成，確認有輸出
llm/build/linux_5090/llm --gen <模型.gguf> --cubin kuda/cubin/sm_120/ops.cubin --prompt "從 1 數到 30"

# 內建自檢：各模型家族的小型合成模型，GPU 的輸出對照引擎內建的雙精度參考實作
llm/build/linux_5090/llm --selftest kuda/cubin/sm_120/ops.cubin
```

`--selftest` 會在目前目錄寫暫存的 `.gguf` 檔，請在可寫的目錄執行。

建議先用 Llama-3.2-1B 的 Q4_K_M 量化檔，`llm/docs/handover.md` 的數字也是用它量的。

關於自檢結果：`handover.md` 記載在 Orin 的真 GPU 上是 273 項通過、39 項失敗，失敗的都是量化模型的
批次與逐步結果的容差問題。所以在 5090 上看到一批同類的失敗不代表轉接層有錯，要看失敗的是哪一類。
作為對照，CPU 模擬器在這份樹上是 `通過 569、失敗 25`（`sh llm/scripts/host/selftest_sim.sh`，
需要主倉庫的 `system/`：預設在 projects 旁邊，或用 `EWOKOS_SYS` 指定）；本機自檢 [8] 在假驅動上的數字沒有意義，不能拿來比。

同時建議在同一台機器上用現成的推論程式跑同一個模型，記下每秒 token 數當對照。

### 步驟 4：實驗層（`llm_x`）

實驗層是另外的執行檔 `llm_x`，不影響 `llm` 與 `llm_server`。說明在
[llm/experimental/README.md](../../../llm/experimental/README.md)；實驗核心模組在
[kuda/experimental/README.md](../../experimental/README.md)。

```sh
# 建置真顯卡版（輸出 llm/build/x_cuda/llm_x；CUDA_HOME、CUDA_INC、CUDA_LINK 和步驟 2 相同）
sh llm/experimental/build.sh cuda

# 自我檢查：真顯卡版一定要用 --module 指定 ops_x.cubin
llm/build/x_cuda/llm_x selftest --module llm/build/cubin_sm_120/ops_x.cubin

# 用真模型算交叉熵，並用穩定版 llm_step 的 logits 對照
llm/build/x_cuda/llm_x ce <模型.gguf> --cubin kuda/cubin/sm_120/ops.cubin --ids 1,7,42,3,99,200 --check
```

- `selftest` 最後一行是 `llm_x selftest: N passed, M failed`。在 CPU 模擬器上是 `59 passed, 0 failed`。
- `ce` 沒給 `--module` 時，依序找 `--cubin` 那個檔所在目錄的 `ops_x.cubin`，以及（`--cubin` 在
  `kuda/cubin/<架構>/` 時）`llm/build/cubin_<架構>/ops_x.cubin`。都沒有就是用法錯誤（結束碼 2），在載入模型之前就停下。
- `--ids` 要是那個模型詞彙裡的 token。`ce` 只接受部分架構（llama、mistral、qwen2、qwen3、gemma、gemma2、phi3），
  而且 lm_head 之後不能有 softcap（模型檔有 `final_logit_softcapping` 時拒絕）；
  `--check` 只接受 lm_head 型別 F32、BF16、Q8_0、Q4_K、Q6_K。細節見 llm/experimental/README.md。
- 結束碼：0 成功、1 失敗、2 用法錯誤。

實驗層另外有兩個只在 CPU 上執行的模組：`formula`（公式網路與工具 `fnetc`）與 `ceql`。它們不呼叫任何 `ku*`
函式、不用 `ops_x.cubin`，上機時沒有要為它們做的步驟；它們的測試在主機閘門的 `x` 步驟裡跑。
`build.sh cuda` 照樣會編譯它們的原始檔，並編譯（不連結）`fnetc`：其中任何一個編不過時結束碼是 1，
訊息是「有實驗模組編譯失敗：…」或「有工具建置失敗：…」（工具編不過時 `llm_x` 仍會產生）。

### 步驟 5：兩台主機各跑一個服務

`llm_server` 提供 HTTP 介面（`/v1/chat/completions`、`/v1/completions`、`/v1/models`），但一次只處理一個請求。兩台主機各跑一個，就是兩路並行：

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

### 檢查清單

上機時照順序填。「結果」欄留給真機的結果。

| # | 步驟 | 指令 | 要看什麼 | 結果 |
|---|---|---|---|---|
| 0 | 主機閘門（出發前） | `EWOKOS_SYS=<主倉庫>/system sh llm/scripts/check_host.sh` | `結果：全部通過` | |
| 1 | 工具鏈 | `nvcc --version` | 12.8 以上 | |
| 2 | 試編核心 | `sh kuda/scripts/build_cubins_sm120.sh` | 結束碼 0；摘要「必備核心：通過 13、失敗 0」 | |
| 3 | 加速核心 | 同上的摘要 | 哪些加速核心編不過（llm 會退回較慢的路徑，或某些架構無法載入） | |
| 4 | `q4k_gemv`、`q6k_gemv` | 同上 | 整數張量核心指令在 sm_120 編得過嗎 | |
| 5 | 實驗模組 | 同上的摘要 | `實驗模組 ops_x（不影響結束碼）：通過` | |
| 6 | 建置 | `sh llm/scripts/build_linux_5090.sh` | 產生 `llm` 與 `llm_server` | |
| 7 | 生成 | `llm --gen … --cubin kuda/cubin/sm_120/ops.cubin` | 輸出合理的文字 | |
| 8 | 自檢 | `llm --selftest kuda/cubin/sm_120/ops.cubin` | 通過／失敗數，失敗屬於哪一類 | |
| 9 | 速度 | `llm --gen …` | 每秒 token 數（和現成推論程式對照） | |
| 10 | 服務 | `llm_server … --port 8080` | 能回應 HTTP 請求 | |
| 11 | 實驗層建置 | `sh llm/experimental/build.sh cuda` | 結束碼 0；產生 `llm/build/x_cuda/llm_x` | |
| 12 | 實驗層自檢 | `llm_x selftest --module llm/build/cubin_sm_120/ops_x.cubin` | `llm_x selftest: N passed, 0 failed` | |
| 13 | 實驗層對照 | `llm_x ce … --check` | 和穩定版的差距在容許值內 | |

必備核心的個數 13 是 `kernels.manifest` 的 `required` 行數。

## `kernels.manifest`：核心的分組

`kuda/scripts/kernels.manifest` 一行一個核心檔：`<分組> <檔名.cu> [相依檔...]`。分組決定這個檔在 sm_120 上
編不過時的後果：

| 分組（試編摘要裡的名稱） | 是什麼 | 編不過時 |
|---|---|---|
| `required`（必備） | `llm.c` 用 `CHECK(kuModuleGetFunction(...))` 取用，每個模型都要；目前 13 個檔 | 合併也失敗時建置失敗（結束碼 1），不產生 `ops.cubin`。只有這一組會擋下建置 |
| `optional`（加速） | `llm.c` 選用表裡的核心（少了退回較慢的路徑），或只有某些架構載入時要的核心（註解寫明架構，例如 `gelu.cu` 是 gemma4 要的） | 從 `ops.cubin` 拿掉再合併，結束碼 0；需要它的架構無法載入 |
| `other`（其他） | `ops_all.cu` 裡有、llm 用不到 | 同樣拿掉，結束碼 0 |
| `gpu`（純 GPU） | `ops/gpu/` 的純 GPU 效能核心 | 不進 `ops.cubin`，只影響 `ops_full.cubin` |

相依檔是要先引入同一個編譯單元的檔（例如 `optional q46k_gemv.cu q4k_gemv.cu q6k_gemv.cu`）；
相依檔編不過時，依賴它的檔回報「失敗（相依 <檔名> 失敗）」。
清單沒列到的核心檔一律當 `optional`（`ops/gpu/` 底下的當 `gpu`）處理，並標成「未分類」，所以上游新加核心時
腳本不會壞；本機自檢 [7] 會要求補上分類。腳本裡有一份和清單相同的內建分組 `FALLBACK_MANIFEST`，
只在找不到清單時使用；改清單時兩邊要一起改，[7] 會逐行比對。

實驗模組有自己的 `kuda/experimental/ops/manifest`，裡面全部是 `optional`，見
[kuda/experimental/README.md](../../experimental/README.md)。

## 幾個關鍵設計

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
`cuCtxCreate` 的簽章在 CUDA 12 與 13 之間不同。
轉接層改用 `cuDevicePrimaryCtxRetain`／`Release`，兩個版本的簽章相同。

**模組直接交給官方驅動。**
`kuModuleLoad` 轉呼叫 `cuModuleLoad`，轉接層自己不保存核心表，所以沒有 CPU 模擬器那種「每個模組最多 64 個核心」的上限。
實驗層的 `ops_x.cubin` 也是這樣，以第二個模組載入同一個 context。

## 檔案

路徑相對於 `projects/`。

| 檔案 | 用途 |
|---|---|
| `kuda/backends/cuda_driver_b1/kuda_cuda.c` | 轉接層：21 個 `ku*` 函式，含跨執行緒綁定 context 與單一 stream 的策略 |
| `kuda/backends/cuda_driver_b1/cuda_bridge.c` | 實際呼叫 `cu*` 的那一半，只引入 `<cuda.h>` |
| `kuda/backends/cuda_driver_b1/cuda_bridge.h` | 上面兩個檔之間的私有介面，只用 C 的基本型別 |
| `kuda/backends/cuda_driver_b1/tests/run_selfcheck.sh` | 本機自檢，不需要顯卡 |
| `kuda/backends/cuda_driver_b1/tests/test_kuda_cuda.c` | 轉接層的單元測試 |
| `kuda/backends/cuda_driver_b1/tests/fake_nvcc.sh` | 假的 nvcc，只用來測試試編腳本的流程 |
| `kuda/backends/cuda_driver_b1/tests/mock_cuda/` | 假的 CUDA 標頭與假驅動，只給自檢用 |
| `kuda/scripts/build_cubins_sm120.sh` | 步驟 1 的試編腳本 |
| `kuda/scripts/kernels.manifest` | 核心的分組清單 |
| `llm/scripts/build_linux_5090.sh` | 步驟 2 的建置腳本 |

**fork 對上游 `llm/libs/engine/src/llm.c` 的修改**（上游的檔；這是 fork 唯一改動的引擎檔）：

- 把 `LLM_HOST` 身兼的兩個意思拆開。原本 `LLM_HOST` 同時代表「在一般主機上編譯」與「裝置指標就是主機指標，可以直接讀寫」。
  後者只在 CPU 模擬時成立，接真顯卡會當掉。新增 `LLM_HOST_UNIFIED_PTR` 代表後者；只定義 `LLM_HOST` 時它會自動開啟，
  所以既有的模擬建置不變。真顯卡的主機建置用 `-DLLM_HOST -DLLM_REAL_CUDA`，這時不開啟它；兩者同時定義會在編譯時報錯。
  改用新巨集的有 3 處：`k_scale`、`g4_ple_prepare`，以及載入模型時對 gemma4 的核心檢查（不一起改的話，
  真顯卡建置會跳過這個檢查，載入缺核心的 gemma4 之後當掉）。
- 兩個照上游原文移植的修正。`weights_bind()` 補上 gemma4 專用的四個權重槽的配置。沒有它時，非 gemma4 的模型在主機建置的
  `weights_upload` 會記憶體區段錯誤（SIGSEGV）。本機自檢 [8] 是它的回歸測試。
  另外，`generate_ids()` 在 `tok_is_spm(E.tok)` 之前加上 `E.tok` 的空指標防護。

本機自檢 [5] 檢查第一項；合併上游之後也要通過，確認修改還在。

沒有動到：EwokOS 核心、libkuda 的核心（`kuda/libs/kuda/src/`）、Orin 與 Adreno 的既有檔案。

**上游的主機腳本。** `llm/scripts/run_sim_selftest.sh` 與 `build_host_server.sh` 是上游的檔，沒有改。
它們用 `kuda/libs/kuda/src/*.c` 把還沒移植完的舊後端（`backend_orin.c` 等）也編進去。
在 Linux、gcc 13 上試過 `run_sim_selftest.sh`，在這份樹上編不過：`backend_orin.c`、`ga10b.c` 的錯誤，以及
`-std=c99` 下看不到 `clock_gettime`、`off_t`。`build_host_server.sh` 用同一組原始檔與 `-std=c99`，沒有另外試。fork 的 CPU 模擬建置改走 `llm/scripts/host/targets.sh`，模擬器載入核心檔的實作在
`kuda/backends/sim_host/`（見 [kuda/backends/README.md](../README.md)）；模擬自我測試用 `llm/scripts/host/selftest_sim.sh`。

## 本機自檢

```sh
EWOKOS_SYS=<主倉庫>/system sh kuda/backends/cuda_driver_b1/tests/run_selfcheck.sh
```

不需要顯卡與 CUDA。用的是 `tests/mock_cuda/` 的假標頭與假驅動，所以它能證明的是「轉接層自己前後一致、行為符合設計」，
不能證明和真的 CUDA 完全相容。腳本也處理 macOS 的 `nm` 格式，但這一版只在 Linux 上跑過。

在這份樹上的結果（Linux、gcc 13；主機閘門裡用 clang 18 跑也相同）：

| 情況 | 最後一行 | 結束碼 |
|---|---|---|
| 有主倉庫的 `system/` | `共 46 項：通過 46、失敗 0` | 0 |
| 沒有 `system/` | `共 41 項：通過 41、失敗 0`，另有 4 行「略過」 | 0 |

各段檢查什麼：

| 段落 | 檢查 | 沒有 `system/` 時 |
|---|---|---|
| [1] 編譯 | `kuda_cuda.c`、`cuda_bridge.c`、`mock_cuda.c`、`test_kuda_cuda.c` 在 `-Wall -Wextra -Werror` 下無警告 | 照跑 |
| [2] 符號 | 「使用端」＝`llm/scripts/host/targets.sh` 的原始檔清單：`ENGINE TOK GGUF CLI SERVER`，加上 targets.sh 定義的每個實驗元件 `SRC_X_*`（目前 `X_CLI X_ENGINE X_SPEED`，以及照慣例找到的實驗模組 `X_MODS` 與模組工具 `X_MOD_TOOLS`；只給模擬器的 `X_KERNELS_SIM` 除外），以真顯卡設定編譯後的未定義 `ku*` 符號。通過條件：用到的都由轉接層提供，轉接層提供的都是 `kuda.h` 宣告的函式。不寫死個數。另有兩個反向驗證與一個正向驗證 | `CLI`、`SERVER` 略過（各一行「略過」），其他照跑 |
| [3] 單元測試 | 對假驅動的單元測試，含跨執行緒自動綁定 context、重建 context、讀回順序 | 照跑 |
| [4] 反向驗證 | 故意拿掉跨執行緒綁定、故意把發射排到別條 stream，測試都必須失敗 | 照跑 |
| [5] `llm.c` 的開關 | 模擬建置預設「裝置指標即主機指標」；真顯卡建置編進去的引擎程式碼與板端相同；`k_scale` 與 gemma4 檢查的分支；兩個巨集同時定義會報錯；真顯卡模式下 `-Werror` 無警告 | 照跑 |
| [6] 連結 | 用 `build_linux_5090.sh` 對假驅動連結出 `llm` 與 `llm_server`；`llm` 能啟動並印出用法 | 略過（一行「略過」，少 2 項） |
| [7] 核心試編腳本 | 用 `tests/fake_nvcc.sh` 跑 `build_cubins_sm120.sh` 的各種情況（見下） | 照跑 |
| [8] 煙霧測試 | 真顯卡建置的引擎在假驅動上能載入並執行（見下） | 判定規則照跑；三次執行略過（一行「略過」，少 3 項） |

這些數字的來源：

- [2]：`轉接層定義 21 個 ku* 符號，都是 kuda.h 宣告的函式（共 46 個）；使用端（ENGINE TOK GGUF CLI SERVER X_CLI X_ENGINE X_MODS X_MOD_TOOLS X_SPEED）用到的 21 個都有提供`。
  `X_MODS` 與 `X_MOD_TOOLS` 目前是 `formula`、`ceql` 兩個模組與工具 `fnetc`，它們不呼叫任何 `ku*` 函式，
  所以個數仍是 21。
- [3]：`單元測試全部通過（共 143 項檢查，失敗 0 項）`。

**[7] 的內容。** 預期值都從樹上算出來，不寫死：

- 全部編得過：結束碼 0，產生 `ops.cubin` 與 `ops_full.cubin`；彙總檔的核心檔數依 `ops_all.cu` 與清單算出（這份樹是 25 個），不含 `ops/gpu/`。
- 清單規則：`kernels.manifest` 涵蓋 `ops/` 的每個核心檔（有未分類的檔就**故意判失敗**，並印出怎麼分類）；
  `FALLBACK_MANIFEST` 和清單逐行一致（這份樹是 28 行）；`llm.c` 用 `CHECK` 取用的每個核心（這份樹是 14 個）都定義在
  `required` 組的檔裡，另有一個把 `q6k_row.cu` 降成 `optional` 的反向驗證。
- 輸出目錄有 `.gitignore`。
- 實驗模組：`ops_x.cubin` 產生在 `X_OUT_DIR`，不在 `ops.cubin` 的目錄；實驗核心編不過時結束碼仍為 0、`ops.cubin` 照樣產生、
  沒有 `ops_x.cubin`；名稱不符合規則的檔（`x_a-b.cu`）提醒後不採用；`OUT_DIR` 與 `X_OUT_DIR` 用不同寫法指向同一個目錄時，
  摘要照樣說 `llm_x` 會在那裡找到 `ops_x.cubin`。
- 失敗的情況：必備核心編不過（結束碼 1，指出是哪個檔）；相依檔編不過（依賴它的檔回報成相依失敗）；只有純 GPU 核心編不過
  （結束碼 0）；加速核心編不過（拿掉後重新合併，結束碼 0）；找不到清單（改用內建分組，結果相同）；清單沒列的新核心檔
  （當成加速核心，標成未分類，結束碼 0）；工具鏈不認得架構、找不到 nvcc、找不到核心原始檔目錄（結束碼 2）。
- 舊產物：在已有上次成功產物的目錄重建時，必備核心失敗會刪掉舊的 `ops.cubin` 與 `ops_full.cubin`；只有純 GPU 核心失敗時
  產生新的 `ops.cubin`、刪掉舊的 `ops_full.cubin`。

**[8] 的內容。** [6] 連結出的 `llm` 在假驅動的寬鬆模式（`MOCK_CUDA_ANY_KERNEL=1`：任何核心名稱都對應到一個什麼都不做的核心）下
跑 `llm --selftest kuda/cubin/ops.cubin`。算出來的數字都是垃圾，**不看任何數值檢查**；要抓的是載入或執行時當掉、
以及驅動呼叫失敗。通過條件全部成立：

1. 正常結束：結束碼小於 128，也不是逾時；
2. 有假驅動的結束報告 `mock: N no-op launches`，而且 N > 0（真的發射過核心）；
3. 至少進到一個模型的檢查段落；
4. 沒有 `load failed`；
5. 沒有驅動呼叫失敗（引擎 `CHECK` 印出的錯誤行，或 `llm: device alloc failed`）；
6. 有摘要行 `selftest: N passed, M failed`，或者最後一行在允許清單 `SMOKE_ALLOWED_ABORTS` 裡。目前清單只有一條：
   上游引擎和資料有關的 `llm: <架構> verify step of N tokens > M`（見「合併上游 main 之後」）。

判定規則另外用 10 份固定的記錄驗證。兩個對照組：不開寬鬆模式時，必須因 `named symbol not found` 結束；
假驅動讓第 150 次 `cuMemAlloc` 失敗時，必須判為失敗。在這份樹上那一項是
`寬鬆模式下真顯卡建置的引擎能載入並執行（結束碼 1，走過 18 個檢查段落，selftest: 380 passed, 214 failed；mock: 36980 no-op launches, max 647 between syncs）`
——這些數字只說明它跑完了，沒有其他意義。

| 環境變數 | 預設 | 作用 |
|---|---|---|
| `EWOKOS_SYS` | projects 旁邊的 `system/` | 主倉庫的 `system/`；找不到時 [2] 的 CLI 與 SERVER、[6]、[8] 的執行略過，不算失敗 |
| `CC` | `cc` | C 編譯器 |
| `OUT_DIR` | 用 `mktemp` 建的暫存目錄 | 所有產物的位置；沒指定時全部通過就刪掉，有失敗就保留並印出位置 |
| `SMOKE_TIMEOUT` | `900` | [8] 每次 `llm --selftest` 的秒數上限（有 `timeout` 指令時才有作用） |

結束碼：全部通過 0，有失敗 1。

以前另外做過、但沒有放進腳本的檢查（在第一個版本上做的，這一版沒有重做）：

- 單元測試在 ThreadSanitizer 與 AddressSanitizer 下沒有回報問題。
- `cuda_bridge.c` 對真的 `cuda.h`（CUDA 12.9.79 與 13.5.37，取自 NVIDIA 在 PyPI 發佈的 `nvidia-cuda-runtime` 套件）做語法檢查，兩版都通過。
- `kuda.h` 裡 72 個常數的數值與這兩版真標頭逐一比對，全部相同。`kuda.h` 是上游的檔，合併上游之後這項比對沒有自動重做。

在這一版重新確認過的：核心名稱不會被 C++ 改編。`kuda/libs/kuda/ops/` 的每個 `.cu` 檔都有 `extern "C"`，
既有的 `kuda/cubin/ops.cubin`（sm_87）裡是 `q4k_gemv` 這樣的原名，沒有 `_Z` 開頭的改編名稱。

## 待真機驗證

這些在沒有 RTX 5090 的機器上無法確認：

1. **核心能不能編成 sm_120**，尤其是 `q4k_gemv.cu`、`q6k_gemv.cu` 的整數張量核心指令。步驟 1 會回答。
2. **各 `.cu` 檔能不能單獨編譯**。試編腳本逐檔編譯時，先引入清單寫的相依檔；如果某個檔其實還依賴別的檔，逐檔會顯示失敗，但合併的結果才算數（腳本已經這樣處理）。
3. **連結 `libcuda`**。預設的搜尋路徑是 `$CUDA_HOME/lib64/stubs` 與 `$CUDA_HOME/lib64`，實際位置依發行版而不同。
4. **真的驅動的行為是否和假驅動模擬的一致**：預設 stream 上的同步複製是否確實等到先前的發射完成；跨執行緒 `cuCtxSetCurrent` 之後是否一切正常。
5. **推論結果是否正確**。步驟 3 的對拍會回答。
6. **實驗層**：`ops_x.cubin` 能不能用真的 nvcc 編出來；`llm_x selftest` 與 `llm_x ce --check` 在真卡上的結果。步驟 4 會回答。
7. **速度**。核心的區塊大小等常數是針對 Orin 的 GA10B 調的（例如 `llm.c` 的 `gemv_warp_cap`，預設 128，可用環境變數 `KUDA_GEMV_WARPS` 在 16 到 1024 之間改），5090 上需要重調。速度、記憶體、每秒 token 數都待 RTX 5090 實測。
8. **對真的 CUDA 標頭編譯**。這裡的建置與連結都只對假的 `cuda.h` 做過；對真的 CUDA Toolkit 標頭與 libcuda 的完整建置還沒試過。

## 已知限制

- 只實作 llm 與實驗層用到的 21 個函式。其他程式若用到 `kuda.h` 的別的函式，連結時會報缺少符號。
- 同一時間只支援一個 context。
- 不替呼叫端做並行保護：兩條執行緒不可以同時呼叫 `ku*` 函式。`llm_server` 用全域鎖讓推論一次只跑一個，符合這個條件。
- 合併上游之前，`llm.c` 會取用的核心裡有 17 個名稱在 `kuda/libs/kuda/ops/` 沒有 CUDA 原始碼（例如 `q5k_row`、`scale_f32`、`q4k_gemvc3`）。
  後果是 gemma4 在真顯卡上會被拒絕載入（它需要 `q5k_row` 與 `scale_f32`），投機解碼會自動停用（它需要 `q4k_gemvc3` 與 `q6k_gemvc3`）。
  這不是轉接層造成的：這份樹提交的 `kuda/cubin/ops.cubin`（sm_87）也沒有這些核心。
  合併上游 main 之後多了 `q5k_row.cu`、`scale_f32.cu` 等核心檔，gemma4 這一項可能改變；`q4k_gemvc3`、`q6k_gemvc3`
  在上游 main 仍然沒有 CUDA 原始碼，投機解碼照樣停用。兩者都未在 RTX 5090 上驗證。
- 沒有非同步傳輸與鎖頁記憶體，上傳權重是同步的。
- 主倉庫的 `system/basic/libs/tinyjson/src/tinyjson.c` 用 `-Wall -Wextra` 編譯時有警告（在 Linux、gcc 13 上看到 3 個，例如 `defined but not used`），不在這個 fork 的範圍內。

---

## 合併上游 main 之後

> 這一節只在把上游 projects 的 main 合併進 fork 之後才相關。完整的步驟（兩個倉庫的合併順序、跑閘門、
> 手動步驟、再跑閘門、提交）在 [llm/scripts/README.md](../../../llm/scripts/README.md) 的第 6 節。

合併之後，維護者會遇到這幾件事：

1. **本機自檢 [7] 會故意失敗**：上游新加的核心檔（例如 `rms_add.cu`、`ssm_conv.cu`、`q5k_row.cu`）沒有列在
   `kernels.manifest`，[7] 列出未分類的檔並說明怎麼分類。在 `kernels.manifest` 與 `FALLBACK_MANIFEST` 補上分類之後才會通過。
   新加的檔都不是 `llm.c` 用 `CHECK` 取用的，所以都是 `optional`：在 5090 上編不過時，結束碼仍是 0；融合加速的核心缺了會退回較慢的路徑，
   qwen35 或 gemma4 要的核心缺了，那個架構就無法載入（未在 RTX 5090 上驗證）。
2. **模擬器的穩定核心表滿了**（上游的行為）。上游提交的 `kuda/cubin/ops.cubin` 已經有 64 個核心，等於模擬器每個模組的上限。
   補齊模式沒有空位，`gdn_step rope_neox_part sigmoid_mul ssm_conv_silu vadd` 補不上，qwen35 在模擬器上載入失敗，
   模擬自我測試在那裡中止。處理方式是把這個審查過的中止記進基準（`selftest_sim.sh --update --accept-abort`），步驟在 llm/scripts/README.md。
   這個上限只屬於 CPU 模擬器；真顯卡上 `ops.cubin` 由 `build_cubins_sm120.sh` 從原始碼建出，經轉接層交給官方驅動，沒有這個上限。
3. **qwen35 prefill 的 verify 步驟會結束行程**（上游的行為，讀上游 `llm.c` 得到的）。qwen35 一步送進的 token 數超過 4 個（`Q35_VERIFY_T`）時，
   印出 `llm: qwen35 verify step of 8 tokens > 4` 這類訊息並結束行程。prefill 預設一步最多送 8 個 token（環境變數 `LLM_PB` 可以改；
   八欄的 GEMV 核心不齊、只有三欄的時是 3），所以在預設設定下，6 個以上 token 的提示就會碰到。本機自檢 [8] 在合併後的樹上會看到這一行，
   它在允許清單裡，所以 [8] 照樣通過。**在真卡上預期也會發生同樣的事，但未在 RTX 5090 上驗證。**
4. `llm.c` 的 fork 修改（`LLM_HOST_UNIFIED_PTR` 等）要保留下來，本機自檢 [5] 會檢查。

在合併後的樹上做完那些手動步驟之後，主機閘門的最後一行是 `結果：通過（1 項用了已接受的例外：selftest）`，
不是 `結果：全部通過`；那是在提醒模擬自我測試用了審查過的例外。

## 相關文件

- [kuda/backends/README.md](../README.md)：兩個主機後端的總覽。
- [kuda/experimental/README.md](../../experimental/README.md)：實驗核心模組 `ops_x`。
- [llm/experimental/README.md](../../../llm/experimental/README.md)：實驗層與它的 RTX 5090 結果表。
- [llm/scripts/README.md](../../../llm/scripts/README.md)：主機閘門與合併上游之後的步驟。
