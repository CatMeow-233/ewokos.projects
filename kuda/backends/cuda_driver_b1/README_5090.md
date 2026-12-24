# 在 RTX 5090 上跑 projects/llm：官方驅動轉接包（路線 B1）

這個目錄讓 `projects/llm` 在裝了 NVIDIA 官方驅動的 Linux 主機上，直接用真的顯卡推論。
做法是用一層薄轉接，把 llm 用到的 24 個 `ku*` 函式轉給官方的 CUDA Driver API。
不經 libkuda 的核心，不需要 EwokOS，也不需要自己寫顯卡驅動。
兩個主機後端（這個轉接層與模擬器的映像載入）的總覽在 [kuda/backends/README.md](../README.md)。

**目前的狀態：程式寫完，只在沒有顯卡的 Linux 主機上驗證過，未在 RTX 5090 上驗證。** 執行只在假驅動上做過；
編譯用真的 CUDA 13.5 做過（NVIDIA 的 nvcc 13.5.79 與 `cuda.h`）：全部核心都編得成 sm_120，轉接層以 `-Werror` 對真標頭編譯通過
（見「待真機驗證」第 1、2、7、9 點）。這個目錄裡沒有任何 sm_120 的核心檔，要自己編（步驟 1）。
哪些已經驗證、哪些要等真機，見「本機自檢」與「待真機驗證」兩節。

以下指令都在 `projects/` 目錄下執行。`<主倉庫>` 是 ewokos 主倉庫的檢出（`projects` 是它的子模組）。

## 上機之前：在主機上跑一次閘門

出發前，在任何一台 Linux 主機（不需要顯卡）上跑一次完整的離線檢查：

```sh
EWOKOS_SYS=<主倉庫>/system sh llm/scripts/check_host.sh
```

它依序跑七項：b1（這個目錄的本機自檢）、selftest（CPU 模擬自我測試與基準比對）、simimg（模擬器的映像載入）、
api（穩定標頭的 API 鎖）、x（實驗層的測試）、abi（實驗核心的參數版面）、rust（Rust 工作區，沒有 cargo 時略過）。
合併上游 `f79e78c` 之後要十幾分鐘以上（selftest 把上游完整的自我測試跑兩次；量到的秒數見
[llm/scripts/README.md](../../../llm/scripts/README.md) 第 2 節）。最後一行要是 `結果：全部通過`，結束碼 0。
選項、輸出目錄、各種最後一行的意思也在那份文件。

在這份樹的乾淨副本上（Linux，gcc 13 與 clang 18，後者加 `--cc clang`）六項都通過：b1 `共 53 項：通過 53、失敗 0`、selftest 描述表模式
`通過 1582、失敗 0` 與補齊模式 `通過 1551、失敗 0`、simimg `sim_image: 2192 passed, 0 failed`、api、x `12 項，檢查通過 6492、失敗 0`、abi。
加了實驗核心、快速取樣器與步驟 6 的 `LLM_ENGINE=ext` 之後，完整閘門（gcc 與 `--cc clang`）都是 `結果：全部通過`：x `24 項，檢查通過 7786、失敗 0`、
abi `12 個核心檔`、rust `rust: 46 passed, 0 failed, 0 skipped`（`CUDA_INC` 指向真的 `cuda.h` 時是 47），其他幾項的數字和上面相同。
再加了 `llm_x` 的分塊 GEMM 之後，只重跑了 `--only x,abi`（gcc 與 `--cc clang`，兩次結束碼 0）：x `25 項，檢查通過 8066、失敗 0`、
abi `15 個核心檔`；其他項目沒有重跑。
又加了多欄 prefill 核心（`LLM_EXT_X_GEMM=1`）與一輪檢查的修正之後，完整閘門（gcc 與 `--cc clang`）都是 `結果：全部通過`：
x `28 項，檢查通過 8203、失敗 0`、abi `18 個核心檔`、rust `rust: 47 passed, 0 failed, 0 skipped`，b1 `共 53 項：通過 53、失敗 0`。
再加了轉接層的 PDL（`KUDA_B1_PDL=1`，預設關）與多欄核心分段模型的修正之後，兩次完整閘門同樣全部通過：b1 `共 61 項：通過 61、失敗 0`、
x `28 項，檢查通過 8212、失敗 0`，其他幾項的數字不變。
再加了 `llmx_dev` 的三個選用部分（`LLMX_DEV_KEEP`、`LLMX_DEV_STORE_Z`、`LLMX_DEV_FUSED_P1`，預設關）之後，只重跑了 `--only x,abi`
（gcc 與 `--cc clang`，兩次結束碼 0）：x `29 項，檢查通過 13227、失敗 0`、abi `20 個核心檔`；其他項目沒有重跑。

## 需要的東西

- NVIDIA 官方驅動、CUDA Toolkit（`sm_120` 需要 12.8 以上，建議 13.x）、一個 C 編譯器。驅動至少要支援步驟 1 用的
  Toolkit 的主版本：13.x 編的 cubin 要 R580 以上的驅動，比較舊的驅動（例如 5090 剛推出時的 R570，對應 CUDA 12.8）
  可能載入不了，這時改用 12.8 或 12.9 的 Toolkit 編。`nvidia-smi` 右上角印的「CUDA Version」是驅動支援的最高版本。
  這條是照 NVIDIA 的相容規則寫的，沒有在這張卡上試過。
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
| `ops_x.cubin` | `llm/build/cubin_sm_120/ops_x.cubin` | `llm_x`（實驗層）；以 `LLM_ENGINE=ext` 建置的 `llm` 與 `llm_server`（步驟 6；`build_cubins_sm120.sh` 印的摘要只提到 `llm_x`） |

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
| `OUT_DIR` | `llm/build/linux_5090` | 輸出目錄。腳本先切換到 `projects/llm` 才讀它，所以相對路徑是從 `projects/llm` 算起（在 projects 根目錄寫 `OUT_DIR=llm/build/x` 會產生 `llm/llm/build/x`）；要另外指定時用絕對路徑，例如 `OUT_DIR="$(pwd)/llm/build/linux_5090_ext"` |
| `CFLAGS_EXTRA` | 空 | 額外的編譯參數 |
| `EXTRA_SRCS` | 空 | 額外一起編譯的原始檔（本機自檢用來換成假驅動，平常不用） |
| `KUDA_CUDA_IMPL` | `c` | 轉接層的版本。`rust` 改用 [llm/experimental/rust/kuda-cuda](../../../llm/experimental/rust/kuda-cuda/README.md)（實驗性，需要 cargo）：建置前先拿 `$CUDA_INC/cuda.h` 核對它手寫的宣告，不一致就停；執行時才載入 `libcuda.so.1`，所以不用 `CUDA_LINK` |

Rust 版在執行時用 `KUDA_RS_MODE=graph` 打開批次模式：重複的發射序列建成一次 CUDA graph，之後每個 token 只更新引數有變的節點、
再送出一次。在會執行的假驅動上，一個 16 層的合成模型每個 token 的驅動呼叫從 134.0 次變成 34.6 次（`llm/experimental/rust/kuda-cuda/tests/run.sh` 第 [6] 步的計數，不是速度）；
真卡上有沒有變快待 RTX 5090 實測，做法見那份 README 第 6 節。不設時（`direct`）呼叫的驅動函式和 C 版完全相同。
C 版另有執行時的 `KUDA_B1_PDL=1`（預設關）：`x_q4k_mv`、`x_q6k_mv` 改用 `cuLaunchKernelEx` 加 programmatic 屬性發射，
說明見步驟 6 A/B 第 3 步第 7 項；Rust 版忽略這個變數。

實際的原始檔清單與編譯參數在 `llm/scripts/host/targets.sh`，這支腳本做完檢查後轉呼叫 `llm/scripts/host/build.sh cuda`。

### 步驟 3：推論與對拍

```sh
# 先跑一次生成，確認有輸出
llm/build/linux_5090/llm --gen <模型.gguf> --cubin kuda/cubin/sm_120/ops.cubin --prompt "從 1 數到 30"

# 內建自檢：各模型家族的小型合成模型，GPU 的輸出對照引擎內建的雙精度參考實作
llm/build/linux_5090/llm --selftest kuda/cubin/sm_120/ops.cubin
```

`--selftest` 會在目前目錄寫暫存的 `.gguf` 檔，請在可寫的目錄執行。

一開始就在 `kuModuleLoad` 停下（`CHECK` 印出驅動的錯誤）：如果錯誤和步驟 6 表裡 `ops_x.cubin` 那一列一樣
（222 `CUDA_ERROR_UNSUPPORTED_PTX_VERSION`、218 `CUDA_ERROR_INVALID_PTX`），或是其他「映像不能用」的錯誤，先懷疑驅動比
編 cubin 的 Toolkit 舊（見「需要的東西」）：升級驅動，或用和驅動相符的 Toolkit 重做步驟 1。舊驅動對 13.x 的 cubin
實際回哪個錯誤碼待 RTX 5090 實測。cubin 的路徑錯了則是檔案找不到的錯誤。

建議先用 Llama-3.2-1B 的 Q4_K_M 量化檔，`llm/docs/handover.md` 的數字也是用它量的。

關於自檢結果：`handover.md` 記載在 Orin 的真 GPU 上是 273 項通過、39 項失敗，失敗的都是量化模型的
批次與逐步結果的容差問題。所以在 5090 上看到一批同類的失敗不代表轉接層有錯，要看失敗的是哪一類。
作為對照，CPU 模擬器在這份樹上是 `通過 1582、失敗 0`（描述表模式，`sh llm/scripts/host/selftest_sim.sh`）與
`通過 1551、失敗 0`（讀 `kuda/cubin` 的補齊模式，`sh llm/scripts/host/selftest_sim.sh --image-fill --baseline llm/scripts/host/selftest_sim.fill.baseline`），
都需要主倉庫的 `system/`（預設在 projects 旁邊，或用 `EWOKOS_SYS` 指定）。模擬器只跑得了有 C 對應版本的核心，
所以 sm_120 上會用到的幾個核心模擬器沒有檢查到（見「待真機驗證」第 5 項）；本機自檢 [8] 在假驅動上的數字沒有意義，不能拿來比。

同時建議在同一台機器上用現成的推論程式跑同一個模型，記下每秒 token 數當對照。

### 步驟 4：實驗層（`llm_x`）

實驗層是另外的執行檔 `llm_x`，不影響 `llm` 與 `llm_server`（要讓它們也用實驗版引擎，見步驟 6）。說明在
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

### 步驟 6：讓 `llm` 與 `llm_server` 用實驗版引擎（`LLM_ENGINE=ext`、`LLM_X5090=1`）

步驟 1 到 5 用的是穩定版引擎。為這張卡寫的東西（發射設定檔 `sm120`、sm_120 實驗核心的取代、精確的快速取樣器）
都在實驗版引擎 `llm/experimental/engine/llm_ext_unit.c` 裡：它 `#include` 未修改的 `llm.c`，再加上發射與查找的掛鉤。
建置時指定 `LLM_ENGINE=ext`，`llm` 與 `llm_server` 就改連結它。**全部未在 RTX 5090 上驗證**；下面的「結果」
只有 CPU 模擬器與假驅動上的檢查，真卡的正確性與速度待 RTX 5090 實測。

```sh
# 另放一個輸出目錄，穩定版與實驗版兩組執行檔並存，方便 A/B。
# OUT_DIR 要寫絕對路徑：腳本切換到 projects/llm 之後才讀它（步驟 2 的表）
LLM_ENGINE=ext OUT_DIR="$(pwd)/llm/build/linux_5090_ext" sh llm/scripts/build_linux_5090.sh
# 也可以和 Rust 轉接層一起用
LLM_ENGINE=ext KUDA_CUDA_IMPL=rust OUT_DIR="$(pwd)/llm/build/linux_5090_ext_rs" sh llm/scripts/build_linux_5090.sh
```

- 不設 `LLM_ENGINE`（或設 `stable`）時，建置的指令、訊息、產出與結束碼和以前完全相同。其他值是用法錯誤（結束碼 2）。
- `ext` 建置前會比對 `llm.c` 的取樣程式碼（`rng_state` 到 `sample_token` 結束）和
  `llm/experimental/sampler/tests/test_sampler_exact.c` 的逐字副本，不同就停止（結束碼 1）：那表示上游改了取樣器，
  快速取樣器「逐位元相同」的根據沒了。另外，`sample_token` 改名、改參數、改回傳型別，或呼叫它的寫法變了，
  實驗版引擎都會在編譯時失敗（主機閘門用四種改壞的 `llm.c` 副本檢查這件事）。
- 快速取樣器逐位元相同的前提是 IEEE 浮點語意。`CFLAGS_EXTRA` 帶 `-ffast-math` 或 `-ffinite-math-only` 時，實驗版引擎
  一律用穩定版的 `sample_token`，載入那一行的「取樣器」會寫出原因。
- 實驗核心模組 `ops_x.cubin`（步驟 1 產生，預設 `llm/build/cubin_sm_120/ops_x.cubin`）的找法，先找到的算數：
  1. 環境變數 `LLM_EXT_XMODULE=<ops_x.cubin 的路徑>`；
  2. `--cubin` 那個檔所在的目錄（`--cubin` 給的是目錄時就是那個目錄）裡的 `ops_x.cubin`；
  3. `--cubin` 在 `kuda/cubin/<架構>/` 底下時，`llm/build/cubin_<架構>/ops_x.cubin`（`build_cubins_sm120.sh` 的預設輸出）。
  所以照步驟 1 的預設輸出、用 `--cubin kuda/cubin/sm_120/ops.cubin` 時不必另外指定。找不到時全部照用穩定版核心，
  載入那一行會寫找過哪些路徑。
- **找到的 `ops_x.cubin` 不檢查版本。** 引擎只確認模組裡有那個實驗核心的名稱，不確認它的參數版面和這份樹的轉接函式
  一致。更新這份樹（特別是 `kuda/experimental/ops/x_*.cu` 或 `llm/experimental/engine/llm_x_*.inc`）之後，一定要重跑
  步驟 1 重新產生 `ops_x.cubin`；用舊的檔可能算錯而不報錯。
- `ops_x.cubin` 載入失敗時，訊息寫出驅動的錯誤名稱與錯誤碼，引擎照用穩定版核心繼續跑。常見的情形：

  | 訊息裡的錯誤（錯誤碼與 `cuda.h` 的名稱） | 原因 | 怎麼辦 |
  |---|---|---|
  | 找不到 `ops_x.cubin`（列出找過的路徑），或 301 `CUDA_ERROR_FILE_NOT_FOUND` | 沒有跑步驟 1，或檔案不在上面三個位置 | 跑步驟 1，或用 `LLM_EXT_XMODULE` 指定 |
  | 209 `CUDA_ERROR_NO_BINARY_FOR_GPU`、200 `CUDA_ERROR_INVALID_IMAGE` | `ops_x.cubin` 不是為這張卡的架構編的 | 用這張卡的 `CUDA_ARCH` 重跑步驟 1 |
  | 222 `CUDA_ERROR_UNSUPPORTED_PTX_VERSION`、218 `CUDA_ERROR_INVALID_PTX` | 驅動比編核心用的 CUDA Toolkit 舊 | 升級驅動，或用和驅動相符的 Toolkit 重編 |

  錯誤的文字由驅動的 `cuGetErrorString` 給。在模擬器與假驅動上看到的是 301（`file not found`）與 801（模擬器不接受
  sm_120 的映像）；真卡上會出現哪一個待 RTX 5090 實測。
- 每次載入印一行（不論有沒有設 `LLM_X5090`），例如：

  ```text
  llm_ext：引擎 ext；LLM_X5090=1；設定檔 sm120（LLM_X5090=1；GEMV warp 上限 2048／2048，q/k/v 與 rope 分開）；已登記的取代 attention_decode_gqa3→x_attn_split、q4k_gemvr→x_q4k_mv、…、argmax_f32→x_argmax（ops_x：llm/build/cubin_sm_120/ops_x.cubin）；引擎沒有查詢 無；拒絕 無；取樣器 x5090（與穩定版逐位元相同）
  ```

  「拒絕」列出沒有採用的項目與原因（例如找不到 `ops_x.cubin`、模組裡沒有那個核心、穩定版模組沒有那個核心所以沒有退路、
  變數的值不認得）。穩定版執行檔沒有這一行。
  「已登記的取代」是載入時換好的核心，**不是實際執行過的**：引擎在載入時查詢所有核心，但這個模型可能從來不發射其中
  幾個（例如模擬器上 4 層的合成 Q4_K 模型，實際換成 `x_` 核心執行的只有 `q4k_gemvr`、`q6k_gemvr`、`attention_decode_gqa3`
  與 `argmax_f32`，合併的 `q4q6k_gemv3r_rope*` 照用穩定版）。哪些取代真的執行過，只有 `LLM_EXT_CENSUS=1` 的發射統計看得到
  （第二欄是實驗核心的名稱）；統計的最後一行另外寫出取樣器各被呼叫幾次（`llm_ext：取樣器呼叫：x5090 N 次，穩定版 M 次`）。
  「引擎沒有查詢」是登記了、但引擎載入時沒有找的核心。

**`LLM_X5090=1` 打開什麼。** 一個總開關，每一部分另有自己的環境變數；那個變數有設時以它為準（設成 `0` 就是關）。
「有設」包括設成空字串：`LLM_EXT_PROFILE=`、`LLM_EXT_SUBST=`、`LLM_EXT_X_ATTN=`、`LLM_EXT_X_MV=`、`LLM_EXT_X_ARGMAX=`、
`LLM_EXT_X_GEMM=`、`LLMX_DEV_TILED=` 都當成關（`LLM_X5090=` 本身也是關）。
不設 `LLM_X5090` 時，實驗版引擎和穩定版跑同樣的核心、同樣的設定，只有取樣器換成逐位元相同的快速版本。

| 部分 | 自己的變數 | 不設 `LLM_X5090` | `LLM_X5090=1` | 和穩定版的結果 |
|---|---|---|---|---|
| 精確的快速取樣器 `x5090_sample_token` | `LLM_EXT_SAMPLER=stable` 改回穩定版的 `sample_token` | 開 | 開 | **逐位元相同**：同樣的 token、同樣的亂數狀態、logits 緩衝區裡同樣的位元（`sampler_exact` 測試，沒有容許誤差） |
| 發射設定檔 `sm120` | `LLM_EXT_PROFILE`（`0` 關；另有 `LLM_EXT_FFN_AN=0`、`LLM_EXT_GQA3=0`、`LLM_EXT_ROPE=split\|fused`） | 關 | 開 | warp 上限：模擬器上 logits 逐位元相同（`hook/tests/test_profile.c`）；多處理器 64 個以上時 rope 改成分開，rope 的位元會變，在引擎 batch==incr 的 1e-5 相對誤差內 |
| `x_attn_split` 取代 `attention_decode_gqa3`、`_gqa3_hd64`、`_gqa2` | `LLM_EXT_X_ATTN=0\|1` | 關 | 開 | 不逐位元相同（加總順序與 exp 不同）；`xattn` 端對端測試要求 logits 在 1e-4·max\|logit\| 內、貪婪 token 相同 |
| `x_q4k_mv`、`x_q6k_mv` 取代封裝排列的 GEMV（`q4k_gemvr`、`q6k_gemvr`、`q4k_gemv3r`、`q6k_gemv3r`、`q4q6k_gemv3r`） | `LLM_EXT_X_MV=0\|1` | 關 | 開 | 不逐位元相同（x 的定點捨入與加總順序不同）；`xmv` 端對端測試要求 1e-5·max\|logit\|、貪婪 token 相同 |
| `x_argmax` 取代 `argmax_f32` | `LLM_EXT_X_ARGMAX=0\|1` | 關 | 開 | **逐位元相同**（同樣的規則：最大值的最小索引） |
| `llm_x` 的分塊 GEMM（`llmx_dev` 的 `ce`、`bench`、`selftest`；不是引擎的一部分，[llm/experimental/README.md](../../../llm/experimental/README.md) 4.2） | `LLMX_DEV_TILED=0\|1` | 關 | 開（`ops_x.cubin` 裡沒有 `x_gemm_*_tile` 時印一行說明、改回未分塊） | 和未分塊的核心相比預期**逐位元相同**（同樣的 fma 規則；假設 nvcc 預設的 `--fmad=true`）；模擬器上 `test_dev` 逐位元相同，**未在 RTX 5090 上驗證** |
| `x_xquant` 加 `x_q4k_gemm`、`x_q6k_gemm` 填進穩定版模組沒有的多欄槽位 `q4k_gemm`、`q6k_gemm`（prefill 一次讀權重算多欄） | `LLM_EXT_X_GEMM=0\|1` | 關 | **關**：穩定版模組沒有這兩個核心、發射失敗時沒有退路，只有 `LLM_EXT_X_GEMM=1` 或 `LLM_EXT_SUBST` 打開 | 每一欄和 `x_q4k_mv`／`x_q6k_mv` 在同一個 ks 下逐位元相同（模擬器上的 GPU 本體）；和穩定版不逐位元相同；兩個槽位都有核心時引擎把 prefill 的欄數上限從 8 提高到 128（`n_embd` 大於 512、不是 gemma4），分段方式跟著變；T＝2、3 的發射改跑穩定版 `q4k_gemv2r`／`q4k_gemvc3r`、`q6k_gemv2r`／`q6k_gemvc3r`（`LLM_EXT_X_GEMM_SMALL=1` 改走多欄核心）；`xgemm` 端對端測試要求 1e-5·max\|logit\|、貪婪 token 相同 |
| 取代清單整份 | `LLM_EXT_SUBST=名稱=實驗核心,...`（有設就是整份清單，`LLM_EXT_X_*` 被忽略並列在「拒絕」裡；空字串或 `0`＝不取代） | — | — | 同上面各列 |
| 推測解碼 | `LLM_EXT_SPEC=1`（要配合設定檔 `sm120`） | 關 | **關**：`LLM_X5090` 永遠不打開會改變演算法的東西 | 輸出會變 |

`LLM_X5090` 帶來的預設取代只換「穩定版模組裡也有」的核心，所以 `kuLaunchKernel` 在呼叫當下就回報錯誤時（例如模組或資源
不夠）可以改回穩定版。這個退路**只**涵蓋呼叫當下回報的錯誤：核心執行中的錯誤（非法位址之類）在真的驅動上要到之後同步時
才出現，而且會讓整個 context 失效，沒有退路；`KUDA_RS_MODE=graph` 的 Rust 轉接層把發射延到之後才送出，那時的錯誤也不會
退回穩定版。穩定版模組沒有的（例如沒有 `attention_decode_gqa3_hd64` 的模組）列在「拒絕」裡，要的話用 `LLM_EXT_SUBST` 明寫。
這些變數（包括 `LLM_EXT_SAMPLER`）都在 `llm_load` 時讀，載入之後再改沒有作用（`llm_server` 一次載入、處理所有請求）。

**主機閘門裡的檢查**（`x` 步驟的 `engine_ab` 一列，CPU 模擬與假驅動）：實驗版 `llm --selftest` 的通過／失敗數和
穩定版相同（`1582 passed, 0 failed`）；合成的量化模型上貪婪與五種取樣設定的 `--gen-ids`，實驗版、實驗版加
`LLM_EXT_SAMPLER=stable`、實驗版加 `LLM_X5090=1` 的 token 都和穩定版相同（每一種取樣設定都確認換成 seed + 1 結果會變，
所以比的不是只剩一個候選的貪婪結果；發射統計的取樣器呼叫次數確認預設真的由 x5090 執行、`LLM_EXT_SAMPLER=stable`
真的由穩定版執行。`LLM_X5090=1` 的那一組在模擬器上用了實驗核心，
這個模型上 token 剛好相同；換模型時 logits 很接近的位置可能不同，界限見上表。閘門之外手動跑過一次模擬器上的
`LLM_X5090=1 llm --selftest`，也是 `1582 passed, 0 failed`）；有分詞器的小模型上 `--raw` 取樣
（含 EOS 與 `--stop`）與伺服器的 13 個請求（同一個 seed 連續三次、預設 seed 兩次、stop 字串、串流等）三種引擎逐字相同；
真顯卡設定對假驅動連結得起來、`ops_x.cubin` 的三種找法；`sample_token` 的四種改壞方式都讓編譯失敗。
Rust 轉接層的測試另外用實驗版引擎跑 graph 模式（掛鉤看得到每一次發射時，token 與裝置記憶體雜湊和穩定版相同，graph 照樣重播）。
**沒有檢查到的**：那裡沒有 `ops_x` 模組（會執行的假驅動不接受 sm_120 的映像），所以 graph 模式下重播的全是穩定版核心；
`x_*` 取代經過 Rust graph（暫存區、跨重播的引數）沒有任何測試。真顯卡設定的 `x_*` 轉接函式也從來沒有經過真的驅動模組執行過：
`x_*` 取代只在模擬建置裡、經由內建的描述表執行過。`--raw` 與伺服器的比較用的小模型是 F32，碰不到 `x_q4k_mv`、`x_q6k_mv`。

**在卡上做 A/B 的順序：先正確，再一次只開一部分。** 每一步都用同一個模型、同一個提示、固定的 seed，和穩定版
（步驟 2 的執行檔）比；一步不對就停在那一步。

1. 穩定版做完步驟 3，記下 `--selftest` 的通過／失敗數，以及一次貪婪與一次取樣的 `--gen-ids` 結果（結果檔放在
   `llm/build/ab/`，git 不追蹤）：

   ```sh
   S=llm/build/linux_5090; X=llm/build/linux_5090_ext; C=kuda/cubin/sm_120/ops.cubin; A=llm/build/ab
   mkdir -p $A
   $S/llm --gen-ids <模型.gguf> 1,2,3,4,5 64 --cubin $C > $A/ab_stable_greedy.txt
   $S/llm --gen-ids <模型.gguf> 1,2,3,4,5 64 --cubin $C --temp 0.7 --top-p 0.9 --seed 42 > $A/ab_stable_sampled.txt
   ```

2. 實驗版、不設 `LLM_X5090`：`--selftest` 的數字要和第 1 步相同，兩個 `--gen-ids` 的 `ids:` 那一行要完全相同
   （`LLM_EXT_SAMPLER=stable` 再跑一次，也要相同）。加 `LLM_EXT_CENSUS=1` 跑一次取樣的 `--gen-ids`，最後一行
   `llm_ext：取樣器呼叫：x5090 N 次，穩定版 0 次` 確認快速取樣器真的在用。這一步只換了取樣器，所以取樣生成每個 token 的
   時間應該變短，貪婪生成不應該變（貪婪不經過取樣器）；兩者都待 RTX 5090 實測。**量取樣的時間要用 `LLM_PHASE=1`**：
   `--gen-ids` 印的 `genids: … decode … tok/s` 與 `--bench` 都不含取樣器的時間（`--bench` 只量貪婪解碼），看它們不會看到差別。

   ```sh
   for B in $S $X; do
     LLM_PHASE=1 $B/llm --gen-ids <模型.gguf> 1,2,3,4,5 128 --cubin $C --temp 0.7 --top-p 0.9 --seed 42 2>&1 |
       grep '^PHASE gen'
   done
   ```

   每個 token 的時間＝（`PHASE gen` 那一行的 `total` − `prefill`）／128（`PHASE` 印在標準錯誤）。
3. 一次只開一部分（其他部分都不設），每一部分都看 `--selftest` 的數字、貪婪 `--gen-ids` 的 token、`--bench` 的每秒 token 數，
   並加 `LLM_EXT_CENSUS=1` 確認發射真的換成了實驗核心（載入那一行的「已登記的取代」不代表有執行）。真顯卡設定的
   `x_*` 轉接函式會在這一步第一次經過真的驅動執行（主機上只在模擬器裡執行過），所以第 3、4、5 項一定要看發射統計、
   並和穩定版的執行檔比：
   1. `LLM_EXT_PROFILE=sm120 LLM_EXT_ROPE=fused`（只改 warp 上限）；
   2. `LLM_EXT_PROFILE=sm120`（加上分開的 rope）；
   3. `LLM_EXT_X_ARGMAX=1`（應該逐位元相同）；
   4. `LLM_EXT_X_MV=1`；
   5. `LLM_EXT_X_ATTN=1`；
   6. `LLM_EXT_X_GEMM=1`（prefill；`LLM_X5090=1` 不會打開它）。看三件事：發射統計裡 `q4k_gemm`／`q6k_gemm` 開頭的列有三種：
      第二欄是 `x_xquant` 的（轉接函式在每次多欄發射之前自己發射的量化）、第二欄是 `x_q4k_gemm`／`x_q6k_gemm` 而 grid 大於 1 的
      （真的多欄發射，次數加起來和 `x_xquant` 那幾列相同），以及第二欄是 `x_q4k_gemm`／`x_q6k_gemm`、grid 1 的空發射（T＝2、3
      或不交給多欄核心的發射：轉接函式已經先跑了穩定版 `*_gemv2r`／`*_gemvc3r`／`*_gemvr`，那些名稱也各有自己的列）。
      統計的摘要不印 T（T 只記在 `llm_ext_census_get` 給的記錄的 `scalar` 裡，`LLM_TRACE` 也不印），所以「512 個 token 的提示
      分成 4 次 T＝128」從這個輸出看不出來，只能從多欄發射的次數與 grid 推；
      512 個 token 的提示開與不開的 prefill 時間（`LLM_PHASE=1` 的 `prefill`）；`ncu` 看 `x_q4k_gemm` 的張量核心使用率與
      DRAM 讀取量（權重應該大約每 128 欄讀一次）：

      ```sh
      P=$(seq -s, 1 512)
      for G in 0 1; do
        LLM_EXT_X_GEMM=$G LLM_PHASE=1 $X/llm --gen-ids <模型.gguf> $P 1 --cubin $C 2>&1 | grep '^PHASE gen'
      done
      LLM_EXT_X_GEMM=1 LLM_EXT_CENSUS=1 $X/llm --gen-ids <模型.gguf> $P 1 --cubin $C | grep -E 'gemm|xquant'
      ```

      估計（不是量測，全部待 RTX 5090 實測）：權重的 DRAM 讀取從 64 次降到 4 次。張量核心的工作要分權重型別算：
      每個有用的乘加，`x_q4k_gemm` 做 4 個 m16n8k32 乘加（8 欄 32 個 IMMA），`x_q6k_gemm` 做 8 個（8 欄 64 個 IMMA；
      零點項由 `x_xquant` 先算好，以前每欄多一次 s8.s8 MMA，是 16 個、128 個 IMMA）。8B Q4_K_M 約 5.97e9 個 Q4_K
      參數、1.0e9 個 Q6_K 參數（一半層的 `ffn_down`／`attn_v`；輸出頭不在多欄的 prefill 裡，只有最後一個 token 一欄經過它），512 個 token 是
      (5.97e9·4 + 1.0e9·8)·2·512 ≈ 3.3e13 次整數運算；以 838 TOPS 的 0.21–0.45 計，線性層約 87–185 ms
      （以前的版本約 109–233 ms；更早的估計 76–163 ms 把 Q6_K 也當成 4 個，是錯的）。其餘部分沿用原來的估計（約 55–65 ms）。
      這只算了張量核心，下面的數位流量可能讓線性層更慢，所以整個 prefill 是約 140 ms 起，低端是**沒有增益**
      （穩定版約 330–620 ms），見下面的數位流量。逐型別和穩定版每 8 欄讀一次權重的路徑（`q4k_gemvc8r`／`q6k_gemvc8r`，
      理想上受 DRAM 限制，1.79 TB/s≈每個 SM 每時脈 4.4 位元組）比較，每個 16×256 的權重項目算 8 欄，下面的時脈都是
      **每個 SM** 平均花在一個項目上的時脈：Q4_K 穩定版約 526、`x_q4k_gemm` 約 284–610；Q6_K 穩定版約 767、`x_q6k_gemm`
      約 569–1219（以前的版本 1138–2438）；張量核心全速時（838 TOPS／170 個 SM／2.41 GHz≈每個 SM 每時脈 2045 次運算）
      分別是 128 與 256。只看張量核心，`x_*_gemm` 的範圍完全來自假設的 0.21–0.45 效率，而在這個範圍的低端**兩個型別都可能比穩定版慢**：
      Q4_K 在效率低於約 0.24 時（610 對 526），Q6_K 在低於約 0.33 時（1219 對 767）。要在卡上逐型別量
      （`ncu` 比較 `x_q4k_gemm` 與 `q4k_gemvc8r`、`x_q6k_gemm` 與 `q6k_gemvc8r`）。
      nvcc 13.5 的 sm_120 機器碼裡，一個項目的迴圈 `x_q4k_gemm` 約 618 個指令與 32 個 IMMA、`x_q6k_gemm` 1311 個與 64 個
      （以前 1007 個加 128 個 IMMA）；一個項目由一個 warp 做。以每個排程器每時脈發一個指令、每個 IMMA 約佔它的張量核心
      16 時脈估計：每個排程器一個項目的指令發射約 618／1311 時脈，張量核心約 512／1024 時脈，所以兩個都受指令發射限制。
      換成每個 SM（4 個排程器同時做不同的項目）是約 155／328 時脈，也就是張量核心效率的上限約 0.83／0.78；這個上限本身
      比穩定版的 526／767 快，跟上面的比較用同一個單位。這也是估計。
      **數位流量**（估計，待 RTX 5090 實測）：一個 warp 項目從數位暫存區讀 8 欄的 B 片段，`x_q4k_gemm` 要的是 8 KB
      （nvcc 13.5 的 sm_120 機器碼裡每個 lane 16 個 `LDG.E.128`），`x_q6k_gemm` 8 KB 加 1 KB 的零點項（48 個）。
      但 L2 以 32 位元組的 sector 搬：一個數位槽是 16 列、每列 80 位元組，偶數列的 64 個數位位元組跨 2 個 sector、
      奇數列（80r 除以 32 餘 16）跨 3 個，16 列合起來就是槽的全部 40 個 sector（填充位元組裡的和、步長、Q6_K 的零點項
      也在這些 sector 裡）。所以兩個型別一個項目從 L2 搬的都是 8 個槽，10240 位元組；下面的數字都以 sector 計。
      分段數 ks＝4 時一個 CTA 的 4 個 warp 做同一組、同一個欄區塊、不相交的超區塊段，讀的位元組互不相同；
      讀同一個欄區塊的其他 CTA 做別的組、大多在別的 SM 上，所以每個項目的數位都從 L2 讀。ks＝1、2 時讀同一段的
      4／ks 個 warp 讀同樣的位元組，可能在 L1 命中（沒有保證）。以前的分段選擇只看路徑長，對 8B 的四種形狀
      （T＝128、C＝510）全部選 ks＝4：512 個 token 的 prefill 從 L2 送到 SM 約 1.1 TB（Q4_K 約 0.96 TB、Q6_K 約 0.16 TB）。
      除了數位，每個 warp 項目還要用 `cp.async.cg`（略過 L1）把自己的權重區塊複製進共用記憶體：Q4_K 2304 位元組、
      Q6_K 3360 位元組，和 ks 無關（同一個 CTA 的其他 warp 不讀這些位元組，同一個組的其他欄區塊在別的 SM 上）。
      所以權重也從 L2 送到 SM 64 次，約 0.27 TB，和穩定版從 DRAM 讀的量相同。
      現在 `llm/experimental/engine/llm_x_gemm_plan.h` 把數位與權重的 L2 時間都算進項目的成本（假設 L2 到 SM 每個 SM 每時脈 16 位元組，約 6.6 TB/s；
      RTX 5090 的 L2 頻寬沒有公開，這是假設），並且以最忙的 SM 的工作量比較分段數（grid 小於 C 時，不同的分段數放在一個 SM 上的
      CTA 數不同）。T＝128 時 Q4_K 四種形狀都選 ks＝1，Q6_K 選 ks＝1（N 1024）或 2（`ffn_down`）；T 小於 128（短提示、長提示的
      最後一段）時選擇會變，例如 Q4_K 的 k/v（N 1024）在 T＝4–16 選 ks＝4、T＝17–40 選 2、T＝41 起選 1（`test_x_gemm_plan` 檢查 T＝128
      與幾個較短的 T，並對 T＝1–128 全部和自己的模型副本比）。
      換成每個 SM：效率 0.45 時 Q4_K 每 284 時脈讀 2560 位元組數位加 2304 位元組權重（4864，約 17.1 位元組／時脈，超過假設的 16：
      在這個假設下項目的成本是 L2 的 304 時脈，不是張量核心的 284；ks＝2 時 7424、約 26，ks＝4 時 12544、約 44），
      Q6_K 每 569 時脈讀 5120 加 3360（8480，約 14.9；ks＝4 時 13600、約 24，超過假設的 16）。
      數位 L1 命中時約 0.32 TB、不命中時約 1.12 TB，加上權重，L2 到 SM 的總量約 0.58 TB（命中）到 1.38 TB（不命中）。
      （上一版以請求的位元組計，寫成 0.53–1.18 TB；再上一版只算數位、選 Q4_K ks＝2、Q6_K ks＝4，加上權重是約 0.79–1.18 TB，
      那一版寫的 3.5–6 TB/s 漏了權重。）
      和穩定版每 8 欄讀一次權重的路徑比（權重從 DRAM 讀 64 次，約 0.27 TB，1.79 TB/s 下約 149 ms，理想值），
      多欄核心的線性層要比它快，L2 持續送到 SM 的頻寬要高於約 3.9 TB/s（0.58 TB）到 9.3 TB/s（1.38 TB）；做到上面 87 ms
      的低端要約 6.7–15.9 TB/s。在假設的 6.6 TB/s 下，光是 L2 流量就要約 88 ms（命中）到 210 ms（不命中）：命中時也已經比
      87 ms 的張量核心低端長，不命中時線性層比穩定版的理想值還慢。所以範圍的低端是沒有增益，Q4_K 和 Q6_K 都一樣。
      `LLM_EXT_MV_KS=1|2|4` 固定分段數，可以在卡上直接比。其他沒算進去的：L2 是否留住一個權重區塊（同一組的 16 個單位
      在相鄰的 CTA，大多同時執行，但沒有保證；沒留住時權重要從 DRAM 多讀幾次）、每欄的整數收尾，以及 `x_xquant`：
      每次多欄發射前面都有自己的一次（同一個 x 的 q、k、v 也各量化一次），讀 T·K·4 位元組的 x、寫 T·(K/256)·1280 位元組的數位。
      8B 的形狀、512 個 token 的提示是每層每段 7 次、共 896 次多出來的發射，約 3.2 GB 的數位寫入加約 2.6 GB 的 x 讀取
      （一次發射寫的數位最多約 9 MB，大多留在 L2，接著被多欄核心讀）；估計是幾 ms 以內，只有 `LLM_EXT_X_GEMM=1` 的路徑要付，
      待 RTX 5090 實測。量法（待 RTX 5090 實測）：`ncu` 看 `x_q4k_gemm`／`x_q6k_gemm` 的 L2 到 SM 流量與 L1 命中率
      （`lts__t_bytes.sum`、`l1tex__t_sector_hit_rate.pct`）與張量核心使用率，`LLM_EXT_MV_KS` 設 1、2、4 各量一次
      `prefill` 時間。
      `T > 1` 時注意力仍然一列一列發射（`attention_decode_gqa_rows` 的退路），可能成為下一個瓶頸。
      T＝2、3（推測解碼的驗證步、提示最後幾欄）不交給多欄核心：轉接函式改跑穩定版 `q4k_gemv2r`／`q4k_gemvc3r`、
      `q6k_gemv2r`／`q6k_gemvc3r`（多欄核心一個單位一律算 8 欄，T＝2 時 3/4 白做；解碼也保持穩定版的數值）。要比較時設
      `LLM_EXT_X_GEMM_SMALL=1` 讓它們也走多欄核心，量推測解碼的驗證步時間與接受率（待 RTX 5090 實測）。
   7. `KUDA_B1_PDL=1`（轉接層的變數，不屬於 `LLM_X5090`；要和第 4 項的 `LLM_EXT_X_MV=1` 一起開，只有 C 版轉接層看它，
      `KUDA_CUDA_IMPL=rust` 忽略它）。C 版轉接層在 `kuModuleGetFunction` 時記下 `x_q4k_mv`、`x_q6k_mv` 兩個把手，之後發射它們改用
      `cuLaunchKernelEx` 加 `CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION`（programmatic dependent launch，同樣排在預設 stream）。
      兩個核心本來就在 `griddepcontrol.wait` 之前先發出權重的 `cp.async`、之後才讀 x 與寫結果（`x_mv_ring.h`），
      沒有這個屬性時那些指令沒有作用。其他核心（穩定版的、`x_attn_split`、`x_q*k_gemm`）一律照舊發射，所以它們後面的核心照舊完整排隊。
      權重在等待之前讀，所以前一個核心不可以寫權重：屬性要等第一個同步點（讀回、`kuCtxSynchronize`、`kuStreamSynchronize`）之後才用，
      `kuModuleLoad` 與每次發射 `k3_prepack`（上游 `llm.c` 唯一寫權重的核心）之後再等下一個同步點；
      帶屬性的發射失敗時改用一般發射；一般發射成功就當成驅動不接受這個屬性（不論錯誤碼：`CUDA_ERROR_NOT_SUPPORTED`、
      `CUDA_ERROR_INVALID_VALUE` 等），同一個 context 不再試；一般發射也失敗時回報那個錯誤，屬性照舊。`<cuda.h>` 的說明沒有寫
      預設 stream（legacy）不能用這個屬性，但在那裡的實際行為沒有驗證過。
      **讀時間之前先看 stderr**：每個 context 第一次真的帶屬性發射時，轉接層印一行
      `kuda_b1：KUDA_B1_PDL：驅動接受 programmatic 屬性，…`；被拒絕時印
      `kuda_b1：KUDA_B1_PDL：驅動不接受 programmatic 屬性（錯誤碼 N），這個 context 改用一般發射`。
      `KUDA_B1_PDL=1` 的那次執行兩行都沒有，就是屬性沒有用上（例如 `LLM_EXT_X_MV` 沒開）；只有第二行時，0 與 1 的時間相同不代表沒有增益，
      而是 PDL 沒有啟用。`KUDA_B1_PDL` 只有值是 `1` 時才開。
      空發射也要等：hook 會用 N＝0 發射一次 `x_q4k_mv`（`q4q6k_gemv3r` 的第三次與 `q6k_gemvr` 的 split-K），這個 grid
      也帶屬性，下一個一般發射的核心只排在它之後。所以兩個核心在 N＝0 時先執行 `griddepcontrol.wait` 再結束；
      以前是直接結束，那樣下一個核心可能在前一個 `x_q6k_mv` 寫完 y 之前開始。
      主機上檢查過的（假驅動與機器碼，不是顯卡）：B1 自檢的單元測試 [8]（只有那兩個把手帶屬性、同步點前不帶、`k3_prepack`
      與 `kuModuleLoad` 之後不帶、被拒絕時退回、沒設變數時從不帶）、[9]（`kuModuleUnload` 與 `kuCtxDestroy` 清掉把手表、
      一般錯誤不算拒絕、其他錯誤碼的拒絕、拒絕後新的 context 再試、`KUDA_B1_PDL=0` 是關、stderr 的兩行各印幾次）與 [4] 裡 PDL 的八個反向驗證；
      `sh llm/scripts/host/pdl_sass_check.sh`（需要 nvcc 與 cuobjdump）用 nvcc 13.5 的 sm_120 機器碼確認兩個核心從入口沿控制流
      每一條沒有經過 `ACQBULK`（`griddepcontrol.wait`）的路上，存取全域記憶體的只有從全域到共享的非同步複製（`LDGSTS`，
      沒有 `REDG`、`UBLKCP.G.S` 這類寫入），而且個數等於預期的權重複製個數（`x_q4k_mv` 10 個、`x_q6k_mv` 14 個；
      機器碼分不出來源，個數是唯一的區分：x 的複製移到等待之前會多 2 個而不通過，個數不變的調換看不出來），
      也沒有 `EXIT`／`RET`（N＝0 的路先 `ACQBULK` 再 `EXIT`）；`--selftest` 用手寫的機器碼確認這個檢查抓得到提早結束、跳過等待等違規。
      估計（不是量測，待 RTX 5090 實測）：每個 token 約 130–160 次 `x_q*k_mv` 發射，前一個多半是穩定版核心
      （`add_rms`、rope、注意力、`silu_mul`），它們不提早觸發，只有完成後的記憶體排清與發射處理能和權重預取重疊，
      每次約 0.4–1.0 µs：P＝512 的解碼每個 token 約省 0.06–0.18 ms（4.2–5.6 ms 的 1–4%），也可能沒有增益。
      量法：同一個模型、`LLM_EXT_X_MV=1`，`KUDA_B1_PDL` 設 0 與 1 各跑 `--bench`，再用 `nsys` 看兩個核心之間的空隙；
      `--selftest` 的數字與貪婪 `--gen-ids` 的 token 必須和沒設時完全相同（屬性不改變計算，只改變排隊）。
   第 4、5、6 項的 token 和穩定版不同時，先看差在 logits 很接近的位置（`llm_x ce --check` 與 `xmv`／`xattn` 的容許值），
   再決定是不是錯。哪一項變慢就把它的變數設成 `0`，其他照開。
4. 全部一起：`LLM_X5090=1`，再跑一次第 3 步的三件事，以及 `llm_server`（加 `LLM_X5090=1`）的服務測試。發射統計只有
   `llm` 印得出來：統計在 `llm_free` 時印出，`llm_server` 從不呼叫它，所以伺服器不要加 `LLM_EXT_CENSUS`。

| 項目 | 命令 | 結果 |
|---|---|---|
| 實驗版 `--selftest`（不設 `LLM_X5090`）和穩定版相同 | A/B 第 2 步 | 待 RTX 5090 實測 |
| 取樣生成每個 token 的時間，穩定版 vs 實驗版 | A/B 第 2 步 | 待 RTX 5090 實測 |
| 各部分的 token 一致與每秒 token 數 | A/B 第 3 步 | 待 RTX 5090 實測 |
| `LLM_X5090=1` 全開 | A/B 第 4 步 | 待 RTX 5090 實測 |
| `LLM_EXT_X_GEMM=1`：512 個 token 的 prefill 時間、發射統計的 T＝128、`x_q4k_gemm` 的張量核心使用率 | A/B 第 3 步第 6 項 | 待 RTX 5090 實測 |
| `x_q4k_gemm` 對 `q4k_gemvc8r`、`x_q6k_gemm` 對 `q6k_gemvc8r`：每個權重型別各自快還是慢（估計 Q6_K 可能比較慢） | A/B 第 3 步第 6 項（`ncu`） | 待 RTX 5090 實測 |
| `LLM_EXT_X_GEMM_SMALL=1`：推測解碼驗證步（T＝2、3）的時間與接受率 | A/B 第 3 步第 6 項 | 待 RTX 5090 實測 |
| `KUDA_B1_PDL=1`：token 與 `--selftest` 和沒設時相同、P＝512 每個 token 的時間、`nsys` 的發射空隙 | A/B 第 3 步第 7 項 | 待 RTX 5090 實測 |

**主機上量到的取樣成本（不是顯卡的結果）。** 在這台主機（4 個 CPU，和別的工作共用）上，以 C 轉接層連結
`llm/experimental/rust/kuda-cuda/tests/fake/null_cuda.c` 的空驅動（核心什麼都不做），合成的 32 層模型
（`llm --synth`，嵌入 512、詞彙 128256），`LLM_PHASE=1` 印出的（生成總時間 − prefill）除以 128 個 token，每種設定 5 次的中位數。
空驅動不寫讀回的緩衝區（logits 多半是 0，全部相同）：

| 設定 | 穩定版 | 實驗版（快速取樣器） | 實驗版加 `LLM_EXT_SAMPLER=stable` |
|---|---|---|---|
| 貪婪 | 0.012 ms／token | 0.012 ms | 0.012 ms |
| `--temp 0.7 --top-p 0.9` | 13.93 ms（最小 13.36） | 1.99 ms（最小 1.96） | 14.04 ms |
| `--temp 0.7 --top-k 40` | 12.70 ms（最小 12.27） | 0.72 ms（最小 0.71） | 13.17 ms |

貪婪時引擎自己在主機上的時間（32 層、每個 token 約 251 次發射）約 0.012 ms／token，兩個引擎相同（`PHASE` 的解析度換算下來是
±0.001 ms；掛鉤沒有工作時只多一次旗標判斷）。取樣時主機的時間幾乎都在取樣器。真卡上整個 token 的時間另外加上核心與讀回
logits 的時間，待 RTX 5090 實測。完整的命令與另一組（`NULL_CUDA_FILL=3`：讀回的 logits 換成固定的隨機值，穩定版 top_p
20.82 ms、實驗版 2.63 ms）見 [llm/experimental/README.md](../../../llm/experimental/README.md) 4.8。

### 檢查清單

上機時照順序填。「結果」欄留給真機的結果。

| # | 步驟 | 指令 | 要看什麼 | 結果 |
|---|---|---|---|---|
| 0 | 主機閘門（出發前） | `EWOKOS_SYS=<主倉庫>/system sh llm/scripts/check_host.sh` | `結果：全部通過` | |
| 1 | 工具鏈 | `nvcc --version` | 12.8 以上 | |
| 2 | 試編核心 | `sh kuda/scripts/build_cubins_sm120.sh` | 結束碼 0；摘要「必備核心：通過 14、失敗 0」 | |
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
| 14 | 實驗版引擎建置 | `LLM_ENGINE=ext OUT_DIR="$(pwd)/llm/build/linux_5090_ext" sh llm/scripts/build_linux_5090.sh` | 結束碼 0；訊息有 `== 引擎：ext`；產生 `llm` 與 `llm_server` | |
| 15 | 實驗版、不設 `LLM_X5090` | 步驟 6 的 A/B 第 2 步 | `--selftest` 的數字與兩個 `ids:` 和穩定版完全相同；取樣器呼叫的統計；取樣生成每個 token 的時間（`LLM_PHASE=1`） | |
| 16 | 一次開一部分 | 步驟 6 的 A/B 第 3 步 | 每一部分的 token、自檢數字、每秒 token 數 | |
| 17 | `LLM_X5090=1` | 步驟 6 的 A/B 第 4 步 | 載入那一行的「已登記的取代」「拒絕」；`LLM_EXT_CENSUS=1` 的發射統計（用 `llm`；`llm_server` 印不出來）裡真的執行了哪些 `x_` 核心；token、自檢數字、每秒 token 數；`llm_server` 能回應 | |

必備核心的個數 14 是 `kernels.manifest` 的 `required` 行數（合併上游 `f79e78c` 之後；之前是 13，多的是 `rms_add.cu`，原因見下一節）。

## `kernels.manifest`：核心的分組

`kuda/scripts/kernels.manifest` 一行一個核心檔：`<分組> <檔名.cu> [相依檔...]`。分組決定這個檔在 sm_120 上
編不過時的後果：

| 分組（試編摘要裡的名稱） | 是什麼 | 編不過時 |
|---|---|---|
| `required`（必備） | `llm.c` 用 `CHECK(kuModuleGetFunction(...))` 取用，每個模型都要；另加一個例外 `rms_add.cu`（見下面）；目前 14 個檔 | 合併也失敗時建置失敗（結束碼 1），不產生 `ops.cubin`。只有這一組會擋下建置 |
| `optional`（加速） | `llm.c` 選用表裡的核心（少了退回較慢的路徑），或只有某些架構載入時要的核心（註解寫明架構，例如 `gelu.cu` 是 gemma4 要的） | 從 `ops.cubin` 拿掉再合併，結束碼 0；需要它的架構無法載入 |
| `other`（其他） | `ops_all.cu` 裡有、llm 用不到 | 同樣拿掉，結束碼 0 |
| `gpu`（純 GPU） | `ops/gpu/` 的純 GPU 效能核心 | 不進 `ops.cubin`，只影響 `ops_full.cubin` |

`rms_add.cu` 是 `llm.c` 從選用表取用的，照理是 `optional`，但列在 `required`：`rms_add`、`rms_add_scale`、
`rms_add_scale_norm` 三個融合核心都缺時，引擎最後的退路在輸出與殘差是同一塊記憶體時會蓋掉殘差，gemma4 的層尾正是
這樣呼叫，於是 gemma4 照樣載入、卻算出錯的 logits（上游 `llm.c` 的行為；在 CPU 模擬器上把三個核心都從模組拿掉時
重現過，只拿掉後兩個時不會）。所以 `rms_add.cu` 在 sm_120 上編不過時，建置以結束碼 1 停下。

合併成 `ops.cubin` 的彙總檔照抄 `kuda/scripts/ops_all.cu` 的條件編譯：`q4_0_gemv.cu` 在 `#ifdef KUDACC_PORTABLE`
裡，nvcc 不定義它，所以它不在 sm_120 的 `ops.cubin` 裡（和上游自己的 nvcc 建置相同），只單獨試編。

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
`kuModuleLoad` 轉呼叫 `cuModuleLoad`，轉接層自己不保存核心表，所以沒有 CPU 模擬器那種每個模組的核心數上限（`KUDA_MAX_KERNELS`，合併 `f79e78c` 之後是 128）。
實驗層的 `ops_x.cubin` 也是這樣，以第二個模組載入同一個 context。

**719 的處理。**
上游引擎的 `CHECK()` 把 `KUDA_ERROR_LAUNCH_FAILED`（719）當成 Orin（GA10B）上信號同步的假逾時：印一行
`(advisory #N, continuing)` 之後繼續跑。官方驅動的 719 意思不同：核心真的出錯了，context 已經失效，之後每個呼叫都會失敗。
照原樣交給引擎的話，引擎會帶著失效的 context 一直跑下去。所以轉接層把驅動回報的 719 改成 `KUDA_ERROR_UNKNOWN`（999），
引擎的 `CHECK()` 就印出錯誤並停下；`kuGetErrorString` 對這個 999 回傳的文字寫明原本是 719。重新建立 context 之後重新開始。
其他錯誤碼都原樣轉交。RTX 5090 回報核心錯誤時用 719 還是別的碼（例如 700），未在 RTX 5090 上驗證。

**合併上游之後新加的三個函式。**
`kuCtxSynchronize` 轉給 `cuCtxSynchronize`；`kuFuncGetAttribute` 轉給 `cuFuncGetAttribute`；
`kuOccupancyMaxActiveBlocksPerMultiprocessor` 轉給同名的官方函式。轉接層自己只擋空指標、空的函式把手與 `blockSize <= 0`；
不認得的屬性、失效的把手、過大的區塊都交給驅動，驅動的回答原樣傳回。屬性的編號在編譯時對兩邊的標頭各檢查一次
（`kuda.h` 與 `<cuda.h>`）。引擎用 `KU_FUNC_ATTRIBUTE_NUM_REGS` 決定一種 Q4_K GEMV（`q4k_gemvr`）的區塊大小
（每個執行緒的暫存器不超過 64 個時用 256 個執行緒，否則 512），用 occupancy 決定 `attention_decode_gqa3` 與
`attention_decode_gqa3_hd64` 每個區塊最多幾個 warp；`kuCtxSynchronize` 只在除錯變數 `LLM_DBG` 的路徑上。

## 檔案

路徑相對於 `projects/`。

| 檔案 | 用途 |
|---|---|
| `kuda/backends/cuda_driver_b1/kuda_cuda.c` | 轉接層：24 個 `ku*` 函式，含跨執行緒綁定 context、單一 stream 與 719 改碼的策略 |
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
  合併上游 `f79e78c` 之後改用新巨集的有 7 處：模擬器標頭 `kuda_sim.h` 的引入、`kuda_setup()` 裡 `LLM_SIM_OPS=1`
  載入描述表模組的分支、`k_scale`、`g4_ple_prepare` 的兩處（每層嵌入列在主機上反量化，或上傳後用核心反量化）、
  `kv_alloc` 裡那個上傳用的暫存緩衝區，以及載入模型時對 gemma4 的核心檢查（不一起改的話，真顯卡建置會跳過這個檢查，
  載入缺核心的 gemma4 之後當掉）。只寫 `LLM_HOST` 的話，這些地方在真顯卡建置裡會直接讀寫裝置指標，或連結不起來。

這是 fork 唯一改動的引擎內容。fork 以前另外照上游原文移植的兩個修正（`weights_bind()` 補上 gemma4 專用的四個權重槽的
配置；`generate_ids()` 在 `tok_is_spm(E.tok)` 之前的 `E.tok` 空指標防護）已經在上游 `f79e78c` 裡。本機自檢 [8] 照舊是前者的
回歸測試（少了它，非 gemma4 的模型在主機建置的 `weights_upload` 會記憶體區段錯誤）。

本機自檢 [5] 檢查拆分；合併上游之後也要通過，確認修改還在。

沒有動到：EwokOS 核心、libkuda 的核心（`kuda/libs/kuda/src/`）、Orin 與 Adreno 的既有檔案。

**上游的主機腳本。** `llm/scripts/run_sim_selftest.sh`、`build_host_server.sh` 與上游新加的 `build_host_llm.sh` 是上游的檔，沒有改。
合併 `f79e78c` 之前，在 Linux、gcc 13 上試過 `run_sim_selftest.sh`，編不過（`backend_orin.c`、`ga10b.c` 的錯誤，以及
`-std=c99` 下看不到 `clock_gettime`、`off_t`）。合併之後，在這台主機上用 hardwares 子模組的機器 BSP 試過上游的
`build_host_llm.sh`：它把 `ops/fence.cu` 一起編，gcc 在連結時找不到 `__threadfence`、`__syncthreads`，clang 在編譯時就失敗
（應回報上游）。合併之後沒有重試 `run_sim_selftest.sh` 與 `build_host_server.sh`。fork 的 CPU 模擬建置改走
`llm/scripts/host/targets.sh`（它不收 `fence.cu`），模擬器載入核心檔的實作在
`kuda/backends/sim_host/`（見 [kuda/backends/README.md](../README.md)）；模擬自我測試用 `llm/scripts/host/selftest_sim.sh`。

## 本機自檢

```sh
EWOKOS_SYS=<主倉庫>/system sh kuda/backends/cuda_driver_b1/tests/run_selfcheck.sh
```

不需要顯卡與 CUDA。用的是 `tests/mock_cuda/` 的假標頭與假驅動，所以它能證明的是「轉接層自己前後一致、行為符合設計」，
不能證明和真的 CUDA 完全相容。腳本也處理 macOS 的 `nm` 格式，但這一版只在 Linux 上跑過。

在這份樹上的結果（合併上游 `f79e78c` 之後，經由主機閘門的 b1 項在 Linux 上執行；gcc 13 與 clang 18 相同，沒有 `system/` 那一列用 `cc`）：

| 情況 | 最後一行 | 結束碼 |
|---|---|---|
| 有主倉庫的 `system/` | `共 61 項：通過 61、失敗 0` | 0 |
| 沒有 `system/` | `共 55 項：通過 55、失敗 0`，另有 4 行「略過」 | 0 |

各段檢查什麼：

| 段落 | 檢查 | 沒有 `system/` 時 |
|---|---|---|
| [1] 編譯 | `kuda_cuda.c`、`cuda_bridge.c`、`mock_cuda.c`、`test_kuda_cuda.c` 在 `-Wall -Wextra -Werror` 下無警告 | 照跑 |
| [2] 符號 | 「使用端」＝`llm/scripts/host/targets.sh` 的原始檔清單：`ENGINE TOK GGUF CLI SERVER`，加上 targets.sh 定義的每個實驗元件 `SRC_X_*`（目前 `X_CLI X_ENGINE X_SPEED`，以及照慣例找到的實驗模組 `X_MODS` 與模組工具 `X_MOD_TOOLS`；只給模擬器的 `X_KERNELS_SIM` 除外），以真顯卡設定編譯後的未定義 `ku*` 符號。通過條件：用到的都由轉接層提供，轉接層提供的都是 `kuda.h` 宣告的函式。不寫死個數。另有兩個反向驗證與一個正向驗證 | `CLI`、`SERVER` 略過（各一行「略過」），其他照跑 |
| [3] 單元測試 | 對假驅動的單元測試，含跨執行緒自動綁定 context、重建 context、讀回順序、三個合併後新加的函式（沒有 context、參數錯誤、不認得的屬性、過大的區塊）、719 之後 context 失效 | 照跑 |
| [4] 反向驗證 | 故意拿掉跨執行緒綁定、故意把發射排到別條 stream、`kuCtxSynchronize` 不轉交驅動、`kuFuncGetAttribute` 轉交錯的屬性、occupancy 轉交錯的區塊大小、719 原樣交給引擎、`KUDA_B1_PDL=1` 的屬性不看允許清單、不等同步點、`kuModuleUnload` 或 `kuCtxDestroy` 不清把手表、拒絕延續到新的 context、`KUDA_B1_PDL=0` 也開啟、一般錯誤當成拒絕、只把 801 當成拒絕，測試都必須失敗 | 照跑 |
| [5] `llm.c` 的開關 | 模擬建置預設「裝置指標即主機指標」；真顯卡建置編進去的引擎程式碼與板端相同；`k_scale` 與 gemma4 檢查的分支；兩個巨集同時定義會報錯；真顯卡模式下 `-Werror` 無警告 | 照跑 |
| [6] 連結 | 用 `build_linux_5090.sh` 對假驅動連結出 `llm` 與 `llm_server`；`llm` 能啟動並印出用法 | 略過（一行「略過」，少 2 項） |
| [7] 核心試編腳本 | 用 `tests/fake_nvcc.sh` 跑 `build_cubins_sm120.sh` 的各種情況（見下） | 照跑 |
| [8] 煙霧測試 | 真顯卡建置的引擎在假驅動上能載入並執行；驅動回報 719 之後引擎會停下（見下） | 判定規則照跑；需要 [6] 的 `llm` 的四次執行略過（一行「略過」，少 4 項） |

這些數字的來源：

- [2]：`轉接層定義 24 個 ku* 符號，都是 kuda.h 宣告的函式（共 60 個）；使用端（ENGINE TOK GGUF CLI SERVER X_CLI X_ENGINE X_MODS X_MOD_TOOLS X_SPEED）用到的 24 個都有提供`。
  `X_MODS` 與 `X_MOD_TOOLS` 目前是 `formula`、`ceql` 兩個模組與工具 `fnetc`，它們不呼叫任何 `ku*` 函式。
  合併上游 `f79e78c` 之前是 21 與 46；多的三個（`kuCtxSynchronize`、`kuFuncGetAttribute`、
  `kuOccupancyMaxActiveBlocksPerMultiprocessor`）是合併後的引擎要的。
- [3]：`單元測試全部通過（共 337 項檢查，失敗 0 項）`（gcc，`sh llm/scripts/check_host.sh --only b1`）。

**[7] 的內容。** 預期值都從樹上算出來，不寫死：

- 全部編得過：結束碼 0，產生 `ops.cubin` 與 `ops_full.cubin`；彙總檔的核心檔數依 `ops_all.cu` 與清單算出（這份樹是 53 個，數的是 `#include` 行，含被條件編譯擋掉的 `q4_0_gemv.cu`），不含 `ops/gpu/`；彙總檔裡每個核心檔都在和 `ops_all.cu` 相同的條件編譯之下（這份樹有 7 個檔在條件編譯裡），另有拿掉條件編譯的對照組。
- 清單規則：`kernels.manifest` 涵蓋 `ops/` 的每個核心檔（有未分類的檔就**故意判失敗**，並印出怎麼分類）；
  `FALLBACK_MANIFEST` 和清單逐行一致（這份樹是 56 行）；`llm.c` 用 `CHECK` 取用的每個核心（這份樹是 14 個）都定義在
  `required` 組的檔裡，另有一個把 `q6k_row.cu` 降成 `optional` 的反向驗證；`rms_add.cu` 編不過時結束碼 1、不產生 `ops.cubin`。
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
`寬鬆模式下真顯卡建置的引擎能載入並執行（結束碼 1，走過 56 個檢查段落，selftest: 1084 passed, 454 failed；mock: 806610 no-op launches, max 7053 between syncs）`
——這些數字只說明它跑完了，沒有其他意義。

再一次執行檢查 719：假驅動讓第 200 次發射回報 `CUDA_ERROR_LAUNCH_FAILED`（719），之後那個 context 上的每個呼叫都回報 719
（`MOCK_CUDA_STICKY_719_AT=200`，模仿官方驅動在核心出錯後的行為）。引擎必須自己以非零結束碼停下、印出指出 719 的
`CHECK` 錯誤行，而且不能印 `(advisory #N, continuing)`。在這份樹上是
`假驅動讓第 200 次發射回報 719（context 失效）時，引擎在第一個失敗的 CHECK 停下（結束碼 1）`。原因見下面的「719 的處理」。

| 環境變數 | 預設 | 作用 |
|---|---|---|
| `EWOKOS_SYS` | projects 旁邊的 `system/` | 主倉庫的 `system/`；找不到時 [2] 的 CLI 與 SERVER、[6]、[8] 的執行略過，不算失敗 |
| `CC` | `cc` | C 編譯器 |
| `OUT_DIR` | 用 `mktemp` 建的暫存目錄 | 所有產物的位置；沒指定時全部通過就刪掉，有失敗就保留並印出位置 |
| `SMOKE_TIMEOUT` | `900` | [8] 每次 `llm --selftest` 的秒數上限（有 `timeout` 指令時才有作用） |
| `SMOKE_STICKY_TIMEOUT` | `300` | [8] 那次 719 執行的秒數上限（沒有改碼時引擎會一直跑下去） |

結束碼：全部通過 0，有失敗 1。

以前另外做過、但沒有放進腳本的檢查（在第一個版本上做的，這一版沒有重做）：

- 單元測試在 ThreadSanitizer 與 AddressSanitizer 下沒有回報問題。
- `cuda_bridge.c` 對真的 `cuda.h`（CUDA 12.9.79 與 13.5.37，取自 NVIDIA 在 PyPI 發佈的 `nvidia-cuda-runtime` 套件）做語法檢查，兩版都通過。
- `kuda.h` 裡的常數數值與這兩版真標頭逐一比對，當時全部相同。之後上游加了 graph 的常數，現在 `kuda.h` 有 72 個
  `KUDA_ERROR_*`／`KU_*` 常數，和 nvcc 13.5 的 `cuda.h` 比，70 個相同、2 個不同：`KUDA_ERROR_GRAPH_EXEC_UPDATE_FAILURE`
  是 902（CUDA 是 910，902 在 CUDA 是 `CUDA_ERROR_STREAM_CAPTURE_MERGE`），`KU_GRAPH_NODE_TYPE_EMPTY` 是 1（CUDA 是 5）。
  B1 的 24 個函式、`llm.c` 與實驗層都沒有用到這兩個名稱（錯誤文字由 `cuGetErrorString` 取得），所以現在執行時沒有影響；
  要在轉接層用 graph 或多處理錯誤碼時，不能假設 `kuda.h` 的值等於 CUDA 的值。`kuda.h` 是上游的檔，不改；這項比對沒有自動化。

在這一版重新確認過的：核心名稱不會被 C++ 改編。`kuda/libs/kuda/ops/` 的每個 `.cu` 檔都有 `extern "C"`，
既有的 `kuda/cubin/ops.cubin`（sm_87）裡是 `q4k_gemv` 這樣的原名，沒有 `_Z` 開頭的改編名稱。

## 待真機驗證

這些在沒有 RTX 5090 的機器上無法確認：

1. **核心在 sm_120 上跑得多快**。編譯這一半已經有答案：nvcc 13.5.79 執行 `build_cubins_sm120.sh` 結束碼 0，必備 14、加速 32、
   其他 7、純 GPU 3 個檔與實驗模組的 12 個檔全部通過，`ops.cubin` 有 89 個核心、`ops_x.cubin` 有 12 個（`. <CUDA 環境>; sh kuda/scripts/build_cubins_sm120.sh`，
   約 132 秒；核心數用 `cuobjdump -res-usage <檔> | grep -c Function` 數）。但是反組譯顯示 sm_120 沒有原生的 `u4.s4` 矩陣指令：
   ptxas 把 `mma.sync.aligned.m16n8k64` 的 4 位元形式換成呼叫一段用 `U8.S8` 指令做的副程式。`q4k_gemvr` 每處理一個
   256 權重的區塊要呼叫它 8 次，所以 Q4_K 在這張卡上會比照 Orin 推算的慢；`q6k_gemv.cu` 的 8 位元形式是原生的。慢多少待 RTX 5090 實測。
2. **各 `.cu` 檔能不能單獨編譯**：能，見第 1 點（nvcc 13.5.79）。別的 CUDA 版本沒有試過。
3. **連結 `libcuda`**。預設的搜尋路徑是 `$CUDA_HOME/lib64/stubs` 與 `$CUDA_HOME/lib64`，實際位置依發行版而不同。
4. **真的驅動的行為是否和假驅動模擬的一致**：預設 stream 上的同步複製是否確實等到先前的發射完成；跨執行緒 `cuCtxSetCurrent` 之後是否一切正常；
   核心出錯時回報的是不是 719（轉接層只改 719，見「719 的處理」）。
5. **推論結果是否正確**。步驟 3 的對拍會回答。特別要看的：
   - 數值：`iq_common.h`、`idx_scores.cu`、`route_topk.cu` 宣稱和主機的計算順序逐位元相同，但 nvcc 預設 `--fmad=true`（把乘加合併成 FMA），
     裝置的 `expf`、`powf`、`cosf`、`sinf` 也和主機的 libm 不同，所以貪婪解碼的 token 或自檢裡的精確比對在 sm_120 上可能不同。
   - 主機模擬器沒有檢查到的核心：`rms_rope_qk`、`rms_rope_qkv`、`gemv_f32_gelu`、`attention_decode_gqa2w`、`attention_decode_gqa3_hd64`
     沒有 C 對應版本，模擬自我測試的兩種模式都沒有跑到它們（描述表模式裡沒有；補齊模式把它們從模組拿掉），真卡上的引擎卻會用。
   - 上游的程式（讀程式碼看到的，沒有在任何地方執行過）：`attention_decode_gqa3_hd64` 在指標沒有對齊時直接返回、不寫 `out[]`；
     `q5k_gemv.cu` 的 nvcc 路徑以 `uint4` 讀 176 位元組的區塊，假設權重的起點 16 位元組對齊（`cuMemAlloc` 的新配置成立，權重若是從大塊裡切出來就要看位移）。
6. **實驗層**：`ops_x.cubin` 能不能用真的 nvcc 編出來；`llm_x selftest` 與 `llm_x ce --check` 在真卡上的結果。步驟 4 會回答。
7. **區塊大小與暫存器**。合併後的引擎在載入時依裝置與核心挑區塊大小：`launch_block_max` 取裝置的 `MAX_THREADS_PER_BLOCK`；
   `q4k_gemvr` 每個執行緒的暫存器不超過 64 個時用 256 個執行緒，否則 512；`attention_decode_gqa3` 從 19 個 warp 往下、
   `attention_decode_gqa3_hd64` 從 24 個 warp 每次減 4，找 occupancy 回答至少 1 個區塊的大小（找不到就拒絕載入，
   `llm: GQA has no legal block size`）。待確認：官方驅動對超過限制的區塊大小是回答 0 個區塊（libkuda 與假驅動這樣做），還是回錯誤碼
   （引擎用 `CHECK` 包住，錯誤碼會讓載入停下）；沒有 occupancy 查詢的大區塊發射（`argmax_f32` 1024 個執行緒、`attention_decode_gqa`
   在 hd=256 時 768 個執行緒）在 sm_120 的暫存器用量下會不會以資源不足失敗。nvcc 13.5.79 編出來的暫存器數（`cuobjdump -res-usage`）：
   `q4k_gemvr` 66（所以引擎會用 512 個執行緒）、`q6k_gemvr` 70、`attention_decode_gqa3` 72、`attention_decode_gqa3_hd64` 64、
   `attention_decode_gqa` 64、`argmax_f32` 40。以每個 SM 65536 個暫存器算，上面兩種大區塊都放得下（計算，沒有執行過）。
8. **速度**。核心的區塊大小等常數是針對 Orin 的 GA10B 調的（例如 `llm.c` 的 `gemv_warp_cap`，合併後預設 512，可用環境變數
   `KUDA_GEMV_WARPS` 在 16 到 2048 之間改），5090 上需要重調。`idx_scores.cu`、`route_topk.cu` 用雙精度照主機的順序加總，
   消費級顯卡的 FP64 很慢。速度、記憶體、每秒 token 數都待 RTX 5090 實測。
9. **連結真的 `libcuda`**。對真標頭的部分已經做過：`kuda_cuda.c` 與 `cuda_bridge.c` 用 gcc 13 與 clang 18、`-Wall -Wextra -Werror`
   對 CUDA 13.5 的 `cuda.h` 編譯通過，`cuda_bridge.c` 核對屬性編號的編譯期檢查也因此真的比對過官方的數值；
   `build_linux_5090.sh` 用同一份標頭建得出 `llm` 與 `llm_server`。這裡沒有 NVIDIA 驅動，連結用的是假的 `libcuda.so.1`。
10. **實驗版引擎（`LLM_ENGINE=ext`，步驟 6）**：在真卡上和穩定版的 token 與自檢數字是否相同（不設 `LLM_X5090` 時應該相同，
    取樣器是逐位元相同的）；`sm120` 設定檔與 `x_*` 取代的結果在容許值內嗎、快多少；`ops_x.cubin` 的找法在真的檔案配置上找得到嗎。
    `x_*` 轉接函式第一次經過真的驅動模組（`cuModuleLoad` 一個真的 `ops_x.cubin` 再發射）會是在卡上：主機上它們只在模擬建置裡、
    經由內建的描述表執行過，假驅動不接受 sm_120 的映像，Rust graph 模式的測試裡也沒有 `x_*` 取代。所以步驟 6 的 A/B 第 3 步的
    第 3 到 5 項要加 `LLM_EXT_CENSUS=1`，並和穩定版的執行檔比。全部待 RTX 5090 實測。
11. **`KUDA_B1_PDL=1`（步驟 6 A/B 第 3 步第 7 項）**：官方驅動在預設 stream（legacy）上是否接受
    `CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION`（stderr 的 `kuda_b1：KUDA_B1_PDL：…` 那一行會說）、是否真的讓 `x_q4k_mv`／`x_q6k_mv` 和前一個核心重疊；
    token 是否和沒設時相同；省下多少時間（估計 0.06–0.18 ms／token，可能沒有增益）。全部待 RTX 5090 實測。

## 已知限制

- 只實作 llm 與實驗層用到的 24 個函式（`kuda.h` 宣告 60 個）。其他程式若用到 `kuda.h` 的別的函式，連結時會報缺少符號。
- 同一時間只支援一個 context。
- 不替呼叫端做並行保護：兩條執行緒不可以同時呼叫 `ku*` 函式。`llm_server` 用全域鎖讓推論一次只跑一個，符合這個條件。
- sm_120 的 `ops.cubin` 只含 nvcc 看得到的核心。上游 `ops_all.cu` 與核心檔裡有不少核心放在 `KUDACC_*` 的條件編譯裡（給
  kudacc 的 Orin、Adreno、V3D、RISC-V 目標），nvcc 不定義那些巨集，所以它們不在 sm_120 的 `ops.cubin` 裡，和上游自己的 nvcc 建置相同。
  `llm.c` 會找、但以 `cpp -D__CUDACC__ -D__NVCC__`（不是 nvcc）前置處理後看不到的選用核心有：`q4k_gemvr8s1`、`q6k_gemvw`、`q6k_roww`、
  `q4k_gemv2`、`q4k_gemv3x2`、`q4k_gemvc3`、`q4k_gemvc3s1`、`q4k_gemv3p`、`q6k_gemv2`、`q6k_gemvc3`、`q4k_qk_an`、`q4k_qk_rope_an`、
  `q4q6k_ffn_an`、`q6k_gemv_an`、`attention_decode_gqa4_rows`、`gelu_mul_rows`、所有 `*_gemm`、`q4_1_*`、`q4_0_*` 與 `k3_prepack`。
  引擎對這些都有退路；其中投機解碼需要 `q4k_gemvc3` 與 `q6k_gemvc3`，所以預設停用（`LLM_SPEC_FORCE=1` 強制開啟）。速度的影響待 RTX 5090 實測。
- 合併之前提到的「gemma4 在真顯卡上被拒絕載入」：上游 `f79e78c` 有了 `q5k_row.cu` 與 `scale_f32.cu`（manifest 的 `optional`），
  兩個都在 sm_120 編得過時 gemma4 就不再因為缺核心被拒絕；編不過時仍會被拒絕。未在 RTX 5090 上驗證。
- 沒有非同步傳輸與鎖頁記憶體，上傳權重是同步的。
- 主倉庫的 `system/basic/libs/tinyjson/src/tinyjson.c` 用 `-Wall -Wextra` 編譯時有警告（在 Linux、gcc 13 上看到 3 個，例如 `defined but not used`），不在這個 fork 的範圍內。

---

## 合併上游 main 之後

> 這一節只在把上游 projects 的 main 合併進 fork 之後才相關。完整的步驟（兩個倉庫的合併順序、跑閘門、
> 逐項查明原因、產生的檔、再跑閘門、提交）在 [llm/scripts/README.md](../../../llm/scripts/README.md) 的第 6 節，
> 以合併上游 `f79e78c` 為例。

### 每次合併都要看的三件事

1. **本機自檢 [2]**：上游的引擎開始用轉接層沒有的 `ku*` 函式時，[2] 列出它們。轉接層要補上（`kuda_cuda.c` 與
   `cuda_bridge.c/.h`，加上假驅動、單元測試與 [4] 的反向驗證），不能改引擎。`f79e78c` 這次是 `kuCtxSynchronize`、
   `kuFuncGetAttribute`、`kuOccupancyMaxActiveBlocksPerMultiprocessor`。
2. **本機自檢 [7]**：上游新加的核心檔沒有列在 `kernels.manifest` 時故意失敗，列出未分類的檔並說明怎麼分類。
   在 `kernels.manifest` 與 `FALLBACK_MANIFEST` 補上分類之後才會通過。`llm.c` 用 `CHECK` 取用的放 `required`；選用表裡的放
   `optional`，除非缺了它的退路會算錯（像 `rms_add.cu`）；`ops_all.cu` 有、`llm` 不找的放 `other`。另外要看 `ops_all.cu`
   有沒有新的條件編譯，[7] 會核對彙總檔照抄了它。
3. **`llm.c` 的拆分**：上游新加的、只在主機上直接讀寫裝置指標的地方（`#ifdef LLM_HOST`）要改成 `LLM_HOST_UNIFIED_PTR`，
   本機自檢 [5] 檢查既有的幾處。`f79e78c` 這次 `llm.c` 有一處合併衝突，就在這裡。

### 合併 `f79e78c` 之後的引擎對這條路線的意義

**環境變數**（合併後的上游 `llm.c` 新讀的，或改了範圍的；都只改變挑哪條路或調校，沒設時是預設行為）。和真顯卡關係較大的：

| 變數 | 作用 |
|---|---|
| `KUDA_GEMV_WARPS` | GEMV 的 warp 上限，16 到 2048（合併前是 16 到 1024），預設 512 |
| `KUDA_GEMV_BLOCK` | 融合多矩陣 GEMV 的區塊大小；`llm.c` 收 64 到 1024、32 的倍數，但在 sm_120 上能發射的範圍比較小：融合的 q/k/v 與 gate/up 用的 `q4k_gemv3r`、`q6k_gemv3r`、`q4k_gemv3` 用 66、70、71 個暫存器，最多 896 個執行緒；`q6k_gemv3` 用 88 個，最多 736 個；引擎只在 cubin 裡沒有封裝排列的 Q6_K 核心（`q6k_gemvr`、`q6k_gemv3r`、`q6k_rowr` 缺任何一個）而且補齊版面也沒開（`LLM_Q6PAD=0` 或沒有 `q6k_gemvw`、`q6k_roww`）時才用它；`LLM_PACKED_GEMV` 不影響 Q6_K 的版面，設成 0 也不會換成 `q6k_gemv3`。超過時驅動在發射時拒絕（通常是 `CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES`），引擎的 `CHECK` 直接結束程式。所以調這個值時用 64 到 896（會用到 `q6k_gemv3` 時 64 到 736）。暫存器數是 nvcc 13.5.79 編 sm_120 的 `cuobjdump -res-usage`，上限是由暫存器數（每個 SM 64K 個、每個 warp 以 256 個為單位配置）算出來的，沒有在顯卡上發射過；換了 nvcc 版本要重看 `cuobjdump -res-usage`。上游的 `llm.c` 不改（C1），這個限制只記在這裡 |
| `LLM_HOST_WEIGHT_MB` | 以 F32 計超過這個大小（MB）的 GEMV 權重留在主機記憶體，推論時經串流緩衝區上傳；沒設時全部放在顯示記憶體 |
| `LLM_STREAM_RING`、`LLM_STREAM_MB` | 權重串流的環形緩衝區格數與每格大小（4 到 256 MB） |
| `LLM_PACKED_GEMV=0`、`LLM_Q6PAD=0` | `LLM_PACKED_GEMV=0`：Q8_0 與 Q5_K 權重不用量化 GEMV，載入時展開成 F32；`LLM_Q6PAD=0`：關掉 Q6_K 的 212 位元組補齊版面（只在 cubin 沒有封裝排列的 Q6_K 核心時才會用到）。Q4_K／Q6_K 的封裝排列沒有環境變數可關，只看 cubin 裡有沒有 `q4k_gemvr`、`q4k_gemv3r`、`q4k_rowr`（Q6_K 是對應的 `q6k_gemvr`、`q6k_gemv3r`、`q6k_rowr`） |
| `LLM_EXPERT_POOL_MB` 等 `LLM_EXPERT_*` | qwen4exp 專家池的大小與替換策略 |
| `LLM_KV_REUSE=0`、`LLM_CKPT` | 關掉提示的 KV 重用；qwen35 的檢查點個數（預設 4） |
| `LLM_SPEC_FORCE=1` | 沒有三欄 GEMV 核心時也強制投機解碼 |
| `LLM_HOST_ARGMAX` | 貪婪解碼在主機上取 argmax，不用 `argmax_f32` |
| `LLM_Q4E_*_OFF` | 關掉 qwen4exp 的各條裝置路徑（路由、索引器、i-quant GEMV、PLE） |
| `LLM_PHASE`、`LLM_TRACE`、`LLM_VERBOSE` | 印出載入的分段時間、前幾次發射、較多訊息 |
| `LLM_DBG`、`LLM_LOGITS_DBG`、`LLM_MXCHECK` | 除錯用。`LLM_DBG` 的路徑呼叫 `kuCtxSynchronize`，而且有幾個 `ku*` 的回傳值沒有檢查；量速度時不要設 |

`LLM_SIM_OPS`：真顯卡建置的引擎不讀它（只在模擬建置 `LLM_HOST_UNIFIED_PTR` 下改載入 C 描述表）；`llm --selftest` 看到它時，
qwen4exp 的區段多做幾項「path active」檢查（裝置路徑真的啟用了）。這張表是從程式碼整理的，沒有一個在真卡上試過。

**核心**：manifest 現在有 14 個 `required`、32 個 `optional`、7 個 `other`、3 個 `gpu`。合併新加的 28 個檔裡：

- `required`：`rms_add.cu`（例外，原因見「`kernels.manifest`：核心的分組」）。
- 缺了某個架構就拒絕載入的 `optional`：`q5k_row.cu`、`scale_f32.cu`（gemma4，連同既有的 `gelu.cu`、`rope_neox.cu`）；
  `ssm_conv.cu`、`gated_delta.cu`、`rope_neox_part.cu`、`sigmoid_mul.cu`（qwen35 與 qwen4exp，訊息 `<架構> needs kernel …`）。
- 有退路的 `optional`：融合的 `rms_add_scale.cu`、`rms_add_scale_norm.cu`、`gelu_mul.cu`、`rms_rope_qk.cu`；qwen4exp 的裝置路徑
  `route_topk.cu`、`idx_pool.cu`、`idx_scores.cu`（缺了改在主機上做）；量化 GEMV `q5k_gemv.cu`、`q8_0_gemv.cu`、`q4_0_gemv.cu`
  （後者不進 sm_120 的 `ops.cubin`，見上一節）與九個 `iq*_gemv.cu`（缺了改成主機反量化再做 F32 GEMV）。
- `other`：`fence.cu`（`fence_probe`）、`atomic_hist.cu`。

**已知的上游行為**（上游的檔，fork 依 DESIGN C1 不改；應回報上游）：

1. `CHECK()` 把 719 當成提醒繼續跑（Orin 的變通）。轉接層已經把官方驅動的 719 改成會停下的錯誤碼（「719 的處理」）。
2. `rms_add` 的最後退路在 `y == r` 時蓋掉殘差（gemma4 會算錯）。`rms_add.cu` 因此列為 `required`。
3. `attention_decode_gqa3_hd64` 在指標沒有對齊時不寫輸出（讀程式碼看到的；這個核心沒有 C 對應版本，主機上沒有檢查到）。
4. 只在除錯變數下執行的幾個 `ku*` 呼叫沒有檢查回傳值。
5. 上游提交的 `kuda/cubin/ops.cubin` 有 8 個核心沒有 C 對應版本（`atomic_hist attention_decode_gqa2w attention_decode_gqa3_hd64
   fence_probe gemv_f32_gelu rms_rope_qk rms_rope_qkv tf32rate_gemm`），讀這份核心檔的模擬自我測試會在 `qwen3 F32` 之後中止；
   fork 的閘門因此改用描述表模式，並在補齊模式裡把它們拿掉（[llm/scripts/README.md](../../../llm/scripts/README.md) 第 4 節）。
   這只影響 CPU 模擬器，真顯卡用的是 `build_cubins_sm120.sh` 從原始碼建出的 `ops.cubin`。
6. 上游的 `build_host_llm.sh` 在 Linux 上連結不起來（`fence.cu`，見「檔案」一節最後）。

合併之前寫在這裡的「qwen35 的 verify 步驟會結束行程」（`llm: qwen35 verify step of N tokens > 4`）：那行程式碼還在上游
`llm.c` 裡，但這次合併後的模擬自我測試（兩種模式）與本機自檢 [8] 都跑到了摘要行，沒有碰到它；[8] 的允許清單照舊保留它。
真卡上會不會碰到，未在 RTX 5090 上驗證。

做完第 6 節的步驟之後，主機閘門的最後一行是 `結果：全部通過`（兩份基準都沒有中止記錄）。

## 相關文件

- [kuda/backends/README.md](../README.md)：兩個主機後端的總覽。
- [kuda/experimental/README.md](../../experimental/README.md)：實驗核心模組 `ops_x`。
- [llm/experimental/README.md](../../../llm/experimental/README.md)：實驗層與它的 RTX 5090 結果表。
- [llm/scripts/README.md](../../../llm/scripts/README.md)：主機閘門與合併上游之後的步驟。
