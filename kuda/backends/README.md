# kuda/backends：兩個主機後端

`kuda/libs/kuda/` 是上游的 libkuda：KUDA 的核心程式庫，提供 `kuda.h` 宣告的 `ku*` 函式
（名稱與語意仿照 CUDA Driver API），在開發板上接 EwokOS 的 GPU 驅動，在一般主機上則有一個 CPU 模擬後端。

這個目錄是 fork 新增的兩個**主機端**後端，都不修改上游的檔：

| 目錄 | 一句話 | 什麼時候用 |
|---|---|---|
| [`cuda_driver_b1/`](cuda_driver_b1/) | 在連結時**取代** libkuda，把 `ku*` 轉給 NVIDIA 官方的 CUDA Driver API | 在裝了官方驅動的 Linux 主機上用真的顯卡（RTX 5090 這條路，稱為「路線 B1」） |
| [`sim_host/`](sim_host/) | 給 libkuda 的 CPU 模擬後端一個載入二進位核心檔（cubin／fatbin）的實作 | 沒有顯卡的主機上跑模擬：模擬自我測試、實驗層的測試 |

兩者都只用在主機建置。上游的 Makefile 不會進這個目錄，開發板的建置不受影響。
主機建置的原始檔清單集中在 `llm/scripts/host/targets.sh`，說明見
[llm/scripts/README.md](../../llm/scripts/README.md)。

以下指令都在 projects 根目錄執行。

---

## 1. `cuda_driver_b1`：官方驅動轉接層

### 是什麼

| 檔案 | 內容 |
|---|---|
| `kuda_cuda.c` | 24 個 `ku*` 函式的實作，只引入 `kuda.h` |
| `cuda_bridge.c`、`cuda_bridge.h` | 真正呼叫 `cu*` 的那一半，只引入官方的 `<cuda.h>` |
| `tests/` | 本機自檢：假的 `cuda.h` 與假驅動（`mock_cuda/`）、單元測試、假的 nvcc |

連結時用 `kuda_cuda.c` 與 `cuda_bridge.c` 取代 `libkuda`，再連結官方的 `libcuda`。
它只實作 `llm`、`llm_server` 與實驗層用到的 24 個函式；`kuda.h` 宣告了 60 個（合併上游 `f79e78c` 之前是 21 與 46），
其他的函式用到時會在連結時報缺少的符號，不會靜默出錯。
三個必須守住的行為（跨執行緒自動綁定 context、所有發射排在同一條 stream、官方驅動的 719 改成會讓引擎停下的錯誤碼）
寫在 `kuda_cuda.c` 開頭與 [README_5090.md](cuda_driver_b1/README_5090.md)。

**用到它的建置**：

```sh
sh llm/scripts/build_linux_5090.sh                 # llm 與 llm_server，真顯卡版
sh llm/experimental/build.sh cuda                  # 實驗層的 llm_x，真顯卡版
CUDA_MOCK=1 sh llm/experimental/build.sh cuda      # 同上，但連結假驅動（沒有 CUDA Toolkit 時檢查編譯與連結）
```

實驗層的 `formula`、`ceql` 兩個模組（與工具 `fnetc`）只在 CPU 上執行，不呼叫任何 `ku*` 函式，
不需要這個轉接層；它們的測試在主機閘門的 `x` 步驟裡跑。

另有一個 Rust 版 [llm/experimental/rust/kuda-cuda](../../llm/experimental/rust/kuda-cuda/README.md)：同樣的 24 個函式，建置時用
`KUDA_CUDA_IMPL=rust` 選用，可以把整串發射併成少數幾次 `cuGraphLaunch`。預設仍是這個目錄的 C 版。

### 在這裡怎麼測

這台主機沒有顯卡，也沒有 NVIDIA 驅動。轉接層只對**假驅動**（`tests/mock_cuda/`）執行過（對真的 CUDA 13.5 標頭編譯通過），
**未在 RTX 5090 上驗證**。假驅動在兩件事上刻意比「什麼都放行」嚴格：沒有綁定 context 的執行緒呼叫會失敗；
發射排在自己的 stream，讀回時若別條 stream 還有沒執行的發射就記錯。

```sh
EWOKOS_SYS=<主倉庫>/system sh kuda/backends/cuda_driver_b1/tests/run_selfcheck.sh
```

結果（在這份樹的一份副本上執行，Linux、gcc 13；主機閘門裡用 clang 18 跑也相同）：

| 情況 | 最後一行 |
|---|---|
| 有主倉庫的 `system/` | `共 61 項：通過 61、失敗 0` |
| 沒有 `system/`（`EWOKOS_SYS` 指向不存在的目錄） | `共 55 項：通過 55、失敗 0`（4 行「略過」） |

八個段落各檢查什麼、哪些需要 `system/`，見 [README_5090.md 的「本機自檢」](cuda_driver_b1/README_5090.md#本機自檢)。
主機閘門的 b1 項就是這支腳本。

| 環境變數 | 預設 | 作用 |
|---|---|---|
| `EWOKOS_SYS` | projects 旁邊的 `system/` | 主倉庫的 `system/`；相對路徑以執行時的目錄為準。找不到時需要它的小項略過，不算失敗 |
| `CC` | `cc` | C 編譯器 |
| `OUT_DIR` | 用 `mktemp` 建的暫存目錄 | 所有產物的位置。沒指定時全部通過就刪掉暫存目錄，有失敗就保留並印出位置；指定的目錄永遠不刪 |
| `SMOKE_TIMEOUT` | `900` | [8] 的一次 `llm --selftest` 最多跑幾秒（有 `timeout` 指令時才有作用） |
| `SMOKE_STICKY_TIMEOUT` | `300` | [8] 那次 719 執行最多跑幾秒 |

假驅動自己讀三個變數，只給 [8] 用，腳本會自己設定：`MOCK_CUDA_ANY_KERNEL=1`（寬鬆模式：任何核心名稱都
對應到一個什麼都不做的核心）、`MOCK_CUDA_FAIL_ALLOC_AT=<n>`（讓第 n 次 `cuMemAlloc` 失敗）與
`MOCK_CUDA_STICKY_719_AT=<n>`（讓第 n 次發射回報 719，之後那個 context 上的每個呼叫都回報 719）。
腳本一開始會清掉繼承來的 `MOCK_CUDA_ANY_KERNEL` 與 `MOCK_CUDA_STICKY_719_AT`。
另外，[3] 的單元測試自己設定、清掉 `MOCK_CUDA_PDL_REFUSE=1`（讓帶屬性的 `cuLaunchKernelEx` 回 `CUDA_ERROR_NOT_SUPPORTED`；
`=2` 回 `CUDA_ERROR_INVALID_VALUE`）
與轉接層的 `KUDA_B1_PDL`（見 [README_5090.md 步驟 6](cuda_driver_b1/README_5090.md) A/B 第 3 步第 7 項）。

結束碼：全部通過 0，有失敗 1。

### 下一步

上機的步驟、核心檔、檢查清單：[cuda_driver_b1/README_5090.md](cuda_driver_b1/README_5090.md)。

---

## 2. `sim_host`：模擬器的映像載入

### 是什麼，為什麼需要

libkuda 的核心透過一個 BSP 掛鉤 `kuda_sim_module_load_image` 載入二進位核心檔。上游在核心裡只有一個
回傳「不支援」的弱定義；真正的實作在主倉庫 hardwares 子模組的機器 BSP 裡。只有 projects 的主機檢出
沒有它，`llm --selftest kuda/cubin` 就會停在 `kuModuleLoad`，訊息是 operation not supported。

`sim_host/sim_image_host.c` 補上這個實作，只用於主機建置：

- 接受原始 cubin（ELF）或 nvcc 的 fatbin 容器（fatbin 取 sm_87 的那一份；沒有時接受同一主版本、較低的 SM），用核心自己的
  `cubin.c`／`fatbin.c` 解析，填好模組的核心表。合併上游 `f79e78c` 之後，核心（`module.c`）在呼叫這個掛鉤之前自己拆開
  nvcc fatbin 與 kfatbin 容器，依裝置的運算能力挑一份。
- 提供裝置模型 `kuda_sim_device_attr`：回報一個 sm_87（運算能力 8.7）的裝置，8 個 SM、每個 SM 1536 個執行緒、每個區塊最多
  1024 個執行緒等。數值取 NVIDIA 公布的 8.7 上限，沒有和機器 BSP 的 `ga10b_model.c` 比對過，也沒有在板子上量過。
  沒有它時，上游的弱定義回報運算能力 0.0，`kuda/cubin/ops.fatbin` 與 `ops.kfatbin` 以 `KUDA_ERROR_NO_BINARY_FOR_GPU` 載入失敗。
- 發射時依核心名稱綁到 `kuda/libs/kuda/ops/sim_kernels.c` 的 C 對應版本（C twin：同一個 `.cu`
  用 `cc -DKUDA_SIM` 編成的 C 函式）。不上傳任何程式碼。

**用到它的建置**：所有經過 `llm/scripts/host/targets.sh` 的模擬建置，包括
`llm/scripts/host/selftest_sim.sh`（主機閘門的 selftest 項）、`sh llm/experimental/build.sh sim`
與 `sh llm/experimental/tests/run.sh`。

選哪個解析器由 `targets.sh` 讀的 `HOST_SIM_IMAGE` 決定：

| 值 | 連結的解析器 |
|---|---|
| `glue`（預設；沒設或空字串也是） | `kuda/backends/sim_host/sim_image_host.c`（有補齊模式） |
| `bsp` | 機器 BSP 的 `image.c`（加 `ga10b_model.c`），在主倉庫的 hardwares 子模組裡；不存在時 `targets.sh` 停下並說明。沒有補齊模式，沒有任何閘門建置這條路 |
| 其他 | `targets.sh` 失敗並說明 |

兩者定義同一個強符號，絕不同時連結。只是檢出了 hardwares 子模組不會換解析器。

### 補齊模式 `KUDA_SIM_FILL_TWINS`

上游提交的預建核心檔 `kuda/cubin/ops.cubin`（sm_87）常常比 `sim_kernels.c` 的 C 對應版本舊，
少了最新的核心。環境變數 `KUDA_SIM_FILL_TWINS` **正好是 `1`** 時，解析成功之後，
核心檔裡沒有、但 C 對應版本表裡有的核心會被補進這個模組的核心表，參數版面和核心處理描述表模組時相同。
其他值或沒設時，就是一般的解析。解析失敗的核心檔在兩種模式下都被拒絕。

補了的時候，stderr 印一行，例如這份樹的 `kuda/cubin/ops.cubin`（合併上游 `f79e78c` 之後是 92 個核心；C 對應版本表有 87 個，
其中 3 個核心檔沒有）：

```
kuda sim: KUDA_SIM_FILL_TWINS=1: image (sm_87) lacks kernels that have C twins; filled: q6k_gemvw q6k_roww vadd
```

**核心表滿了的時候。** 一個模組最多 `KUDA_MAX_KERNELS` 個核心（上游 `kuda/libs/kuda/src/internal.h`；合併 `f79e78c`
之後是 128，之前是 64）。放不下的核心不補，同一行接著列出它們：`not filled (kernel table full or invalid twin descriptor): <名稱...>`。
模組照樣載入成功；之後引擎找那些核心時找不到，需要它們的模型就載入失敗。合併 `f79e78c` 之前，上游提交的 `ops.cubin`
剛好有 64 個核心，qwen35 就因此在模擬器上載入失敗；現在表有空位，這種情況只在 simimg 的合成測試裡出現。

### 拿掉模式 `KUDA_SIM_DROP_UNTWINNED`

反方向的問題：核心檔裡有、但 `sim_kernels.c` 沒有 C 對應版本的核心，模擬器跑不了。留在核心表裡，引擎找得到它，第一次發射
就以 `named item not found` 失敗。環境變數 `KUDA_SIM_DROP_UNTWINNED` **正好是 `1`** 時，解析之後（補齊之前）把這些核心從
核心表拿掉，引擎找不到它，就走缺少這個核心時的退路。stderr 印一行，例如這份樹的 `kuda/cubin/ops.cubin`：

```
kuda sim: KUDA_SIM_DROP_UNTWINNED=1: image (sm_87) kernels without a C twin, left out of the module: atomic_hist attention_decode_gqa2w attention_decode_gqa3_hd64 fence_probe gemv_f32_gelu rms_rope_qk rms_rope_qkv tf32rate_gemm
```

**拿掉的核心沒有被模擬器檢查到**；在真卡上，引擎會用其中的 `rms_rope_qk`、`rms_rope_qkv`、`gemv_f32_gelu`、
`attention_decode_gqa2w`、`attention_decode_gqa3_hd64`（見 [README_5090.md 的「待真機驗證」](cuda_driver_b1/README_5090.md#待真機驗證)）。

### `selftest_sim.sh` 用哪個模式

`selftest_sim.sh` 預設是描述表模式（`LLM_SIM_OPS=1`，引擎不讀核心檔，改載入 C 描述表），所以不經過這個接合層；
`--image-fill` 是讀核心檔的補齊模式（同時設 `KUDA_SIM_FILL_TWINS=1` 與 `KUDA_SIM_DROP_UNTWINNED=1`）；`--image-strict`
是嚴格模式（兩個都清掉）。主機閘門的 selftest 項跑描述表模式與補齊模式各一次。在這份樹上，描述表模式是 `通過 1582、失敗 0`，
補齊模式是 `通過 1551、失敗 0`，都和提交的基準（`selftest_sim.baseline`、`selftest_sim.fill.baseline`）相同。
細節見 [llm/scripts/README.md](../../llm/scripts/README.md) 第 4 節。

### 在這裡怎麼測

```sh
sh kuda/backends/sim_host/tests/run.sh
```

不需要主倉庫的 `system/`。它經由 `targets.sh` 建置（固定 `HOST_SIM_IMAGE=glue`），
建兩個測試程式，各跑嚴格模式、補齊模式與拿掉模式：

- `real`：連結真的 C 對應版本表，載入 `kuda/cubin/ops.cubin`、`kuda/cubin/vectorAdd.sm_87.cubin`
  （只有一個核心，空位多）、`kuda/cubin/ops.fatbin` 與 `kuda/cubin/ops.kfatbin`（用核心自己的挑選函式從容器取出 sm_87 的那一份，
  再另外用 cubin 解析器解析一次來比對，並檢查裝置模型回報的運算能力），真的發射補上的核心，和直接呼叫 C 對應版本比對。
- `synthetic`：只連結核心與接合層，對應版本表由測試自己提供（含無效的描述、重複的名稱、
  比空位多的核心），用來測核心表滿了的路徑。

兩者都另外測壞掉的核心檔、卸載再載入。最後一行是 `sim_image: N passed, M failed`。
在這份樹上是 `sim_image: 2192 passed, 0 failed`（`real` 945、`synthetic` 1247；合併上游 `f79e78c` 之前是 689）。

| 環境變數 | 預設 | 作用 |
|---|---|---|
| `CC` | `cc` | C 編譯器 |
| `CFLAGS_EXTRA` | 空 | 額外的編譯旗標，也用在連結（例如 `-fsanitize=address,undefined`） |
| `HOST_OPT` | `-O2` | 最佳化旗標 |
| `SIMIMG_OUT` | 用 `mktemp` 建的目錄 | 工作目錄。沒指定時全部通過就刪掉，有失敗就保留並印出位置；指定的目錄只寫不刪 |

| 結束碼 | 意思 |
|---|---|
| 0 | `M` 是 0 |
| 1 | 有失敗（含建置失敗） |
| 4 | 缺少前置條件（核心檔或編譯器），印出「略過」的原因；主機閘門把它列為略過 |

主機閘門的 simimg 項就是這支腳本。

---

## 3. 相關文件

- [cuda_driver_b1/README_5090.md](cuda_driver_b1/README_5090.md)：RTX 5090 上機指南。
- [kuda/experimental/README.md](../experimental/README.md)：實驗核心模組 `ops_x`，以及它在兩個後端上怎麼載入。
- [llm/scripts/README.md](../../llm/scripts/README.md)：主機閘門 `check_host.sh`、`targets.sh`、`selftest_sim.sh`。
- [llm/experimental/DESIGN.md](../../llm/experimental/DESIGN.md)：設計約定（1.2 節是映像載入，1.5 節是 B1 自檢）。
