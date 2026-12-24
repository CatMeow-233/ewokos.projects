# 穩定核心與實驗層的設計約定（kuda + llm）

這份文件是 fork 的設計約定：規則 C1–C7，以及編了號的各節。程式碼註解和工具輸出裡寫的
「DESIGN 1.4」「DESIGN 3.3」「DESIGN C6」，指的就是這裡同號的那一節；改程式時，請連同對應的
那一節一起更新，不要改節號。

文件裡的路徑都相對於 projects 根目錄（含 `kuda/` 與 `llm/` 的那一層）。`<主倉庫>` 指包含
`system/` 的 ewokos 主倉庫檢出。

這份文件只講「約定是什麼、為什麼」。怎麼操作請看：

| 想做的事 | 文件 |
| --- | --- |
| 認識實驗層、建置、加一個新演算法 | [README.md](README.md) |
| 寫實驗核心（ops_x） | [kuda/experimental/README.md](../../kuda/experimental/README.md) |
| 兩個主機後端（真顯卡轉接層、模擬器的映像載入） | [kuda/backends/README.md](../../kuda/backends/README.md) |
| 在 RTX 5090 上把整套跑起來 | [README_5090.md](../../kuda/backends/cuda_driver_b1/README_5090.md) |
| 主機腳本的選項、環境變數、結束碼；合併上游之後怎麼做 | [llm/scripts/README.md](../scripts/README.md) |
| 接手維護的人先看的摘要 | [CLAUDE.md](../../CLAUDE.md) |

**未在 RTX 5090 上驗證。** 這裡沒有 GPU。下面所有「測試斷言」都只在 CPU 模擬器（libkuda 的 CPU sim）或
B1 測試用的假驅動上跑過；執行過的核心只有 C 對應版本（C twin）。閘門用 clang 把實驗核心編成 PTX 做參數版面檢查；
另外用真的 nvcc 13.5.79 把全部核心編成過 sm_120 的 cubin（不在閘門裡，也沒有執行過）。

---

## 0. 目標與硬性規則

**目標**

- G1. RTX 5090（sm_120、Linux、NVIDIA 官方驅動，經路線 B1 轉接層；路線 B1＝在連結時把 libkuda 換成
  `kuda/backends/cuda_driver_b1/`，讓 ku* 函式轉呼叫官方的 CUDA Driver API）是正式的主機目標：在 Linux 上用
  gcc 與 clang 都能建置，離線檢查都能跑，已知的載入時當機已修好，文件寫的每個指令都照舊可用。
- G2. 實驗性的訓練演算法以「只新增」的方式加入：新檔放在 fork 自己的目錄，不改穩定版標頭、穩定版
  cubin、既有建置目標，也不改上游的檔。
- G3. 實驗層的頭三個演算法（程式與測試都在這裡跑過）：RMSNorm 權重折疊、分塊線性交叉熵、
  top-K 加 tail 桶的 KL 損失。

**規則 C1–C7**（每條先寫規則，再寫原因）

- **C1. 上游的檔不搬、不改名、不修改。**
  原因：fork 會定期合併上游 `MisaZhu/ewokos.projects`，而上游在 `kuda/` 與 `llm/` 改得很勤；
  只要 fork 動過上游的檔，每次合併都可能衝突。
  上游的檔：`kuda/libs`、`kuda/include`、`kuda/cubin`、`kuda/README.md`、`llm/libs`、`llm/include`、
  `llm/bin`、`llm/tests`、`llm/README.md`、`llm/docs`、所有 Makefile，以及 `kuda/` 與 `llm/` 以外的
  一切。`llm/scripts/` 底下的 `run_sim_selftest.sh`、`build_host_server.sh`、`run_host_tests.sh`
  與另一個伺服器協定測試腳本也是上游寫的，照原樣保留。
  fork 的檔：`kuda/backends/**`、`kuda/experimental/**`、`kuda/scripts/kernels.manifest`、
  `kuda/scripts/build_cubins_sm120.sh`、`llm/experimental/**`、`llm/scripts/` 底下 fork 加的腳本
  （`build_linux_5090.sh`、`check_host.sh`、`host/**`）。
  唯一的例外是既成事實：`llm/libs/engine/src/llm.c` 帶著 fork 的 `LLM_REAL_CUDA`／`LLM_HOST_UNIFIED_PTR`
  拆分（1.1）。不要再往上加。
- **C2. 已經寫在文件裡的指令照舊可用。**
  原因：已經在用這些指令的人（包括 RTX 5090 的操作步驟）不必改習慣。
  指的是：`sh kuda/scripts/build_cubins_sm120.sh`（輸出 `kuda/cubin/sm_120/ops.cubin`）、
  `sh llm/scripts/build_linux_5090.sh`（同樣的環境變數 `CC CUDA_HOME CUDA_INC CUDA_LINK OUT_DIR
  CFLAGS_EXTRA EXTRA_SRCS`、同樣的產出 `llm/build/linux_5090/{llm,llm_server}`、同樣的前置檢查、
  訊息與結束碼）、`sh kuda/backends/cuda_driver_b1/tests/run_selfcheck.sh`。
- **C3. 需要真顯卡才能確認的事，一律標成「待 RTX 5090 實測」，不當成量測結果。**
  原因：這裡沒有顯卡，只能在 CPU 模擬器或假驅動上驗證；把模擬結果寫成實測會誤導
  拿到卡的人。
- **C4. 建置產物只放在 `llm/build/**`（或呼叫者指定的目錄），不寫進受版本控制的路徑。**
  原因：根目錄的 `.gitignore` 用 `**/build/*` 擋掉 `build/` 底下的東西；寫到別處就會弄髒檢出。
  上游的 `llm/scripts/run_sim_selftest.sh`、`build_host_server.sh`、`run_host_tests.sh` 會把執行檔寫進
  `llm/tests/` 底下（其中 `llm/tests/llm_selftest.bin`、`llm/tests/llm_server_host.bin` 是受版本控制的
  檔），所以不要在檢出裡直接執行它們；用 `llm/scripts/host/` 的對應腳本（1.3、1.4）。
  自我測試會在目前目錄寫暫存的 GGUF，所以一律在暫存目錄裡執行。
- **C5. C 原始碼的註解用英文（上游慣例）；fork 腳本的說明、腳本與工具印出的訊息、使用說明文件用
  正體中文。改既有檔時沿用那個檔原本的註解語言。**
  原因：和上游、和既有的 `README_5090.md` 一致；讀者是 fork 的使用者。
- **C6. 實驗層的程式只呼叫路線 B1 轉接層實作的 24 個 ku* 函式；`kuModuleLoadData` 只能寫在
  `#ifdef KUDA_SIM` 裡。** 只在 CPU 模擬器上建置的測試程式（例如
  `kuda/experimental/ops/tests/test_xkernels.c`）直接呼叫 `kuModuleLoadData`，不加 `#ifdef`；它們不會連結進
  真顯卡建置，B1 自檢 [2] 也不檢查它們。
  原因：真顯卡建置是把 libkuda 換成 `kuda/backends/cuda_driver_b1/` 的轉接層；用到轉接層沒有的
  函式，在 RTX 5090 上就連結不起來。B1 自檢的 [2] 會檢查這件事（1.5）。
  這 24 個是：`kuInit kuDeviceGetCount kuDeviceGet kuDeviceGetName kuDeviceGetAttribute
  kuCtxCreate(_v2) kuCtxDestroy(_v2) kuCtxSynchronize kuStreamCreate kuStreamDestroy(_v2)
  kuStreamSynchronize kuModuleLoad kuModuleUnload kuModuleGetFunction kuFuncGetAttribute
  kuOccupancyMaxActiveBlocksPerMultiprocessor kuMemAlloc(_v2) kuMemFree(_v2) kuMemsetD32(_v2)
  kuMemcpyHtoD(_v2) kuMemcpyDtoH(_v2) kuMemcpyDtoD(_v2) kuLaunchKernel kuGetErrorString`
  （定義在 `kuda/backends/cuda_driver_b1/kuda_cuda.c`；`kuda.h` 宣告 60 個）。`kuCtxSynchronize`、
  `kuFuncGetAttribute`、`kuOccupancyMaxActiveBlocksPerMultiprocessor` 是合併上游 `f79e78c` 之後加的：
  合併後的引擎用後兩個挑 GQA 與一種 Q4_K GEMV 的區塊大小，`kuCtxSynchronize` 只在除錯變數
  `LLM_DBG` 的路徑上。實驗層目前不呼叫這三個。
  不在清單裡的常用呼叫怎麼替代：清零用 `kuMemsetD32(ptr, 0, n)`（n 是 32 位元「元素」個數，不是
  位元組數；ptr 要 4 位元組對齊）；同步用 `kuStreamSynchronize(stream)`；計時用 `clock_gettime`
  包住 `kuStreamSynchronize`；記憶體用量由大小算出來，不向驅動查；真顯卡載入模組用
  `kuModuleLoad(path)`。
  已經載入引擎時，實驗程式用 `llm_ext_device()` 借來的 context 與 stream：不建立第二個 context，
  不銷毀借來的 stream（模擬器上第二個 kuCtxCreate 會悄悄換掉目前的 context，讓引擎壞掉；B1 拒絕
  第二個 context）。自己建 context 的獨立裝置測試，要在同一個行程任何 `llm_load` 之前把它銷毀。
  `kuModuleUnload` 之前先同步 stream。
- **C7. 需要主倉庫 `system/`（tinyjson、mstr）的建置，一律用
  `SYS=${EWOKOS_SYS:-$(dirname "$PROJS")/system}` 找它。**
  原因：projects 平常是主倉庫的子模組，`system/` 就在旁邊；單獨檢出 projects 時要能指定位置，
  預設行為不變。`check_host.sh`、`run_selfcheck.sh`、`build_linux_5090.sh` 把相對路徑的
  `EWOKOS_SYS` 以執行時的目前目錄換成絕對路徑。用法：`EWOKOS_SYS=<主倉庫>/system`。
  找不到 `system/` 時，需要它的項目列為「略過」，不算失敗。

**只新增的原則**：實驗層不改變穩定版的行為與 API。穩定版的 API 由 1.7 的鎖定檢查、行為由 1.4 的
自我測試基準把關。

---

## 1. 穩定側：RTX 5090 的準備與衛生（全部是新增）

### 1.1 `llm.c` 裡 fork 唯一的修改：`LLM_REAL_CUDA` 的拆分

`llm/libs/engine/src/llm.c` 是上游的檔，fork 在裡面只留一處修改：把 `LLM_HOST` 身兼的兩個意思拆開。

- `LLM_HOST`：在一般主機（Linux、macOS）上編譯，不是 EwokOS。
- `LLM_HOST_UNIFIED_PTR`：裝置指標就是主機指標，可以直接讀寫（只在 CPU 模擬器上成立）。只定義
  `LLM_HOST`、沒有 `LLM_REAL_CUDA` 時自動開啟，所以既有的 `-DKUDA_SIM -DLLM_HOST` 建置不變。
- `LLM_REAL_CUDA`：主機建置接真的獨立顯卡（`-DLLM_HOST -DLLM_REAL_CUDA`）；裝置記憶體不是主機記憶體。
  和 `LLM_HOST_UNIFIED_PTR` 同時定義時編譯失敗（`#error`）。

只在主機上、而且會直接讀寫裝置指標的地方改用 `LLM_HOST_UNIFIED_PTR`：模擬器的標頭 `kuda_sim.h`、
`kuda_setup()` 裡 `LLM_SIM_OPS=1` 載入描述表模組的分支、`k_scale`、gemma4 每層嵌入（PLE）列的反量化與它的
暫存緩衝區、載入時對 gemma4 核心的檢查。B1 自檢的 [5] 檢查這些分支（1.5）。

fork 以前另外照上游原文移植了兩個修正（`weights_bind()` 補上的 `ALLOC(w_inp_gate); ALLOC(w_proj);
ALLOC(w_ple_post_norm); ALLOC(w_layer_scale);`，以及 `generate_ids()` 裡 `tok_is_spm(E.tok)` 之前的
`E.tok &&`）。上游 `f79e78c` 已經有這兩處，合併之後它們不再是 fork 的修改。B1 自檢的 [8] 照舊是前者的
回歸測試。

### 1.2 模擬器的映像載入：`kuda/backends/sim_host/sim_image_host.c`

libkuda 的核心透過 BSP 掛鉤 `kuda_sim_module_load_image` 載入二進位映像；上游只有一個回傳「不支援」
的弱定義，真正的實作在主倉庫 hardwares 子模組的機器 BSP 裡。只有 projects 的主機檢出沒有它，
`llm --selftest kuda/cubin` 就會停在 kuModuleLoad。

`sim_image_host.c` 是 fork 的主機接合層（只用於主機建置）：

- 接受原始 cubin（ELF）或 nvcc 的 fatbin 容器，用核心本身的 `cubin.c`／`fatbin.c` 解析，填好模組的
  核心表；發射時依核心名稱綁到 `ops/sim_kernels.c` 的 C 對應版本。不上傳任何程式碼。合併上游 `f79e78c`
  之後，核心（`module.c`）在呼叫這個掛鉤之前自己拆開 nvcc fatbin 與 kfatbin 容器，依裝置的運算能力挑一份。
- **裝置模型**：`kuda_sim_device_attr` 回報一個 sm_87（運算能力 8.7）的裝置：8 個 SM、每個 SM 1536 個
  執行緒、每個區塊最多 1024 個執行緒等，數值取 NVIDIA 公布的 8.7 上限，沒有和機器 BSP 的 `ga10b_model.c`
  比對過，也沒有在板子上量過。原因：上游的弱定義回報運算能力 0.0，`ops.fatbin`、`ops.kfatbin` 就以
  `KUDA_ERROR_NO_BINARY_FOR_GPU` 載入失敗；引擎依裝置屬性與 occupancy 挑區塊大小時，看到的也是這個裝置。
- **補齊模式**：環境變數 `KUDA_SIM_FILL_TWINS` 正好是 `1` 時，映像裡沒有、但有 C 對應版本的核心，
  會以核心推導描述表模組的同一種參數版面補進核心表（上限是 `KUDA_MAX_KERNELS`，上游
  `kuda/libs/kuda/src/internal.h`；合併 `f79e78c` 之後是 128，之前是 64），並在 stderr
  印一行列出補了哪些；補不下的列為「not filled」。原因：上游提交的預建映像（`kuda/cubin/ops.cubin`，
  sm_87）常常比 C 對應版本舊。其他值或沒設時就是一般解析。解析失敗的映像在兩種模式下都拒絕。
- **拿掉模式**：`KUDA_SIM_DROP_UNTWINNED` 正好是 `1` 時，映像裡有、但沒有 C 對應版本的核心，解析之後
  （補齊之前）就從核心表拿掉，並在 stderr 印一行
  `kuda sim: KUDA_SIM_DROP_UNTWINNED=1: image (sm_87) kernels without a C twin, left out of the module: …`。
  原因：模擬器跑不了這種核心；留在表裡，引擎找得到它，第一次發射就以 `named item not found` 失敗。
  拿掉之後引擎找不到它，就走缺少這個核心時的退路，所以**這些核心沒有被模擬器檢查到**。合併 `f79e78c`
  之後的 `kuda/cubin/ops.cubin` 有 8 個：`atomic_hist attention_decode_gqa2w attention_decode_gqa3_hd64
  fence_probe gemv_f32_gelu rms_rope_qk rms_rope_qkv tf32rate_gemm`。
- 測試：`kuda/backends/sim_host/tests/run.sh`（`test_sim_image.c`；閘門的 simimg 項，1.8）。

選哪個解析器由 `HOST_SIM_IMAGE` 決定（`llm/scripts/host/targets.sh`）：

| 值 | 連結的解析器 |
| --- | --- |
| `glue`（預設；沒設或空字串也是） | 主機接合層 `kuda/backends/sim_host/sim_image_host.c`（有補齊模式） |
| `bsp` | 機器 BSP 的 `image.c`（加 `ga10b_model.c`），在 `<主倉庫>/hardwares/nvidia/orin.nano/system/libs/kuda/src/`；不存在就停止。沒有補齊模式，沒有任何閘門建置這條路 |
| 其他 | `targets.sh` 失敗並說明原因 |

兩者定義同一個強符號，絕不同時連結。只有明確設 `HOST_SIM_IMAGE=bsp` 才會換；單是檢出了 hardwares
子模組不會改變解析器，所以每個閘門建出來的東西都一樣。

### 1.3 主機建置清單：`llm/scripts/host/targets.sh` 與 `build.sh`

- `targets.sh`（被 source，不直接執行；POSIX sh）是主機建置**唯一**的原始檔、include 目錄與旗標清單，
  說明寫在檔案開頭。元件：`SRC_ENGINE`、`SRC_TOK`、`SRC_GGUF`、`SRC_CLI`、`SRC_SERVER`、
  `SRC_SYSDEPS`、`SRC_KUDA_SIM`（libkuda 核心減去 Makefile 的 `ORIN_PENDING` 列出的檔，加上
  `ops/*.cu` 的 C 對應版本、`sim_kernels.c`、`sim_perf.c` 與 1.2 選定的解析器）、`SRC_KUDA_CUDA`
  （B1 的 `kuda_cuda.c`、`cuda_bridge.c`），以及實驗元件 `SRC_X_KERNELS_SIM`、`SRC_X_ENGINE`（取代
  `SRC_ENGINE`）、`SRC_X_SPEED`、`SRC_X_CLI`、`SRC_X_MODS`（2.4）。清單在 source 時用 glob 算出，
  目錄不存在時就是空的。`SRC_GGUF` 是 `llm/libs/gguf/src/*.c`（和上游 `libs/gguf/Makefile` 同一個 glob；
  合併 `f79e78c` 之後含 `iquant.c`）。`SRC_KUDA_SIM` 不收 `HOST_KUDA_OPS_DEVICE_ONLY` 列出的 `ops/*.cu`
  （手動維護，目前只有 `fence.cu`：它呼叫 C 對應版本的墊片沒有定義的 `__threadfence`、`__syncthreads`，
  `sim_kernels.c` 也沒有它的 C 對應版本；上游自己的 `build_host_llm.sh` 把它一起編，在 Linux 上 gcc 連結失敗、
  clang 編譯失敗）。旗標 `-std=gnu99 -O2 -ffp-contract=off -Wall -Wextra`：`-ffp-contract=off` 和上游
  `build_host_llm.sh` 相同，逐位元比對 C 對應版本的檢查要求乘與加各自捨入（arm64 的 `-O2` 預設會合併成
  FMA）。路徑含空白時拒絕。
- `CUDA_MOCK=1`：沒有 CUDA Toolkit 時，真顯卡版改用 B1 測試的假驅動（`CUDA_INC` 指向假標頭、
  `CUDA_LINK` 為空、加入 `mock_cuda.c`），只檢查編譯與連結。
- `llm/scripts/host/build.sh <sim|cuda> [llm|llm_server|all]` 建出 `llm` 與 `llm_server`，預設放在
  `llm/build/host_<sim|cuda>/`。
- `llm/scripts/build_linux_5090.sh` 是薄包裝：保留原本的開頭說明、前置檢查、訊息、結束碼，切到
  `llm/`，`CUDA_LINK` 沿用「沒設」與「設成空字串」的區別，只把 `OUT_DIR` 預設成
  `build/linux_5090`，再轉呼叫 `host/build.sh cuda`（C2）。

### 1.4 模擬自我測試的基準：`llm/scripts/host/selftest_sim.sh`

建置模擬版 `llm`，在 `$OUT_DIR/run`（預設 `llm/build/selftest_sim/run`）裡執行
`llm --selftest <核心檔>`，再和受版本控制的基準比對（預設 `llm/scripts/host/selftest_sim.baseline`，
`--baseline` 可以換）。它把穩定引擎的行為固定下來：實驗層的改動、fork 的主機腳本改動，都不能讓這個結果變差。

**三種模式**（基準檔記錄產生它的模式；`--image-fill` 與 `--image-strict` 只能選一個，否則結束碼 2）：

| 模式 | 選項 | 引擎載入什麼 | 環境變數（由腳本設定） |
| --- | --- | --- | --- |
| 描述表 `ops`（預設） | 不加 | `ops/sim_kernels.c` 的 C 描述表模組（不讀核心檔） | `LLM_SIM_OPS=1`（上游 `llm.c` 在 `LLM_HOST_UNIFIED_PTR` 下的開關，上游 `run_sim_selftest.sh` 也這樣用；上游自我測試有幾項只在它設定時檢查） |
| 補齊 `fill` | `--image-fill` | 核心檔，加上補齊與拿掉（1.2） | `KUDA_SIM_FILL_TWINS=1`、`KUDA_SIM_DROP_UNTWINNED=1`；清掉 `LLM_SIM_OPS` |
| 嚴格 `strict` | `--image-strict` | 核心檔，不補也不拿 | 清掉這三個 |

預設改成描述表模式的原因（合併 `f79e78c` 之後）：上游提交的 `kuda/cubin/ops.cubin` 含有沒有 C 對應版本的
核心（例如 `rms_rope_qk`），引擎讀核心檔時會選用它，模擬器發射時找不到，自我測試在 `qwen3 F32` 之後中止。
乾淨的上游樹（`--tree`）也一樣，原因在上游。模擬自我測試裡只有補齊模式讓引擎對著上游提交的核心檔查核心
名稱與參數版面，所以閘門（1.8）兩種都跑：描述表模式比 `selftest_sim.baseline`，補齊模式比
`selftest_sim.fill.baseline`。補齊與嚴格模式即使加了 `--keep-env` 也清掉 `LLM_SIM_OPS`（會印一行注意）。

**失敗鍵**：`<區段標題> :: <檢查名稱>`，兩者裡的數字都換成 `#`；同名的區段合併計數。

**比對規則**（都要成立才通過）：

1. 輸出裡有 `selftest: N passed, M failed` 這一行。
2. N 不少於基準的通過數，M 不多於基準的失敗數。
3. 這次的失敗鍵是基準失敗鍵的子集，而且每個鍵出現的次數不多於基準記錄的次數。
4. 基準記錄的每個區段都出現，通過數不變少；新的區段只列為「資訊」。
5. 含 `[PASS]`／`[FAIL]` 的行數等於摘要行的 N／M；看起來是失敗、卻整理不出鍵的行一律算失敗。
6. 輸出裡有 `load failed`、或程式被訊號中止，都算失敗。

基準裡失敗、這次通過的項目只列為「資訊」，並提示可以用 `--update` 更新基準。

**比對刻意不檢查的兩件事**（已知限制）：

- 失敗鍵不含位置，只比每個鍵的次數：已知的失敗換到同一個鍵的另一個位置、次數不變時，不會被發現。
- 不記錄已知失敗的數值（例如 `max_diff`）：已知的失敗在數值上變得更糟，也不會被發現。

原因：有幾個已知的失敗只差在捨入誤差，會隨編譯器與主機換位置；記錄位置或數值會讓基準時好時壞。
通過的檢查已經由引擎自己的容許誤差判定。

**已接受的中止**（基準裡最多一行 `abort <原因>`，只由 `--update --accept-abort` 寫入）：

- 用途：上游的狀態讓自我測試跑不到摘要行（例如合併上游之後某個模型載入失敗），而原因已經查明在上游。
  兩份基準目前都沒有中止記錄。
- 原因的寫法：模型載入失敗時是 `load failed: <模型檔>; kernels not supplied: <補不上的核心，排序>`；
  其他中止是最後一行 `llm: ...` 診斷（數字換成 `#`、路徑只留檔名）。中止位置是基準裡最後一個區段。
- 有這筆記錄時：這次必須在同一個區段之後、因同樣的原因中止；中止前的區段照規則 3、4 比對，規則 5
  只剩「整理不出鍵的失敗行算失敗」那一半。規則 1、2、規則 5 的行數核對不用；規則 6 的 `load failed`
  不算失敗（它就是記錄下來的原因），被訊號中止仍算失敗。通過時印出 `已接受的例外：<原因>`。
- 這次跑完了、或中止的原因或位置不同，都算失敗（`已接受的例外不再相符`），要重新審查：跑完了就用
  `--update` 重新記錄（這會拿掉中止記錄，閘門恢復完整比對）；還是中止、只是原因或位置不同，就先確認
  原因在上游，再用 `--update --accept-abort` 重新記錄。
- `--update` 只接受跑完的結果（有摘要行、沒有 `load failed`）；`--update --accept-abort` 在這次沒有
  中止時拒絕。

**清掉 `LLM_*` 環境變數**：引擎與命令列程式會讀一些 `LLM_*` 變數（例如 `LLM_PB`、`LLM_SPEC_*`），
它們會改變自我測試實際跑的內容。執行前，腳本掃描受測那份樹 `llm/libs` 與 `llm/bin` 原始碼裡的
`getenv("LLM_...")`，清掉其中有設定的變數，並印一行「注意」列出來。`--keep-env` 保留它們，但結果會
註明，而且不能和 `--update` 合用（基準不能記錄到被環境變數改過的結果）。

**補齊模式的記錄**：補齊模式列出核心檔缺少、已補上的核心，以及拿掉的核心；`--update` 把兩者寫進基準的
檔頭註解，但比對時只比數字，不比這兩份名單（已知限制：上游新加一個沒有 C 對應版本的核心時，它會被悄悄
拿掉，只有通過數可能變化）。`HOST_SIM_IMAGE=bsp` 時沒有補齊模式（腳本會提示，這次等於嚴格模式）。

**`--tree <目錄>`**：拿另一份 projects 檢出（例如同一個上游 commit 的乾淨樹）建置與執行，用這裡的
主機腳本、接合層與基準比對；用來分辨新的失敗是上游在這台主機上的差異，還是 fork 的退步。

**基準檔格式**（`#` 開頭是註解）：`passed <N>`、`failed <M>`、`section <通過> <失敗> <區段標題>`
（依出現順序）、`fail <次數> <鍵>`（依字典序）、最多一行 `abort <原因>`。

**`--selftest`** 用合成的輸出與基準，驗證比對邏輯本身（不建置、不執行 `llm`）。

結束碼：0 通過；1 退步（或拒絕用有問題的結果更新基準）；2 用法錯誤或基準檔有問題；3 建置失敗；
4 缺少前置條件（`system/` 或核心檔不存在）。其餘選項見 [llm/scripts/README.md](../scripts/README.md)。

### 1.5 B1 自檢：`kuda/backends/cuda_driver_b1/tests/run_selfcheck.sh`

不需要 NVIDIA 顯卡與工具鏈，用 `tests/mock_cuda/` 的假標頭與假驅動。它能證明「轉接層自己前後一致、
行為符合設計」，不能證明和真的 CUDA 完全相容。對新增友善的幾個部分：

- **[2] 符號**：不寫死個數（合併 `f79e78c` 之後是 24）。「用到的」＝以真顯卡設定編譯的每個使用端物件（`ENGINE TOK GGUF CLI
  SERVER` 與 targets.sh 的每個 `SRC_X_*` 元件，含 `X_MODS` 與模組工具的 `X_MOD_TOOLS`；只用於模擬器的 `X_KERNELS_SIM` 除外）的未定義
  `ku*` 符號；「提供的」＝轉接層
  物件定義的 `ku*` 符號。通過條件：用到的是提供的子集，而且提供的都是 `kuda/include/kuda.h` 宣告的
  函式（經過它的 `#define ku... ku..._v2` 別名）。沒有 `system/` 時 `CLI`、`SERVER` 略過。
  反向驗證的使用端以前呼叫 `kuMemsetD8` 與 `kuCtxSynchronize`；後者現在由轉接層提供，所以合併 `f79e78c`
  之後改成 `kuMemsetD8` 與 `kuStreamQuery`，那一行訊息跟著改（C2 看得到的差別；結束碼不變）。
- **[4] 反向驗證**：用 sed 改壞轉接層，單元測試必須失敗。除了原本的兩個（拿掉跨執行緒綁定、把發射排到別條
  stream），合併 `f79e78c` 之後加了四個：`kuCtxSynchronize` 不轉交驅動、`kuFuncGetAttribute` 轉交錯的屬性、
  occupancy 轉交錯的區塊大小、驅動的 719 原樣交給引擎。每個 sed 都必須真的改到檔案，否則判失敗（腳本過時）。
- **719 的對應**：引擎的 `CHECK()`（上游 `llm.c`）把 `KUDA_ERROR_LAUNCH_FAILED`（719）當成 GA10B 的假逾時，
  印 `(advisory #N, continuing)` 後繼續跑。官方驅動的 719 是核心真的出錯、context 已失效，之後每個呼叫都失敗。
  所以轉接層把驅動回報的 719 改成 `KUDA_ERROR_UNKNOWN`（999），讓引擎停下；`kuGetErrorString(999)` 這時回傳
  一段指出原本是 719 的文字；新的 context 重新開始。其他錯誤碼原樣轉交。RTX 5090 回報核心錯誤時用的是
  719 還是別的碼（例如 700），未在 RTX 5090 上驗證。
- **[7] build_cubins_sm120.sh 的流程**（用 `tests/fake_nvcc.sh`）：預期的彙總數由
  `kuda/scripts/ops_all.cu` 與 manifest 算出，不寫死；`FALLBACK_MANIFEST` 必須和
  `kernels.manifest` 逐行一致；`llm.c` 用 `CHECK(kuModuleGetFunction(...))` 取用的每個核心都要在
  `required` 組的檔裡；manifest 要涵蓋全部核心檔；彙總檔 `ops_llm.cu` 裡每個核心檔都在和 `ops_all.cu`
  相同的條件編譯之下（有拿掉條件編譯的對照組）；`rms_add.cu` 編不過時建置以結束碼 1 失敗（1.6）。實驗模組：全部編過時有 `ops_x.cubin`；用
  `FAKE_NVCC_FAIL=<某個 x 核心>` 讓它失敗時結束碼不變、`ops.cubin` 在、`ops_x.cubin` 不在、另外回報；
  命名不合規則的 `x_*.cu`（例如 `x_a-b.cu`）提醒後不採用；`OUT_DIR` 與 `X_OUT_DIR` 用不同寫法指向
  同一個目錄時，摘要照樣說 `llm_x` 會在那裡找到 `ops_x.cubin`。
- **假驅動的寬鬆模式**：只有 `MOCK_CUDA_ANY_KERNEL` 正好是 `1` 時，`cuModuleGetFunction` 把不認得
  的名稱解析成一個什麼都不做的函式；發射它照樣檢查每個執行緒的 context，但不排進佇列（假驅動的佇列
  只有 256 筆）。預設（嚴格）行為不變，單元測試會確認。`MOCK_CUDA_FAIL_ALLOC_AT=N` 讓第 N 次
  `cuMemAlloc` 失敗（反向驗證用）。`MOCK_CUDA_STICKY_719_AT=N` 讓第 N 次發射回報 719，之後那個 context
  上的每個呼叫都回報 719（模仿官方驅動）。假驅動另有每個核心的暫存器數與一個小的 occupancy 模型（每個區塊
  最多 1024 個執行緒、每個 SM 1536 個執行緒），給 `kuFuncGetAttribute` 與 occupancy 的測試用；這些數值是
  假驅動自己定的，不是從任何一張卡讀來的。
- **[8] 真顯卡建置的引擎載入煙霧測試**：[6] 對假驅動連結出的 `llm`，在寬鬆模式下跑
  `llm --selftest kuda/cubin/ops.cubin`（暫存目錄裡）。數值沒有意義，不看任何數值檢查。通過條件
  全部成立：(a) 結束碼 < 128 且不是逾時；(b) 有假驅動的結束報告 `mock: N no-op launches`，N > 0；
  (c) 至少進到一個檢查段落；(d) 沒有 `load failed`；(e) 沒有驅動呼叫失敗（引擎 `CHECK` 的錯誤行，或
  `llm: device alloc failed`）；(f) 有摘要行，或最後一行在允許清單 `SMOKE_ALLOWED_ABORTS` 裡（目前
  只有上游引擎和資料有關的 `llm: <架構> verify step of N tokens > M`）。判定規則另外用 10 份固定的
  記錄驗證；兩個對照組：不開寬鬆模式時必須因 `named symbol not found` 結束；讓第 150 次
  `cuMemAlloc` 失敗時必須判為失敗。沒有 `system/` 時 [6] 略過，[8] 裡需要 [6] 連結出的 `llm` 的三項
  （寬鬆模式的載入與兩個對照組）也略過，10 份固定記錄的判定照樣跑。它也是 `weights_bind()` 那個修正
  （1.1）的回歸測試。合併 `f79e78c` 之後另有一次執行：`MOCK_CUDA_STICKY_719_AT=200` 時，引擎必須自己以
  非零結束碼停下、印出指出 719 的 `CHECK` 錯誤行，而且不能印 `(advisory #N, continuing)`（時間上限
  `SMOKE_STICKY_TIMEOUT`，預設 300 秒）；沒有 `system/` 時這次也略過。
- 既有的 sed 變異測試照舊（它們比對確切的原始碼文字）。

### 1.6 `kuda/scripts/build_cubins_sm120.sh`：由 manifest 驅動

指令、環境變數、結束碼與產出都和以前一樣（C2）。合併 `f79e78c` 之後有兩處看得到的差別：`rms_add.cu`
編不過時結束碼是 1（以前是 0，見下面的例外）；「未分類」訊息裡的例子從 `optional rms_add.cu` 改成
`optional gelu_mul.cu`。

- `kuda/scripts/kernels.manifest`：每個核心檔一行 `<分組> <檔名.cu> [相依檔...]`。分組：
  `required`（`llm.c` 用 `CHECK` 取用，少了引擎不能啟動）、`optional`（少了會退回較慢的路徑，或只有
  某些架構載入時要；在註解裡寫出架構）、`other`（`ops_all.cu` 裡有、`llm` 用不到）、`gpu`（`ops/gpu/`
  的純 GPU 核心，只進 `ops_full.cubin`）。只有 `required` 失敗會讓建置失敗（結束碼 1）。
  例外：`rms_add.cu` 是 `llm.c` 從選用表取用的，卻列在 `required`。原因：三個融合核心 `rms_add`、
  `rms_add_scale`、`rms_add_scale_norm` 都缺時，引擎最後的退路（`k_rms` 再 `k_add`）在 `y == r` 時會蓋掉
  殘差，gemma4 的層尾正是這樣呼叫，於是 gemma4 照樣載入卻算出錯的 logits（上游的行為，應回報上游）。
  `rms_add.cu` 自己在 `y == r` 時是安全的，也沒有相依檔。合併 `f79e78c` 之後，manifest 是 56 行：
  14 個 `required`、32 個 `optional`、7 個 `other`、3 個 `gpu`。
- 彙總檔 `ops_llm.cu` 照抄 `ops_all.cu` 的 `#include` 行**與**條件編譯行（`#if`／`#ifdef`／`#ifndef`／
  `#elif`／`#else`／`#endif`）。原因：上游 `ops_all.cu` 把 `q4_0_gemv.cu` 放在 `#ifdef KUDACC_PORTABLE`
  裡（nvcc 不定義它），把 `q46k_gemv.cu`、`gemv_an.cu` 與純 GPU 區塊放在 `#ifndef KUDACC_AMDGPU` 裡；只抄
  `#include` 的話，sm_120 的 `ops.cubin` 會多出上游自己的 nvcc 建置不含的 `q4_0_gemv.cu`。`q4_0_gemv.cu`
  照樣逐檔試編。腳本印的「合併成單一檔案…N 個核心檔」數的是 `#include` 行，所以含被條件擋掉的檔。
- `kuda/libs/kuda/ops/`（或 `ops_all.cu`）裡有、manifest 沒列的核心檔一律當 `optional`（`ops/gpu/`
  底下的當 `gpu`），並標成「未分類」。原因：合併上游新加的核心時，腳本不會因此壞掉；B1 自檢 [7] 會
  要求事後補上分類。
- 逐檔試編透過產生的包裝檔 `$OUT_DIR/trial/<名稱>.cu`：先用絕對路徑引入每個（去重的）相依檔，再引入
  檔案本身；相依的相依會自動跟進。相依檔編不過時，依賴它的檔回報
  `失敗（相依 <檔名> 失敗）`，不當成另一個編譯失敗。`result.txt` 仍用 `<相對路徑>.cu` 的檔名。
- 另外依 `kuda/experimental/ops/manifest` 建實驗模組，輸出到
  `${X_OUT_DIR:-llm/build/cubin_<架構>}/ops_x.cubin`（git 不追蹤的位置，絕不是 `kuda/cubin/sm_120/`）。
  彙總檔 `ops_x_all.cu` 由腳本產生，用絕對路徑引入（所以 `FAKE_NVCC_FAIL=<名稱>` 能注入失敗）。
  每個檔先單獨試編，再把全部檔合併成一個編譯單元編成 `ops_x.cubin`。合併編譯失敗就沒有 `ops_x.cubin`
  （先前的那份也會先刪掉；實驗程式需要完整的模組）。單獨試編失敗、合併編譯卻成功時，`ops_x.cubin` 照樣
  產生，失敗的檔只列在摘要裡（`單獨編不過的：…`）；腳本開頭的註解寫的是「任何一處失敗就沒有」，和程式
  不一致。這部分的失敗都不改變結束碼，另外回報。
  命名不符合 `x_<名稱>.cu` 的檔與 manifest 行會提醒後不採用。
- 結束碼：0 有 `ops.cubin`；1 有必備核心編不過；2 工具鏈或輸出目錄、原始檔目錄、`ops_all.cu` 有問題；
  3 必備核心逐檔都過但合併失敗。結束碼 1 或 3 時不留 `ops.cubin`。

B1 自檢 [7] 用假的 nvcc 測這支腳本的流程。用真的 nvcc 13.5.79 也跑過：結束碼 0，56 個穩定核心檔與 8 個實驗核心檔全部通過；
產生的 cubin 沒有在顯卡上執行過。

### 1.7 API 鎖：`llm/scripts/host/api_lock.sh`

這是「不破壞穩定 API」的機械定義。鎖定的標頭：`kuda/include/kuda.h`、`kuda/include/kuda_sim.h`、
`llm/include/llm.h`、`llm/include/gguf.h`、`llm/include/tok.h`；鎖定檔在 `llm/scripts/host/locks/`
（`<標頭檔名>.lock`）。

**通過條件**：鎖定檔的每一行都還在目前的標頭裡（多出來的不管），而且沒有下面說的巨集遮蓋。

- 標頭存在卻沒有鎖定檔、鎖定檔裡一項都沒有、或標頭不見了但鎖定檔還在，都算失敗。鎖定檔只能用
  `--update` 建立或改寫（刻意改動 API 時才用，並在提交說明裡交代）。
- `--root <目錄>` 拿別的檢出（例如上游較新的標頭）來檢查。

**抽取規則**：

- 行尾反斜線接行先處理（和 C 一樣整個拿掉，不留空白），再去掉註解。
- `#ifdef __cplusplus` 區塊與 `extern "C"` 當成不存在；前置處理行只取 `#define` 與 `#undef`。
- 在大括號深度 0 以分號切出宣告，空白正規化。每一項一行：

  | 項目 | 內容 |
  | --- | --- |
  | `decl <宣告>` | 函式原型、typedef 等；參數名稱不計（改名不算破壞） |
  | `define <名稱> <值>` | 有值的 `#define`；整數字面值一律換成十進位；沒有值的不鎖 |
  | `enum <名稱> = <值>` | 列舉常數；沒寫值的照 C 規則推算 |
  | `struct <型別> #<序號> <成員>` | 結構成員：只能加在最後面（前綴規則） |

- **條件編譯**：`#if 0` 的內容當成不存在（`#else` 那段照常）；include guard 與 `__cplusplus` 區塊不算
  條件；其他 `#if`／`#ifdef`／`#ifndef`／`#elif`／`#else` 裡的項目前面加上 `cond <條件> `。所以把
  鎖定的項目移進新的條件裡，算「被移除」。
- **include guard**：第一個條件是 `#ifndef X`、`#if !defined(X)` 或 `#if !defined X`，下一個非空行是
  `#define X`（後面可以有值）；guard 前面可以有註解、空行、`#pragma once` 與 `#if 0 … #endif`。
- **`#undef` 與重新定義**：`#undef` 取消同一個標頭裡前面所有同名的 `#define`，所以 `#undef` 掉鎖定的
  define 算「被移除」，之後換值重新 `#define` 算「被改動」；沒有 `#undef` 直接換值重新 `#define` 也
  算「被改動」（只有最後一個算數）。用同一個值重新定義沒有影響。
- **巨集遮蓋**：任何一個鎖定標頭裡的 `#define`（含沒有值的、函式式的；guard 自己那一行除外）或
  `#undef`，名稱不能和鎖定的宣告、typedef、列舉常數、結構／union 的標籤或成員相同（名稱本身是鎖定的
  define 則除外）；不能 `#undef` 別的標頭鎖定的 define，也不能在別的標頭用不同的內容 `#define` 它
  （內容相同可以，比較時用正規化後的值）；不能在 guard 那一行以外 `#define` 任何鎖定標頭的 guard 名稱
  （那會讓標頭整個變空）。原因：這些都能在不碰到宣告文字的情況下改變使用端看到的 API。
- `kuda/libs/kuda/include/kuda_sim.h` 存在而且和 `kuda/include/kuda_sim.h` 不同時，印一行「注意」，
  不算失敗（主機建置只看 `kuda/include` 那份）。

`--selftest` 在暫存目錄寫自己的小標頭與鎖定檔，跑各種應該失敗與應該通過的改法（不讀目前的標頭）。
結束碼：0 通過；1 有項目被改動或移除（或自我測試失敗）；2 用法錯誤。

限制：鎖的是文字形式（宣告、值、成員順序），不檢查語意；行為由 1.4 把關。另外兩個已知的漏洞：鎖定的標頭新加一行 `#include`，被引入的檔（不是那五個鎖定的標頭之一）裡的 `#define` 遮蓋了鎖定的名稱或改了鎖定的值，檢查看不到，因為只讀那五個標頭的 `#define`／`#undef`；新加的 `#pragma`（例如 `#pragma pack(push,1)` 改了結構版面）也看不到，因為除了 guard 前面的 `#pragma once` 之外不讀 `#pragma`。兩種都還是通過（結束碼 0）；審查上游的標頭 diff 時要自己看新的 `#include` 與 `#pragma`。

### 1.8 一次跑完的離線閘門：`llm/scripts/check_host.sh`

「閘門」指每次提交前都要通過的離線檢查。它不需要顯卡，也不需要 CUDA Toolkit。

```sh
EWOKOS_SYS=<主倉庫>/system sh llm/scripts/check_host.sh
EWOKOS_SYS=<主倉庫>/system sh llm/scripts/check_host.sh --cc clang
```

依序跑七項，每項的完整輸出存在 `<輸出目錄>/<項目>.log`，最後印總表：

| 項目 | 內容 |
| --- | --- |
| `b1` | B1 自檢（1.5） |
| `selftest` | 模擬自我測試與基準（1.4）：不加選項時描述表模式（`selftest_sim.baseline`）與補齊模式（`selftest_sim.fill.baseline`）各跑一次，加上比對邏輯的 `--selftest`；`--image-fill` 只跑補齊模式，`--image-strict` 只跑嚴格模式 |
| `simimg` | 主機模擬接合層的測試（1.2） |
| `api` | API 鎖（1.7），加上 `--selftest` |
| `x` | 實驗層全部測試 `llm/experimental/tests/run.sh`（2.4） |
| `abi` | 實驗核心的參數版面檢查 `kuda/experimental/ops/tests/abi_check.sh`（2.2） |
| `rust` | Rust 工作區的測試 `llm/experimental/rust/tests/run.sh`（`fnet` 與 `kuda-cuda`）；沒有 cargo 時略過 |

**每一項的狀態**：

| 狀態 | 意思 |
| --- | --- |
| 通過 | 這一項跑完而且通過 |
| 失敗 | 這一項失敗、超過時間上限，或它的目錄還在、測試腳本卻不見了 |
| 略過 | 缺少前置條件：例如沒有 `system/` 時 selftest 略過；clang 不支援 CUDA 時 abi 略過；`llm/experimental`、`kuda/experimental` 或 `kuda/backends/sim_host` 整個不存在時對應的項略過 |
| 未執行 | 被 `--only`／`--skip` 排除 |

- **部分略過**：這一項通過，但裡面有小項略過（b1 的記錄裡有略過訊息、x 的結果是
  `結果：通過（N 項略過）`）。
- **已接受的例外**：selftest 用了基準裡的中止記錄（1.4）時，那一列仍是「通過」，但說明帶著
  `已接受的例外：…`。

**最後一行**（只有一種是乾淨的全綠）：

- `結果：全部通過`：每一項都通過，沒有略過、部分略過、未執行、已接受的例外。
- `結果：通過（<…>）`：沒有失敗；括號裡依序列出 `N 項略過`、`N 項部分略過：<項目>`、
  `N 項未執行：<項目>`、`N 項用了已接受的例外：selftest`（有的才列，以「；」分隔）。
- `結果：有 N 項失敗（記錄在 <輸出目錄>）`。

結束碼：0 沒有失敗（略過、部分略過、未執行、已接受的例外都不算失敗）；1 至少一項失敗；2 用法錯誤
（含 `--only`／`--skip` 沒選到任何項目、`CHECK_HOST_STEP_TIMEOUT` 不是非負整數）、路徑含空白、輸出目錄
無法建立。

**時間上限**：有 `timeout` 指令時，每一項最多跑 `CHECK_HOST_STEP_TIMEOUT` 秒（預設 3600；0 表示不設
上限），超過的項目列為失敗。

**selftest 兩次執行的合併**：任何一次失敗就失敗；否則任何一次回報缺少前置條件（結束碼 4）就略過；
都通過才通過。

**路徑**：輸出目錄是 `CHECK_HOST_OUT`（預設 `llm/build/check_host`）；所有記錄與建置、執行目錄都在它
底下，所以同一份檢出可以用不同的 `CHECK_HOST_OUT` 同時跑兩次。`EWOKOS_SYS` 與 `CHECK_HOST_OUT` 的
相對路徑以執行時的目前目錄為準，傳給各項之前換成絕對路徑。projects、`system/` 與輸出目錄的路徑不能
含空白。腳本可以從任何目錄執行。

**`LLMX_NO_WRAP`**：閘門一律跑完整的 test_dev，所以跑 x 之前若有設定就清掉，並印一行「注意」（2.4）。

---

## 2. 實驗層：機制

### 2.1 政策

- **穩定**：`kuda.h`、`kuda_sim.h`、`llm.h`、`gguf.h`、`tok.h`，穩定核心模組 `ops.cubin`，既有的命令列
  程式與文件裡的腳本。只能新增，由 1.7 與 1.4 把關。
- **實驗**：`kuda/experimental/` 與 `llm/experimental/` 底下的一切：自己的版本化標頭
  （`LLM_EXT_API_VERSION`、`LLMX_SPEED_API_VERSION`，以及模組的 `FNET_API_VERSION`、`CEQL_API_VERSION`）、自己的核心模組 `ops_x`、自己的執行檔
  `llm_x`、自己的測試。可以在 commit 之間改變或消失；絕不連結進 `llm`、`llm_server` 或開發板的建置
  （上游的 Makefile 不會進這些目錄）。升格成穩定版是另一個刻意的改動。

### 2.2 實驗核心：`kuda/experimental/ops/`

（怎麼加一個核心、四個登記處：[kuda/experimental/README.md](../../kuda/experimental/README.md)。）

- **單一原始檔**：一個核心一個檔 `x_<名稱>.cu`（名稱只用英數字與底線），定義正好一個
  `extern "C" __global__` 入口，名稱就是 `x_<名稱>`。nvcc 把它編成 CUDA；`cc -x c -DKUDA_SIM` 經過
  `kuda/libs/kuda/ops/kuda_sim_shim.h` 把它編成 C 對應版本。共用的東西放 `x_common.h`。
- **核心規則**：資料是 fp32；參數只能是指標、int、float；用 `__restrict__`（不用 C99 的
  `restrict`），不用 VLA，不假設 fast-math。一個核心是下面兩種之一：
  (a) 每個執行緒各自獨立（沒有共享記憶體、`__syncthreads`、atomic、warp 指令；模擬器依序跑執行緒），
  一份原始碼同時是 GPU 版與 C 對應版本；
  (b) `#ifndef KUDA_SIM` 底下的 GPU 本體加 `#else` 底下的 C 對應版本（純量參考）。GPU 本體可以用共享記憶體
  （`X_SHARED`，每個 CTA 靜態加動態最多 48 KB：B1 沒有 `kuFuncSetAttribute`，C6 的 24 個函式裡也沒有它）、
  barrier、warp 指令、atomic、`__threadfence`、`cp.async`、mbarrier 與 bulk 複製、`mma.sync`，全部經過
  `kuda/experimental/ops/x_gpu.h`，不寫內嵌組合語言；每個浮點乘、加與融合乘加都寫成 `__fmul_rn`／
  `__fadd_rn`／`__fmaf_rn`，nvcc 沒有合併的自由。
  原因：循序模擬器只證明 C 對應版本，拿新的 C 對應版本和舊的比，等於拿兩個參考互比，證明不了 GPU 上的
  程式。(b) 的 GPU 本體由 `kuda/experimental/emu/` 的 SIMT 模擬器在主機上執行（`ops/tests/test_*.cpp`，
  主機閘門 `x` 每個一列）：和照文件順序寫的主機實作逐位元比較，加上對雙精度參考推導出來的誤差界；
  和穩定核心之間只比容許誤差。模擬器也會抓共享記憶體越界、未對齊、未初始化、非同步複製未完成就讀、
  缺少同步與超過 48 KB（kuda/experimental/README.md 5.7）。真卡上的逐位元結果待 RTX 5090 實測。
- **參數版面**：`param_size = sizeof(宣告的型別)`，依宣告順序（指標 8，int／float 4），每個參數對齊
  到自己的大小，最多 32 個參數；模組最多 64 個核心（`abi_check.sh` 與 `test_xkernels` 檢查的上限；核心的
  `KUDA_MAX_KERNELS` 在合併 `f79e78c` 之後是 128，這兩個檢查還是 64，比核心嚴）。
- **發射**：(a) 一維，block 256（(b) 的發射形狀寫在核心檔開頭）；核心裡的元素索引是 64 位元
  `X_GID = (long long)blockIdx.x * blockDim.x + threadIdx.x`，超出範圍的執行緒直接返回；維度的乘積
  一律用 long long 算（`X_COUNT2`）。
- **登記**：`xkernels.h`（C 原型與 `extern const struct kuda_sim_module kuda_sim_module_ops_x;`）、
  `sim_xkernels.c`（描述表與解包函式，用 `PTR`／`INT`／`FLT` 依自然對齊的位移取參數）、`manifest`
  （格式同 1.6；全部是 `optional`）、`tests/test_xkernels.c` 的 `g_expect[]`（核心集合、`nparams`、
  `param_size[]` 必須和 3.4 一致）。
- **載入**：CPU 模擬建置**一律**用 `kuModuleLoadData(&mod, &kuda_sim_module_ops_x)`（描述表模組；
  模擬器上的映像模組只能綁穩定核心的 C 對應版本），所以 `--module` 在模擬版會被接受並忽略，印一行
  提示。真顯卡建置用 `kuModuleLoad("<路徑>/ops_x.cubin")`，在同一個 context 裡載入第二個模組。
  穩定的 `ops.cubin` 不動。
- **ABI 檢查** `kuda/experimental/ops/tests/abi_check.sh`（POSIX sh + awk）：
  1. manifest：目錄裡每個 `x_*.cu` 都要列，列的都要存在，分組合法、不重複；命名不合規則的檔或 manifest
     行算失敗（命名不合規則的 `x_*.cu` 只回報一次，不做後面的檢查）。
  2. 描述表：`nparams` 等於 `param_size` 的個數，每個大小是 4 或 8，最多 32 個參數、64 個核心。
  3. PTX：用 `clang -x cuda --cuda-device-only -S`（搭配 `tests/cuda_stub/` 的替身標頭，不需要 CUDA
     SDK）把每個檔編成 PTX，入口名稱與每個 `.param` 的寬度必須和 `param_size[]` 完全一樣。
  4. 合併：像 `build_cubins_sm120.sh` 那樣把全部核心檔引入同一個編譯單元，要編得過，入口不變。

  沒有可用的 clang、或 clang 不能產生 NVPTX 時印「略過」，結束碼 0。預設 `--cuda-gpu-arch=sm_90`
  （`.param` 版面和架構無關）。原因：模擬器靠描述表打包參數，真卡靠 nvcc 編出來的版面；兩邊不一致時
  模擬「看起來正常」，到真卡才讀錯參數。這支腳本沒有內建的自我測試。

### 2.3 引擎擴充介面：不改 `llm.c` 的「單一編譯單元」

- `llm/experimental/engine/llm_ext_unit.c` ＝ `#include "../../libs/engine/src/llm.c"` 再
  `#include "llm_hook.inc"`、`"llm_ext.inc"`、`"llm_x5090.inc"`。實驗執行檔編它**取代** `llm.c`（絕不兩個都編）；
  穩定版建置（預設的 `LLM_ENGINE=stable` 與板端建置）完全不碰它，只有明寫 `LLM_ENGINE=ext` 的主機建置才讓
  `llm`、`llm_server` 編它（2.5）。上游改了擴充函式用到的內部名稱時，只有實驗建置會在編譯時失敗。
- `llm_ext.inc` 不引入任何系統標頭（尤其不引入 `<unistd.h>`：它的 `dup()` 和引擎檔案層級的 `dup`
  衝突），不使用也不重新定義引擎的 `CHECK`（它會結束行程），不呼叫 `exit()`，自己定義的名稱都以
  `llm_ext_`／`ext_` 開頭。
- 介面：[include/llm_ext.h](include/llm_ext.h)。成功回傳 0、錯誤回傳 -1。
  - `llm_ext_device`：引擎借出的 context 與 stream（C6）。
  - `llm_ext_head`：lm_head 的描述：`output.weight`，沒有時是共用的 `token_embd.weight`（tied）；
    名稱、架構、檔案裡的型別、rows＝dims[1]（詞彙數）、cols＝dims[0]（隱藏維度）、是否 tied、
    `final_softcap`。設了 `LLM_Q4F`（引擎上傳時重新量化並改寫張量型別）時回傳 -1。
  - `llm_ext_head_rows_f32`：讀 head 的 `[row0, row0+nrows)` 列並反量化成 f32。從**檔案**的位元組讀
    （`gguf_tensor_read` + `ggml_dequantize`），每列的位元組數由檔案型別算（區塊大小／型別大小；
    BF16、F16 每元素 2 位元組），不用 `llm.c` 的 `row_bytes()`（那是裝置上的版面），也不經過
    `weight_host()`（它會快取整個張量、出錯時結束行程）。tied 的 head 給原始的 `token_embd` 列
    （不乘 embedding scale）。架構不在允許清單、設了 `LLM_Q4F`、型別不支援、或範圍與形狀有問題時
    回傳 -1。支援的型別：F32、F16、BF16、Q4_0、Q8_0、Q4_K、Q5_K、Q6_K。
  - `llm_ext_hidden`：檢查 `0 <= tok < n_vocab`；架構不在**允許清單**
    {llama, mistral, qwen2, qwen3, gemma, gemma2, phi3}（以架構名稱 strcmp 比對；gemma4 與之後上游新加
    的架構預設不支援）時回傳 -1；然後呼叫**公開的** `llm_step(e, tok, pos, NULL)`（保留它的範圍檢查與
    上游加的任何記帳），同步引擎的 stream，交出 `dxn`（最後一層 norm 之後的隱藏狀態，裝置指標，只到下
    一次引擎呼叫前有效）。
  - `llm_ext_reset_decode_state`：清掉黏著的 greedy 狀態（`gpu_greedy`）。任何一次 greedy 產生之後，
    `llm_step` 只寫 argmax、**不寫** logits，要再用 logits 前先呼叫它。
- 單一編譯單元以外的程式（speed 函式庫、`llm_x`、測試）只看 `llm.h`、`llm_ext.h`、`llmx_speed.h`、
  `kuda.h`。
- 引擎的單一編譯單元和 `bin/llm/llm.c` 絕不放在同一個編譯單元（上游 CLI 引入 `<unistd.h>`）；測試用
  的合成模型產生器放在另一個編譯單元 `llm/experimental/tests/cli_unit.c`。

### 2.4 建置、測試與實驗模組慣例

- `sh llm/experimental/build.sh <sim|cuda> [--tests]`（source `targets.sh`）產生
  `llm/build/x_<sim|cuda>/llm_x`；`--tests`（只限 sim）另外建全部測試程式。cuda 版連結 B1 轉接層；
  沒有 CUDA SDK 時用 `CUDA_MOCK=1` 改連 B1 的假驅動（輸出到 `llm/build/x_cuda_mock/`），離線檢查
  連結與 C6 的 24 個函式。
- `sh llm/experimental/tests/run.sh` 建置並執行全部實驗測試（CPU 模擬）、`llm_x` 煙霧測試，以及假驅動
  版的連結與執行檢查，最後印總表。輸出在 `X_TESTS_OUT`（預設 `llm/build/x_tests_run`；通用的
  `OUT_DIR` 不讀），每個測試程式與煙霧測試命令的時間上限是 `X_TEST_TIMEOUT`（預設 1800 秒）。
- `LLMX_NO_WRAP=1`：test_dev 不用 GNU ld 的 `--wrap`，少跑故障注入與裝置記憶體帳目的檢查；總表會多一列
  `test_dev_wrap` 略過，結果不會是「全部通過」。閘門（1.8）會清掉它。
- **實驗模組慣例**（再加一個演算法時用；不必改任何清單）：

  | 位置 | 怎麼用 |
  | --- | --- |
  | `llm/experimental/<模組>/src/*.c` | sim 與 cuda 兩種建置都用和 speed 一樣的旗標編譯（`SRC_X_MODS`）；編不過就是建置失敗 |
  | `llm/experimental/<模組>/include/` | 自動加進 include 路徑 |
  | `llm/experimental/<模組>/tests/test_*.c` | 每個檔建成一個測試程式，在自己的空目錄裡執行，唯一的參數是 `kuda/cubin` 目錄；結束碼 0、最後一行 `<名稱>: N passed, M failed`（名稱＝檔名去掉 `test_` 與 `.c`）且 M＝0、N>0、沒有留下暫存檔，才算通過。`tests/run.sh` 給每個測試程式環境變數 `X_MOD_BIN`（模擬版模組工具所在目錄的絕對路徑）、`X_MOD_SRC`（受測這棵樹的 `llm/experimental`，絕對路徑，只能讀；給測試找模組裡不必建置的檔案，例如 Python 橋接）與 `X_TEST_CC`（這次的 C 編譯器，可能含參數） |
  | `llm/experimental/<模組>/bin/<工具>.c` | 每個檔是一個命令列工具：sim 建置（有沒有 `--tests` 都一樣）把它和模組測試連結的同一組東西連結成 `<OUT_DIR>/<工具>`；cuda 建置只編譯它（`SRC_X_MOD_TOOLS`、`X_MOD_TOOL_NAMES`）。建不起來時總表列一列失敗的 `tool:<工具>` |

  `<模組>` 不能叫 `engine`、`bin`、`include`、`tests`（`speed`、`formula`、`ceql` 是既有的模組）；測試程式不能和既有的
  測試同名；工具不能和別的工具、`llm_x`、`mksyn`、測試程式、`obj`、`targets.status` 同名。只有 `bin/` 的目錄
  也算模組。有 `src/*.c` 或 `bin/*.c` 卻沒有測試的模組，總表列一列「略過」；模組測試因為主機缺少條件而略過的小項
  各印一行以「略過 」開頭的訊息，總表另外列一列 `test_<名稱>_skips`「略過」（備註寫行數，執行時在下面印出前 10 行，
  其餘的只在記錄裡）。B1 自檢 [2] 會用 `X_MODS` 與 `X_MOD_TOOLS`
  元件檢查模組與工具只用了 C6 的函式。模組的程式只透過 `llm.h`、`llm_ext.h`、`llmx_speed.h`、`kuda.h` 使用引擎與裝置；
  需要新核心時照 2.2 加進 `ops_x`。
  模組測試與工具都連結「全部編譯成功的模組」的目的檔（一個模組不必知道別的模組在不在），代價是：某個模組編得過、
  卻有沒定義的符號時，每一個模組測試與工具都會連結失敗，總表不指出是哪個模組（README 第 7 節）。

### 2.5 `llm` 與 `llm_server` 的引擎選項：`LLM_ENGINE` 與 `LLM_X5090`

- `llm/scripts/host/build.sh`（sim、cuda）與 `llm/scripts/build_linux_5090.sh` 讀 `LLM_ENGINE`：不設、空字串或
  `stable` 時一切照舊（C2：同樣的編譯指令、訊息、產出與結束碼）；`ext` 時 `SRC_ENGINE` 換成 `SRC_X_ENGINE`、
  include 加上 `INC_X`，sim 的後端另外加 `SRC_X_KERNELS_SIM`；其他值結束碼 2。`ext` 在編譯前比對 `llm.c` 的取樣程式碼與
  `sampler/tests/test_sampler_exact.c` 的逐字副本，不同就結束碼 1。可以和 `KUDA_CUDA_IMPL=rust` 一起用。
- 取樣器：`llm_ext_unit.c` 用函式型巨集 `sample_token(a, b, c)` 把 `llm.c` 裡的定義改名成
  `llmx_stable_sample_token`、把每個呼叫轉給 `llmx_sample_route`（見 README 4.8）。`llm.c` 不改（C1）。
  上游改了 `sample_token` 的名稱、參數、回傳型別或呼叫的寫法時，實驗建置在編譯時失敗；改了本體時 `build.sh` 停止、
  `sampler_exact` 測試失敗。結果逐位元相同，所以實驗版引擎預設就用快速取樣器，`LLM_EXT_SAMPLER=stable` 改回。
  兩個取樣器的 token 照設計相同，比 token 看不出哪一個在跑，所以 `llmx_sample_route` 依實際執行的那一個計數
  （`llm_ext_sampler_calls`；`LLM_EXT_CENSUS=1` 時 `llm_free` 印出），`engine_ab` 用它確認路由。以 `-ffast-math` 或
  `-ffinite-math-only` 編譯時（`__FAST_MATH__`／`__FINITE_MATH_ONLY__`）逐位元相同的前提不成立，一律用穩定版。
- `LLM_X5090=1` 只是一組預設值：設定檔 `sm120`（`LLM_EXT_PROFILE` 有設時以它為準）與內建轉接函式的取代
  （`LLM_EXT_SUBST` 有設時以它為準，否則各組看 `LLM_EXT_X_ATTN`、`LLM_EXT_X_MV`、`LLM_EXT_X_ARGMAX`）。
  只取代穩定版模組也有的核心；永遠不打開 `LLM_EXT_SPEC`（會改變演算法的東西）。不設時實驗版引擎和穩定版跑同樣的核心。
  「有設」包括空字串，意思是關（每個變數都一樣）。退回穩定版核心只涵蓋 `kuLaunchKernel` 在呼叫當下回報的錯誤。
- 找到的 `ops_x.cubin` 不檢查版本，只確認核心名稱存在：更新樹之後要重新產生（沒有 ABI 版本標記；要加的話得在
  `ops_x` 裡放一個帶版本號的標記核心，用 `kuModuleGetFunction` 查，這會動到 manifest、描述表與 ABI 檢查，還沒做）。
- `ops_x.cubin` 的找法（真顯卡）：`llm_ext_subst_module` 的路徑、`LLM_EXT_XMODULE`、穩定版核心檔所在目錄、
  `kuda/cubin/<架構>` 對應的 `llm/build/cubin_<架構>`；檔案要讀得到才算找到。模擬建置用內建的描述表，
  只有設了 `LLM_EXT_XMODULE`（或 `llm_ext_subst_module`）時改讀那個檔。
- 每次 `llm_load` 印一行 `llm_ext：引擎 ext；…`，寫出設定檔、已登記的取代（載入時換好的，不代表執行過；執行過的看發射統計）、
  引擎沒有查詢的、拒絕的項目與原因（模組載入失敗時含驅動的錯誤名稱 `kuGetErrorString`）、取樣器。
- 檢查：`llm/experimental/tests/engine_ab.sh`（`x` 步驟的 `engine_ab` 一列）與 `rust/kuda-cuda/tests/run.sh` [6]。

---

## 3. 實驗層：三個演算法（`llm/experimental/speed/`）

介面：[speed/include/llmx_speed.h](speed/include/llmx_speed.h)（確切的函式簽名與語意以它為準）。
符號：N 個位置、詞彙數 V、隱藏維度 E；`H[N,E]`、`W[V,E]` 列優先；logits `z_n = W h_n`；一個 chunk 是
W 的 C 列。損失與梯度都是對 N 取平均。原始檔：`speed/src/llmx_ref.c`（主機上的 double 參考實作，只依賴
libm）、`speed/src/llmx_fold.c`（GGUF 折疊工具，用 `gguf.h`）、`speed/src/llmx_dev.c`（裝置路徑，只用
`kuda.h`）、`speed/src/llmx_host.h`（參考實作與裝置路徑共用的每列主機公式，確保「裝置 == 參考」比的是
核心，而不是兩份手寫的代數）。這些程式不能用 `-ffast-math` 編（`llmx_host.h` 會擋下）。

### 3.1 RMSNorm 權重折疊

`Linear_W(RMSNorm_g(x)) = (W diag(g)) (x / sqrt(mean(x^2) + eps))`。GGUF 的 dims[0] 是列長＝輸入
特徵數，所以 `W[r,j] *= g[j]`，然後把 norm 的權重設成 1.0。

`llmx_fold_gguf(in, out, ...)`：寫出 GGUF 的副本，只改被折疊張量的內容（大小、型別、位移、metadata
都不變；串流處理，不把整個檔讀進記憶體；改名到 `out` 之前重讀兩個檔確認其他位元組都沒變）。

- 支援的架構：llama、mistral、qwen2、qwen3、phi3。每層的計畫（名稱照引擎 `weights_bind()` 綁的）：
  `blk.L.attn_norm.weight` → `attn_q`／`attn_k`／`attn_v.weight`（phi3：合併的 `attn_qkv.weight`）；
  `blk.L.ffn_norm.weight` → `ffn_gate`／`ffn_up.weight`（phi3：合併的 gate+up `ffn_up.weight`）；
  `output_norm.weight` → `output.weight`，只在那個張量存在時（untied head；絕不折進 tied 的
  `token_embd.weight`）。
- **全有或全無**：一個 norm 只有在它是 F32、一維、長度 n_embd，而且**每個**使用它的張量都存在、是 F32、
  二維、dims[0] == n_embd 時才折疊；否則 norm 與它的使用者都保持逐位元組不變，並在報告裡寫原因。原因：
  量化（或 F16、BF16）的權重要重新量化才能乘進去，那不是無損的。已經全是 1.0 的 norm 不動（再折一次
  不改變任何東西）。QK-norm 與 post-norm 後面不接 Linear，從不折疊；bias 在 GEMV 之後加，不受影響。
- **拒絕**：gemma、gemma2、gemma4 與其他不認得的架構（它們的 norm 權重在這個引擎裡用 (weight-1) 的
  慣例，還有額外的圖形部件，折出來的檔沒有可攜性）：回傳 -1、`refused = 1`、不建立輸出檔。輸入與輸出
  是同一個檔（同一路徑，或指向同一個 inode）也拒絕。

**測試斷言**（不是速度）：

- test_ref：FP64 的 RMSNorm→Linear 組合，`max|dy|/max|y| <= 1e-14`。
- test_fold：折出來的使用者權重是正確捨入的 f32 乘積 `W[r][j]*g[j]`（逐位元相等）；折過的 norm 是
  1.0；其他每個位元組都沒變（metadata、張量目錄、padding、沒折的張量、檔尾）；報告的計數；拒絕時沒有
  輸出檔；錯誤路徑；冪等；張量內容互相重疊的檔一律回傳 -1、沒有輸出檔、輸入不變。
- test_e2e (d)：F32 的 llama、mistral、qwen2、qwen3、phi3 合成模型折疊後，經引擎的 double 參考前向
  （`llm_ref_forward`）`max|dz|/max|z| <= 1e-6`，經裝置前向（`llm_step`，模擬器）`<= 1e-5`；top-2
  差距大於 `1e-4*max|z|` 的位置 argmax 相同；再折一次逐位元組相同；量化模型什麼都不折、輸出逐位元組
  相同、logits 完全相同；gemma、gemma2、gemma4 拒絕且沒有輸出檔。

**在這個引擎裡不會省下任何工作**：引擎的 RMSNorm 核心（`rmsnorm`、`add_rmsnorm` 一類）在同一趟裡
正規化並乘上權重 g；折疊後 g 是 1.0，但核心照樣讀它、照樣乘，發射次數與記憶體讀寫都不變。這裡落地的
是準確的轉換與部署工具，沒有量測過任何加速。

### 3.2 分塊線性交叉熵

`L = (1/N) Σ_n ( LSE_v(z_n) - z_n[y_n] )`。LSE 沿詞彙分塊「線上」累加，所以 N×V 的 logits 從來不會
整個存在（峰值 N×C）。

- 梯度：`dL/dz = (softmax(z_n) - onehot(y_n)) / N`；`gH = Σ_塊 P_b W_b`；`gW_b = P_b^T H`。
- **線上 LSE**：每列狀態 (m, s)，`LSE = m + log(s)`。初值 m = -inf、s = 0。加一塊：cm = 這塊的最大值；
  cm == -inf 時不變；mn = max(m, cm)；loc = Σ exp(z - mn)（區域累加器）；s = s·exp(m - mn) + loc；
  m = mn。最後 `LSE = s > 0 ? m + log(s) : -inf`。對 cm 的檢查避免整塊被遮掉時算出 exp(-inf - -inf)
  = NaN。`x_lse_acc` 用 f32 實作同一條規則。
- 主機檢查 `0 <= y_n < V`，否則 -1。
- **裝置路徑** `llmx_dev_ce`，C = min(chunk, V)，裝置上唯一的 logits 緩衝區是 N×C：
  - pass 1（每塊，W 的列 `[v0, v0+c)`）：`x_gemm_nt(H, W_b → Z)`；有限值檢查（`x_gemm_nn_acc` 把整塊
    logits 乘上一行 1，累加每列總和到 fin[N]）；`x_lse_acc(Z → mx, s)`；`x_gather(Z, y, k=1, off=v0 → zy)`。
  - 主機：讀回 mx、s、fin、zy（zy 先用 `kuMemsetD32` 填 NaN `0x7fc00000`，剩下 NaN 就是錯誤）；fin
    不是有限值就回傳 -1；以 double 算 `LSE_n = mx + log(s)`、損失；上傳 lse（float）、coef = 1/N 與
    val = -1/N。
  - pass 2（只在要 gH 或回呼時）：gH 清零；每塊 `x_gemm_nt`；`x_softmax_scale(Z, lse, coef)`；
    `x_scatter_add(Z, y, k=1, off=v0, val)`；`x_gemm_nn_acc(Z, W_b → gH)`；有回呼時再
    `x_gemm_tn(Z, H → gWb[c,E])`、同步、`cb(user, v0, c, gWb)`。
  - 有限值檢查是唯一比上面的原始排程多出來的步驟：沒有它，NaN 的 logits 會被 `x_lse_acc` 悄悄跳過
    （NaN 從不大於 -inf），非有限的 H 或 W 會得到一個看似合理的損失，而不是參考實作會回的錯誤。
  - 峰值 logits 緩衝區 `N*min(C,V)*4` 位元組，記在 `llmx_dev_stats.peak_logit_bytes`（不分塊要
    `N*V*4`，記在 `full_logit_bytes`）。
  - **分塊 GEMM（選用）**：`llmx_dev_open` 時 `LLMX_DEV_TILED=1`（沒設時 `LLM_X5090=1`）把兩遍的
    `x_gemm_nt`、pass 2 的 `x_gemm_nn_acc(Z, W_b → gH)` 與 `x_gemm_tn` 換成 3.4 的 `_tile` 版本，一個輸出分塊
    一個 CTA；有限值檢查不換。排程、緩衝區、發射次數不變。每個輸出的捨入規則相同（一個累加器、k 由小到大的
    fma），真卡上預期和未分塊的結果逐位元相同（nvcc 對未分塊迴圈的 FMA 合併；未在 RTX 5090 上驗證）；模擬器上
    兩種模式跑同一份 C 對應版本，test_dev 檢查逐位元相同。3.3 的 KL 用同一組 GEMM，所以一樣適用。
  - **另外三個選用部分**（`llmx_dev_open` 時讀；`LLM_X5090` 不打開它們；說明在 README 4.2）：
    `LLMX_DEV_KEEP=1` 讓暫存區留在 handle 裡、只會變大（`llmx_dev_trim` 釋放），結果逐位元相同；
    `LLMX_DEV_STORE_Z=1` 在兩遍時把第 1 遍每塊的 logits 存進 N×V 的緩衝區（第 b 塊在 `N*v0` 的位置），pass 2
    不再跑 `x_gemm_nt`，結果逐位元相同（KL 第 1 遍的 −∞ 遮罩正好被 pass 2 的 `x_scatter_set` 蓋掉）；N×V×4 超過
    `LLMX_DEV_STORE_Z_MB`（預設 1024 MiB）而且不只一塊時照原排程，`llmx_dev_stats.stored_logits` 記下用了哪一種；
    `LLMX_DEV_FUSED_P1=1` 把 CE 的 pass 1 每塊改成 `x_ce_p1_tile`（logits 分塊、收尾時寫每列每 32 欄的最大值、
    exp 總和與有限值旗標，順便取 z[y]）＋`x_lse_fold`（每列一個 CTA 用固定樹狀順序併進 `(mx, s, fin)`），取代有限值
    檢查、`x_lse_acc` 與 `x_gather`。**這一項改變 fp32 捨入**（總和順序見 `kuda/experimental/ops/x_ce_p1.h`），
    損失只在上面的容許誤差內和預設模式一致；fin 變成旗標（+0 或 NaN），所以每個 logit 有限、只是加總溢位的列會被接受。
    KL 的 pass 1 不融合（要在分塊裡套用 top-K 遮罩，沒有做）。都未在 RTX 5090 上驗證。

**測試斷言**：

- test_ref（FP64）：分塊 == 不分塊，chunk ∈ {1, 2, 5, 7, V-1, V, V+11, 1000}（含不整除 V 的），損失
  相對誤差與梯度（以範數比）`<= 1e-13`；中心差分（h = 1e-6）絕對誤差 `<= 1e-7`。
- test_dev（裝置在模擬器上，對 FP64 參考；參考拿到的是同樣的 f32 值轉成 double）：矩陣
  N {1, 3, 64} × V {1, 2, 53, 257, 1000} × E {1, 8, 256} × logits 尺度 {小、大（max|z|≈50）}
  × chunk {1, 7, 64, V-1, V, V+5, 4096}。**接受標準**：`|dL| <= 1e-5 * max(1, |L|)`；梯度
  `max|dev - ref| / max|ref| <= 3e-5`。
- 沒有達到梯度標準的，只能經下面兩條**明確計數**的備用規則接受（總結裡會印出，從不悄悄通過）：
  - **抵消尺度**：改用 `Σ|G||W|`（gH）或 `Σ|G||H|`（gW）當分母，仍是 3e-5。對任何形狀都成立：f32 內積
    的誤差 `<= ~u·Σ|項|`，不論結果多小。用在梯度是互相抵消的和的情形。
  - **f32 解析度下限**：lse 依設計以 f32 傳給核心，每個梯度元素帶著約 `2^-24 * max(1, |lse|) / N` 的
    絕對誤差；幾乎收斂的列梯度就是這個大小。誤差在這個下限的 4 倍以內就接受。

  參考梯度整個小於 `FLT_MIN` 的，用 `FLT_MIN` 當分母。備用規則的使用次數與最差值有上限，超過就是測試
  失敗：抵消尺度最多 130 次、它們在原標準下的最差值 `<= 1e-3`；解析度下限最多 45 次、最差誤差／下限
  `<= 0.40`、原標準下的最差值 `<= 8e-3`（`test_dev.c` 的 `FB_*` 常數）。資料用固定的種子，所以在同一種
  建置下次數是確定的；精度退步會表現成更多備用次數或更大的誤差。
- test_dev 用 `--wrap` 建置時（預設），另外攔截 `llmx_dev.c` 的 ku* 呼叫：任何路徑都沒有洩漏、單次呼叫
  的裝置記憶體峰值在文件寫的上限內、chunk < V 時沒有任何一次配置大到 N×V；對一次執行的第 k 個 ku*
  呼叫注入失敗，每個 k 都要回傳 -1、有訊息、沒有洩漏（最後清理用的同步除外）。

### 3.3 top-K 加 tail 桶的 KL（白箱蒸餾，同一份詞彙）

**老師資料**（每個位置，`struct llmx_topk`）：K 個不重複的 id 組成 S，老師在 S 上的 logits，
`logZ_T`＝老師整列的 LSE，可選的 `log p_T(tail)`。`p_T(v) = exp(z_T[v] - logZ_T)`（v ∈ S）；
`p_T(tail) = exp(log_ptail)`，沒給時是 `max(0, 1 - Σ_S p_T)`（tail 很小時會失去精度）。

```
KL_tail = Σ_{v∈S} p_T(v) log(p_T(v)/p_S(v)) + p_T(tail) log(p_T(tail)/q_tail),   q_tail = p_S(tail)
```

**它到底是什麼**：KL_tail 正好是 `KL(C(p_T) || C(p_S))`，也就是把老師與學生都粗化成 K+1 個結果
（K 個保留的 token 加一個 tail 桶）之後的 KL 散度。由 log-sum 不等式，
`KL_full = KL_tail + p_T(tail) · KL(p_T(·|tail) || p_S(·|tail)) >= KL_tail`，
等號只在兩個 tail 內的條件分佈形狀相同時成立。所以它是全詞彙 KL 的**下界**，**不是**全詞彙 KL 本身。
和「重新正規化的 top-K KL」相比，它沒有重新正規化的偏差：
`KL_tail = KL_bin(P_T(S) || P_S(S)) + P_T(S) · KL_renorm`。
這是數學上的性質，不是品質的結果：負責人自己的隔離主張清單（quarantined claims）的 C6 項記載，在一次比較裡尾桶這一組
輸給了有偏的 top-k 那一組，而那次比較本身已經標成無效、必須重跑，所以不能宣稱尾桶損失在品質上有任何優勢
（這裡的 C6 是那份清單的編號，不是規則 C6）。

**對學生 logits 的梯度**：u ∈ S 時 `p_S(u) - p_T(u)`；u ∉ S 時 `p_S(u)(1 - r)`，
`r = p_T(tail)/q_tail`。對 N 取平均。

**數值做法**（不用截斷）：

- `log q_tail = LSE_tail - LSE`，LSE_tail 是對 v ∉ S 的第二個、遮罩過的線上 LSE（不用 `1 - Σ p_S`）。
- `log p_T - log p_S` 以 `(z_T - logZ_T) - (z_S - LSE)` 形成，不經過 exp／log 來回。
- `p_T(tail) <= 0` 時 tail 項與 r 都是 0。
- 每列送給 pass 2 的值都在主機上以 double 算：`lse_eff = LSE - log|1 - r|`、
  `coef = sign(1 - r)/N`（r == 1 時是 0，lse_eff = LSE）、`val_i = (p_S(i) - p_T(i))/N`；
  `log|1 - r|` 由 log r 經 log1p／expm1 算出，r 本身從不以浮點數形成（學生 tail 比老師小 1e-300 倍也
  不會溢位）。pass 2 對每個詞彙元素算 `g[u] = exp(z_u - lse_eff)·coef`，再把 S 上的元素**覆寫**成 val。
- **裝置上的 log q_tail**：f32 的 `LSE_tail - LSE` 帶著幾個 ulp(|LSE|) 的絕對誤差，而 tail 梯度因子
  (1 - r) 在 r 接近 1 時對 q_tail 很敏感。所以裝置路徑在 `P_S(S) <= 1/2` 且 tail 不空時改用
  `LSE + log1p(-P_S(S))`，其他情形（包括 q_tail 很小的所有情形）用遮罩 LSE。兩者是同一個量的準確寫法；
  double 參考實作不受影響。

**老師資料的檢查**（參考實作與裝置路徑都做，不合法回傳 -1，裝置路徑在 `llmx_dev_error` 寫出是哪一列）：

- 結構：1 <= K <= V，`ids`／`logit`／`logZ` 不是空指標，id 在 `[0, V)` 而且同一列不重複，老師 logits
  不是 NaN 或 +inf（-inf 代表機率 0），logZ 是有限值，`log_ptail` 不是 NaN 或 +inf。
- 分佈：以 double 算 `p_T(i) = exp(logit[i] - logZ)`，容許誤差 `LLMX_TEACHER_TOL`＝`1e-2`
  （`llmx_speed.h`）。下列任何一條成立就拒絕：
  - 某個 `logit[i] - logZ > LLMX_TEACHER_TOL`（單一桶明顯大於 1）；
  - 給了 `log_ptail` 而 `log_ptail > LLMX_TEACHER_TOL`；
  - 給了 `log_ptail` 而 `|Σ_S p_T(i) + exp(log_ptail) - 1| > LLMX_TEACHER_TOL`；
  - 沒給 `log_ptail` 而 `Σ_S p_T(i) > 1 + LLMX_TEACHER_TOL`；
  - K == V、給了 `log_ptail` 而 `exp(log_ptail) > LLMX_TEACHER_TOL`；
  - K == V、沒給 `log_ptail` 而 `|Σ_S p_T(i) - 1| > LLMX_TEACHER_TOL`（沒有 tail 能接住少掉的質量；結果和 `log_ptail = -INFINITY` 相同）。
- **K == V 的規則**：學生的 tail 是空的，所以老師的 tail 項整個拿掉。通過上面檢查的 `log_ptail`（tail
  質量 `<= LLMX_TEACHER_TOL`，例如別的工具算出來的捨入殘值 `log(1e-16)`）一律當成 0 質量，參考實作與
  裝置路徑做法相同；損失與梯度和 `log_ptail = -INFINITY`（或 NULL）時一樣。
- **老師不會被重新正規化**：在容許誤差內，損失就是上面公式套在給定的桶上；回傳的梯度只在桶加起來
  正好是 1 時才是損失的精確導數，否則少了 `p_S(u)(Σ_S p_T(i) + p_T(tail) - 1)/N` 這一項（用
  `llmx_topk_from_logits` 產生的老師資料，這一項在捨入誤差的等級）。

**裝置路徑** `llmx_dev_kl_tail`，每塊：

- pass 1：`x_gemm_nt`；有限值檢查（同 3.2）；`x_lse_acc`（全列狀態）；`x_gather(Z, ids, K, off → zS)`；
  `x_scatter_set(Z, ids, K, off, -inf)`；`x_lse_acc`（tail 狀態）。
- 主機：每列以 `llmx_host.h` 的 `llmx_kl_row_host` 算上面的公式與損失。
- pass 2：`x_gemm_nt`；`x_softmax_scale(Z, lse_eff, coef)`；`x_scatter_set(Z, ids, K, off, val)`；
  `x_gemm_nn_acc → gH`；需要時 `x_gemm_tn → cb`。

**測試斷言**：

- test_ref（FP64）：KL_tail 等於直接算的 K+1 桶 KL（`<= 1e-13`）；隨機情形 KL_tail <= KL_full，條件
  tail 相同時兩者相等；`KL_tail = KL_bin + P_T(S)·KL_renorm`（`<= 1e-12`）；中心差分梯度
  （`<= 1e-7`）；學生 == 老師時損失與梯度為 0；logits 在 ±700 時仍是有限值。
- **算例** V=3、K=2、老師 logits (0, 0, 0)、學生 (0, 0, -5)：KL_renorm = 0，
  KL_tail = KL_full = 1.2645648698，梯度 (0.164988, 0.164988, -0.329976)。test_ref、test_dev、
  `llm_x selftest` 都檢查它。
- test_dev：裝置對參考，接受標準與備用規則同 3.2；每個 K ∈ {1, 2, 8, 32, V}（K <= V），給與不給
  `log_ptail`；老師 id 打亂順序，跨越塊的邊界；學生 tail 很小（q_tail < 1e-7）；**r 接近 1** 的一組
  （|log r| 約 1e-3）只用原標準、不用任何備用規則；K == V 而老師 tail 質量超過 `LLMX_TEACHER_TOL`
  必須回傳 -1，較小的被拿掉、結果和 NULL 相同。

### 3.4 實驗核心模組 `ops_x`（fp32）

確切的簽名（都是 `extern "C"`，方括號是 param_size）：

```
x_gemm_nt      (const float *A, const float *B, float *C, int M, int N, int K)          [8,8,8,4,4,4]
               C[m,n]  = Σ_k A[m,k]*B[n,k]      每 (m,n) 一個執行緒   （logits 塊 = H · W_b^T）
x_gemm_nn_acc  (const float *A, const float *B, float *C, int M, int N, int K)          [8,8,8,4,4,4]
               C[m,n] += Σ_k A[m,k]*B[k,n]      每 (m,n) 一個執行緒   （gH += P · W_b）
x_gemm_tn      (const float *A, const float *B, float *C, int M, int N, int K)          [8,8,8,4,4,4]
               C[m,n]  = Σ_k A[k,m]*B[k,n]      每 (m,n) 一個執行緒   （gW_b = P^T · H）
x_lse_acc      (const float *Z, int rows, int cols, float *mx, float *s)                [8,4,4,8,8]
               每列：用 Z[r,:] 更新 (mx[r], s[r]) 的線上 LSE（3.2 的規則，略過 -inf）   每列一個執行緒
x_gather       (const float *Z, int rows, int cols, const int *idx, int k, int off, float *out)  [8,4,4,8,4,4,8]
               idx-off 在 [0,cols) 時 out[r*k+i] = Z[r, idx[r*k+i]-off]，否則不動     每 (r,i) 一個執行緒
x_softmax_scale(float *Z, int rows, int cols, const float *lse, const float *coef)      [8,4,4,8,8]
               Z[r,c] = exp(Z[r,c] - lse[r]) * coef[r]                                 每 (r,c) 一個執行緒
x_scatter_add  (float *Z, int rows, int cols, const int *idx, int k, int off, const float *val)  [8,4,4,8,4,4,8]
               在範圍內時 Z[r, idx[r*k+i]-off] += val[r*k+i]       每列一個執行緒，依序處理 i（沒有競爭）
x_scatter_set  （同上的簽名）在範圍內時 Z[r, idx[r*k+i]-off] = val[r*k+i]          每列一個執行緒
x_gemm_nt_tile / x_gemm_nn_acc_tile / x_gemm_tn_tile
               （和上面三個 GEMM 相同的簽名與語意）[8,8,8,4,4,4]；GPU 本體＋C 對應版本，block 256、任意 1-D grid
               （grid-stride 走過輸出分塊）；每個輸出 acc = +0，k 由小到大 acc = fma(a, b, acc)（x_gemm_tile.h）
x_attn_split   (const float *q, const float *K, const float *V, float *out, int heads, int kv_heads, int hd,
                int plen, int maxpos, float scale, float *ws, int nsplit, const int *plen_dev)
                                                                                       [8,8,8,8,4,4,4,4,4,4,8,4,8]
               GQA 解碼注意力，位置分段，最後一個 CTA 合併   grid kv_heads*nsplit，block 32..256
x_q4k_mv       (const uint8_t *W0, float *y0, int N0, const uint8_t *W1, float *y1, int N1,
                const uint8_t *W2, float *y2, int N2, const float *x, int K, int ks, int row0,
                unsigned long long *amx, int fin)                                      [8,8,4,8,8,4,8,8,4,8,4,4,4,8,4]
               最多三個 packed Q4_K 矩陣的 y = W x，分段 K，可合併 argmax   block 128
x_q6k_mv       （同上的簽名，Q6_K）                                                     [8,8,4,8,8,4,8,8,4,8,4,4,4,8,4]
x_argmax       (const float *x, int n, int *out, unsigned long long *ws)               [8,4,8,8]
               argmax_f32 的規則，多個 CTA，ws[0..1] 的票號選出最後一個 CTA   block 256
x_xquant       (const float *x, uint8_t *dig, int T, int K)                            [8,8,4,4]
               T 欄 x 的數位槽（每欄每個超區塊 1280 位元組）   每個 (欄, 超區塊) 一個 warp，block 128
x_q4k_gemm     (const uint8_t *W, const float *x, const uint8_t *dig, float *y, int T, int N, int K, int ks)
                                                                                       [8,8,8,8,4,4,4,4]
               T 欄的 Y = W X，一個 packed Q4_K 矩陣，讀 x_xquant 的數位槽   block 128
x_q6k_gemm     （同上的簽名，Q6_K）                                                     [8,8,8,8,4,4,4,4]
```

後面七個是給實驗版引擎取代穩定核心或填多欄槽位用的，有 GPU 本體（`kuda/experimental/README.md` 第 1 節）；
語意、發射形狀與別名規則寫在各自 `.cu` 檔的開頭。

**主機端規則**：`kernelParams` 的每個元素指向型別**正好**是那個參數型別的主機物件（`int` 區域變數、
`CUdeviceptr` 區域變數）；大小與 block 數用 `size_t`／`long long` 算；單次發射的 block 數超過
`0x7fffffff` 就拒絕（在呼叫回呼之前就先檢查）；N、V、E、K 都要放得進 int；H、W、gH 要 4 位元組對齊，
gH 不能和 H 或 W 重疊。

前八個核心是參考等級：正確、簡單，**沒有調校**（不用張量核心、不做 tiling；`x_gemm_tn` 以跨步讀 A）。
三個 `_tile` 版本是 SIMT 分塊（共享記憶體兩個緩衝區、16 寬的 k 段），沒有張量核心、沒有 split-K，
它們的 GPU 本體由 SIMT 模擬器對主機的 fma 規則逐位元證明；速度待 RTX 5090 實測。
真卡上的結果用和模擬器相同的 fp32 容許誤差比對，不期待和模擬器逐位元相同（FMA 合併、裝置 expf 的
ulp）。效能工作要等真的 RTX 5090。

### 3.5 實驗命令列程式 `llm/experimental/bin/llm_x/llm_x.c`

訊息是正體中文；結束碼 0 成功、1 失敗（含「這個模型不能用這條路徑」的拒絕）、2 用法錯誤。

```
llm_x selftest [--module <ops_x.cubin>]
llm_x fold <in.gguf> <out.gguf>
llm_x ce <model.gguf> --cubin <ops.cubin|目錄> --ids a,b,c[,...] [--module <ops_x.cubin>] [--chunk C] [--ctx n] [--check]
llm_x bench [--n N] [--v V] [--e E] [--k K] [--chunk C] [--iters I] [--module <ops_x.cubin>]
```

- `selftest`：三個演算法的快速內建檢查（主機參考與裝置路徑，含 3.3 的算例；容許誤差同 3.2）；最後
  一行 `llm_x selftest: N passed, M failed`。自己建立並銷毀 context，不載入引擎。
- `fold`：3.1 的折疊工具，印出每個張量的決定。
- `ce`：id 序列的平均下一個 token 交叉熵。隱藏狀態用 `llm_ext_hidden`，head 列用
  `llm_ext_head_rows_f32` 以 f32 上傳，再用 3.2 的分塊裝置 CE。架構不在 2.3 的允許清單、
  `final_softcap > 0`（logits 不再是 W·h）、或設了 `LLM_Q4F` 時拒絕。n 個 id 給 N = n-1 個位置；
  N 不能超過引擎的 KV 長度。`--chunk` 預設 4096。`--check` 另外用穩定版 `llm_step` 的 logits 算一次 CE
  比對（容許誤差見 3.6(b)）；這只接受穩定版能正確計算的 head 型別 F32、BF16、Q8_0、Q4_K、Q6_K，
  其他型別拒絕（引擎會把其他量化的 head 交給 Q6_K 的核心，讀錯位元組；那是引擎的問題，這裡不修）。
  實驗核心模組在載入 head 之前就開啟，找不到時立刻失敗。
- `bench`：合成的大小；印出每種設定每次的毫秒數、發射次數、logits 緩衝區峰值位元組（由大小算出，
  分塊與不分塊對照）。文件裡的
  RTX 5090 表格在真卡實測之前一律是「待 RTX 5090 實測」。
- **模組**：模擬版一律用內建的 `ops_x`，`--module` 被忽略並印出提示。真顯卡版：`selftest`、`bench`
  要用 `--module` 指定 `ops_x.cubin`；`ce` 沒給 `--module` 時依序找 `<穩定版核心檔所在目錄>/ops_x.cubin`，
  以及穩定版核心檔在 `kuda/cubin/<架構>/` 時的 `llm/build/cubin_<架構>/ops_x.cubin`
  （`build_cubins_sm120.sh` 預設寫的位置）；都沒有就是用法錯誤（結束碼 2）。

### 3.6 和穩定引擎接起來的端對端測試

`llm/experimental/tests/` 底下，都在 CPU 模擬器上跑；引擎是單例，模型一次載入一個：

- `test_ext.c` ＝ 這個檔 + `llm_ext_unit.c`（引擎加擴充函式）+ `cli_unit.c`（穩定 CLI 改名成
  `llm_cli_main`，提供合成 GGUF 產生器；另一個編譯單元，見 2.3）。
- `test_e2e.c` ＝ 這個檔（`#include` 了 `llm_x.c` 並把 main 改名，所以測的就是 `llm_x ce` 的那段程式）
  + `llm_ext_unit.c` + `cli_unit.c` + speed 函式庫。
- 合成模型家族：llama、mistral、qwen2（唯一 untied head 的）、qwen3、phi3，F32 與量化各一；gemma、
  gemma2、gemma4 用在拒絕的檢查。

檢查項（程式碼引用 3.6(a)、3.6(b) 指的是這裡）：

- **(a)** head 列 · `llm_ext_hidden`（以 double 累加，再套 softcap）== 剛載入、沒有做過 greedy 產生的
  引擎上 `llm_step` 的 logits；每個 logit 的絕對誤差：量化 head `<= 1e-3`，F32 head 更嚴（`1e-4`）。
  在 test_ext (b)。
- **(b)** 對模型 head 做分塊裝置 CE == 由**穩定版** `llm_step` logits 算的 CE：F32 head
  `|ΔCE| <= 1e-5 * max(1, CE)`，量化 head `<= 1e-4 * max(1, CE)`；chunk ∈ {1, 7, 64, V-1, V, V+11}；
  CE 的梯度 gH 對 `(softmax - onehot)/N` 乘 head 列：F32 `<= 3e-5`、量化 `<= 1e-4`（以範數比）。
  KL：老師＝同家族另一種精度（同一份詞彙），K ∈ {1, 8, V}，裝置對 `llm_step` logits 上的參考，同樣的
  容許誤差；老師 == 學生時參考損失 `<= 1e-12`、裝置損失 `<= 1e-5`、`max|gH| <= 1e-4`。在 test_e2e (b)。
  `llm_x ce --check` 用同一組容許誤差。
- **(c)** `llm_ext_hidden` 之後的產生結果，和沒有呼叫它的新引擎相同（KV 記帳沒有被打亂）；greedy 產生
  之後 `llm_step` 不寫 logits，`llm_ext_reset_decode_state` 之後恢復。在 test_ext (d)、(e)。
- **(d)** 折疊經過引擎（3.1 的容許誤差與拒絕）。在 test_e2e (d)。
- **(e)** 拒絕：softcap（gemma、gemma2）、允許清單外的架構（gemma4）、id 超出範圍、id 太少、位置數超過
  KV 長度；拒絕之後引擎照常可用。在 test_e2e (e)；`llm_ext_*` 本身的拒絕（壞 token、位置、範圍、空指標、
  過期的引擎、`LLM_Q4F`）在 test_ext (c)。
- **(f)** `--check` 接受的 head 型別（`x_stable_head_ok`）：F32、BF16、Q8_0、Q4_K、Q6_K 接受；測試
  另外確認 F16、Q4_0、Q5_0、Q5_K 拒絕。在 test_e2e (f)。test_ext (g) 另外把 F16、BF16、Q8_0 的 head
  手動寫進檔案，確認 `llm_ext_head_rows_f32` 和測試自己對同一批位元組的參考反量化完全相同。

### 3.7 自足的實驗模組：`formula` 與 `ceql`

這兩個模組照 2.4 的慣例加入，只用 C 標準函式庫（`ceql` 另用 libm），不引用引擎或 KUDA 的任何標頭，
不呼叫任何 `ku*` 函式，也不需要 `ops_x` 的核心；`src/` 與 `include/` 可以原樣搬到別的專案。它們是依照數學定義
寫的參考實作，介面與規範寫在各自的標頭裡（以標頭為準）：

- `formula`（[formula/include/fnet.h](formula/include/fnet.h)）：無分支（C 原始碼裡沒有依輸入而定的分支；
  機器碼由測試在 `-O0`、`-Og`、`-O2` 檢查）的分段稀疏公式網路。標頭第 2 節是
  float 運算順序的規範（分開乘加與融合乘加兩種模式），第 3 節是 `.fnet` 文字格式與上限。產生的 C 程式碼和
  `fnet_eval` 做完全相同的運算。
- `ceql`（[ceql/include/ceql.h](ceql/include/ceql.h)）：CEQL 基底 phi_inv(u; δ) = u / (u² + δ²) 與
  phi_log(u; δ) = ½ log(u² + δ²)，它們的精確導數與神經元的前向／反向。**只放基底**：原始研究裡的樹狀執行器、
  多起點搜尋與訓練器沒有足夠精確的描述，沒有實作，也不應該猜著補上。

兩個模組都是照公式寫的參考實作，不是原始研究的程式碼；這裡沒有任何訓練好的模型、訓練器，或把現有模型檔轉成
`.fnet` 的轉換器（`formula` 的函數形式出自這個 fork 的作者的研究裡的「Piecewise FormulaNet V5」，只是形式的出處）。其他機器上的
量測沒有在這裡重現，也不寫進文件。

**`formula` 的 Python 橋接 `formula/py/fnetpy.py`。** 一個不必建置的 Python 檔（3.8 以上、只用標準函式庫，numpy 可有
可無），把呼叫端的模型陣列寫成 `.fnet`，也能讀、檢查、求值，並和 `fnetc` 逐位元比對。設計上的理由：

- **給一個寫明的交換版面，而不是轉換器。** 這裡沒有任何現有的模型檔或訓練框架的格式可以照著轉；猜一個轉換器只會
  變成沒有人用過、也驗證不了的程式。所以橋接只定義兩種有文件、可以機械檢查的輸入：一般的 Python 資料（索引規則、
  閘的位元順序、嚴格比較、binary32 值都寫在 docstring 與 README 4.5），以及這個模組自己約定的 npz 版面（訓練程式
  可以直接 `numpy.savez`）。規則的權威是 fnet.h 第 3 節；Python 的讀入器逐步照 C 讀入器寫，接受與否、錯誤訊息都和
  `fnetc check` 對照過，寫出的位元組和 `fnet_write_mem` 相同。不認得的鍵或陣列名稱一律是錯誤，打錯字不會被悄悄忽略。
- **binary32 的值在進來時就捨入一次。** 模型裡存的就是 C 求值器用的 float；十進位文字、`Fraction`、`Decimal`、大整數都從
  它的精確值捨入一次，不經過 binary64 再捨入，所以 Python 寫出的檔與 C 讀到的值沒有第二次捨入的差別。融合乘加模式用
  有理數算每一步再捨入一次，所以不需要 numpy，也不依賴主機的 `fma`。
- **閘門把 `python3` 當成可有可無。** 主機閘門的其他部分只需要 C 工具鏈；在沒有 Python 的機器（例如只裝了建置工具的
  容器）上，讓整個 `x` 步驟失敗會把一個選用的附件變成必要條件。所以 `test_formula` 找不到 `python3`（或版本太舊、
  跑不起來、沒有 numpy）時印 `略過` 行，`tests/run.sh` 列 `test_formula_skips`，結果是 `結果：通過（1 項略過）`：
  不算失敗，但也不是「全部通過」，維護者看得到少檢查了什麼。測試用 `python3 -B` 執行，並檢查原始碼目錄裡沒有留下
  `__pycache__`／`.pyc`（C4：建置產物不進檢出）。

使用方式、測試實際檢查的條件與限制見 [README.md](README.md) 4.5 與 4.6。

---

## 4. 文件與維護

### 4.1 實驗層的文件

[README.md](README.md)：這一層是什麼、承諾什麼、目錄結構、建置與測試、三個演算法與兩個自足模組、怎麼加一個新演算法、
已知限制、RTX 5090 結果表（格子都是「待 RTX 5090 實測」）。核心的規則在
[kuda/experimental/README.md](../../kuda/experimental/README.md)。數字只寫在這台主機量到的，並附上
重現的指令。

### 4.2 後端

[kuda/backends/README.md](../../kuda/backends/README.md)：`cuda_driver_b1`（在真的 CUDA Driver API
上以連結時替換 libkuda，RTX 5090 走的路）與 `sim_host`（模擬器的映像載入、裝置模型、補齊與拿掉模式和它的測試）。

### 4.3 RTX 5090

[README_5090.md](../../kuda/backends/cuda_driver_b1/README_5090.md)：在 Linux 加 RTX 5090 的機器上把
整套建置起來並逐步驗證的指南（包括建 `ops_x.cubin` 與 `llm_x selftest --module` 那一步）。

### 4.4 接手的人

[CLAUDE.md](../../CLAUDE.md)（projects 根目錄）：fork 加了什麼、上游與 fork 的檔案歸屬、規則、每次提交前
要跑的檢查、文件在哪。合併上游之後的步驟（兩個倉庫的合併順序、1.8 的閘門、逐項查明原因、產生的檔的步驟）寫在
[llm/scripts/README.md](../scripts/README.md) 第 6 節；主倉庫那邊的合併只會在子模組指標 `projects` 上衝突。

### 4.5 主倉庫

主倉庫的 wiki 有一對附錄頁介紹主機閘門與實驗層，並連到 projects 裡的這些文件。

### 4.6 不在這一層範圍內的事

- 在真卡上的任何量測（速度、記憶體、每秒 token 數）：待 RTX 5090 實測。
- 依 RTX 5090 的 SM 數重新調校 GEMV 的發射形狀。
- 上游的檔（例如上游提交的測試執行檔）：依 C1 不動。
- `formula` 模組的訓練或蒸餾、把其他格式的模型轉成 `.fnet` 的轉換器、SIMD 版本的求值器；`ceql` 模組的樹狀
  執行器、多起點搜尋與訓練器（3.7）。
