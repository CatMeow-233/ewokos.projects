# kuda/experimental：實驗核心模組 `ops_x`

這個目錄放 KUDA 的**實驗核心**（kernel，在 GPU 上跑的函式）。它們編成一個獨立的模組 `ops_x`，
只給 `llm/experimental/` 的實驗程式用（分塊交叉熵與 top-K 加 tail 桶的 KL，見
[llm/experimental/README.md](../../llm/experimental/README.md)）。

這份文件寫給要新增或修改實驗核心的人：命名、manifest、新增一個核心要改的四個地方、離線的 ABI 檢查、
怎麼建置與載入，以及限制。設計上的依據是 [DESIGN 2.2 與 3.4](../../llm/experimental/DESIGN.md)。

> 這些核心都**未在 RTX 5090 上驗證**。在這裡它們只以兩種方式編譯過：用 `cc -DKUDA_SIM` 編成 C 對應
> 版本在 CPU 模擬器上測試，以及編成裝置碼：閘門用 clang 編成 PTX 做參數版面檢查，另外用真的 nvcc 13.5.79 建過
> sm_120 的 `ops_x.cubin`（8 個核心都通過，沒有在顯卡上執行過）。

以下指令都在 projects 根目錄執行。

## 1. `ops_x` 是什麼，為什麼和穩定核心分開

穩定核心在 `kuda/libs/kuda/ops/`（上游的檔），編成 `ops.cubin`，由 `llm` 載入。實驗核心不放進去，
而是另外編成 `ops_x.cubin`，在同一個 context 裡當作**第二個模組**載入。分開的理由：

- **不改上游的檔**。`kuda/libs`、`kuda/include`、`kuda/cubin` 屬於上游；實驗核心只能新增在 fork 自己的目錄。
- **穩定版的行為不變**。`ops.cubin` 的內容、`llm` 與 `llm_server` 的建置都不受實驗核心影響。
  `ops_x` 編不過時，`kuda/scripts/build_cubins_sm120.sh` 的結束碼不變，`ops.cubin` 照樣產生。
- **名稱不會互相洩漏**。測試會確認：經由穩定模組找不到任何 `x_` 核心，經由 `ops_x` 也找不到
  `vec_add`、`gemm`、`softmax`、`rmsnorm` 這些穩定核心，兩個模組的發射可以交錯進行。
- **CPU 模擬器的核心表有上限**。模擬器每個模組最多 `KUDA_MAX_KERNELS` 個核心（在
  `kuda/libs/kuda/src/internal.h`；合併上游 `f79e78c` 之後是 128，之前是 64）。上游提交的 `kuda/cubin/ops.cubin`
  合併之前剛好用完 64 格，現在是 92 個核心；而且上游隨時可能再加。`ops_x` 是另一個模組，有自己的核心表。

現有 8 個核心，都是**參考等級**：正確、簡單，沒有調校（不用張量核心、不做 tiling）。

| 核心 | 做什麼 | 參數大小 |
|---|---|---|
| `x_gemm_nt` | `C[m,n] = Σ_k A[m,k]*B[n,k]` | `[8,8,8,4,4,4]` |
| `x_gemm_nn_acc` | `C[m,n] += Σ_k A[m,k]*B[k,n]` | `[8,8,8,4,4,4]` |
| `x_gemm_tn` | `C[m,n] = Σ_k A[k,m]*B[k,n]` | `[8,8,8,4,4,4]` |
| `x_lse_acc` | 用一塊 logits（chunk）更新每一列的線上 log-sum-exp 狀態 `(mx, s)`；一個執行緒負責一列 | `[8,4,4,8,8]` |
| `x_gather` | 從 logits 區塊取出指定 id 的值 | `[8,4,4,8,4,4,8]` |
| `x_softmax_scale` | `Z = expf(Z - lse[r]) * coef[r]`（原地） | `[8,4,4,8,8]` |
| `x_scatter_add` | 對指定 id 的位置加上一個值 | `[8,4,4,8,4,4,8]` |
| `x_scatter_set` | 把指定 id 的位置設成一個值 | `[8,4,4,8,4,4,8]` |

「參數大小」是每個參數的位元組數，依宣告順序：指標 8，`int` 與 `float` 4。每個核心的語意、發射形狀與
別名規則寫在它自己的 `.cu` 檔開頭。

## 2. 目錄

| 路徑 | 內容 |
|---|---|
| `ops/x_<名稱>.cu` | 一個檔一個核心 |
| `ops/x_common.h` | 所有核心共用的巨集 `X_GID`、`X_COUNT2`，以及這個目錄的核心規則 |
| `ops/manifest` | 核心檔清單與分組 |
| `ops/xkernels.h` | 每個核心的 C 原型，以及描述表模組 `kuda_sim_module_ops_x` 的宣告 |
| `ops/sim_xkernels.c` | 模擬器用的描述表：核心名稱、參數個數、各參數大小、解包參數的呼叫函式 |
| `ops/tests/test_xkernels.c` | CPU 模擬器上的測試：描述表、兩個模組並存、每個核心的數值 |
| `ops/tests/abi_check.sh` | 離線的參數 ABI 檢查（用 clang 編 PTX） |
| `ops/tests/cuda_stub/` | `abi_check.sh` 用的替身標頭，不需要 CUDA SDK |

## 3. 命名與核心規則

**命名。** 核心檔一律叫 `x_<名稱>.cu`，`<名稱>` 只用英文字母、數字與底線。檔裡正好定義一個
`extern "C" __global__` 入口，名稱就是 `x_<名稱>`。不符合的檔不會被採用：`abi_check.sh` 判失敗，
`build_cubins_sm120.sh` 提醒後不編進 `ops_x.cubin`。

**單一原始檔。** 同一個 `.cu` 檔有兩種編法：

- nvcc（CUDA C++）：全部核心檔合成一個編譯單元，編成 `ops_x.cubin`。
- `cc -x c -DKUDA_SIM`（C99）：每個檔各自編成 C 對應版本（C twin），讓 CPU 模擬器執行。
  `x_common.h` 在 `KUDA_SIM` 下引入 `kuda/libs/kuda/ops/kuda_sim_shim.h`，把 `__global__`、
  `blockIdx` 這些 CUDA 名稱對應到 C。

**`x_common.h` 寫的規則**（模擬器依序跑每個執行緒，所以只允許彼此獨立的執行緒）：

- 每個執行緒各自獨立：不用 `__shared__`、`__syncthreads`、atomic、warp 指令。
- 資料是 fp32；參數只能是指標、`int`、`float`；入口要 `extern "C"`。
- 一維發射，慣例是 block 256。元素索引用 64 位元的 `X_GID`，超出範圍的執行緒直接返回。
- 維度的乘積一律用 `long long` 算。`X_COUNT2(a, b)` 在任一維度不是正數時給 0，
  不會讓兩個負數乘成正數。
- 用 `__restrict__`（不用 C99 的 `restrict`），不用可變長度陣列，不假設 fast-math。

**合併成一個編譯單元。** nvcc 建 `ops_x.cubin` 時把全部核心檔 `#include` 進同一個檔。
所以 `x_common.h` 有 include guard；核心檔裡自己的輔助函式名稱不能和別的檔重複。
`abi_check.sh` 的第 4 步會用同樣的方式合併編譯一次，抓這類衝突。

## 4. manifest

`ops/manifest` 一行一個核心檔，格式和 `kuda/scripts/kernels.manifest` 相同：

```
<分組> <檔名> [相依檔...]
```

分組只能是 `required`、`optional`、`other`、`gpu`，`#` 之後是註解。實驗核心**一律寫 `optional`**：
實驗模組編不過，永遠不會讓穩定建置失敗。`x_common.h` 是標頭，不列。
目錄裡有 `x_*.cu` 卻沒列在 manifest，`abi_check.sh` 判失敗；manifest 的順序就是合併成
`ops_x_all.cu` 的順序。

## 5. 新增一個核心：新檔加四個地方

下面用現有的 `x_softmax_scale` 當例子。新核心叫 `x_<名稱>`，先寫好 `ops/x_<名稱>.cu`
（照抄一個現有檔的骨架：`#include "x_common.h"`，`KUDA_SIM` 下再引入 `xkernels.h`，
入口包在 `extern "C"` 裡），然後改這四個地方。

### 5.1 `ops/manifest`：一行

```
optional x_softmax_scale.cu
```

### 5.2 `ops/xkernels.h`：C 原型

註解裡寫上參數大小，方便對照描述表：

```c
/* Z = expf(Z - lse[r]) * coef[r]   thread per (r,c)                [8,4,4,8,8] */
void x_softmax_scale(float *Z, int rows, int cols, const float *lse,
                     const float *coef);
```

### 5.3 `ops/sim_xkernels.c`：呼叫函式與描述表一列

`kuLaunchKernel` 把參數打包成一塊位元組，每個參數依宣告順序、對齊到自己的大小。呼叫函式
`inv_x_<名稱>` 用三個巨集從這塊位元組取參數：

| 巨集 | 用在 | 大小 |
|---|---|---|
| `PTR(b, off, T)` | 指標，轉成型別 `T` | 8 |
| `INT(b, off)` | `int` | 4 |
| `FLT(b, off)` | `float`（用 `memcpy` 複製，不經指標轉型讀取） | 4 |

位移的算法：從 0 開始，每個參數先對齊到自己的大小，再加上自己的大小。`x_softmax_scale` 的
`(float *Z, int rows, int cols, const float *lse, const float *coef)` 是 0、8、12、16、24：

```c
/* x_softmax_scale(Z@0, rows@8, cols@12, lse@16, coef@24) */
static void inv_x_softmax_scale(const void *packed)
{
    const uint8_t *b = (const uint8_t *)packed;
    x_softmax_scale(PTR(b, 0, float *), INT(b, 8), INT(b, 12),
                    PTR(b, 16, const float *), PTR(b, 24, const float *));
}
```

再在描述表 `x_kernels[]` 加一列。**一列寫在同一行**（`abi_check.sh` 一行一行解析）：

```c
    { "x_softmax_scale", 5, { 8, 4, 4, 8, 8 },       inv_x_softmax_scale, 0 },
```

欄位依序是：名稱、參數個數、各參數大小、呼叫函式、旗標（填 0）。

### 5.4 `ops/tests/test_xkernels.c`：`g_expect[]` 一列，加上數值測試

`g_expect[]` 是核心集合的預期值（名稱、參數個數、各參數大小），測試用它和描述表比對：

```c
    { "x_softmax_scale", 5, { 8, 4, 4, 8, 8 } },
```

只加這一列，測試只會檢查描述表，**不會**檢查核心算得對不對。新核心還要有自己的數值測試，
寫在 `test_xkernels.c` 裡並從 `main()` 呼叫。照現有測試的做法（例如 `test_softmax_case`、`test_softmax`）：

- 用雙精度的主機參考實作對照，誤差界照 fp32 推導（例如 K 項內積用 `(K + 2) * FLT_EPSILON * Σ|a_k·b_k|`，
  見 `dot_tol()`）；
- 形狀不要只用 256 的倍數，也要有大小為 1 的維度；
- 維度為 0 時是空操作（什麼都不寫）；
- 每個輸出後面放一段哨兵值（`dup_guarded`／`down_guarded`），確認超出範圍的執行緒沒有寫入；
- 有 `-inf`、索引落在區塊外這類邊界時，各測一次。

數值測試也是唯一能抓到 5.3 呼叫函式位移寫錯的檢查：玩具核心（5.6）的 `FLT(b, 12)` 故意寫成 `FLT(b, 16)` 時，
`abi_check.sh` 照樣「全部通過」（它只比參數大小），加了 3 項數值測試（n = 1、300、0）的 `test_xkernels` 則是
`xkernels: 128 passed, 2 failed`。

### 5.5 跑檢查

```sh
sh kuda/experimental/ops/tests/abi_check.sh
sh llm/experimental/tests/run.sh
```

或一次跑完主機閘門裡的這兩項：

```sh
EWOKOS_SYS=<主倉庫>/system sh llm/scripts/check_host.sh --only x,abi
```

`ops_x` 的核心只有被 `llm/experimental/` 的程式用到時才有意義：用法見
[llm/experimental/README.md](../../llm/experimental/README.md) 的「新增一個實驗演算法」。

### 5.6 忘了某一步時會看到什麼

在樹的一份副本裡加了一個玩具核心 `x_toy_scale(float *Z, int n, float a)`（參數大小 `[8,4,4]`），
一步一步做，下面是實際看到的訊息（節錄，省略「通過」的行）。

只加了 `.cu` 檔，四個地方都沒改：`abi_check.sh` 結束碼 1：

```
失敗  x_toy_scale.cu 沒有列在 manifest（kuda/experimental/ops/manifest 要加一行「optional x_toy_scale.cu」）
失敗  x_toy_scale：x_toy_scale.cu 定義了它，但描述表 kuda/experimental/ops/sim_xkernels.c 裡沒有。新增核心要改四個地方：manifest 一行；xkernels.h 的原型；sim_xkernels.c 的呼叫函式 inv_x_toy_scale 與描述表一列；tests/test_xkernels.c 的 g_expect[] 一列
通過  9 個核心檔合在同一個編譯單元也編得過，入口一樣（9 個）
abi_check：失敗（manifest 列了 8 個檔，其中 8 個可用；目錄裡有 9 個 x_*.cu）
```

這時 `test_xkernels` 仍然是 `xkernels: 124 passed, 0 failed`：它只看描述表，描述表沒變。
所以**只有 `abi_check.sh` 會發現沒有登記的核心**，兩個都要跑。

manifest、原型、呼叫函式與描述表都加了，但 `g_expect[]` 沒加：`abi_check.sh` 通過，
`test_xkernels` 結束碼 1：

```
FAIL  descriptor: 9 kernels (expected 8, kuda limit 64)；新增或移除核心時，要在 kuda/experimental/ops/tests/test_xkernels.c 的 g_expect[] 加上或刪掉那一列（名稱、參數個數、各參數大小）
xkernels: 124 passed, 1 failed
```

描述表的參數大小寫錯（`{ 8, 4, 8 }`，實際是 `[8,4,4]`）：`abi_check.sh` 結束碼 1：

```
失敗  x_toy_scale：描述表 [8,4,8]，PTX（x_toy_scale.cu）[8,4,4]
abi_check：失敗（9 個核心檔）
```

四個地方都改好之後：`abi_check：全部通過（9 個核心檔，clang sm_90）`，
`xkernels: 127 passed, 0 failed`。注意這時玩具核心**還沒有任何數值測試**，測試卻全部通過；
數值測試要自己寫（5.4），沒有檢查會提醒你。加上 3 項數值測試之後是 `xkernels: 130 passed, 0 failed`。

## 6. `abi_check.sh`：參數版面檢查

CPU 模擬器依描述表打包參數；真卡依 nvcc 編出來的版面讀參數。兩邊不一致時，模擬器上「看起來正常」，
到真卡才讀錯參數。`abi_check.sh` 在沒有 nvcc 的機器上離線擋下這種錯。

```sh
sh kuda/experimental/ops/tests/abi_check.sh            # 檢查 kuda/experimental/ops
sh kuda/experimental/ops/tests/abi_check.sh <核心目錄>  # 檢查一份改過的副本
```

它做四件事：

1. **manifest**：目錄裡每個 `x_*.cu` 都要列；列的檔都要存在；分組合法、不重複；不符合命名規則的
   manifest 行與檔案都算失敗（不符合規則的 `x_*.cu` 只回報一次，不做後面的檢查）。
2. **描述表**：每列的參數個數等於參數大小的個數；每個大小是 4 或 8；最多 32 個參數、64 個核心。
3. **PTX**：用 `clang -x cuda --cuda-device-only -S` 把每個核心檔編成 PTX（搭配 `tests/cuda_stub/`），
   每個檔正好一個入口、名稱是 `x_<名稱>`、沒有 C++ 名稱修飾，每個 `.param` 的寬度和描述表完全一樣。
4. **合併**：像 `build_cubins_sm120.sh` 那樣把全部核心檔引入同一個編譯單元，要編得過，入口不變。

| 環境變數 | 預設 | 作用 |
|---|---|---|
| `X_OPS_DIR` | `kuda/experimental/ops` | 要檢查的核心目錄（命令列參數優先） |
| `CLANG` | `clang` | clang 指令，可以帶參數 |
| `X_ABI_ARCH` | `sm_90` | `--cuda-gpu-arch`；`.param` 版面和架構無關，clang 18 還不認得 `sm_120` |
| `ABI_WORK_DIR` | `llm/build/x_abi_check` | 暫存 PTX 的目錄；每次用自己的子目錄，結束時刪掉 |
| `ABI_KEEP` | 不設 | 設成 `1` 保留這次的 PTX 與編譯記錄 |

結束碼：0 全部通過，或沒有可用的 clang、clang 不能產生 NVPTX（印「略過」）；1 有檢查失敗；
2 用法錯誤（目錄不對、少了 `sim_xkernels.c` 或 `manifest`）。這支腳本沒有內建的自我測試。

在這份樹上：`abi_check：全部通過（8 個核心檔，clang sm_90）`（clang 18）。

## 7. 建置

### 7.1 CPU 模擬器：C 對應版本

`llm/scripts/host/targets.sh` 的 `SRC_X_KERNELS_SIM` 是 `kuda/experimental/ops/x_*.cu` 加上
`sim_xkernels.c`，用 `-DKUDA_SIM` 編譯。`sh llm/experimental/build.sh sim --tests` 與
`sh llm/experimental/tests/run.sh` 都經過這份清單，所以新的 `x_*.cu` 不必另外登記到建置清單。

`test_xkernels` 在 `run.sh` 的總表裡是一列；在這份樹上是 124 項檢查、0 失敗
（`sh llm/experimental/tests/run.sh`）。

### 7.2 RTX 5090：`ops_x.cubin`

`kuda/scripts/build_cubins_sm120.sh` 先建穩定的 `ops.cubin`，最後一步另外建實驗模組：

1. 依 `kuda/experimental/ops/manifest` 的順序逐檔試編；名稱不符合規則的 `x_*.cu` 提醒後不採用；
   manifest 沒列、但名稱合規的檔照樣編進模組，並提醒。
2. 產生 `ops_x_all.cu`（用絕對路徑 `#include` 每個核心檔，manifest 的順序，沒列的檔在最後），
   用 nvcc 編成 `ops_x.cubin`。
3. 合併時一律包含全部核心檔，不會像穩定模組那樣拿掉編不過的檔再試（實驗程式需要完整的模組）。
   合併失敗就**沒有** `ops_x.cubin`，上一次的也會先刪掉。每個檔單獨試編的結果逐行印出
   （`失敗  [實驗] <檔名>`）；合併失敗時，最後的摘要另外列出單獨編不過的檔。只要合併編得過，
   `ops_x.cubin` 就會產生，即使某個檔單獨試編失敗（這時摘要是「通過」，要看上面逐檔的那幾行）。
   這一步永遠不影響腳本的結束碼。

| 環境變數 | 預設 | 作用 |
|---|---|---|
| `X_OUT_DIR` | `llm/build/cubin_<架構>`（`sm_120` 時是 `llm/build/cubin_sm_120`） | `ops_x.cubin`、`ops_x_all.cu`、`logs_x/`、`trial_x/` 的位置 |
| `X_OPS_DIR` | `kuda/experimental/ops` | 實驗核心的原始檔目錄（測試用） |
| `CUDA_ARCH`、`NVCC`、`NVCC_FLAGS` | `sm_120`、`nvcc`、空 | 和穩定模組共用 |

`X_OUT_DIR` 預設在 git 不追蹤的 `llm/build/` 底下；腳本也會在那裡寫一份 `.gitignore`。
摘要裡會說 `llm_x` 找不找得到這個檔：

- `llm_x ce` 沒給 `--module` 時，依序找「`--cubin` 指的穩定核心檔所在目錄的 `ops_x.cubin`」，
  以及（穩定核心檔在 `kuda/cubin/<架構>/` 時）`llm/build/cubin_<架構>/ops_x.cubin`。
  都沒有就是用法錯誤（結束碼 2），而且在載入模型之前就停下。
- `llm_x selftest` 與 `llm_x bench` 在真顯卡版一律要用 `--module` 指定。

完整的上機步驟在 [README_5090.md](../backends/cuda_driver_b1/README_5090.md)。
`build_cubins_sm120.sh` 的流程與結束碼由 B1 自檢用假的 nvcc 測；用真的 nvcc 13.5.79 也跑過一次，結束碼 0。

## 8. 模組怎麼載入 `ops_x`

載入寫在 `llm/experimental/speed/src/llmx_dev.c` 的 `llmx_dev_open()`：

| 建置 | 怎麼載入 | 說明 |
|---|---|---|
| CPU 模擬（`KUDA_SIM`） | `kuModuleLoadData(&mod, &kuda_sim_module_ops_x)` | 一律用內建的描述表模組。模擬器上的映像模組只能綁穩定核心的 C 對應版本，所以 `ops_x.cubin` 在模擬器上沒有用；`--module` 被接受但忽略，印一行注意 |
| 真顯卡（路線 B1） | `kuModuleLoad(&mod, "<路徑>/ops_x.cubin")` | 經由 B1 轉接層呼叫官方驅動的 `cuModuleLoad`，在借來的 context 裡當第二個模組 |

載入之後，用 `kuModuleGetFunction` 逐一取出它的核心清單 `fn_names[]` 裡的 8 個核心；**少任何一個就整個失敗**
（卸載模組，回傳 NULL，印出找不到的核心名稱）。`fn_names[]` 只列 `llmx_dev.c` 自己用的核心：
新核心只有在 `llmx_dev.c` 要用它時才加進去。別的實驗模組照同樣的寫法自己載入 `ops_x`，
用 `kuModuleGetFunction` 取自己要的核心（見 [llm/experimental/README.md](../../llm/experimental/README.md)
的「新增一個實驗演算法」步驟 3）。真顯卡上，加了核心之後要重新產生 `ops_x.cubin`；舊的檔裡沒有新核心。

實驗程式只能呼叫 B1 轉接層實作的 24 個 `ku*` 函式（清單在 DESIGN 的 C6），`kuModuleLoadData` 只能寫在 `KUDA_SIM` 的分支裡
（DESIGN 的規則 C6）。B1 自檢的 [2] 會檢查這件事，見 [kuda/backends/README.md](../backends/README.md)。

## 9. 限制

- **未在 RTX 5090 上驗證。** 用真的 nvcc 13.5.79 編得過，但沒有在 GPU 上跑過，速度沒有量過。
  真卡上的結果預期和模擬器在同樣的 fp32 容許誤差內一致，但不會逐位元相同（FMA 合併、裝置的 `expf`）。
- **每個模組最多 64 個核心**，每個核心最多 32 個參數。`abi_check.sh` 與 `test_xkernels` 都檢查這兩個上限。
  64 是合併上游 `f79e78c` 之前模擬器的 `KUDA_MAX_KERNELS`；現在核心的上限是 128，這兩個檢查還是 64（比核心嚴，不會放過
  核心載入不了的模組）。
- **全有或全無。** 建置時合併的 `ops_x_all.cu` 編不過，就沒有 `ops_x.cubin`（不會拿掉某個核心再試）；
  載入時少任何一個用到的核心，`llmx_dev_open()` 就失敗。
- **只能是彼此獨立的執行緒**：沒有共享記憶體、同步與 atomic，所以 GEMM 這類核心在真卡上不會快。
- **參數只能是指標、`int`、`float`**，資料只有 fp32。
- **`abi_check.sh` 不檢查核心算得對不對**，只檢查登記與版面；數值由 `test_xkernels` 負責，
  而新核心的數值測試要自己加。
- **`abi_check.sh` 需要支援 CUDA 的 clang。** 沒有時印「略過」並以結束碼 0 結束；那時參數版面沒有被檢查。

## 相關文件

- [llm/experimental/README.md](../../llm/experimental/README.md)：實驗層的入口、三個演算法、兩個只在 CPU 上執行、不用 `ops_x` 的實驗模組（`formula`、`ceql`）、怎麼加一個演算法。
- [llm/experimental/DESIGN.md](../../llm/experimental/DESIGN.md)：設計約定（規則 C1–C7，2.2、3.4 節）。
- [kuda/backends/README.md](../backends/README.md)：兩個主機後端（B1 轉接層與模擬器的映像載入）。
- [kuda/backends/cuda_driver_b1/README_5090.md](../backends/cuda_driver_b1/README_5090.md)：RTX 5090 上機指南。
- [llm/scripts/README.md](../../llm/scripts/README.md)：主機閘門 `check_host.sh` 與合併上游之後的步驟。
