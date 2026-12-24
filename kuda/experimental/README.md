# kuda/experimental：實驗核心模組 `ops_x`

這個目錄放 KUDA 的**實驗核心**（kernel，在 GPU 上跑的函式）。它們編成一個獨立的模組 `ops_x`，
只給 `llm/experimental/` 的實驗程式用（分塊交叉熵與 top-K 加 tail 桶的 KL，見
[llm/experimental/README.md](../../llm/experimental/README.md)）。

這份文件寫給要新增或修改實驗核心的人：命名、manifest、新增一個核心要改的四個地方、離線的 ABI 檢查、
怎麼建置與載入，以及限制。設計上的依據是 [DESIGN 2.2 與 3.4](../../llm/experimental/DESIGN.md)。

> 這些核心都**未在 RTX 5090 上驗證**。在這裡它們只以兩種方式編譯過：用 `cc -DKUDA_SIM` 編成 C 對應
> 版本在 CPU 模擬器上測試，以及編成裝置碼：閘門用 clang 編成 PTX 做參數版面檢查，另外用真的 nvcc 13.5.79 建過
> sm_120 的 `ops_x.cubin`（manifest 的 12 個核心檔都通過，沒有在顯卡上執行過；指令與數字見第 7 節）。後加的 3 個
> 分塊 GEMM（`x_gemm_*_tile`）用同一個 nvcc 單獨編過，也和其他 12 個檔照 manifest 順序合在一個編譯單元編成
> 含 15 個入口的 cubin；之後也用 `build_cubins_sm120.sh`（nvcc 13.5，預設的 `NVCC_FLAGS`，`OUT_DIR`／`X_OUT_DIR`
> 指到暫存目錄）照文件的方式跑過一次：結束碼 0，ops_x 的 15 個核心檔逐檔都通過，合併的 `ops_x.cubin` 裡有 15 個
> `x_` 入口（`cuobjdump -elf` 看到的 `.text.x_*`）。加上多欄 prefill 的 3 個（`x_xquant`、`x_q4k_gemm`、`x_q6k_gemm`）
> 之後又同樣跑過一次：18 個核心檔逐檔都通過，合併的 `ops_x.cubin` 裡有 18 個入口。融合 CE 第 1 遍的 2 個
> （`x_ce_p1_tile`、`x_lse_fold`）用同一個 nvcc 單獨編過，也和其他 18 個照 manifest 順序合在一個編譯單元編成含
> 20 個入口的 cubin；之後也用 `build_cubins_sm120.sh` 照文件的方式跑過：20 個核心檔逐檔都通過，合併的
> `ops_x.cubin` 裡有 20 個入口。同樣沒有在顯卡上執行過。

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

現有 20 個核心檔（`ops/manifest` 的 20 行）。最早的 8 個（`x_gemm_*`、`x_lse_acc`、`x_gather`、`x_softmax_scale`、
`x_scatter_*`）是**參考等級**：正確、簡單，沒有調校（不用張量核心、不做 tiling）；接著的 4 個（`x_attn_split`、
`x_q4k_mv`、`x_q6k_mv`、`x_argmax`）是給實驗版引擎取代穩定核心用的，有 GPU 本體；再來的 3 個
（`x_gemm_nt_tile`、`x_gemm_nn_acc_tile`、`x_gemm_tn_tile`）是三個參考 GEMM 的分塊版，參數與每個輸出的捨入規則
都相同（共用的本體在 `ops/x_gemm_tile.h`），給 `llmx_dev` 在 `LLMX_DEV_TILED=1` 時用
（[llm/experimental/README.md](../../llm/experimental/README.md) 4.2）；最後的 3 個（`x_xquant`、`x_q4k_gemm`、
`x_q6k_gemm`）也有 GPU 本體，填的是穩定版模組沒有核心的多欄槽位 `q4k_gemm`、`q6k_gemm`（同一份 README 4.8）；
最後的 2 個（`x_ce_p1_tile`、`x_lse_fold`）是 `llmx_dev_ce` 在 `LLMX_DEV_FUSED_P1=1` 時的融合第 1 遍，有 GPU 本體，
文件規定的運算順序寫成純 C 放在 `ops/x_ce_p1.h`（C 對應版本直接呼叫它，模擬器測試拿它逐位元比較；同一份 README 4.2）。
`x_ce_p1_tile` 用 `ops/x_gemm_tile.h` 的分塊主迴圈加上自己的收尾函式（`xgt_gemm_epi`）。

核心分兩種（規則在第 3 節）：

- **(a) 彼此獨立的執行緒**：一份原始碼同時是 GPU 版與 C 對應版本。最早的 8 個都是這種。
- **(b) 有 GPU 本體的核心**：`#ifndef KUDA_SIM` 底下是 GPU 本體，`#else` 底下是 C 對應版本（純量參考）。
  GPU 本體可以用共享記憶體、barrier、warp 指令、atomic、`cp.async`、bulk 複製與 `mma.sync`，全部經過
  `ops/x_gpu.h`，核心檔裡不寫內嵌組合語言。CPU 模擬器跑的是 C 對應版本，碰不到 GPU 本體；GPU 本體在主機上
  由 `emu/` 的 **SIMT 模擬器**證明：測試程式 `ops/tests/test_*.cpp` 用主機的 C++ 編譯器把真正的 GPU 本體
  編進來執行，和照文件順序寫的主機實作逐位元比較，再對雙精度參考檢查推導出來的誤差界（5.7）。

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
| `x_gemm_nt_tile` | 同 `x_gemm_nt`；64×32 分塊、每個執行緒 4×2 個輸出，block 256、任意 1-D grid | `[8,8,8,4,4,4]` |
| `x_gemm_nn_acc_tile` | 同 `x_gemm_nn_acc`；32×32 分塊、每個執行緒 2×2 個輸出 | `[8,8,8,4,4,4]` |
| `x_gemm_tn_tile` | 同 `x_gemm_tn`；64×64 分塊、每個執行緒 4×4 個輸出 | `[8,8,8,4,4,4]` |
| `x_attn_split` | GQA 解碼注意力，位置分段、最後一個 CTA 合併（取代 `attention_decode_gqa*`） | `[8,8,8,8,4,4,4,4,4,4,8,4,8]` |
| `x_q4k_mv` | 最多三個 packed Q4_K 矩陣的 `y = W x`，分段 K 的環形緩衝 GEMV，可合併 argmax（取代 `q4k_gemvr`、`q4k_gemv3r` 等） | `[8,8,4,8,8,4,8,8,4,8,4,4,4,8,4]` |
| `x_q6k_mv` | 同上，Q6_K（取代 `q6k_gemvr`、`q6k_gemv3r`） | `[8,8,4,8,8,4,8,8,4,8,4,4,4,8,4]` |
| `x_argmax` | 精確的 argmax（`argmax_f32` 的規則），多個 CTA，最後一個 CTA 寫結果 | `[8,4,8,8]` |
| `x_xquant` | 把 T 欄 x 寫成多欄核心用的定點數位槽（每欄每個超區塊 1280 位元組） | `[8,8,4,4]` |
| `x_q4k_gemm` | T 欄的 `Y = W X`，一個 packed Q4_K 矩陣，讀 `x_xquant` 的數位槽（多欄槽位 `q4k_gemm`） | `[8,8,8,8,4,4,4,4]` |
| `x_q6k_gemm` | 同上，Q6_K（多欄槽位 `q6k_gemm`） | `[8,8,8,8,4,4,4,4]` |
| `x_ce_p1_tile` | CE 第 1 遍：logits 分塊（規則同 `x_gemm_nt_tile`），收尾時寫每列每 32 欄的最大值、exp 總和、有限值旗標，取 z[y]，`Z` 非 NULL 時也存 logits | `[8,8,8,4,4,4,8,4,8,8]` |
| `x_lse_fold` | 把 `x_ce_p1_tile` 的部分和表併進每列的線上 LSE 狀態 `(mx, s, fin)`；每列一個 CTA、固定樹狀順序 | `[8,4,4,8,8,8]` |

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
| `ops/x_gpu.h` | GPU 本體用的函式（共享陣列、cp.async、mbarrier 與 bulk 複製、mma.sync、L2 提示、PDL）：nvcc、沒有 CUDA 標頭的 clang、模擬器三種形式 |
| `ops/tests/test_*.cpp` | 模擬器測試（5.7），照慣例找到，主機閘門的 `x` 每個一列 |
| `ops/tests/x_gpu_check.sh`、`x_gpu_probe.cu` | 用 nvcc 把 `x_gpu.h` 的每個函式編成 sm_120，檢查反組譯裡有預期的指令（沒有 nvcc 時略過） |
| `emu/simt_emu.h`、`emu/mma_emu.h` | SIMT 模擬器與整數 MMA 的精確模擬（只有標頭，C++17） |
| `emu/emu_build.sh`、`emu/emu_test.h`、`emu/include/` | 建置模擬器測試的腳本、測試用的小工具、`cuda_fp16.h` 的替身 |

## 3. 命名與核心規則

**命名。** 核心檔一律叫 `x_<名稱>.cu`，`<名稱>` 只用英文字母、數字與底線。檔裡正好定義一個
`extern "C" __global__` 入口，名稱就是 `x_<名稱>`。不符合的檔不會被採用：`abi_check.sh` 判失敗，
`build_cubins_sm120.sh` 提醒後不編進 `ops_x.cubin`。

**單一原始檔。** 同一個 `.cu` 檔有兩種編法：

- nvcc（CUDA C++）：全部核心檔合成一個編譯單元，編成 `ops_x.cubin`。
- `cc -x c -DKUDA_SIM`（C99）：每個檔各自編成 C 對應版本（C twin），讓 CPU 模擬器執行。
  `x_common.h` 在 `KUDA_SIM` 下引入 `kuda/libs/kuda/ops/kuda_sim_shim.h`，把 `__global__`、
  `blockIdx` 這些 CUDA 名稱對應到 C。

**`x_common.h` 寫的規則**：

- 一個核心是 (a) 或 (b)（第 1 節）。(a) 每個執行緒各自獨立：不用共享記憶體、`__syncthreads`、atomic、
  warp 指令（模擬器依序跑每個執行緒）。(b) 的 GPU 本體可以用這些，但只能經過 `x_gpu.h`：共享記憶體用
  `X_SHARED` 宣告，每個 CTA 靜態加動態最多 48 KB（B1 沒有 `kuFuncSetAttribute`，不能要求超過 48 KB）；
  每個浮點乘、加與融合乘加都寫成 `__fmul_rn`、`__fadd_rn`（`__fsub_rn`）、`__fmaf_rn`，讓 nvcc 沒有合併的
  自由，原始碼就決定了每一次捨入；不寫內嵌組合語言。(b) 的 C 對應版本是給循序模擬器的純量參考。
- 資料是 fp32；參數只能是指標、`int`、`float`；入口要 `extern "C"`。
- (a) 一維發射，慣例是 block 256；(b) 的發射形狀寫在核心檔開頭。元素索引用 64 位元的 `X_GID`，超出範圍的執行緒直接返回。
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
這一節的數字是在只有 8 個核心檔的舊樹上量的；現在的樹有 20 個核心檔、`test_xkernels` 是 331 項，訊息的樣子不變，數字要照著加上去。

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

### 5.7 有 GPU 本體的核心：模擬器測試

有 GPU 本體的核心（第 1 節的 (b)）除了 5.1–5.4 的四個地方，再加**一個**測試檔，不必登記到任何清單。

**核心檔的骨架**：

```c
#include "x_common.h"
#ifdef KUDA_SIM
#include "xkernels.h"
#else
#include "x_gpu.h"
#endif

#ifdef __cplusplus
extern "C" {
#endif
#ifndef KUDA_SIM
__global__ void x_<名稱>(...)      /* GPU 本體：X_SHARED、__syncthreads、__shfl_*_sync、
                                      x_cp_async16、x_mma_u8s8_16832、__fadd_rn …… */
{ ... }
#else
__global__ void x_<名稱>(...)      /* C 對應版本：純量參考，給循序模擬器 */
{ ... }
#endif
#ifdef __cplusplus
}
#endif
```

`x_gpu.h` 開頭列出全部函式與它們在裝置上的意思。共享記憶體用 `X_SHARED(型別, 名稱, 個數)` 宣告，讀寫照
一般陣列寫（`s[i]`、`&s[i]`）；要改用別的寬度讀寫時用 `X_SCAST(型別, 指標)`；向量元素（`uint4` 這類）先複製
到區域變數再取 `.x`。模擬器下寫原始的 `__shared__` 編不過，這是故意的。

**測試檔** `ops/tests/test_x_<名稱>_emu.cpp`（檔名是 `test_*.cpp` 就好）：

```cpp
#include "emu_test.h"              /* 引入 emu/simt_emu.h */
#include "../x_<名稱>.cu"          /* 真正的 GPU 本體 */

int main()
{
    float *x = (float *)emu::galloc(n * 4);   /* 裝置記憶體的替身：結尾緊接保護頁 */
    ...
    emu::Config c;
    c.grid = dim3(blocks);
    c.block = dim3(256);
    c.seed = s;                               /* CTA 順序與執行緒交錯 */
    c.name = "x_<名稱>";
    emu::Result r = emu::launch(c, x_<名稱>, (const float *)x, y, n);
    emu_expect_ok(r, "x_<名稱>");
    EMU_CHECK(條件, "說明（正體中文）");
    return emu_summary("x_<名稱>_emu");       /* 最後一行「x_<名稱>_emu: N passed, M failed」 */
}
```

測試要做的事：

- 和照文件順序寫的主機實作**逐位元**比較（用 `__fadd_rn` 這些函式寫，主機上和模擬器同義）；
- 對雙精度參考檢查**推導出來的**誤差界，把推導寫在測試檔開頭；
- 換幾個 `seed`（CTA 順序），有 atomic 或 ticket 時再加 `resident`（同時交錯的 CTA 數）與 `preempt_ppm`
  （每次存取被搶先的機率，百萬分之一），結果要和順序無關；
- 每項檢查都要有一個會被它抓到的變異（例如改掉加總順序）。

在樹的一份副本裡用一個玩具核心 `x_toy_bsum`（每個 CTA 用 `cp.async` 把 256 個 float 搬進共享記憶體，warp 內
xor 樹加總，再依序加 8 個 warp 的部分和）把整條路走過一次：`abi_check.sh` 全部通過（GPU 本體用替身標頭
編得過）；`build_cubins_sm120.sh` 用 CUDA 13.5 的 nvcc 編出含它的 `ops_x.cubin`（反組譯裡有 `LDGSTS`、
`SHFL.BFLY`、`FADD`）；它的模擬器測試 `x_toy_emu: 15 passed, 0 failed`；把 xor 樹改成反方向之後是
`x_toy_emu: 10 passed, 5 failed`（逐位元比較在 5 個種子下全部失敗）。

**跑起來。** `llm/experimental/tests/run.sh`（主機閘門的 `x`）用 `kuda/experimental/emu/emu_build.sh` 找到並建置
每個 `ops/tests/test_*.cpp`，每個一列；C++ 編譯器由 `CC` 推導（gcc → g++、clang → clang++、cc → c++），
找不到時列一列 `emu` 略過。單獨跑一個：

```sh
sh kuda/experimental/emu/emu_build.sh llm/build/emu kuda/experimental/ops/tests/test_x_<名稱>_emu.cpp
(mkdir -p llm/build/emu/run && cd llm/build/emu/run && ../test_x_<名稱>_emu -v)
```

**模擬器抓得到的錯**（`emu::Result` 的 `err`，錯誤一出現發射就停下）：

| 錯誤 | 例子 |
|---|---|
| `E_SHARED_OOB`、`E_SHARED_MISALIGN` | 共享陣列越界；1、2、4、8、16 位元組的存取沒有對齊到自己的寬度 |
| `E_SHARED_UNINIT` | 讀了沒有寫過的共享記憶體 |
| `E_SHARED_PENDING` | `cp.async` 還沒 `x_cp_async_wait`、bulk 複製還沒等到 mbarrier 就讀 |
| `E_RACE` | 兩個執行緒的存取之間沒有 `__syncthreads`、同一 warp 的 `__syncwarp` 或 mbarrier 把它們排序（寫後讀、讀後寫、寫後寫）。部分遮罩的 `__syncwarp`（包括只少了已結束 lane 的遮罩）只排序遮罩裡的 lane：兩個 lane 都要參加同一次（或經過一串彼此相接的）`__syncwarp` 才算排序，和裝置上的規則相同 |
| `E_SHARED_LIMIT` | 靜態加動態共享記憶體超過 48 KB |
| `E_GLOBAL_OOB`、`E_GLOBAL_MISALIGN` | 經過 `x_ldg`、`x_ld`、`x_st`、atomic、`cp.async` 的全域存取不在一塊 `emu::galloc` 配置裡，或沒有對齊 |
| `E_CANARY` | 直接（不經 `x_ld`／`x_st`）寫到配置之前或結尾的空隙；直接讀過結尾會碰到保護頁而收到 SIGSEGV |
| `E_BARRIER`、`E_COLLECTIVE`、`E_DEADLOCK` | 部分執行緒結束後其餘的在 `__syncthreads` 等；warp 集體操作的遮罩、種類不一致或含已結束的 lane；mbarrier 階段永遠不會完成 |
| `E_MBAR`、`E_ASYNC` | mbarrier 沒初始化、到達數超過、bulk 完成的位元組比 `expect_tx` 多；bulk 大小不是 16 的倍數 |

執行緒以 fiber 執行，在 barrier、warp 集體操作與（`preempt_ppm` 不是 0 時）每次存取之間隨機交錯；資料競爭
用影子狀態判斷，不靠交錯的運氣：`test_emu` 裡少了 `__syncthreads` 的變異在 20 個種子下每次都被抓到。
`mma.sync` 照 PTX ISA 的片段版面算整數乘加（`emu/mma_emu.h`）；`__fmul_rn` 這些函式在主機上是嚴格的 IEEE
單精度運算，測試要用 `-ffp-contract=off` 編譯（`emu_build.sh` 會加，`emu::launch` 也會檢查）；float 的
`atomicAdd` 照裝置的 `ATOMG.E.ADD.F32.FTZ.RN` 把次正規數清成 0。

**模擬器沒有模擬的事**：CTA 之間的等待（一個 CTA 不能等另一個 CTA 的進度；「最後一個 CTA 合併」這種一次性
ticket 可以）、全域記憶體的資料競爭（只有隨機交錯）、比循序一致更弱的記憶體模型、時間與速度。直接寫的
（不經 `x_ld`／`x_st`）全域存取只由保護頁與保護位元組把關，未對齊不會被發現。`expf` 這類函式用主機的
實作，和裝置的結果可能差幾個 ulp。模擬器裡 `x_ld` 和 `x_ldg` 是同一種讀取，分不出 nc 讀取讀到同一次發射裡
別的 CTA 寫的資料：裝置上 `x_ldg` 是 `ld.global.nc`，只能讀這次發射裡沒有人寫的資料；`x_ld` 用 nvcc 編時是
`ld.global.cg`（只快取在 L2，指標是 `const __restrict__` 也不會變成 nc 讀取；nvcc 13.5 編 sm_120 時
`x_attn_split` 的 `x_ld` 都成了 `LDG.E.STRONG.GPU`），寫入的 CTA 要先 `__threadfence` 再用 atomic
交棒，讀到的才是新的值（它不是 acquire）。換成 `ld.global.cg` 對速度的影響待 RTX 5090 實測。

**穩定核心的校準**：`ops/tests/test_emu_stable.cpp` 在模擬器上執行穩定的 `q4k_gemvr`、`q6k_gemvr` GPU 本體
（`emu_build.sh` 把 `kuda/libs/kuda/ops/` 複製到建置目錄的 `stable/`，複製時拿掉內嵌組合語言的 MMA 巨集；
`emu/stable_mma.h` 用 `x_gpu.h` 的函式重新定義它們；上游的檔不動。測試在引入模擬器之前定義
`KUDA_EMU_STABLE`，原始的 `__shared__` 才編得過，這時同一時間只能有一個 CTA；同一個測試裡只用 `X_SHARED`
的新核心可以設 `c.raw_shared = false` 再用多個 CTA 交錯），隨機的 packed 權重下，它們與各自的 C 對應版本都在推導出來的
誤差界之內。這校準的是模擬器（u4.s4、u8.s8、s8.s8 的片段版面、shuffle、barrier、`__byte_perm`），**不**表示
模擬結果和真卡逐位元相同：nvcc 可以合併這些穩定核心裡的浮點運算，模擬器不會。

**用 nvcc 檢查**：`sh kuda/experimental/ops/tests/x_gpu_check.sh` 把 `x_gpu.h` 的每個函式編成 sm_120，檢查反組譯
裡有預期的指令（沒有 nvcc 時印「略過」、結束碼 0）。用 CUDA 13.5 的 nvcc 量到的：u8.s8 與 s8.s8 是原生的
`IMMA.16832.U8.S8`／`.S8.S8`；sm_120 **沒有**原生的 u4.s4 MMA，`x_mma_u4s4_16864` 變成 `CALL` 到一個軟體常式，
常式裡是兩個 `IMMA.16832.U8.S8`；`__fadd_rn(__fmul_rn(a, b), c)` 編成 `FMUL` 加 `FADD`，不是 `FFMA`。
這些都只是編譯結果，**未在 RTX 5090 上驗證**。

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

在這份樹上：`abi_check：全部通過（20 個核心檔，clang sm_90）`（clang 18，主機閘門的 `abi` 一項）。

## 7. 建置

### 7.1 CPU 模擬器：C 對應版本

`llm/scripts/host/targets.sh` 的 `SRC_X_KERNELS_SIM` 是 `kuda/experimental/ops/x_*.cu` 加上
`sim_xkernels.c`，用 `-DKUDA_SIM` 編譯。`sh llm/experimental/build.sh sim --tests` 與
`sh llm/experimental/tests/run.sh` 都經過這份清單，所以新的 `x_*.cu` 不必另外登記到建置清單。

`test_xkernels` 在 `run.sh` 的總表裡是一列；在這份樹上是 293 項檢查、0 失敗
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
- 用實驗版引擎建置的 `llm` 與 `llm_server`（`LLM_ENGINE=ext`，見第 8 節）在需要取代核心時才載入它：
  先看環境變數 `LLM_EXT_XMODULE`，再找穩定核心檔所在目錄（`--cubin` 給目錄時就是那個目錄）的 `ops_x.cubin`，
  最後找（穩定核心檔在 `kuda/cubin/<架構>/` 時）`llm/build/cubin_<架構>/ops_x.cubin`。找不到不是錯誤：
  全部照用穩定版核心，載入時那一行 `llm_ext：引擎 ext；…` 的「拒絕」寫出找過的路徑。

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

**實驗版引擎的取代。** 實驗版引擎（`llm/experimental/engine/llm_ext_unit.c`）的發射掛鉤自己載入 `ops_x`
（`llm_hook.inc` 的 `llmx_xmod_get`：模擬建置用內建的描述表，設了 `LLM_EXT_XMODULE` 時改讀那個檔；真顯卡照上一節的順序找 `ops_x.cubin`），
並用內建的轉接函式把穩定核心換成 `x_attn_split`、`x_q4k_mv`、`x_q6k_mv`、`x_argmax`。這些取代只在
`LLM_EXT_SUBST`、`LLM_EXT_X_ATTN`／`LLM_EXT_X_MV`／`LLM_EXT_X_ARGMAX` 或總開關 `LLM_X5090=1` 打開時發生；
多欄槽位的 `x_q4k_gemm`、`x_q6k_gemm` 沒有穩定版的退路，只在 `LLM_EXT_X_GEMM=1` 或 `LLM_EXT_SUBST` 打開時發生（`LLM_X5090=1` 不打開），
`llm_x` 與連結實驗引擎的測試程式也一樣。主機建置腳本的 `LLM_ENGINE=ext` 讓 `llm` 與 `llm_server` 也連結實驗版引擎；
sim 建置那時另外編進這個目錄的 `x_*.cu` 與 `sim_xkernels.c`。每個取代和穩定版的結果是否逐位元相同
（`x_argmax` 是，`x_attn_split`、`x_q4k_mv`、`x_q6k_mv` 不是，在端對端測試的界限內），見
[README_5090.md](../backends/cuda_driver_b1/README_5090.md) 步驟 6 的表。真卡上的結果與速度待 RTX 5090 實測。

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
- **(a) 只能是彼此獨立的執行緒**：沒有共享記憶體、同步與 atomic，所以 GEMM 這類核心在真卡上不會快。
  (b) 的 GPU 本體在 CPU 模擬器上不會執行，只在 SIMT 模擬器上執行（5.7）；模擬器沒有模擬的事列在 5.7。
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
