# fnet：formula 模組的 Rust 執行環境

`llm/experimental/formula`（`include/fnet.h`）的無分支分段稀疏公式網路的 Rust 版執行環境。
結果和 C 的 `fnet_eval` **逐位元相同**（分開乘加與融合乘加兩種算術都是；結果是 NaN 時只保證仍是
NaN，正負號與酬載可能不同，fnet.h 沒有規定兩個 NaN 運算元之間的傳遞）。

- 載入器：fnet.h 第 3 節的完整語法、上限與拒絕規則，和 `fnet_load_mem` 接受同樣的文字，拒絕時報同樣的
  行號與訊息（和 fnetc 在兩萬多個變異檔上逐字比對過，見第 5 節）。另有寫出器與 `fnet_model_random`
  的決定性隨機模型（和 `fnetc gen` 輸出相同）。
- 求值路徑（執行期偵測 CPU 功能，公開 API 是安全的）：

  | 路徑 | 通道 | 說明 |
  | --- | --- | --- |
  | `scalar` | 1 | 純 Rust，照 fnet.h 第 2 節的順序，crate 內部的參考；一定可用 |
  | `avx2` | 8 | x86-64 AVX2 + FMA |
  | `avx512` | 16 | x86-64 AVX-512F（要 Rust 1.89 以上編譯） |
  | `neon` | 4 | AArch64 Advanced SIMD；**只做過編譯檢查，沒有在 AArch64 上執行過** |

  每個路徑都有單筆（`eval`）與批次（`eval_batch` 逐筆格式、`eval_batch_soa` 每個輸入一列的格式）；
  `eval_batch_par` 把批次用 `std::thread::scope` 分給多個執行緒，切法只由筆數、執行緒數與區塊大小決定，
  結果和單執行緒相同。系統不讓建立執行緒時，那一份改在呼叫者的執行緒上算（結果仍相同，只是用的執行緒
  比要求的少），不會 panic。
- C 介面：`include/fnetrs.h`，靜態函式庫 `libfnet.a`（前綴 `fnetrs_`）。
- 工具 `fnet-rs`：`check`、`eval`、`gen` 的標準輸出與 fnetc 逐字相同；`bench` 量每個路徑的時間。

## 1. 建置

```sh
cd llm/experimental/rust/fnet
CARGO_TARGET_DIR=../../../build/rust_target cargo build --release --offline
```

產物：`llm/build/rust_target/release/fnet-rs` 與 `libfnet.a`。沒有外部 crate。工具鏈的說明見
[../README.md](../README.md)。

環境變數 `FNET_RS_PATH=scalar|avx2|avx512|neon` 指定預設路徑（必須是這台機器可用的路徑，否則用可用的
向量路徑中最寬的一個，依 AVX-512、AVX2、NEON 的順序，都沒有時用純量路徑）；`fnet-rs paths` 列出可用的路徑。

## 2. Rust API

```rust
use fnet::{Compiled, Mode, Model, Path};

let m = Model::load(text.as_bytes())?;          // 或 Model::load_file(path)
let c = Compiled::new(&m);                      // 編譯成求值用的形式
c.eval(&x, &mut y, Mode::Separate);             // 單筆，預設路徑
c.eval_batch(&xs, &mut ys, count, Mode::Fused); // 批次：第 s 筆在 xs[s * n_in ..]
c.eval_with(Path::Scalar, &x, &mut y, Mode::Fused)?; // 指定路徑（不可用時回傳錯誤）
let c = Compiled::from_model(m);                // 不複製模型（Compiled::new 會複製一份）
```

長度不足的切片會讓函式 panic（Rust API）；C 介面先檢查，不會 panic。`Model::eval` 是純量參考，
`Model::eval_ref` 是 double 參考（`fnet_eval_ref`）。

## 3. C 介面

```c
#include "fnetrs.h"
fnetrs_model *m = fnetrs_load_mem(text, len);
if (!m) fprintf(stderr, "%d: %s\n", fnetrs_last_error_line(), fnetrs_last_error());
fnetrs_eval(m, x, y, 1 /* FNET_MODE_FMA */);
fnetrs_eval_batch(m, xs, ys, count, 0, 1 /* 只用呼叫者的執行緒 */);
fnetrs_free(m);
```

連結：`-I llm/experimental/rust/fnet/include ... llm/build/rust_target/release/libfnet.a -lpthread -ldl -lm`。
所有指標參數都可以是 NULL（函式回傳失敗）；`fnetrs_eval` 的 x 與 y 可以重疊，`fnetrs_eval_batch` 的
不行（回傳 -1）。`fnetrs_eval_batch` 的執行緒數是負數時回傳 -1（訊息「執行緒數不能是負數」）；系統不讓
建立執行緒時，那一份在呼叫者的執行緒上算，函式照樣成功。`tests/c/abi_test.c` 是完整的使用範例，也是測試。

## 4. 設計：時間花在哪裡

求值的每一步都照 fnet.h 第 2 節：每個閘的項依列出的順序乘加，每個輸出先算子表內的和，最後依子表順序相加
（第一個子表直接指定）。向量化只在**彼此獨立**的運算之間做，所以不改變任何一次捨入：

- **單筆路徑**：所有子表的所有閘放在同一組向量裡（每個通道一個閘，閘內的項依序），一個區段最多 1024 個閘；
  比較結果收成位元陣列，再用無分支的兩字抽取得到每個子表的桶號。x 在 n ≤ 4L 時放在暫存器裡用置換取值
  （vpermps／vpermi2ps／tbl），否則用 gather。子表結果：K ≤ 3 用純量（K 個和留在暫存器），K ≤ L 用一個
  跨輸出的向量，更大的 K 用緩衝區再依子表順序向量相加。支撐集的 x 值每個區段先用向量取好一次。
  一個向量（L 個閘）的步數取得讓補位的儲存不超過它實際涵蓋的項數的 4 倍加 8L；項數差不多的閘全部用向量
  算，少數很長的閘混在短閘之間時，超出的項在向量步驟之後用純量依序接著算（尾段），運算和向量通道相同，
  結果不變。以前每個向量一律補到最長的閘，一個列出 4096 項的閘就讓其他 15 個通道也各佔 4096 步：
  見第 6 節的記憶體與時間。閘區塊只為用到的路徑的通道寬度建立（`Compiled::new` 時建預設路徑的寬度，
  `set_path`／`eval_with` 第一次用到另一個寬度時才建）。
  **依子表順序的最後相加**是無法平行的部分：M 個子表就是 M − 1 個相依的加法。
  曾經的做法（像 fnet_eval 那樣經由記憶體裡的 y 累加）每個子表多一次存入—讀出的延遲；改成暫存器累加、
  支撐集的 x 值每個區段先取好、並把每個子表的 S 寫成編譯期常數之後，16→1 的單筆時間從產生的 C 程式碼的
  約 2 倍降到約 1.3 倍（第 6 節）。
- **批次路徑**：每個通道一筆樣本（SoA 區塊，每塊 L × U 筆；U 預設 AVX-512 與 NEON 為 4、AVX2 為 2），
  閘的每一項是一個廣播係數乘上一列連續載入的輸入。桶查表：2^D 個桶值依「值」緊密排列（間距 2^D，
  第一次用批次時才建立；2^D 小於向量寬度時整個向量的載入也讀到後面的值，但桶號都小於 2^D，不會選到它們，
  陣列尾端留 64 個 0；以前每個值都補到 16 個，D = 1 時是桶值資料的 8 倍），
  2^D ≤ 4L 時用暫存器置換（AVX-512：D ≤ 4 一個 vpermps，D = 5 一個 vpermi2ps，D = 6 兩個 vpermi2ps 加
  一個混合），更大的 D 用硬體 gather。逐筆格式的輸入先用 8×8 轉置進 SoA 區塊。
- **量過、沒採用的**（數字都是這台主機、主機忙碌，見第 6 節的條件）：
  - gather 取代置換：64→3（D = 6）融合乘加批次，AVX-512 置換每筆 65–74 ns，強制 gather 每筆 125–170 ns；
  - SoA 格式直接在呼叫者的陣列上算（省掉轉置）：比逐筆格式慢約 4 倍（每個子表都要以 count 為列距重讀輸入、
    重寫輸出），所以 SoA 格式也先把每個區塊複製進連續的緩衝區；改了之後 4000 筆時兩種格式一樣快（第 6 節）；
  - 依模型產生專用的批次核心（Rust 或 C 原始碼產生器）：**沒有提供**。批次核心的閘迴圈每一項是
    1 個廣播載入、1 個索引載入、1 個整數乘法和 U 個帶記憶體運算元的 FMA（AVX-512、U = 4 的機器碼），
    瓶頸是 FMA 埠；專用核心只能省掉索引載入與乘法這兩個不在 FMA 埠上的指令，預期的差距小於這台主機
    量測的雜訊（同一設定重複量最多差 2 倍），不符合「明顯比通用路徑快」的條件。
- **次正規數**：結果必須逐位元相同，所以不能開 FTZ／DAZ。輸入乘上 2^−130（全部次正規）時的時間見第 6 節。

## 5. 測試

```sh
# 先建 fnetc（llm/experimental/formula）
cc -std=gnu99 -O2 -Illm/experimental/formula/include llm/experimental/formula/bin/fnetc.c \
   llm/experimental/formula/src/*.c -lm -o llm/build/fnetc
sh llm/experimental/rust/fnet/tests/run.sh llm/build/fnetc            # 完整（這台主機 2 到 6 分鐘，看負載）
sh llm/experimental/rust/fnet/tests/run.sh llm/build/fnetc --mutants  # 再加變異測試（這台主機約 20 分鐘）
```

`run.sh` 的各項：

| 項目 | 內容 |
| --- | --- |
| cargo-test | 模組內測試；`tests/paths.rs`：320 個隨機模型（D 0..16、K 1..64、n = 1..100、空的支撐集、超過 1024 個閘的多區段模型、M = 0），1 到 67 筆的批次（涵蓋每種區塊大小的每個餘數），特殊輸入（−0、NaN、±∞、次正規數、閘剛好為 0），每個可用路徑逐一強制開啟、每組調整值，和純量路徑逐位元比對；另有 24 個「少數閘列出所有輸入（n 到 300）、其他閘很短」的模型，測單筆路徑的純量尾段；模組內測試檢查閘區塊的步數上限、編譯後的大小（`compiled_bytes`）不超過模型資料的 8 倍加 64 KiB、小 D 的批次桶值沒有補位、`new` 只建預設路徑的通道寬度；`tests/threads.rs`：子行程把位址空間限制到目前大小加 1 MiB（建不了執行緒堆疊）之後跑 4 個執行緒的 `eval_batch_par` 與 `fnetrs_eval_batch`，要成功且和單執行緒逐位元相同（只在 Linux）；`tests/diff_fnetc.rs`：300 個隨機模型、每個 1 到 9 筆輸入、兩種算術，每個路徑的單筆與批次和 `fnetc eval` 的十六進位輸出比對，每 4 個模型也比對 `fnet-rs eval` 的整個輸出；20000 個變異檔的 `fnetc check` 結果（結束碼、標準輸出、錯誤訊息）逐字比對；`gen` 比對 |
| c-abi | `tests/c/abi_test.c`：連結 `libfnet.a` 與 formula 的 C 原始碼，`fnetrs_eval`／`fnetrs_eval_batch`（執行緒數 0、1、2）在每個路徑上和 `fnet_eval` 逐位元比對；錯誤訊息與行號和 `fnet_load_mem` 相同；NULL、重疊參數與負的執行緒數 |
| clippy | `cargo clippy --all-targets -- -D warnings` |
| aarch64 | `cargo check --all-targets --target aarch64-unknown-linux-gnu` |
| mutants | `tests/mutants.sh`：22 個刻意放進去的錯誤（純量與向量路徑的比較、融合、位元位置、跨字抽取、補位遮罩、少加子表、AVX2／AVX-512 查表的選擇位元、載入器的四條規則、%g 格式、長閘尾段的略過與融合、閘區塊補位、通道寬度的延後建立、執行緒建立失敗時 panic），每個都必須讓測試失敗 |

最近一次的結果：見第 6 節末。

## 6. 這台主機上的量測

**只代表這台主機**：x86-64（Intel Xeon，有 AVX2、FMA、AVX-512F/BW/DQ/VL），4 個 CPU，量測時有其他工作在跑
（load average 7 到 10），所以同一格重複量的差距很大。下面每格是 10 輪的最小值–最大值（ns／次），最小值
最接近沒有干擾時的數字。真顯卡或其他機器的數字一概沒有量。

指令（在 projects 根目錄）：

```sh
sh llm/experimental/rust/fnet/bench.sh --cc gcc --iters 200000 --rounds 10
```

它和 `llm/experimental/formula/bench.sh` 用同樣的編譯旗標建 fnetc（`-std=gnu99 -O2`，融合乘加列另建
`-mfma` 的版本）與產生的 C 程式碼（`-O2 -ffp-contract=off`，融合乘加列加 `-mfma`），在同一次執行裡和
fnet-rs 輪流量。fnet_eval 與產生的程式碼一次一筆（256 組固定輸入輪流）；fnet-rs 的「單筆」是同樣的迴圈，
「批次」是一次呼叫 4096 筆、換算成每筆。模型與 formula/bench.sh 相同（每個閘 4 項，seed 1）。

| 形狀 | 算術 | fnet_eval | 產生的 C | Rust 純量 單筆 | AVX2 單筆 | AVX-512 單筆 | AVX2 批次 | AVX-512 批次 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 16→1（M=8 D=4 S=4） | 分開 | 164.6–614.0 | 55.9–237.8 | 199.5–456.9 | 75.6–234.6 | 73.2–198.0 | 15.1–72.3 | 6.8–34.2 |
| 16→1 | 融合 | 153.1–615.3 | 66.3–254.6 | 151.8–718.0 | 79.8–207.1 | 90.1–194.9 | 17.1–57.3 | 5.7–11.2 |
| 16→9（M=8 D=4 S=4） | 分開 | 290.5–1440.8 | 211.6–718.8 | 655.7–1473.8 | 181.0–450.8 | 127.8–286.1 | 68.8–173.5 | 30.5–96.3 |
| 16→9 | 融合 | 411.2–1142.8 | 236.0–780.2 | 560.0–1334.6 | 158.7–561.6 | 82.6–256.6 | 56.9–165.9 | 20.6–93.3 |
| 64→3（M=16 D=6 S=8） | 分開 | 712.9–2202.1 | 483.7–1256.8 | 1104.8–2221.3 | 242.2–861.5 | 210.6–770.0 | 134.8–489.9 | 51.0–200.6 |
| 64→3 | 融合 | 764.8–1840.1 | 280.0–1040.7 | 653.8–2220.2 | 298.2–765.2 | 220.6–558.2 | 143.4–396.3 | 52.4–157.7 |

讀法（都是比最小值，都只限這台主機這一次執行）：

- 單筆：AVX-512 路徑在 16→9 與 64→3 比產生的 C 程式碼快（127.8 對 211.6、82.6 對 236.0、210.6 對 483.7、
  220.6 對 280.0），16→1 比它慢（73.2 對 55.9、90.1 對 66.3）。產生的 C 程式碼是把常數寫死的直線程式碼，
  在子表少、輸出少時佔優勢。
- 批次：AVX-512 每筆 5.7 到 52.4 ns，比一筆一筆呼叫產生的 C 程式碼少很多（16→1 融合 5.7 對 66.3）。
  這是每筆的平均時間，不是單筆的延遲。
- Rust 純量路徑是 crate 內部的參考實作（保留邊界檢查），比 fnet_eval 慢（16→9 分開乘加 655.7 對 290.5）；
  它不是給效能用的。
- 同一份程式碼重複量最多差到 4 倍以上（例如 16→9 分開乘加的 fnet_eval 290.5–1440.8），這是主機忙碌造成的。

另外量過的項目（同一台主機，`fnet-rs bench`，交替執行取最小值）：

- 單筆路徑改寫前後：改寫前（子表的和經由記憶體裡的 y 累加、每項都經由索引讀 x）16→1 分開乘加
  AVX-512 單筆 122.8–160.4 ns，同一次執行裡產生的 C 程式碼 65.7–82.3 ns（3 輪，load average 約 2）；
  改寫後見上表。
- 次正規數：`fnet-rs bench <16→1 的模型> --fma --scale -130`（輸入乘上 2^−130，全部成為次正規數）對
  `--scale 0`，各 5 輪交替：AVX-512 單筆 125.8 → 2413.5 ns、批次 5.7 → 733.3 ns；AVX2 單筆 158.0 → 3093.4、
  批次 37.7 → 1835.8；純量單筆 374.1 → 12294.1、批次 231.8 → 9111.9（load average 9 到 12）。這是硬體處理
  次正規運算元的微碼輔助；只有 FTZ／DAZ 能避免，但那會改變結果，所以不開。C 版在次正規輸入下沒有量。
- gather 與置換：見第 4 節（64→3 融合乘加批次 AVX-512，置換 65–74 ns，gather 125–170 ns）。
- SoA 格式（`--soa`）：16→9 AVX-512 批次 4000 筆時與逐筆格式相同（23.4 對 24.4 ns）；**4096 筆時較慢**
  （41.3 對 23.8 ns），因為每個輸入一列、列距 16 KiB 時多列落在同一組 L1 快取集合。用 SoA 格式時筆數
  不要取 1024 的倍數（或在列與列之間留一點空隙）。
- 平行批次（`--threads 2`，65536 筆，16→9 AVX-512）：在這台忙碌的主機上沒有量到加速（1 個執行緒每筆
  27.0–74.4 ns，2 個執行緒 56.9–82.7 ns，load average 約 8.5）。多執行緒是否有幫助要在空閒的機器上量。

記憶體與長閘（`maxrss`：fork、等待後印出子行程 `ru_maxrss` 的小工具；兩次執行，數字相差不到 0.1 MB）。
測試模型都是合法的模型：`amp`：n = 4096、K = 1、4096 個 D = 1 的子表，每 16 個子表有一個閘列出全部
4096 個輸入，其他閘沒有項（7.3 MB 文字檔）；`amp2`：同樣的模式，8192 個子表（14.6 MB）；`amp3`：每個閘都
列出全部輸入（沒有補位問題）；`ampv`：n = 1、K = 1024、1000 個 D = 1 的子表（4.2 MB）。「修正前」是這次修正
之前的同一份程式碼。

| 指令 | fnetc | fnet-rs 修正前 | fnet-rs 現在 |
| --- | --- | --- | --- |
| `eval amp.fnet <4096 個 0>` | 17.7 MB | 304.1 MB | 26.8 MB |
| `eval amp2.fnet <4096 個 0>` | 33.5 MB | 634.2 MB | 44.4 MB |
| `eval amp3.fnet <4096 個 0>` | 17.1 MB | 60.3 MB | 40.0 MB |
| `eval ampv.fnet 0.5` | 14.1 MB | 163.4 MB | 31.2 MB |
| `bench ampv.fnet --only batch --path avx512 --batch 64 --iters 2 --repeat 1` | — | 172.7 MB | 60.8 MB |

剩下的差距主要是 fnet-rs 同時保有模型、單筆用的桶列與扁平的閘陣列（`amp3` 約 2.3 倍、`ampv` 約 2.2 倍）。

時間（`fnet-rs bench amp.fnet --iters 30 --repeat 2 --only single` 與 `fnetc bench amp.fnet --iters 30`
交替 5 輪，load average 約 10 到 30，最小值–最大值，ms／次）：修正前 AVX-512 單筆 21.0–37.2、AVX2 10.4–20.2；
現在 AVX-512 0.92–1.87、AVX2 1.30–1.89、純量 0.85–2.32；fnet_eval 0.92–1.85。`ampv` 的 AVX-512 批次
（`--batch 256 --iters 20 --repeat 3`，3 輪）每筆 165–213 µs 降到 85–101 µs，AVX2 461–698 µs 降到 133–165 µs。
第 6 節表格的三個模型（每個閘 4 項、D = 4 與 6）的編譯形式沒有改變；同一時段新舊兩版交替各 8 到 20 輪
（`fnet-rs bench … --raw`，另加一個 D = 2 的 16→4 模型），最小值的差距都在雜訊範圍內，沒有量到變慢或變快。

測試（最近一次，這台主機）：

- `sh tests/run.sh <fnetc>`（fnetc 用 `gcc -std=gnu99 -O2` 建）：cargo-test、c-abi、clippy、aarch64 都通過；
  eval 差分 300 個模型、17892 次路徑比較、0 次不一致（gcc 編的 `fnetc`，十進位欄位連 NaN 的正負號也都相同；clang 編的有 8 次只有 NaN 的正負號不同）；載入差分
  20000 個檔案（其中 3052 個被接受）、0 個不一致；C 介面測試 36852 項通過、0 項不一致。
- 同一個 eval 差分改用加 `-mfma` 建的 fnetc：300 個模型、0 次不一致。
- `sh tests/mutants.sh <fnetc> --only N`，N = 1 到 22 逐一執行：22 個變異體全部被抓到（第 18 到 22 個是
  長閘尾段略過、尾段的分開模式被融合、閘區塊補到最長的閘、一開始就建好每種寬度、執行緒建立失敗時 panic）。

## 7. 限制與未驗證的部分

- NEON 路徑沒有在 AArch64 上執行過（這裡沒有 AArch64 硬體或模擬器），只通過 `cargo check` 與 clippy。
- 最低 Rust 版本 1.70 是推算的（標準函式庫 API 經 clippy 的 `incompatible_msrv` 檢查；語言功能沒有逐一
  確認），只在 1.97 上建置與測試過；AVX-512 路徑要 1.89。
- 結果是 NaN 時，各路徑與 C 之間只保證都是 NaN（和 gcc 編的 `fnetc` 比時正負號也相同，和 clang 編的比時有幾次不同，所以差分測試不看 NaN 的正負號）。
- 編譯形式（`Compiled`）比 C 的模型大：保有模型、單筆用的桶列與扁平的閘陣列，再加上用到的通道寬度的閘
  區塊（最多約閘項數的 4 倍加上每個向量的常數）與第一次批次時建立的桶值（上面的表）。
- 很大的模型（例如 n = 65536、單一子表的支撐集超過 2048 個）會在求值時配置堆積記憶體；單筆路徑每次呼叫
  的固定成本在小模型上約數十 ns（第 6 節的空模型）。
