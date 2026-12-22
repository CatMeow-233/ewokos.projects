# llm/experimental/rust：Rust 工作區

這個 Cargo 工作區放 fork 的 Rust 程式碼，屬於實驗層（只新增，不改穩定版的行為與 API）。

| crate | 內容 |
| --- | --- |
| `fnet/` | formula 模組（`llm/experimental/formula`）的 Rust 執行環境：載入器、純量與 SIMD 求值路徑、C 介面、工具 `fnet-rs`。見 [fnet/README.md](fnet/README.md)。 |
| `kuda-cuda/` | 5090 路線 CUDA 轉接層的 Rust 版本，建置真顯卡版 `llm` 時用 `KUDA_CUDA_IMPL=rust` 選用。見 [kuda-cuda/README.md](kuda-cuda/README.md)。 |

## 測試

```sh
sh llm/experimental/rust/tests/run.sh             # 兩個 crate 的全部測試
sh llm/scripts/check_host.sh --only rust          # 同一件事，由總檢查執行
```

第一支腳本先用 formula 模組的 C 原始碼編出 `fnetc`，再依序跑 `fnet/tests/run.sh` 與 `kuda-cuda/tests/run.sh`，最後一行是
`rust: N passed, M failed, K skipped`。沒有 cargo 時什麼都不檢查，結束碼 4，總檢查把這一項列為「略過」。
輸出寫到 `llm/build/rust_tests`（或 `RUST_TESTS_OUT`）。

## 工具鏈

- 只用穩定版 Rust、edition 2021，不依賴任何外部 crate（只有 `std`、`core`、`std::arch`），所以可以離線建置
  （`cargo build --offline`）。
- 工作區的 release 設定：`panic = "abort"`、`lto = true`、`codegen-units = 1`。
- 沒有 `rust-toolchain.toml`：不鎖定版本，用系統上的穩定版。各 crate 在自己的 `Cargo.toml` 寫
  `rust-version`。`fnet` 寫的是 1.70：這是照它用到的標準函式庫 API 推算的下限（`cargo clippy` 的
  `incompatible_msrv` 檢查沒有報告；語言功能沒有逐一確認）。AVX-512 路徑另外要 1.89（build.rs 偵測編譯器
  版本，較舊的編譯器只建 AVX2 路徑）。實際建置與測試只在 Rust 1.97 上做過，較舊的版本沒有試過。
- AArch64：`rustup target add aarch64-unknown-linux-gnu` 之後可以 `cargo check --target
  aarch64-unknown-linux-gnu`。這裡沒有 AArch64 硬體或模擬器，NEON 路徑只做過編譯檢查，沒有執行過。

## 建置產物

建置產物不進檢出：請把 `CARGO_TARGET_DIR` 設到 `llm/build/` 底下，例如

```sh
CARGO_TARGET_DIR=llm/build/rust_target cargo build --release --offline \
    --manifest-path llm/experimental/rust/Cargo.toml
```

各 crate 的腳本（例如 `fnet/tests/run.sh`、`fnet/bench.sh`）沒有設定時預設就用
`llm/build/rust_target`。`.gitignore` 另外擋住這裡的 `target/`，以防有人直接在這個目錄執行 `cargo build`。
