// Sets cfg(fnet_avx512) when the compiler has the stable AVX-512
// intrinsics (Rust 1.89 or later).  Uses only the standard library.
use std::process::Command;

fn main() {
    println!("cargo:rustc-check-cfg=cfg(fnet_avx512)");
    println!("cargo:rerun-if-changed=build.rs");
    let rustc = std::env::var("RUSTC").unwrap_or_else(|_| "rustc".into());
    let out = Command::new(rustc).arg("--version").output();
    let minor = out
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .and_then(|s| {
            // "rustc 1.97.0 (...)"
            let v = s.split_whitespace().nth(1)?.to_string();
            let mut it = v.split('.');
            let major: u32 = it.next()?.parse().ok()?;
            let minor: u32 = it.next()?.parse().ok()?;
            Some(if major > 1 { u32::MAX } else { minor })
        })
        .unwrap_or(0);
    if minor >= 89 {
        println!("cargo:rustc-cfg=fnet_avx512");
    }
}
