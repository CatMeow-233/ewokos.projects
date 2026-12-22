//! Run-time configuration, read once from the environment at `kuInit`.

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ParamSource {
    /// Driver query when it works, else the cubin tables; both present and
    /// disagreeing means unknown.
    Auto,
    Driver,
    Cubin,
    /// Pretend nothing is known (tests the never-guess path).
    None,
}

#[derive(Clone, Debug)]
pub struct Config {
    pub graph: bool,
    pub staging: bool,
    pub staging_bytes: usize,
    pub staging_max: usize,
    pub min_seen: u32,
    pub min_ops: usize,
    pub update_max_pct: u32,
    pub max_ops: usize,
    pub cache_entries: usize,
    pub params: ParamSource,
    /// None: statistics off; Some("") or Some("1"): stderr; else a file.
    pub stats: Option<String>,
    pub timing: bool,
    #[cfg_attr(not(feature = "fault-inject"), allow(dead_code))]
    pub fault: String,
}

fn env(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|v| !v.is_empty())
}

fn env_num(name: &str, default: usize, min: usize, max: usize, warn: &mut Vec<String>) -> usize {
    match env(name) {
        None => default,
        Some(v) => match v.parse::<usize>() {
            Ok(n) if n >= min && n <= max => n,
            _ => {
                warn.push(format!("{name}={v} 不是 {min}..{max} 之間的整數，改用預設值 {default}"));
                default
            }
        },
    }
}

impl Config {
    /// Reads the configuration; the second value lists zh-TW warnings about
    /// values that were ignored.
    pub fn from_env() -> (Config, Vec<String>) {
        let mut warn = Vec::new();
        let graph = match env("KUDA_RS_MODE").as_deref() {
            None | Some("direct") => false,
            Some("graph") => true,
            Some(v) => {
                warn.push(format!("KUDA_RS_MODE={v} 不認得（只有 direct 或 graph），改用 direct"));
                false
            }
        };
        let staging = match env("KUDA_RS_STAGING").as_deref() {
            None => graph,
            Some("1") => true,
            Some("0") => false,
            Some(v) => {
                warn.push(format!("KUDA_RS_STAGING={v} 不認得（只有 0 或 1），改用預設值"));
                graph
            }
        };
        let staging_bytes =
            env_num("KUDA_RS_STAGING_BYTES", 4 << 20, 4096, 1 << 30, &mut warn) & !31;
        let staging_max = env_num("KUDA_RS_STAGING_MAX", 64 << 10, 16, 1 << 30, &mut warn)
            .min(staging_bytes / 2);
        let params = match env("KUDA_RS_PARAMS").as_deref() {
            None | Some("auto") => ParamSource::Auto,
            Some("driver") => ParamSource::Driver,
            Some("cubin") => ParamSource::Cubin,
            Some("none") => ParamSource::None,
            Some(v) => {
                warn.push(format!(
                    "KUDA_RS_PARAMS={v} 不認得（auto、driver、cubin 或 none），改用 auto"
                ));
                ParamSource::Auto
            }
        };
        let stats = std::env::var("KUDA_RS_STATS").ok().filter(|v| v != "0");
        let timing = stats.is_some() && env("KUDA_RS_STATS_TIMING").as_deref() != Some("0");
        let cfg = Config {
            graph,
            staging,
            staging_bytes,
            staging_max,
            min_seen: env_num("KUDA_RS_GRAPH_MIN_SEEN", 2, 1, 1 << 20, &mut warn) as u32,
            min_ops: env_num("KUDA_RS_GRAPH_MIN_OPS", 2, 1, 1 << 20, &mut warn),
            update_max_pct: env_num("KUDA_RS_GRAPH_UPDATE_MAX", 50, 0, 100, &mut warn) as u32,
            max_ops: env_num("KUDA_RS_GRAPH_MAX_OPS", 8192, 1, 1 << 20, &mut warn),
            cache_entries: env_num("KUDA_RS_GRAPH_CACHE", 16, 1, 4096, &mut warn),
            params,
            stats,
            timing,
            fault: env("KUDA_RS_FAULT").unwrap_or_default(),
        };
        (cfg, warn)
    }
}
