//! Counters, printed at process exit when `KUDA_RS_STATS` is set.
//!
//! Driver calls are always counted (a plain increment under the state lock);
//! host time inside driver calls is measured only when statistics are on.
//! Output format: one zh-TW title line starting with `#`, then one record
//! per line, fields separated by spaces, ASCII keys first (for scripts).

use std::fmt::Write as _;
use std::time::Instant;

macro_rules! calls {
    ($($n:ident),* $(,)?) => {
        #[allow(non_camel_case_types, dead_code)]
        #[derive(Clone, Copy)]
        #[repr(usize)]
        pub enum Call { $($n),*, Count }
        pub const CALL_NAMES: &[&str] = &[$(stringify!($n)),*];
    };
}

calls!(
    cuInit,
    cuDeviceGetCount,
    cuDeviceGet,
    cuDeviceGetName,
    cuDeviceGetAttribute,
    cuDevicePrimaryCtxSetFlags,
    cuDevicePrimaryCtxRetain,
    cuDevicePrimaryCtxRelease,
    cuCtxSetCurrent,
    cuCtxSynchronize,
    cuModuleLoad,
    cuModuleUnload,
    cuModuleGetFunction,
    cuFuncGetAttribute,
    cuFuncGetParamInfo,
    cuOccupancyMaxActiveBlocksPerMultiprocessor,
    cuMemAlloc,
    cuMemFree,
    cuMemsetD32,
    cuMemcpyHtoD,
    cuMemcpyHtoDAsync,
    cuMemcpyDtoH,
    cuMemcpyDtoD,
    cuMemHostAlloc,
    cuMemFreeHost,
    cuLaunchKernel,
    cuEventCreate,
    cuEventRecord,
    cuEventSynchronize,
    cuEventDestroy,
    cuGraphCreate,
    cuGraphDestroy,
    cuGraphAddKernelNode,
    cuGraphAddMemcpyNode,
    cuGraphAddMemsetNode,
    cuGraphInstantiate,
    cuGraphExecKernelNodeSetParams,
    cuGraphExecMemcpyNodeSetParams,
    cuGraphExecMemsetNodeSetParams,
    cuGraphLaunch,
    cuGraphExecDestroy,
    cuGetErrorString,
);

/// Why recorded work was submitted.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(usize)]
pub enum Reason {
    DtoH,
    StreamSync,
    CtxSync,
    ModuleUnload,
    MemFree,
    CtxDestroy,
    NotDeferrable,
    LargeUpload,
    StagingWrap,
    TooLong,
    Count,
}

pub const REASON_NAMES: &[&str] = &[
    "dtoh",
    "stream_sync",
    "ctx_sync",
    "module_unload",
    "mem_free",
    "ctx_destroy",
    "not_deferrable",
    "large_upload",
    "staging_wrap",
    "too_long",
];

#[derive(Default)]
pub struct Graph {
    pub launches_recorded: u64,
    pub copies_recorded: u64,
    pub memsets_recorded: u64,
    pub uploads_recorded: u64,
    pub launches_not_deferred: u64,
    pub unknown_params: u64,
    pub param_conflicts: u64,
    pub seq_first_seen: u64,
    pub seq_too_short: u64,
    pub seq_seen_not_built: u64,
    pub graphs_built: u64,
    pub build_failures: u64,
    pub replays: u64,
    pub replay_nodes: u64,
    pub too_many_updates: u64,
    pub update_failures: u64,
    /// cuGraphLaunch refused (the sequence was then issued directly)
    pub launch_failures: u64,
    pub nodes_updated_kernel: u64,
    pub nodes_updated_memcpy: u64,
    pub nodes_updated_memset: u64,
    pub evictions: u64,
    pub ops_issued_direct: u64,
    /// Histogram of updated-node percentage per replay candidate, 10% bins.
    pub update_pct_hist: [u64; 11],
}

#[derive(Default)]
pub struct Staging {
    pub staged: u64,
    pub staged_bytes: u64,
    pub wraps: u64,
    pub waits: u64,
    pub wait_ns: u64,
    pub resets: u64,
    pub alloc_failures: u64,
}

pub struct Stats {
    pub timing: bool,
    pub calls: [u64; Call::Count as usize],
    pub call_ns: [u64; Call::Count as usize],
    pub flushes: [u64; Reason::Count as usize],
    pub flush_ops: [u64; Reason::Count as usize],
    pub flush_empty: [u64; Reason::Count as usize],
    /// host time spent submitting, per synchronisation point (timing on)
    pub flush_ns: [u64; Reason::Count as usize],
    pub graph: Graph,
    pub staging: Staging,
    pub deferred_errors: u64,
    /// errors of submitted work that no call reported: the queue was full,
    /// or the context was destroyed with errors still queued
    pub errors_dropped: u64,
    pub ku_calls: u64,
    /// 0: no graph entry points, 1: v1 kernel-node names, 2: `_v2` names.
    pub graph_api: u32,
}

impl Stats {
    pub fn new(timing: bool) -> Stats {
        Stats {
            timing,
            calls: [0; Call::Count as usize],
            call_ns: [0; Call::Count as usize],
            flushes: [0; Reason::Count as usize],
            flush_ops: [0; Reason::Count as usize],
            flush_empty: [0; Reason::Count as usize],
            flush_ns: [0; Reason::Count as usize],
            graph: Graph::default(),
            staging: Staging::default(),
            deferred_errors: 0,
            errors_dropped: 0,
            ku_calls: 0,
            graph_api: 0,
        }
    }

    #[inline]
    pub fn start(&self) -> Option<Instant> {
        if self.timing {
            Some(Instant::now())
        } else {
            None
        }
    }

    #[inline]
    pub fn end(&mut self, c: Call, t: Option<Instant>) {
        self.calls[c as usize] += 1;
        if let Some(t) = t {
            self.call_ns[c as usize] += t.elapsed().as_nanos() as u64;
        }
    }

    pub fn render(&self, mode: &str) -> String {
        let mut s = String::new();
        let total: u64 = self.calls.iter().sum();
        let total_ns: u64 = self.call_ns.iter().sum();
        let _ = writeln!(
            s,
            "# kuda-cuda 統計（模式：{mode}；驅動呼叫計時：{}）",
            if self.timing { "開" } else { "關" }
        );
        let _ = writeln!(s, "# 欄位：call <進入點> <次數> <驅動內主機時間 ns>");
        let _ = writeln!(s, "graph_api {}", self.graph_api);
        let _ = writeln!(s, "ku_calls {}", self.ku_calls);
        let _ = writeln!(s, "driver_calls_total {total} {total_ns}");
        for (i, n) in CALL_NAMES.iter().enumerate() {
            if self.calls[i] > 0 {
                let _ = writeln!(s, "call {n} {} {}", self.calls[i], self.call_ns[i]);
            }
        }
        let _ = writeln!(
            s,
            "# 欄位：flush <同步點> <次數> <送出的操作數> <沒有待送操作的次數> <送出時的主機時間 ns>"
        );
        for (i, n) in REASON_NAMES.iter().enumerate() {
            if self.flushes[i] + self.flush_empty[i] > 0 {
                let _ = writeln!(
                    s,
                    "flush {n} {} {} {} {}",
                    self.flushes[i], self.flush_ops[i], self.flush_empty[i], self.flush_ns[i]
                );
            }
        }
        let g = &self.graph;
        let rows: [(&str, u64); 22] = [
            ("launches_recorded", g.launches_recorded),
            ("copies_recorded", g.copies_recorded),
            ("memsets_recorded", g.memsets_recorded),
            ("uploads_recorded", g.uploads_recorded),
            ("launches_not_deferred", g.launches_not_deferred),
            ("functions_unknown_params", g.unknown_params),
            ("functions_param_conflict", g.param_conflicts),
            ("sequences_first_seen", g.seq_first_seen),
            ("sequences_too_short", g.seq_too_short),
            ("sequences_seen_not_built", g.seq_seen_not_built),
            ("graphs_instantiated", g.graphs_built),
            ("graph_build_failures", g.build_failures),
            ("replays", g.replays),
            ("replay_nodes", g.replay_nodes),
            ("replays_rejected_too_many_updates", g.too_many_updates),
            ("update_failures", g.update_failures),
            ("graph_launch_failures", g.launch_failures),
            ("nodes_updated_kernel", g.nodes_updated_kernel),
            ("nodes_updated_memcpy", g.nodes_updated_memcpy),
            ("nodes_updated_memset", g.nodes_updated_memset),
            ("cache_evictions", g.evictions),
            ("ops_issued_direct", g.ops_issued_direct),
        ];
        for (k, v) in rows {
            let _ = writeln!(s, "graph {k} {v}");
        }
        let _ = write!(s, "graph update_pct_hist");
        for v in g.update_pct_hist {
            let _ = write!(s, " {v}");
        }
        let _ = writeln!(s);
        let st = &self.staging;
        let rows: [(&str, u64); 7] = [
            ("uploads", st.staged),
            ("bytes", st.staged_bytes),
            ("wraps", st.wraps),
            ("waits", st.waits),
            ("wait_ns", st.wait_ns),
            ("resets", st.resets),
            ("alloc_failures", st.alloc_failures),
        ];
        for (k, v) in rows {
            let _ = writeln!(s, "staging {k} {v}");
        }
        let _ = writeln!(s, "deferred_errors {}", self.deferred_errors);
        let _ = writeln!(s, "errors_dropped {}", self.errors_dropped);
        s
    }
}
