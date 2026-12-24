//! Layer state: context binding, kernel parameter layouts, the recorder,
//! the graph cache and the pinned staging ring.  Everything here runs under
//! the one state lock taken by the exported functions (api.rs).

use std::collections::{HashMap, VecDeque};
use std::ffi::{c_void, CStr};
use std::hash::{BuildHasherDefault, Hasher};

use crate::config::{Config, ParamSource};
use crate::cubin::{self, ParamTable};
use crate::stats::{Call, Reason, Stats};
use crate::sys::*;

/// Multiplicative hasher for pointer keys (the std SipHash is needlessly
/// slow on the launch path).
#[derive(Default)]
pub struct PtrHasher(u64);

impl Hasher for PtrHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0.rotate_left(5) ^ u64::from(b)).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
        }
    }
    fn write_usize(&mut self, n: usize) {
        self.0 = (n as u64 ^ (n as u64 >> 29)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }
}

type PtrMap<V> = HashMap<usize, V, BuildHasherDefault<PtrHasher>>;

/// Argument layout of one kernel: sizes in ordinal order and the offset of
/// each argument in the recorder's arena slot (16-byte aligned).
pub struct Layout {
    pub sizes: Box<[u16]>,
    pub offs: Box<[u32]>,
    pub slot: u32,
}

impl Layout {
    pub fn new(sizes: Vec<u16>) -> Layout {
        let mut offs = Vec::with_capacity(sizes.len());
        let mut o = 0u32;
        for &s in &sizes {
            offs.push(o);
            o += (u32::from(s) + 15) & !15;
        }
        Layout { sizes: sizes.into_boxed_slice(), offs: offs.into_boxed_slice(), slot: o }
    }
}

struct FuncInfo {
    module: usize,
    /// index into `Inner::layouts`
    layout: Option<u32>,
}

const NO_LAYOUT: u32 = u32::MAX;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Launch,
    CopyDD,
    Memset,
    Upload,
}

/// One recorded operation.
struct Op {
    kind: Kind,
    func: Handle,
    grid: [u32; 3],
    block: [u32; 3],
    smem: u32,
    /// byte count (copies) or element count (memset)
    n: usize,
    /// dst (copies, memset)
    a: u64,
    /// src (device copy), value (memset), host address (upload)
    b: u64,
    arg_off: u32,
    /// index into `Inner::layouts`, NO_LAYOUT for copies and memsets
    layout: u32,
}

/// The part of an operation that decides the structure of a sequence.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Key {
    kind: Kind,
    func: usize,
    grid: [u32; 3],
    block: [u32; 3],
    smem: u32,
    n: usize,
}

impl Op {
    fn key(&self) -> Key {
        Key {
            kind: self.kind,
            func: self.func as usize,
            grid: self.grid,
            block: self.block,
            smem: self.smem,
            n: self.n,
        }
    }
}

enum NodeState {
    Kernel(Box<[u8]>),
    Pair(u64, u64),
}

struct Exec {
    graph: Handle,
    exec: Handle,
    nodes: Vec<Handle>,
    state: Vec<NodeState>,
    has_copy_nodes: bool,
}

struct Entry {
    hash: u64,
    keys: Vec<Key>,
    seen: u32,
    last: u64,
    broken: bool,
    exec: Option<Exec>,
}

/// Pinned staging ring for small uploads, split in two halves.  Leaving a
/// half records an event; entering a half waits for the event recorded when
/// that half was last left, so no copy can still be reading the bytes that
/// are about to be overwritten.  A full synchronisation frees both halves.
struct Ring {
    base: *mut u8,
    half: usize,
    cur: usize,
    off: usize,
    ev: [Handle; 2],
    ev_pending: [bool; 2],
    failed: bool,
}

pub struct Inner {
    pub drv: &'static Driver,
    pub cfg: Config,
    pub stats: Stats,
    pub ctx: Handle,
    pub dev: CUdevice,
    pub gen: u64,
    next_gen: u64,
    pub graph_on: bool,
    modules: PtrMap<ParamTable>,
    funcs: PtrMap<FuncInfo>,
    /// Argument layouts; only grows while a context lives (recorded
    /// operations refer to them by index, and are always submitted before
    /// the context goes away).
    layouts: Vec<Layout>,
    ops: Vec<Op>,
    arena: Vec<u8>,
    seq_hash: u64,
    cache: Vec<Entry>,
    tick: u64,
    changed: Vec<usize>,
    ring: Ring,
    /// Errors of submitted work not reported yet, oldest first (bounded).
    /// Only synchronising calls report them (see `sync_result`).
    pending: VecDeque<CUresult>,
}

// SAFETY: the raw pointers in Inner are opaque driver handles and one pinned
// host buffer owned by this state.  They are only used while the state lock
// is held, and the driver handles are valid from any thread once the
// thread's current context is bound (bind_current), so moving the state
// between threads is sound.
unsafe impl Send for Inner {}

thread_local! {
    static TLS_GEN: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Calls a driver entry point, counting it (and timing it when statistics
/// are on).
macro_rules! drv {
    ($self:ident, $c:ident, $call:expr) => {{
        let t = $self.stats.start();
        // SAFETY: the entry point was resolved from libcuda with the
        // documented signature; arguments are checked by the callers as the
        // C shim checks them, and pointers passed are valid for the call.
        let r = unsafe { $call };
        $self.stats.end(Call::$c, t);
        r
    }};
}
pub(crate) use drv;

#[cfg(feature = "fault-inject")]
fn fault(cfg: &Config, name: &str) -> bool {
    cfg.fault == name
}
#[cfg(not(feature = "fault-inject"))]
#[inline(always)]
fn fault(_cfg: &Config, _name: &str) -> bool {
    false
}

const PENDING_MAX: usize = 16;

/// Queues an error; false when the queue is full and it was dropped.
fn push_bounded(q: &mut VecDeque<CUresult>, e: CUresult) -> bool {
    if e == CUDA_SUCCESS {
        return true;
    }
    if q.len() < PENDING_MAX {
        q.push_back(e);
        return true;
    }
    false
}

/// The result of a synchronising call: its own error when it has one (the
/// queued errors wait for the next synchronising call), else the oldest
/// queued error, else success.
fn sync_combine(q: &mut VecDeque<CUresult>, own: CUresult) -> CUresult {
    if own != CUDA_SUCCESS {
        return own;
    }
    q.pop_front().unwrap_or(CUDA_SUCCESS)
}

const FNV_OFF: u64 = 0xcbf2_9ce4_8422_2325;
fn mix(h: u64, v: u64) -> u64 {
    (h ^ v).wrapping_mul(0x0000_0100_0000_01b3).rotate_left(7)
}

impl Inner {
    pub fn new(drv: &'static Driver, cfg: Config) -> Inner {
        let graph_on = cfg.graph && drv.graph.is_some();
        let mut stats = Stats::new(cfg.timing);
        stats.graph_api = drv.graph.as_ref().map_or(0, |g| if g.kernel_node_v2 { 2 } else { 1 });
        Inner {
            drv,
            cfg,
            stats,
            ctx: std::ptr::null_mut(),
            dev: 0,
            gen: 0,
            next_gen: 0,
            graph_on,
            modules: PtrMap::default(),
            funcs: PtrMap::default(),
            layouts: Vec::new(),
            ops: Vec::new(),
            arena: Vec::new(),
            seq_hash: FNV_OFF,
            cache: Vec::new(),
            tick: 0,
            changed: Vec::new(),
            ring: Ring {
                base: std::ptr::null_mut(),
                half: 0,
                cur: 0,
                off: 0,
                ev: [std::ptr::null_mut(); 2],
                ev_pending: [false; 2],
                failed: false,
            },
            pending: VecDeque::new(),
        }
    }

    pub fn mode_name(&self) -> &'static str {
        if self.graph_on {
            "graph"
        } else {
            "direct"
        }
    }

    // ------------------------------------------------------------------
    // errors

    /// Keeps an error of submitted work (a recorded operation that failed
    /// when it was issued) for the next synchronising call.  Calls that do
    /// not synchronise never report these: their result is their own, so
    /// an expected result such as NOT_FOUND, or the success of a call that
    /// wrote an output, is never displaced.
    pub fn defer(&mut self, e: CUresult) {
        if !push_bounded(&mut self.pending, e) {
            self.stats.errors_dropped += 1;
        }
    }

    /// The result of a synchronising call (device-to-host read, stream or
    /// context synchronise, memory free, module unload), as the driver
    /// reports asynchronous errors: the call's own error if it has one,
    /// otherwise the oldest deferred error.  Each deferred error is reported
    /// exactly once.
    pub fn sync_result(&mut self, own: CUresult) -> CUresult {
        let out = sync_combine(&mut self.pending, own);
        if own == CUDA_SUCCESS && out != CUDA_SUCCESS {
            self.stats.deferred_errors += 1;
        }
        out
    }

    // ------------------------------------------------------------------
    // context

    /// Binds the calling thread to the current context when it is not yet
    /// bound to this generation of it (new thread, or context recreated).
    pub fn bind_current(&mut self) -> Result<(), CUresult> {
        if self.ctx.is_null() {
            return Err(CUDA_ERROR_INVALID_CONTEXT);
        }
        let gen = self.gen;
        if TLS_GEN.with(|g| g.get()) == gen {
            return Ok(());
        }
        if !fault(&self.cfg, "bind") {
            let ctx = self.ctx;
            let r = drv!(self, cuCtxSetCurrent, (self.drv.cuCtxSetCurrent)(ctx));
            if r != CUDA_SUCCESS {
                return Err(r);
            }
        }
        TLS_GEN.with(|g| g.set(gen));
        Ok(())
    }

    pub fn ctx_create(&mut self, flags: u32, dev: CUdevice) -> Result<Handle, CUresult> {
        if !self.ctx.is_null() {
            return Err(CUDA_ERROR_NOT_SUPPORTED);
        }
        if flags != 0 {
            // Only valid while the primary context is inactive; the result
            // only affects how the host waits, so it is ignored (as in C).
            let _ = drv!(self, cuDevicePrimaryCtxSetFlags, (self.drv.cuDevicePrimaryCtxSetFlags)(dev, flags));
        }
        let mut ctx: Handle = std::ptr::null_mut();
        let r = drv!(self, cuDevicePrimaryCtxRetain, (self.drv.cuDevicePrimaryCtxRetain)(&mut ctx, dev));
        if r != CUDA_SUCCESS {
            return Err(r);
        }
        let r = drv!(self, cuCtxSetCurrent, (self.drv.cuCtxSetCurrent)(ctx));
        if r != CUDA_SUCCESS {
            let _ = drv!(self, cuDevicePrimaryCtxRelease, (self.drv.cuDevicePrimaryCtxRelease)(dev));
            return Err(r);
        }
        self.ctx = ctx;
        self.dev = dev;
        self.next_gen += 1;
        self.gen = self.next_gen;
        let gen = self.gen;
        TLS_GEN.with(|g| g.set(gen));
        self.pending.clear();
        Ok(ctx)
    }

    pub fn ctx_destroy(&mut self) -> CUresult {
        let r0 = self.flush(Reason::CtxDestroy);
        self.cache_clear();
        let r1 = drv!(self, cuCtxSynchronize, (self.drv.cuCtxSynchronize)());
        self.ring_free();
        self.funcs.clear();
        self.modules.clear();
        self.layouts.clear();
        let dev = self.dev;
        self.ctx = std::ptr::null_mut();
        let _ = drv!(self, cuCtxSetCurrent, (self.drv.cuCtxSetCurrent)(std::ptr::null_mut()));
        TLS_GEN.with(|g| g.set(0));
        let r2 = drv!(self, cuDevicePrimaryCtxRelease, (self.drv.cuDevicePrimaryCtxRelease)(dev));
        self.defer(r0);
        let own = if r1 != CUDA_SUCCESS { r1 } else { r2 };
        let out = self.sync_result(own);
        // The context is gone: errors still queued have no call left to
        // report them.  They are counted (statistics `errors_dropped`).
        self.stats.errors_dropped += self.pending.len() as u64;
        if r1 != CUDA_SUCCESS && r2 != CUDA_SUCCESS {
            self.stats.errors_dropped += 1; // r2 lost to r1
        }
        self.pending.clear();
        out
    }

    // ------------------------------------------------------------------
    // modules and parameter layouts

    pub fn module_loaded(&mut self, module: Handle, path: &CStr) {
        if !self.graph_on || matches!(self.cfg.params, ParamSource::Driver | ParamSource::None) {
            return;
        }
        let table = match path.to_str() {
            Ok(p) => std::fs::read(p).map(|d| cubin::param_table(&d)).unwrap_or_default(),
            Err(_) => ParamTable::new(),
        };
        self.modules.insert(module as usize, table);
    }

    pub fn module_unload(&mut self, module: Handle) -> CUresult {
        let r0 = self.flush(Reason::ModuleUnload);
        self.cache_clear();
        let m = module as usize;
        self.funcs.retain(|_, f| f.module != m);
        self.modules.remove(&m);
        let r = drv!(self, cuModuleUnload, (self.drv.cuModuleUnload)(module));
        self.defer(r0);
        self.sync_result(r)
    }

    fn driver_param_sizes(&mut self, f: Handle) -> Option<Vec<u16>> {
        let q = self.drv.cuFuncGetParamInfo?;
        let mut sizes = Vec::new();
        for i in 0..256usize {
            let (mut off, mut size) = (0usize, 0usize);
            let r = drv!(self, cuFuncGetParamInfo, q(f, i, &mut off, &mut size));
            if r == CUDA_ERROR_INVALID_VALUE {
                return Some(sizes); // past the last parameter
            }
            if r != CUDA_SUCCESS || size == 0 || size > 0xffff {
                return None;
            }
            sizes.push(size as u16);
        }
        None
    }

    pub fn function_found(&mut self, f: Handle, module: Handle, name: &CStr) {
        if !self.graph_on {
            return;
        }
        let from_driver = match self.cfg.params {
            ParamSource::Auto | ParamSource::Driver => self.driver_param_sizes(f),
            _ => None,
        };
        let from_cubin = match self.cfg.params {
            ParamSource::Auto | ParamSource::Cubin => name
                .to_str()
                .ok()
                .and_then(|n| self.modules.get(&(module as usize)).and_then(|t| t.get(n)).cloned()),
            _ => None,
        };
        let sizes = match (from_driver, from_cubin) {
            (Some(a), Some(b)) => {
                if a == b {
                    Some(a)
                } else {
                    self.stats.graph.param_conflicts += 1;
                    None
                }
            }
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        };
        if sizes.is_none() {
            self.stats.graph.unknown_params += 1;
        }
        let layout = match sizes {
            Some(mut s) => {
                if fault(&self.cfg, "arg_size") {
                    if let Some(last) = s.last_mut() {
                        *last = last.saturating_sub(1).max(1);
                    }
                }
                // functions with the same layout share one entry
                let at = self.layouts.iter().position(|l| *l.sizes == *s);
                Some(match at {
                    Some(i) => i as u32,
                    None => {
                        self.layouts.push(Layout::new(s));
                        (self.layouts.len() - 1) as u32
                    }
                })
            }
            None => None,
        };
        self.funcs.insert(f as usize, FuncInfo { module: module as usize, layout });
    }

    // ------------------------------------------------------------------
    // recording

    fn push(&mut self, op: Op) -> CUresult {
        let k = op.key();
        let mut h = mix(self.seq_hash, k.kind as u64);
        h = mix(h, k.func as u64);
        h = mix(h, u64::from(k.grid[0]) | u64::from(k.grid[1]) << 32);
        h = mix(h, u64::from(k.grid[2]) | u64::from(k.block[0]) << 32);
        h = mix(h, u64::from(k.block[1]) | u64::from(k.block[2]) << 32);
        h = mix(h, u64::from(k.smem) ^ (k.n as u64).rotate_left(32));
        self.seq_hash = h;
        self.ops.push(op);
        if self.ops.len() >= self.cfg.max_ops {
            let r = self.flush(Reason::TooLong);
            self.defer(r);
        }
        CUDA_SUCCESS
    }

    /// Records a launch.  `Err(())` means it cannot be deferred: the caller
    /// submits what is recorded and issues it directly.
    #[allow(clippy::too_many_arguments)]
    pub fn record_launch(
        &mut self,
        f: Handle,
        grid: [u32; 3],
        block: [u32; 3],
        smem: u32,
        params: *mut *mut c_void,
        extra: *mut *mut c_void,
    ) -> Result<CUresult, ()> {
        if !extra.is_null() || grid.contains(&0) || block.contains(&0) {
            return Err(());
        }
        let li = match self.funcs.get(&(f as usize)) {
            Some(FuncInfo { layout: Some(l), .. }) => *l,
            _ => return Err(()),
        };
        let layout = &self.layouts[li as usize];
        let n = layout.sizes.len();
        if n > 0 && params.is_null() {
            return Err(());
        }
        // SAFETY: kernelParams holds one pointer per parameter (the launch
        // contract of cuLaunchKernel); n is that kernel's parameter count.
        let ptrs = if n > 0 { unsafe { std::slice::from_raw_parts(params, n) } } else { &[] };
        if ptrs.iter().any(|p| p.is_null()) {
            return Err(());
        }
        let off = self.arena.len();
        let slot = layout.slot as usize;
        self.arena.reserve(slot);
        let layout = &self.layouts[li as usize];
        // SAFETY: `reserve` made room for `slot` more bytes after `off`.
        let base = unsafe { self.arena.as_mut_ptr().add(off) };
        for (i, &arg) in ptrs.iter().enumerate() {
            let size = layout.sizes[i] as usize;
            let room = ((size + 15) & !15).max(16);
            let src = arg as *const u8;
            // SAFETY: ptrs[i] points to an argument of at least `size` bytes
            // (cuLaunchKernel contract, size from the kernel metadata).  The
            // destination [offs[i], offs[i] + room) lies inside the reserved
            // slot (offs are 16-byte steps that sum to `slot`), is ours and
            // does not overlap the caller's argument.  Every byte of the
            // slot is written (padding with a fixed pattern) because slots
            // are compared byte for byte at replay.  The argument may be
            // unaligned, hence unaligned reads and writes.
            unsafe {
                let dst = base.add(layout.offs[i] as usize);
                if size <= 16 {
                    let pad = 0x5a5a_5a5a_5a5a_5a5au64;
                    let (lo, hi) = match size {
                        8 => ((src as *const u64).read_unaligned(), pad),
                        4 => (u64::from((src as *const u32).read_unaligned()) | (pad << 32), pad),
                        _ => {
                            let mut buf = [0x5au8; 16];
                            std::ptr::copy_nonoverlapping(src, buf.as_mut_ptr(), size);
                            let w = |k: usize| {
                                u64::from_ne_bytes([
                                    buf[k], buf[k + 1], buf[k + 2], buf[k + 3],
                                    buf[k + 4], buf[k + 5], buf[k + 6], buf[k + 7],
                                ])
                            };
                            (w(0), w(8))
                        }
                    };
                    (dst as *mut u64).write_unaligned(lo);
                    (dst.add(8) as *mut u64).write_unaligned(hi);
                } else {
                    std::ptr::write_bytes(dst, 0x5a, room);
                    std::ptr::copy_nonoverlapping(src, dst, size);
                }
            }
        }
        // SAFETY: all `slot` bytes after `off` were initialised above.
        unsafe { self.arena.set_len(off + slot) };
        self.stats.graph.launches_recorded += 1;
        Ok(self.push(Op {
            kind: Kind::Launch,
            func: f,
            grid,
            block,
            smem,
            n: 0,
            a: 0,
            b: 0,
            arg_off: off as u32,
            layout: li,
        }))
    }

    fn simple(kind: Kind, n: usize, a: u64, b: u64) -> Op {
        Op {
            kind,
            func: std::ptr::null_mut(),
            grid: [0; 3],
            block: [0; 3],
            smem: 0,
            n,
            a,
            b,
            arg_off: 0,
            layout: NO_LAYOUT,
        }
    }

    pub fn record_copy(&mut self, dst: u64, src: u64, n: usize) -> CUresult {
        self.stats.graph.copies_recorded += 1;
        self.push(Self::simple(Kind::CopyDD, n, dst, src))
    }

    pub fn record_memset(&mut self, dst: u64, value: u32, n: usize) -> CUresult {
        self.stats.graph.memsets_recorded += 1;
        self.push(Self::simple(Kind::Memset, n, dst, u64::from(value)))
    }

    /// Records an upload from a staging slot (already filled).
    pub fn record_upload(&mut self, dst: u64, staged: *const u8, n: usize) -> CUresult {
        self.stats.graph.uploads_recorded += 1;
        self.push(Self::simple(Kind::Upload, n, dst, staged as u64))
    }

    // ------------------------------------------------------------------
    // submission

    /// Submits everything recorded.  Every recorded operation is issued,
    /// also after one of them fails, as the stream would run them: a
    /// launch-configuration error is not sticky, and after a sticky error
    /// the later operations fail as well.  The return value is the first
    /// error of the submission.
    pub fn flush(&mut self, why: Reason) -> CUresult {
        if self.ops.is_empty() {
            self.stats.flush_empty[why as usize] += 1;
            return CUDA_SUCCESS;
        }
        self.stats.flushes[why as usize] += 1;
        self.stats.flush_ops[why as usize] += self.ops.len() as u64;
        self.tick += 1;
        let ops = std::mem::take(&mut self.ops);
        let t = self.stats.start();
        let r = self.submit(&ops);
        if let Some(t) = t {
            self.stats.flush_ns[why as usize] += t.elapsed().as_nanos() as u64;
        }
        let mut ops = ops;
        ops.clear();
        self.ops = ops;
        self.arena.clear();
        self.seq_hash = FNV_OFF;
        r
    }

    fn find_entry(&self, ops: &[Op]) -> Option<usize> {
        let h = self.seq_hash;
        self.cache.iter().position(|e| {
            e.hash == h && e.keys.len() == ops.len() && e.keys.iter().zip(ops).all(|(k, o)| *k == o.key())
        })
    }

    fn submit(&mut self, ops: &[Op]) -> CUresult {
        if ops.len() < self.cfg.min_ops {
            // one graph launch cannot replace fewer calls than this
            self.stats.graph.seq_too_short += 1;
            return self.issue_direct(ops);
        }
        let idx = match self.find_entry(ops) {
            Some(i) => i,
            None => {
                self.stats.graph.seq_first_seen += 1;
                let e = Entry {
                    hash: self.seq_hash,
                    keys: ops.iter().map(Op::key).collect(),
                    seen: 1,
                    last: self.tick,
                    broken: false,
                    exec: None,
                };
                let i = self.cache_insert(e);
                if self.cfg.min_seen > 1 {
                    return self.issue_direct(ops);
                }
                // KUDA_RS_GRAPH_MIN_SEEN=1: build on the first sighting
                return self.build_or_direct(i, ops);
            }
        };
        let tick = self.tick;
        let e = &mut self.cache[idx];
        e.seen = e.seen.saturating_add(1);
        e.last = tick;
        if self.cache[idx].exec.is_some() {
            return self.replay(idx, ops);
        }
        let e = &self.cache[idx];
        if e.broken || e.seen < self.cfg.min_seen {
            self.stats.graph.seq_seen_not_built += 1;
            return self.issue_direct(ops);
        }
        self.build_or_direct(idx, ops)
    }

    /// Build, instantiate and launch the graph of cache entry `idx`; on a
    /// failed build mark the entry broken and issue the sequence directly.
    fn build_or_direct(&mut self, idx: usize, ops: &[Op]) -> CUresult {
        match self.build(ops) {
            Ok(x) => {
                self.stats.graph.graphs_built += 1;
                self.cache[idx].exec = Some(x);
                self.launch_cached(idx, ops)
            }
            Err(()) => {
                self.stats.graph.build_failures += 1;
                self.cache[idx].broken = true;
                self.issue_direct(ops)
            }
        }
    }

    /// Insert `e` (evicting the least recently used entry when the cache is
    /// full) and return its index.
    fn cache_insert(&mut self, e: Entry) -> usize {
        if self.cache.len() >= self.cfg.cache_entries {
            let mut lru = 0;
            for (i, c) in self.cache.iter().enumerate() {
                if c.last < self.cache[lru].last {
                    lru = i;
                }
            }
            let old = self.cache.swap_remove(lru);
            self.stats.graph.evictions += 1;
            if let Some(x) = old.exec {
                self.exec_destroy(x);
            }
        }
        self.cache.push(e);
        self.cache.len() - 1
    }

    fn exec_destroy(&mut self, x: Exec) {
        if let Some(g) = self.drv.graph.as_ref() {
            let (de, dg) = (g.cuGraphExecDestroy, g.cuGraphDestroy);
            if !x.exec.is_null() {
                let _ = drv!(self, cuGraphExecDestroy, de(x.exec));
            }
            if !x.graph.is_null() {
                let _ = drv!(self, cuGraphDestroy, dg(x.graph));
            }
        }
    }

    pub fn cache_clear(&mut self) {
        let cache = std::mem::take(&mut self.cache);
        for e in cache {
            if let Some(x) = e.exec {
                self.exec_destroy(x);
            }
        }
    }

    /// Drops cached graphs with memcpy or memset nodes.  The driver's exec
    /// updates of those nodes need operands from the same context as the
    /// originals and fail (INVALID_VALUE) when the original operands'
    /// mappings changed, which a free does; dropping the graph at the free
    /// is the conservative choice (it is rebuilt when seen again).
    pub fn cache_drop_copy_graphs(&mut self) {
        if fault(&self.cfg, "keep_copy_graphs") {
            return; // reverse check: keep them across the free
        }
        let mut i = 0;
        while i < self.cache.len() {
            if self.cache[i].exec.as_ref().is_some_and(|x| x.has_copy_nodes) {
                let e = self.cache.swap_remove(i);
                if let Some(x) = e.exec {
                    self.exec_destroy(x);
                }
            } else {
                i += 1;
            }
        }
    }

    /// Pointer array for a recorded launch (valid while the arena is).
    fn arg_ptrs(&mut self, op: &Op, out: &mut Vec<*mut c_void>) {
        out.clear();
        if let Some(l) = self.layouts.get(op.layout as usize) {
            let base = self.arena.as_mut_ptr();
            for &o in l.offs.iter() {
                // SAFETY: arg_off + o lies inside the slot recorded for op.
                out.push(unsafe { base.add(op.arg_off as usize + o as usize) } as *mut c_void);
            }
        }
    }

    fn issue_one(&mut self, op: &Op, ptrs: &mut Vec<*mut c_void>) -> CUresult {
        match op.kind {
            Kind::Launch => {
                self.arg_ptrs(op, ptrs);
                let pp = if ptrs.is_empty() { std::ptr::null_mut() } else { ptrs.as_mut_ptr() };
                drv!(
                    self,
                    cuLaunchKernel,
                    (self.drv.cuLaunchKernel)(
                        op.func,
                        op.grid[0],
                        op.grid[1],
                        op.grid[2],
                        op.block[0],
                        op.block[1],
                        op.block[2],
                        op.smem,
                        std::ptr::null_mut(),
                        pp,
                        std::ptr::null_mut()
                    )
                )
            }
            Kind::CopyDD => drv!(self, cuMemcpyDtoD, (self.drv.cuMemcpyDtoD)(op.a, op.b, op.n)),
            Kind::Memset => drv!(self, cuMemsetD32, (self.drv.cuMemsetD32)(op.a, op.b as u32, op.n)),
            Kind::Upload => match self.drv.cuMemcpyHtoDAsync {
                Some(f) => drv!(
                    self,
                    cuMemcpyHtoDAsync,
                    f(op.a, op.b as *const c_void, op.n, std::ptr::null_mut())
                ),
                None => CUDA_ERROR_NOT_SUPPORTED,
            },
        }
    }

    /// Issues every operation in order and returns the first error.  An
    /// operation the driver rejects does not stop the ones after it (the
    /// stream semantics the C shim has, where each call is issued).
    fn issue_direct(&mut self, ops: &[Op]) -> CUresult {
        let mut ptrs = Vec::with_capacity(32);
        let mut first = CUDA_SUCCESS;
        for op in ops {
            if first != CUDA_SUCCESS && fault(&self.cfg, "stop_at_error") {
                break; // reverse check: the old behaviour
            }
            let r = self.issue_one(op, &mut ptrs);
            self.stats.graph.ops_issued_direct += 1;
            if first == CUDA_SUCCESS {
                first = r;
            }
        }
        first
    }

    /// Launches the cached executable graph of entry `idx`.  If the driver
    /// refuses the launch, nothing of the graph was enqueued: the graph is
    /// dropped, the entry is not rebuilt, and the sequence is issued
    /// directly so that no recorded operation is lost.
    fn launch_cached(&mut self, idx: usize, ops: &[Op]) -> CUresult {
        let launch = match self.drv.graph.as_ref() {
            Some(g) => g.cuGraphLaunch,
            None => return self.issue_direct(ops),
        };
        let exec = match self.cache[idx].exec.as_ref() {
            Some(x) => x.exec,
            None => return self.issue_direct(ops),
        };
        let r = drv!(self, cuGraphLaunch, launch(exec, std::ptr::null_mut()));
        if r == CUDA_SUCCESS {
            return r;
        }
        self.stats.graph.launch_failures += 1;
        if let Some(x) = self.cache[idx].exec.take() {
            self.exec_destroy(x);
        }
        self.cache[idx].broken = true;
        self.issue_direct(ops)
    }

    fn node_state(&self, op: &Op) -> NodeState {
        match op.kind {
            Kind::Launch => {
                let slot = self.layouts.get(op.layout as usize).map_or(0, |l| l.slot) as usize;
                let s = op.arg_off as usize;
                NodeState::Kernel(self.arena[s..s + slot].into())
            }
            _ => NodeState::Pair(op.a, op.b),
        }
    }

    fn node_matches(&self, st: &NodeState, op: &Op) -> bool {
        match st {
            NodeState::Kernel(b) => {
                let s = op.arg_off as usize;
                let cur = &self.arena[s..s + b.len()];
                // slots are multiples of 16 bytes: compare in 8-byte words
                b.chunks_exact(8).zip(cur.chunks_exact(8)).all(|(x, y)| {
                    u64::from_ne_bytes([x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7]])
                        == u64::from_ne_bytes([y[0], y[1], y[2], y[3], y[4], y[5], y[6], y[7]])
                })
            }
            NodeState::Pair(a, b) => *a == op.a && *b == op.b,
        }
    }

    fn kernel_params(op: &Op, ptrs: &mut [*mut c_void]) -> KernelNodeParams {
        KernelNodeParams {
            func: op.func,
            grid: op.grid,
            block: op.block,
            shared_mem_bytes: op.smem,
            kernel_params: if ptrs.is_empty() { std::ptr::null_mut() } else { ptrs.as_mut_ptr() },
            extra: std::ptr::null_mut(),
            kern: std::ptr::null_mut(),
            ctx: std::ptr::null_mut(),
        }
    }

    fn copy_params(op: &Op) -> Memcpy3d {
        let mut c = Memcpy3d::linear(op.n);
        c.dst_device = op.a;
        if op.kind == Kind::Upload {
            c.src_memory_type = CU_MEMORYTYPE_HOST;
            c.src_host = op.b as *const c_void;
        } else {
            c.src_device = op.b;
        }
        c
    }

    fn memset_params(op: &Op) -> MemsetNodeParams {
        MemsetNodeParams {
            dst: op.a,
            pitch: op.n * 4,
            value: op.b as u32,
            element_size: 4,
            width: op.n,
            height: 1,
        }
    }

    /// Builds and instantiates a graph: one node per operation, each node
    /// depending on the previous one (the exact order of the stream).
    fn build(&mut self, ops: &[Op]) -> Result<Exec, ()> {
        let g = match self.drv.graph.as_ref() {
            Some(g) => g,
            None => return Err(()),
        };
        let mut graph: Handle = std::ptr::null_mut();
        if drv!(self, cuGraphCreate, (g.cuGraphCreate)(&mut graph, 0)) != CUDA_SUCCESS {
            return Err(());
        }
        let mut x = Exec {
            graph,
            exec: std::ptr::null_mut(),
            nodes: Vec::with_capacity(ops.len()),
            state: Vec::with_capacity(ops.len()),
            has_copy_nodes: false,
        };
        let ctx = self.ctx;
        let mut ptrs = Vec::with_capacity(32);
        let mut prev: Handle = std::ptr::null_mut();
        for op in ops {
            let mut node: Handle = std::ptr::null_mut();
            let (deps, nd): (*const Handle, usize) =
                if prev.is_null() { (std::ptr::null(), 0) } else { (&prev, 1) };
            let r = match op.kind {
                Kind::Launch => {
                    self.arg_ptrs(op, &mut ptrs);
                    let p = Self::kernel_params(op, &mut ptrs);
                    drv!(self, cuGraphAddKernelNode, (g.cuGraphAddKernelNode)(&mut node, graph, deps, nd, &p))
                }
                Kind::CopyDD | Kind::Upload => {
                    x.has_copy_nodes = true;
                    let c = Self::copy_params(op);
                    drv!(self, cuGraphAddMemcpyNode, (g.cuGraphAddMemcpyNode)(&mut node, graph, deps, nd, &c, ctx))
                }
                Kind::Memset => {
                    x.has_copy_nodes = true;
                    let m = Self::memset_params(op);
                    drv!(self, cuGraphAddMemsetNode, (g.cuGraphAddMemsetNode)(&mut node, graph, deps, nd, &m, ctx))
                }
            };
            if r != CUDA_SUCCESS {
                self.exec_destroy(x);
                return Err(());
            }
            x.nodes.push(node);
            x.state.push(self.node_state(op));
            prev = node;
        }
        let mut exec: Handle = std::ptr::null_mut();
        if drv!(self, cuGraphInstantiate, (g.cuGraphInstantiateWithFlags)(&mut exec, graph, 0)) != CUDA_SUCCESS {
            self.exec_destroy(x);
            return Err(());
        }
        x.exec = exec;
        Ok(x)
    }

    fn replay(&mut self, idx: usize, ops: &[Op]) -> CUresult {
        let mut changed = std::mem::take(&mut self.changed);
        changed.clear();
        if let Some(x) = self.cache[idx].exec.as_ref() {
            for (i, op) in ops.iter().enumerate() {
                if !self.node_matches(&x.state[i], op) {
                    changed.push(i);
                }
            }
        }
        let n = ops.len();
        let pct = changed.len() * 100 / n.max(1);
        self.stats.graph.update_pct_hist[(pct / 10).min(10)] += 1;
        let r = if changed.len() * 100 > n * self.cfg.update_max_pct as usize {
            self.stats.graph.too_many_updates += 1;
            self.issue_direct(ops)
        } else {
            self.apply_and_launch(idx, ops, &changed)
        };
        self.changed = changed;
        r
    }

    fn apply_and_launch(&mut self, idx: usize, ops: &[Op], changed: &[usize]) -> CUresult {
        let g = match self.drv.graph.as_ref() {
            Some(g) => g,
            None => return self.issue_direct(ops),
        };
        let mut x = match self.cache[idx].exec.take() {
            Some(x) => x,
            None => return self.issue_direct(ops),
        };
        let ctx = self.ctx;
        let mut ptrs = Vec::with_capacity(32);
        let mut skip_one = fault(&self.cfg, "node_update");
        for &i in changed {
            let op = &ops[i];
            let node = x.nodes[i];
            let r = match op.kind {
                Kind::Launch => {
                    if skip_one {
                        skip_one = false;
                        x.state[i] = self.node_state(op);
                        continue;
                    }
                    self.arg_ptrs(op, &mut ptrs);
                    let p = Self::kernel_params(op, &mut ptrs);
                    self.stats.graph.nodes_updated_kernel += 1;
                    drv!(self, cuGraphExecKernelNodeSetParams, (g.cuGraphExecKernelNodeSetParams)(x.exec, node, &p))
                }
                Kind::CopyDD | Kind::Upload => {
                    let c = Self::copy_params(op);
                    self.stats.graph.nodes_updated_memcpy += 1;
                    drv!(self, cuGraphExecMemcpyNodeSetParams, (g.cuGraphExecMemcpyNodeSetParams)(x.exec, node, &c, ctx))
                }
                Kind::Memset => {
                    let m = Self::memset_params(op);
                    self.stats.graph.nodes_updated_memset += 1;
                    drv!(self, cuGraphExecMemsetNodeSetParams, (g.cuGraphExecMemsetNodeSetParams)(x.exec, node, &m, ctx))
                }
            };
            if r != CUDA_SUCCESS {
                // The executable graph is in an unknown state: drop it and
                // issue this sequence directly; it is not rebuilt.
                self.stats.graph.update_failures += 1;
                self.exec_destroy(x);
                self.cache[idx].broken = true;
                return self.issue_direct(ops);
            }
            x.state[i] = self.node_state(op);
        }
        self.cache[idx].exec = Some(x);
        self.stats.graph.replays += 1;
        self.stats.graph.replay_nodes += ops.len() as u64;
        self.launch_cached(idx, ops)
    }

    // ------------------------------------------------------------------
    // staging ring

    fn ring_alloc(&mut self) -> bool {
        if !self.ring.base.is_null() {
            return true;
        }
        if self.ring.failed {
            return false;
        }
        let d = self.drv;
        let (ha, ec) = match (d.cuMemHostAlloc, d.cuEventCreate, d.cuEventRecord, d.cuEventSynchronize, d.cuMemcpyHtoDAsync) {
            (Some(ha), Some(ec), Some(_), Some(_), Some(_)) => (ha, ec),
            _ => {
                self.ring.failed = true;
                self.stats.staging.alloc_failures += 1;
                return false;
            }
        };
        let size = self.cfg.staging_bytes;
        let mut p: *mut c_void = std::ptr::null_mut();
        let mut ev = [std::ptr::null_mut(); 2];
        let mut ok = drv!(self, cuMemHostAlloc, ha(&mut p, size, 0)) == CUDA_SUCCESS && !p.is_null();
        for e in ev.iter_mut() {
            ok = ok && drv!(self, cuEventCreate, ec(e, 0x2 /* DISABLE_TIMING */)) == CUDA_SUCCESS;
        }
        if !ok {
            self.ring.failed = true;
            self.stats.staging.alloc_failures += 1;
            self.ring.base = p as *mut u8;
            self.ring.ev = ev;
            self.ring_free();
            self.ring.failed = true;
            return false;
        }
        self.ring = Ring {
            base: p as *mut u8,
            half: size / 2,
            cur: 0,
            off: 0,
            ev,
            ev_pending: [false; 2],
            failed: false,
        };
        true
    }

    fn ring_free(&mut self) {
        let d = self.drv;
        for i in 0..2 {
            let e = self.ring.ev[i];
            if !e.is_null() {
                if let Some(f) = d.cuEventDestroy {
                    let _ = drv!(self, cuEventDestroy, f(e));
                }
            }
        }
        if !self.ring.base.is_null() {
            if let Some(f) = d.cuMemFreeHost {
                let b = self.ring.base as *mut c_void;
                let _ = drv!(self, cuMemFreeHost, f(b));
            }
        }
        self.ring = Ring {
            base: std::ptr::null_mut(),
            half: 0,
            cur: 0,
            off: 0,
            ev: [std::ptr::null_mut(); 2],
            ev_pending: [false; 2],
            failed: false,
        };
    }

    /// Every operation issued so far has completed: both halves are free.
    pub fn ring_reset(&mut self) {
        if !self.ring.base.is_null() && (self.ring.off != 0 || self.ring.cur != 0 || self.ring.ev_pending != [false; 2]) {
            self.stats.staging.resets += 1;
        }
        self.ring.cur = 0;
        self.ring.off = 0;
        self.ring.ev_pending = [false; 2];
    }

    /// Copies `n` bytes from `src` into a staging slot.  `Ok(None)` when the
    /// ring is off, too small or unavailable.
    pub fn stage(&mut self, src: *const c_void, n: usize) -> Result<Option<*const u8>, CUresult> {
        if !self.cfg.staging || n == 0 || n > self.cfg.staging_max || !self.ring_alloc() {
            return Ok(None);
        }
        let need = (n + 15) & !15;
        if self.ring.off + need > self.ring.half {
            self.stats.staging.wraps += 1;
            if self.graph_on {
                // recorded copies from this half must be issued before the
                // event that marks the half as done
                let r = self.flush(Reason::StagingWrap);
                self.defer(r);
            }
            let d = self.drv;
            let (rec, sync) = match (d.cuEventRecord, d.cuEventSynchronize) {
                (Some(a), Some(b)) => (a, b),
                _ => return Ok(None),
            };
            let cur = self.ring.cur;
            let ev = self.ring.ev[cur];
            let r = drv!(self, cuEventRecord, rec(ev, std::ptr::null_mut()));
            if r != CUDA_SUCCESS {
                return Err(r);
            }
            self.ring.ev_pending[cur] = true;
            let other = 1 - cur;
            if self.ring.ev_pending[other] && !fault(&self.cfg, "ring_wait") {
                let t = std::time::Instant::now();
                let e = self.ring.ev[other];
                let r = drv!(self, cuEventSynchronize, sync(e));
                self.stats.staging.waits += 1;
                self.stats.staging.wait_ns += t.elapsed().as_nanos() as u64;
                if r != CUDA_SUCCESS {
                    return Err(r);
                }
            }
            self.ring.ev_pending[other] = false;
            self.ring.cur = other;
            self.ring.off = 0;
        }
        let at = self.ring.cur * self.ring.half + self.ring.off;
        self.ring.off += need;
        // SAFETY: base points to staging_bytes of pinned memory owned by the
        // ring; at + n <= half * 2; src is valid for n bytes (kuMemcpyHtoD
        // contract); the two ranges cannot overlap (the ring is ours).
        let dst = unsafe {
            let dst = self.ring.base.add(at);
            std::ptr::copy_nonoverlapping(src as *const u8, dst, n);
            dst
        };
        self.stats.staging.staged += 1;
        self.stats.staging.staged_bytes += n as u64;
        Ok(Some(dst as *const u8))
    }

    pub fn fault_order(&self) -> bool {
        fault(&self.cfg, "order")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_slots_are_aligned() {
        let l = Layout::new(vec![8, 4, 1, 16, 72]);
        assert_eq!(&*l.offs, &[0, 16, 32, 48, 64]);
        assert_eq!(l.slot, 64 + 80);
    }

    #[test]
    fn deferred_errors_keep_order_and_own_errors_win() {
        let mut q = VecDeque::new();
        assert_eq!(sync_combine(&mut q, CUDA_SUCCESS), CUDA_SUCCESS);
        assert!(push_bounded(&mut q, 719)); // a submission failed
        assert!(push_bounded(&mut q, 1));
        // a synchronising call with its own error keeps it
        assert_eq!(sync_combine(&mut q, 400), 400);
        assert_eq!(sync_combine(&mut q, CUDA_SUCCESS), 719);
        assert_eq!(sync_combine(&mut q, CUDA_SUCCESS), 1);
        assert_eq!(sync_combine(&mut q, CUDA_SUCCESS), CUDA_SUCCESS);
        for _ in 0..PENDING_MAX {
            assert!(push_bounded(&mut q, 2));
        }
        assert!(!push_bounded(&mut q, 2)); // full: reported as dropped
        assert_eq!(q.len(), PENDING_MAX);
    }
}
