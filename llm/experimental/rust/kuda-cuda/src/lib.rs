//! kuda-cuda: the ku* functions the llm engine uses, on the NVIDIA CUDA
//! Driver API, as a static library that replaces the C shim of route B1
//! (kuda/backends/cuda_driver_b1: kuda_cuda.c + cuda_bridge.c) at link time.
//!
//! Exported symbols: exactly the 24 ku* functions of the engine, under the
//! names kuda.h maps them to (kuInit, kuDeviceGetCount, kuDeviceGet,
//! kuDeviceGetName, kuDeviceGetAttribute, kuCtxCreate_v2, kuCtxDestroy_v2,
//! kuCtxSynchronize, kuStreamCreate, kuStreamDestroy_v2, kuStreamSynchronize,
//! kuModuleLoad, kuModuleUnload, kuModuleGetFunction, kuFuncGetAttribute,
//! kuOccupancyMaxActiveBlocksPerMultiprocessor, kuMemAlloc_v2, kuMemFree_v2,
//! kuMemsetD32_v2, kuMemcpyHtoD_v2, kuMemcpyDtoH_v2, kuMemcpyDtoD_v2,
//! kuLaunchKernel, kuGetErrorString).
//!
//! libcuda is opened at run time (dlopen of `libcuda.so.1`, or the file in
//! `KUDA_RS_LIBCUDA`); when it is missing, kuInit prints one zh-TW message
//! to stderr and returns CUDA_ERROR_NO_DEVICE.  Link with `-ldl -lpthread`.
//!
//! The two rules of the C shim hold unchanged:
//!
//! 1. Context per thread.  The driver's current context is per thread, and
//!    llm_server loads the model on one thread and runs requests on others.
//!    Every call that needs a context first binds the calling thread: a
//!    generation number per context creation, remembered per thread, so a
//!    thread that already holds the current generation costs one integer
//!    compare and no driver call.
//!
//! 2. One stream, in call order.  Every launch, copy and memset goes to the
//!    legacy default stream whatever stream handle the caller passes
//!    (kuStreamCreate hands out a token; kuStreamSynchronize waits for the
//!    whole context).  A blocking read therefore sees every earlier launch.
//!
//! Two modes, chosen by `KUDA_RS_MODE` at kuInit:
//!
//! * `direct` (default): the same driver calls as the C shim, one per ku*
//!   call.  Only with `KUDA_RS_STAGING=1` do small uploads change: they are
//!   copied into a pinned staging ring and issued asynchronously
//!   (cuMemcpyHtoDAsync) instead of with the synchronous copy.
//!
//! * `graph`: launches, device-to-device copies, memsets and small uploads
//!   (through the staging ring) are recorded, not issued.  The recorded
//!   sequence is submitted at a synchronisation point: a device-to-host
//!   read, stream or context synchronise, module unload, memory free,
//!   context destroy, an upload too large for the ring, the ring changing
//!   halves, a sequence longer than `KUDA_RS_GRAPH_MAX_OPS`, or a call that
//!   cannot be deferred (a launch with `extra`, a zero dimension, or a
//!   function whose argument sizes are unknown; zero-byte copies).
//!   Sequences shorter than `KUDA_RS_GRAPH_MIN_OPS` (default 2) are issued
//!   directly: one graph launch cannot replace fewer calls.  At
//!   submission the structure of the sequence (functions, grid and block
//!   shapes, shared memory, copy and memset sizes) is looked up in a cache:
//!   - first time seen: issued directly, structure remembered (with
//!     `KUDA_RS_GRAPH_MIN_SEEN=1` the graph is built at once instead);
//!   - seen `KUDA_RS_GRAPH_MIN_SEEN` times (default 2): a CUDA graph is built
//!     (one node per operation, each depending on the previous one, so the
//!     stream order is kept exactly), instantiated and launched;
//!   - cached graph: only the nodes whose arguments differ from the last
//!     launch are updated (cuGraphExec*NodeSetParams), then one cuGraphLaunch.
//!     When more than `KUDA_RS_GRAPH_UPDATE_MAX` percent (default 50) of the
//!     nodes changed, the sequence is issued directly instead; both outcomes
//!     are counted, with a histogram of the changed fraction, so the
//!     threshold can be set from measurements on the card.
//!
//!   Argument bytes are copied at kuLaunchKernel (the caller may reuse its
//!   argument storage at once), which needs the size of every argument:
//!   from cuFuncGetParamInfo when the driver exports it (CUDA 12.4+), else
//!   from the KPARAM_INFO attributes of the cubin given to kuModuleLoad.
//!   Both present and disagreeing, or neither: the function's launches are
//!   issued directly, sizes are never guessed (`KUDA_RS_PARAMS` selects the
//!   source for tests).
//!
//!   Ordering with uploads: an upload is either recorded in sequence (small,
//!   staged) or submits the recorded work before it is issued, so it can
//!   never overtake a recorded launch that reads the old contents.
//!
//! Staging ring (`KUDA_RS_STAGING`, on by default in graph mode;
//! `KUDA_RS_STAGING_BYTES` default 4 MiB, `KUDA_RS_STAGING_MAX` default
//! 64 KiB per upload): pinned memory in two halves.  Leaving a half records
//! an event, entering a half waits for the event recorded when it was last
//! left, so a slot is never overwritten while a copy may still read it;
//! after a blocking read or a synchronise both halves are free again.
//!
//! Errors that surface late.  In graph mode a recorded operation returns
//! success at its call; when the recorded sequence is submitted, every
//! operation is issued, also after one the driver rejects (a
//! launch-configuration error such as too many threads per block is not
//! sticky, so the stream goes on with the later work, as with the C shim).
//! The first error of a submission is kept and reported by the next
//! synchronising call: a device-to-host read, stream or context
//! synchronise, memory free, module unload or context destroy.  That is
//! where the driver reports asynchronous errors too.  A synchronising call
//! that has an error of its own returns it, and the kept errors wait for
//! the next synchronising call (oldest first, up to 16 kept).  Calls that do
//! not synchronise always return their own result, so an expected result
//! (NOT_FOUND from kuModuleGetFunction) or the success of a call that
//! wrote an output (kuMemAlloc, kuModuleLoad, ...) is never displaced.  So
//! a recorded operation's own configuration error is reported late, at the
//! next synchronising call, and exactly once.  Errors that no call can
//! report any more (more than 16 kept, or still kept when the context is
//! destroyed) are counted in the statistics (`errors_dropped`).  If a graph
//! update or a graph launch is refused, the sequence is issued directly,
//! so no recorded operation is lost.  Kernel faults are reported at
//! synchronisation points by the driver in both modes.
//!
//! Statistics (`KUDA_RS_STATS=1` to stderr, or a file name): driver calls
//! by entry point with host time inside each, launches and copies recorded,
//! graphs instantiated, replays, nodes updated, submissions per
//! synchronisation point, staging ring activity, deferred errors.
//!
//! Limits (as in the C shim): one context at a time; calls must not be
//! concurrent (they are serialised by one lock, which makes taking turns
//! from different threads safe).  Nothing here has run on a real GPU:
//! the struct layouts in sys.rs and every number about the card are
//! "待 RTX 5090 實測".

#![deny(unsafe_op_in_unsafe_fn)]

mod api;
mod config;
pub mod cubin;
mod engine;
mod stats;
mod sys;

