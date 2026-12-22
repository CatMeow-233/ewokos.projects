//! CUDA Driver API declarations and the run-time loader of libcuda.
//!
//! Nothing here links against libcuda: the library is opened with dlopen
//! (`libcuda.so.1`, or the file named by `KUDA_RS_LIBCUDA`) and every entry
//! point is looked up with dlsym.  The symbol names are the versioned ones
//! the CUDA 12 header maps the plain names to (`cuMemAlloc` -> `cuMemAlloc_v2`
//! and so on): the unversioned symbols in libcuda are older ABIs.
//!
//! Struct layouts, constants, signatures and symbol names below agree with
//! NVIDIA's real `cuda.h` of CUDA 13.5 (`CUDA_VERSION` 13050): tests/c/check_cuda_h.c
//! compiles only if they do, and the test `layout` in this file pins the same
//! numbers on the Rust side.  build_linux_5090.sh repeats the check against
//! the header of the toolkit it finds.  How a real driver behaves behind
//! these declarations is still "待 RTX 5090 實測".

use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};

pub type CUresult = c_int;
pub type CUdevice = c_int;
pub type CUdeviceptr = u64;
/// Opaque driver handle (context, module, function, stream, event, graph, ...).
pub type Handle = *mut c_void;

pub const CUDA_SUCCESS: CUresult = 0;
pub const CUDA_ERROR_INVALID_VALUE: CUresult = 1;
pub const CUDA_ERROR_NOT_INITIALIZED: CUresult = 3;
pub const CUDA_ERROR_NO_DEVICE: CUresult = 100;
pub const CUDA_ERROR_INVALID_CONTEXT: CUresult = 201;
pub const CUDA_ERROR_INVALID_HANDLE: CUresult = 400;
pub const CUDA_ERROR_LAUNCH_FAILED: CUresult = 719;
pub const CUDA_ERROR_NOT_SUPPORTED: CUresult = 801;
pub const CUDA_ERROR_UNKNOWN: CUresult = 999;

pub const CU_MEMORYTYPE_HOST: c_uint = 1;
pub const CU_MEMORYTYPE_DEVICE: c_uint = 2;

/// CUDA_KERNEL_NODE_PARAMS_v2 (CUDA 12.0).  The v1 layout is the prefix
/// without `kern` and `ctx`, so one value serves both entry points.
#[repr(C)]
pub struct KernelNodeParams {
    pub func: Handle,
    pub grid: [c_uint; 3],
    pub block: [c_uint; 3],
    pub shared_mem_bytes: c_uint,
    pub kernel_params: *mut *mut c_void,
    pub extra: *mut *mut c_void,
    pub kern: Handle,
    pub ctx: Handle,
}

/// CUDA_MEMCPY3D.
#[repr(C)]
pub struct Memcpy3d {
    pub src_x_in_bytes: usize,
    pub src_y: usize,
    pub src_z: usize,
    pub src_lod: usize,
    pub src_memory_type: c_uint,
    pub src_host: *const c_void,
    pub src_device: CUdeviceptr,
    pub src_array: Handle,
    pub reserved0: *mut c_void,
    pub src_pitch: usize,
    pub src_height: usize,
    pub dst_x_in_bytes: usize,
    pub dst_y: usize,
    pub dst_z: usize,
    pub dst_lod: usize,
    pub dst_memory_type: c_uint,
    pub dst_host: *mut c_void,
    pub dst_device: CUdeviceptr,
    pub dst_array: Handle,
    pub reserved1: *mut c_void,
    pub dst_pitch: usize,
    pub dst_height: usize,
    pub width_in_bytes: usize,
    pub height: usize,
    pub depth: usize,
}

impl Memcpy3d {
    /// A one-dimensional copy of `n` bytes.
    pub fn linear(n: usize) -> Memcpy3d {
        Memcpy3d {
            src_x_in_bytes: 0,
            src_y: 0,
            src_z: 0,
            src_lod: 0,
            src_memory_type: CU_MEMORYTYPE_DEVICE,
            src_host: std::ptr::null(),
            src_device: 0,
            src_array: std::ptr::null_mut(),
            reserved0: std::ptr::null_mut(),
            src_pitch: 0,
            src_height: 0,
            dst_x_in_bytes: 0,
            dst_y: 0,
            dst_z: 0,
            dst_lod: 0,
            dst_memory_type: CU_MEMORYTYPE_DEVICE,
            dst_host: std::ptr::null_mut(),
            dst_device: 0,
            dst_array: std::ptr::null_mut(),
            reserved1: std::ptr::null_mut(),
            dst_pitch: 0,
            dst_height: 0,
            width_in_bytes: n,
            height: 1,
            depth: 1,
        }
    }
}

/// CUDA_MEMSET_NODE_PARAMS.
#[repr(C)]
pub struct MemsetNodeParams {
    pub dst: CUdeviceptr,
    pub pitch: usize,
    pub value: c_uint,
    pub element_size: c_uint,
    pub width: usize,
    pub height: usize,
}

type P = *mut c_void;

/// Entry points.  Required ones are plain function pointers; the optional
/// ones (absent from older drivers, or not needed by direct mode) are
/// `Option`s.
#[allow(non_snake_case)]
pub struct Driver {
    pub cuInit: unsafe extern "C" fn(c_uint) -> CUresult,
    pub cuDeviceGetCount: unsafe extern "C" fn(*mut c_int) -> CUresult,
    pub cuDeviceGet: unsafe extern "C" fn(*mut CUdevice, c_int) -> CUresult,
    pub cuDeviceGetName: unsafe extern "C" fn(*mut c_char, c_int, CUdevice) -> CUresult,
    pub cuDeviceGetAttribute: unsafe extern "C" fn(*mut c_int, c_int, CUdevice) -> CUresult,
    pub cuDevicePrimaryCtxSetFlags: unsafe extern "C" fn(CUdevice, c_uint) -> CUresult,
    pub cuDevicePrimaryCtxRetain: unsafe extern "C" fn(*mut Handle, CUdevice) -> CUresult,
    pub cuDevicePrimaryCtxRelease: unsafe extern "C" fn(CUdevice) -> CUresult,
    pub cuCtxSetCurrent: unsafe extern "C" fn(Handle) -> CUresult,
    pub cuCtxSynchronize: unsafe extern "C" fn() -> CUresult,
    pub cuModuleLoad: unsafe extern "C" fn(*mut Handle, *const c_char) -> CUresult,
    pub cuModuleUnload: unsafe extern "C" fn(Handle) -> CUresult,
    pub cuModuleGetFunction: unsafe extern "C" fn(*mut Handle, Handle, *const c_char) -> CUresult,
    pub cuFuncGetAttribute: unsafe extern "C" fn(*mut c_int, c_int, Handle) -> CUresult,
    pub cuOccupancyMaxActiveBlocksPerMultiprocessor:
        unsafe extern "C" fn(*mut c_int, Handle, c_int, usize) -> CUresult,
    pub cuMemAlloc: unsafe extern "C" fn(*mut CUdeviceptr, usize) -> CUresult,
    pub cuMemFree: unsafe extern "C" fn(CUdeviceptr) -> CUresult,
    pub cuMemsetD32: unsafe extern "C" fn(CUdeviceptr, c_uint, usize) -> CUresult,
    pub cuMemcpyHtoD: unsafe extern "C" fn(CUdeviceptr, *const c_void, usize) -> CUresult,
    pub cuMemcpyDtoH: unsafe extern "C" fn(*mut c_void, CUdeviceptr, usize) -> CUresult,
    pub cuMemcpyDtoD: unsafe extern "C" fn(CUdeviceptr, CUdeviceptr, usize) -> CUresult,
    pub cuLaunchKernel: unsafe extern "C" fn(
        Handle,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        Handle,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> CUresult,
    pub cuGetErrorString: unsafe extern "C" fn(CUresult, *mut *const c_char) -> CUresult,

    // ---- optional ----
    pub cuFuncGetParamInfo:
        Option<unsafe extern "C" fn(Handle, usize, *mut usize, *mut usize) -> CUresult>,
    pub cuMemHostAlloc: Option<unsafe extern "C" fn(*mut P, usize, c_uint) -> CUresult>,
    pub cuMemFreeHost: Option<unsafe extern "C" fn(P) -> CUresult>,
    pub cuMemcpyHtoDAsync:
        Option<unsafe extern "C" fn(CUdeviceptr, *const c_void, usize, Handle) -> CUresult>,
    pub cuEventCreate: Option<unsafe extern "C" fn(*mut Handle, c_uint) -> CUresult>,
    pub cuEventRecord: Option<unsafe extern "C" fn(Handle, Handle) -> CUresult>,
    pub cuEventSynchronize: Option<unsafe extern "C" fn(Handle) -> CUresult>,
    pub cuEventDestroy: Option<unsafe extern "C" fn(Handle) -> CUresult>,
    pub graph: Option<GraphApi>,
}

/// The graph entry points; all present or graph mode is unavailable.
#[allow(non_snake_case)]
pub struct GraphApi {
    pub cuGraphCreate: unsafe extern "C" fn(*mut Handle, c_uint) -> CUresult,
    pub cuGraphDestroy: unsafe extern "C" fn(Handle) -> CUresult,
    pub cuGraphAddKernelNode:
        unsafe extern "C" fn(*mut Handle, Handle, *const Handle, usize, *const KernelNodeParams) -> CUresult,
    pub cuGraphAddMemcpyNode:
        unsafe extern "C" fn(*mut Handle, Handle, *const Handle, usize, *const Memcpy3d, Handle) -> CUresult,
    pub cuGraphAddMemsetNode: unsafe extern "C" fn(
        *mut Handle,
        Handle,
        *const Handle,
        usize,
        *const MemsetNodeParams,
        Handle,
    ) -> CUresult,
    pub cuGraphInstantiateWithFlags: unsafe extern "C" fn(*mut Handle, Handle, u64) -> CUresult,
    pub cuGraphExecKernelNodeSetParams:
        unsafe extern "C" fn(Handle, Handle, *const KernelNodeParams) -> CUresult,
    pub cuGraphExecMemcpyNodeSetParams:
        unsafe extern "C" fn(Handle, Handle, *const Memcpy3d, Handle) -> CUresult,
    pub cuGraphExecMemsetNodeSetParams:
        unsafe extern "C" fn(Handle, Handle, *const MemsetNodeParams, Handle) -> CUresult,
    pub cuGraphLaunch: unsafe extern "C" fn(Handle, Handle) -> CUresult,
    pub cuGraphExecDestroy: unsafe extern "C" fn(Handle) -> CUresult,
    /// true when the `_v2` kernel-node entry points were found (CUDA 12.0+);
    /// false when the v1 names are used (then `kern`/`ctx` are not read).
    pub kernel_node_v2: bool,
}

const RTLD_NOW: c_int = 2;
const RTLD_LOCAL: c_int = 0;

extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
}

fn last_dlerror() -> String {
    // SAFETY: dlerror returns NULL or a NUL-terminated string owned by libdl
    // that stays valid until the next dl* call on this thread.
    unsafe {
        let e = dlerror();
        if e.is_null() {
            String::new()
        } else {
            CStr::from_ptr(e).to_string_lossy().into_owned()
        }
    }
}

struct Lib(*mut c_void);

impl Lib {
    fn sym(&self, name: &str) -> *mut c_void {
        let c = match CString::new(name) {
            Ok(c) => c,
            Err(_) => return std::ptr::null_mut(),
        };
        // SAFETY: self.0 is a handle returned by dlopen and never closed;
        // c is a valid NUL-terminated string.
        unsafe { dlsym(self.0, c.as_ptr()) }
    }

    /// First of `names` that resolves, or NULL.
    fn any(&self, names: &[&str]) -> *mut c_void {
        for n in names {
            let p = self.sym(n);
            if !p.is_null() {
                return p;
            }
        }
        std::ptr::null_mut()
    }
}

/// Turns a resolved symbol into a typed function pointer.
macro_rules! cast_fn {
    ($p:expr, $t:ty) => {{
        let p: *mut c_void = $p;
        // SAFETY: p is non-NULL (checked by the caller) and names a C
        // function whose signature is the documented one spelled in $t.
        unsafe { std::mem::transmute::<*mut c_void, $t>(p) }
    }};
}

/// Opens libcuda and resolves the entry points.  The error string is a
/// complete zh-TW message for the user.
pub fn load() -> Result<Driver, String> {
    let path = std::env::var("KUDA_RS_LIBCUDA").unwrap_or_else(|_| "libcuda.so.1".to_string());
    let cpath = CString::new(path.clone())
        .map_err(|_| format!("kuda-cuda：KUDA_RS_LIBCUDA 含有 NUL 字元：{path:?}"))?;
    // SAFETY: cpath is a valid NUL-terminated string; the handle is kept
    // for the life of the process (never dlclose'd).
    let h = unsafe { dlopen(cpath.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
    if h.is_null() {
        return Err(format!(
            "kuda-cuda：無法載入 NVIDIA 驅動程式庫 {path}（{}）。\n\
             請確認已安裝 NVIDIA 官方驅動（它附帶 libcuda.so.1），或用環境變數 KUDA_RS_LIBCUDA 指定檔案位置。",
            last_dlerror()
        ));
    }
    let lib = Lib(h);
    let mut missing: Vec<&str> = Vec::new();
    macro_rules! req {
        ($t:ty, $($n:expr),+) => {{
            let names: &[&str] = &[$($n),+];
            let p = lib.any(names);
            if p.is_null() {
                missing.push(names[0]);
                None
            } else {
                Some(cast_fn!(p, $t))
            }
        }};
    }
    macro_rules! opt {
        ($t:ty, $($n:expr),+) => {{
            let p = lib.any(&[$($n),+]);
            if p.is_null() { None } else { Some(cast_fn!(p, $t)) }
        }};
    }

    let cu_init = req!(unsafe extern "C" fn(c_uint) -> CUresult, "cuInit");
    let dev_count = req!(unsafe extern "C" fn(*mut c_int) -> CUresult, "cuDeviceGetCount");
    let dev_get = req!(unsafe extern "C" fn(*mut CUdevice, c_int) -> CUresult, "cuDeviceGet");
    let dev_name =
        req!(unsafe extern "C" fn(*mut c_char, c_int, CUdevice) -> CUresult, "cuDeviceGetName");
    let dev_attr =
        req!(unsafe extern "C" fn(*mut c_int, c_int, CUdevice) -> CUresult, "cuDeviceGetAttribute");
    let pctx_flags = req!(
        unsafe extern "C" fn(CUdevice, c_uint) -> CUresult,
        "cuDevicePrimaryCtxSetFlags_v2",
        "cuDevicePrimaryCtxSetFlags"
    );
    let pctx_retain =
        req!(unsafe extern "C" fn(*mut Handle, CUdevice) -> CUresult, "cuDevicePrimaryCtxRetain");
    let pctx_release = req!(
        unsafe extern "C" fn(CUdevice) -> CUresult,
        "cuDevicePrimaryCtxRelease_v2",
        "cuDevicePrimaryCtxRelease"
    );
    let ctx_set = req!(unsafe extern "C" fn(Handle) -> CUresult, "cuCtxSetCurrent");
    let ctx_sync = req!(unsafe extern "C" fn() -> CUresult, "cuCtxSynchronize");
    let mod_load =
        req!(unsafe extern "C" fn(*mut Handle, *const c_char) -> CUresult, "cuModuleLoad");
    let mod_unload = req!(unsafe extern "C" fn(Handle) -> CUresult, "cuModuleUnload");
    let mod_func = req!(
        unsafe extern "C" fn(*mut Handle, Handle, *const c_char) -> CUresult,
        "cuModuleGetFunction"
    );
    let func_attr =
        req!(unsafe extern "C" fn(*mut c_int, c_int, Handle) -> CUresult, "cuFuncGetAttribute");
    let occ = req!(
        unsafe extern "C" fn(*mut c_int, Handle, c_int, usize) -> CUresult,
        "cuOccupancyMaxActiveBlocksPerMultiprocessor"
    );
    let mem_alloc =
        req!(unsafe extern "C" fn(*mut CUdeviceptr, usize) -> CUresult, "cuMemAlloc_v2");
    let mem_free = req!(unsafe extern "C" fn(CUdeviceptr) -> CUresult, "cuMemFree_v2");
    let memset32 =
        req!(unsafe extern "C" fn(CUdeviceptr, c_uint, usize) -> CUresult, "cuMemsetD32_v2");
    let h2d = req!(
        unsafe extern "C" fn(CUdeviceptr, *const c_void, usize) -> CUresult,
        "cuMemcpyHtoD_v2"
    );
    let d2h =
        req!(unsafe extern "C" fn(*mut c_void, CUdeviceptr, usize) -> CUresult, "cuMemcpyDtoH_v2");
    let d2d =
        req!(unsafe extern "C" fn(CUdeviceptr, CUdeviceptr, usize) -> CUresult, "cuMemcpyDtoD_v2");
    let launch = req!(
        unsafe extern "C" fn(
            Handle,
            c_uint,
            c_uint,
            c_uint,
            c_uint,
            c_uint,
            c_uint,
            c_uint,
            Handle,
            *mut *mut c_void,
            *mut *mut c_void,
        ) -> CUresult,
        "cuLaunchKernel"
    );
    let err_str =
        req!(unsafe extern "C" fn(CUresult, *mut *const c_char) -> CUresult, "cuGetErrorString");

    if !missing.is_empty() {
        return Err(format!(
            "kuda-cuda：{path} 缺少必要的進入點：{}。驅動版本可能太舊。",
            missing.join("、")
        ));
    }

    let graph = load_graph(&lib);
    // All `req!` values are Some here (missing is empty).
    fn un<T>(o: Option<T>) -> Result<T, String> {
        o.ok_or_else(|| "kuda-cuda：內部錯誤（進入點）".to_string())
    }
    Ok(Driver {
        cuInit: un(cu_init)?,
        cuDeviceGetCount: un(dev_count)?,
        cuDeviceGet: un(dev_get)?,
        cuDeviceGetName: un(dev_name)?,
        cuDeviceGetAttribute: un(dev_attr)?,
        cuDevicePrimaryCtxSetFlags: un(pctx_flags)?,
        cuDevicePrimaryCtxRetain: un(pctx_retain)?,
        cuDevicePrimaryCtxRelease: un(pctx_release)?,
        cuCtxSetCurrent: un(ctx_set)?,
        cuCtxSynchronize: un(ctx_sync)?,
        cuModuleLoad: un(mod_load)?,
        cuModuleUnload: un(mod_unload)?,
        cuModuleGetFunction: un(mod_func)?,
        cuFuncGetAttribute: un(func_attr)?,
        cuOccupancyMaxActiveBlocksPerMultiprocessor: un(occ)?,
        cuMemAlloc: un(mem_alloc)?,
        cuMemFree: un(mem_free)?,
        cuMemsetD32: un(memset32)?,
        cuMemcpyHtoD: un(h2d)?,
        cuMemcpyDtoH: un(d2h)?,
        cuMemcpyDtoD: un(d2d)?,
        cuLaunchKernel: un(launch)?,
        cuGetErrorString: un(err_str)?,
        cuFuncGetParamInfo: opt!(
            unsafe extern "C" fn(Handle, usize, *mut usize, *mut usize) -> CUresult,
            "cuFuncGetParamInfo"
        ),
        cuMemHostAlloc: opt!(unsafe extern "C" fn(*mut P, usize, c_uint) -> CUresult, "cuMemHostAlloc"),
        cuMemFreeHost: opt!(unsafe extern "C" fn(P) -> CUresult, "cuMemFreeHost"),
        cuMemcpyHtoDAsync: opt!(
            unsafe extern "C" fn(CUdeviceptr, *const c_void, usize, Handle) -> CUresult,
            "cuMemcpyHtoDAsync_v2"
        ),
        cuEventCreate: opt!(unsafe extern "C" fn(*mut Handle, c_uint) -> CUresult, "cuEventCreate"),
        cuEventRecord: opt!(unsafe extern "C" fn(Handle, Handle) -> CUresult, "cuEventRecord"),
        cuEventSynchronize: opt!(unsafe extern "C" fn(Handle) -> CUresult, "cuEventSynchronize"),
        cuEventDestroy: opt!(unsafe extern "C" fn(Handle) -> CUresult, "cuEventDestroy_v2"),
        graph,
    })
}

fn load_graph(lib: &Lib) -> Option<GraphApi> {
    macro_rules! g {
        ($t:ty, $($n:expr),+) => {{
            let p = lib.any(&[$($n),+]);
            if p.is_null() { return None; }
            cast_fn!(p, $t)
        }};
    }
    let v2 = !lib.sym("cuGraphAddKernelNode_v2").is_null()
        && !lib.sym("cuGraphExecKernelNodeSetParams_v2").is_null();
    let (add_k, set_k) = if v2 {
        ("cuGraphAddKernelNode_v2", "cuGraphExecKernelNodeSetParams_v2")
    } else {
        ("cuGraphAddKernelNode", "cuGraphExecKernelNodeSetParams")
    };
    Some(GraphApi {
        cuGraphCreate: g!(unsafe extern "C" fn(*mut Handle, c_uint) -> CUresult, "cuGraphCreate"),
        cuGraphDestroy: g!(unsafe extern "C" fn(Handle) -> CUresult, "cuGraphDestroy"),
        cuGraphAddKernelNode: g!(
            unsafe extern "C" fn(*mut Handle, Handle, *const Handle, usize, *const KernelNodeParams) -> CUresult,
            add_k
        ),
        cuGraphAddMemcpyNode: g!(
            unsafe extern "C" fn(*mut Handle, Handle, *const Handle, usize, *const Memcpy3d, Handle) -> CUresult,
            "cuGraphAddMemcpyNode"
        ),
        cuGraphAddMemsetNode: g!(
            unsafe extern "C" fn(
                *mut Handle,
                Handle,
                *const Handle,
                usize,
                *const MemsetNodeParams,
                Handle,
            ) -> CUresult,
            "cuGraphAddMemsetNode"
        ),
        cuGraphInstantiateWithFlags: g!(
            unsafe extern "C" fn(*mut Handle, Handle, u64) -> CUresult,
            "cuGraphInstantiateWithFlags"
        ),
        cuGraphExecKernelNodeSetParams: g!(
            unsafe extern "C" fn(Handle, Handle, *const KernelNodeParams) -> CUresult,
            set_k
        ),
        cuGraphExecMemcpyNodeSetParams: g!(
            unsafe extern "C" fn(Handle, Handle, *const Memcpy3d, Handle) -> CUresult,
            "cuGraphExecMemcpyNodeSetParams"
        ),
        cuGraphExecMemsetNodeSetParams: g!(
            unsafe extern "C" fn(Handle, Handle, *const MemsetNodeParams, Handle) -> CUresult,
            "cuGraphExecMemsetNodeSetParams"
        ),
        cuGraphLaunch: g!(unsafe extern "C" fn(Handle, Handle) -> CUresult, "cuGraphLaunch"),
        cuGraphExecDestroy: g!(unsafe extern "C" fn(Handle) -> CUresult, "cuGraphExecDestroy"),
        kernel_node_v2: v2,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::size_of;

    /// The numbers of tests/c/check_cuda_h.c, which holds them against a real
    /// cuda.h.  Change both files together.
    #[test]
    fn layout() {
        // offset_of! needs Rust 1.77; this form works on the crate's MSRV.
        macro_rules! off {
            ($p:expr, $f:ident) => {
                // SAFETY: addr_of! only computes the address of a field
                // inside the live MaybeUninit; nothing is read.
                (unsafe { std::ptr::addr_of!((*$p).$f) } as usize) - ($p as usize)
            };
        }
        // KernelNodeParams
        let v = std::mem::MaybeUninit::<KernelNodeParams>::uninit();
        let p = v.as_ptr();
        assert_eq!(off!(p, func), 0);
        assert_eq!(off!(p, grid), 8);
        assert_eq!(off!(p, block), 20);
        assert_eq!(off!(p, shared_mem_bytes), 32);
        assert_eq!(off!(p, kernel_params), 40);
        assert_eq!(off!(p, extra), 48);
        assert_eq!(off!(p, kern), 56);
        assert_eq!(off!(p, ctx), 64);
        assert_eq!(size_of::<KernelNodeParams>(), 72);
        // Memcpy3d
        let v = std::mem::MaybeUninit::<Memcpy3d>::uninit();
        let p = v.as_ptr();
        assert_eq!(off!(p, src_x_in_bytes), 0);
        assert_eq!(off!(p, src_y), 8);
        assert_eq!(off!(p, src_z), 16);
        assert_eq!(off!(p, src_lod), 24);
        assert_eq!(off!(p, src_memory_type), 32);
        assert_eq!(off!(p, src_host), 40);
        assert_eq!(off!(p, src_device), 48);
        assert_eq!(off!(p, src_array), 56);
        assert_eq!(off!(p, reserved0), 64);
        assert_eq!(off!(p, src_pitch), 72);
        assert_eq!(off!(p, src_height), 80);
        assert_eq!(off!(p, dst_x_in_bytes), 88);
        assert_eq!(off!(p, dst_y), 96);
        assert_eq!(off!(p, dst_z), 104);
        assert_eq!(off!(p, dst_lod), 112);
        assert_eq!(off!(p, dst_memory_type), 120);
        assert_eq!(off!(p, dst_host), 128);
        assert_eq!(off!(p, dst_device), 136);
        assert_eq!(off!(p, dst_array), 144);
        assert_eq!(off!(p, reserved1), 152);
        assert_eq!(off!(p, dst_pitch), 160);
        assert_eq!(off!(p, dst_height), 168);
        assert_eq!(off!(p, width_in_bytes), 176);
        assert_eq!(off!(p, height), 184);
        assert_eq!(off!(p, depth), 192);
        assert_eq!(size_of::<Memcpy3d>(), 200);
        // MemsetNodeParams
        let v = std::mem::MaybeUninit::<MemsetNodeParams>::uninit();
        let p = v.as_ptr();
        assert_eq!(off!(p, dst), 0);
        assert_eq!(off!(p, pitch), 8);
        assert_eq!(off!(p, value), 16);
        assert_eq!(off!(p, element_size), 20);
        assert_eq!(off!(p, width), 24);
        assert_eq!(off!(p, height), 32);
        assert_eq!(size_of::<MemsetNodeParams>(), 40);
        assert_eq!(size_of::<CUresult>(), 4);
        assert_eq!(size_of::<CUdeviceptr>(), 8);
        assert_eq!(size_of::<Handle>(), 8);
    }
}
