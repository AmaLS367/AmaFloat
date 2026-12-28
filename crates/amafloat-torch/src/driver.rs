//! The kernels of `kernels/flat.cu` on the GPU PyTorch uses: PTX through the CUDA driver, or on
//! AMD GPUs HIP, compiled by HIPRTC for the GPU at hand (both come with PyTorch for ROCm).

use std::collections::HashMap;
use std::ffi::{CStr, CString, c_char, c_int, c_uint, c_void};
use std::path::Path;
use std::ptr::null_mut;
use std::sync::{Mutex, OnceLock};

use anyhow::{Context, Result, anyhow, bail, ensure};
use cudarc::driver::sys;
use libloading::Library;

use crate::check;

const PTX: &str = concat!(include_str!(concat!(env!("OUT_DIR"), "/flat.ptx")), "\0");
const SOURCE: &str = concat!(include_str!("../kernels/flat.cu"), "\0");

type Ptr = *mut c_void;

/// The part of the HIP runtime and of HIPRTC used here. Handles are opaque pointers.
struct Hip {
    archs: Vec<String>,
    get_device: unsafe extern "C" fn(*mut c_int) -> c_int,
    error_string: unsafe extern "C" fn(c_int) -> *const c_char,
    module_load_data: unsafe extern "C" fn(*mut Ptr, *const c_void) -> c_int,
    module_get_function: unsafe extern "C" fn(*mut Ptr, Ptr, *const c_char) -> c_int,
    #[allow(clippy::type_complexity)]
    launch_kernel: unsafe extern "C" fn(Ptr, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, Ptr, *mut Ptr, *mut Ptr) -> c_int,
    host_register: unsafe extern "C" fn(Ptr, usize, c_uint) -> c_int,
    host_unregister: unsafe extern "C" fn(Ptr) -> c_int,
    rtc_create: unsafe extern "C" fn(*mut Ptr, *const c_char, *const c_char, c_int, *const *const c_char, *const *const c_char) -> c_int,
    rtc_compile: unsafe extern "C" fn(Ptr, c_int, *const *const c_char) -> c_int,
    rtc_log_size: unsafe extern "C" fn(Ptr, *mut usize) -> c_int,
    rtc_log: unsafe extern "C" fn(Ptr, *mut c_char) -> c_int,
    rtc_code_size: unsafe extern "C" fn(Ptr, *mut usize) -> c_int,
    rtc_code: unsafe extern "C" fn(Ptr, *mut c_char) -> c_int,
    rtc_destroy: unsafe extern "C" fn(*mut Ptr) -> c_int,
}

static HIP: OnceLock<Hip> = OnceLock::new();

/// Use HIP from now on: the runtime at `hip` (the one PyTorch has loaded) and HIPRTC at `rtc`.
/// `archs`: architecture of every device, e.g. `gfx1100` (empty = let HIPRTC find out).
pub fn hip_init(hip: &Path, rtc: &Path, archs: Vec<String>) -> Result<()> {
    if HIP.get().is_some() {
        return Ok(());
    }
    let open = |p: &Path| -> Result<&'static Library> {
        // Never unloaded: PyTorch uses them until the process ends.
        Ok(Box::leak(Box::new(unsafe { Library::new(p) }.with_context(|| format!("cannot load {}", p.display()))?)))
    };
    let (h, r) = (open(hip)?, open(rtc)?);
    macro_rules! sym {
        ($lib:ident, $name:literal) => {
            *unsafe { $lib.get(concat!($name, "\0").as_bytes()) }.with_context(|| format!("no {} in the HIP libraries", $name))?
        };
    }
    let api = Hip {
        archs,
        get_device: sym!(h, "hipGetDevice"),
        error_string: sym!(h, "hipGetErrorString"),
        module_load_data: sym!(h, "hipModuleLoadData"),
        module_get_function: sym!(h, "hipModuleGetFunction"),
        launch_kernel: sym!(h, "hipModuleLaunchKernel"),
        host_register: sym!(h, "hipHostRegister"),
        host_unregister: sym!(h, "hipHostUnregister"),
        rtc_create: sym!(r, "hiprtcCreateProgram"),
        rtc_compile: sym!(r, "hiprtcCompileProgram"),
        rtc_log_size: sym!(r, "hiprtcGetProgramLogSize"),
        rtc_log: sym!(r, "hiprtcGetProgramLog"),
        rtc_code_size: sym!(r, "hiprtcGetCodeSize"),
        rtc_code: sym!(r, "hiprtcGetCode"),
        rtc_destroy: sym!(r, "hiprtcDestroyProgram"),
    };
    let _ = HIP.set(api);
    Ok(())
}

fn hip() -> Result<&'static Hip> {
    HIP.get().context("HIP is not initialized")
}

pub fn hip_host_register(ptr: usize, len: usize) -> Result<()> {
    let h = hip()?;
    h.check(unsafe { (h.host_register)(ptr as Ptr, len, 0) }, "hipHostRegister")
}

pub fn hip_host_unregister(ptr: usize) -> Result<()> {
    let h = hip()?;
    h.check(unsafe { (h.host_unregister)(ptr as Ptr) }, "hipHostUnregister")
}

impl Hip {
    fn check(&self, r: c_int, what: &str) -> Result<()> {
        if r != 0 {
            let s = unsafe { (self.error_string)(r) };
            let s = if s.is_null() { "unknown error".into() } else { unsafe { CStr::from_ptr(s) }.to_string_lossy() };
            bail!("{what}: {s} ({r})");
        }
        Ok(())
    }

    /// `flat.cu` as a code object for `arch`.
    fn compile(&self, arch: &str) -> Result<Vec<u8>> {
        let mut options = vec![CString::new("-O3")?, CString::new("-std=c++17")?];
        if !arch.is_empty() {
            options.push(CString::new(format!("--offload-arch={arch}"))?);
        }
        let options: Vec<_> = options.iter().map(|o| o.as_ptr()).collect();
        let rtc = |r: c_int, what: &str| if r == 0 { Ok(()) } else { Err(anyhow!("{what}: HIPRTC error {r}")) };
        unsafe {
            let mut p = null_mut();
            rtc((self.rtc_create)(&mut p, SOURCE.as_ptr().cast(), c"flat.cu".as_ptr(), 0, null_mut(), null_mut()), "hiprtcCreateProgram")?;
            let compiled = (self.rtc_compile)(p, options.len() as c_int, options.as_ptr());
            if compiled != 0 {
                let mut n = 0;
                (self.rtc_log_size)(p, &mut n);
                let mut log = vec![0u8; n + 1];
                (self.rtc_log)(p, log.as_mut_ptr().cast());
                (self.rtc_destroy)(&mut p);
                let log = String::from_utf8_lossy(&log);
                bail!("the decoder does not compile for {arch:?} (HIPRTC error {compiled}):\n{}", log.trim_end_matches(['\0', '\n']));
            }
            let mut n = 0;
            let mut code = Vec::new();
            let got = rtc((self.rtc_code_size)(p, &mut n), "hiprtcGetCodeSize").and_then(|()| {
                code.resize(n, 0u8);
                rtc((self.rtc_code)(p, code.as_mut_ptr().cast()), "hiprtcGetCode")
            });
            (self.rtc_destroy)(&mut p);
            got.map(|()| code)
        }
    }
}

/// A kernel of the current context (CUDA) or device (HIP).
#[derive(Clone, Copy)]
pub enum Kernel {
    Cuda(sys::CUfunction),
    Hip(Ptr),
}

/// Loaded modules, per CUDA context or HIP device.
static MODULES: Mutex<Option<HashMap<usize, usize>>> = Mutex::new(None);

pub fn kernel(name: &str) -> Result<Kernel> {
    let cname = CString::new(name)?;
    let mut modules = MODULES.lock().unwrap();
    let modules = modules.get_or_insert_with(HashMap::new);
    if let Some(h) = HIP.get() {
        let mut device = 0;
        h.check(unsafe { (h.get_device)(&mut device) }, "hipGetDevice")?;
        let module = match modules.get(&(device as usize)) {
            Some(&m) => m as Ptr,
            None => {
                let code = h.compile(h.archs.get(device as usize).map_or("", String::as_str))?;
                let mut m = null_mut();
                h.check(unsafe { (h.module_load_data)(&mut m, code.as_ptr().cast()) }, "hipModuleLoadData")?;
                modules.insert(device as usize, m as usize);
                m
            }
        };
        let mut f = null_mut();
        h.check(unsafe { (h.module_get_function)(&mut f, module, cname.as_ptr()) }, "hipModuleGetFunction")?;
        return Ok(Kernel::Hip(f));
    }
    unsafe {
        let mut ctx: sys::CUcontext = null_mut();
        check(sys::cuCtxGetCurrent(&mut ctx), "cuCtxGetCurrent")?;
        ensure!(!ctx.is_null(), "no current CUDA context (initialize CUDA in PyTorch first)");
        let module = match modules.get(&(ctx as usize)) {
            Some(&m) => m as sys::CUmodule,
            None => {
                let mut m: sys::CUmodule = null_mut();
                check(sys::cuModuleLoadData(&mut m, PTX.as_ptr().cast()), "cuModuleLoadData")?;
                modules.insert(ctx as usize, m as usize);
                m
            }
        };
        let mut f: sys::CUfunction = null_mut();
        check(sys::cuModuleGetFunction(&mut f, module, cname.as_ptr()), "cuModuleGetFunction")?;
        Ok(Kernel::Cuda(f))
    }
}

impl Kernel {
    /// Launch `blocks` blocks of `threads` threads on `stream`. Asynchronous.
    ///
    /// # Safety
    /// `params` must point to the kernel's arguments, valid on the device until it has run.
    pub unsafe fn launch(self, blocks: u32, threads: u32, stream: u64, params: &mut [Ptr]) -> Result<()> {
        let p = params.as_mut_ptr();
        match self {
            Kernel::Cuda(f) => {
                check(unsafe { sys::cuLaunchKernel(f, blocks, 1, 1, threads, 1, 1, 0, stream as sys::CUstream, p, null_mut()) }, "cuLaunchKernel")
            }
            Kernel::Hip(f) => {
                let h = hip()?;
                h.check(unsafe { (h.launch_kernel)(f, blocks, 1, 1, threads, 1, 1, 0, stream as Ptr, p, null_mut()) }, "hipModuleLaunchKernel")
            }
        }
    }
}
