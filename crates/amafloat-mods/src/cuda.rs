//! The CUDA executor: blocks go up as they are stored, are edited in f32 and come back rounded.

use std::collections::HashMap;
use std::ffi::{CStr, c_void};
use std::sync::Arc;

use anyhow::{Result, ensure};
use cudarc::driver::sys;

use crate::dtype;
use crate::exec::{Block, Part, blocks, finite, part, spans};
use crate::ops::{Axis, Norm, Op, TensorEdit};

const PTX: &str = concat!(include_str!(concat!(env!("OUT_DIR"), "/edit.ptx")), "\0");
const THREADS: u32 = 256;
/// VRAM left to others.
const RESERVE: usize = 256 << 20;
/// Values per block at most: more does not make the copies any faster.
const MAX_BLOCK: usize = 64 << 20;

fn check(r: sys::CUresult, what: &str) -> Result<()> {
    ensure!(r == sys::CUresult::CUDA_SUCCESS, "{what}: {r:?}");
    Ok(())
}

struct Buf(u64, usize);

impl Buf {
    fn alloc(bytes: usize) -> Result<Self> {
        let (mut p, n) = (0, bytes.max(4));
        // SAFETY: a plain driver call; the context is current (`Gpu::enter`).
        unsafe { check(sys::cuMemAlloc_v2(&mut p, n), "cuMemAlloc")? };
        Ok(Self(p, n))
    }

    fn upload(&self, at: usize, data: &[u8]) -> Result<()> {
        ensure!(at + data.len() <= self.1, "upload past the buffer");
        // SAFETY: the range was just checked.
        unsafe { check(sys::cuMemcpyHtoD_v2(self.0 + at as u64, data.as_ptr().cast(), data.len()), "cuMemcpyHtoD") }
    }

    fn download(&self, at: usize, out: &mut [u8]) -> Result<()> {
        ensure!(at + out.len() <= self.1, "download past the buffer");
        // SAFETY: as above.
        unsafe { check(sys::cuMemcpyDtoH_v2(out.as_mut_ptr().cast(), self.0 + at as u64, out.len()), "cuMemcpyDtoH") }
    }
}

impl Drop for Buf {
    fn drop(&mut self) {
        // SAFETY: allocated by `alloc`; the context is still current.
        unsafe {
            sys::cuMemFree_v2(self.0);
        }
    }
}

/// `Part` of kernels/edit.cu.
#[repr(C)]
#[derive(Clone, Copy)]
struct GpuPart {
    w: u64,
    stride: i64,
    dims: [i32; 3],
    origin: [i32; 3],
    all: [i32; 2],
}

impl GpuPart {
    fn new(w: u64, p: &Part, all_rows: usize, all_cols: usize) -> Result<Self> {
        let i = |x: usize| Ok::<_, anyhow::Error>(i32::try_from(x)?);
        Ok(Self {
            w: w + 4 * p.at as u64,
            stride: p.stride as i64,
            dims: [i(p.mats)?, i(p.rows)?, i(p.cols)?],
            origin: [i(p.mat0)?, i(p.row0)?, i(p.col0)?],
            all: [i(all_rows)?, i(all_cols)?],
        })
    }

    fn len(&self) -> usize {
        self.dims.iter().map(|&d| d as usize).product()
    }
}

/// Kernel arguments: addresses of values that live until the launch.
macro_rules! args {
    ($($v:expr),* $(,)?) => { &mut [$((&raw const $v).cast_mut().cast::<c_void>()),*] };
}

pub(crate) struct Gpu {
    device: i32,
    context: sys::CUcontext,
    module: sys::CUmodule,
}

// SAFETY: driver handles may be used from any thread; `Executor` keeps the calls apart.
unsafe impl Send for Gpu {}

/// Makes the context current, and the previous one again when dropped.
struct Entered;

impl Drop for Entered {
    fn drop(&mut self) {
        let mut old = std::ptr::null_mut();
        // SAFETY: pops what `enter` pushed.
        unsafe {
            sys::cuCtxPopCurrent_v2(&mut old);
        }
    }
}

impl Gpu {
    /// Device 0 (the first of CUDA_VISIBLE_DEVICES), sharing the process's context.
    pub fn new() -> Result<Self> {
        // A missing driver library is a panic in cudarc, not an error.
        let hook = std::panic::take_hook();
        std::panic::set_hook(Box::new(|_| {}));
        let r = std::panic::catch_unwind(Self::open);
        std::panic::set_hook(hook);
        r.unwrap_or_else(|_| anyhow::bail!("no CUDA driver"))
    }

    fn open() -> Result<Self> {
        let (mut device, mut context, mut module) = (0, std::ptr::null_mut(), std::ptr::null_mut());
        // SAFETY: driver calls with valid out pointers; PTX is NUL-terminated.
        unsafe {
            check(sys::cuInit(0), "cuInit")?;
            check(sys::cuDeviceGet(&mut device, 0), "cuDeviceGet")?;
            check(sys::cuDevicePrimaryCtxRetain(&mut context, device), "cuDevicePrimaryCtxRetain")?;
            let me = Self { device, context, module };
            let _in = me.enter()?;
            check(sys::cuModuleLoadData(&mut module, PTX.as_ptr().cast()), "cuModuleLoadData")?;
            let me = std::mem::ManuallyDrop::new(me);
            Ok(Self { device: me.device, context: me.context, module })
        }
    }

    fn enter(&self) -> Result<Entered> {
        // SAFETY: the context is retained while `self` lives.
        unsafe { check(sys::cuCtxPushCurrent_v2(self.context), "cuCtxPushCurrent")? };
        Ok(Entered)
    }

    pub fn name(&self) -> String {
        let mut b = [0 as std::ffi::c_char; 128];
        // SAFETY: the buffer is as long as the call is told, and stays NUL-terminated.
        unsafe {
            sys::cuDeviceGetName(b.as_mut_ptr(), 127, self.device);
            CStr::from_ptr(b.as_ptr()).to_string_lossy().into_owned()
        }
    }

    fn run(&self, name: &CStr, items: usize, args: &mut [*mut c_void]) -> Result<()> {
        let blocks = u32::try_from(items.div_ceil(THREADS as usize))?;
        // SAFETY: `args` match the kernel's parameters (see the callers).
        unsafe {
            let mut f = std::ptr::null_mut();
            check(sys::cuModuleGetFunction(&mut f, self.module, name.as_ptr()), "cuModuleGetFunction")?;
            let r = sys::cuLaunchKernel(f, blocks, 1, 1, THREADS, 1, 1, 0, std::ptr::null_mut(), args.as_mut_ptr(), std::ptr::null_mut());
            check(r, &name.to_string_lossy())
        }
    }

    /// Edit `data`; the VRAM it took, or `None` (nothing done) if it needs the CPU.
    pub fn apply(&self, edit: &TensorEdit, dt: &str, data: &mut [u8], limit: Option<usize>) -> Result<Option<u64>> {
        let code = match dt {
            "BF16" => 0i32,
            "F16" => 1,
            "F32" => 2,
            _ => return Ok(None),
        };
        let ops = || edit.steps.iter().flat_map(|s| &s.ops);
        if ops().any(|o| matches!(o, Op::Custom(_))) {
            return Ok(None);
        }
        let _in = self.enter()?;
        let (mut free, mut total) = (0, 0);
        // SAFETY: valid out pointers.
        unsafe { check(sys::cuMemGetInfo_v2(&mut free, &mut total), "cuMemGetInfo")? };
        let operands: usize = ops()
            .map(|o| match o {
                Op::LowRank { f, .. } => 4 * (f.left.len() + f.right.len()),
                Op::Project { basis, alpha, .. } => 4 * (basis.len() + alpha.len()),
                Op::Renorm { target: Norm::Given(t), .. } => 4 * t.len(),
                Op::Scale { by, .. } => 4 * by.len(),
                _ => 0,
            })
            .sum();
        let size = dtype::size(dt)?;
        // Per value: as stored, f32, a saved copy, a dense operand; the lines' norms and a basis's
        // coordinates are taken as one more f32, more than they need.
        let extra = |f: fn(&Op) -> bool| if ops().any(f) { 4 } else { 0 };
        let each = size + 4 + extra(|o| matches!(o, Op::Save)) + extra(|o| matches!(o, Op::Add { .. } | Op::Replace { .. })) + 4;
        let room = limit.unwrap_or(free / 2).min(free.saturating_sub(RESERVE)).saturating_sub(operands);
        let plan = blocks(edit, (room / each).clamp(1, MAX_BLOCK));
        let largest = plan.iter().map(|(b, _)| b.len()).max().unwrap_or(0);
        if largest * each > room {
            return Ok(None);
        }

        let mut cache: HashMap<usize, Buf> = HashMap::new();
        let v = edit.steps[0].view;
        let reshaped = edit.steps.iter().any(|s| s.view != v);
        let (raw, w, bad) = (Buf::alloc(largest * size)?, Buf::alloc(largest * 4)?, Buf::alloc(4)?);
        bad.upload(0, &[0; 4])?;
        let mut staging = Vec::new();
        let mut peak = 0;
        for (b, steps) in &plan {
            let spans = if reshaped { vec![(0, b.len() * size)] } else { spans(b, v.rows, v.cols, size) };
            // Many short pieces (blocks of columns) are gathered first.
            let gather = spans.len() > 64;
            if gather {
                staging.clear();
                spans.iter().for_each(|&(at, n)| staging.extend_from_slice(&data[at..at + n]));
                raw.upload(0, &staging)?;
            } else {
                let mut to = 0;
                for &(at, n) in &spans {
                    raw.upload(to, &data[at..at + n])?;
                    to += n;
                }
            }
            let n = b.len();
            let count = n as i64;
            self.run(c"edit_load", n, args![raw.0, w.0, count, code])?;
            let mut held = 0;
            for &i in steps {
                held = held.max(self.step(&edit.steps[i], b, reshaped, w.0, &mut cache)?);
            }
            self.run(c"edit_store", n, args![w.0, raw.0, count, code, bad.0])?;
            if gather {
                raw.download(0, &mut staging)?;
                let mut from = 0;
                for &(at, n) in &spans {
                    data[at..at + n].copy_from_slice(&staging[from..from + n]);
                    from += n;
                }
            } else {
                let mut from = 0;
                for &(at, n) in &spans {
                    raw.download(from, &mut data[at..at + n])?;
                    from += n;
                }
            }
            peak = peak.max(raw.1 + w.1 + bad.1 + held + cache.values().map(|b| b.1).sum::<usize>());
        }
        let mut count = [0u8; 4];
        bad.download(0, &mut count)?;
        finite(u32::from_le_bytes(count) as usize)?;
        Ok(Some(peak as u64))
    }

    /// Launch one step; the bytes of its temporary buffers.
    fn step(&self, step: &crate::ops::Step, b: &Block, reshaped: bool, w: u64, cache: &mut HashMap<usize, Buf>) -> Result<usize> {
        let p = part(step, b, reshaped);
        let (all_rows, all_cols) = (step.rows.len(), step.view.cols);
        let g = GpuPart::new(w, &p, all_rows, all_cols)?;
        let n = g.len();
        // Operands are uploaded whole, once per tensor.
        let mut on_gpu = |v: &Arc<Vec<f32>>| -> Result<u64> {
            let key = Arc::as_ptr(v) as usize;
            if let Some(b) = cache.get(&key) {
                return Ok(b.0);
            }
            let b = Buf::alloc(v.len() * 4)?;
            b.upload(0, bytemuck::cast_slice(v))?;
            let at = b.0;
            cache.insert(key, b);
            Ok(at)
        };
        let lines = |axis: Axis| p.mats * if axis == Axis::Rows { p.rows } else { p.cols };
        let (mut norm, mut saved) = (None::<Buf>, None::<Buf>);
        let mut held = 0;
        for op in &step.ops {
            let mut temp = 0;
            match op {
                Op::LowRank { f, scale } => {
                    let (l, r, rank, per_mat) = (on_gpu(&f.left)?, on_gpu(&f.right)?, f.rank as i32, (f.n > 1) as i32);
                    self.run(c"edit_low_rank", n, args![g, l, r, rank, per_mat, *scale])?;
                }
                Op::Project { basis, rank, alpha } => {
                    let c = Buf::alloc(p.mats * rank * p.cols * 4)?;
                    temp = c.1;
                    let (per_mat, k, basis, alpha) = ((alpha.len() > 1) as i32, *rank as i32, on_gpu(basis)?, on_gpu(alpha)?);
                    self.run(c"edit_coords", p.mats * rank * p.cols, args![g, basis, k, c.0])?;
                    self.run(c"edit_project", n, args![g, basis, k, c.0, alpha, per_mat])?;
                }
                Op::SaveNorm { axis, eps } => {
                    let b = Buf::alloc(lines(*axis) * 4)?;
                    let by_row = (*axis == Axis::Rows) as i32;
                    self.run(c"edit_norm", lines(*axis), args![g, by_row, *eps, b.0])?;
                    norm = Some(b);
                }
                Op::Renorm { axis, target, eps } => {
                    let now = Buf::alloc(lines(*axis) * 4)?;
                    temp = now.1;
                    let by_row = (*axis == Axis::Rows) as i32;
                    self.run(c"edit_norm", lines(*axis), args![g, by_row, *eps, now.0])?;
                    let (t, kept) = match target {
                        Norm::Saved => (norm.as_ref().map_or(0, |b| b.0), 1i32),
                        Norm::Given(t) => (on_gpu(t)?, 0),
                    };
                    self.run(c"edit_scale", n, args![g, by_row, t, kept, now.0])?;
                }
                Op::Scale { axis, by } => {
                    let (by_row, t, kept, none) = ((*axis == Axis::Rows) as i32, on_gpu(by)?, 0i32, 0u64);
                    self.run(c"edit_scale", n, args![g, by_row, t, kept, none])?;
                }
                Op::Add { t, .. } | Op::Replace { t } => {
                    let x = Buf::alloc(n * 4)?;
                    temp = x.1;
                    let whole = p.rows == all_rows && p.cols == all_cols;
                    let line = if whole { n } else { p.cols };
                    let mut host = vec![0f32; if whole { n } else { p.rows * p.cols }];
                    if whole {
                        t.read(p.mat0 * all_rows * all_cols, &mut host[..line])?;
                        x.upload(0, bytemuck::cast_slice(&host))?;
                    } else {
                        for m in 0..p.mats {
                            for (i, r) in host.chunks_exact_mut(line).enumerate() {
                                t.read(((p.mat0 + m) * all_rows + p.row0 + i) * all_cols + p.col0, r)?;
                            }
                            x.upload(m * p.rows * p.cols * 4, bytemuck::cast_slice(&host))?;
                        }
                    }
                    let (scale, mode) = if let Op::Add { scale, .. } = op { (*scale, 0i32) } else { (1.0, 1) };
                    self.run(c"edit_dense", n, args![g, x.0, scale, mode])?;
                }
                Op::Save => {
                    let (x, one, mode) = (Buf::alloc(n * 4)?, 1f32, 2i32);
                    self.run(c"edit_dense", n, args![g, x.0, one, mode])?;
                    saved = Some(x);
                }
                Op::Blend { weight } => {
                    let (x, mode) = (saved.as_ref().map_or(0, |b| b.0), 3i32);
                    self.run(c"edit_dense", n, args![g, x, *weight, mode])?;
                }
                Op::Custom(_) => unreachable!("checked in `apply`"),
            }
            held = held.max(temp + norm.as_ref().map_or(0, |b| b.1) + saved.as_ref().map_or(0, |b| b.1));
        }
        Ok(held)
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        // SAFETY: undoes `open`.
        unsafe {
            if sys::cuCtxPushCurrent_v2(self.context) == sys::CUresult::CUDA_SUCCESS {
                sys::cuModuleUnload(self.module);
                drop(Entered);
            }
            sys::cuDevicePrimaryCtxRelease_v2(self.device);
        }
    }
}
