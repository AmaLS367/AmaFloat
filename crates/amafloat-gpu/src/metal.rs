//! Metal backend (objc2-metal): the kernels of shaders/amafloat.metal, compiled
//! at runtime with fast math off, on shared-storage buffers (unified memory).
//!
//! The decode engine's kernels (shaders/ops.comp) come from the same GLSL as the Vulkan
//! ones, translated to MSL 3.0 at build time (build.rs: glslc -> spirv-cross). They read
//! an op table of buffer GPU addresses (`gpuAddress`, Metal 3), as on Vulkan: every
//! buffer is made resident in each encoder (`useResources`), dispatches are concurrent
//! with a buffer barrier after each one ([`Graph`] mirrors the Vulkan graph).
#![allow(unused_unsafe)]

use std::{
    cell::RefCell,
    collections::HashMap,
    ffi::c_void,
    ptr::NonNull,
    sync::{Arc, Mutex},
};

use amafloat_core::hgemv::{Hgemv8Layout, HgemvLayout};
use anyhow::{Context, Result, anyhow, ensure};
use bytemuck::{Pod, Zeroable};
use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_foundation::{NSDictionary, NSObject, NSString};
use objc2_metal::{
    MTLBarrierScope, MTLBlitCommandEncoder, MTLBuffer, MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue, MTLCompileOptions, MTLComputeCommandEncoder,
    MTLComputePipelineState, MTLCreateSystemDefaultDevice, MTLDataType, MTLDevice, MTLDispatchType, MTLFunctionConstantValues, MTLGPUFamily,
    MTLLanguageVersion, MTLLibrary, MTLResource, MTLResourceOptions, MTLResourceUsage, MTLSize,
};

use crate::{NT, OutMode, ROWS, WPB, check_shape, half_xs};

const SOURCE: &str = include_str!("../shaders/amafloat.metal");

/// Push constants (`Params` in the shader).
#[repr(C)]
#[derive(Clone, Copy, Default, Debug, Pod, Zeroable)]
pub struct Params {
    pub n: i32,
    pub k: i32,
    pub s: i32,
    pub mode: i32,
    pub has_scale: i32,
    pub num_ids: i32,
    pub scale: f32,
    pub pad: i32,
}

type MtlBuf = Retained<ProtocolObject<dyn MTLBuffer>>;

/// Every live buffer of a device, made resident in each encoder of a [`Graph`] (the
/// kernels reach buffers through GPU addresses, which Metal does not track).
#[derive(Default)]
struct Resident(Mutex<HashMap<usize, MtlBuf>>);

// Metal objects may be used from any thread.
unsafe impl Send for Resident {}
unsafe impl Sync for Resident {}

/// A shared-storage buffer (CPU and GPU see the same memory). Freed on drop.
pub struct Buffer {
    pub buf: MtlBuf,
    pub size: usize,
    /// GPU address (Metal 3 `gpuAddress`; 0 before Metal 3).
    pub addr: u64,
    resident: Arc<Resident>,
}

// Metal objects may be used from any thread.
unsafe impl Send for Buffer {}
unsafe impl Sync for Buffer {}

impl Buffer {
    fn key(&self) -> usize {
        Retained::as_ptr(&self.buf).cast::<u8>() as usize
    }
    fn ptr(&self) -> *mut u8 {
        unsafe { self.buf.contents().as_ptr().cast::<u8>() }
    }
    /// The buffer's memory (always mapped).
    pub fn host(&self) -> Option<&[u8]> {
        Some(unsafe { std::slice::from_raw_parts(self.ptr(), self.size) })
    }
    pub fn host_mut(&mut self) -> Option<&mut [u8]> {
        Some(unsafe { std::slice::from_raw_parts_mut(self.ptr(), self.size) })
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        self.resident.0.lock().unwrap().remove(&self.key());
    }
}

/// One kernel launch.
pub struct Dispatch<'a> {
    pub kernel: &'static str,
    /// x staged as bf16 (function constant 0).
    pub hx: bool,
    /// Threadgroup memory 0 in bytes.
    pub xs_bytes: usize,
    pub bufs: [Option<&'a Buffer>; 8],
    pub params: Params,
    pub groups: usize,
}

pub struct HgemvGpu {
    pub n: usize,
    pub k: usize,
    pub slices: usize,
    pub stream: Buffer,
    pub off: Buffer,
    pub lo: Buffer,
    pub lut: Buffer,
}

pub struct Hgemv8Gpu {
    pub n: usize,
    pub k: usize,
    pub slices: usize,
    pub lb: u32,
    pub stream: Buffer,
    pub off: Buffer,
    pub lut: Buffer,
    pub val_lut: Buffer,
}

type Pipeline = Retained<ProtocolObject<dyn MTLComputePipelineState>>;

pub struct Metal {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    library: Retained<ProtocolObject<dyn MTLLibrary>>,
    pipelines: RefCell<HashMap<(&'static str, bool), Pipeline>>,
    /// ops.comp pipelines by (kernel, specialization constants).
    op_pipelines: RefCell<HashMap<(&'static str, [u32; 3]), Pipeline>>,
    resident: Arc<Resident>,
    /// Metal 3 (GPU addresses): the decode ops run.
    pub ops: bool,
    /// ops.comp kernels built with 64-bit stream buffers (`AMAF_MTL_U64=1`).
    pub u64_streams: bool,
    /// Bound where a kernel's buffer argument is unused (keeps API validation quiet).
    dummy: Buffer,
    pub name: String,
    /// GPU cores (`AMAF_MTL_CORES`, default 10): sizes the slice count.
    pub cores: u32,
    pub max_threadgroup_memory: usize,
}

impl Metal {
    pub fn new() -> Result<Self> {
        unsafe {
            let device = MTLCreateSystemDefaultDevice().context("no Metal device")?;
            let name = device.name().to_string();
            let queue = device.newCommandQueue().context("newCommandQueue")?;
            let opts = MTLCompileOptions::new();
            // Exact FMA chains: no fast-math reassociation or contraction.
            #[allow(deprecated)]
            opts.setFastMathEnabled(false);
            let library = device
                .newLibraryWithSource_options_error(&NSString::from_str(SOURCE), Some(&opts))
                .map_err(|e| anyhow!("compiling amafloat.metal: {}", e.localizedDescription()))?;
            let cores = std::env::var("AMAF_MTL_CORES").ok().and_then(|v| v.parse().ok()).unwrap_or_else(|| guess_cores(&name));
            let max_threadgroup_memory = device.maxThreadgroupMemoryLength();
            let ops = device.supportsFamily(MTLGPUFamily::Metal3);
            let u64_streams = std::env::var("AMAF_MTL_U64").is_ok_and(|v| v == "1");
            let resident = Arc::new(Resident::default());
            let buf = device.newBufferWithLength_options(16, MTLResourceOptions::StorageModeShared).context("Metal buffer")?;
            let addr = if ops { buf.gpuAddress() } else { 0 };
            let dummy = Buffer { buf, size: 16, addr, resident: resident.clone() };
            Ok(Self {
                device,
                queue,
                library,
                pipelines: RefCell::new(HashMap::new()),
                op_pipelines: RefCell::new(HashMap::new()),
                resident,
                ops,
                u64_streams,
                dummy,
                name,
                cores,
                max_threadgroup_memory,
            })
        }
    }

    /// Warps (simdgroups) to keep busy: pass to [`crate::suggest_slices`].
    pub fn warps(&self) -> usize {
        self.cores as usize * 3 * WPB as usize
    }

    fn pipeline(&self, kernel: &'static str, hx: bool) -> Result<Pipeline> {
        if let Some(p) = self.pipelines.borrow().get(&(kernel, hx)) {
            return Ok(p.clone());
        }
        let p = unsafe {
            let cv = MTLFunctionConstantValues::new();
            let mut v = hx;
            cv.setConstantValue_type_atIndex(NonNull::from(&mut v).cast::<c_void>(), MTLDataType::Bool, 0);
            let f = self
                .library
                .newFunctionWithName_constantValues_error(&NSString::from_str(kernel), &cv)
                .map_err(|e| anyhow!("function {kernel}: {}", e.localizedDescription()))?;
            self.device.newComputePipelineStateWithFunction_error(&f).map_err(|e| anyhow!("pipeline {kernel}: {}", e.localizedDescription()))?
        };
        let w = unsafe { p.threadExecutionWidth() };
        ensure!(w == 32, "{kernel}: simdgroup width {w}, kernels need 32");
        let m = unsafe { p.maxTotalThreadsPerThreadgroup() };
        ensure!(m >= NT as usize, "{kernel}: max {m} threads per threadgroup (< {NT}): too many registers");
        self.pipelines.borrow_mut().insert((kernel, hx), p.clone());
        Ok(p)
    }

    /// Zeroed buffer.
    pub fn alloc(&self, bytes: usize) -> Buffer {
        self.try_alloc(bytes).expect("Metal buffer")
    }

    /// Zeroed buffer, registered for residency.
    pub fn try_alloc(&self, bytes: usize) -> Result<Buffer> {
        let size = bytes.max(16).next_multiple_of(16);
        let buf = unsafe { self.device.newBufferWithLength_options(size, MTLResourceOptions::StorageModeShared) }
            .with_context(|| format!("allocating a {size}-byte Metal buffer"))?;
        unsafe { std::ptr::write_bytes(buf.contents().as_ptr().cast::<u8>(), 0, size) };
        let addr = if self.ops { unsafe { buf.gpuAddress() } } else { 0 };
        let b = Buffer { buf, size, addr, resident: self.resident.clone() };
        self.resident.0.lock().unwrap().insert(b.key(), b.buf.clone());
        Ok(b)
    }

    pub fn upload<T: Pod>(&self, data: &[T]) -> Buffer {
        let bytes: &[u8] = bytemuck::cast_slice(data);
        let b = self.alloc(bytes.len());
        self.write(&b, data);
        b
    }

    pub fn write<T: Pod>(&self, b: &Buffer, data: &[T]) {
        let bytes: &[u8] = bytemuck::cast_slice(data);
        assert!(bytes.len() <= b.size, "write past the buffer end");
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), b.buf.contents().as_ptr().cast::<u8>(), bytes.len()) };
    }

    /// The first `len` elements (after [`Metal::run`] returned).
    pub fn read<T: Pod>(&self, b: &Buffer, len: usize) -> Vec<T> {
        let mut out = vec![T::zeroed(); len];
        let bytes = len * size_of::<T>();
        assert!(bytes <= b.size, "read past the buffer end");
        unsafe { std::ptr::copy_nonoverlapping(b.buf.contents().as_ptr().cast::<u8>(), bytemuck::cast_slice_mut::<T, u8>(&mut out).as_mut_ptr(), bytes) };
        out
    }

    /// Run `list` `repeat` times in one command buffer (serial dispatches) and wait.
    /// Returns GPU time in ns.
    pub fn run(&self, list: &[Dispatch], repeat: usize) -> Result<f64> {
        let pipes: Vec<_> = list.iter().map(|d| self.pipeline(d.kernel, d.hx)).collect::<Result<_>>()?;
        unsafe {
            let cb = self.queue.commandBuffer().context("commandBuffer")?;
            let enc = cb.computeCommandEncoder().context("computeCommandEncoder")?;
            for _ in 0..repeat {
                for (d, p) in list.iter().zip(&pipes) {
                    enc.setComputePipelineState(p);
                    for (i, b) in d.bufs.iter().enumerate() {
                        enc.setBuffer_offset_atIndex(Some(&b.unwrap_or(&self.dummy).buf), 0, i);
                    }
                    let params = d.params;
                    enc.setBytes_length_atIndex(NonNull::from(&params).cast::<c_void>(), size_of::<Params>(), 8);
                    if d.xs_bytes > 0 {
                        enc.setThreadgroupMemoryLength_atIndex(d.xs_bytes.next_multiple_of(16), 0);
                    }
                    enc.dispatchThreadgroups_threadsPerThreadgroup(
                        MTLSize { width: d.groups.max(1), height: 1, depth: 1 },
                        MTLSize { width: NT as usize, height: 1, depth: 1 },
                    );
                }
            }
            enc.endEncoding();
            cb.commit();
            cb.waitUntilCompleted();
            if let Some(e) = cb.error() {
                return Err(anyhow!("Metal command buffer: {}", e.localizedDescription()));
            }
            Ok((cb.GPUEndTime() - cb.GPUStartTime()) * 1e9)
        }
    }

    // ---- kernels ----

    fn gemv_groups(slices: usize) -> usize {
        slices.div_ceil(WPB as usize).max(1)
    }

    /// x staging for `k`; `extra`: the kernel's static threadgroup arrays (bytes).
    fn xs(&self, k: usize, f32_only: bool, extra: usize) -> Result<(bool, usize)> {
        let hx = half_xs(k);
        ensure!(!(hx && f32_only), "k = {k} above the f32 x staging limit");
        let bytes = k * if hx { 2 } else { 4 };
        ensure!(bytes + extra <= self.max_threadgroup_memory, "k = {k} needs {} B of threadgroup memory ({} max)", bytes + extra, self.max_threadgroup_memory);
        Ok((hx, bytes))
    }

    pub fn upload_hgemv(&self, h: &HgemvLayout) -> Result<HgemvGpu> {
        check_shape(h.n, h.k)?;
        ensure!(h.rows == ROWS && h.lb == 8, "kernels need rows = {ROWS}, lb = 8");
        Ok(HgemvGpu {
            n: h.n,
            k: h.k,
            slices: h.slices,
            stream: self.upload(&h.stream),
            off: self.upload(&h.slice_off),
            lo: self.upload(&h.lo),
            lut: self.upload(&h.lut),
        })
    }

    pub fn upload_hgemv8(&self, h: &Hgemv8Layout) -> Result<Hgemv8Gpu> {
        check_shape(h.n, h.k)?;
        ensure!(h.rows == ROWS && matches!(h.lb, 8 | 10 | 12), "kernels need rows = {ROWS}, lb = 8, 10 or 12");
        Ok(Hgemv8Gpu {
            n: h.n,
            k: h.k,
            slices: h.slices,
            lb: h.lb,
            stream: self.upload(&h.stream),
            off: self.upload(&h.slice_off),
            lut: self.upload(&h.lut),
            val_lut: self.upload(&h.value_lut()),
        })
    }

    /// `y = W x (+ bias)`, all bf16.
    pub fn hgemv<'a>(&self, w: &'a HgemvGpu, x: &'a Buffer, bias: Option<&'a Buffer>, y: &'a Buffer) -> Result<Dispatch<'a>> {
        let (hx, xs_bytes) = self.xs(w.k, false, 4 << 8)?; // lut
        Ok(Dispatch {
            kernel: "hgemv",
            hx,
            xs_bytes,
            bufs: [Some(&w.stream), Some(&w.off), Some(&w.lo), Some(&w.lut), Some(x), Some(y), bias, None],
            params: Params { n: w.n as i32, k: w.k as i32, s: w.slices as i32, mode: bias.is_some() as i32, ..Default::default() },
            groups: Self::gemv_groups(w.slices),
        })
    }

    /// Plain BF16 GEMV, `hgemv`'s order.
    pub fn pgemv<'a>(&self, w: &'a Buffer, n: usize, k: usize, slices: usize, x: &'a Buffer, y: &'a Buffer) -> Result<Dispatch<'a>> {
        check_shape(n, k)?;
        let (hx, xs_bytes) = self.xs(k, false, 0)?;
        Ok(Dispatch {
            kernel: "pgemv",
            hx,
            xs_bytes,
            bufs: [None, None, Some(w), None, Some(x), Some(y), None, None],
            params: Params { n: n as i32, k: k as i32, s: slices as i32, ..Default::default() },
            groups: Self::gemv_groups(slices),
        })
    }

    pub fn hgemv8<'a>(&self, w: &'a Hgemv8Gpu, row_scale: Option<&'a Buffer>, x: &'a Buffer, y: &'a Buffer, mode: OutMode) -> Result<Dispatch<'a>> {
        let (_, xs_bytes) = self.xs(w.k, true, (4 << w.lb) + 1024)?; // lut + val_lut
        Ok(Dispatch {
            kernel: match w.lb {
                12 => "hgemv8_lb12",
                10 => "hgemv8_lb10",
                _ => "hgemv8_lb8",
            },
            hx: false,
            xs_bytes,
            bufs: [Some(&w.stream), Some(&w.off), None, Some(&w.lut), Some(x), Some(y), Some(&w.val_lut), row_scale],
            params: Params { n: w.n as i32, k: w.k as i32, s: w.slices as i32, mode: mode as i32, has_scale: row_scale.is_some() as i32, ..Default::default() },
            groups: Self::gemv_groups(w.slices),
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pgemv8<'a>(
        &self,
        w: &'a Buffer,
        val_lut: &'a Buffer,
        row_scale: Option<&'a Buffer>,
        n: usize,
        k: usize,
        slices: usize,
        x: &'a Buffer,
        y: &'a Buffer,
        mode: OutMode,
    ) -> Result<Dispatch<'a>> {
        check_shape(n, k)?;
        let (_, xs_bytes) = self.xs(k, true, 1024)?; // val_lut
        Ok(Dispatch {
            kernel: "pgemv8",
            hx: false,
            xs_bytes,
            bufs: [None, None, Some(w), None, Some(x), Some(y), Some(val_lut), row_scale],
            params: Params { n: n as i32, k: k as i32, s: slices as i32, mode: mode as i32, has_scale: row_scale.is_some() as i32, ..Default::default() },
            groups: Self::gemv_groups(slices),
        })
    }

    pub fn dequant<'a>(&self, w: &'a HgemvGpu, out: &'a Buffer) -> Dispatch<'a> {
        Dispatch {
            kernel: "dequant",
            hx: false,
            xs_bytes: 0,
            bufs: [Some(&w.stream), Some(&w.off), Some(&w.lo), Some(&w.lut), None, Some(out), None, None],
            params: Params { n: w.n as i32, k: w.k as i32, s: w.slices as i32, ..Default::default() },
            groups: Self::gemv_groups(w.slices).min(4096),
        }
    }

    pub fn gather<'a>(&self, w: &'a HgemvGpu, ids: &'a Buffer, num_ids: usize, out: &'a Buffer, scale: Option<f32>) -> Dispatch<'a> {
        Dispatch {
            kernel: "gather",
            hx: false,
            xs_bytes: 0,
            bufs: [Some(&w.stream), Some(&w.off), Some(&w.lo), Some(&w.lut), None, Some(out), Some(ids), None],
            params: Params {
                n: w.n as i32,
                k: w.k as i32,
                s: w.slices as i32,
                has_scale: scale.is_some() as i32,
                num_ids: num_ids as i32,
                scale: scale.unwrap_or(1.0),
                ..Default::default()
            },
            groups: num_ids.div_ceil(WPB as usize).max(1),
        }
    }
}

/// GPU cores from the device name (Apple doesn't report them): M1 8, M2-M4 10, Pro 16-20,
/// Max 32-40, Ultra 64-80. Override with `AMAF_MTL_CORES`.
fn guess_cores(name: &str) -> u32 {
    let base = if name.contains("M1") { 8 } else { 10 };
    if name.contains("Ultra") {
        base * 8
    } else if name.contains("Max") {
        base * 4
    } else if name.contains("Pro") {
        base * 2
    } else {
        base
    }
}

// ---- decode engine (ops.comp kernels) ----

mod msl {
    include!(concat!(env!("OUT_DIR"), "/msl_ops.rs"));
}

/// Push constants of the ops.comp kernels (buffer 0): op table address and op index.
#[repr(C)]
#[derive(Clone, Copy, Default, Debug, Pod, Zeroable)]
pub struct OpPush {
    pub ops: u64,
    pub idx: i32,
    pub pad: i32,
}

/// One step of a [`Graph`] (as the Vulkan backend's).
pub enum Step<'a> {
    /// An ops.comp kernel on op `idx`; `spec` = (x staging length in uvec4, input mode,
    /// output mode).
    Op { kernel: &'static str, spec: [u32; 3], idx: i32, groups: u32 },
    /// As `Op` on a grid (x, y): workgroup y runs op `idx + y` (batched prefill).
    OpGrid { kernel: &'static str, spec: [u32; 3], idx: i32, groups: [u32; 2] },
    /// A kernel of amafloat.metal with bound buffers.
    Desc(Dispatch<'a>),
    /// Copy `size` bytes between buffers.
    Copy { src: &'a Buffer, src_off: u64, dst: &'a Buffer, dst_off: u64, size: u64 },
}

enum GStep {
    Op { pipe: Pipeline, push: OpPush, groups: [usize; 2] },
    Desc { pipe: Pipeline, bufs: [MtlBuf; 8], params: Params, xs_bytes: usize, groups: usize },
    Copy { src: MtlBuf, src_off: usize, dst: MtlBuf, dst_off: usize, size: usize },
}

/// Recorded steps, encoded into a command buffer at each [`Metal::submit`] (Metal command
/// buffers are single use). The buffers it uses must outlive it.
pub struct Graph {
    steps: Vec<GStep>,
    /// Steps (dispatches and copies).
    pub len: usize,
}

impl Metal {
    fn op_pipeline(&self, kernel: &'static str, spec: [u32; 3]) -> Result<Pipeline> {
        if let Some(p) = self.op_pipelines.borrow().get(&(kernel, spec)) {
            return Ok(p.clone());
        }
        let name = if self.u64_streams { format!("{kernel}_u64") } else { kernel.to_string() };
        let src = msl::OPS.iter().find(|k| k.0 == name).with_context(|| format!("no MSL build of {name}"))?.1;
        let p = unsafe {
            let opts = MTLCompileOptions::new();
            #[allow(deprecated)]
            opts.setFastMathEnabled(false);
            opts.setLanguageVersion(MTLLanguageVersion::Version3_0);
            // Specialization constant 0 sizes a threadgroup array: a macro in the MSL.
            let key = NSString::from_str("SPIRV_CROSS_CONSTANT_ID_0");
            let val: Retained<NSObject> = Retained::into_super(NSString::from_str(&format!("{}u", spec[0].max(1))));
            let macros = NSDictionary::<NSString, NSObject>::from_retained_objects(&[&*key], &[val]);
            opts.setPreprocessorMacros(Some(&macros));
            let lib = self
                .device
                .newLibraryWithSource_options_error(&NSString::from_str(src), Some(&opts))
                .map_err(|e| anyhow!("compiling {name}: {}", e.localizedDescription()))?;
            let cv = MTLFunctionConstantValues::new();
            for (i, &v) in spec.iter().enumerate() {
                let mut v = v as i32;
                cv.setConstantValue_type_atIndex(NonNull::from(&mut v).cast::<c_void>(), if i == 0 { MTLDataType::UInt } else { MTLDataType::Int }, i);
            }
            let f = lib
                .newFunctionWithName_constantValues_error(&NSString::from_str(&name), &cv)
                .map_err(|e| anyhow!("function {name}: {}", e.localizedDescription()))?;
            self.device.newComputePipelineStateWithFunction_error(&f).map_err(|e| anyhow!("pipeline {name}: {}", e.localizedDescription()))?
        };
        let w = unsafe { p.threadExecutionWidth() };
        ensure!(w == 32, "{name}: simdgroup width {w}, kernels need 32");
        let m = unsafe { p.maxTotalThreadsPerThreadgroup() };
        ensure!(m >= NT as usize, "{name}: max {m} threads per threadgroup (< {NT}): too many registers");
        self.op_pipelines.borrow_mut().insert((kernel, spec), p.clone());
        Ok(p)
    }

    /// Record `steps` (ops of the table at `ops`); pipelines are built here.
    pub fn record(&self, ops: u64, steps: &[Step]) -> Result<Graph> {
        ensure!(self.ops, "{}: the decode ops need Metal 3 (GPU addresses)", self.name);
        let mut out = Vec::with_capacity(steps.len());
        for st in steps {
            out.push(match st {
                Step::Op { kernel, spec, idx, groups } => {
                    GStep::Op { pipe: self.op_pipeline(kernel, *spec)?, push: OpPush { ops, idx: *idx, pad: 0 }, groups: [(*groups).max(1) as usize, 1] }
                }
                Step::OpGrid { kernel, spec, idx, groups } => GStep::Op {
                    pipe: self.op_pipeline(kernel, *spec)?,
                    push: OpPush { ops, idx: *idx, pad: 0 },
                    groups: [groups[0].max(1) as usize, groups[1].max(1) as usize],
                },
                Step::Desc(d) => GStep::Desc {
                    pipe: self.pipeline(d.kernel, d.hx)?,
                    bufs: std::array::from_fn(|i| d.bufs[i].unwrap_or(&self.dummy).buf.clone()),
                    params: d.params,
                    xs_bytes: d.xs_bytes,
                    groups: d.groups,
                },
                Step::Copy { src, src_off, dst, dst_off, size } => {
                    ensure!(src_off + size <= src.size as u64 && dst_off + size <= dst.size as u64, "copy past the buffer end");
                    GStep::Copy { src: src.buf.clone(), src_off: *src_off as usize, dst: dst.buf.clone(), dst_off: *dst_off as usize, size: *size as usize }
                }
            });
        }
        Ok(Graph { len: out.len(), steps: out })
    }

    /// Run graphs in order (`count` times each) in one command buffer and wait.
    pub fn submit(&self, graphs: &[(&Graph, usize)]) -> Result<()> {
        if graphs.iter().all(|g| g.1 == 0 || g.0.steps.is_empty()) {
            return Ok(());
        }
        // Residency of every buffer: the kernels reach them through GPU addresses.
        let res: Vec<MtlBuf> = self.resident.0.lock().unwrap().values().cloned().collect();
        let res_ptrs: Vec<NonNull<ProtocolObject<dyn MTLResource>>> =
            res.iter().map(|b| NonNull::from(ProtocolObject::<dyn MTLResource>::from_ref(&**b))).collect();
        unsafe {
            let cb = self.queue.commandBuffer().context("commandBuffer")?;
            let mut enc: Option<Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>> = None;
            for &(g, n) in graphs {
                for _ in 0..n {
                    for st in &g.steps {
                        if let GStep::Copy { src, src_off, dst, dst_off, size } = st {
                            if let Some(e) = enc.take() {
                                e.endEncoding();
                            }
                            let b = cb.blitCommandEncoder().context("blitCommandEncoder")?;
                            if *size > 0 {
                                b.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(src, *src_off, dst, *dst_off, *size);
                            }
                            b.endEncoding();
                            continue;
                        }
                        if enc.is_none() {
                            let e = cb.computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent).context("computeCommandEncoder")?;
                            if !res_ptrs.is_empty() {
                                e.useResources_count_usage(
                                    NonNull::new(res_ptrs.as_ptr().cast_mut()).unwrap(),
                                    res_ptrs.len(),
                                    MTLResourceUsage::Read | MTLResourceUsage::Write,
                                );
                            }
                            enc = Some(e);
                        }
                        let e = enc.as_ref().unwrap();
                        match st {
                            GStep::Op { pipe, push, groups } => {
                                e.setComputePipelineState(pipe);
                                e.setBytes_length_atIndex(NonNull::from(push).cast::<c_void>(), size_of::<OpPush>(), 0);
                                e.dispatchThreadgroups_threadsPerThreadgroup(
                                    MTLSize { width: groups[0], height: groups[1], depth: 1 },
                                    MTLSize { width: NT as usize, height: 1, depth: 1 },
                                );
                            }
                            GStep::Desc { pipe, bufs, params, xs_bytes, groups } => {
                                e.setComputePipelineState(pipe);
                                for (i, b) in bufs.iter().enumerate() {
                                    e.setBuffer_offset_atIndex(Some(b), 0, i);
                                }
                                e.setBytes_length_atIndex(NonNull::from(params).cast::<c_void>(), size_of::<Params>(), 8);
                                if *xs_bytes > 0 {
                                    e.setThreadgroupMemoryLength_atIndex(xs_bytes.next_multiple_of(16), 0);
                                }
                                e.dispatchThreadgroups_threadsPerThreadgroup(
                                    MTLSize { width: (*groups).max(1), height: 1, depth: 1 },
                                    MTLSize { width: NT as usize, height: 1, depth: 1 },
                                );
                            }
                            GStep::Copy { .. } => unreachable!(),
                        }
                        e.memoryBarrierWithScope(MTLBarrierScope::Buffers);
                    }
                }
            }
            if let Some(e) = enc.take() {
                e.endEncoding();
            }
            cb.commit();
            cb.waitUntilCompleted();
            if let Some(e) = cb.error() {
                return Err(anyhow!("Metal command buffer: {}", e.localizedDescription()));
            }
        }
        drop(res);
        Ok(())
    }

    /// Zeroed buffer (all Metal buffers here are shared: `device_local` is ignored).
    pub fn alloc_host(&self, bytes: usize, _device_local: bool) -> Result<Buffer> {
        self.try_alloc(bytes)
    }

    /// Copy `data` to byte offset `off` of `b`.
    pub fn write_at<T: Pod>(&self, b: &Buffer, off: usize, data: &[T]) -> Result<()> {
        let bytes: &[u8] = bytemuck::cast_slice(data);
        ensure!(off + bytes.len() <= b.size, "write past the buffer end");
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), b.ptr().add(off), bytes.len()) };
        Ok(())
    }

    /// Byte ranges `(offset, length)` of `b`, concatenated.
    pub fn read_ranges(&self, b: &Buffer, ranges: &[(usize, usize)]) -> Result<Vec<u8>> {
        ensure!(ranges.iter().all(|r| r.0 + r.1 <= b.size), "read past the buffer end");
        let h = b.host().unwrap();
        Ok(ranges.iter().flat_map(|&(o, l)| h[o..o + l].iter().copied()).collect())
    }

    /// Write `data` to the byte ranges `(offset, length)` of `b` in order.
    pub fn write_ranges(&self, b: &Buffer, ranges: &[(usize, usize)], data: &[u8]) -> Result<()> {
        ensure!(ranges.iter().all(|r| r.0 + r.1 <= b.size), "write past the buffer end");
        let total: usize = ranges.iter().map(|r| r.1).sum();
        ensure!(total == data.len(), "write_ranges: {} bytes for {total}", data.len());
        let mut o = 0;
        for &(off, len) in ranges {
            unsafe { std::ptr::copy_nonoverlapping(data[o..].as_ptr(), b.ptr().add(off), len) };
            o += len;
        }
        Ok(())
    }

    /// Buffer-to-buffer copies `(src, src offset, dst, dst offset, bytes)`.
    pub fn copy_many(&self, copies: &[(&Buffer, usize, &Buffer, usize, usize)]) -> Result<()> {
        for &(s, so, d, doff, n) in copies {
            ensure!(so + n <= s.size && doff + n <= d.size, "copy past the buffer end");
            unsafe { std::ptr::copy(s.ptr().add(so), d.ptr().add(doff), n) };
        }
        Ok(())
    }

    /// Writes `(buffer, byte offset, bytes)`.
    pub fn write_many(&self, writes: &[(&Buffer, usize, &[u8])]) -> Result<()> {
        for &(b, off, data) in writes {
            self.write_at(b, off, data)?;
        }
        Ok(())
    }

    /// Copy the first `size` bytes of `src` to the start of `dst`.
    pub fn copy(&self, src: &Buffer, dst: &Buffer, size: usize) -> Result<()> {
        self.copy_many(&[(src, 0, dst, 0, size)])
    }

    /// Zero the whole buffer.
    pub fn fill_zero(&self, b: &Buffer) -> Result<()> {
        unsafe { std::ptr::write_bytes(b.ptr(), 0, b.size) };
        Ok(())
    }

    /// (Recommended GPU working set, 0): unified memory, no separate host heap.
    pub fn memory(&self) -> (u64, u64) {
        (unsafe { self.device.recommendedMaxWorkingSetSize() }, 0)
    }

    /// (Allocated, recommended working set) in bytes.
    pub fn device_budget(&self) -> Option<(u64, u64)> {
        Some(unsafe { (self.device.currentAllocatedSize() as u64, self.device.recommendedMaxWorkingSetSize()) })
    }
}
