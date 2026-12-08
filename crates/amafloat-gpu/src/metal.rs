//! Metal backend (objc2-metal): the kernels of shaders/amafloat.metal, compiled
//! at runtime with fast math off, on shared-storage buffers (unified memory).
#![allow(unused_unsafe)]

use std::{cell::RefCell, collections::HashMap, ffi::c_void, ptr::NonNull};

use amafloat_core::hgemv::{Hgemv8Layout, HgemvLayout};
use anyhow::{Context, Result, anyhow, ensure};
use bytemuck::{Pod, Zeroable};
use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue, MTLCompileOptions, MTLComputeCommandEncoder,
    MTLComputePipelineState, MTLCreateSystemDefaultDevice, MTLDataType, MTLDevice, MTLFunctionConstantValues, MTLLibrary,
    MTLResourceOptions, MTLSize,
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

/// A shared-storage buffer.
pub struct Buffer {
    pub buf: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub size: usize,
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
            let cores = std::env::var("AMAF_MTL_CORES").ok().and_then(|v| v.parse().ok()).unwrap_or(10);
            let max_threadgroup_memory = device.maxThreadgroupMemoryLength();
            let dummy = Buffer {
                buf: device.newBufferWithLength_options(16, MTLResourceOptions::StorageModeShared).context("Metal buffer")?,
                size: 16,
            };
            Ok(Self { device, queue, library, pipelines: RefCell::new(HashMap::new()), dummy, name, cores, max_threadgroup_memory })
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
            self.device
                .newComputePipelineStateWithFunction_error(&f)
                .map_err(|e| anyhow!("pipeline {kernel}: {}", e.localizedDescription()))?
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
        let size = bytes.max(16);
        let buf = unsafe { self.device.newBufferWithLength_options(size, MTLResourceOptions::StorageModeShared) }.expect("Metal buffer");
        unsafe { std::ptr::write_bytes(buf.contents().as_ptr().cast::<u8>(), 0, size) };
        Buffer { buf, size }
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
        unsafe {
            std::ptr::copy_nonoverlapping(
                b.buf.contents().as_ptr().cast::<u8>(),
                bytemuck::cast_slice_mut::<T, u8>(&mut out).as_mut_ptr(),
                bytes,
            )
        };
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
        ensure!(
            bytes + extra <= self.max_threadgroup_memory,
            "k = {k} needs {} B of threadgroup memory ({} max)",
            bytes + extra,
            self.max_threadgroup_memory
        );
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
        ensure!(h.rows == ROWS && (h.lb == 8 || h.lb == 12), "kernels need rows = {ROWS}, lb = 8 or 12");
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
        let (hx, xs_bytes) = self.xs(w.k, false, 4 << 8)?;  // lut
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

    pub fn hgemv8<'a>(
        &self, w: &'a Hgemv8Gpu, row_scale: Option<&'a Buffer>, x: &'a Buffer, y: &'a Buffer, mode: OutMode,
    ) -> Result<Dispatch<'a>> {
        let (_, xs_bytes) = self.xs(w.k, true, (4 << w.lb) + 1024)?;  // lut + val_lut
        Ok(Dispatch {
            kernel: if w.lb == 12 { "hgemv8_lb12" } else { "hgemv8_lb8" },
            hx: false,
            xs_bytes,
            bufs: [Some(&w.stream), Some(&w.off), None, Some(&w.lut), Some(x), Some(y), Some(&w.val_lut), row_scale],
            params: Params {
                n: w.n as i32,
                k: w.k as i32,
                s: w.slices as i32,
                mode: mode as i32,
                has_scale: row_scale.is_some() as i32,
                ..Default::default()
            },
            groups: Self::gemv_groups(w.slices),
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pgemv8<'a>(
        &self, w: &'a Buffer, val_lut: &'a Buffer, row_scale: Option<&'a Buffer>, n: usize, k: usize, slices: usize, x: &'a Buffer,
        y: &'a Buffer, mode: OutMode,
    ) -> Result<Dispatch<'a>> {
        check_shape(n, k)?;
        let (_, xs_bytes) = self.xs(k, true, 1024)?;  // val_lut
        Ok(Dispatch {
            kernel: "pgemv8",
            hx: false,
            xs_bytes,
            bufs: [None, None, Some(w), None, Some(x), Some(y), Some(val_lut), row_scale],
            params: Params {
                n: n as i32,
                k: k as i32,
                s: slices as i32,
                mode: mode as i32,
                has_scale: row_scale.is_some() as i32,
                ..Default::default()
            },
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
