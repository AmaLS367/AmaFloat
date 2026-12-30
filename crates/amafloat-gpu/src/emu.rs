//! CPU emulator of the Metal decode engine (feature `metal-emu`, non-Apple hosts): the
//! MSL that build.rs generates from shaders/ops.comp, rewritten as C++
//! (tools/metal-emu/ops2cpp.py) and run on the CPU: a fiber per GPU thread, threadgroups in
//! parallel (tools/metal-emu/ops_emu.cpp). Buffers are host memory and their addresses are
//! host pointers, so the op tables the engine builds work unchanged. Slow (a token of a 0.6B
//! model takes seconds): for checking the Metal kernels and the engine's Metal path without
//! a Mac.

use std::ffi::{CString, c_char, c_void};

use anyhow::{Result, bail, ensure};
use bytemuck::{Pod, Zeroable};

use crate::{NT, WPB};

unsafe extern "C" {
    fn amaf_emu_dispatch(name: *const c_char, pc: *const c_void, spec: *const u32, gx: u32, gy: u32) -> i32;
    fn amaf_emu_gather(
        stream: *const u32,
        off: *const u32,
        lo: *const c_void,
        lut: *const c_void,
        out: *mut c_void,
        ids: *const u32,
        params: *const c_void,
        groups: u32,
    );
}

/// Host memory standing in for a device buffer (16-byte aligned). Freed on drop.
pub struct Buffer {
    mem: Vec<u128>,
    pub size: usize,
    /// Host address (what the kernels dereference).
    pub addr: u64,
}

impl Buffer {
    fn ptr(&self) -> *mut u8 {
        self.addr as *mut u8
    }
    pub fn host(&self) -> Option<&[u8]> {
        Some(&bytemuck::cast_slice(&self.mem)[..self.size])
    }
    pub fn host_mut(&mut self) -> Option<&mut [u8]> {
        let n = self.size;
        Some(&mut bytemuck::cast_slice_mut(&mut self.mem)[..n])
    }
}

/// Push constants of the ops.comp kernels.
#[repr(C)]
#[derive(Clone, Copy, Default, Debug, Pod, Zeroable)]
struct OpPush {
    ops: u64,
    idx: i32,
    pad: i32,
}

/// `Params` of amafloat.metal.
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

/// One step of a [`Graph`].
pub enum Step<'a> {
    Op {
        kernel: &'static str,
        spec: [u32; 3],
        idx: i32,
        groups: u32,
    },
    OpGrid {
        kernel: &'static str,
        spec: [u32; 3],
        idx: i32,
        groups: [u32; 2],
    },
    /// amafloat.metal `gather`: Huffman matrix (stream, off, lo, lut), ids, out.
    Gather {
        w: [&'a Buffer; 4],
        ids: &'a Buffer,
        out: &'a Buffer,
        params: Params,
    },
    Copy {
        src: &'a Buffer,
        src_off: u64,
        dst: &'a Buffer,
        dst_off: u64,
        size: u64,
    },
}

enum GStep {
    Op { kernel: CString, push: OpPush, spec: [u32; 3], groups: [u32; 2] },
    Gather { w: [u64; 4], ids: u64, out: u64, params: Params },
    Copy { src: u64, dst: u64, size: usize },
}

/// Recorded steps. The buffers it uses must outlive it.
pub struct Graph {
    steps: Vec<GStep>,
    pub len: usize,
}

/// `maxThreadgroupMemoryLength` of Apple GPUs.
pub const MAX_THREADGROUP_MEMORY: usize = 32768;

pub struct Emu {
    pub name: String,
    pub cores: u32,
}

impl Emu {
    pub fn new() -> Result<Self> {
        // Sized like a base M-series GPU (10 cores): the same slice and workgroup counts.
        Ok(Self { name: "Metal CPU emulator".into(), cores: 10 })
    }

    pub fn warps(&self) -> usize {
        self.cores as usize * 3 * WPB as usize
    }

    pub fn try_alloc(&self, bytes: usize) -> Result<Buffer> {
        let size = bytes.max(16).next_multiple_of(16);
        let mem = vec![0u128; size / 16];
        let addr = mem.as_ptr() as u64;
        Ok(Buffer { mem, size, addr })
    }

    pub fn alloc_host(&self, bytes: usize, _device_local: bool) -> Result<Buffer> {
        self.try_alloc(bytes)
    }

    pub fn write_at<T: Pod>(&self, b: &Buffer, off: usize, data: &[T]) -> Result<()> {
        let bytes: &[u8] = bytemuck::cast_slice(data);
        ensure!(off + bytes.len() <= b.size, "write past the buffer end");
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), b.ptr().add(off), bytes.len()) };
        Ok(())
    }

    pub fn read_ranges(&self, b: &Buffer, ranges: &[(usize, usize)]) -> Result<Vec<u8>> {
        ensure!(ranges.iter().all(|r| r.0 + r.1 <= b.size), "read past the buffer end");
        let h = b.host().unwrap();
        Ok(ranges.iter().flat_map(|&(o, l)| h[o..o + l].iter().copied()).collect())
    }

    pub fn write_ranges(&self, b: &Buffer, ranges: &[(usize, usize)], data: &[u8]) -> Result<()> {
        ensure!(ranges.iter().all(|r| r.0 + r.1 <= b.size), "write past the buffer end");
        ensure!(ranges.iter().map(|r| r.1).sum::<usize>() == data.len(), "write_ranges: length mismatch");
        let mut o = 0;
        for &(off, len) in ranges {
            unsafe { std::ptr::copy_nonoverlapping(data[o..].as_ptr(), b.ptr().add(off), len) };
            o += len;
        }
        Ok(())
    }

    pub fn copy_many(&self, copies: &[(&Buffer, usize, &Buffer, usize, usize)]) -> Result<()> {
        for &(s, so, d, doff, n) in copies {
            ensure!(so + n <= s.size && doff + n <= d.size, "copy past the buffer end");
            unsafe { std::ptr::copy(s.ptr().add(so), d.ptr().add(doff), n) };
        }
        Ok(())
    }

    pub fn write_many(&self, writes: &[(&Buffer, usize, &[u8])]) -> Result<()> {
        for &(b, off, data) in writes {
            self.write_at(b, off, data)?;
        }
        Ok(())
    }

    pub fn copy(&self, src: &Buffer, dst: &Buffer, size: usize) -> Result<()> {
        self.copy_many(&[(src, 0, dst, 0, size)])
    }

    pub fn fill_zero(&self, b: &Buffer) -> Result<()> {
        unsafe { std::ptr::write_bytes(b.ptr(), 0, b.size) };
        Ok(())
    }

    /// As a 16 GiB unified-memory Mac.
    pub fn memory(&self) -> (u64, u64) {
        (16 << 30, 0)
    }

    pub fn device_budget(&self) -> Option<(u64, u64)> {
        None
    }

    pub fn record(&self, ops: u64, steps: &[Step]) -> Result<Graph> {
        let mut out = Vec::with_capacity(steps.len());
        for st in steps {
            out.push(match st {
                Step::Op { kernel, spec, idx, groups } => {
                    GStep::Op { kernel: CString::new(*kernel)?, push: OpPush { ops, idx: *idx, pad: 0 }, spec: *spec, groups: [(*groups).max(1), 1] }
                }
                Step::OpGrid { kernel, spec, idx, groups } => GStep::Op {
                    kernel: CString::new(*kernel)?,
                    push: OpPush { ops, idx: *idx, pad: 0 },
                    spec: *spec,
                    groups: [groups[0].max(1), groups[1].max(1)],
                },
                Step::Gather { w, ids, out, params } => GStep::Gather { w: w.map(|b| b.addr), ids: ids.addr, out: out.addr, params: *params },
                Step::Copy { src, src_off, dst, dst_off, size } => {
                    ensure!(src_off + size <= src.size as u64 && dst_off + size <= dst.size as u64, "copy past the buffer end");
                    GStep::Copy { src: src.addr + src_off, dst: dst.addr + dst_off, size: *size as usize }
                }
            });
        }
        Ok(Graph { len: out.len(), steps: out })
    }

    pub fn submit(&self, graphs: &[(&Graph, usize)]) -> Result<()> {
        for &(g, n) in graphs {
            for _ in 0..n {
                for st in &g.steps {
                    match st {
                        GStep::Op { kernel, push, spec, groups } => {
                            let r = unsafe { amaf_emu_dispatch(kernel.as_ptr(), (push as *const OpPush).cast(), spec.as_ptr(), groups[0], groups[1]) };
                            if r != 0 {
                                bail!("metal-emu: {kernel:?} failed ({r})");
                            }
                        }
                        GStep::Gather { w, ids, out, params } => unsafe {
                            amaf_emu_gather(
                                w[0] as *const u32,
                                w[1] as *const u32,
                                w[2] as *const c_void,
                                w[3] as *const c_void,
                                *out as *mut c_void,
                                *ids as *const u32,
                                (params as *const Params).cast(),
                                (params.num_ids as u32).div_ceil(WPB).max(1),
                            )
                        },
                        GStep::Copy { src, dst, size } => unsafe { std::ptr::copy(*src as *const u8, *dst as *mut u8, *size) },
                    }
                }
            }
        }
        Ok(())
    }
}

const _: () = assert!(NT == 256);
