//! Decode GGUF blocks and shared dictionaries on the GPU: check the bytes, time the
//! kernels, and measure what the coded weights take in VRAM against the stored ones.

use std::ffi::{CString, c_void};
use std::time::Instant;

use amafloat_core::blockcodec::{Coded, Kind, Tables, WINDOW_BYTES};
use amafloat_core::container::{AmafFile, TensorEntry};
use amafloat_core::huffman;
use amafloat_core::lohi::{self, LoHi};
use amafloat_core::shared_dict;
use anyhow::{Context, Result, ensure};
use cudarc::driver::sys;

use crate::check;

const PTX: &str = concat!(include_str!(concat!(env!("OUT_DIR"), "/gguf.ptx")), "\0");
pub(crate) const THREADS: u32 = 256;

/// VRAM of the first tensors of a group, stored as they are and coded (with tables), as
/// the driver's free-memory counter saw it.
#[derive(Clone, Copy, Debug, Default)]
pub struct Sample {
    pub native_bytes: u64,
    pub coded_bytes: u64,
    pub native_vram: u64,
    pub coded_vram: u64,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Measured {
    /// Tensors whose GPU output matched the original byte for byte: all of them, or an error.
    pub tensors: usize,
    pub decoded_bytes: u64,
    /// Kernel launches and the waits for them, without any copying.
    pub seconds: f64,
    pub sample: Sample,
    pub window_bytes: u64,
}

impl Measured {
    pub fn gb_per_s(&self) -> f64 {
        self.decoded_bytes as f64 / 1e9 / self.seconds.max(1e-9)
    }
}

/// [`Gpu::measure_low_bytes`]: decoding with coded low bytes, and with raw ones for scale.
#[derive(Clone, Copy, Debug, Default)]
pub struct LowBytes {
    /// `sample` counts both planes, stored as in `.amaf` against low-byte coded.
    pub coded: Measured,
    /// The same kernel over the same tensors reading the low bytes raw.
    pub raw_seconds: f64,
}

pub struct Gpu {
    module: sys::CUmodule,
}

/// Device memory, freed on drop.
pub(crate) struct Buf(pub(crate) u64);

impl Buf {
    pub(crate) fn alloc(bytes: usize) -> Result<Buf> {
        let mut p = 0;
        unsafe { check(sys::cuMemAlloc_v2(&mut p, bytes.max(4)), "cuMemAlloc")? };
        Ok(Buf(p))
    }

    pub(crate) fn upload(&self, at: usize, data: &[u8]) -> Result<()> {
        if data.is_empty() {
            return Ok(());
        }
        unsafe { check(sys::cuMemcpyHtoD_v2(self.0 + at as u64, data.as_ptr().cast(), data.len()), "cuMemcpyHtoD") }
    }

    pub(crate) fn holding(data: &[u8]) -> Result<Buf> {
        let b = Buf::alloc(data.len())?;
        b.upload(0, data)?;
        Ok(b)
    }

    pub(crate) fn download(&self, out: &mut [u8]) -> Result<()> {
        unsafe { check(sys::cuMemcpyDtoH_v2(out.as_mut_ptr().cast(), self.0, out.len()), "cuMemcpyDtoH") }
    }
}

impl Drop for Buf {
    fn drop(&mut self) {
        unsafe {
            sys::cuMemFree_v2(self.0);
        }
    }
}

fn free_vram() -> Result<u64> {
    let (mut free, mut total) = (0, 0);
    unsafe { check(sys::cuMemGetInfo_v2(&mut free, &mut total), "cuMemGetInfo")? };
    Ok(free as u64)
}

/// VRAM taken by one buffer holding `parts`, one after another.
fn vram_of(parts: &[&[u8]]) -> Result<u64> {
    let size = parts.iter().map(|p| p.len().next_multiple_of(16)).sum();
    let before = free_vram()?;
    let buf = Buf::alloc(size)?;
    let mut at = 0;
    for p in parts {
        buf.upload(at, p)?;
        at += p.len().next_multiple_of(16);
    }
    Ok(before.saturating_sub(free_vram()?))
}

/// How many leading chunks fit `limit` native bytes (at least one).
fn leading(tensors: &[&[u8]], limit: u64) -> usize {
    let mut sum = 0;
    tensors
        .iter()
        .take_while(|t| {
            sum += t.len() as u64;
            sum <= limit
        })
        .count()
        .max(1)
        .min(tensors.len())
}

fn words(w: &[u32]) -> &[u8] {
    bytemuck::cast_slice(w)
}

impl Gpu {
    /// Device 0, on this thread.
    pub fn new() -> Result<Gpu> {
        unsafe {
            check(sys::cuInit(0), "cuInit")?;
            let mut device = 0;
            check(sys::cuDeviceGet(&mut device, 0), "cuDeviceGet")?;
            let mut ctx = std::ptr::null_mut();
            check(sys::cuDevicePrimaryCtxRetain(&mut ctx, device), "cuDevicePrimaryCtxRetain")?;
            check(sys::cuCtxSetCurrent(ctx), "cuCtxSetCurrent")?;
            let mut module = std::ptr::null_mut();
            check(sys::cuModuleLoadData(&mut module, PTX.as_ptr().cast()), "cuModuleLoadData")?;
            Ok(Gpu { module })
        }
    }

    /// Launch and wait; returns the seconds it took.
    pub(crate) fn run(&self, name: &str, items: usize, params: &mut [*mut c_void]) -> Result<f64> {
        let cname = CString::new(name)?;
        unsafe {
            let mut f = std::ptr::null_mut();
            check(sys::cuModuleGetFunction(&mut f, self.module, cname.as_ptr()), "cuModuleGetFunction")?;
            let blocks = u32::try_from(items.div_ceil(THREADS as usize))?;
            let started = Instant::now();
            check(sys::cuLaunchKernel(f, blocks, 1, 1, THREADS, 1, 1, 0, std::ptr::null_mut(), params.as_mut_ptr(), std::ptr::null_mut()), name)?;
            check(sys::cuCtxSynchronize(), "cuCtxSynchronize")?;
            Ok(started.elapsed().as_secs_f64())
        }
    }

    /// Code `tensors` (native bytes of one kind) with shared tables, decode every one of
    /// them on the GPU and compare. Sample leading chunks up to `sample` bytes (at least one chunk).
    pub fn measure_blocks(&self, kind: Kind, tensors: &[&[u8]], sample: u64) -> Result<Measured> {
        let tables = Tables::build(kind, tensors)?.context("these tensors cannot be coded exactly")?;
        self.measure_coded(&tables, tensors, sample)
    }

    pub fn measure_rans(&self, kind: Kind, tensors: &[&[u8]], sample: u64, signed: bool) -> Result<Measured> {
        let tables = Tables::build_rans(kind, tensors, signed)?.context("unsupported rANS layout")?;
        self.measure_coded(&tables, tensors, sample)
    }

    fn measure_coded(&self, tables: &Tables, tensors: &[&[u8]], sample: u64) -> Result<Measured> {
        let kind = tables.kind;
        let name = match kind {
            Kind::Tq1 => "tq1_decode",
            Kind::Q2K => "q2k_decode",
            Kind::Q3K => "q3k_decode",
            Kind::Q4K => "q4k_decode",
            Kind::Q5K => "q5k_decode",
            Kind::Q6K => "q6k_decode",
            Kind::Q4_0 => "q4_0_decode",
            Kind::Q5_0 => "q5_0_decode",
            Kind::Q8_0 => "q8_0_decode",
            Kind::Half => "half_decode",
            Kind::Byte => "byte_decode",
        };
        let kernel = if tables.is_rans() { name.replace("_decode", "_rans") } else { name.to_owned() };
        let name = kernel.as_str();
        let stream_bytes = kind.stream_blocks() * kind.block_bytes();
        let mut stride = i32::try_from(kind.stream_blocks())?;
        let largest = tensors.iter().map(|t| t.len()).max().unwrap_or(0);
        let window_streams = (largest.min(WINDOW_BYTES as usize) / stream_bytes).max(1);
        let window_bytes = (window_streams * stream_bytes).min(largest);
        let table_buf = Buf::holding(words(&tables.words))?;
        let window = Buf::alloc(window_bytes)?;
        let mut back = vec![0u8; window_bytes];
        let mut m = Measured { window_bytes: window_bytes as u64, ..Measured::default() };
        let chunks: Vec<_> = tensors.iter().flat_map(|data| data.chunks(kind.chunk_bytes())).collect();
        let keep = leading(&chunks, sample);
        let mut kept: Vec<Coded> = Vec::with_capacity(keep);

        for (i, original) in chunks.iter().enumerate() {
            let c = tables.encode(original)?;
            let (data, offsets) = (Buf::holding(words(&c.words))?, Buf::holding(words(&c.offsets))?);
            let mut first = 0;
            while first < c.streams() {
                let count = window_streams.min(c.streams() - first);
                let (from, to) = (first * stream_bytes, original.len().min((first + count) * stream_bytes));
                let (mut t, mut w, mut o, mut out) = (table_buf.0, data.0, offsets.0, window.0);
                let (mut blocks, mut zeros, mut f, mut n) =
                    (i32::try_from(c.n_blocks)?, i32::try_from(tables.zeros)?, i32::try_from(first)?, i32::try_from(count)?);
                let mut params = [
                    (&raw mut t).cast(),
                    (&raw mut w).cast(),
                    (&raw mut o).cast(),
                    (&raw mut out).cast(),
                    (&raw mut blocks).cast(),
                    (&raw mut zeros).cast(),
                    (&raw mut f).cast(),
                    (&raw mut n).cast(),
                    (&raw mut stride).cast(),
                ];
                let threads = if kind == Kind::Tq1 { count * kind.stream_blocks() } else { count };
                if m.decoded_bytes == 0 {
                    self.run(name, threads, &mut params)?; // warm-up: not timed
                }
                m.seconds += self.run(name, threads, &mut params)?;
                window.download(&mut back[..to - from])?;
                ensure!(back[..to - from] == original[from..to], "{kind:?}: chunk {i} differs in streams {first}..{}", first + count);
                m.decoded_bytes += (to - from) as u64;
                first += count;
            }
            if i < keep {
                kept.push(c);
            }
        }
        drop((table_buf, window));

        m.tensors = tensors.len();
        let native = &chunks[..keep];
        let mut parts: Vec<&[u8]> = vec![words(&tables.words)];
        for c in &kept {
            parts.extend([words(&c.words), words(&c.offsets)]);
        }
        m.sample = Sample {
            native_bytes: native.iter().map(|t| t.len() as u64).sum(),
            coded_bytes: parts.iter().map(|p| p.len() as u64).sum(),
            native_vram: vram_of(native)?,
            coded_vram: vram_of(&parts)?,
        };
        Ok(m)
    }

    /// The same for one shared-dictionary group of F32 tensors.
    pub fn measure_dict(&self, tensors: &[&[u8]]) -> Result<Measured> {
        let d = shared_dict::encode(tensors)?.context("a dictionary does not pay off here")?;
        let largest = tensors.iter().map(|t| t.len()).max().unwrap_or(0);
        let dict = Buf::holding(words(&d.dict))?;
        let out = Buf::alloc(largest)?;
        let mut back = vec![0u8; largest];
        let mut m = Measured { window_bytes: largest as u64, ..Measured::default() };
        for (i, (packed, original)) in d.tensors.iter().zip(tensors).enumerate() {
            if packed.n == 0 {
                m.tensors += 1;
                continue;
            }
            let data = Buf::holding(words(&packed.words))?;
            let (mut table, mut w, mut o) = (dict.0, data.0, out.0);
            let (mut n, mut width) = (i64::try_from(packed.n)?, i32::from(d.bit_width));
            let mut params = [(&raw mut table).cast(), (&raw mut w).cast(), (&raw mut o).cast(), (&raw mut n).cast(), (&raw mut width).cast()];
            if m.decoded_bytes == 0 {
                self.run("dict_decode", packed.n, &mut params)?;
            }
            m.seconds += self.run("dict_decode", packed.n, &mut params)?;
            out.download(&mut back[..original.len()])?;
            ensure!(back[..original.len()] == **original, "shared_dict: tensor {i} differs");
            m.decoded_bytes += original.len() as u64;
            m.tensors += 1;
        }
        drop((dict, out));

        let mut parts: Vec<&[u8]> = vec![words(&d.dict)];
        parts.extend(d.tensors.iter().map(|t| words(&t.words)));
        m.sample = Sample {
            native_bytes: tensors.iter().map(|t| t.len() as u64).sum(),
            coded_bytes: parts.iter().map(|p| p.len() as u64).sum(),
            native_vram: vram_of(tensors)?,
            coded_vram: vram_of(&parts)?,
        };
        Ok(m)
    }

    /// Decode `.amaf` BF16 tensors on the GPU with their low bytes coded, compare with the
    /// container's own bytes, and measure VRAM on the first `sample` low bytes.
    pub fn measure_low_bytes(&self, file: &AmafFile, tensors: &[&TensorEntry], sample: u64) -> Result<LowBytes> {
        let mut r = LowBytes::default();
        let (mut kept, mut kept_lo) = (Vec::new(), 0u64);
        let mut warm = false;
        for t in tensors {
            let view = file.bf16_view(t)?.context("not stored with the BF16 codec")?;
            let cb = huffman::Codebook::from_lengths(view.lengths)?;
            let lut: &[u8] = bytemuck::cast_slice(&cb.lut);
            let bs = view.block_size as usize;
            // Chunk by chunk, so that a tensor of any size needs little host memory.
            lohi::for_each_chunk(&view, t.crc32, lohi::CHUNK_VALUES, |first, hi, lo| {
                let c: LoHi = lohi::encode(hi, lo, view.block_size)?;
                let offsets = &view.offsets[first..=first + hi.len().div_ceil(bs)];
                let (from, to) = (offsets[0] as usize, offsets[offsets.len() - 1] as usize);
                let mut stream = view.stream.get(from..to).context("bad stream offsets")?.to_vec();
                stream.push(0); // the kernel may look one word ahead
                let offsets: Vec<u32> = offsets.iter().map(|&o| o - from as u32).collect();
                let original: Vec<u8> = hi.iter().zip(lo).flat_map(|(&h, &l)| [l, h]).collect();
                let parts = [lut, words(&offsets), words(&stream), lo, words(&c.tables), words(&c.offsets), words(&c.stream), words(&c.raw)];
                let bufs = parts.iter().map(|p| Buf::holding(p)).collect::<Result<Vec<_>>>()?;
                let out = Buf::alloc(original.len())?;
                let mut back = vec![0u8; original.len()];
                for coded in [false, true] {
                    let mut p: Vec<u64> = bufs.iter().map(|b| b.0).collect();
                    if !coded {
                        p[4] = 0;
                    }
                    p.push(out.0);
                    let (mut n, mut block) = (i64::try_from(c.n)?, i32::try_from(view.block_size)?);
                    let items = c.n.div_ceil(bs);
                    let mut params: Vec<*mut c_void> = p.iter_mut().map(|x| (&raw mut *x).cast()).collect();
                    params.extend([(&raw mut n).cast::<c_void>(), (&raw mut block).cast()]);
                    if !warm {
                        self.run("lohi_decode", items, &mut params)?; // warm-up: not timed
                        warm = true;
                    }
                    let seconds = self.run("lohi_decode", items, &mut params)?;
                    out.download(&mut back)?;
                    ensure!(back == original, "{}: GPU output differs (coded low bytes: {coded})", t.name);
                    if coded {
                        r.coded.seconds += seconds;
                    } else {
                        r.raw_seconds += seconds;
                    }
                }
                r.coded.decoded_bytes += original.len() as u64;
                if kept.is_empty() || kept_lo + lo.len() as u64 <= sample {
                    kept_lo += lo.len() as u64;
                    let shared = [words(&offsets).to_vec(), words(&stream).to_vec()];
                    kept.push((shared, lo.to_vec(), c));
                }
                Ok(())
            })?;
            r.coded.tensors += 1;
        }

        let native: Vec<&[u8]> = kept.iter().flat_map(|(s, lo, _)| [&s[0][..], &s[1][..], lo]).collect();
        let coded: Vec<&[u8]> =
            kept.iter().flat_map(|(s, _, c)| [&s[0][..], &s[1][..], words(&c.tables), words(&c.offsets), words(&c.stream), words(&c.raw)]).collect();
        r.coded.sample = Sample {
            native_bytes: native.iter().map(|p| p.len() as u64).sum(),
            coded_bytes: coded.iter().map(|p| p.len() as u64).sum(),
            native_vram: vram_of(&native)?,
            coded_vram: vram_of(&coded)?,
        };
        Ok(r)
    }
}
