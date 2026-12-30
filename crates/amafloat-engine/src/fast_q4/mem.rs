//! Device/mapped-host buffer wrappers, matrix encoder, and KV sizing helpers.
use super::*;

/// Device or mapped host memory kept alive for the model's lifetime.
pub(super) enum Buf {
    Dev(CudaSlice<u8>),
    Host(Pinned, usize),
}

impl Buf {
    pub(super) fn len(&self) -> usize {
        match self {
            Buf::Dev(s) => s.len(),
            Buf::Host(_, n) => *n,
        }
    }

    pub(super) fn addr(&self, s: &Arc<CudaStream>) -> u64 {
        match self {
            Buf::Dev(b) => b.device_ptr(s).0,
            Buf::Host(p, _) => p.dev,
        }
    }

    /// Copy the bytes `r` to `out` (nothing may be writing them: `synchronize` first).
    pub(super) fn read(&self, s: &Arc<CudaStream>, r: std::ops::Range<usize>, out: &mut [u8]) -> Result<()> {
        match self {
            _ if r.is_empty() => {}
            Buf::Dev(b) => s.memcpy_dtoh(&b.slice(r), out)?,
            Buf::Host(p, n) => out.copy_from_slice(&p.bytes(*n)[r]),
        }
        Ok(())
    }

    /// Write `v` at byte `at` (nothing may be using the buffer).
    pub(super) fn write(&mut self, s: &Arc<CudaStream>, at: usize, v: &[u8]) -> Result<()> {
        match self {
            _ if v.is_empty() => {}
            Buf::Dev(b) => s.memcpy_htod(v, &mut b.slice_mut(at..at + v.len()))?,
            Buf::Host(p, n) => p.bytes_mut(*n)[at..at + v.len()].copy_from_slice(v),
        }
        Ok(())
    }
}

pub(super) struct Mem {
    pub(super) stream: Arc<CudaStream>,
    pub(super) keep: Vec<Buf>,
    pub(super) dev_bytes: usize,
    pub(super) host_bytes: usize,
}

impl Mem {
    pub(super) fn put(&mut self, b: &[u8], host: bool) -> Result<u64> {
        if host {
            let p = Pinned::from_bytes(b)?;
            let d = p.dev;
            self.host_bytes += b.len();
            self.keep.push(Buf::Host(p, b.len()));
            Ok(d)
        } else {
            let s = self.stream.clone_htod(if b.is_empty() { &[0u8][..] } else { b })?;
            let d = s.device_ptr(&self.stream).0;
            self.dev_bytes += b.len();
            self.keep.push(Buf::Dev(s));
            Ok(d)
        }
    }

    /// Several arrays in one allocation (256-byte aligned); their pointers.
    pub(super) fn pack(&mut self, parts: &[&[u8]], host: bool) -> Result<Vec<u64>> {
        let mut buf = Vec::new();
        let mut offs = Vec::with_capacity(parts.len());
        for p in parts {
            buf.resize(buf.len().next_multiple_of(256), 0);
            offs.push(buf.len() as u64);
            buf.extend_from_slice(p);
        }
        let base = self.put(&buf, host)?;
        Ok(offs.into_iter().map(|o| base + o).collect())
    }

    pub(super) fn u16s(&mut self, v: &[u16], host: bool) -> Result<u64> {
        self.put(bytemuck::cast_slice(v), host)
    }

    pub(super) fn f32s(&mut self, v: &[f32]) -> Result<u64> {
        self.put(bytemuck::cast_slice(v), false)
    }

    /// Zeroed state; returns (pointer, index for `reset`).
    pub(super) fn zeros(&mut self, bytes: usize, host: bool) -> Result<(u64, usize)> {
        let p = if host {
            self.put(&vec![0u8; bytes], true)?
        } else {
            let s = self.stream.alloc_zeros::<u8>(bytes.max(1))?;
            let d = s.device_ptr(&self.stream).0;
            self.dev_bytes += bytes;
            self.keep.push(Buf::Dev(s));
            d
        };
        Ok((p, self.keep.len() - 1))
    }
}

/// Weights as the kernels take them: BF16 rows or Huffman-coded (`struct HMat`).
pub(super) struct Enc {
    pub(super) hz: bool,
    /// Warps of the megakernel grid (slice counts).
    pub(super) nw: usize,
    /// Huffman matrices by descriptor: (slices, rows, K, split-K layout), for prefill.
    pub(super) info: RefCell<HashMap<u64, HzInfo>>,
}

/// A Huffman matrix as pf_dequant takes it: slices, rows, K, split-K layout.
pub(super) type HzInfo = (usize, usize, usize, bool);

impl Enc {
    pub(super) fn slices(&self, n: usize) -> usize {
        let g = n / HZ_ROWS;
        (self.nw * ((g as f64 / (self.nw * 16) as f64).round() as usize).max(1)).min(g)
    }

    /// Huffman layout of `[n, k]` with `slices` slices (`every`: embedding row offsets).
    pub(super) fn encode(v: &[u16], n: usize, k: usize, slices: usize, every: usize) -> Result<(amafloat_core::hgemv::HgemvLayout, Vec<u16>)> {
        ensure!(k.is_multiple_of(256), "qwen4 --hz needs K % 256 == 0 (got {k})");
        amafloat_core::hgemv::encode_with_offsets(v, n, k, HZ_ROWS, slices, HZ_LB, every)
    }

    /// Upload a layout; `host`: its stream and low bytes in mapped host memory.
    pub(super) fn desc(mem: &mut Mem, l: &amafloat_core::hgemv::HgemvLayout, go: &[u16], n: usize, host: bool) -> Result<[u64; 6]> {
        let st = mem.put(bytemuck::cast_slice(&l.stream), host)?;
        let off = mem.put(bytemuck::cast_slice(&l.slice_off), false)?;
        let lo = mem.put(&l.lo, host)?;
        let lut = mem.u16s(&l.lut, false)?;
        let goff = if go.is_empty() { 0 } else { mem.u16s(go, false)? };
        Ok([st, off, lo, lut, l.slices as u64 | (n as u64) << 32, goff])
    }

    /// Split-K slices for a GEMV with too few row groups to occupy the grid (as
    /// `fast::split_slices`), 0 = none.
    pub(super) fn split(&self, n: usize, k: usize) -> usize {
        let (g, nu) = (n / HZ_ROWS, k / 256);
        if !k.is_multiple_of(256) || g * 2 >= self.nw || g > 4096 || nu + 1 > 64 {
            return 0;
        }
        self.nw.min(g * nu / 2).max(g)
    }

    /// A split-K matrix (`split` slices): the BF16 data or its HMat descriptor.
    pub(super) fn mat_split(&self, mem: &mut Mem, mut v: Vec<u16>, k: usize, sp: usize) -> Result<u64> {
        pad4(&mut v, k);
        let n = v.len() / k;
        if !self.hz {
            return mem.u16s(&v, false);
        }
        let l = amafloat_core::hgemv::encode_split(&v, n, k, HZ_ROWS, sp, HZ_LB)?;
        let d = Self::desc(mem, &l, &[], n, false)?;
        let p = mem.put(bytemuck::cast_slice(&d), false)?;
        self.info.borrow_mut().insert(p, (l.slices, n, k, true));
        Ok(p)
    }

    /// One `[n, k]` matrix with `slices` slices: the BF16 data or its HMat descriptor.
    pub(super) fn mat_slices(&self, mem: &mut Mem, v: &[u16], n: usize, k: usize, slices: usize) -> Result<u64> {
        if !self.hz {
            return mem.u16s(v, false);
        }
        let (l, _) = Self::encode(v, n, k, slices, 0)?;
        let d = Self::desc(mem, &l, &[], n, false)?;
        let p = mem.put(bytemuck::cast_slice(&d), false)?;
        self.info.borrow_mut().insert(p, (l.slices, n, k, false));
        Ok(p)
    }

    /// One matrix: the BF16 data or its HMat descriptor (`host`: in mapped host memory).
    pub(super) fn mat_in(&self, mem: &mut Mem, mut v: Vec<u16>, k: usize, embed: bool, host: bool) -> Result<u64> {
        pad4(&mut v, k);
        let n = v.len() / k;
        if !self.hz {
            return mem.u16s(&v, host);
        }
        let (l, go) = Self::encode(&v, n, k, self.slices(n), if embed { HZ_EVERY } else { 0 })?;
        let d = Self::desc(mem, &l, &go, n, host)?;
        let p = mem.put(bytemuck::cast_slice(&d), false)?;
        self.info.borrow_mut().insert(p, (l.slices, n, k, false));
        Ok(p)
    }

    /// One matrix (as `mat`) and its first `top` rows (a multiple of `HZ_ROWS`) as a matrix of
    /// their own on the same data.
    pub(super) fn mat_top(&self, mem: &mut Mem, mut v: Vec<u16>, k: usize, top: usize) -> Result<(u64, u64)> {
        pad4(&mut v, k);
        let n = v.len() / k;
        if !self.hz {
            let p = mem.u16s(&v, false)?;
            return Ok((p, p));
        }
        // A slice per row group: the first slices are the first rows, whatever the row count.
        let (l, _) = Self::encode(&v, n, k, n / HZ_ROWS, 0)?;
        let d = Self::desc(mem, &l, &[], n, false)?;
        let mut t = d;
        t[4] = (top / HZ_ROWS) as u64 | (top as u64) << 32;
        let p = mem.put(bytemuck::cast_slice(&d), false)?;
        self.info.borrow_mut().insert(p, (l.slices, n, k, false));
        Ok((p, mem.put(bytemuck::cast_slice(&t), false)?))
    }

    /// One matrix: the BF16 data or its HMat descriptor.
    pub(super) fn mat(&self, mem: &mut Mem, v: Vec<u16>, k: usize, embed: bool) -> Result<u64> {
        self.mat_in(mem, v, k, embed, false)
    }
}

pub(super) fn rm(w: &mut HashMap<String, RawTensor>, n: &str) -> Result<RawTensor> {
    w.remove(n).with_context(|| format!("missing tensor {n}"))
}

/// Zero rows up to a multiple of `HZ_ROWS`.
pub(super) fn pad4(v: &mut Vec<u16>, k: usize) {
    let n = v.len() / k;
    v.resize(n.next_multiple_of(HZ_ROWS) * k, 0);
}

/// Zero-centred norm weights `1 + w`, repeated to `len`.
pub(super) fn w1p(w: &[f32], len: usize) -> Vec<f32> {
    w.iter().cycle().take(len).map(|x| 1.0 + x).collect()
}

/// Bytes of a layer's K (or V) cache of `maxt` rows per head.
pub(super) fn kv_bytes_of(c: &Config, maxt: usize, kvz: bool) -> usize {
    c.num_key_value_heads * maxt * if kvz { c.head_dim * 3 / 2 + 8 } else { c.head_dim * 2 }
}

