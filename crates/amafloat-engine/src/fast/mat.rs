//! Weight matrix representations in VRAM (BF16, Huffman, 8-bit) and pinned host buffers.
use super::*;

/// A weight matrix in VRAM: BF16, Huffman BF16 (megakernel), plain 8-bit, or Huffman 8-bit.
pub(super) enum Mat {
    Bf(CudaSlice<u16>),
    /// Of a layer a looped model visits repeatedly; `true` in its first visit.
    Shared(Arc<Mat>, bool),
    Hz(HzMat),
    U8(U8Mat),
    Hz8(Hz8Mat),
    /// BF16 in host RAM, read over PCIe (`--offload`).
    Host(offload::HostMat),
    /// In host RAM, multiplied by the CPU (`--offload-mode cpu | cpu-hz`).
    Cpu(Arc<offload::CpuMat>),
    /// High bits in VRAM, low ones in host RAM (`--bit-split`).
    Split(Box<bitsplit::SplitMat>),
}

/// Device copy of an `HgemvLayout`; `desc` is `struct HMat` of mega.cu.
pub(super) struct HzMat {
    pub(super) _stream: Option<CudaSlice<u32>>,
    pub(super) _off: CudaSlice<u32>,
    pub(super) _lo: Option<CudaSlice<u8>>,
    /// `--offload`: the stream and the low bytes, in mapped host memory.
    pub(super) _pin: Option<Pinned>,
    pub(super) _lut: CudaSlice<u16>,
    pub(super) _goff: Option<CudaSlice<u16>>,
    /// Slices (v2: `off` has 2 entries per slice).
    pub(super) slices: usize,
    pub(super) desc: CudaSlice<u64>,
    pub(super) bytes: usize,
    /// Rows (incl. padding), K and split layout: for the prefill dequant.
    pub(super) n: usize,
    pub(super) k: usize,
    pub(super) split: bool,
}

/// Plain 8-bit matrix in VRAM (`FP8 E4M3` / `FP8 E5M2` / `INT8` / `UINT8`) with per-row scales.
pub(super) struct U8Mat {
    pub(super) data: CudaSlice<u8>,
    pub(super) val_lut: CudaSlice<f32>,
    pub(super) scale: CudaSlice<f32>,
    pub(super) slices: i32,
    pub(super) bytes: usize,
}

/// Compressed 8-bit matrix in VRAM (`Hgemv8Layout`, dynamic `lb = 8` or `12`).
pub(super) struct Hz8Mat {
    pub(super) stream: CudaSlice<u32>,
    pub(super) off: CudaSlice<u32>,
    pub(super) lut: CudaSlice<u16>,
    pub(super) val_lut: CudaSlice<f32>,
    pub(super) scale: CudaSlice<f32>,
    pub(super) goff: Option<CudaSlice<u16>>,
    pub(super) slices: i32,
    pub(super) lb: u32,
    pub(super) bytes: usize,
}

impl Mat {
    pub(super) fn bf(&self) -> Result<&CudaSlice<u16>> {
        match self {
            Mat::Bf(w) => Ok(w),
            Mat::Shared(m, _) => m.bf(),
            Mat::Hz(_) => anyhow::bail!("compressed BF16 weights run only in the megakernel"),
            Mat::Host(_) | Mat::Cpu(_) => anyhow::bail!("offloaded layers run only in the megakernel"),
            Mat::Split(_) => anyhow::bail!("bit-split weights run only in the megakernel"),
            Mat::U8(_) | Mat::Hz8(_) => anyhow::bail!("8-bit matrix cannot be used as BF16"),
        }
    }

    pub(super) fn is_u8(&self) -> bool {
        match self {
            Mat::Shared(m, _) => m.is_u8(),
            _ => matches!(self, Mat::U8(_) | Mat::Hz8(_)),
        }
    }

    /// The matrix itself, through `Shared`.
    pub(super) fn inner(&self) -> &Mat {
        match self {
            Mat::Shared(m, _) => m.inner(),
            m => m,
        }
    }

    /// Kernel argument: the BF16 data, or the HMat descriptor.
    pub(super) fn ptr(&self, s: &CudaStream) -> u64 {
        match self {
            Mat::Bf(w) => w.device_ptr(s).0,
            Mat::Shared(m, _) => m.ptr(s),
            Mat::Hz(h) => h.desc.device_ptr(s).0,
            Mat::U8(u) => u.data.device_ptr(s).0,
            Mat::Hz8(h) => h.stream.device_ptr(s).0,
            Mat::Host(h) => h.pin.dev,
            Mat::Cpu(c) => c.id(),
            Mat::Split(m) => m.hz.desc.device_ptr(s).0,
        }
    }

    pub(super) fn bytes(&self) -> usize {
        match self {
            Mat::Bf(w) => w.len() * 2,
            Mat::Shared(m, first) => {
                if *first {
                    m.bytes()
                } else {
                    0
                }
            }
            Mat::Hz(h) => h.bytes,
            Mat::U8(u) => u.bytes,
            Mat::Hz8(h) => h.bytes,
            Mat::Host(h) => h.n * h.k * 2,
            Mat::Cpu(c) => c.bytes(),
            Mat::Split(m) => m.hz.bytes,
        }
    }
}

/// How this model's BF16 matrices go to VRAM.
#[derive(Clone, Copy)]
pub(super) struct MatLayout {
    pub(super) hz: bool,
    pub(super) hz2: bool,
    pub(super) compact: bool,
    pub(super) nw: usize,
    pub(super) gps: usize,
    pub(super) split: usize,
    /// Where the matrices go (None: VRAM).
    pub(super) host: Option<OffloadMode>,
    /// `--bit-split`: what stays in VRAM.
    pub(super) bits: Option<SplitMode>,
}

impl MatLayout {
    pub(super) fn slices_for(self, n: usize, k: usize) -> usize {
        let g_cnt = n / HZ_ROWS;
        let want = (self.nw * ((g_cnt as f64 / (self.nw * self.gps) as f64).round() as usize).max(1)).min(g_cnt);
        amafloat_core::hgemv::best_slices(n, k, HZ_ROWS, want, self.nw)
    }

    /// A BF16 matrix (row-major, K = kd) as uploaded: BF16, or Huffman-coded under --hz
    /// (`rows`: with row offsets for embedding lookups).
    pub(super) fn upload(self, stream: &Arc<CudaStream>, v: Vec<u16>, kd: usize, rows: bool) -> Result<(Mat, usize)> {
        let Self { hz, hz2, compact, nw, split, host, .. } = self;
        let n = v.len() / kd;
        if let Some(bits) = self.bits {
            return Ok((Mat::Split(Box::new(bitsplit::SplitMat::new(stream, v, kd, rows, self, bits)?)), n));
        }
        let host = host.filter(|_| !rows && !offload::keep_in_vram(v.len()));
        if let Some(mode) = host.filter(|&m| !hz || m != OffloadMode::Pcie) {
            return Ok((offload::host_mat(v, kd, mode)?, n));
        }
        if !hz {
            return Ok((Mat::Bf(stream.clone_htod(&v)?), n));
        }
        ensure!(kd >= 256, "--hz needs K >= 256 (got {kd})");
        let sp = if rows { 0 } else { split_slices(n, kd, nw, split) };
        let slices = if sp > 0 { sp } else { self.slices_for(n, kd) };
        let every = if rows { HZ_EVERY } else { 0 };
        let (st, off, lo, lut, go) = if hz2 {
            use amafloat_core::hgemv2;
            let (l, go) = if sp > 0 {
                (hgemv2::encode_split(&v, n, kd, sp)?, Vec::new())
            } else {
                hgemv2::encode_with_offsets(&v, n, kd, slices, hgemv2::Alpha::Hi, 8, 1, every)?
            };
            let mut meta = l.meta();
            let go = if compact && let Some(packed) = hgemv2::pack_anchors(&go) {
                if std::env::var_os("AMAF_HZ_STATS").is_some() {
                    eprintln!("HZ2 packed anchors: {} bytes", packed.len() * 2);
                }
                for m in meta.as_chunks_mut::<2>().0 {
                    m[1] |= hgemv2::PACKED_ANCHORS;
                }
                packed
            } else {
                go
            };
            let lut = stream.clone_htod(&l.lut_u16_rev())?;
            (l.stream, stream.clone_htod(&meta)?, l.lo, lut, go)
        } else {
            use amafloat_core::hgemv;
            let (l, go) = if sp > 0 {
                (hgemv::encode_split(&v, n, kd, HZ_ROWS, sp, HZ_LB)?, Vec::new())
            } else {
                hgemv::encode_with_offsets(&v, n, kd, HZ_ROWS, slices, HZ_LB, every)?
            };
            (l.stream, stream.clone_htod(&l.slice_off)?, l.lo, stream.clone_htod(&l.lut)?, go)
        };
        let goff = if rows { Some(stream.clone_htod(&go)?) } else { None };
        let words: &[u8] = bytemuck::cast_slice(&st);
        let (st_d, lo_d, pin) = if host.is_some() {
            let at = words.len().next_multiple_of(256);
            let pin = Pinned::from_parts(&[(0, words), (at, &lo)])?;
            (None, None, Some((pin, at as u64)))
        } else {
            (Some(stream.clone_htod(&st)?), Some(stream.clone_htod(&lo)?), None)
        };
        let desc = [
            pin.as_ref().map_or_else(|| st_d.as_ref().unwrap().device_ptr(stream).0, |(p, _)| p.dev),
            off.device_ptr(stream).0,
            pin.as_ref().map_or_else(|| lo_d.as_ref().unwrap().device_ptr(stream).0, |(p, at)| p.dev + at),
            lut.device_ptr(stream).0,
            slices as u64 | (n as u64) << 32,
            goff.as_ref().map_or(0, |g| g.device_ptr(stream).0),
        ];
        // Count device payload including guard words, packed metadata and descriptor.
        let bytes = (st.len() + off.len()) * 4 + lo.len() + (lut.len() + go.len()) * 2 + std::mem::size_of_val(&desc);
        Ok((
            Mat::Hz(HzMat {
                bytes,
                desc: stream.clone_htod(&desc)?,
                _stream: st_d,
                _off: off,
                _lo: lo_d,
                _pin: pin.map(|p| p.0),
                _lut: lut,
                _goff: goff,
                slices,
                n,
                k: kd,
                split: sp > 0,
            }),
            n,
        ))
    }
}

/// A Huffman-coded matrix (v2 layout) for the kernels of a draft model.
pub(crate) struct HzWeights {
    _mat: Mat,
    /// `struct HMat` on the device, split-K slices (0: whole row groups).
    pub(crate) desc: u64,
    pub(crate) sp: usize,
}

impl HzWeights {
    /// `v`: BF16 rows of `k` values; `sms`: the GPU's SM count.
    pub(crate) fn new(s: &Arc<CudaStream>, v: Vec<u16>, k: usize, sms: u32) -> Result<Self> {
        let lay = MatLayout { hz: true, hz2: true, compact: false, nw: sms as usize * 16, gps: 16, split: 1, host: None, bits: None };
        let (mat, _) = lay.upload(s, v, k, false)?;
        let Mat::Hz(m) = &mat else { anyhow::bail!("not compressed") };
        let (desc, sp) = (m.desc.device_ptr(s).0, if m.split { m.slices } else { 0 });
        Ok(Self { _mat: mat, desc, sp })
    }
}

/// Page-locked host buffer, mapped into the device address space.
pub(crate) struct Pinned {
    pub(super) host: *mut std::ffi::c_void,
    pub(crate) dev: u64,
}

// SAFETY: an owned allocation, written only through `&mut self`; the driver frees it on any thread.
unsafe impl Send for Pinned {}
// SAFETY: as above.
unsafe impl Sync for Pinned {}

impl Pinned {
    /// A copy of `b`.
    pub(crate) fn from_bytes(b: &[u8]) -> Result<Self> {
        Self::from_parts(&[(0, b)])
    }

    /// `len` zero bytes.
    pub(crate) fn zeroed(len: usize) -> Result<Self> {
        let mut me = Self::from_parts(&[(len, &[])])?;
        me.bytes_mut(len).fill(0);
        Ok(me)
    }

    /// Copies of byte ranges at ascending offsets, the last one ending the buffer.
    pub(crate) fn from_parts(parts: &[(usize, &[u8])]) -> Result<Self> {
        let len = parts.iter().map(|(at, b)| at + b.len()).max().unwrap_or(0);
        let mut host = std::ptr::null_mut();
        // SAFETY: plain driver calls; the context is current (bound by the caller).
        unsafe { cu::cuMemHostAlloc(&mut host, len.max(1), cu::CU_MEMHOSTALLOC_DEVICEMAP).result()? };
        let mut me = Self { host, dev: 0 };
        for (at, b) in parts {
            // SAFETY: host points to len >= at + b.len() writable bytes we own.
            unsafe { std::ptr::copy_nonoverlapping(b.as_ptr(), (host as *mut u8).add(*at), b.len()) };
        }
        let mut dev = 0;
        // SAFETY: host was allocated with DEVICEMAP.
        unsafe { cu::cuMemHostGetDevicePointer_v2(&mut dev, host, 0).result()? };
        me.dev = dev;
        Ok(me)
    }

    /// The host address (source of async copies: page-locked).
    pub(crate) fn host_ptr(&self) -> *mut std::ffi::c_void {
        self.host
    }

    /// The host bytes.
    pub(crate) fn bytes(&self, len: usize) -> &[u8] {
        // SAFETY: as `bytes_mut`.
        unsafe { std::slice::from_raw_parts(self.host as *const u8, len) }
    }

    pub(crate) fn bytes_mut(&mut self, len: usize) -> &mut [u8] {
        // SAFETY: the caller passes the allocation's length.
        unsafe { std::slice::from_raw_parts_mut(self.host as *mut u8, len) }
    }

    /// A tensor's `len` bytes (read straight from its file when lazily loaded).
    pub(super) fn from_tensor(t: &RawTensor, len: usize) -> Result<Self> {
        let mut host = std::ptr::null_mut();
        // SAFETY: plain driver calls; the context is current (bound by the caller).
        unsafe {
            cu::cuMemHostAlloc(&mut host, len, cu::CU_MEMHOSTALLOC_DEVICEMAP).result()?;
        }
        let mut me = Self { host, dev: 0 }; // frees the buffer on early return
        // SAFETY: host points to len writable bytes we own.
        let dst = unsafe { std::slice::from_raw_parts_mut(host as *mut u8, len) };
        t.read_into(dst)?;
        let mut dev = 0;
        // SAFETY: host was allocated with DEVICEMAP.
        unsafe { cu::cuMemHostGetDevicePointer_v2(&mut dev, host, 0).result()? };
        me.dev = dev;
        Ok(me)
    }
}

impl Drop for Pinned {
    fn drop(&mut self) {
        // SAFETY: allocated by cuMemHostAlloc, freed once.
        unsafe {
            let _ = cu::cuMemFreeHost(self.host);
        }
    }
}
