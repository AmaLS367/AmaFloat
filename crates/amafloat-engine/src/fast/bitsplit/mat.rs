//! Weight splitting, ring buffers, PLE file streaming, and GPU bit-joining.
use super::*;

/// A matrix cut into VRAM and host bits. `hz.desc` (struct HMat of the `_bs` builds) names it in
/// the op tables.
pub(in crate::fast) struct SplitMat {
    pub hz: HzMat,
    /// Bits: one more mantissa bit per weight. Grid: the steps of the rows.
    pub(super) _ext: CudaSlice<u8>,
    pub(super) _roff: Option<CudaSlice<u32>>,
    pub(super) low: Pinned,
    pub(super) low_len: usize,
    /// Grid: first word of each row in `low`, and the end (then `Grid::slice_starts`). Else rows of
    /// one size.
    pub(super) rows: Vec<u32>,
}

impl SplitMat {
    pub fn new(stream: &Arc<CudaStream>, mut v: Vec<u16>, k: usize, rows: bool, lay: MatLayout, mode: SplitMode) -> Result<Self> {
        ensure!(k >= 256 && k.is_multiple_of(8), "--bit-split needs K >= 256 and K % 8 == 0 (got {k})");
        let n = v.len() / k;
        ensure!(n.is_multiple_of(HZ_ROWS), "--bit-split: {n} rows are not a multiple of {HZ_ROWS}");
        let sp = if rows { 0 } else { split_slices(n, k, lay.nw, lay.split) };
        let slices = if sp > 0 { sp } else { lay.slices_for(n, k) };
        let every = if rows { HZ_EVERY } else { 0 };
        // The Huffman streams; per weight: raw bits, more bits (Bits) or steps (Grid), host bits.
        let (l, go, top, ext, low, low_len, row_off) = match mode {
            SplitMode::Bits(bits) => {
                let (l, go) = if sp > 0 {
                    (hgemv2::encode_split(&v, n, k, sp)?, Vec::new())
                } else {
                    hgemv2::encode_with_offsets(&v, n, k, slices, hgemv2::Alpha::Hi, 8, 1, every)?
                };
                drop(v);
                let p = planes::split(&l.lo, bits)?;
                (l, go, p.top, p.ext, Pinned::from_bytes(&p.low)?, p.low.len(), Vec::new())
            }
            SplitMode::Grid { step } => {
                let mut g = gridsplit::split(&mut v, n, k, step)?;
                let len = g.lengths[..].try_into().context("256 code lengths")?;
                let (l, go) = hgemv2::encode_symbols(&v, n, k, slices, &len, gridsplit::LB, every, sp > 0)?;
                let starts = if sp > 0 { g.slice_starts(&v, slices) } else { Vec::new() };
                drop(v);
                let bytes = g.corr_bytes() + gridsplit::PAD_WORDS * 4;
                check_host_ram(bytes)?;
                let mut parts = Vec::with_capacity(g.corr.len() + 1);
                let mut at = 0;
                for c in &g.corr {
                    parts.push((at, bytemuck::cast_slice(c)));
                    at += c.len() * 4;
                }
                parts.push((at, &[0; gridsplit::PAD_WORDS * 4][..]));
                let low = Pinned::from_parts(&parts)?;
                drop(parts);
                g.off.extend(starts);
                (l, go, g.raw, g.step, low, bytes, g.off)
            }
        };
        let up = |b: &[u8]| -> Result<CudaSlice<u8>> { Ok(if b.is_empty() { stream.alloc_zeros(1)? } else { stream.clone_htod(b)? }) };
        let (st, off, lut) = (stream.clone_htod(&l.stream)?, stream.clone_htod(&l.meta())?, stream.clone_htod(&l.lut_u16_rev())?);
        let (top, ext, ext_len) = (up(&top)?, up(&ext)?, ext.len());
        let roff = if row_off.is_empty() { None } else { Some(stream.clone_htod(&row_off)?) };
        let goff = if rows { Some(stream.clone_htod(&go)?) } else { None };
        let desc = [
            st.device_ptr(stream).0,
            off.device_ptr(stream).0,
            top.device_ptr(stream).0,
            lut.device_ptr(stream).0,
            slices as u64 | (n as u64) << 32,
            goff.as_ref().map_or(0, |g| g.device_ptr(stream).0),
            ext.device_ptr(stream).0,
            roff.as_ref().map_or(0, |r| r.device_ptr(stream).0),
        ];
        // Everything this matrix holds in VRAM: planes or raw bits and steps, stream with guard
        // words, slice table, Huffman table, row offsets, descriptor.
        let bytes = (st.len() + off.len() + row_off.len()) * 4 + top.len() + ext_len + (lut.len() + go.len()) * 2 + std::mem::size_of_val(&desc);
        Ok(Self {
            hz: HzMat {
                bytes,
                desc: stream.clone_htod(&desc)?,
                _stream: Some(st),
                _off: off,
                _lo: Some(top),
                _pin: None,
                _lut: lut,
                _goff: goff,
                slices,
                n,
                k,
                split: sp > 0,
            },
            _ext: ext,
            _roff: roff,
            low,
            low_len,
            rows: row_off,
        })
    }

    pub(super) fn part(&self, s: &CudaStream, r0: usize, r1: usize) -> Part {
        let h = &self.hz;
        let (at, low_len) = if self.rows.is_empty() {
            let row = self.low_len / h.n;
            (r0 * row, (r1 - r0) * row)
        } else {
            (self.rows[r0] as usize * 4, (self.rows[r1] as usize - self.rows[r0] as usize + gridsplit::PAD_WORDS) * 4)
        };
        // Slices holding the rows: whole matrices with split-K, else slice i starts at row group
        // i * groups / slices.
        let first = |i: usize| i * (h.n / HZ_ROWS) / h.slices * HZ_ROWS;
        let (s0, s1) = if h.split {
            (0, h.slices)
        } else {
            let s0 = (0..h.slices).rev().find(|&i| first(i) <= r0).unwrap_or(0);
            (s0, (s0 + 1..h.slices).find(|&i| first(i) >= r1).unwrap_or(h.slices))
        };
        Part {
            desc: h.desc.device_ptr(s).0,
            k: h.k,
            split: h.split,
            host: self.low.host_ptr() as usize + at,
            low_len,
            low_at: 0,
            w_at: 0,
            rows: (r0, r1),
            slices: (s0, s1),
        }
    }
}

/// Rows of a matrix to join.
#[derive(Clone, Copy)]
pub(in crate::fast) struct Part {
    pub(super) desc: u64,
    pub(super) k: usize,
    pub(super) split: bool,
    /// Host bits of the rows, and their place in the staging buffer.
    pub(super) host: usize,
    pub(super) low_len: usize,
    pub(super) low_at: usize,
    /// Offset of the BF16 rows in the scratch buffer, bytes.
    pub(super) w_at: usize,
    pub(super) rows: (usize, usize),
    pub(super) slices: (usize, usize),
}

/// Places the conv rings of a check's DeltaNet ops. An op writes the ring after each of its `t`
/// tokens to consecutive slots, and only the last one counts: the layer's next group reads it.
/// Slots are handed out from the top down, so the rings nobody reads land in slots not in use yet.
#[derive(Clone)]
pub(super) struct Rings {
    pub(super) base: u64,
    pub(super) size: u64,
    /// Slots not handed out.
    pub(super) top: u64,
    pub(super) t: u64,
    /// The layer's (state's) last ring.
    pub(super) last: HashMap<u64, u64>,
}

impl Rings {
    /// For the ops in the order they run.
    pub(super) fn place(&mut self, o: &mut Op) {
        self.top -= 1;
        if let Some(r) = self.last.insert(o.w, self.base + self.top * self.size) {
            o.p[0] = r;
        }
        o.s[1] = self.base + (self.top + 1 - self.t) * self.size;
    }
}

pub(super) struct Chunk {
    pub(super) parts: Vec<Part>,
    /// Bytes in the staging buffer.
    pub(super) low_len: usize,
}

/// An op of a check, from the verify build's table: its index there; a GEMV's place in the scratch
/// buffer, first row and rows.
pub(super) type Planned = (usize, usize, usize, usize);


/// Gemma's per-layer embedding table left in its file (4.5 GB in E2B), read a token's row at a
/// time into page-locked memory.
pub(in crate::fast) struct PleFile {
    pub(super) table: RawTensor,
    pub(super) row: usize,
    /// Row index of the draft's lookups.
    pub zero: CudaSlice<u32>,
}

impl PleFile {
    pub fn new(t: &RawTensor, s: &Arc<CudaStream>) -> Result<Self> {
        ensure!(
            !matches!(t.file, Some(crate::loader::Lazy::Amaf(..))),
            "--bit-split: Gemma 4 needs .safetensors weights (it reads single rows of the per-layer embedding from the file)"
        );
        let table = RawTensor { dtype: t.dtype.clone(), shape: t.shape.clone(), bytes: crate::loader::Bytes::Owned(Vec::new()), file: t.file.clone() };
        Ok(Self { table, row: t.shape[1] * 2, zero: s.alloc_zeros(1)? })
    }

    /// A buffer for `n` tokens' rows.
    pub fn rows(&self, n: usize) -> Result<Pinned> {
        Pinned::from_bytes(&vec![0u8; n * self.row])
    }

    /// The rows of `ids` into a buffer of `cap` `rows`, from row `at` on. No launched work may
    /// still read them.
    pub(super) fn fill(&self, ids: &[u32], at: usize, cap: usize, dst: &mut Pinned) -> Result<()> {
        let end = at + ids.len();
        ensure!(end <= cap, "bit split: {end} per-layer rows, room for {cap}");
        for (d, &t) in dst.bytes_mut(end * self.row)[at * self.row..].chunks_exact_mut(self.row).zip(ids) {
            ensure!((t as usize) < self.table.shape[0], "token {t} out of range");
            self.table.read_range(t as usize * self.row, d)?;
        }
        Ok(())
    }
}


impl SplitMat {
    /// Page-locked host RAM.
    pub fn host_bytes(&self) -> usize {
        self.low_len
    }

    pub fn whole(&self, s: &CudaStream) -> Part {
        self.part(s, 0, self.hz.n)
    }
}

impl Part {
    pub fn shape(&self) -> (usize, usize) {
        (self.rows.1 - self.rows.0, self.k)
    }
}

/// Refuse to pin host RAM the machine does not have.
pub(in crate::fast) fn check_host_ram(need: usize) -> Result<()> {
    if let Some(free) = offload::available_ram() {
        let gib = |b: usize| b as f64 / (1u64 << 30) as f64;
        ensure!(
            need + HOST_RESERVE <= free,
            "--bit-split: {:.1} GiB of page-locked host RAM needed, {:.1} GiB available ({:.0} GiB stay free)",
            gib(need),
            gib(free),
            gib(HOST_RESERVE)
        );
    }
    Ok(())
}

pub(super) fn copy_low(s: &Arc<CudaStream>, parts: &[Part], dst: &mut CudaSlice<u8>) -> Result<CudaEvent> {
    s.context().bind_to_thread()?;
    let len = dst.len();
    let d = dst.device_ptr(s).0;
    for p in parts {
        ensure!(p.low_at + p.low_len <= len, "bit split: staging buffer too small");
        // SAFETY: page-locked source of low_len bytes that lives as long as the model, never
        // written after loading; destination range checked above.
        unsafe { cu::cuMemcpyHtoDAsync_v2(d + p.low_at as u64, p.host as *const _, p.low_len, s.cu_stream()).result()? };
    }
    Ok(s.record_event(None)?)
}

pub(super) fn join(s: &Arc<CudaStream>, f: &CudaFunction, p: &Part, low: u64, w: u64) -> Result<()> {
    let threads = ((p.slices.1 - p.slices.0) * 32 * HZ_ROWS) as u32;
    let (k, split, s0, r0, r1) = (p.k as i32, p.split as i32, p.slices.0 as i32, p.rows.0 as i64, p.rows.1 as i64);
    let cfg = LaunchConfig { grid_dim: (threads.div_ceil(128), 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
    // SAFETY: bs_join(mp, K, split, W, low, s0, r0, r1); W and low hold the part's rows.
    unsafe { s.launch_builder(f).arg(&p.desc).arg(&k).arg(&split).arg(&w).arg(&low).arg(&s0).arg(&r0).arg(&r1).launch(cfg)? };
    Ok(())
}

pub(super) fn embed_rows(s: &Arc<CudaStream>, (f, smem): (&CudaFunction, u32), m: &SplitMat, k: usize, toks: u64, n: usize, out: u64) -> Result<()> {
    let (desc, k, low) = (m.hz.desc.device_ptr(s).0, k as i32, m.low.dev);
    let cfg = LaunchConfig { grid_dim: (n as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: smem };
    // SAFETY: bs_embed(mp, K, toks, low, out): n ids, n rows of K values.
    unsafe { s.launch_builder(f).arg(&desc).arg(&k).arg(&toks).arg(&low).arg(&out).launch(cfg)? };
    Ok(())
}
