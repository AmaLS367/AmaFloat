//! Bit-split weights (`--bit-split`): an approximation of every weight in VRAM, what makes it
//! exact in page-locked host RAM. Two formats:
//!
//! - `SplitMode::Bits`: the sign, the exponent and the top `k` mantissa bits in VRAM
//!   (Huffman-coded, amafloat-core `bitsplit.rs`), the `7 - k` others in host RAM.
//! - `SplitMode::Grid`: a uniform grid with a step per row in VRAM (amafloat-core
//!   `gridsplit.rs`), corrections of a length that follows from the grid level in host RAM.
//!
//! - Draft: the weights in VRAM run as a decode megakernel of their own (`_bs<k>` / `_bg`
//!   builds) and guess the next tokens, from the exact KV cache.
//! - Check: the exact model runs over the guesses. Its op table is cut into chunks; for each one
//!   the host bits are copied to VRAM, joined with the bits there into BF16 (`bs_join`), and the
//!   BF16 verify build runs its ops, `SPEC_T` tokens per pass. Same kernels, same weights, same
//!   order of every sum as the BF16 model: bit-identical logits. It rewrites the KV rows of the
//!   draft; the rows after the first wrong guess are overwritten by the tokens fed next.
//!
//! Only tokens of a check leave this module. To everything else the model is the BF16 one
//! (`FastModel::hz` is false): its builds, grid, prefill chunks and op tables.
use super::*;
use crate::bitsplit::{BitSplit, SplitMode};
use crate::sampling::Choose;
use amafloat_core::{bitsplit as planes, gridsplit, hgemv2};

/// BF16 weights joined at a time (more if a matrix is larger).
const CHUNK: usize = 64 << 20;
/// First rows of the lm_head's parts: multiples keep the GEMV's lane rotation.
const HEAD_ROWS: usize = 128;
/// Host RAM left free.
const HOST_RESERVE: usize = 1 << 30;

/// A matrix cut into VRAM and host bits. `hz.desc` (struct HMat of the `_bs` builds) names it in
/// the op tables.
pub(super) struct SplitMat {
    pub hz: HzMat,
    /// Bits: one more mantissa bit per weight. Grid: the steps of the rows.
    _ext: CudaSlice<u8>,
    _roff: Option<CudaSlice<u32>>,
    low: Pinned,
    low_len: usize,
    /// Grid: first word of each row in `low`, and the end (then `Grid::slice_starts`). Else rows of
    /// one size.
    rows: Vec<u32>,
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

    fn part(&self, s: &CudaStream, r0: usize, r1: usize) -> Part {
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
pub(super) struct Part {
    desc: u64,
    k: usize,
    split: bool,
    /// Host bits of the rows, and their place in the staging buffer.
    host: usize,
    low_len: usize,
    low_at: usize,
    /// Offset of the BF16 rows in the scratch buffer, bytes.
    w_at: usize,
    rows: (usize, usize),
    slices: (usize, usize),
}

/// Places the conv rings of a check's DeltaNet ops. An op writes the ring after each of its `t`
/// tokens to consecutive slots, and only the last one counts: the layer's next group reads it.
/// Slots are handed out from the top down, so the rings nobody reads land in slots not in use yet.
#[derive(Clone)]
struct Rings {
    base: u64,
    size: u64,
    /// Slots not handed out.
    top: u64,
    t: u64,
    /// The layer's (state's) last ring.
    last: HashMap<u64, u64>,
}

impl Rings {
    /// For the ops in the order they run.
    fn place(&mut self, o: &mut Op) {
        self.top -= 1;
        if let Some(r) = self.last.insert(o.w, self.base + self.top * self.size) {
            o.p[0] = r;
        }
        o.s[1] = self.base + (self.top + 1 - self.t) * self.size;
    }
}

struct Chunk {
    parts: Vec<Part>,
    /// Bytes in the staging buffer.
    low_len: usize,
}

/// The exact model over up to `groups * SPEC_T` tokens.
struct Exact {
    /// Barrier counter of its launches.
    bar: (CudaSlice<u64>, u64),
    /// The BF16 verify build; its table (one group) is the template of `tables`.
    spec: Spec,
    groups: usize,
    chunks: Vec<Chunk>,
    /// `tables[g - 1][c]`: the ops of chunk `c` for `g` groups.
    tables: Vec<Vec<pipeline::Phase>>,
    cnts: CudaSlice<u32>,
    /// Activation regions, `spec.ts` bytes per token.
    region: CudaSlice<u8>,
    /// Positions; the lm_head's outputs nobody reads.
    pos: CudaSlice<i32>,
    _sink: CudaSlice<u32>,
    /// Exact embedding rows of the tokens, and the row indices the ops look up instead of ids.
    rows: CudaSlice<u16>,
    /// Recurrent layers (none: empty).
    replay: Replay,
    _iota: CudaSlice<u32>,
    /// Greedy token after each input token.
    out: CudaSlice<u32>,
    /// The scratch buffer: a chunk's weights in BF16.
    w: CudaSlice<u16>,
    /// Two chunks' host bits: one is read while the other fills.
    low: [CudaSlice<u8>; 2],
    /// Chunks whose copies are done or on their way (the first ones, started ahead).
    primed: Vec<CudaEvent>,
    copy: Arc<CudaStream>,
}

/// Recurrent layers (DeltaNet, short convolutions): drafts and rejected tokens change their
/// states. They are kept from before the drafts, with every checked token's projections, so the
/// state after any checked token is a run of these layers alone.
#[derive(Default)]
struct Replay {
    /// The states before the last draft, in the order of `state_views`.
    base: Vec<CudaSlice<f32>>,
    /// Per layer: its op for every token of a check, and the prefill kernels that run them.
    ops: Vec<(CudaSlice<u8>, Vec<Launch>)>,
    /// DeltaNet rings after each group of a check.
    _rings: Option<CudaSlice<f32>>,
}

/// A prefill kernel over a layer's ops: function, blocks, threads per block.
pub(super) type Launch = (CudaFunction, u32, u32);

/// Gemma's per-layer embedding table left in its file (4.5 GB in E2B), read a token's row at a
/// time into page-locked memory.
pub(super) struct PleFile {
    table: RawTensor,
    row: usize,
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

    /// The rows of `ids` into a buffer of `rows`. No launched work may still read it.
    fn fill(&self, ids: &[u32], cap: usize, dst: &mut Pinned) -> Result<()> {
        ensure!(ids.len() <= cap, "bit split: {} per-layer rows, room for {cap}", ids.len());
        for (d, &t) in dst.bytes_mut(ids.len() * self.row).chunks_exact_mut(self.row).zip(ids) {
            ensure!((t as usize) < self.table.shape[0], "token {t} out of range");
            self.table.read_range(t as usize * self.row, d)?;
        }
        Ok(())
    }
}

/// Counters for the run's report.
#[derive(Clone, Copy, Debug, Default)]
pub struct SplitStats {
    pub checks: usize,
    pub drafted: usize,
    pub accepted: usize,
    /// Drafts and checks together.
    pub ms: f64,
}

/// A decode megakernel over the bits in VRAM.
pub(super) struct Draft {
    pub func: CudaFunction,
    pub ops: CudaSlice<u8>,
    pub nops: i32,
    pub grid: u32,
    pub smem: u32,
    pub bar: (CudaSlice<u64>, u64),
    pub cnts: CudaSlice<u32>,
    /// The lm_head's argmax partials.
    pub _argmax: (CudaSlice<f32>, CudaSlice<i32>, CudaSlice<u32>),
}

/// The parts of an engine that drafts and checks work on: `Split` serves `FastModel` and Dory 2.0.
pub(super) struct Live<'a> {
    pub s: Arc<CudaStream>,
    pub ctx: usize,
    pub hp: usize,
    pub vocab: usize,
    pub embed: &'a SplitMat,
    pub host_pos: &'a mut usize,
    /// The decode table's token, position and logits.
    pub tok: &'a mut CudaSlice<u32>,
    pub pos: &'a mut CudaSlice<i32>,
    pub logits: &'a CudaSlice<f32>,
    /// Recurrent states, always in the same order.
    pub states: Vec<&'a mut CudaSlice<f32>>,
    /// Gemma: its per-layer table, and the rows in use.
    pub ple: Option<(&'a PleFile, &'a mut Pinned)>,
}

pub(super) struct Split {
    pub opt: BitSplit,
    /// The truncated model's decode megakernel.
    draft: Draft,
    join: CudaFunction,
    embed: CudaFunction,
    embed_smem: u32,
    argmax: CudaFunction,
    exact: Option<Exact>,
    /// Input tokens of the current check: the last token, then the guesses.
    toks: CudaSlice<u32>,
    /// The last check: its input tokens and the greedy token after each. Empty: forgotten.
    guess: Vec<u32>,
    out: Vec<u32>,
    /// Row of the check that the last token came from.
    row: usize,
    last: u32,
    /// The recurrent states are not those after `row`: `split_settle` before they are used.
    dirty: bool,
    /// Milliseconds of the last draft and check, not in `stats` yet.
    ms: f64,
    /// Prefill: exact embedding rows of a chunk, their indices, and Gemma's per-layer rows.
    pf_rows: Option<(CudaSlice<u16>, CudaSlice<u32>, Option<Pinned>)>,
    pub stats: SplitStats,
}

fn shift(v: &mut u64, from: u64, len: u64, to: u64) {
    if *v >= from && *v < from + len {
        *v = *v - from + to;
    }
}

fn launch_table(
    s: &Arc<CudaStream>,
    f: &CudaFunction,
    (ops, nops): (&CudaSlice<u8>, i32),
    (grid, smem): (u32, u32),
    bar: (&mut CudaSlice<u64>, &mut u64),
    cnts: &mut CudaSlice<u32>,
) -> Result<()> {
    let cfg = LaunchConfig { grid_dim: (grid, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: smem };
    let null = 0u64;
    // SAFETY: the megakernel's signature; the table's buffers outlive the stream's work.
    unsafe {
        let mut b = s.launch_builder(f);
        b.arg(ops).arg(&nops).arg(bar.0).arg(&*bar.1).arg(&null).arg(cnts);
        b.launch_cooperative(cfg)?;
    }
    *bar.1 += (nops as u64 - 1) * grid as u64;
    Ok(())
}

impl Replay {
    /// `spec`: the check's build, `region` and `pos` the activations and positions of all its
    /// tokens, `states` the lengths of `Live::states`. Also where a check's DeltaNet rings go.
    fn new(
        s: &Arc<CudaStream>,
        spec: &Spec,
        groups: usize,
        (region, pos): (u64, u64),
        states: &[usize],
        launches: impl Fn(&Op) -> Vec<Launch>,
    ) -> Result<(Self, Rings)> {
        let (t, ts) = (spec.t, spec.ts as u64);
        let (old, opos) = (spec._region.device_ptr(s).0, spec.pos.device_ptr(s).0);
        let mut r = Self { base: states.iter().map(|&n| s.alloc_zeros(n)).collect::<Result<_, _>>()?, ..Default::default() };
        let (mut deltas, mut ring) = (0, 0);
        // The first token's ops (a DeltaNet op holds a whole group's).
        for o in spec.host.iter().filter(|o| (old..old + ts).contains(&o.x)) {
            let f = launches(o);
            if f.is_empty() {
                continue;
            }
            if o.ty == OP_DELTA {
                (deltas, ring) = (deltas + 1, ((2 * o.i1 + o.i0) * 128 * 4) as usize);
            }
            let ops: Vec<Op> = (0..(groups * t) as u64)
                .map(|i| {
                    let mut o = Op { ts: 0, ..*o };
                    shift(&mut o.x, old, ts, region + i * ts);
                    shift(&mut o.y, old, ts, region + i * ts);
                    shift(&mut o.p[4], opos, 4, pos + 4 * i);
                    o
                })
                .collect();
            // SAFETY: Op is repr(C) plain data.
            let bytes = unsafe { std::slice::from_raw_parts(ops.as_ptr().cast::<u8>(), std::mem::size_of_val(ops.as_slice())) };
            r.ops.push((s.clone_htod(bytes)?, f));
        }
        let slots = deltas * groups + t - 1;
        r._rings = if deltas > 0 { Some(s.alloc_zeros::<f32>(slots * ring)?) } else { None };
        let base = r._rings.as_ref().map_or(0, |b| b.device_ptr(s).0);
        Ok((r, Rings { base, size: ring as u64 * 4, top: slots as u64, t: t as u64, last: HashMap::new() }))
    }

    /// Keep the states as they are now.
    fn hold(&mut self, l: &Live) -> Result<()> {
        for (b, v) in self.base.iter_mut().zip(&l.states) {
            l.s.memcpy_dtod(&**v, b)?;
        }
        Ok(())
    }

    /// The states after the first `n` tokens of the last check (0: before it).
    fn go(&self, l: &mut Live, n: usize) -> Result<()> {
        for (b, v) in self.base.iter().zip(&mut l.states) {
            l.s.memcpy_dtod(b, &mut **v)?;
        }
        let nt = n as i32;
        for (ops, f) in self.ops.iter().filter(|_| n > 0) {
            for (f, grid, block) in f {
                let cfg = LaunchConfig { grid_dim: (*grid, 1, 1), block_dim: (*block, 1, 1), shared_mem_bytes: 0 };
                // SAFETY: these kernels take a layer's ops, one per token, and their count; the
                // buffers live in the model.
                unsafe { l.s.launch_builder(f).arg(ops).arg(&nt).launch(cfg)? };
            }
        }
        Ok(())
    }
}

impl Exact {
    /// The check of `groups * spec.t` tokens. `mats` by their address in `spec`'s table, `embed`
    /// the embedding's.
    #[allow(clippy::too_many_arguments)]
    fn new(
        s: &Arc<CudaStream>,
        spec: Spec,
        groups: usize,
        mats: &HashMap<u64, &SplitMat>,
        embed: u64,
        hp: usize,
        states: &[usize],
        launches: impl Fn(&Op) -> Vec<Launch>,
    ) -> Result<Self> {
        let (t, ts, k) = (spec.t, spec.ts, hp);
        let all = groups * t;
        let region = s.alloc_zeros::<u8>(all * ts)?;
        let (pos, sink) = (s.alloc_zeros::<i32>(all)?, s.alloc_zeros::<u32>(2 * t)?);
        let rows = s.alloc_zeros::<u16>(all * k)?;
        let iota = s.clone_htod(&(0..all as u32).collect::<Vec<_>>())?;

        // Chunks: consecutive ops whose matrices fit the scratch buffer.
        let host = &spec.host;
        let is_head = |o: &Op| o.ty == OP_GEMV && o.out_mode == OUT_LOGITS;
        let mat = |o: &Op| mats.get(&o.w).copied().context("bit split: an op with an unknown matrix");
        let bf = |m: &SplitMat| (m.hz.n * m.hz.k * 2).next_multiple_of(256);
        let chunk: usize = std::env::var("AMAF_SPLIT_CHUNK").ok().and_then(|v| v.parse().ok()).unwrap_or(CHUNK);
        let mut cap = chunk;
        for o in host.iter().filter(|o| o.ty == OP_GEMV) {
            // An lm_head summed in split-K order stays whole: its slices follow its row count.
            if !is_head(o) || o.sp > 0 {
                cap = cap.max(bf(mat(o)?));
            }
        }
        let mut chunks: Vec<Chunk> = Vec::new();
        // Per chunk its template ops: (index in `host`, scratch offset, first row, rows).
        let mut plan: Vec<Vec<(usize, usize, usize, usize)>> = Vec::new();
        let (mut parts, mut ops, mut at, mut low) = (Vec::<Part>::new(), Vec::new(), 0usize, 0usize);
        macro_rules! close {
            () => {
                if !ops.is_empty() {
                    chunks.push(Chunk { parts: std::mem::take(&mut parts), low_len: low });
                    plan.push(std::mem::take(&mut ops));
                    #[allow(unused_assignments)]
                    {
                        (at, low) = (0, 0);
                    }
                }
            };
        }
        for (i, o) in host.iter().enumerate() {
            if o.ty != OP_GEMV {
                ops.push((i, 0, 0, 0));
                continue;
            }
            let m = mat(o)?;
            let n = o.n as usize;
            ensure!(o.k as usize == m.hz.k && n <= m.hz.n, "bit split: op {i} does not match its matrix");
            let step = if is_head(o) && o.sp == 0 { (chunk / (m.hz.k * 2) / HEAD_ROWS * HEAD_ROWS).max(HEAD_ROWS) } else { n };
            for r0 in (0..n).step_by(step) {
                let r1 = (r0 + step).min(n);
                let len = ((r1 - r0) * m.hz.k * 2).next_multiple_of(256);
                if at + len > cap {
                    close!();
                }
                let p = Part { w_at: at, low_at: low, ..m.part(s, r0, r1) };
                ops.push((i, at, r0, r1 - r0));
                low += p.low_len.next_multiple_of(256);
                at += len;
                parts.push(p);
            }
        }
        close!();
        let w = s.alloc_zeros::<u16>(chunks.iter().flat_map(|c| c.parts.iter().map(|p| p.w_at / 2 + (p.rows.1 - p.rows.0) * p.k)).max().unwrap_or(1))?;
        let low_max = chunks.iter().map(|c| c.low_len).max().unwrap_or(1);
        let low = [s.alloc_zeros(low_max)?, s.alloc_zeros(low_max)?];

        // The template's ops with every pointer of its token region moved to group g's.
        let old = (spec._region.device_ptr(s).0, (t * ts) as u64);
        let (otok, opos) = (spec.tok.device_ptr(s).0, spec.pos.device_ptr(s).0);
        let (wp, rp, pp, ip, kp) = (w.device_ptr(s).0, region.device_ptr(s).0, pos.device_ptr(s).0, iota.device_ptr(s).0, sink.device_ptr(s).0);
        let op_for = |g: usize, &(i, w_at, r0, n): &(usize, usize, usize, usize)| -> Op {
            let mut o = host[i];
            let four = 4 * (g * t) as u64;
            let (head, emb) = (is_head(&o), o.ty == OP_GEMV && o.in_mode == IN_EMBED);
            if o.ty == dory::OP_EMBED {
                // An op per token: the shift below makes its token id an index.
                debug_assert_eq!(o.w, embed);
                o.w = rows.device_ptr(s).0;
            }
            if emb {
                debug_assert_eq!(o.x, embed);
                o.x = rows.device_ptr(s).0;
                o.p[0] = ip + four;
            }
            if head {
                o.p[0] = kp;
                o.p[1] = kp + 4 * t as u64;
                o.n = n as i32;
                o.y += 4 * r0 as u64;
            }
            if o.ty == OP_GEMV {
                o.w = wp + w_at as u64;
            }
            // (A per-layer lookup reads its token id at `tok + i`: the shift makes it an index.)
            let to = rp + (g * t * ts) as u64;
            let Op { x, y, p, s: res, .. } = &mut o;
            for v in [x, y].into_iter().chain(p).chain(res) {
                shift(v, old.0, old.1, to);
                shift(v, otok, 4 * t as u64, ip + four);
                shift(v, opos, 4 * t as u64, pp + four);
            }
            o
        };
        let (replay, rings) = Replay::new(s, &spec, groups, (region.device_ptr(s).0, pos.device_ptr(s).0), states, launches)?;
        let mut tables = Vec::new();
        let mut longest = 0;
        for g in 1..=groups {
            let mut per = Vec::new();
            let mut rings = rings.clone();
            for c in &plan {
                let mut flat: Vec<Op> = (0..g).flat_map(|g| c.iter().map(move |o| (g, o))).map(|(g, o)| op_for(g, o)).collect();
                flat.iter_mut().filter(|o| o.ty == OP_DELTA).for_each(|o| rings.place(o));
                longest = longest.max(flat.len() + 1);
                per.extend(pipeline::phases(s, &flat, &[flat.len()])?);
            }
            tables.push(per);
        }
        Ok(Exact {
            bar: (s.alloc_zeros(1)?, 0),
            groups,
            chunks,
            tables,
            cnts: s.alloc_zeros(longest)?,
            region,
            pos,
            _sink: sink,
            rows,
            replay,
            _iota: iota,
            out: s.alloc_zeros(all)?,
            w,
            low,
            primed: Vec::new(),
            copy: s.context().new_stream()?,
            spec,
        })
    }
}

impl Split {
    /// `module`: the draft's build; `embed` as in `exact`.
    pub fn new(s: &Arc<CudaStream>, opt: BitSplit, draft: Draft, module: &Arc<CudaModule>, hp: usize) -> Result<Self> {
        let embed = module.load_function("bs_embed")?;
        // hz_row: the row, its stream words, the Huffman table.
        let embed_smem = (hp * 2 + 32 * 4 * ((4 * hp / 8).div_ceil(32) * 2 + 5) + opt.mode.lut_bytes()) as u32;
        embed.set_attribute(cu::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, embed_smem as i32)?;
        Ok(Self {
            opt,
            draft,
            join: module.load_function("bs_join")?,
            embed,
            embed_smem,
            argmax: module.load_function("bs_argmax")?,
            exact: None,
            toks: s.alloc_zeros(opt.draft + 1)?,
            guess: Vec::new(),
            out: Vec::new(),
            row: 0,
            last: 0,
            dirty: false,
            ms: 0.0,
            pf_rows: None,
            stats: SplitStats::default(),
        })
    }

    /// Set up the check with the verify build `spec`. `states`: lengths of `Live::states`;
    /// `launches`: the prefill kernels that run a recurrent op (none for the others).
    pub fn set_exact(
        &mut self,
        s: &Arc<CudaStream>,
        spec: Spec,
        mats: &HashMap<u64, &SplitMat>,
        embed: u64,
        hp: usize,
        states: &[usize],
        launches: impl Fn(&Op) -> Vec<Launch>,
    ) -> Result<()> {
        self.exact = Some(Exact::new(s, spec, (self.opt.draft + 1) / SPEC_T, mats, embed, hp, states, launches)?);
        self.prime(s)
    }

    /// Bring the recurrent states to the position.
    pub fn settle(&mut self, l: &mut Live) -> Result<()> {
        if !std::mem::take(&mut self.dirty) {
            return Ok(());
        }
        self.exact.as_ref().unwrap().replay.go(l, self.row + 1)
    }

    /// Before tokens are fed on their own: the states at the position, the last check forgotten.
    pub fn leave(&mut self, l: &mut Live) -> Result<()> {
        self.settle(l)?;
        self.clear();
        Ok(())
    }

    /// Forget the last check. The recurrent states are the caller's (`leave` else).
    pub fn clear(&mut self) {
        self.guess.clear();
        self.dirty = false;
    }

    /// Start the copies of the next check's first chunks.
    fn prime(&mut self, s: &Arc<CudaStream>) -> Result<()> {
        let e = self.exact.as_mut().unwrap();
        // Checks enqueued before read the buffers.
        e.copy.join(s)?;
        for c in 0..e.chunks.len().min(2) {
            let ev = copy_low(&e.copy, &e.chunks[c].parts, &mut e.low[c])?;
            e.primed.push(ev);
        }
        Ok(())
    }

    /// Run the exact model over the `n` tokens `toks` holds at positions `host_pos ..`:
    /// KV rows, logits, and the greedy tokens in `Exact::out`. Enqueued, not waited for.
    /// `ids`: the same tokens on the host, for Gemma's per-layer rows.
    fn check(&mut self, l: &mut Live, n: usize, ids: &[u32]) -> Result<()> {
        l.ple_rows(ids)?;
        let (s, p0, ctx) = (l.s.clone(), *l.host_pos, l.ctx);
        let e = self.exact.as_mut().unwrap();
        let t = e.spec.t;
        let g = n.div_ceil(t);
        ensure!(n > 0 && g <= e.groups && p0 + n <= ctx, "bit split: {n} tokens at {p0}");
        // Inputs past the last token only fill the pass. At the end of the cache they reuse the
        // last position, whose own token is done with it by then.
        let pos: Vec<i32> = (0..g * t).map(|i| (p0 + i).min(ctx - 1) as i32).collect();
        s.memcpy_htod(&pos, &mut e.pos.slice_mut(0..g * t))?;
        embed_rows(&s, (&self.embed, self.embed_smem), l.embed, l.hp, self.toks.device_ptr(&s).0, g * t, e.rows.device_ptr(&s).0)?;
        let mut done: [Option<CudaEvent>; 2] = [None, None];
        let primed = std::mem::take(&mut e.primed);
        // AMAF_SPLIT_PROF=2: every part on its own, one after another (copies, joins, passes).
        let alone = std::env::var("AMAF_SPLIT_PROF").is_ok_and(|v| v == "2");
        let mut took = [0.0f64; 3];
        let mut lap = |i: usize, e: &CudaStream, t: &mut std::time::Instant| -> Result<()> {
            if alone {
                e.synchronize()?;
                took[i] += t.elapsed().as_secs_f64() * 1e3;
                *t = std::time::Instant::now();
            }
            Ok(())
        };
        if alone {
            s.synchronize()?;
            e.copy.synchronize()?;
        }
        for (c, chunk) in e.chunks.iter().enumerate() {
            let b = c % 2;
            let mut t = std::time::Instant::now();
            if let Some(copied) = primed.get(c).filter(|_| !alone) {
                s.wait(copied)?;
            } else {
                match &done[b] {
                    Some(ev) => e.copy.wait(ev)?,
                    // Not primed (a prefill used the buffers): wait for the work before this check.
                    None => e.copy.join(&s)?,
                }
                s.wait(&copy_low(&e.copy, &chunk.parts, &mut e.low[b])?)?;
            }
            lap(0, &e.copy, &mut t)?;
            for p in &chunk.parts {
                join(&s, &self.join, p, e.low[b].device_ptr(&s).0 + p.low_at as u64, e.w.device_ptr(&s).0 + p.w_at as u64)?;
            }
            lap(1, &s, &mut t)?;
            done[b] = Some(s.record_event(None)?);
            let ph = &e.tables[g - 1][c];
            launch_table(&s, &e.spec.func, (&ph.ops, ph.len), (e.spec.grid, e.spec.smem), (&mut e.bar.0, &mut e.bar.1), &mut e.cnts)?;
            lap(2, &s, &mut t)?;
        }
        if alone {
            let mib: usize = e.chunks.iter().flat_map(|c| &c.parts).map(|p| p.low_len).sum::<usize>() >> 20;
            eprintln!("bit split: copies {:.2} ms ({mib} MiB), joins {:.2} ms, passes {:.2} ms", took[0], took[1], took[2]);
        }
        let (logits, stride, nv, out) = (e.region.device_ptr(&s).0 + e.spec.logits as u64, e.spec.ts as i64, l.vocab as i32, e.out.device_ptr(&s).0);
        let cfg = LaunchConfig { grid_dim: (n as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        // SAFETY: bs_argmax(logits, stride, n, out) over n rows of the region.
        unsafe { s.launch_builder(&self.argmax).arg(&logits).arg(&stride).arg(&nv).arg(&out).launch(cfg)? };
        self.prime(&s)
    }

    /// Draft from token `last` at `host_pos` (`most` tokens with it) and check: refills `guess` and `out`.
    fn round(&mut self, l: &mut Live, last: u32, most: usize, mut choose: Option<Choose>) -> Result<()> {
        let (s, p0) = (l.s.clone(), *l.host_pos);
        ensure!(p0 < l.ctx, "context limit {} reached", l.ctx);
        if self.guess.len() > 1 {
            // The previous check is used up: its rows reached are the drafts accepted.
            self.stats.checks += 1;
            self.stats.drafted += self.guess.len() - 1;
            self.stats.accepted += self.row;
            self.stats.ms += self.ms;
        }
        self.guess.clear();
        self.settle(l)?;
        self.exact.as_mut().unwrap().replay.hold(l)?;
        let mut n = (self.opt.draft + 1).min(l.ctx - p0).min(most.max(1));
        let t0 = std::time::Instant::now();
        s.memcpy_htod(&[last], l.tok)?;
        s.memcpy_htod(&[p0 as i32], l.pos)?;
        s.memcpy_dtod(&*l.tok, &mut self.toks.slice_mut(0..1))?;
        let per_layer = l.ple.is_some();
        let mut guess = vec![last];
        for i in 1..n {
            if per_layer {
                l.ple_rows(&guess[i - 1..])?;
            }
            let d = &mut self.draft;
            launch_table(&s, &d.func, (&d.ops, d.nops), (d.grid, d.smem), (&mut d.bar.0, &mut d.bar.1), &mut d.cnts)?;
            if let Some(choose) = choose.as_mut() {
                // The draft's logits, read the way the caller will read the exact ones.
                let Some(t) = choose(&mut s.clone_dtoh(l.logits)?) else {
                    n = i;
                    break;
                };
                s.memcpy_htod(&[t], l.tok)?;
            }
            s.memcpy_dtod(&*l.tok, &mut self.toks.slice_mut(i..i + 1))?;
            if per_layer {
                guess.push(s.clone_dtoh(&*l.tok)?[0]);
            }
        }
        let timing = std::env::var_os("AMAF_SPLIT_PROF").is_some();
        if timing {
            s.synchronize()?; // else the draft is only enqueued here
        }
        let t1 = std::time::Instant::now();
        // The draft changed the recurrent states, even one that stopped at once.
        self.exact.as_ref().unwrap().replay.go(l, 0)?;
        self.check(l, n, &guess)?;
        self.dirty = true;
        self.row = 0;
        self.out = s.clone_dtoh(&self.exact.as_ref().unwrap().out)?;
        self.guess = s.clone_dtoh(&self.toks)?;
        self.guess.truncate(n);
        self.ms = t0.elapsed().as_secs_f64() * 1e3;
        if timing {
            let ms = |d: std::time::Duration| d.as_secs_f64() * 1e3;
            eprintln!("bit split: {} drafts {:.2} ms, check {:.2} ms", n - 1, ms(t1 - t0), ms(t1.elapsed()));
        }
        Ok(())
    }

    /// An engine's `step`: `Some` is a token fed on its own, `None` the greedy one.
    pub fn step(&mut self, l: &mut Live, token: Option<u32>) -> Result<u32> {
        match token {
            Some(t) => {
                self.leave(l)?;
                self.advance(l, t, 1, None)
            }
            None => self.advance(l, self.last, usize::MAX, None),
        }
    }

    /// Feed `t`, chosen from the last logits in any way; returns the greedy next token. A row of
    /// the last check stands for it when the draft guessed `t`: that row saw exactly the tokens
    /// fed so far. Else it drafts and checks again from `t`. (`Runner::advance`: afterwards
    /// `logits` are the exact model's after `t`.)
    pub fn advance(&mut self, l: &mut Live, t: u32, most: usize, choose: Option<Choose>) -> Result<u32> {
        ensure!(*l.host_pos < l.ctx, "context limit {} reached", l.ctx);
        if self.guess.get(self.row + 1) == Some(&t) {
            self.row += 1;
            self.dirty = true;
        } else {
            self.round(l, t, most, choose)?;
        }
        self.last = self.out[self.row];
        *l.host_pos += 1;
        Ok(self.last)
    }

    /// Prompt tokens without batched prefill, through the exact pass.
    pub fn feed(&mut self, l: &mut Live, ids: &[u32]) -> Result<u32> {
        self.leave(l)?;
        let (head, last) = ids.split_at(ids.len() - 1);
        for c in head.chunks(self.toks.len()) {
            l.s.memcpy_htod(c, &mut self.toks.slice_mut(0..c.len()))?;
            self.exact.as_mut().unwrap().replay.hold(l)?;
            self.check(l, c.len(), c)?;
            self.exact.as_ref().unwrap().replay.go(l, c.len())?;
            *l.host_pos += c.len();
        }
        self.step(l, Some(last[0]))
    }

    /// The exact logits of the last token returned.
    pub fn logits(&self, s: &Arc<CudaStream>, vocab: usize) -> Result<Vec<f32>> {
        let e = self.exact.as_ref().unwrap();
        let at = self.row * e.spec.ts + e.spec.logits;
        let b = s.clone_dtoh(&e.region.slice(at..at + 4 * vocab))?;
        Ok(b.as_chunks::<4>().0.iter().map(|x| f32::from_le_bytes(*x)).collect())
    }

    /// Prefill: point the embedding lookups of a chunk's tables (one per token) at exact rows
    /// (`pf_embed`).
    pub fn pf_tables<'a>(&mut self, s: &Arc<CudaStream>, hp: usize, tables: impl ExactSizeIterator<Item = &'a mut [Op]>, ple: Option<&PleFile>) -> Result<()> {
        let n = tables.len();
        let rows = s.alloc_zeros::<u16>(n * hp)?;
        let iota = s.clone_htod(&(0..n as u32).collect::<Vec<_>>())?;
        let ple = ple.map(|f| f.rows(n)).transpose()?;
        for (i, tb) in tables.enumerate() {
            let (rows, id) = (rows.device_ptr(s).0, iota.device_ptr(s).0 + 4 * i as u64);
            for o in tb {
                match (o.ty, &ple) {
                    (OP_GEMV, _) if o.in_mode == IN_EMBED => (o.x, o.p[0]) = (rows, id),
                    (dory::OP_EMBED, _) => (o.w, o.p[0]) = (rows, id),
                    (OP_PLE, Some(b)) => (o.p[0], o.p[1]) = (b.dev, id),
                    _ => {}
                }
            }
        }
        self.pf_rows = Some((rows, iota, ple));
        Ok(())
    }

    /// Prefill: the exact embedding rows of a chunk's `n` tokens.
    pub fn pf_embed(&self, s: &Arc<CudaStream>, embed: &SplitMat, hp: usize, toks: u64, n: usize) -> Result<()> {
        let rows = self.pf_rows.as_ref().unwrap().0.device_ptr(s).0;
        embed_rows(s, (&self.embed, self.embed_smem), embed, hp, toks, n, rows)
    }

    /// `pf_embed` of ids on the host.
    pub fn pf_embed_ids(&self, s: &Arc<CudaStream>, embed: &SplitMat, hp: usize, ids: &[u32]) -> Result<()> {
        let toks = s.clone_htod(ids)?;
        self.pf_embed(s, embed, hp, toks.device_ptr(s).0, ids.len())?;
        // `toks` is freed after the launch that reads it.
        s.synchronize()?;
        Ok(())
    }

    /// VRAM of the scratch, staging and activation buffers of the exact pass.
    pub fn buffer_bytes(&self) -> usize {
        self.exact.as_ref().map_or(0, |e| {
            let states: usize = e.replay.base.iter().chain(&e.replay._rings).chain(e.spec.snaps.iter().map(|s| &s.1)).map(|b| b.len() * 4).sum();
            e.w.len() * 2 + e.low.iter().map(|l| l.len()).sum::<usize>() + e.region.len() + states
        })
    }
}

impl Live<'_> {
    /// Gemma: the per-layer rows of `ids` where the draft (the first) and the check look them up.
    fn ple_rows(&mut self, ids: &[u32]) -> Result<()> {
        let Some((file, table)) = self.ple.as_mut() else { return Ok(()) };
        self.s.synchronize()?;
        file.fill(ids, crate::bitsplit::MAX_CHECK, table)
    }
}

impl FastModel {
    /// After `enable_mega` (the BF16 build): the draft's megakernel and the exact pass.
    pub(super) fn split_setup(&mut self, opt: BitSplit) -> Result<()> {
        // AMAF_DRAFT_PTX: an alternative build of the draft's megakernel (A/B tests).
        let alt = std::env::var("AMAF_DRAFT_PTX").ok().map(std::fs::read_to_string).transpose()?;
        let (m, module) = self.build_mega(Some(opt.mode), alt.as_deref())?;
        let s = self.stream.clone();
        let draft =
            Draft { func: m.func, ops: m.ops, nops: m.nops, grid: m.grid, smem: m.smem, bar: (m.bar, 0), cnts: m.cnts, _argmax: (m._pv, m._pi, m._done) };
        self.split_bits = Some(Box::new(Split::new(&s, opt, draft, &module, self.d.hp)?));
        let spec = self.spec_build(SPEC_T)?;
        let states: Vec<usize> = self.state_views().iter().map(|v| v.len()).collect();
        let pf = &self.mega.as_ref().unwrap().pf;
        let launches = |o: &Op| match (o.ty, &pf.3, &pf.6) {
            (OP_DELTA, Some((f, ring)), _) => {
                vec![(f.clone(), (o.i0 * 4) as u32, 256), (ring.clone(), (((2 * o.i1 + o.i0) * 128) as u32).div_ceil(256), 256)]
            }
            (OP_CONV, _, Some(f)) => vec![(f.clone(), (o.i0 as u32).div_ceil(128), 128)],
            _ => Vec::new(),
        };
        let mut sp = self.split_bits.take().unwrap();
        sp.set_exact(&s, spec, &self.split_mats(), self.embed.as_ref().unwrap().ptr(&s), self.d.hp, &states, launches)?;
        self.split_bits = Some(sp);
        Ok(())
    }

    fn split_mats(&self) -> HashMap<u64, &SplitMat> {
        let s = &self.stream;
        let mut v: Vec<&Mat> = self.embed.iter().chain(&self.lm_head).collect();
        for l in &self.layers {
            let (a, b, _) = l.mixer.mats();
            v.extend([a, b, &l.w_gate_up, &l.w_down]);
            v.extend(l.ple.iter().flat_map(|p| [&p.gate, &p.proj]));
        }
        v.extend(self.gemma.iter().filter_map(|g| g.proj.as_ref()));
        v.into_iter().filter_map(|m| if let Mat::Split(x) = m.inner() { Some((m.ptr(s), &**x)) } else { None }).collect()
    }

    /// The bit-split state and what it works on.
    fn split_live(&mut self) -> (&mut Split, Live<'_>) {
        let Mat::Split(embed) = self.embed.as_ref().unwrap().inner() else { unreachable!() };
        let live = Live {
            s: self.stream.clone(),
            ctx: self.d.ctx,
            hp: self.d.hp,
            vocab: self.d.vocab,
            embed,
            host_pos: &mut self.host_pos,
            tok: &mut self.tok,
            pos: &mut self.pos,
            logits: &self.logits,
            states: states_of(&mut self.layers),
            ple: self.gemma.as_mut().and_then(|g| Some((g.ple_file.as_ref()?, g.table.as_mut()?))),
        };
        (self.split_bits.as_mut().unwrap(), live)
    }

    /// Bring the recurrent states to the position.
    pub(super) fn split_settle(&mut self) -> Result<()> {
        if self.split_bits.is_none() {
            return Ok(());
        }
        let (sp, mut l) = self.split_live();
        sp.settle(&mut l)
    }

    /// Before tokens are fed on their own: the states at the position, the last check forgotten.
    pub(super) fn split_leave(&mut self) -> Result<()> {
        self.split_settle()?;
        self.split_clear();
        Ok(())
    }

    /// Forget the last check. The recurrent states are the caller's (`split_leave` else).
    pub(super) fn split_clear(&mut self) {
        if let Some(sp) = self.split_bits.as_mut() {
            sp.clear();
        }
    }

    /// `step` with bit-split weights: `Some` is a token fed on its own, `None` the greedy one.
    pub(super) fn split_step(&mut self, token: Option<u32>) -> Result<u32> {
        let (sp, mut l) = self.split_live();
        sp.step(&mut l, token)
    }

    /// `Runner::advance`.
    pub fn split_advance(&mut self, t: u32, most: usize, choose: Option<Choose>) -> Result<u32> {
        let (sp, mut l) = self.split_live();
        sp.advance(&mut l, t, most, choose)
    }

    pub fn is_split(&self) -> bool {
        self.split_bits.is_some()
    }

    /// Prompt tokens without batched prefill, through the exact pass.
    pub(super) fn split_feed(&mut self, ids: &[u32]) -> Result<u32> {
        let (sp, mut l) = self.split_live();
        sp.feed(&mut l, ids)
    }

    /// The exact logits of the last token returned.
    pub(super) fn split_logits(&self) -> Result<Vec<f32>> {
        self.split_bits.as_ref().unwrap().logits(&self.stream, self.d.vocab)
    }

    /// Prefill: point a chunk's embedding lookups at exact rows (`split_pf_embed`).
    pub(super) fn split_pf_tables(&mut self, tables: &mut [Vec<Op>]) -> Result<()> {
        let ple = self.gemma.as_ref().and_then(|g| g.ple_file.as_ref());
        self.split_bits.as_mut().unwrap().pf_tables(&self.stream, self.d.hp, tables.iter_mut().map(|t| &mut t[..]), ple)
    }

    /// Prefill: the exact embedding rows (and Gemma's per-layer rows) of the chunk's tokens.
    pub(super) fn split_pf_embed(&mut self, toks: u64, ids: &[u32]) -> Result<()> {
        if let Some(f) = self.gemma.as_ref().and_then(|g| g.ple_file.as_ref()) {
            self.stream.synchronize()?;
            let cap = self.prefill.as_ref().unwrap().t;
            f.fill(ids, cap, self.split_bits.as_mut().unwrap().pf_rows.as_mut().unwrap().2.as_mut().unwrap())?;
        }
        let Mat::Split(embed) = self.embed.as_ref().unwrap().inner() else { unreachable!() };
        self.split_bits.as_ref().unwrap().pf_embed(&self.stream, embed, self.d.hp, toks, ids.len())
    }

    pub fn split_stats(&self) -> Option<SplitStats> {
        self.split_bits.as_ref().map(|s| s.stats)
    }

    /// Page-locked host RAM of the weights.
    pub fn split_host_bytes(&self) -> usize {
        self.split_mats().values().map(|m| m.host_bytes()).sum()
    }

    /// VRAM of the scratch, staging and activation buffers of the exact pass.
    pub fn split_buffer_bytes(&self) -> usize {
        self.split_bits.as_ref().map_or(0, |s| s.buffer_bytes())
    }
}

impl Split {
    /// Prefill: matrix `p` in BF16, in the scratch buffer.
    pub fn dequant(&mut self, s: &Arc<CudaStream>, p: &Part) -> Result<u64> {
        let e = self.exact.as_mut().unwrap();
        // The buffer holds the next check's bits: overwritten here, copied again there.
        e.primed.clear();
        s.join(&e.copy)?;
        copy_low(s, std::slice::from_ref(p), &mut e.low[0])?;
        let w = e.w.device_ptr(s).0;
        join(s, &self.join, p, e.low[0].device_ptr(s).0, w)?;
        Ok(w)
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
pub(super) fn check_host_ram(need: usize) -> Result<()> {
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

fn copy_low(s: &Arc<CudaStream>, parts: &[Part], dst: &mut CudaSlice<u8>) -> Result<CudaEvent> {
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

fn join(s: &Arc<CudaStream>, f: &CudaFunction, p: &Part, low: u64, w: u64) -> Result<()> {
    let threads = ((p.slices.1 - p.slices.0) * 32 * HZ_ROWS) as u32;
    let (k, split, s0, r0, r1) = (p.k as i32, p.split as i32, p.slices.0 as i32, p.rows.0 as i64, p.rows.1 as i64);
    let cfg = LaunchConfig { grid_dim: (threads.div_ceil(128), 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
    // SAFETY: bs_join(mp, K, split, W, low, s0, r0, r1); W and low hold the part's rows.
    unsafe { s.launch_builder(f).arg(&p.desc).arg(&k).arg(&split).arg(&w).arg(&low).arg(&s0).arg(&r0).arg(&r1).launch(cfg)? };
    Ok(())
}

fn embed_rows(s: &Arc<CudaStream>, (f, smem): (&CudaFunction, u32), m: &SplitMat, k: usize, toks: u64, n: usize, out: u64) -> Result<()> {
    let (desc, k, low) = (m.hz.desc.device_ptr(s).0, k as i32, m.low.dev);
    let cfg = LaunchConfig { grid_dim: (n as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: smem };
    // SAFETY: bs_embed(mp, K, toks, low, out): n ids, n rows of K values.
    unsafe { s.launch_builder(f).arg(&desc).arg(&k).arg(&toks).arg(&low).arg(&out).launch(cfg)? };
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The kernels give back every weight from its VRAM and host bits: all BF16 patterns, in
    /// both slice orders and cut at rows inside a slice.
    #[test]
    fn joined_on_the_gpu() -> Result<()> {
        let Ok(ctx) = CudaContext::new(0) else {
            eprintln!("no CUDA device: skipped");
            return Ok(());
        };
        let s = ctx.default_stream();
        let (n, k) = (512, 512);
        let v: Vec<u16> = (0..(n * k) as u32).map(|i| (i.wrapping_mul(40_503) >> 2) as u16 ^ (i >> 16) as u16).collect();
        let seen: std::collections::HashSet<u16> = v.iter().copied().collect();
        assert_eq!(seen.len(), 1 << 16, "every pattern");
        let even: Vec<u16> = (0..n * k).map(|i| ((0.01 * ((i as f32 * 0.7311).sin() + (i as f32 * 0.0137).cos().powi(5))).to_bits() >> 16) as u16).collect();
        for mode in
            [SplitMode::Bits(3), SplitMode::Bits(4), SplitMode::GRID, SplitMode::GRID_SMALL, SplitMode::Grid { step: 0.5 }, SplitMode::Grid { step: 0.02 }]
        {
            let f = load_ptx(&ctx, mega_ptx(&format!("mega_hz2{}", mode.build())).unwrap())?.load_function("bs_join")?;
            for (rows, nw, split) in [(true, 8, 0), (false, 8, 0), (false, 32, 1), (false, 256, 1)] {
                let lay = MatLayout { hz: false, hz2: false, compact: false, nw, gps: 4, split, host: None, bits: Some(mode) };
                // Random patterns, and rows of like magnitudes (few exceptions in a grid).
                for v in [&v, &even] {
                    let m = SplitMat::new(&s, v.clone(), k, rows, lay, mode)?;
                    let cuts = if m.hz.split { vec![(0, n)] } else { vec![(0, n), (0, 128), (128, 384), (384, 512)] };
                    for (r0, r1) in cuts {
                        let p = m.part(&s, r0, r1);
                        let mut low = s.alloc_zeros::<u8>(p.low_len)?;
                        let w = s.alloc_zeros::<u16>((r1 - r0) * k)?;
                        copy_low(&s, &[p], &mut low)?;
                        join(&s, &f, &p, low.device_ptr(&s).0, w.device_ptr(&s).0)?;
                        assert!(s.clone_dtoh(&w)? == v[r0 * k..r1 * k], "{mode} rows {rows} split {} [{r0}, {r1})", m.hz.split);
                    }
                }
            }
        }
        Ok(())
    }
}
