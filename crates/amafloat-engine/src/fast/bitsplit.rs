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
/// Rows of Gemma's per-layer table: a check of the most lanes.
pub(super) const PLE_ROWS: usize = crate::bitsplit::MAX_CHECK * SPEC_T;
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

/// An op of a check, from the verify build's table: its index there; a GEMV's place in the scratch
/// buffer, first row and rows.
type Planned = (usize, usize, usize, usize);

/// The exact model over up to `groups * SPEC_T` tokens of every lane (one without `--parallel`),
/// each lane's in rows of its own: a check of one lane leaves what the others' left.
struct Exact {
    /// Barrier counter of its launches.
    bar: (CudaSlice<u64>, u64),
    /// The BF16 verify build; its table (one group) is the template of `tables`.
    spec: Spec,
    groups: usize,
    chunks: Vec<Chunk>,
    /// Per chunk its template ops.
    plan: Vec<Vec<Planned>>,
    /// By the groups of every lane: the ops of each chunk.
    tables: HashMap<Vec<usize>, Vec<pipeline::Phase>>,
    /// The lanes' caches (None: one lane).
    lanes: Option<Arc<lanes::Addrs>>,
    rings: Rings,
    cnts: CudaSlice<u32>,
    /// Activation regions, `spec.ts` bytes per token.
    region: CudaSlice<u8>,
    /// Positions; the lm_head's outputs nobody reads.
    pos: CudaSlice<i32>,
    sink: CudaSlice<u32>,
    /// Exact embedding rows of the tokens, and the row indices the ops look up instead of ids.
    rows: CudaSlice<u16>,
    /// Recurrent layers of each lane (none: empty).
    replay: Vec<Replay>,
    /// DeltaNet rings after each group of a check.
    _rings: Option<CudaSlice<f32>>,
    iota: CudaSlice<u32>,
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

/// Tables of a check kept at a time (one per set of lanes and their numbers of groups).
const TABLES: usize = 64;

/// What a check runs: the verify build, the matrices by their address in its table (`embed`: the
/// embedding's), each lane's recurrent states (address, values), and the prefill kernels that run
/// a recurrent op (none for the others).
pub(super) struct Checked<'a> {
    pub spec: Spec,
    pub mats: HashMap<u64, &'a SplitMat>,
    pub embed: u64,
    pub hp: usize,
    pub states: Vec<Vec<(u64, usize)>>,
    pub launches: &'a dyn Fn(&Op) -> Vec<Launch>,
    pub lanes: Option<Arc<lanes::Addrs>>,
}

/// Recurrent layers (DeltaNet, short convolutions): drafts and rejected tokens change their
/// states. They are kept from before the drafts, with every checked token's projections, so the
/// state after any checked token is a run of these layers alone.
struct Replay {
    /// The states before the last draft, and the addresses of the lane's own.
    base: Vec<(CudaSlice<f32>, u64)>,
    /// Per layer: its op for every token of a check, and the prefill kernels that run them.
    ops: Vec<(CudaSlice<u8>, Vec<Launch>)>,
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

    /// The rows of `ids` into a buffer of `cap` `rows`, from row `at` on. No launched work may
    /// still read them.
    fn fill(&self, ids: &[u32], at: usize, cap: usize, dst: &mut Pinned) -> Result<()> {
        let end = at + ids.len();
        ensure!(end <= cap, "bit split: {end} per-layer rows, room for {cap}");
        for (d, &t) in dst.bytes_mut(end * self.row)[at * self.row..].chunks_exact_mut(self.row).zip(ids) {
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
    pub host: Vec<Op>,
    /// The table on each lane's caches.
    pub ops: Vec<CudaSlice<u8>>,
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
    /// Input tokens of the current check, `draft + 1` per lane: the last token, then the guesses.
    toks: CudaSlice<u32>,
    /// Every lane's last check, and the live lane.
    seqs: Vec<Seq>,
    live: usize,
    /// Prefill: exact embedding rows of a chunk, their indices, and Gemma's per-layer rows.
    pf_rows: Option<(CudaSlice<u16>, CudaSlice<u32>, Option<Pinned>)>,
    pub stats: SplitStats,
}

/// The last check of a lane.
#[derive(Clone, Default)]
struct Seq {
    /// Its input tokens and the greedy token after each. Empty: forgotten.
    guess: Vec<u32>,
    out: Vec<u32>,
    /// Row of the check that the last token came from.
    row: usize,
    last: u32,
    /// The recurrent states are not those after `row`: `settle` before they are used.
    dirty: bool,
    /// Milliseconds of its draft and (its share of the) check, not in `stats` yet.
    ms: f64,
}

/// A lane to draft for: the token to go on with and its position, tokens wanted at most.
struct Want {
    lane: usize,
    p0: usize,
    last: u32,
    most: usize,
}

/// A lane's part of a check: its first `n` tokens in `Split::toks`, at positions `p0 ..`. `ids`:
/// the same tokens on the host, for Gemma's per-layer rows.
struct Run {
    lane: usize,
    p0: usize,
    n: usize,
    ids: Vec<u32>,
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
    /// `spec`: the check's build; `region`, `pos`: the activations and positions of the lane's `n`
    /// tokens; `states`: its recurrent states; `repoint` moves ops to its caches.
    fn new(
        s: &Arc<CudaStream>,
        spec: &Spec,
        n: usize,
        (region, pos): (u64, u64),
        states: &[(u64, usize)],
        launches: &dyn Fn(&Op) -> Vec<Launch>,
        repoint: impl Fn(&mut [Op]),
    ) -> Result<Self> {
        let ts = spec.ts as u64;
        let opos = spec.pos.device_ptr(s).0;
        let old = spec._region.device_ptr(s).0;
        let mut r = Self { base: states.iter().map(|&(p, n)| Ok((s.alloc_zeros(n)?, p))).collect::<Result<_>>()?, ops: Vec::new() };
        for o in first_token(s, spec) {
            let f = launches(o);
            if f.is_empty() {
                continue;
            }
            let mut ops: Vec<Op> = (0..n as u64)
                .map(|i| {
                    let mut o = Op { ts: 0, ..*o };
                    shift(&mut o.x, old, ts, region + i * ts);
                    shift(&mut o.y, old, ts, region + i * ts);
                    shift(&mut o.p[4], opos, 4, pos + 4 * i);
                    o
                })
                .collect();
            repoint(&mut ops);
            r.ops.push((s.clone_htod(lanes::op_bytes(&ops))?, f));
        }
        Ok(r)
    }

    /// Keep the states as they are now.
    fn hold(&self, s: &Arc<CudaStream>) -> Result<()> {
        self.copy(s, |base, live| (base, live))
    }

    /// The states after the first `n` tokens of the last check (0: before it).
    fn go(&self, s: &Arc<CudaStream>, n: usize) -> Result<()> {
        self.copy(s, |base, live| (live, base))?;
        let nt = n as i32;
        for (ops, f) in self.ops.iter().filter(|_| n > 0) {
            for (f, grid, block) in f {
                let cfg = LaunchConfig { grid_dim: (*grid, 1, 1), block_dim: (*block, 1, 1), shared_mem_bytes: 0 };
                // SAFETY: these kernels take a layer's ops, one per token, and their count; the
                // buffers live in the model.
                unsafe { s.launch_builder(f).arg(ops).arg(&nt).launch(cfg)? };
            }
        }
        Ok(())
    }

    /// `way` (kept, live): copy to the first of the two from the second.
    fn copy(&self, s: &Arc<CudaStream>, way: impl Fn(u64, u64) -> (u64, u64)) -> Result<()> {
        s.context().bind_to_thread()?;
        for (b, live) in &self.base {
            let (to, from) = way(b.device_ptr(s).0, *live);
            // SAFETY: two buffers of `b.len()` f32 that live as long as the model.
            unsafe { cu::cuMemcpyDtoDAsync_v2(to, from, b.len() * 4, s.cu_stream()).result()? };
        }
        Ok(())
    }
}

/// The first token's ops of a verify build (a DeltaNet op holds a whole group's).
fn first_token<'a>(s: &Arc<CudaStream>, spec: &'a Spec) -> impl Iterator<Item = &'a Op> {
    let (old, ts) = (spec._region.device_ptr(s).0, spec.ts as u64);
    spec.host.iter().filter(move |o| (old..old + ts).contains(&o.x))
}

impl Exact {
    /// The check of up to `groups * spec.t` tokens per lane.
    fn new(s: &Arc<CudaStream>, m: Checked, groups: usize) -> Result<Self> {
        let Checked { spec, mats, embed, hp: k, states, launches, lanes } = m;
        let (t, ts) = (spec.t, spec.ts);
        let own = groups * t;
        let all = states.len() * own;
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
        let mut plan: Vec<Vec<Planned>> = Vec::new();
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

        ensure!(
            host.iter().all(|o| (o.ty != dory::OP_EMBED || o.w == embed) && (o.in_mode != IN_EMBED || o.ty != OP_GEMV || o.x == embed)),
            "bit split: an unknown embedding"
        );

        let (rp, pp) = (region.device_ptr(s).0, pos.device_ptr(s).0);
        let replay = states
            .iter()
            .enumerate()
            .map(|(l, st)| {
                let at = ((l * own * ts) as u64, (l * own * 4) as u64);
                let to_lane = |o: &mut [Op]| lanes.iter().for_each(|c| c.repoint(o, l));
                Replay::new(s, &spec, own, (rp + at.0, pp + at.1), st, launches, to_lane)
            })
            .collect::<Result<Vec<_>>>()?;
        // Where the DeltaNet rings of a check go.
        let deltas: Vec<usize> = first_token(s, &spec).filter(|o| o.ty == OP_DELTA).map(|o| ((2 * o.i1 + o.i0) * 128 * 4) as usize).collect();
        let (ring, slots) = (deltas.last().copied().unwrap_or(0), deltas.len() * groups * states.len() + t - 1);
        let ring_buf = if ring > 0 { Some(s.alloc_zeros::<f32>(slots * ring)?) } else { None };
        let base = ring_buf.as_ref().map_or(0, |b| b.device_ptr(s).0);
        let longest = plan.iter().map(Vec::len).max().unwrap_or(0) * groups * states.len() + 1;
        let mut e = Exact {
            bar: (s.alloc_zeros(1)?, 0),
            groups,
            chunks,
            plan,
            tables: HashMap::new(),
            rings: Rings { base, size: ring as u64 * 4, top: slots as u64, t: t as u64, last: HashMap::new() },
            cnts: s.alloc_zeros(longest)?,
            region,
            pos,
            sink,
            rows,
            replay,
            _rings: ring_buf,
            iota,
            out: s.alloc_zeros(all)?,
            w,
            low,
            primed: Vec::new(),
            copy: s.context().new_stream()?,
            spec,
            lanes,
        };
        // One lane: every table now. Several: the one of all lanes with all their drafts.
        let n = e.replay.len();
        for g in if n == 1 { 1 } else { groups }..=groups {
            e.table(s, &vec![g; n])?;
        }
        Ok(e)
    }

    /// Tokens of a lane.
    fn own(&self) -> usize {
        self.groups * self.spec.t
    }

    /// A template op with every pointer of its token region moved to group `g`'s (of all lanes).
    fn op(&self, s: &Arc<CudaStream>, g: usize, &(i, w_at, r0, n): &Planned) -> Op {
        let (spec, t) = (&self.spec, self.spec.t);
        let old = (spec._region.device_ptr(s).0, (t * spec.ts) as u64);
        let (otok, opos) = (spec.tok.device_ptr(s).0, spec.pos.device_ptr(s).0);
        let four = 4 * (g * t) as u64;
        let (ip, kp) = (self.iota.device_ptr(s).0 + four, self.sink.device_ptr(s).0);
        let mut o = spec.host[i];
        if o.ty == dory::OP_EMBED {
            // An op per token: the shift below makes its token id an index.
            o.w = self.rows.device_ptr(s).0;
        }
        if o.ty == OP_GEMV {
            if o.in_mode == IN_EMBED {
                o.x = self.rows.device_ptr(s).0;
                o.p[0] = ip;
            }
            if o.out_mode == OUT_LOGITS {
                o.p[0] = kp;
                o.p[1] = kp + 4 * t as u64;
                o.n = n as i32;
                o.y += 4 * r0 as u64;
            }
            o.w = self.w.device_ptr(s).0 + w_at as u64;
        }
        // (A per-layer lookup reads its token id at `tok + i`: the shift makes it an index.)
        let (to, pp) = (self.region.device_ptr(s).0 + (g * t * spec.ts) as u64, self.pos.device_ptr(s).0 + four);
        let Op { x, y, p, s: res, .. } = &mut o;
        for v in [x, y].into_iter().chain(p).chain(res) {
            shift(v, old.0, old.1, to);
            shift(v, otok, 4 * t as u64, ip);
            shift(v, opos, 4 * t as u64, pp);
        }
        o
    }

    /// Have the table of a check of `on[l]` groups of each lane `l`.
    fn table(&mut self, s: &Arc<CudaStream>, on: &[usize]) -> Result<()> {
        if self.tables.contains_key(on) {
            return Ok(());
        }
        if self.tables.len() >= TABLES {
            s.synchronize()?;
            self.tables.clear();
        }
        let (mut per, mut rings) = (Vec::new(), self.rings.clone());
        for c in &self.plan {
            let mut flat: Vec<Op> = Vec::new();
            for (l, &groups) in on.iter().enumerate() {
                let at = flat.len();
                for g in 0..groups {
                    flat.extend(c.iter().map(|o| self.op(s, l * self.groups + g, o)));
                }
                if let Some(c) = &self.lanes {
                    c.repoint(&mut flat[at..], l);
                }
            }
            flat.iter_mut().filter(|o| o.ty == OP_DELTA).for_each(|o| rings.place(o));
            per.extend(pipeline::phases(s, &flat, &[flat.len()])?);
        }
        self.tables.insert(on.to_vec(), per);
        Ok(())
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
            seqs: vec![Seq::default()],
            live: 0,
            pf_rows: None,
            stats: SplitStats::default(),
        })
    }

    /// Set up the check, and the drafts on every lane of `m`.
    pub fn set_exact(&mut self, s: &Arc<CudaStream>, m: Checked) -> Result<()> {
        let n = m.states.len();
        self.toks = s.alloc_zeros(n * (self.opt.draft + 1))?;
        self.seqs = vec![Seq::default(); n];
        let table = |l: usize| {
            let mut ops = self.draft.host.clone();
            m.lanes.iter().for_each(|c| c.repoint(&mut ops, l));
            Ok(s.clone_htod(lanes::op_bytes(&ops))?)
        };
        self.draft.ops = (0..n).map(table).collect::<Result<_>>()?;
        self.exact = Some(Exact::new(s, m, (self.opt.draft + 1) / SPEC_T)?);
        self.prime(s)
    }

    /// Take the check down, for one over more lanes (`set_exact`) with the same verify build.
    pub fn take_spec(&mut self, s: &Arc<CudaStream>) -> Result<Spec> {
        let e = self.exact.take().context("bit split: no check")?;
        e.copy.synchronize()?;
        s.synchronize()?;
        Ok(e.spec)
    }

    /// VRAM a check needs for each lane.
    pub fn lane_bytes(&self) -> usize {
        self.exact.as_ref().map_or(0, |e| (e.region.len() + e.rows.len() * 2) / e.replay.len())
    }

    /// Make `lane` the one that everything but `batch` works on.
    pub fn select(&mut self, lane: usize) {
        self.live = lane;
    }

    /// Bring the recurrent states to the position.
    pub fn settle(&mut self, l: &Live) -> Result<()> {
        self.settle_lane(&l.s, self.live)
    }

    fn settle_lane(&mut self, s: &Arc<CudaStream>, lane: usize) -> Result<()> {
        let q = &mut self.seqs[lane];
        if !std::mem::take(&mut q.dirty) {
            return Ok(());
        }
        self.exact.as_ref().unwrap().replay[lane].go(s, q.row + 1)
    }

    /// Before tokens are fed on their own: the states at the position, the last check forgotten.
    pub fn leave(&mut self, l: &Live) -> Result<()> {
        self.settle(l)?;
        self.clear();
        Ok(())
    }

    /// Forget the last check. The recurrent states are the caller's (`leave` else).
    pub fn clear(&mut self) {
        let q = &mut self.seqs[self.live];
        q.guess.clear();
        q.dirty = false;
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

    /// Run the exact model over the tokens `toks` holds for `runs` (one per lane): KV rows,
    /// logits, and the greedy tokens in `Exact::out`. Enqueued, not waited for.
    fn check(&mut self, l: &mut Live, runs: &[Run]) -> Result<()> {
        let (s, ctx) = (l.s.clone(), l.ctx);
        let e = self.exact.as_mut().unwrap();
        let (t, own) = (e.spec.t, e.own());
        if let Some((file, table)) = l.ple.as_mut() {
            s.synchronize()?;
            runs.iter().try_for_each(|r| file.fill(&r.ids, r.lane * own, PLE_ROWS, table))?;
        }
        let mut on = vec![0; e.replay.len()];
        for r in runs {
            let g = r.n.div_ceil(t);
            ensure!(r.n > 0 && g <= e.groups && r.p0 + r.n <= ctx, "bit split: {} tokens at {}", r.n, r.p0);
            on[r.lane] = g;
            // Inputs past the last token only fill the pass. At the end of the cache they reuse the
            // last position, whose own token is done with it by then.
            let pos: Vec<i32> = (0..g * t).map(|i| (r.p0 + i).min(ctx - 1) as i32).collect();
            let at = r.lane * own;
            s.memcpy_htod(&pos, &mut e.pos.slice_mut(at..at + g * t))?;
            let (toks, rows) = (self.toks.device_ptr(&s).0 + 4 * at as u64, e.rows.device_ptr(&s).0 + (2 * at * l.hp) as u64);
            embed_rows(&s, (&self.embed, self.embed_smem), l.embed, l.hp, toks, g * t, rows)?;
        }
        e.table(&s, &on)?;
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
            let ph = &e.tables[&on][c];
            launch_table(&s, &e.spec.func, (&ph.ops, ph.len), (e.spec.grid, e.spec.smem), (&mut e.bar.0, &mut e.bar.1), &mut e.cnts)?;
            lap(2, &s, &mut t)?;
        }
        if alone {
            let mib: usize = e.chunks.iter().flat_map(|c| &c.parts).map(|p| p.low_len).sum::<usize>() >> 20;
            eprintln!("bit split: copies {:.2} ms ({mib} MiB), joins {:.2} ms, passes {:.2} ms", took[0], took[1], took[2]);
        }
        for r in runs {
            let at = r.lane * own;
            let (logits, out) = (e.region.device_ptr(&s).0 + (at * e.spec.ts + e.spec.logits) as u64, e.out.device_ptr(&s).0 + 4 * at as u64);
            let (stride, nv) = (e.spec.ts as i64, l.vocab as i32);
            let cfg = LaunchConfig { grid_dim: (r.n as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            // SAFETY: bs_argmax(logits, stride, n, out) over n rows of the region.
            unsafe { s.launch_builder(&self.argmax).arg(&logits).arg(&stride).arg(&nv).arg(&out).launch(cfg)? };
        }
        self.prime(&s)
    }

    /// Draft for the lanes `wants`, one after the other, and check them all at once: the host bits
    /// are read once. Refills their `guess` and `out`. `choose` picks the drafts (one lane).
    fn round(&mut self, l: &mut Live, wants: &[Want], mut choose: Option<Choose>) -> Result<()> {
        let s = l.s.clone();
        for w in wants {
            ensure!(w.p0 < l.ctx, "context limit {} reached", l.ctx);
            let q = &mut self.seqs[w.lane];
            if q.guess.len() > 1 {
                // The previous check is used up: its rows reached are the drafts accepted.
                self.stats.checks += 1;
                self.stats.drafted += q.guess.len() - 1;
                self.stats.accepted += q.row;
                self.stats.ms += q.ms;
            }
            q.guess.clear();
            self.settle_lane(&s, w.lane)?;
            self.exact.as_ref().unwrap().replay[w.lane].hold(&s)?;
        }
        let t0 = std::time::Instant::now();
        let runs = wants.iter().map(|w| self.guesses(l, w, choose.as_mut())).collect::<Result<Vec<_>>>()?;
        let timing = std::env::var_os("AMAF_SPLIT_PROF").is_some();
        if timing {
            s.synchronize()?; // else the draft is only enqueued here
        }
        let t1 = std::time::Instant::now();
        self.check(l, &runs)?;
        let (out, toks) = (s.clone_dtoh(&self.exact.as_ref().unwrap().out)?, s.clone_dtoh(&self.toks)?);
        let ms = t0.elapsed().as_secs_f64() * 1e3 / runs.len() as f64;
        for r in &runs {
            let at = r.lane * (self.opt.draft + 1);
            let q = &mut self.seqs[r.lane];
            (q.out, q.guess) = (out[at..at + r.n].to_vec(), toks[at..at + r.n].to_vec());
            (q.row, q.dirty, q.ms) = (0, true, ms);
        }
        if timing {
            let ms = |d: std::time::Duration| d.as_secs_f64() * 1e3;
            let n: usize = runs.iter().map(|r| r.n - 1).sum();
            eprintln!("bit split: {n} drafts of {} lanes {:.2} ms, check {:.2} ms", runs.len(), ms(t1 - t0), ms(t1.elapsed()));
        }
        Ok(())
    }

    /// The drafts of a lane, into `toks`; its recurrent states end up where they were.
    fn guesses(&mut self, l: &mut Live, w: &Want, mut choose: Option<&mut Choose>) -> Result<Run> {
        let (s, at) = (l.s.clone(), w.lane * (self.opt.draft + 1));
        let mut n = (self.opt.draft + 1).min(l.ctx - w.p0).min(w.most.max(1));
        s.memcpy_htod(&[w.last], l.tok)?;
        s.memcpy_htod(&[w.p0 as i32], l.pos)?;
        s.memcpy_dtod(&*l.tok, &mut self.toks.slice_mut(at..at + 1))?;
        let mut ids = vec![w.last];
        for i in 1..n {
            if let Some((file, table)) = l.ple.as_mut() {
                // The draft looks its token up in the first row.
                s.synchronize()?;
                file.fill(&ids[i - 1..], 0, PLE_ROWS, table)?;
            }
            let d = &mut self.draft;
            launch_table(&s, &d.func, (&d.ops[w.lane], d.host.len() as i32), (d.grid, d.smem), (&mut d.bar.0, &mut d.bar.1), &mut d.cnts)?;
            if let Some(choose) = choose.as_mut() {
                // The draft's logits, read the way the caller will read the exact ones.
                let Some(t) = choose(&mut s.clone_dtoh(l.logits)?) else {
                    n = i;
                    break;
                };
                s.memcpy_htod(&[t], l.tok)?;
            }
            s.memcpy_dtod(&*l.tok, &mut self.toks.slice_mut(at + i..at + i + 1))?;
            if l.ple.is_some() {
                ids.push(s.clone_dtoh(&*l.tok)?[0]);
            }
        }
        // The draft changed the recurrent states, even one that stopped at once.
        self.exact.as_ref().unwrap().replay[w.lane].go(&s, 0)?;
        Ok(Run { lane: w.lane, p0: w.p0, n, ids })
    }

    /// An engine's `step`: `Some` is a token fed on its own, `None` the greedy one.
    pub fn step(&mut self, l: &mut Live, token: Option<u32>) -> Result<u32> {
        match token {
            Some(t) => {
                self.leave(l)?;
                self.advance(l, t, 1, None)
            }
            None => self.advance(l, self.seqs[self.live].last, usize::MAX, None),
        }
    }

    /// Feed `t`, chosen from the last logits in any way; returns the greedy next token. A row of
    /// the last check stands for it when the draft guessed `t`: that row saw exactly the tokens
    /// fed so far. Else it drafts and checks again from `t`. (`Runner::advance`: afterwards
    /// `logits` are the exact model's after `t`.)
    pub fn advance(&mut self, l: &mut Live, t: u32, most: usize, choose: Option<Choose>) -> Result<u32> {
        ensure!(*l.host_pos < l.ctx, "context limit {} reached", l.ctx);
        if !self.take(self.live, t) {
            let w = Want { lane: self.live, p0: *l.host_pos, last: t, most };
            self.round(l, &[w], choose)?;
        }
        *l.host_pos += 1;
        Ok(self.taken(self.live))
    }

    /// Does the last check of `lane` hold what follows its next token `t`?
    pub fn covers(&self, lane: usize, t: u32) -> bool {
        let q = &self.seqs[lane];
        q.guess.get(q.row + 1) == Some(&t)
    }

    /// Go on to the row of `t` where the last check of `lane` `covers` it.
    fn take(&mut self, lane: usize, t: u32) -> bool {
        let ok = self.covers(lane, t);
        let q = &mut self.seqs[lane];
        q.row += ok as usize;
        q.dirty |= ok;
        ok
    }

    /// The greedy token after the row `lane` is at.
    fn taken(&mut self, lane: usize) -> u32 {
        let q = &mut self.seqs[lane];
        q.last = q.out[q.row];
        q.last
    }

    /// `advance` of several lanes (lane, token, position); those whose last check does not cover
    /// their token share the next one. The positions are the caller's.
    pub fn batch(&mut self, l: &mut Live, feeds: &[(usize, u32, usize)]) -> Result<Vec<u32>> {
        ensure!(feeds.iter().all(|f| f.2 < l.ctx), "context limit {} reached", l.ctx);
        let mut wants = Vec::new();
        for &(lane, last, p0) in feeds {
            if !self.take(lane, last) {
                wants.push(Want { lane, p0, last, most: usize::MAX });
            }
        }
        if !wants.is_empty() {
            self.round(l, &wants, None)?;
        }
        Ok(feeds.iter().map(|f| self.taken(f.0)).collect())
    }

    /// Prompt tokens without batched prefill, through the exact pass.
    pub fn feed(&mut self, l: &mut Live, ids: &[u32]) -> Result<u32> {
        self.leave(l)?;
        let (head, last) = ids.split_at(ids.len() - 1);
        let (lane, own) = (self.live, self.opt.draft + 1);
        for c in head.chunks(own) {
            l.s.memcpy_htod(c, &mut self.toks.slice_mut(lane * own..lane * own + c.len()))?;
            self.exact.as_ref().unwrap().replay[lane].hold(&l.s)?;
            self.check(l, &[Run { lane, p0: *l.host_pos, n: c.len(), ids: c.to_vec() }])?;
            self.exact.as_ref().unwrap().replay[lane].go(&l.s, c.len())?;
            *l.host_pos += c.len();
        }
        self.step(l, Some(last[0]))
    }

    /// The exact logits of the last token returned.
    pub fn logits(&self, s: &Arc<CudaStream>, vocab: usize) -> Result<Vec<f32>> {
        self.lane_logits(s, vocab, self.live)
    }

    /// The same of any lane.
    pub fn lane_logits(&self, s: &Arc<CudaStream>, vocab: usize, lane: usize) -> Result<Vec<f32>> {
        let e = self.exact.as_ref().unwrap();
        let at = (lane * e.own() + self.seqs[lane].row) * e.spec.ts + e.spec.logits;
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
            let kept = e.replay.iter().flat_map(|r| r.base.iter().map(|b| &b.0));
            let states: usize = kept.chain(&e._rings).chain(e.spec.snaps.iter().map(|s| &s.1)).map(|b| b.len() * 4).sum();
            e.w.len() * 2 + e.low.iter().map(|l| l.len()).sum::<usize>() + e.region.len() + states
        })
    }
}

impl FastModel {
    /// After `enable_mega` (the BF16 build): the draft's megakernel and the exact pass.
    pub(super) fn split_setup(&mut self, opt: BitSplit) -> Result<()> {
        // AMAF_DRAFT_PTX: an alternative build of the draft's megakernel (A/B tests).
        let alt = std::env::var("AMAF_DRAFT_PTX").ok().map(std::fs::read_to_string).transpose()?;
        let (m, module) = self.build_mega(Some(opt.mode), alt.as_deref())?;
        let s = self.stream.clone();
        let draft = Draft {
            func: m.func,
            host: m.host.0,
            ops: Vec::new(),
            grid: m.grid,
            smem: m.smem,
            bar: (m.bar, 0),
            cnts: m.cnts,
            _argmax: (m._pv, m._pi, m._done),
        };
        self.split_bits = Some(Box::new(Split::new(&s, opt, draft, &module, self.d.hp)?));
        let spec = self.spec_build(SPEC_T)?;
        self.split_exact(spec, None)
    }

    /// The exact pass over the lanes `caches` (None: one).
    fn split_exact(&mut self, spec: Spec, caches: Option<Arc<lanes::Addrs>>) -> Result<()> {
        let s = self.stream.clone();
        let own: Vec<(u64, usize)> = self.state_views().iter().map(|v| (v.device_ptr(&s).0, v.len())).collect();
        let states = caches.as_ref().map_or_else(|| vec![own], |c| c.states());
        let mut sp = self.split_bits.take().context("not a --bit-split model")?;
        let pf = &self.mega.as_ref().unwrap().pf;
        let launches = |o: &Op| match (o.ty, &pf.3, &pf.6) {
            (OP_DELTA, Some((f, ring)), _) => {
                vec![(f.clone(), (o.i0 * 4) as u32, 256), (ring.clone(), (((2 * o.i1 + o.i0) * 128) as u32).div_ceil(256), 256)]
            }
            (OP_CONV, _, Some(f)) => vec![(f.clone(), (o.i0 as u32).div_ceil(128), 128)],
            _ => Vec::new(),
        };
        let embed = self.embed.as_ref().unwrap().ptr(&s);
        let m = Checked { spec, mats: self.split_mats(), embed, hp: self.d.hp, states, launches: &launches, lanes: caches };
        let r = sp.set_exact(&s, m);
        self.split_bits = Some(sp);
        r
    }

    /// Check several lanes at once.
    pub(super) fn split_lanes(&mut self, caches: Arc<lanes::Addrs>) -> Result<()> {
        let s = self.stream.clone();
        let spec = self.split_bits.as_mut().context("not a --bit-split model")?.take_spec(&s)?;
        self.split_exact(spec, Some(caches))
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
    pub(super) fn split_live(&mut self) -> (&mut Split, Live<'_>) {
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
            ple: self.gemma.as_mut().and_then(|g| Some((g.ple_file.as_ref()?, g.table.as_mut()?))),
        };
        (self.split_bits.as_mut().unwrap(), live)
    }

    /// Bring the recurrent states to the position.
    pub(super) fn split_settle(&mut self) -> Result<()> {
        if self.split_bits.is_none() {
            return Ok(());
        }
        let (sp, l) = self.split_live();
        sp.settle(&l)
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
            f.fill(ids, 0, cap, self.split_bits.as_mut().unwrap().pf_rows.as_mut().unwrap().2.as_mut().unwrap())?;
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
