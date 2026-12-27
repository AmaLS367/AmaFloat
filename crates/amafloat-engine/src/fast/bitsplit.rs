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
    /// Per layer: its op for every token of a check.
    ops: Vec<(CudaSlice<u8>, Op)>,
    /// DeltaNet rings after each group of a check.
    _rings: Option<CudaSlice<f32>>,
}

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

pub(super) struct Split {
    pub opt: BitSplit,
    /// The truncated model's decode megakernel.
    draft: Mega,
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

impl FastModel {
    /// After `enable_mega` (the BF16 build): the draft's megakernel and the exact pass.
    pub(super) fn split_setup(&mut self, opt: BitSplit) -> Result<()> {
        let (draft, module) = self.build_mega(Some(opt.mode), None)?;
        let s = self.stream.clone();
        let embed = module.load_function("bs_embed")?;
        // hz_row: the row, its stream words, the Huffman table.
        let embed_smem = (self.d.hp * 2 + 32 * 4 * ((4 * self.d.hp / 8).div_ceil(32) * 2 + 5) + opt.mode.lut_bytes()) as u32;
        embed.set_attribute(cu::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, embed_smem as i32)?;
        self.split_bits = Some(Box::new(Split {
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
        }));
        let exact = self.exact_build((opt.draft + 1) / SPEC_T)?;
        self.split_bits.as_mut().unwrap().exact = Some(exact);
        self.prime()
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

    fn exact_build(&mut self, groups: usize) -> Result<Exact> {
        let spec = self.spec_build(SPEC_T)?;
        let s = self.stream.clone();
        let (t, ts, k) = (spec.t, spec.ts, self.d.hp);
        let all = groups * t;
        let region = s.alloc_zeros::<u8>(all * ts)?;
        let (pos, sink) = (s.alloc_zeros::<i32>(all)?, s.alloc_zeros::<u32>(2 * t)?);
        let rows = s.alloc_zeros::<u16>(all * k)?;
        let iota = s.clone_htod(&(0..all as u32).collect::<Vec<_>>())?;
        let mats = self.split_mats();
        let embed = self.embed.as_ref().unwrap().ptr(&s);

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
                let p = Part { w_at: at, low_at: low, ..m.part(&s, r0, r1) };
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
        let old = (spec._region.device_ptr(&s).0, (t * ts) as u64);
        let (otok, opos) = (spec.tok.device_ptr(&s).0, spec.pos.device_ptr(&s).0);
        let (wp, rp, pp, ip, kp) = (w.device_ptr(&s).0, region.device_ptr(&s).0, pos.device_ptr(&s).0, iota.device_ptr(&s).0, sink.device_ptr(&s).0);
        let op_for = |g: usize, &(i, w_at, r0, n): &(usize, usize, usize, usize)| -> Op {
            let mut o = host[i];
            let four = 4 * (g * t) as u64;
            let (head, emb) = (is_head(&o), o.ty == OP_GEMV && o.in_mode == IN_EMBED);
            if emb {
                debug_assert_eq!(o.x, embed);
                o.x = rows.device_ptr(&s).0;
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
        let (replay, rings) = self.replay_build(&spec, groups, region.device_ptr(&s).0, pos.device_ptr(&s).0)?;
        let mut tables = Vec::new();
        let mut longest = 0;
        for g in 1..=groups {
            let mut per = Vec::new();
            let mut rings = rings.clone();
            for c in &plan {
                let mut flat: Vec<Op> = (0..g).flat_map(|g| c.iter().map(move |o| (g, o))).map(|(g, o)| op_for(g, o)).collect();
                flat.iter_mut().filter(|o| o.ty == OP_DELTA).for_each(|o| rings.place(o));
                longest = longest.max(flat.len() + 1);
                per.extend(pipeline::phases(&s, &flat, &[flat.len()])?);
            }
            tables.push(per);
        }
        Ok(Exact {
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
            copy: self._ctx.new_stream()?,
            spec,
        })
    }

    /// What `split_replay` runs, and where a check's DeltaNet rings go.
    fn replay_build(&self, spec: &Spec, groups: usize, region: u64, pos: u64) -> Result<(Replay, Rings)> {
        let s = &self.stream;
        let (t, ts) = (spec.t, spec.ts as u64);
        let (old, opos) = (spec._region.device_ptr(s).0, spec.pos.device_ptr(s).0);
        let mut r = Replay::default();
        let (mut deltas, mut ring) = (0, 0);
        for l in &self.layers {
            match &l.mixer {
                Mixer::Delta(d) => {
                    (deltas, ring) = (deltas + 1, d.ring.len());
                    r.base.extend([s.alloc_zeros(d.ring.len())?, s.alloc_zeros(d.state.len())?]);
                }
                Mixer::Conv(c) => r.base.push(s.alloc_zeros(c.ring.len())?),
                _ => {}
            }
        }
        // The first token's ops (a DeltaNet op holds a whole group's).
        for o in spec.host.iter().filter(|o| matches!(o.ty, OP_DELTA | OP_CONV) && o.x < old + ts) {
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
            r.ops.push((s.clone_htod(bytes)?, ops[0]));
        }
        let slots = deltas * groups + t - 1;
        let buf = if deltas > 0 { Some(s.alloc_zeros::<f32>(slots * ring)?) } else { None };
        let rings = Rings { base: buf.as_ref().map_or(0, |b| b.device_ptr(s).0), size: ring as u64 * 4, top: slots as u64, t: t as u64, last: HashMap::new() };
        r._rings = buf;
        Ok((r, rings))
    }

    /// Keep the recurrent states as they are now.
    fn split_hold(&mut self) -> Result<()> {
        let mut base = std::mem::take(&mut self.split_bits.as_mut().unwrap().exact.as_mut().unwrap().replay.base);
        let s = self.stream.clone();
        for (b, v) in base.iter_mut().zip(self.state_views()) {
            s.memcpy_dtod(&*v, b)?;
        }
        self.split_bits.as_mut().unwrap().exact.as_mut().unwrap().replay.base = base;
        Ok(())
    }

    /// The recurrent states after the first `n` tokens of the last check (0: before it).
    fn split_replay(&mut self, n: usize) -> Result<()> {
        let base = std::mem::take(&mut self.split_bits.as_mut().unwrap().exact.as_mut().unwrap().replay.base);
        let s = self.stream.clone();
        for (b, v) in base.iter().zip(self.state_views()) {
            s.memcpy_dtod(b, v)?;
        }
        let r = &mut self.split_bits.as_mut().unwrap().exact.as_mut().unwrap().replay;
        r.base = base;
        if n == 0 {
            return Ok(());
        }
        let (_, _, _, delta, _, _, conv) = &self.mega.as_ref().unwrap().pf;
        let nt = n as i32;
        let run = |f: &CudaFunction, ops: &CudaSlice<u8>, grid: u32, block: u32| -> Result<()> {
            let cfg = LaunchConfig { grid_dim: (grid, 1, 1), block_dim: (block, 1, 1), shared_mem_bytes: 0 };
            // SAFETY: pf_delta, pf_delta_ring and pf_conv take a layer's ops, one per token, and
            // their count; the buffers live in self.
            unsafe { s.launch_builder(f).arg(ops).arg(&nt).launch(cfg)? };
            Ok(())
        };
        for (ops, o) in &r.ops {
            if o.ty == OP_DELTA {
                let (f, ring) = delta.as_ref().context("no pf_delta in this build")?;
                run(f, ops, (o.i0 * 4) as u32, 256)?;
                run(ring, ops, (((2 * o.i1 + o.i0) * 128) as u32).div_ceil(256), 256)?;
            } else {
                run(conv.as_ref().context("no pf_conv in this build")?, ops, (o.i0 as u32).div_ceil(128), 128)?;
            }
        }
        Ok(())
    }

    /// Bring the recurrent states to the position.
    pub(super) fn split_settle(&mut self) -> Result<()> {
        let Some(sp) = self.split_bits.as_mut().filter(|sp| sp.dirty) else { return Ok(()) };
        sp.dirty = false;
        let n = sp.row + 1;
        self.split_replay(n)
    }

    /// Before tokens are fed on their own: the states at the position, the last check forgotten.
    pub(super) fn split_leave(&mut self) -> Result<()> {
        self.split_settle()?;
        self.split_clear();
        Ok(())
    }

    /// Start the copies of the next check's first chunks.
    fn prime(&mut self) -> Result<()> {
        let e = self.split_bits.as_mut().unwrap().exact.as_mut().unwrap();
        // Checks enqueued before read the buffers.
        e.copy.join(&self.stream)?;
        for c in 0..e.chunks.len().min(2) {
            let ev = copy_low(&e.copy, &e.chunks[c].parts, &mut e.low[c])?;
            e.primed.push(ev);
        }
        Ok(())
    }

    /// Run the exact model over the `n` tokens `Split::toks` holds at positions `host_pos ..`:
    /// KV rows, logits, and the greedy tokens in `Exact::out`. Enqueued, not waited for.
    /// `ids`: the same tokens on the host, for Gemma's per-layer rows.
    fn exact_run(&mut self, n: usize, ids: &[u32]) -> Result<()> {
        self.ple_rows(ids)?;
        let (s, p0, ctx, hp, vocab) = (self.stream.clone(), self.host_pos, self.d.ctx, self.d.hp, self.d.vocab);
        let sp = self.split_bits.as_mut().unwrap();
        let e = sp.exact.as_mut().unwrap();
        let t = e.spec.t;
        let g = n.div_ceil(t);
        ensure!(n > 0 && g <= e.groups && p0 + n <= ctx, "bit split: {n} tokens at {p0}");
        // Inputs past the last token only fill the pass. At the end of the cache they reuse the
        // last position, whose own token is done with it by then.
        let pos: Vec<i32> = (0..g * t).map(|i| (p0 + i).min(ctx - 1) as i32).collect();
        s.memcpy_htod(&pos, &mut e.pos.slice_mut(0..g * t))?;
        let Mat::Split(emb) = self.embed.as_ref().unwrap().inner() else { unreachable!() };
        embed_rows(&s, (&sp.embed, sp.embed_smem), emb, hp, sp.toks.device_ptr(&s).0, g * t, e.rows.device_ptr(&s).0)?;
        let m = self.mega.as_mut().unwrap();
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
                join(&s, &sp.join, p, e.low[b].device_ptr(&s).0 + p.low_at as u64, e.w.device_ptr(&s).0 + p.w_at as u64)?;
            }
            lap(1, &s, &mut t)?;
            done[b] = Some(s.record_event(None)?);
            let ph = &e.tables[g - 1][c];
            launch_table(&s, &e.spec.func, (&ph.ops, ph.len), (e.spec.grid, e.spec.smem), (&mut m.bar, &mut m.bar_base), &mut e.cnts)?;
            lap(2, &s, &mut t)?;
        }
        if alone {
            let mib: usize = e.chunks.iter().flat_map(|c| &c.parts).map(|p| p.low_len).sum::<usize>() >> 20;
            eprintln!("bit split: copies {:.2} ms ({mib} MiB), joins {:.2} ms, passes {:.2} ms", took[0], took[1], took[2]);
        }
        let (logits, stride, nv, out) = (e.region.device_ptr(&s).0 + e.spec.logits as u64, e.spec.ts as i64, vocab as i32, e.out.device_ptr(&s).0);
        let cfg = LaunchConfig { grid_dim: (n as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        // SAFETY: bs_argmax(logits, stride, n, out) over n rows of the region.
        unsafe { s.launch_builder(&sp.argmax).arg(&logits).arg(&stride).arg(&nv).arg(&out).launch(cfg)? };
        self.prime()
    }

    /// Draft from token `last` at `host_pos` (`most` tokens with it) and check: refills `Split::guess` and `out`.
    fn split_round(&mut self, last: u32, most: usize, mut choose: Option<Choose>) -> Result<()> {
        let (s, p0) = (self.stream.clone(), self.host_pos);
        ensure!(p0 < self.d.ctx, "context limit {} reached", self.d.ctx);
        let sp = self.split_bits.as_mut().unwrap();
        if sp.guess.len() > 1 {
            // The previous check is used up: its rows reached are the drafts accepted.
            sp.stats.checks += 1;
            sp.stats.drafted += sp.guess.len() - 1;
            sp.stats.accepted += sp.row;
            sp.stats.ms += sp.ms;
        }
        sp.guess.clear();
        self.split_settle()?;
        self.split_hold()?;
        let sp = self.split_bits.as_mut().unwrap();
        let mut n = (sp.opt.draft + 1).min(self.d.ctx - p0).min(most.max(1));
        let t0 = std::time::Instant::now();
        s.memcpy_htod(&[last], &mut self.tok)?;
        s.memcpy_htod(&[p0 as i32], &mut self.pos)?;
        s.memcpy_dtod(&self.tok, &mut sp.toks.slice_mut(0..1))?;
        let per_layer = self.gemma.is_some();
        let mut guess = vec![last];
        for i in 1..n {
            if per_layer {
                self.ple_rows(&guess[i - 1..])?;
            }
            let sp = self.split_bits.as_mut().unwrap();
            let d = &mut sp.draft;
            launch_table(&s, &d.func, (&d.ops, d.nops), (d.grid, d.smem), (&mut d.bar, &mut d.bar_base), &mut d.cnts)?;
            if let Some(choose) = choose.as_mut() {
                // The draft's logits, read the way the caller will read the exact ones.
                let Some(t) = choose(&mut s.clone_dtoh(&self.logits)?) else {
                    n = i;
                    break;
                };
                s.memcpy_htod(&[t], &mut self.tok)?;
            }
            let sp = self.split_bits.as_mut().unwrap();
            s.memcpy_dtod(&self.tok, &mut sp.toks.slice_mut(i..i + 1))?;
            if per_layer {
                guess.push(s.clone_dtoh(&self.tok)?[0]);
            }
        }
        let timing = std::env::var_os("AMAF_SPLIT_PROF").is_some();
        if timing {
            s.synchronize()?; // else the draft is only enqueued here
        }
        let t1 = std::time::Instant::now();
        if n > 1 {
            self.split_replay(0)?;
        }
        self.exact_run(n, &guess)?;
        let sp = self.split_bits.as_mut().unwrap();
        sp.dirty = true;
        sp.out = s.clone_dtoh(&sp.exact.as_ref().unwrap().out)?;
        sp.guess = s.clone_dtoh(&sp.toks)?;
        sp.guess.truncate(n);
        sp.ms = t0.elapsed().as_secs_f64() * 1e3;
        if timing {
            let ms = |d: std::time::Duration| d.as_secs_f64() * 1e3;
            eprintln!("bit split: {} drafts {:.2} ms, check {:.2} ms", n - 1, ms(t1 - t0), ms(t1.elapsed()));
        }
        Ok(())
    }

    /// `step` with bit-split weights: `Some` is a token fed on its own, `None` the greedy one.
    pub(super) fn split_step(&mut self, token: Option<u32>) -> Result<u32> {
        match token {
            Some(t) => {
                self.split_leave()?;
                self.split_next(t, 1, None)
            }
            None => self.split_next(self.split_bits.as_ref().unwrap().last, usize::MAX, None),
        }
    }

    /// Feed `t`, chosen from the last logits in any way; returns the greedy next token. A row of
    /// the last check stands for it when the draft guessed `t`: that row saw exactly the tokens
    /// fed so far. Else it drafts and checks again from `t`.
    fn split_next(&mut self, t: u32, most: usize, choose: Option<Choose>) -> Result<u32> {
        let sp = self.split_bits.as_mut().unwrap();
        if sp.guess.get(sp.row + 1) == Some(&t) {
            sp.row += 1;
            sp.dirty = true;
        } else {
            self.split_round(t, most, choose)?;
            self.split_bits.as_mut().unwrap().row = 0;
        }
        let sp = self.split_bits.as_mut().unwrap();
        sp.last = sp.out[sp.row];
        self.host_pos += 1;
        Ok(sp.last)
    }

    /// `Runner::advance`: afterwards `logits` are the exact model's after `t`.
    pub fn split_advance(&mut self, t: u32, most: usize, choose: Option<Choose>) -> Result<u32> {
        ensure!(self.host_pos < self.d.ctx, "context limit {} reached", self.d.ctx);
        self.split_next(t, most, choose)
    }

    pub fn is_split(&self) -> bool {
        self.split_bits.is_some()
    }

    /// Prompt tokens without batched prefill, through the exact pass.
    pub(super) fn split_feed(&mut self, ids: &[u32]) -> Result<u32> {
        let most = self.split_bits.as_ref().unwrap().toks.len();
        let (head, last) = ids.split_at(ids.len() - 1);
        for c in head.chunks(most) {
            let s = self.stream.clone();
            s.memcpy_htod(c, &mut self.split_bits.as_mut().unwrap().toks.slice_mut(0..c.len()))?;
            self.split_hold()?;
            self.exact_run(c.len(), c)?;
            self.split_replay(c.len())?;
            self.host_pos += c.len();
        }
        self.split_step(Some(last[0]))
    }

    /// The exact logits of the last token returned.
    pub(super) fn split_logits(&self) -> Result<Vec<f32>> {
        let sp = self.split_bits.as_ref().unwrap();
        let e = sp.exact.as_ref().unwrap();
        let at = sp.row * e.spec.ts + e.spec.logits;
        let b = self.stream.clone_dtoh(&e.region.slice(at..at + 4 * self.d.vocab))?;
        Ok(b.as_chunks::<4>().0.iter().map(|x| f32::from_le_bytes(*x)).collect())
    }

    /// Forget the last check. The recurrent states are the caller's (`split_leave` else).
    pub(super) fn split_clear(&mut self) {
        if let Some(sp) = self.split_bits.as_mut() {
            sp.guess.clear();
            sp.dirty = false;
        }
    }

    /// Prefill: point a chunk's embedding lookups at exact rows (`split_pf_embed`).
    pub(super) fn split_pf_tables(&mut self, tables: &mut [Vec<Op>]) -> Result<()> {
        let s = self.stream.clone();
        let rows = s.alloc_zeros::<u16>(tables.len() * self.d.hp)?;
        let iota = s.clone_htod(&(0..tables.len() as u32).collect::<Vec<_>>())?;
        for (i, tb) in tables.iter_mut().enumerate() {
            for o in tb.iter_mut().filter(|o| o.ty == OP_GEMV && o.in_mode == IN_EMBED) {
                o.x = rows.device_ptr(&s).0;
                o.p[0] = iota.device_ptr(&s).0 + 4 * i as u64;
            }
        }
        let ple = self.gemma.as_ref().and_then(|g| g.ple_file.as_ref()).map(|f| f.rows(tables.len())).transpose()?;
        if let Some(b) = &ple {
            for (i, tb) in tables.iter_mut().enumerate() {
                for o in tb.iter_mut().filter(|o| o.ty == OP_PLE) {
                    o.p[0] = b.dev;
                    o.p[1] = iota.device_ptr(&s).0 + 4 * i as u64;
                }
            }
        }
        self.split_bits.as_mut().unwrap().pf_rows = Some((rows, iota, ple));
        Ok(())
    }

    /// Gemma: the per-layer rows of `ids` where the draft (the first) and the check look them up.
    fn ple_rows(&mut self, ids: &[u32]) -> Result<()> {
        let Some(g) = self.gemma.as_mut() else { return Ok(()) };
        self.stream.synchronize()?;
        g.ple_file.as_ref().unwrap().fill(ids, crate::bitsplit::MAX_CHECK, g.table.as_mut().unwrap())
    }

    /// Prefill: the exact embedding rows (and Gemma's per-layer rows) of the chunk's tokens.
    pub(super) fn split_pf_embed(&mut self, toks: u64, ids: &[u32]) -> Result<()> {
        let n = ids.len();
        if let Some(f) = self.gemma.as_ref().and_then(|g| g.ple_file.as_ref()) {
            self.stream.synchronize()?;
            let cap = self.prefill.as_ref().unwrap().t;
            f.fill(ids, cap, self.split_bits.as_mut().unwrap().pf_rows.as_mut().unwrap().2.as_mut().unwrap())?;
        }
        let sp = self.split_bits.as_ref().unwrap();
        let Mat::Split(emb) = self.embed.as_ref().unwrap().inner() else { unreachable!() };
        let rows = sp.pf_rows.as_ref().unwrap().0.device_ptr(&self.stream).0;
        embed_rows(&self.stream, (&sp.embed, sp.embed_smem), emb, self.d.hp, toks, n, rows)
    }

    pub fn split_stats(&self) -> Option<SplitStats> {
        self.split_bits.as_ref().map(|s| s.stats)
    }

    /// Page-locked host RAM of the weights.
    pub fn split_host_bytes(&self) -> usize {
        self.split_mats().values().map(|m| m.low_len).sum()
    }

    /// VRAM of the scratch, staging and activation buffers of the exact pass.
    pub fn split_buffer_bytes(&self) -> usize {
        self.split_bits.as_ref().and_then(|s| s.exact.as_ref()).map_or(0, |e| {
            let states: usize = e.replay.base.iter().chain(&e.replay._rings).chain(e.spec.snaps.iter().map(|s| &s.1)).map(|b| b.len() * 4).sum();
            e.w.len() * 2 + e.low.iter().map(|l| l.len()).sum::<usize>() + e.region.len() + states
        })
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
