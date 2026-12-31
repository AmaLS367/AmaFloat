//! MoE expert packing, placement across VRAM/RAM/SSD, and hot-expert cache.
use super::*;

/// One MoE layer's routed experts packed one after the other (256-byte aligned).
pub(super) struct ExpertPack {
    pub(super) buf: Vec<u8>,
    /// Per expert: offset in `buf`, size, offsets of its arrays from its start (hz: gate_up
    /// stream, gate_up low bytes, down stream, down low bytes; BF16: gate_up, down).
    pub(super) off: Vec<usize>,
    pub(super) size: Vec<usize>,
    pub(super) parts: Vec<[u64; 4]>,
}

impl ExpertPack {
    pub(super) fn new<'a>(experts: impl Iterator<Item = Vec<&'a [u8]>>) -> Self {
        let mut p = Self { buf: Vec::new(), off: Vec::new(), size: Vec::new(), parts: Vec::new() };
        for arrays in experts {
            p.buf.resize(p.buf.len().next_multiple_of(256), 0);
            let start = p.buf.len();
            let mut parts = [0u64; 4];
            for (j, a) in arrays.iter().enumerate() {
                p.buf.resize(p.buf.len().next_multiple_of(256), 0);
                parts[j] = (p.buf.len() - start) as u64;
                p.buf.extend_from_slice(a);
            }
            p.off.push(start);
            p.size.push(p.buf.len() - start);
            p.parts.push(parts);
        }
        p
    }

    /// Point expert `e`'s records (HMat, or the matrix pointer in element 0) at its copy at `at`.
    pub(super) fn point(&self, hz: bool, e: usize, at: u64, gu: &mut [u64; 6], dn: &mut [u64; 6]) {
        let p = &self.parts[e];
        if hz {
            (gu[0], gu[2], dn[0], dn[2]) = (at + p[0], at + p[1], at + p[2], at + p[3]);
        } else {
            (gu[0], dn[0]) = (at + p[0], at + p[1]);
        }
    }
}

/// A MoE layer's routed experts: where they live and the records the kernels read.
pub(super) struct XLayer {
    /// Host address (copy source; 0 = in VRAM) and device address of the packed experts.
    pub(super) src: usize,
    pub(super) base: u64,
    /// Layout only (the bytes were uploaded).
    pub(super) pack: ExpertPack,
    /// The records the kernel reads (VRAM) and their host copies.
    pub(super) gu_tab: u64,
    pub(super) dn_tab: u64,
    pub(super) gu_rec: Vec<[u64; 6]>,
    pub(super) dn_rec: Vec<[u64; 6]>,
}

/// Slices per gate_up and down of the `--hz` expert file at `path`, at most `max`. The kernels
/// take any counts, so a file made with others than this build would choose stays good.
pub(super) fn expert_file_slices(path: &Path, max: (usize, usize)) -> Result<Option<(usize, usize)>> {
    if !path.exists() {
        return Ok(None);
    }
    let key = ExpertFile::key(path)?;
    let u = key.split_once(&format!(" hz {HZ_ROWS} {HZ_LB} ")).and_then(|(_, u)| u.split_once(' '));
    let u = u.and_then(|(a, b)| Some((a.parse().ok()?, b.parse().ok()?)));
    Ok(u.filter(|u| (1..=max.0).contains(&u.0) && (1..=max.1).contains(&u.1)))
}

/// The expert file at `path` for this checkpoint, layout and GPU; written first if there is none.
/// A layer's `small` blob (hz): per matrix, the gate_ups then the downs, the offsets of its
/// slice offsets and code table and its slices and rows (u64 [3]); padded to 256; those arrays.
pub(super) fn open_expert_file(path: &Path, w: &HashMap<String, RawTensor>, enc: &Enc, c: &Config, u: (usize, usize)) -> Result<ExpertFile> {
    let (ne, h, im) = (c.num_experts, c.hidden_size, c.moe_intermediate_size);
    let names: Vec<[String; 2]> =
        (0..c.num_hidden_layers).map(|i| ["gate_up_proj", "down_proj"].map(|n| format!("model.language_model.layers.{i}.mlp.experts.{n}"))).collect();
    let get = |n: &String| w.get(n).with_context(|| format!("missing tensor {n}"));
    let mut other: Vec<&String> = w.keys().filter(|n| !n.contains(".experts.") && !n.contains("ngram_embedding")).collect();
    other.sort();
    ensure!(!other.is_empty(), "checkpoint has no model weights");
    let mut sum = 0u64;
    for n in other {
        let id = ((crc32fast::hash(n.as_bytes()) as u64) << 32) | w[n].unedited().fingerprint()? as u64;
        sum = sum.rotate_left(7).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ id;
    }
    let layout = if enc.hz { format!("hz {HZ_ROWS} {HZ_LB} {} {}", u.0, u.1) } else { "bf16".into() };
    let key = format!("qwen4 {}x{ne} {h}x{im} {sum:016x} {layout}", names.len());
    let verify = env_or("AMAF_Q4_SSD_VERIFY", 1u32) != 0;
    if !path.exists() {
        for n in names.iter().flatten() {
            get(n)?;
        }
        crate::runtime::note!("writing the experts to {} (once)", path.display());
        let mut out = Writer::create(path, &key, ne)?;
        for n in names.iter().flatten() {
            out.source(get(n)?.unedited().fingerprint()?);
        }
        for [gu, dn] in &names {
            let small = pack_layer(enc, c, u, Gates::Values(&get(gu)?.unedited().bf16()?), &get(dn)?.unedited().bf16()?, |b, parts| out.expert(b, parts))?;
            out.end_layer(&small)?;
        }
        out.finish()?;
    }
    let file = ExpertFile::open_with_verify(path, &key, verify)?;
    ensure!(file.layers() == names.len() && file.entries().len() == names.len() * ne, "{}: expert count mismatch", path.display());
    // The key covers the other tensors: a checkpoint may come without its experts, but those
    // it has must be the ones in the file.
    for (j, n) in names.iter().flatten().enumerate() {
        if let Some(t) = w.get(n) {
            ensure!(file.sources().get(j) == Some(&t.unedited().fingerprint()?), "{}: made from another checkpoint ({n} differs)", path.display());
        }
    }
    let edited = |n: &String| w.get(n).is_some_and(|t| matches!(t.bytes, Bytes::Edited(..)));
    let layers: Vec<usize> = (0..names.len()).filter(|&l| names[l].iter().any(edited)).collect();
    if layers.is_empty() {
        return Ok(file);
    }

    // An overlay changes these layers' experts: their new ends go to a second file.
    let mut patch = path.as_os_str().to_owned();
    patch.push(".overlay");
    let patch = std::path::PathBuf::from(patch);
    let mut sources = Vec::new();
    for n in layers.iter().flat_map(|&l| &names[l]) {
        sources.push(get(n)?.fingerprint()?);
    }
    let key = format!("{key} overlay {:08x}", crc32fast::hash(bytemuck::cast_slice(&sources)));
    // An expert is its gate_ups, then its downs.
    let downs = if enc.hz { 2 } else { 1 };
    let head = |l: usize, parts: &[u64; 4]| if edited(&names[l][0]) { 0 } else { parts[downs] as usize / ALIGN * ALIGN };
    if let Ok(p) = ExpertFile::open_with_verify(&patch, &key, verify) {
        return file.with_patch(p);
    }
    let old = |l: usize| &file.entries()[l * ne..(l + 1) * ne];
    let need: u64 = layers.iter().flat_map(|&l| old(l).iter().map(move |e| (e.read_len() - head(l, &e.parts)) as u64)).sum();
    let _ = std::fs::remove_file(&patch);
    let dir = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let free = fs2::available_space(dir)?;
    ensure!(need + need / 50 + (64 << 20) <= free, "the overlay's experts need {} MiB in {}, {} MiB are free", need >> 20, dir.display(), free >> 20);
    crate::runtime::note!("writing the overlay's experts to {} (once, {} MiB)", patch.display(), need >> 20);
    let mut out = Writer::create(&patch, &key, ne)?;
    sources.iter().for_each(|&s| out.source(s));
    for l in layers {
        let new;
        let gates = if edited(&names[l][0]) {
            new = get(&names[l][0])?.bf16()?;
            Gates::Values(&new)
        } else {
            Gates::Kept(&file, l)
        };
        let small = pack_layer(enc, c, u, gates, &get(&names[l][1])?.bf16()?, |b, parts| out.patched(b, parts, head(l, &parts)))?;
        out.end_patched_layer(l, &small)?;
    }
    out.finish()?;
    file.with_patch(ExpertFile::open_with_verify(&patch, &key, true)?)
}

/// Where `pack_layer` gets the gate_ups from.
pub(super) enum Gates<'a> {
    Values(&'a [u16]),
    /// As they are packed in this layer of the file.
    Kept(&'a ExpertFile, usize),
}

/// The experts of a layer as they go to the file, one by one to `put`; its `small` blob.
pub(super) fn pack_layer(
    enc: &Enc,
    c: &Config,
    u: (usize, usize),
    gates: Gates,
    dn: &[u16],
    mut put: impl FnMut(&[u8], [u64; 4]) -> Result<()>,
) -> Result<Vec<u8>> {
    let (ne, h, im) = (c.num_experts, c.hidden_size, c.moe_intermediate_size);
    let (sg, sd) = (2 * im * h, h * im);
    ensure!(dn.len() == ne * sd && !matches!(gates, Gates::Values(g) if g.len() != ne * sg), "expert sizes");
    let kept_small = match gates {
        Gates::Kept(f, l) if enc.hz => f.small(l)?,
        _ => Vec::new(),
    };
    let (mut recs, mut small) = (vec![[0u64; 3]; 2 * ne], Vec::new());
    // A matrix: the arrays packed with the expert, those of the `small` blob, slices and rows.
    type Coded<'a> = (Vec<Cow<'a, [u8]>>, [Cow<'a, [u8]>; 2], u64);
    let code = |v: &[u16], n: usize, k: usize, slices: usize| -> Result<Coded<'static>> {
        let l = Enc::encode(v, n, k, slices, 0)?.0;
        let bytes = |b: &[u8]| Cow::Owned(b.to_vec());
        let small = [bytes(bytemuck::cast_slice(&l.slice_off)), bytes(bytemuck::cast_slice(&l.lut))];
        Ok((vec![bytes(bytemuck::cast_slice(&l.stream)), Cow::Owned(l.lo)], small, l.slices as u64 | (n as u64) << 32))
    };
    let plain = |v| -> Coded { (vec![Cow::Borrowed(bytemuck::cast_slice(v))], Default::default(), 0) };
    let hz = enc.hz;
    let matrices = |e: usize| -> Result<[Coded; 2]> {
        let d = &dn[e * sd..(e + 1) * sd];
        let gate = match gates {
            Gates::Values(g) if hz => code(&g[e * sg..(e + 1) * sg], 2 * im, h, u.0)?,
            Gates::Values(g) => plain(&g[e * sg..(e + 1) * sg]),
            Gates::Kept(f, l) => {
                // Its arrays with the padding after them: packed again, they stay where they were.
                let (b, p) = (f.expert(l * ne + e)?, f.entries()[l * ne + e].parts);
                let cut = |a: u64, z: u64| b.get(a as usize..z as usize).map(|x| Cow::Owned(x.to_vec())).context("expert file: bad offsets");
                if hz {
                    let r = |j: usize| -> [u64; 3] { bytemuck::pod_read_unaligned(&kept_small[j * 24..][..24]) };
                    let (g, d) = (r(e), r(ne + e));
                    let small = |a: u64, z: u64| kept_small.get(a as usize..z as usize).map(|x| Cow::Owned(x.to_vec())).context("expert file: bad offsets");
                    let base = (2 * ne * 24).next_multiple_of(256) as u64;
                    (vec![cut(p[0], p[1])?, cut(p[1], p[2])?], [small(base + g[0], base + g[1])?, small(base + g[1], base + d[0])?], g[2])
                } else {
                    (vec![cut(p[0], p[1])?], Default::default(), 0)
                }
            }
        };
        Ok([gate, if hz { code(d, h, im, u.1)? } else { plain(d) }])
    };
    // A few experts at a time: the coded ones wait in host memory.
    for e0 in (0..ne).step_by(16) {
        let coded: Vec<_> = (e0..ne.min(e0 + 16)).into_par_iter().map(matrices).collect::<Result<_>>()?;
        for (e, m) in (e0..).zip(&coded) {
            let p = ExpertPack::new(std::iter::once(m.iter().flat_map(|m| &m.0).map(|a| &a[..]).collect()));
            put(&p.buf, p.parts[0])?;
            if !enc.hz {
                continue;
            }
            for (j, (_, [off, lut], dims)) in [e, ne + e].into_iter().zip(m) {
                let mut push = |b: &[u8]| {
                    small.resize(small.len().next_multiple_of(256), 0u8);
                    small.extend_from_slice(b);
                    (small.len() - b.len()) as u64
                };
                recs[j] = [push(off), push(lut), *dims];
            }
        }
    }
    let mut blob = Vec::new();
    if enc.hz {
        blob.extend_from_slice(bytemuck::cast_slice(&recs));
        blob.resize(blob.len().next_multiple_of(256), 0);
        blob.extend_from_slice(&small);
    }
    Ok(blob)
}

/// Room for one expert: device address, host address (0 = in VRAM) and bytes.
#[derive(Clone, Copy)]
pub(super) struct Slot {
    pub(super) at: u64,
    pub(super) host: usize,
    pub(super) cap: usize,
}

/// Take the smallest free slot that holds `size` bytes.
pub(super) fn take_fit(free: &mut Vec<Slot>, size: usize) -> Option<Slot> {
    let j = (0..free.len()).filter(|&j| free[j].cap >= size).min_by_key(|&j| free[j].cap)?;
    Some(free.swap_remove(j))
}

/// Expert `i` on its way into VRAM slot `to`; `out`: the expert leaving VRAM and its new home.
pub(super) struct Move {
    pub(super) i: usize,
    pub(super) to: Slot,
    pub(super) out: Option<(usize, Slot)>,
}

/// Expert cache (`--expert-cache`): VRAM slots for the experts used most of late (score = usage
/// counts decayed per step), the others in mapped host memory. An expert is in one place only:
/// one that enters VRAM trades places with one that leaves it. After each step the host reads
/// the routing counters and starts the copies of such pairs, both ways at once, on side streams
/// into spare slots, in batches of COPY_BATCH with an event each. Both experts are read from
/// where they were until their batch has landed (checked at the next update, no waiting); the
/// slots they left are the next spares. Results do not depend on the placement.
///
/// AMAF_EC_COPIES=1: host memory keeps every expert, so nothing is written back (more RAM).
pub(super) struct ExpertCache {
    pub(super) hz: bool,
    pub(super) ne: usize,
    pub(super) layers: Vec<XLayer>,
    /// Host memory keeps every expert.
    pub(super) copies: bool,
    /// Per (layer, expert): its VRAM slot once its copy has landed, its slot in host memory.
    pub(super) slot: Vec<Option<Slot>>,
    pub(super) home: Vec<Option<Slot>>,
    /// Spare slots (none with `copies`).
    pub(super) free_dev: Vec<Slot>,
    pub(super) free_host: Vec<Slot>,
    /// The copies in flight (batches and their events, the batch being filled) and the experts
    /// they move.
    pub(super) pending: std::collections::VecDeque<(Vec<Move>, CudaEvent)>,
    pub(super) batch: Vec<Move>,
    pub(super) busy: Vec<bool>,
    /// AMAF_EC_BLOCK=1: wait for every copy in flight (A/B).
    pub(super) block: bool,
    /// Copies into VRAM, copies out of it.
    pub(super) side: Arc<CudaStream>,
    pub(super) back: Arc<CudaStream>,
    pub(super) score: Vec<f32>,
    pub(super) decay: f32,
    pub(super) margin: f32,
    pub(super) max_swaps: usize,
    pub(super) swaps: u64,
}

/// Expert cache copies per event.
pub(super) const COPY_BATCH: usize = 64;
/// Spare slots in VRAM and in host memory: two steps' swaps.
pub(super) const SPARE: usize = 64;

pub(crate) fn env_or<T: std::str::FromStr>(name: &str, default: T) -> T {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

/// Experts of the next layer that are read ahead (at most 16: OP_ASK's mailbox). Not all it will
/// use: the least likely ones are often wrong and take SSD and PCIe time from those needed
/// (Qwen4-35B, RTX 3050: 6 of 8 +7 % tok/s over 8; 12 is 16 % slower).
pub(crate) fn guess_width(topk: usize) -> usize {
    env_or("AMAF_Q4_SSD_GUESS_K", (topk * 3).div_ceil(4)).clamp(1, 16)
}

/// Where the expert cache puts every expert while the layers load.
#[derive(Default)]
pub(super) struct Places {
    pub(super) slot: Vec<Option<Slot>>,
    pub(super) home: Vec<Option<Slot>>,
    pub(super) free_dev: Vec<Slot>,
    pub(super) free_host: Vec<Slot>,
    /// Slot size: the largest expert so far. The spares come last, so they hold any expert.
    pub(super) stride: usize,
    pub(super) dev_bytes: usize,
    pub(super) host_bytes: usize,
}

impl Places {
    /// Place a layer's experts, each once: an even share of the `budget` left in VRAM, the rest
    /// in host memory. `left`: layers to go, with this one.
    pub(super) fn layer(&mut self, mem: &mut Mem, pack: &ExpertPack, budget: usize, left: usize) -> Result<()> {
        let ne = pack.off.len();
        self.stride = pack.size.iter().copied().max().unwrap_or(0).next_multiple_of(256).max(self.stride);
        let n_dev = (budget.saturating_sub(self.dev_bytes) / left / self.stride.max(1)).min(ne);
        // No spares when nothing is left outside VRAM.
        let all_in = n_dev == ne && self.home.iter().all(|h| h.is_none());
        let spare = if left == 1 && !all_in { n_dev.min(SPARE) } else { 0 };
        let inside = n_dev - spare;
        let one = |e: usize| &pack.buf[pack.off[e]..pack.off[e] + pack.size[e]];
        let stride = self.stride;
        if n_dev > 0 {
            let s = mem.stream.clone();
            let mut b = s.alloc_zeros::<u8>(n_dev * stride)?;
            for e in 0..inside {
                s.memcpy_htod(one(e), &mut b.slice_mut(e * stride..e * stride + pack.size[e]))?;
            }
            let at = b.device_ptr(&s).0;
            let slots = (0..n_dev).map(|j| Slot { at: at + (j * stride) as u64, host: 0, cap: stride });
            self.slot.extend(slots.clone().take(inside).map(Some));
            self.free_dev.extend(slots.skip(inside));
            self.dev_bytes += n_dev * stride;
            mem.dev_bytes += n_dev * stride;
            mem.keep.push(Buf::Dev(b));
        }
        self.slot.resize(self.home.len() + ne, None);
        self.home.resize(self.home.len() + inside, None);
        let n_host = ne - inside + spare;
        if n_host > 0 {
            let len = n_host * stride;
            let mut parts: Vec<(usize, &[u8])> = (inside..ne).map(|e| ((e - inside) * stride, one(e))).collect();
            parts.push((len, &[]));
            let p = Pinned::from_parts(&parts)?;
            let slots = (0..n_host).map(|j| Slot { at: p.dev + (j * stride) as u64, host: p.host_ptr() as usize + j * stride, cap: stride });
            self.home.extend(slots.clone().take(ne - inside).map(Some));
            self.free_host.extend(slots.skip(ne - inside));
            self.host_bytes += len;
            mem.host_bytes += len;
            mem.keep.push(Buf::Host(p, len));
        }
        Ok(())
    }

    /// AMAF_EC_COPIES: every expert in host memory (`layers`), `budget` bytes of empty slots.
    pub(super) fn copies(mem: &mut Mem, layers: &[XLayer], budget: usize) -> Result<Self> {
        let stride = layers.iter().flat_map(|l| l.pack.size.iter().copied()).max().unwrap_or(0).next_multiple_of(256).max(256);
        let home: Vec<_> = layers
            .iter()
            .flat_map(|l| l.pack.off.iter().zip(&l.pack.size).map(|(&o, &n)| Some(Slot { at: l.base + o as u64, host: l.src + o, cap: n })))
            .collect();
        let n = (budget / stride).min(home.len());
        let at = mem.zeros(n * stride, false)?.0;
        Ok(Self {
            slot: vec![None; home.len()],
            free_dev: (0..n).map(|j| Slot { at: at + (j * stride) as u64, host: 0, cap: stride }).collect(),
            stride,
            dev_bytes: n * stride,
            home,
            ..Self::default()
        })
    }
}

impl ExpertCache {
    pub(super) fn new(stream: &Arc<CudaStream>, hz: bool, ne: usize, layers: Vec<XLayer>, places: Places, copies: bool) -> Result<Self> {
        let n = places.slot.len();
        let mut c = Self {
            hz,
            ne,
            layers,
            copies,
            slot: places.slot,
            home: places.home,
            free_dev: places.free_dev,
            free_host: places.free_host,
            pending: Default::default(),
            batch: Vec::new(),
            busy: vec![false; n],
            block: env_or("AMAF_EC_BLOCK", 0u32) != 0,
            side: stream.fork()?,
            back: stream.fork()?,
            score: vec![0.0; n],
            decay: env_or("AMAF_EC_DECAY", 0.95),
            margin: env_or("AMAF_EC_MARGIN", 0.5),
            max_swaps: env_or("AMAF_EC_SWAPS", 32),
            swaps: 0,
        };
        if copies {
            // Start with the same number of experts in every layer.
            let nl = c.layers.len();
            for (s, to) in std::mem::take(&mut c.free_dev).into_iter().enumerate() {
                c.start(Move { i: (s % nl) * ne + s / nl, to, out: None })?;
            }
            c.settle(stream)?;
            c.swaps = 0;
        } else {
            for i in 0..n {
                c.point(stream, i)?;
            }
            stream.synchronize()?;
        }
        Ok(c)
    }

    pub(super) fn size(&self, i: usize) -> usize {
        self.layers[i / self.ne].pack.size[i % self.ne]
    }

    /// Point expert `i`'s records at where it is, ordered on `stream`.
    pub(super) fn point(&mut self, stream: &CudaStream, i: usize) -> Result<()> {
        let (hz, e) = (self.hz, i % self.ne);
        let at = self.slot[i].or(self.home[i]).context("an expert without a place")?.at;
        let l = &mut self.layers[i / self.ne];
        let (mut gu, mut dn) = (l.gu_rec[e], l.dn_rec[e]);
        l.pack.point(hz, e, at, &mut gu, &mut dn);
        (l.gu_rec[e], l.dn_rec[e]) = (gu, dn);
        let rl = if hz { 6 } else { 1 };
        for (tab, rec) in [(l.gu_tab, gu), (l.dn_tab, dn)] {
            // SAFETY: the table holds E records of rl u64; a pageable source is staged before
            // the call returns.
            unsafe {
                cu::cuMemcpyHtoDAsync_v2(tab + (e * rl * 8) as u64, rec.as_ptr() as *const std::ffi::c_void, rl * 8, stream.cu_stream()).result()?;
            }
        }
        Ok(())
    }

    /// Start the copies of `m`.
    pub(super) fn start(&mut self, m: Move) -> Result<()> {
        let from = self.home[m.i].context("an expert without a home")?;
        // SAFETY: host slots are page-locked and live as long as the model; both slots hold
        // the expert; no step reads the target slot (see `update`).
        unsafe {
            cu::cuMemcpyHtoDAsync_v2(m.to.at, from.host as *const std::ffi::c_void, self.size(m.i), self.side.cu_stream()).result()?;
        }
        self.busy[m.i] = true;
        if let Some((v, h)) = m.out {
            let from = self.slot[v].context("an expert without a slot")?;
            // SAFETY: as above.
            unsafe {
                cu::cuMemcpyDtoHAsync_v2(h.host as *mut std::ffi::c_void, from.at, self.size(v), self.back.cu_stream()).result()?;
            }
            self.busy[v] = true;
        }
        self.swaps += 1;
        self.batch.push(m);
        if self.batch.len() >= COPY_BATCH {
            self.close()?;
        }
        Ok(())
    }

    pub(super) fn close(&mut self) -> Result<()> {
        if !self.batch.is_empty() {
            if !self.copies {
                self.side.join(&self.back)?;
            }
            let ev = self.side.record_event(None)?;
            self.pending.push_back((std::mem::take(&mut self.batch), ev));
        }
        Ok(())
    }

    /// Point at the copies that have landed (record writes ordered on `stream`).
    pub(super) fn finish(&mut self, stream: &CudaStream) -> Result<()> {
        while let Some((_, ev)) = self.pending.front() {
            if self.block {
                ev.synchronize()?;
            } else if !ev.try_is_complete()? {
                break;
            }
            let (b, _) = self.pending.pop_front().unwrap();
            for m in b {
                self.slot[m.i] = Some(m.to);
                self.busy[m.i] = false;
                self.point(stream, m.i)?;
                if !self.copies {
                    self.free_host.extend(self.home[m.i].take());
                }
                if let Some((v, h)) = m.out {
                    self.home[v] = Some(h);
                    self.free_dev.extend(self.slot[v].take());
                    self.busy[v] = false;
                    self.point(stream, v)?;
                }
            }
        }
        Ok(())
    }

    /// Wait for every copy and point at it.
    pub(super) fn settle(&mut self, stream: &CudaStream) -> Result<()> {
        self.close()?;
        self.side.synchronize()?;
        self.finish(stream)
    }

    /// After `steps` steps (the GPU idle): `used` = selections per (layer, expert) since the
    /// last call. Swap the most used experts outside VRAM for the least used inside: up to
    /// max_swaps per step, at most 4 steps' worth at once, but after a batched prompt as many
    /// as updates every 16 of its tokens would have made.
    pub(super) fn update(&mut self, stream: &CudaStream, used: &[u32], steps: usize) -> Result<()> {
        self.finish(stream)?;
        let d = self.decay.powi(steps as i32);
        for (sc, &u) in self.score.iter_mut().zip(used) {
            *sc = *sc * d + u as f32;
        }
        let mut k = self.max_swaps * steps.min(4).max(steps / 4);
        loop {
            let n = self.swap(stream, k)?;
            k -= n;
            // After a prompt: rounds of as many swaps as there are spares.
            if self.copies || steps <= 16 || n == 0 || k == 0 {
                return Ok(());
            }
            self.settle(stream)?;
        }
    }

    /// Start up to `k` swaps; how many.
    pub(super) fn swap(&mut self, stream: &CudaStream, k: usize) -> Result<usize> {
        let k = if self.copies { k } else { k.min(self.free_dev.len()).min(self.free_host.len()) };
        let sc = &self.score;
        let mut cand: Vec<usize> = (0..sc.len()).filter(|&i| self.slot[i].is_none() && !self.busy[i] && sc[i] > 0.0).collect();
        let mut vict: Vec<usize> = (0..sc.len()).filter(|&i| self.slot[i].is_some() && !self.busy[i]).collect();
        let k = k.min(cand.len()).min(vict.len());
        if k == 0 {
            return Ok(0);
        }
        cand.select_nth_unstable_by(k - 1, |a, b| sc[*b].total_cmp(&sc[*a]));
        cand.truncate(k);
        cand.sort_by(|a, b| sc[*b].total_cmp(&sc[*a]));
        vict.select_nth_unstable_by(k - 1, |a, b| sc[*a].total_cmp(&sc[*b]));
        vict.truncate(k);
        vict.sort_by(|a, b| sc[*a].total_cmp(&sc[*b]));
        let mut n = 0;
        for (&c, &v) in cand.iter().zip(&vict) {
            if self.score[c] <= self.score[v] + self.margin {
                break;
            }
            let m = if self.copies {
                // v's copy is unused from the next step on (the record write is ordered before
                // it on `stream`, and this step is done), so its slot can be overwritten now.
                let to = self.slot[v].take().unwrap();
                self.point(stream, v)?;
                Move { i: c, to, out: None }
            } else {
                // The spares were left at a `finish` before this step's end: nothing reads them.
                let (nc, nv) = (self.size(c), self.size(v));
                let Some(to) = take_fit(&mut self.free_dev, nc) else { continue };
                let Some(h) = take_fit(&mut self.free_host, nv) else {
                    self.free_dev.push(to);
                    continue;
                };
                Move { i: c, to, out: Some((v, h)) }
            };
            self.start(m)?;
            n += 1;
        }
        self.close()?;
        Ok(n)
    }
}
