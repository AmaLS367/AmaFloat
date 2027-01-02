//! Compressed KV-cache pool (`--kvz`), row save/restore, and ring-window helpers.
use super::*;

/// u16 elements of one K or V cache: bf16 [nkv][ctx][hd], or KVZ planes (kvz.cuh:
/// 1.5 hd + 8 bytes per row; rows wider than 256 as sub-rows of 256, kvz_cache).
pub(super) fn kv_len(nkv: usize, ctx: usize, hd: usize, kvz: bool) -> usize {
    let sub = if hd > 256 { hd / 256 } else { 1 };
    if kvz { nkv * sub * ctx * (hd / sub * 3 / 2 + 8) / 2 } else { nkv * ctx * hd }
}

/// Positions written past `host_pos` at most: drafts under check and the tokens that fill a pass.
pub(super) const RING_SLACK: usize = 64;

/// Tokens per prefill GEMM, whatever the weight format: the length picks cuBLAS's kernels, and
/// with them the last bits of the logits.
pub(super) fn prefill_len() -> usize {
    std::env::var("AMAF_PREFILL_T").ok().and_then(|v| v.parse().ok()).unwrap_or(512).max(1)
}

/// Tokens per decoded (`--hz`) or copied (`host`) matrix in prefill, in GEMMs of `g`:
/// AMAF_PREFILL_SPAN. Longer spans take more activation buffers, not other logits.
pub(super) fn prefill_span(g: usize, host: bool) -> usize {
    std::env::var("AMAF_PREFILL_SPAN").ok().and_then(|v| v.parse().ok()).unwrap_or(if host { 4 * g } else { 2 * g }).max(g)
}

/// KV rows per head of a layer with this attention window (0: none). A windowed layer keeps the
/// position p in row p % rows (kvz.cuh): the window, a prefill chunk (its K / V are all written
/// before its first token attends) and `RING_SLACK`. `chunk` None: no rings.
pub(super) fn ring_rows(window: usize, ctx: usize, chunk: Option<usize>) -> usize {
    match chunk {
        Some(t) if window > 0 => ctx.min(window + t + RING_SLACK),
        _ => ctx,
    }
}

/// What the KV rings of a sequence hold, besides its position.
#[derive(Clone, Copy, Default)]
pub(super) struct RingPos {
    /// The oldest position restored from a snapshot.
    pub(super) from: usize,
    /// The highest position before a rewind.
    pub(super) high: usize,
}

/// KVZ overflow pool (rows with more than three escapes, stored raw; kvz.cuh) and the modules
/// whose globals point at it. The kernels bump-allocate it. Decode: the host keeps an upper
/// bound of the use (`used`) and grows the pool before a step could exceed it. Prefill chunks
/// (worst case far too large to reserve) are checked afterwards: if the pool ran out, the
/// counter holds what the chunk needed; the pool grows and the chunk runs again.
pub(crate) struct KvzPool {
    pub(super) pool: CudaSlice<u8>,
    /// Capacity and upper bound of use, in 16-byte units.
    pub(super) cap: usize,
    pub(crate) used: usize,
    pub(crate) mods: Vec<Arc<CudaModule>>,
    /// Most units one decode step can allocate (a prefill token: fewer).
    pub(crate) step: usize,
    /// Units in use after the last reset or restore, when none were stale.
    pub(super) live: usize,
}

impl KvzPool {
    /// A pool of `cap` units (AMAF_KVZ_POOL overrides it) for decode steps of up to `step` units.
    pub(crate) fn new(s: &Arc<CudaStream>, step: usize, cap: usize) -> Result<Self> {
        // AMAF_KVZ_POOL: initial capacity in 16-byte units (tests of the regrow paths).
        let cap = std::env::var("AMAF_KVZ_POOL").ok().and_then(|v| v.parse().ok()).unwrap_or(cap);
        Ok(KvzPool { pool: s.alloc_zeros::<u8>(cap * 16)?, cap, used: 0, mods: Vec::new(), step, live: 0 })
    }

    // get_global uses the current CUDA context before the stream copy binds it.
    fn set_globals(&self, s: &Arc<CudaStream>, m: &Arc<CudaModule>) -> Result<()> {
        s.context().bind_to_thread()?;
        let ptr = self.pool.device_ptr(s).0;
        s.memcpy_htod(&ptr.to_le_bytes(), &mut m.get_global("g_kvz_pool", s)?)?;
        s.memcpy_htod(&(self.cap as u32).to_le_bytes(), &mut m.get_global("g_kvz_cap", s)?)?;
        s.memcpy_htod(&1i32.to_le_bytes(), &mut m.get_global("g_kvz", s)?)?;
        Ok(())
    }

    pub(crate) fn add_module(&mut self, s: &Arc<CudaStream>, m: Arc<CudaModule>) -> Result<()> {
        self.set_globals(s, &m)?;
        self.mods.push(m);
        Ok(())
    }

    /// (units allocated, error flag) as the writing module (the first) has them.
    pub(crate) fn counters(&self, s: &Arc<CudaStream>) -> Result<(usize, u32)> {
        s.context().bind_to_thread()?;
        let m = &self.mods[0];
        let (mut c, mut e) = ([0u8; 4], [0u8; 4]);
        s.memcpy_dtoh(&m.get_global("g_kvz_cnt", s)?, &mut c)?;
        s.memcpy_dtoh(&m.get_global("g_kvz_err", s)?, &mut e)?;
        Ok((u32::from_le_bytes(c) as usize, u32::from_le_bytes(e)))
    }

    /// Capacity at least `units` (the first `keep` units are copied).
    pub(crate) fn grow(&mut self, s: &Arc<CudaStream>, units: usize, keep: usize) -> Result<()> {
        if units <= self.cap {
            return Ok(());
        }
        let cap = (self.cap * 2).max(units);
        let mut pool = s.alloc_zeros::<u8>(cap * 16)?;
        if keep > 0 {
            s.memcpy_dtod(&self.pool.slice(..keep * 16), &mut pool.slice_mut(..keep * 16))?;
        }
        self.pool = pool;
        self.cap = cap;
        for m in &self.mods {
            self.set_globals(s, m)?;
        }
        Ok(())
    }

    /// Before a launch that may allocate `need` units.
    pub(crate) fn reserve(&mut self, s: &Arc<CudaStream>, need: usize) -> Result<()> {
        if self.used + need <= self.cap {
            self.used += need;
            return Ok(());
        }
        let (cnt, err) = self.counters(s)?;
        ensure!(err == 0, "KVZ overflow pool exhausted (a bug: the host reserves ahead)");
        self.grow(s, cnt + need + self.step * 16, cnt)?;
        self.used = cnt + need;
        Ok(())
    }

    /// Module `to` continues where module `from` left the pool's counters.
    pub(crate) fn copy_counters(&self, s: &Arc<CudaStream>, from: &Arc<CudaModule>, to: &Arc<CudaModule>) -> Result<()> {
        s.context().bind_to_thread()?;
        for g in ["g_kvz_cnt", "g_kvz_err"] {
            let src = from.get_global(g, s)?;
            s.memcpy_dtod(&src, &mut to.get_global(g, s)?)?;
        }
        Ok(())
    }

    pub(crate) fn set_counters(&self, s: &Arc<CudaStream>, cnt: usize) -> Result<()> {
        s.context().bind_to_thread()?;
        let m = &self.mods[0];
        s.memcpy_htod(&(cnt as u32).to_le_bytes(), &mut m.get_global("g_kvz_cnt", s)?)?;
        s.memcpy_htod(&[0u8; 4], &mut m.get_global("g_kvz_err", s)?)?;
        Ok(())
    }

    pub(crate) fn reset(&mut self, s: &Arc<CudaStream>) -> Result<()> {
        s.context().bind_to_thread()?;
        for m in &self.mods {
            s.memcpy_htod(&[0u8; 4], &mut m.get_global("g_kvz_cnt", s)?)?;
            s.memcpy_htod(&[0u8; 4], &mut m.get_global("g_kvz_err", s)?)?;
        }
        self.used = 0;
        self.live = 0;
        Ok(())
    }

    /// The rows in use.
    pub(crate) fn read(&self, s: &Arc<CudaStream>) -> Result<Vec<u16>> {
        let (cnt, err) = self.counters(s)?;
        ensure!(err == 0, "KVZ overflow pool exhausted (a bug: the host reserves ahead)");
        let mut b = vec![0u16; cnt * kvz::UNIT];
        if cnt > 0 {
            s.memcpy_dtoh(&self.pool.slice(..cnt * 16), bytemuck::cast_slice_mut(&mut b))?;
        }
        Ok(b)
    }

    /// Replace the pool's rows (its first `keep` values are those of `rows` already).
    pub(crate) fn write(&mut self, s: &Arc<CudaStream>, rows: &[u16], keep: usize) -> Result<()> {
        let (cnt, kept) = (rows.len() / kvz::UNIT, keep / kvz::UNIT);
        self.grow(s, cnt + self.step * 16, kept)?;
        if cnt > kept {
            s.memcpy_htod(bytemuck::cast_slice::<u16, u8>(&rows[keep..]), &mut self.pool.slice_mut(kept * 16..cnt * 16))?;
        }
        self.set_counters(s, cnt)?;
        self.used = cnt;
        self.live = cnt;
        Ok(())
    }

    /// Rewinds (and lanes that start over) leave the rows they drop in the pool: more stale rows
    /// than others?
    pub(crate) fn stale(&self, s: &Arc<CudaStream>) -> Result<bool> {
        let limit = 2 * self.live + self.step * 16;
        Ok(self.used > limit && self.counters(s)?.0 > limit)
    }

    /// Keep only the rows that `caches` (address, layout, rows in use) name, and return them.
    /// They must be all the K and V caches in use: the others' headers point nowhere afterwards.
    pub(crate) fn compact(&mut self, s: &Arc<CudaStream>, caches: &[(u64, Layout, usize)]) -> Result<Vec<u16>> {
        s.synchronize()?;
        let old = self.read(s)?;
        s.synchronize()?;
        let (mut pool, mut moved) = (Vec::new(), Vec::new());
        for &(cache, l, p) in caches.iter().filter(|c| c.2 > 0) {
            let p = p.min(l.ctx);
            for h in 0..l.heads {
                let (at, n) = l.ranges(h, p)[2];
                let (at, mut meta) = (cache + at as u64, vec![0u8; n]);
                // SAFETY: the headers of rows 0..p of a live cache; `meta` holds as many bytes.
                unsafe { cu::cuMemcpyDtoH_v2(meta.as_mut_ptr().cast(), at, n).result()? };
                if l.remap(&mut meta, &old, &mut pool)? {
                    moved.push((at, meta));
                }
            }
        }
        // Nothing is changed before all of it is known to be readable.
        for (at, meta) in &moved {
            // SAFETY: as above; the GPU is idle.
            unsafe { cu::cuMemcpyHtoD_v2(*at, meta.as_ptr().cast(), meta.len()).result()? };
        }
        self.write(s, &pool, 0)?;
        s.synchronize()?;
        Ok(pool)
    }
}

/// The byte ranges of positions `p` of head `h` of a K or V cache (KVZ: from 0), in order. Two
/// where they wrap around a ring (`l.ctx` rows).
pub(super) fn row_ranges(l: Layout, h: usize, p: std::ops::Range<usize>, kvz: bool) -> Vec<(usize, usize)> {
    if kvz {
        return l.ranges(h, p.end).to_vec();
    }
    let (row, at) = (l.hd * 2, p.start % l.ctx);
    let first = p.len().min(l.ctx - at);
    vec![((h * l.ctx + at) * row, first * row), (h * l.ctx * row, (p.len() - first) * row)]
}

/// Append the rows of positions `p` of every head of a K or V cache to `out`, KVZ ones (`pool`:
/// their overflow rows) as plain rows. `copy` reads a byte range of the cache.
pub(crate) fn save_rows(
    stream: &CudaStream,
    l: Layout,
    p: std::ops::Range<usize>,
    pool: Option<&[u16]>,
    out: &mut Vec<KvRows>,
    mut copy: impl FnMut(std::ops::Range<usize>, &mut [u16]) -> Result<()>,
) -> Result<()> {
    for h in 0..l.heads {
        let data = match pool {
            Some(pool) => {
                let mut data = Vec::with_capacity(p.len() * l.hd);
                let (at, first) = if p.is_empty() { (0, 0) } else { (p.start % l.ctx, p.len().min(l.ctx - p.start % l.ctx)) };
                for slice in [at..at + first, 0..p.len() - first] {
                    if slice.is_empty() {
                        continue;
                    }
                    let ranges = l.ranges_slice(h, slice);
                    let mut buf = vec![0u16; ranges.iter().map(|r| r.1 / 2).sum()];
                    let mut rest = &mut buf[..];
                    for (off, n) in ranges {
                        let (a, b) = rest.split_at_mut(n / 2);
                        rest = b;
                        if n > 0 {
                            copy(off..off + n, a)?;
                        }
                    }
                    stream.synchronize()?;
                    data.extend(l.decode(bytemuck::cast_slice(&buf), pool)?);
                }
                data
            }
            None => {
                let ranges = row_ranges(l, h, p.clone(), false);
                let mut buf = vec![0u16; ranges.iter().map(|r| r.1 / 2).sum()];
                let mut rest = &mut buf[..];
                for (at, n) in ranges {
                    let (a, b) = rest.split_at_mut(n / 2);
                    rest = b;
                    if n > 0 {
                        copy(at..at + n, a)?;
                    }
                }
                stream.synchronize()?;
                buf
            }
        };
        out.push(KvRows { hd: l.hd, data });
    }
    Ok(())
}

/// Write the KV buffers `s[*i..]` back to a cache (`save_rows`). `pool`: a KVZ cache, its
/// overflow rows are appended. `copy` writes a byte range of the cache. Returns the first position
/// they hold.
pub(crate) fn restore_rows(
    stream: &CudaStream,
    l: Layout,
    s: &SnapReader,
    i: &mut usize,
    mut pool: Option<&mut Vec<u16>>,
    mut copy: impl FnMut(std::ops::Range<usize>, &[u16]) -> Result<()>,
) -> Result<usize> {
    let mut from = 0;
    for h in 0..l.heads {
        let rows = s.kv(*i)?;
        *i += 1;
        let n = rows.len() / l.hd;
        ensure!(n <= s.pos() && n <= l.ctx, "snapshot: {n} KV rows at position {}", s.pos());
        from = s.pos() - n;
        match pool.as_deref_mut() {
            Some(pool) => {
                let at = if n == 0 { 0 } else { from % l.ctx };
                let first = n.min(l.ctx - at);
                let (head_rows, tail_rows) = rows.split_at(first * l.hd);
                for (slice, part) in [(at..at + first, head_rows), (0..n - first, tail_rows)] {
                    if slice.is_empty() {
                        continue;
                    }
                    let enc = l.encode(part, pool);
                    let ranges = l.ranges_slice(h, slice);
                    let mut rest = &enc[..];
                    for (off, len) in ranges {
                        let (a, b) = rest.split_at(len / 2);
                        rest = b;
                        if len > 0 {
                            copy(off..off + len, a)?;
                        }
                    }
                    // The copies read `enc`.
                    stream.synchronize()?;
                }
            }
            None => {
                let ranges = row_ranges(l, h, from..s.pos(), false);
                let mut rest = &rows[..];
                for (at, len) in ranges {
                    let (a, b) = rest.split_at(len / 2);
                    rest = b;
                    if len > 0 {
                        copy(at..at + len, a)?;
                    }
                }
                // The copies read `rows`.
                stream.synchronize()?;
            }
        }
    }
    Ok(from)
}
