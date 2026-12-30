//! Compressed KV-cache pool (`VkKvz`), row save/restore, and RoPE tables.
use super::*;

/// Bytes of one K or V cache: bf16 [nkv][ctx][hd], or KVZ planes (1.5 hd + 8 bytes per row;
/// rows wider than 256 as sub-rows of 256).
pub(crate) fn kv_bytes(nkv: usize, ctx: usize, hd: usize, kvz: bool) -> usize {
    let sub = if hd > 256 { hd / 256 } else { 1 };
    if kvz { nkv * sub * ctx * (hd / sub * 3 / 2 + 8) } else { nkv * ctx * hd * 2 }
}

/// KVZ overflow pool (rows with more than three escapes, stored raw) and its control block
/// The first `p` rows of every head of a K or V cache, a KVZ one (`pool`: its overflow rows) as plain rows.
pub(crate) fn save_kv(vk: &Gpu, b: &Buffer, l: Layout, p: usize, pool: Option<&[u16]>) -> Result<KvRows> {
    let Layout { heads, ctx, hd } = l;
    let Some(pool) = pool else {
        let ranges: Vec<_> = (0..heads).map(|h| (h * ctx * hd * 2, p * hd * 2)).collect();
        return Ok(KvRows { hd, data: bytemuck::pod_collect_to_vec::<u8, u16>(&vk.read_ranges(b, &ranges)?) });
    };
    let ranges: Vec<_> = (0..heads).flat_map(|h| l.ranges(h, p)).collect();
    let planes = vk.read_ranges(b, &ranges)?;
    let mut data = Vec::with_capacity(heads * p * hd);
    for head in planes.chunks((planes.len() / heads).max(1)) {
        data.extend(l.decode(head, pool)?);
    }
    Ok(KvRows { hd, data })
}

/// Write the rows `save_kv` read back to a cache; a KVZ one's overflow rows are appended to `pool`.
pub(crate) fn restore_kv(vk: &Gpu, b: &Buffer, l: Layout, p: usize, rows: &[u16], pool: Option<&mut Vec<u16>>) -> Result<()> {
    let Layout { heads, ctx, hd } = l;
    let Some(pool) = pool else {
        let ranges: Vec<_> = (0..heads).map(|h| (h * ctx * hd * 2, p * hd * 2)).collect();
        return vk.write_ranges(b, &ranges, bytemuck::cast_slice(rows));
    };
    let ranges: Vec<_> = (0..heads).flat_map(|h| l.ranges(h, p)).collect();
    let planes: Vec<u16> = rows.chunks((p * hd).max(1)).flat_map(|head| l.encode(head, pool)).collect();
    vk.write_ranges(b, &ranges, bytemuck::cast_slice(&planes))
}

/// [pool address, capacity, count (uvec4 units), error flag] the kernels read (op.p[6]).
/// The host keeps an upper bound of the use and grows the pool before a submission could
/// exceed it: the kernels never run out (they would flag it and drop the row).
pub(crate) struct VkKvz {
    pub(crate) ctl: Buffer,
    pub(super) pool: Buffer,
    pub(super) cap: usize,
    pub(super) used: usize,
    /// Most units one token step can allocate.
    pub(super) step: usize,
    /// Units in use after the last reset or restore, when none were stale.
    pub(super) live: usize,
}

impl VkKvz {
    pub(crate) fn new(vk: &Gpu, step: usize) -> Result<Self> {
        // AMAF_KVZ_POOL: initial capacity in 16-byte units (tests of the regrow path).
        let cap = std::env::var("AMAF_KVZ_POOL").ok().and_then(|v| v.parse().ok()).unwrap_or(step * 16).max(1);
        let k = VkKvz { ctl: vk.alloc(24)?, pool: vk.alloc(cap * 16)?, cap, used: 0, step, live: 0 };
        k.write_ctl(vk, 0)?;
        Ok(k)
    }

    pub(super) fn write_ctl(&self, vk: &Gpu, cnt: u32) -> Result<()> {
        vk.write_at(&self.ctl, 0, &[self.pool.addr])?;
        vk.write_at(&self.ctl, 8, &[self.cap as u32, cnt, 0u32])
    }

    /// (units allocated, error flag).
    pub(super) fn counters(&self, vk: &Gpu) -> Result<(usize, u32)> {
        let c = vk.read::<u32>(&self.ctl, 5)?;
        Ok((c[3] as usize, c[4]))
    }

    /// Before a submission of `tokens` token steps.
    pub(crate) fn reserve(&mut self, vk: &Gpu, tokens: usize) -> Result<()> {
        let need = tokens * self.step;
        if self.used + need <= self.cap {
            self.used += need;
            return Ok(());
        }
        let (cnt, err) = self.counters(vk)?;
        ensure!(err == 0, "KVZ overflow pool exhausted (a bug: the host reserves ahead)");
        let units = cnt + need + self.step * 16;
        if units > self.cap {
            let cap = (self.cap * 2).max(units);
            ensure!(cap <= u32::MAX as usize, "KVZ overflow pool past 64 GiB");
            let pool = vk.alloc(cap * 16)?;
            vk.copy(&self.pool, &pool, cnt * 16)?;
            self.pool = pool;
            self.cap = cap;
            self.write_ctl(vk, cnt as u32)?;
        }
        self.used = cnt + need;
        Ok(())
    }

    pub(crate) fn reset(&mut self, vk: &Gpu) -> Result<()> {
        self.used = 0;
        self.live = 0;
        self.write_ctl(vk, 0)
    }

    /// The rows in use.
    pub(crate) fn rows(&self, vk: &Gpu) -> Result<Vec<u16>> {
        let n = self.overflow_bytes(vk)? / 2;
        if n == 0 { Ok(Vec::new()) } else { vk.read::<u16>(&self.pool, n) }
    }

    /// Replace the pool's rows.
    pub(crate) fn replace(&mut self, vk: &Gpu, rows: &[u16]) -> Result<()> {
        let cnt = rows.len() / kvz::UNIT;
        if cnt > self.cap {
            let cap = cnt + self.step * 16;
            ensure!(cap <= u32::MAX as usize, "KVZ overflow pool past 64 GiB");
            self.pool = vk.alloc(cap * 16)?;
            self.cap = cap;
        }
        if cnt > 0 {
            vk.write(&self.pool, rows)?;
        }
        self.used = cnt;
        self.live = cnt;
        self.write_ctl(vk, cnt as u32)
    }

    /// Rewinds (and lanes that start over) leave the rows they drop in the pool: more stale rows
    /// than others?
    pub(crate) fn stale(&self, vk: &Gpu) -> Result<bool> {
        let limit = 2 * self.live + self.step * 16;
        Ok(self.used > limit && self.counters(vk)?.0 > limit)
    }

    /// Keep only the rows that `caches` (buffer, layout, rows in use) name, and return them. They
    /// must be all the K and V caches in use: the others' headers point nowhere afterwards.
    pub(crate) fn compact(&mut self, vk: &Gpu, caches: &[(&Buffer, Layout, usize)]) -> Result<Vec<u16>> {
        let old = self.rows(vk)?;
        let (mut pool, mut moved) = (Vec::new(), Vec::new());
        for &(b, l, p) in caches.iter().filter(|c| c.2 > 0) {
            let headers: Vec<_> = (0..l.heads).map(|h| l.ranges(h, p)[2]).collect();
            let mut meta = vk.read_ranges(b, &headers)?;
            if l.remap(&mut meta, &old, &mut pool)? {
                moved.push((b, headers, meta));
            }
        }
        // Nothing is changed before all of it is known to be readable.
        for (b, headers, meta) in &moved {
            vk.write_ranges(b, headers, meta)?;
        }
        self.replace(vk, &pool)?;
        Ok(pool)
    }

    pub(crate) fn overflow_bytes(&self, vk: &Gpu) -> Result<usize> {
        let (cnt, err) = self.counters(vk)?;
        ensure!(err == 0, "KVZ overflow pool exhausted");
        Ok(cnt * 16)
    }
}

/// RoPE table [pos][pairs]: bf16 cos | bf16 sin << 16 of `pos * inv_freq` (f32, as candle).
pub(crate) fn rope_table(vk: &Gpu, inv_freq: &[f32], ctx: usize) -> Result<Buffer> {
    rope_table_scaled(vk, inv_freq, ctx, 1.0)
}

/// `rope_table` with cos and sin times `ms` before rounding (Phi-3 longrope's attention factor).
pub(crate) fn rope_table_scaled(vk: &Gpu, inv_freq: &[f32], ctx: usize, ms: f32) -> Result<Buffer> {
    let t: Vec<u32> = (0..ctx)
        .flat_map(|pos| {
            inv_freq.iter().map(move |&fr| {
                let ang = pos as f32 * fr;
                bf16_bits(ang.cos() * ms) as u32 | (bf16_bits(ang.sin() * ms) as u32) << 16
            })
        })
        .collect();
    vk.upload(&t)
}

