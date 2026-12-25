//! CPU inference kernels for [`HgemvLayout`].
//!
//! Decodes the same bit-exact layout used by the CUDA GEMV kernel so a single
//! compressed representation works across CPU and GPU backends.
//!
//! The streams of a slice are independent, so a slice is walked stream by
//! stream (lane outermost), `R` rows of one lane at a time: their decoder
//! states stay in registers and the `R` dependency chains overlap. Code length
//! limit and `R` are const generics; on x86-64 the hot loops are also compiled
//! with AVX2 + FMA + BMI2 and picked at run time.

use anyhow::{Result, ensure};
use rayon::prelude::*;

use crate::hgemv::{self, Hgemv8Layout, Hgemv32Layout, HgemvLayout};

/// Default slice count for CPU execution: ~16 row groups per slice, rounded to
/// a multiple of `threads` and clamped to `[1, n / rows]`.
pub fn default_slices(n: usize, rows: usize, threads: usize) -> usize {
    let g = (n / rows).max(1);
    let t = threads.max(1);
    let s = ((g as f64 / 16.0 / t as f64).round().max(1.0) as usize) * t;
    s.clamp(1, g)
}

/// One bit stream: 64-bit left-aligned buffer with `cnt` valid bits; `next` = index
/// of the next word of its column (stride `nc`).
#[derive(Clone, Copy)]
struct Bits {
    buf: u64,
    cnt: u32,
    next: usize,
}

impl Bits {
    /// Stream `c` of a slice (`st` starts at the slice), from bit `bit`.
    #[inline(always)]
    fn at(st: &[u32], nc: usize, c: usize, bit: usize) -> Self {
        let (w, sh) = (bit / 32, (bit % 32) as u32);
        let buf = ((st[nc * w + c] as u64) << 32 | st[nc * (w + 1) + c] as u64) << sh;
        Bits { buf, cnt: 64 - sh, next: w + 2 }
    }

    /// Same schedule as the GPU decoder: one word when fewer than `need` (<= 32) bits are left.
    /// Branch-free (the condition is data-dependent and mispredicts often): the
    /// word is always loaded and ORed in under a mask. The layout pads every
    /// column past the words a refill can need.
    #[inline(always)]
    fn refill(&mut self, st: &[u32], nc: usize, c: usize, need: u32) {
        let take = self.cnt < need;
        let w = (st[nc * self.next + c] as u64) << 32;
        self.buf |= w.wrapping_shr(self.cnt) & (take as u64).wrapping_neg(); // w >> cnt = word << (32 - cnt)
        self.next += take as usize;
        self.cnt += 32 * take as u32;
    }

    /// Next LUT entry (`len | sym << 8`). `lut` has `1 << LB` entries.
    #[inline(always)]
    fn sym<const LB: u32>(&mut self, lut: &[u16]) -> u16 {
        // SAFETY: the index has LB bits and callers check lut.len() == 1 << LB.
        let e = unsafe { *lut.get_unchecked((self.buf >> (64 - LB)) as usize) };
        let len = (e & 0xff) as u32;
        self.buf <<= len;
        self.cnt -= len;
        e
    }
}

/// The streams of one slice.
struct Plane<'a> {
    /// Words from the slice start.
    st: &'a [u32],
    lut: &'a [u16],
    /// Streams per slice (32 * rows).
    nc: usize,
    rows: usize,
    /// Row groups in the slice.
    ng: usize,
    /// 256-column chunks per row.
    nu: usize,
}

impl<'a> Plane<'a> {
    fn new(stream: &'a [u32], slice_off: &[u32], lut: &'a [u16], lb: u32, n: usize, k: usize, rows: usize, slices: usize, s: usize) -> Self {
        assert_eq!(lut.len(), 1 << lb, "LUT size does not match the code length limit");
        assert!(k.is_multiple_of(256), "the CPU decoder needs K % 256 == 0 (got {k})");
        let (g0, g1) = hgemv::slice_groups(n, rows, slices, s);
        Plane { st: &stream[slice_off[s] as usize..], lut, nc: 32 * rows, rows, ng: g1 - g0, nu: k / 256 }
    }
}

/// Lanes decoded together (`LANES * R` independent chains).
const LANES: usize = 1;

/// Decodes the streams of rows `rb..rb + R` of lanes `lane0..lane0 + LANES`: for
/// every (group, chunk) calls `f(gi, u, entries)` with the 8 LUT entries of each
/// stream, `entries[l * R + i]` = lane `lane0 + l`, row `rb + i`.
#[inline(always)]
fn walk<const R: usize, const M: usize, const LB: u32>(p: &Plane, rb: usize, lane0: usize, mut f: impl FnMut(usize, usize, &[[u16; 8]; M])) {
    let gs = (32 / LB) as usize;
    let need = gs as u32 * LB;
    let col = |m: usize| (rb + m % R) * 32 + lane0 + m / R;
    let mut b: [Bits; M] = core::array::from_fn(|m| Bits::at(p.st, p.nc, col(m), 0));
    let mut e = [[0u16; 8]; M];
    for gi in 0..p.ng {
        for u in 0..p.nu {
            // Groups of gs symbols per refill check; LB = 10 (gs = 3) ends with a group of 2.
            for j0 in (0..8).step_by(gs) {
                for m in 0..M {
                    b[m].refill(p.st, p.nc, col(m), need);
                }
                for h in 0..gs.min(8 - j0) {
                    for m in 0..M {
                        e[m][j0 + h] = b[m].sym::<LB>(p.lut);
                    }
                }
            }
            f(gi, u, &e);
        }
    }
}

/// Every lane and row block of a slice: `f(lane, row in group, gi, u, entries)` per stream.
#[inline(always)]
fn walk_all<const R: usize, const LB: u32>(p: &Plane, mut f: impl FnMut(usize, usize, usize, usize, &[u16; 8])) {
    for lane0 in (0..32).step_by(LANES) {
        for rb in (0..p.rows).step_by(R) {
            match R {
                4 => walk::<R, { 4 * LANES }, LB>(p, rb, lane0, |gi, u, e| {
                    for m in 0..4 * LANES {
                        f(lane0 + m / R, rb + m % R, gi, u, &e[m]);
                    }
                }),
                _ => walk::<R, LANES, LB>(p, rb, lane0, |gi, u, e| {
                    for m in 0..LANES {
                        f(lane0 + m / R, rb + m % R, gi, u, &e[m]);
                    }
                }),
            }
        }
    }
}

/// Calls `$f::<R, LB, FMA>(args)` with R = 4 if rows % 4 == 0 else 1, LB = 8, 10 or 12,
/// and the AVX2 + FMA + BMI2 build when the CPU has it.
macro_rules! dispatch {
    ($rows:expr, $lb:expr, $f:ident, $avx:ident, ($($a:expr),*)) => {{
        // The decoders index the LUT unchecked with LB bits: only 8, 10 and 12 are instantiated.
        assert!($lb == 8 || $lb == 10 || $lb == 12, "code length limit must be 8, 10 or 12, got {}", $lb);
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") && std::arch::is_x86_feature_detected!("bmi2") {
                // SAFETY: the features were detected above.
                return unsafe {
                    match ($rows % 4 == 0, $lb) {
                        (true, 8) => $avx::<4, 8>($($a),*),
                        (true, 10) => $avx::<4, 10>($($a),*),
                        (true, _) => $avx::<4, 12>($($a),*),
                        (false, 8) => $avx::<1, 8>($($a),*),
                        (false, 10) => $avx::<1, 10>($($a),*),
                        (false, _) => $avx::<1, 12>($($a),*),
                    }
                };
            }
        }
        match ($rows % 4 == 0, $lb) {
            (true, 8) => $f::<4, 8, false>($($a),*),
            (true, 10) => $f::<4, 10, false>($($a),*),
            (true, _) => $f::<4, 12, false>($($a),*),
            (false, 8) => $f::<1, 8, false>($($a),*),
            (false, 10) => $f::<1, 10, false>($($a),*),
            (false, _) => $f::<1, 12, false>($($a),*),
        }
    }};
}

#[inline(always)]
fn fmadd<const FMA: bool>(a: f32, b: f32, c: f32) -> f32 {
    if FMA { a.mul_add(b, c) } else { a * b + c }
}

/// Split `buf` into per-slice mutable chunks aligned to `slice_groups` rows * `stride`.
fn split_slice_chunks<T>(buf: &mut [T], n: usize, rows: usize, slices: usize, stride: usize) -> Vec<&mut [T]> {
    let mut rest = buf;
    let mut chunks = Vec::with_capacity(slices);
    let mut prev_g = 0usize;
    for s in 0..slices {
        let (g0, g1) = hgemv::slice_groups(n, rows, slices, s);
        debug_assert_eq!(g0, prev_g);
        prev_g = g1;
        let elems = (g1 - g0) * rows * stride;
        let (head, tail) = rest.split_at_mut(elems);
        chunks.push(head);
        rest = tail;
    }
    debug_assert!(rest.is_empty());
    chunks
}

/// Weight values of a 16-bit layout.
#[derive(Clone, Copy)]
enum W16 {
    Bf16,
    F16,
}

/// GEMV over one slice of a 16-bit layout: `y` = its rows.
#[inline(always)]
fn gemv16_slice<const R: usize, const LB: u32, const FMA: bool>(h: &HgemvLayout, s: usize, x: &[f32], y: &mut [f32], kind: W16) {
    let p = Plane::new(&h.stream, &h.slice_off, &h.lut, h.lb, h.n, h.k, h.rows, h.slices, s);
    let k = h.k;
    let row0 = hgemv::slice_groups(h.n, h.rows, h.slices, s).0 * h.rows;
    let lo = &h.lo[row0 * k..(row0 + y.len()) * k];
    let mut acc = vec![[0.0f32; 8]; y.len()];
    walk_all::<R, LB>(&p, |lane, r, gi, u, e| {
        let col = (lane + 32 * u) * 8;
        let xv: &[f32; 8] = x[col..col + 8].try_into().unwrap();
        {
            let rl = gi * h.rows + r;
            let lw: &[u8; 8] = lo[rl * k + col..rl * k + col + 8].try_into().unwrap();
            let a = &mut acc[rl];
            for j in 0..8 {
                let bits = (e[j] & 0xff00) | lw[j] as u16;
                let w = match kind {
                    W16::Bf16 => f32::from_bits((bits as u32) << 16),
                    W16::F16 => hgemv::f16_to_f32(bits),
                };
                a[j] = fmadd::<FMA>(w, xv[j], a[j]);
            }
        }
    });
    for (yi, a) in y.iter_mut().zip(&acc) {
        *yi = ((a[0] + a[4]) + (a[1] + a[5])) + ((a[2] + a[6]) + (a[3] + a[7]));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,bmi2")]
unsafe fn gemv16_slice_avx2<const R: usize, const LB: u32>(h: &HgemvLayout, s: usize, x: &[f32], y: &mut [f32], kind: W16) {
    gemv16_slice::<R, LB, true>(h, s, x, y, kind)
}

fn gemv16(h: &HgemvLayout, x: &[f32], y: &mut [f32], kind: W16) {
    assert_eq!(x.len(), h.k, "input vector length mismatch");
    assert_eq!(y.len(), h.n, "output vector length mismatch");
    let chunks = split_slice_chunks(y, h.n, h.rows, h.slices, 1);
    chunks.into_par_iter().enumerate().for_each(|(s, ys)| {
        if !ys.is_empty() {
            dispatch!(h.rows, h.lb, gemv16_slice, gemv16_slice_avx2, (h, s, x, ys, kind))
        }
    });
}

#[inline(always)]
fn dot_bf16<const FMA: bool>(w: &[u16], x: &[f32]) -> f32 {
    let mut acc = [0f32; 16];
    let ((wc, wr), (xc, xr)) = (w.as_chunks::<16>(), x.as_chunks::<16>());
    for (w, x) in wc.iter().zip(xc) {
        for j in 0..16 {
            acc[j] = fmadd::<FMA>(hgemv::bf16_to_f32(w[j]), x[j], acc[j]);
        }
    }
    for (j, (&w, &x)) in wr.iter().zip(xr).enumerate() {
        acc[j] = fmadd::<FMA>(hgemv::bf16_to_f32(w), x, acc[j]);
    }
    acc.iter().sum()
}

#[inline(always)]
fn rows_bf16<const FMA: bool>(w: &[u16], k: usize, x: &[f32], y: &mut [f32]) {
    for (w, v) in w.chunks_exact(k).zip(y) {
        *v = dot_bf16::<FMA>(w, x);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn rows_bf16_avx2(w: &[u16], k: usize, x: &[f32], y: &mut [f32]) {
    rows_bf16::<true>(w, k, x, y)
}

/// `y[n] = W * x[k]` on plain row-major BF16: rows split over threads, 16 accumulators per
/// row (AVX2 + FMA picked at run time on x86-64, NEON FMA on ARM64).
pub fn gemv_bf16(w: &[u16], k: usize, x: &[f32], y: &mut [f32]) {
    const CHUNK: usize = 16;
    assert!(x.len() == k && w.len() == k * y.len(), "gemv_bf16: shape mismatch");
    y.par_chunks_mut(CHUNK).enumerate().for_each(|(c, ys)| {
        let w = &w[c * CHUNK * k..(c * CHUNK + ys.len()) * k];
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            // SAFETY: the features were detected above.
            return unsafe { rows_bf16_avx2(w, k, x, ys) };
        }
        rows_bf16::<{ cfg!(target_arch = "aarch64") }>(w, k, x, ys)
    });
}

/// Matrix-vector product `y[n] = W * x[k]` decoding compressed weights on the fly.
pub fn gemv(h: &HgemvLayout, x: &[f32], y: &mut [f32]) {
    gemv16(h, x, y, W16::Bf16)
}

/// Matrix-vector product `y[n] = W * x[k]` decoding compressed `F16` weights on the fly.
pub fn gemv_f16(h: &HgemvLayout, x: &[f32], y: &mut [f32]) {
    gemv16(h, x, y, W16::F16)
}

#[inline(always)]
fn dequant16_slice<const R: usize, const LB: u32, const FMA: bool>(h: &HgemvLayout, s: usize, out: &mut [u16]) {
    let p = Plane::new(&h.stream, &h.slice_off, &h.lut, h.lb, h.n, h.k, h.rows, h.slices, s);
    let k = h.k;
    let row0 = hgemv::slice_groups(h.n, h.rows, h.slices, s).0 * h.rows;
    let lo = &h.lo[row0 * k..row0 * k + out.len()];
    walk_all::<R, LB>(&p, |lane, r, gi, u, e| {
        let col = (lane + 32 * u) * 8;
        {
            let o = (gi * h.rows + r) * k + col;
            let lw: &[u8; 8] = lo[o..o + 8].try_into().unwrap();
            let d: &mut [u16; 8] = (&mut out[o..o + 8]).try_into().unwrap();
            for j in 0..8 {
                d[j] = (e[j] & 0xff00) | lw[j] as u16;
            }
        }
    });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,bmi2")]
unsafe fn dequant16_slice_avx2<const R: usize, const LB: u32>(h: &HgemvLayout, s: usize, out: &mut [u16]) {
    dequant16_slice::<R, LB, true>(h, s, out)
}

/// Parallel CPU decompression of `h` into row-major BF16 bits (`[n][k]`).
pub fn dequant(h: &HgemvLayout) -> Vec<u16> {
    let mut out = vec![0u16; h.n * h.k];
    let chunks = split_slice_chunks(&mut out, h.n, h.rows, h.slices, h.k);
    chunks.into_par_iter().enumerate().for_each(|(s, os)| {
        if !os.is_empty() {
            dispatch!(h.rows, h.lb, dequant16_slice, dequant16_slice_avx2, (h, s, os))
        }
    });
    out
}

/// Slice of row group `g` and the slice's first group.
fn slice_of_group(n: usize, rows: usize, slices: usize, g: usize) -> (usize, usize) {
    let gn = n / rows;
    let mut s = (g * slices / gn).min(slices - 1);
    while hgemv::slice_groups(n, rows, slices, s).1 <= g {
        s += 1;
    }
    while hgemv::slice_groups(n, rows, slices, s).0 > g {
        s -= 1;
    }
    (s, hgemv::slice_groups(n, rows, slices, s).0)
}

/// Row `t`: for each lane, the 8-entry LUT chunks `u = 0..k / 256` of its stream,
/// starting from the nearest group offset in `goff` (every `every` groups; pass
/// `&[]` to start at the slice). `f(lane, u, entries)`.
#[inline(always)]
fn walk_row<const LB: u32>(
    stream: &[u32],
    slice_off: &[u32],
    lut: &[u16],
    n: usize,
    k: usize,
    rows: usize,
    slices: usize,
    goff: &[u16],
    every: usize,
    t: usize,
    mut f: impl FnMut(usize, usize, &[u16; 8]),
) {
    assert_eq!(lut.len(), 1 << LB, "LUT size does not match the code length limit");
    assert!(k.is_multiple_of(256), "the CPU decoder needs K % 256 == 0 (got {k})");
    let nc = 32 * rows;
    let (g, r) = (t / rows, t % rows);
    let (s, g0) = slice_of_group(n, rows, slices, g);
    let a = if goff.is_empty() { g0 } else { (g / every * every).max(g0) };
    let st = &stream[slice_off[s] as usize..];
    let gs = (32 / LB) as usize;
    let need = gs as u32 * LB;
    let nu = k / 256;
    for lane in 0..32 {
        let c = r * 32 + lane;
        let bo = if a == g0 { 0 } else { goff[a / every * nc + c] as usize };
        let mut b = Bits::at(st, nc, c, bo);
        let mut e = [0u16; 8];
        for _ in 0..(g - a) * nu {
            for j in 0..8 {
                if j % gs == 0 {
                    b.refill(st, nc, c, need);
                }
                b.sym::<LB>(lut);
            }
        }
        for u in 0..nu {
            for j in 0..8 {
                if j % gs == 0 {
                    b.refill(st, nc, c, need);
                }
                e[j] = b.sym::<LB>(lut);
            }
            f(lane, u, &e);
        }
    }
}

fn check_ids(n: usize, ids: &[u32]) -> Result<()> {
    for (idx, &id) in ids.iter().enumerate() {
        ensure!((id as usize) < n, "row id {} at index {} out of bounds (n = {})", id, idx, n);
    }
    Ok(())
}

/// Decode selected rows `ids` into `out` (`[ids.len()][k]`) without full decompression.
pub fn decode_rows(h: &HgemvLayout, ids: &[u32], out: &mut [u16]) -> Result<()> {
    decode_rows_with_offsets(h, &[], 0, ids, out)
}

/// [`decode_rows`] starting from the group offsets of [`hgemv::encode_with_offsets`]
/// (`every` groups apart) instead of the slice start.
pub fn decode_rows_with_offsets(h: &HgemvLayout, goff: &[u16], every: usize, ids: &[u32], out: &mut [u16]) -> Result<()> {
    ensure!(out.len() == ids.len() * h.k, "output buffer length {} != ids.len() * k ({})", out.len(), ids.len() * h.k);
    ensure!(goff.is_empty() || every > 0, "every must be > 0 with group offsets");
    check_ids(h.n, ids)?;
    ids.par_iter().zip(out.par_chunks_mut(h.k)).for_each(|(&id, dst)| {
        let t = id as usize;
        let lo = &h.lo[t * h.k..(t + 1) * h.k];
        let f = |lane: usize, u: usize, e: &[u16; 8]| {
            let col = (lane + 32 * u) * 8;
            for j in 0..8 {
                dst[col + j] = (e[j] & 0xff00) | lo[col + j] as u16;
            }
        };
        let a = (&h.stream[..], &h.slice_off[..], &h.lut[..], h.n, h.k, h.rows, h.slices, goff, every, t);
        match h.lb {
            8 => walk_row::<8>(a.0, a.1, a.2, a.3, a.4, a.5, a.6, a.7, a.8, a.9, f),
            10 => walk_row::<10>(a.0, a.1, a.2, a.3, a.4, a.5, a.6, a.7, a.8, a.9, f),
            _ => walk_row::<12>(a.0, a.1, a.2, a.3, a.4, a.5, a.6, a.7, a.8, a.9, f),
        }
    });
    Ok(())
}

#[inline(always)]
fn gemv8_slice<const R: usize, const LB: u32, const FMA: bool>(
    h: &Hgemv8Layout,
    s: usize,
    x: &[f32],
    y: &mut [f32],
    val_lut: &[f32; 256],
    row_scales: Option<&[f32]>,
) {
    let p = Plane::new(&h.stream, &h.slice_off, &h.lut, h.lb, h.n, h.k, h.rows, h.slices, s);
    let row0 = hgemv::slice_groups(h.n, h.rows, h.slices, s).0 * h.rows;
    let mut acc = vec![[0.0f32; 8]; y.len()];
    walk_all::<R, LB>(&p, |lane, r, gi, u, e| {
        let col = (lane + 32 * u) * 8;
        let xv: &[f32; 8] = x[col..col + 8].try_into().unwrap();
        {
            let a = &mut acc[gi * h.rows + r];
            for j in 0..8 {
                a[j] = fmadd::<FMA>(val_lut[(e[j] >> 8) as usize], xv[j], a[j]);
            }
        }
    });
    for (r, (yi, a)) in y.iter_mut().zip(&acc).enumerate() {
        let sum = ((a[0] + a[4]) + (a[1] + a[5])) + ((a[2] + a[6]) + (a[3] + a[7]));
        *yi = match row_scales {
            Some(sc) => sum * sc[row0 + r],
            None => sum,
        };
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,bmi2")]
unsafe fn gemv8_slice_avx2<const R: usize, const LB: u32>(
    h: &Hgemv8Layout,
    s: usize,
    x: &[f32],
    y: &mut [f32],
    val_lut: &[f32; 256],
    row_scales: Option<&[f32]>,
) {
    gemv8_slice::<R, LB, true>(h, s, x, y, val_lut, row_scales)
}

/// Matrix-vector product `y[n] = W * x[k]` decoding compressed 8-bit weights
/// (`FP8 E4M3`, `FP8 E5M2`, `I8`, `U8`) on the fly, with optional per-row scales.
pub fn gemv_u8_scaled(h: &Hgemv8Layout, x: &[f32], y: &mut [f32], row_scales: Option<&[f32]>) {
    assert_eq!(x.len(), h.k, "input vector length mismatch");
    assert_eq!(y.len(), h.n, "output vector length mismatch");
    if let Some(sc) = row_scales {
        assert_eq!(sc.len(), h.n, "row_scales length mismatch");
    }
    let val_lut = h.value_lut();
    let val_lut = &val_lut;
    let chunks = split_slice_chunks(y, h.n, h.rows, h.slices, 1);
    chunks.into_par_iter().enumerate().for_each(|(s, ys)| {
        if !ys.is_empty() {
            dispatch!(h.rows, h.lb, gemv8_slice, gemv8_slice_avx2, (h, s, x, ys, val_lut, row_scales))
        }
    });
}

/// Unscaled 8-bit on-the-fly GEMV `y[n] = W * x[k]`.
pub fn gemv_u8(h: &Hgemv8Layout, x: &[f32], y: &mut [f32]) {
    gemv_u8_scaled(h, x, y, None);
}

#[inline(always)]
fn dequant8_slice<const R: usize, const LB: u32, const FMA: bool>(h: &Hgemv8Layout, s: usize, out: &mut [u8]) {
    let p = Plane::new(&h.stream, &h.slice_off, &h.lut, h.lb, h.n, h.k, h.rows, h.slices, s);
    let k = h.k;
    walk_all::<R, LB>(&p, |lane, r, gi, u, e| {
        let col = (lane + 32 * u) * 8;
        {
            let o = (gi * h.rows + r) * k + col;
            let d: &mut [u8; 8] = (&mut out[o..o + 8]).try_into().unwrap();
            for j in 0..8 {
                d[j] = (e[j] >> 8) as u8;
            }
        }
    });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,bmi2")]
unsafe fn dequant8_slice_avx2<const R: usize, const LB: u32>(h: &Hgemv8Layout, s: usize, out: &mut [u8]) {
    dequant8_slice::<R, LB, true>(h, s, out)
}

/// Parallel CPU decompression of [`Hgemv8Layout`] into row-major `[n][k]` bytes.
pub fn dequant_u8(h: &Hgemv8Layout) -> Vec<u8> {
    let mut out = vec![0u8; h.n * h.k];
    let chunks = split_slice_chunks(&mut out, h.n, h.rows, h.slices, h.k);
    chunks.into_par_iter().enumerate().for_each(|(s, os)| {
        if !os.is_empty() {
            dispatch!(h.rows, h.lb, dequant8_slice, dequant8_slice_avx2, (h, s, os))
        }
    });
    out
}

/// Decode selected 8-bit rows `ids` into `out` (`[ids.len()][k]`).
pub fn decode_rows_u8(h: &Hgemv8Layout, ids: &[u32], out: &mut [u8]) -> Result<()> {
    ensure!(out.len() == ids.len() * h.k, "output buffer length mismatch");
    check_ids(h.n, ids)?;
    ids.par_iter().zip(out.par_chunks_mut(h.k)).for_each(|(&id, dst)| {
        let f = |lane: usize, u: usize, e: &[u16; 8]| {
            let col = (lane + 32 * u) * 8;
            for j in 0..8 {
                dst[col + j] = (e[j] >> 8) as u8;
            }
        };
        let a = (&h.stream[..], &h.slice_off[..], &h.lut[..], h.n, h.k, h.rows, h.slices, id as usize);
        match h.lb {
            8 => walk_row::<8>(a.0, a.1, a.2, a.3, a.4, a.5, a.6, &[], 0, a.7, f),
            10 => walk_row::<10>(a.0, a.1, a.2, a.3, a.4, a.5, a.6, &[], 0, a.7, f),
            _ => walk_row::<12>(a.0, a.1, a.2, a.3, a.4, a.5, a.6, &[], 0, a.7, f),
        }
    });
    Ok(())
}

/// f32 from the 3 low bytes at `lo[o..o + 3]` and the high byte of LUT entry `e`.
#[inline(always)]
fn f32_of(lo: &[u8], o: usize, e: u16) -> f32 {
    f32::from_le_bytes([lo[o], lo[o + 1], lo[o + 2], (e >> 8) as u8])
}

#[inline(always)]
fn gemv32_slice<const R: usize, const LB: u32, const FMA: bool>(h: &Hgemv32Layout, s: usize, x: &[f32], y: &mut [f32]) {
    let p = Plane::new(&h.stream, &h.slice_off, &h.lut, h.lb, h.n, h.k, h.rows, h.slices, s);
    let k = h.k;
    let row0 = hgemv::slice_groups(h.n, h.rows, h.slices, s).0 * h.rows;
    let lo = &h.lo[row0 * k * 3..(row0 + y.len()) * k * 3];
    let mut acc = vec![[0.0f32; 8]; y.len()];
    walk_all::<R, LB>(&p, |lane, r, gi, u, e| {
        let col = (lane + 32 * u) * 8;
        let xv: &[f32; 8] = x[col..col + 8].try_into().unwrap();
        {
            let rl = gi * h.rows + r;
            let a = &mut acc[rl];
            for j in 0..8 {
                a[j] = fmadd::<FMA>(f32_of(lo, (rl * k + col + j) * 3, e[j]), xv[j], a[j]);
            }
        }
    });
    for (yi, a) in y.iter_mut().zip(&acc) {
        *yi = ((a[0] + a[4]) + (a[1] + a[5])) + ((a[2] + a[6]) + (a[3] + a[7]));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,bmi2")]
unsafe fn gemv32_slice_avx2<const R: usize, const LB: u32>(h: &Hgemv32Layout, s: usize, x: &[f32], y: &mut [f32]) {
    gemv32_slice::<R, LB, true>(h, s, x, y)
}

/// Matrix-vector product `y[n] = W * x[k]` decoding compressed `F32` weights on the fly.
pub fn gemv_f32(h: &Hgemv32Layout, x: &[f32], y: &mut [f32]) {
    assert_eq!(x.len(), h.k, "input vector length mismatch");
    assert_eq!(y.len(), h.n, "output vector length mismatch");
    let chunks = split_slice_chunks(y, h.n, h.rows, h.slices, 1);
    chunks.into_par_iter().enumerate().for_each(|(s, ys)| {
        if !ys.is_empty() {
            dispatch!(h.rows, h.lb, gemv32_slice, gemv32_slice_avx2, (h, s, x, ys))
        }
    });
}

#[inline(always)]
fn dequant32_slice<const R: usize, const LB: u32, const FMA: bool>(h: &Hgemv32Layout, s: usize, out: &mut [f32]) {
    let p = Plane::new(&h.stream, &h.slice_off, &h.lut, h.lb, h.n, h.k, h.rows, h.slices, s);
    let k = h.k;
    let row0 = hgemv::slice_groups(h.n, h.rows, h.slices, s).0 * h.rows;
    let lo = &h.lo[row0 * k * 3..row0 * k * 3 + out.len() * 3];
    walk_all::<R, LB>(&p, |lane, r, gi, u, e| {
        let col = (lane + 32 * u) * 8;
        {
            let o = (gi * h.rows + r) * k + col;
            for j in 0..8 {
                out[o + j] = f32_of(lo, (o + j) * 3, e[j]);
            }
        }
    });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,bmi2")]
unsafe fn dequant32_slice_avx2<const R: usize, const LB: u32>(h: &Hgemv32Layout, s: usize, out: &mut [f32]) {
    dequant32_slice::<R, LB, true>(h, s, out)
}

/// Parallel CPU decompression of [`Hgemv32Layout`] into row-major `[n][k]` `f32` values.
pub fn dequant_f32(h: &Hgemv32Layout) -> Vec<f32> {
    let mut out = vec![0.0f32; h.n * h.k];
    let chunks = split_slice_chunks(&mut out, h.n, h.rows, h.slices, h.k);
    chunks.into_par_iter().enumerate().for_each(|(s, os)| {
        if !os.is_empty() {
            dispatch!(h.rows, h.lb, dequant32_slice, dequant32_slice_avx2, (h, s, os))
        }
    });
    out
}

/// Decode selected `F32` rows `ids` into `out` (`[ids.len()][k]`).
pub fn decode_rows_f32(h: &Hgemv32Layout, ids: &[u32], out: &mut [f32]) -> Result<()> {
    ensure!(out.len() == ids.len() * h.k, "output buffer length mismatch");
    check_ids(h.n, ids)?;
    ids.par_iter().zip(out.par_chunks_mut(h.k)).for_each(|(&id, dst)| {
        let t = id as usize;
        let lo = &h.lo[t * h.k * 3..(t + 1) * h.k * 3];
        let f = |lane: usize, u: usize, e: &[u16; 8]| {
            let col = (lane + 32 * u) * 8;
            for j in 0..8 {
                dst[col + j] = f32_of(lo, (col + j) * 3, e[j]);
            }
        };
        let a = (&h.stream[..], &h.slice_off[..], &h.lut[..], h.n, h.k, h.rows, h.slices, t);
        match h.lb {
            8 => walk_row::<8>(a.0, a.1, a.2, a.3, a.4, a.5, a.6, &[], 0, a.7, f),
            10 => walk_row::<10>(a.0, a.1, a.2, a.3, a.4, a.5, a.6, &[], 0, a.7, f),
            _ => walk_row::<12>(a.0, a.1, a.2, a.3, a.4, a.5, a.6, &[], 0, a.7, f),
        }
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn weights(n: usize, seed: u64) -> Vec<u16> {
        let mut x = seed | 1;
        (0..n)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                let u = (x >> 11) as f64 / (1u64 << 53) as f64;
                let g = (u - 0.5) * 0.06 * (1.0 + 30.0 * (u - 0.5).powi(4));
                ((g as f32).to_bits() >> 16) as u16
            })
            .collect()
    }

    #[test]
    fn dequant_matches_original() {
        for (n, k, rows, slices) in [(64, 256, 2, 4), (70, 512, 2, 7), (36, 768, 4, 9), (8, 256, 2, 4)] {
            let w = weights(n * k, (n * k) as u64);
            for lb in [8, 10, 12] {
                let h = hgemv::encode(&w, n, k, rows, slices, lb).unwrap();
                assert_eq!(dequant(&h), w, "{n}x{k} rows {rows} slices {slices} lb {lb}");
            }
        }
    }

    /// A hand-edited layout with an unsupported `lb` must panic, not read past the LUT.
    #[test]
    #[should_panic(expected = "code length limit must be 8, 10 or 12")]
    fn rejects_unsupported_lb() {
        let mut h = hgemv::encode(&weights(8 * 256, 1), 8, 256, 2, 1, 12).unwrap();
        h.lb = 9;
        h.lut.truncate(1 << 9);
        dequant(&h);
    }

    /// Wide row groups: the speculative refill load must stay inside the stream padding.
    #[test]
    fn dequant_wide_row_groups() {
        for (n, k, rows, slices) in [(32, 256, 32, 1), (64, 512, 64, 1), (96, 256, 32, 3)] {
            let zero = vec![0u16; n * k];
            let w = weights(n * k, 7);
            for lb in [8, 10, 12] {
                for src in [&zero, &w] {
                    let h = hgemv::encode(src, n, k, rows, slices, lb).unwrap();
                    assert_eq!(&dequant(&h), src, "{n}x{k} rows {rows} slices {slices} lb {lb}");
                }
            }
        }
    }

    #[test]
    fn gemv_matches_f64_reference() {
        for (n, k, rows, slices) in [(64, 256, 4, 3), (72, 512, 4, 5), (36, 768, 4, 9)] {
            let w = weights(n * k, (n * 31 + k) as u64);
            let x_bits = weights(k, (n + k * 7) as u64);
            let x: Vec<f32> = x_bits.iter().map(|&b| f32::from_bits((b as u32) << 16)).collect();
            for lb in [8, 10, 12] {
                let h = hgemv::encode(&w, n, k, rows, slices, lb).unwrap();
                let mut y = vec![0.0f32; n];
                gemv(&h, &x, &mut y);
                for r in 0..n {
                    let mut ref_sum = 0.0f64;
                    let mut abs_sum = 0.0f64;
                    for c in 0..k {
                        let wf = f32::from_bits((w[r * k + c] as u32) << 16) as f64;
                        let xf = x[c] as f64;
                        ref_sum += wf * xf;
                        abs_sum += (wf * xf).abs();
                    }
                    let diff = (y[r] as f64 - ref_sum).abs();
                    let tol = 1e-4 * abs_sum + 1e-6;
                    assert!(diff <= tol, "row {r} diff {diff} > tol {tol} ({n}x{k} slices {slices} lb {lb})");
                }
            }
        }
    }

    #[test]
    fn decode_rows_matches_all_rows() {
        for (n, k, rows, slices) in [(64, 256, 4, 3), (72, 512, 4, 5)] {
            let w = weights(n * k, (n + k * 13) as u64);
            let h = hgemv::encode(&w, n, k, rows, slices, 8).unwrap();
            let ids: Vec<u32> = (0..n as u32).rev().collect();
            let mut out = vec![0u16; n * k];
            decode_rows(&h, &ids, &mut out).unwrap();
            for (idx, &id) in ids.iter().enumerate() {
                let r = id as usize;
                assert_eq!(&out[idx * k..(idx + 1) * k], &w[r * k..(r + 1) * k], "row {r} mismatch");
            }
            let mut bad = vec![0u16; k];
            assert!(decode_rows(&h, &[n as u32], &mut bad).is_err());
        }
    }

    #[test]
    fn default_slices_in_bounds() {
        for (n, rows, threads) in [(256, 4, 1), (256, 4, 12), (4, 4, 12), (4096, 4, 12)] {
            let g = (n / rows).max(1);
            let s = default_slices(n, rows, threads);
            assert!((1..=g).contains(&s), "s={s} out of [1, {g}]");
        }
    }

    #[test]
    fn gemv_u8_all_dtypes_and_scales() {
        use crate::hgemv::WeightDtype;
        let (n, k, rows, slices) = (64, 512, 4, 4);
        let x: Vec<f32> = weights(k, 101).into_iter().map(hgemv::bf16_to_f32).collect();
        let scales: Vec<f32> = (0..n).map(|i| 0.01 + (i as f32) * 0.001).collect();

        for dtype in [WeightDtype::F8E4M3, WeightDtype::F8E5M2, WeightDtype::I8, WeightDtype::U8] {
            // Avoid NaN/Inf bit patterns for FP8 tests.
            let w: Vec<u8> = weights(n * k, 333 + dtype as u64)
                .into_iter()
                .map(|b| {
                    let v = (b >> 8) as u8;
                    match dtype {
                        WeightDtype::F8E4M3 if (v & 0x7F) == 0x7F => 0x38,
                        WeightDtype::F8E5M2 if ((v >> 2) & 0x1F) == 0x1F => 0x3C,
                        _ => v,
                    }
                })
                .collect();
            let lut = dtype.lut_256().unwrap();
            for lb in [8, 10, 12] {
                let h = hgemv::encode_u8(&w, dtype, n, k, rows, slices, lb).unwrap();
                assert_eq!(dequant_u8(&h), w);
                let mut y = vec![0.0f32; n];
                gemv_u8_scaled(&h, &x, &mut y, Some(&scales));
                for r in 0..n {
                    let mut ref_sum = 0.0f64;
                    let mut abs_sum = 0.0f64;
                    for c in 0..k {
                        let wf = lut[w[r * k + c] as usize] as f64;
                        let xf = x[c] as f64;
                        ref_sum += wf * xf;
                        abs_sum += (wf * xf).abs();
                    }
                    ref_sum *= scales[r] as f64;
                    abs_sum *= scales[r] as f64;
                    let diff = (y[r] as f64 - ref_sum).abs();
                    let tol = 1e-4 * abs_sum + 1e-6;
                    assert!(diff <= tol, "dtype={dtype:?} lb={lb} row {r}: diff={diff} > tol={tol}");
                }
                let ids: Vec<u32> = vec![0, (n - 1) as u32, (n / 2) as u32];
                let mut rows_out = vec![0u8; ids.len() * k];
                decode_rows_u8(&h, &ids, &mut rows_out).unwrap();
                for (i, &id) in ids.iter().enumerate() {
                    let r = id as usize;
                    assert_eq!(&rows_out[i * k..(i + 1) * k], &w[r * k..(r + 1) * k]);
                }
            }
        }
    }

    #[test]
    fn gemv_f16_and_f32_match_reference() {
        let (n, k, rows, slices) = (32, 256, 4, 4);
        let x: Vec<f32> = weights(k, 777).into_iter().map(hgemv::bf16_to_f32).collect();

        // F16 (small finite exponents 10..15)
        let w16: Vec<u16> = weights(n * k, 555)
            .into_iter()
            .map(|b| {
                let sign = b & 0x8000;
                let exp = ((b >> 10) & 0x03) + 12;
                let mant = b & 0x03FF;
                sign | (exp << 10) | mant
            })
            .collect();
        let h16 = hgemv::encode(&w16, n, k, rows, slices, 8).unwrap();
        let mut y16 = vec![0.0f32; n];
        gemv_f16(&h16, &x, &mut y16);
        for r in 0..n {
            let ref_sum: f64 = (0..k).map(|c| hgemv::f16_to_f32(w16[r * k + c]) as f64 * x[c] as f64).sum();
            let abs_sum: f64 = (0..k).map(|c| (hgemv::f16_to_f32(w16[r * k + c]) as f64 * x[c] as f64).abs()).sum();
            assert!((y16[r] as f64 - ref_sum).abs() <= 1e-4 * abs_sum + 1e-6);
        }

        // F32
        let w32: Vec<f32> = weights(n * k, 888).into_iter().enumerate().map(|(i, b)| f32::from_bits(((b as u32) << 16) | (i as u32 & 0xFFFF))).collect();
        let h32 = hgemv::encode_f32(&w32, n, k, rows, slices, 8).unwrap();
        assert_eq!(dequant_f32(&h32), w32);
        let mut y32 = vec![0.0f32; n];
        gemv_f32(&h32, &x, &mut y32);
        for r in 0..n {
            let ref_sum: f64 = (0..k).map(|c| w32[r * k + c] as f64 * x[c] as f64).sum();
            let abs_sum: f64 = (0..k).map(|c| (w32[r * k + c] as f64 * x[c] as f64).abs()).sum();
            assert!((y32[r] as f64 - ref_sum).abs() <= 1e-4 * abs_sum + 1e-6);
        }
    }
}
