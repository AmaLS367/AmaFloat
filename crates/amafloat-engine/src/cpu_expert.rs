//! Qwen4 experts computed by the CPU from the slots of `ssd_q4.rs`, while the GPU copies and
//! computes others: Huffman decoding and GEMV in one pass over the kernels' own layout (4 rows x
//! 32 lanes), summed in the order of `dot8` and `warp_sum` (kernels/common.cuh). The same bits as
//! the GPU's, so who computes an expert never changes the results.

use std::arch::x86_64::*;
use std::sync::atomic::{AtomicBool, AtomicU16, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, LazyLock, Mutex, OnceLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use amafloat_core::hgemv::slice_groups;
use anyhow::{Context, Result, ensure};

use crate::fast::HZ_ROWS;

/// A Huffman-coded matrix: `off` and `lut` from the layer's `small` blob, the rest in a slot.
struct Matrix<'a> {
    n: usize,
    k: usize,
    slices: usize,
    off: &'a [u32],
    lut: &'a [u16],
    stream: *const u32,
    lo: *const u8,
}
// SAFETY: the pointers are only read, and live as long as the job (`CpuExperts::start`).
unsafe impl Sync for Matrix<'_> {}

/// The code table by what the kernels below look up.
#[repr(align(64))]
struct Table {
    len: [u8; 256],
    sym: [u8; 256],
    /// len | sym << 24
    both: [u32; 256],
}

impl Table {
    fn new(lut: &[u16]) -> Self {
        let mut t = Self { len: [0; 256], sym: [0; 256], both: [0; 256] };
        for (i, &e) in lut.iter().enumerate() {
            (t.len[i], t.sym[i]) = (e as u8, (e >> 8) as u8);
            t.both[i] = (e & 0xff) as u32 | ((e >> 8) as u32) << 24;
        }
        t
    }
}

/// `f2bf` of common.cuh.
fn f2bf(f: f32) -> u16 {
    let u = f.to_bits();
    if u & 0x7fff_ffff > 0x7f80_0000 {
        return (u >> 16) as u16 | 0x40;
    }
    (u.wrapping_add(0x7fff + (u >> 16 & 1)) >> 16) as u16
}

fn bf2f(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// bf16(silu(g)) of every bf16 g.
static SILU: LazyLock<Vec<u16>> = LazyLock::new(|| {
    (0..=u16::MAX)
        .map(|g| {
            let x = bf2f(g);
            f2bf(x / (1.0 + (-x).exp()))
        })
        .collect()
});

/// `warp_sum`: lanes l and l ^ 16, then 8, 4, 2, 1.
fn tree(a: &mut [f32; 32]) -> f32 {
    for o in [16, 8, 4, 2, 1] {
        for l in 0..o {
            a[l] += a[l + o];
        }
    }
    a[0]
}

/// bf16 inputs as the kernels below read them: [block of 256][element of a chunk][lane].
fn staged(x: impl Fn(usize) -> u16, k: usize) -> Vec<f32> {
    (0..k).map(|i| bf2f(x(i / 256 * 256 + i % 32 * 8 + i % 256 / 32))).collect()
}

/// Rows of slice `s`. The streams are 32 columns per row: 2 vectors of lanes.
///
/// # Safety
/// The CPU has the features; `y` has room for the matrix's rows.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vbmi,avx512vbmi2,fma,bmi1")]
unsafe fn slice_avx512(h: &Matrix, t: &Table, s: usize, xt: &[f32], y: *mut u16) {
    unsafe {
        let (g0, g1) = slice_groups(h.n, HZ_ROWS, h.slices, s);
        let (k, nu) = (h.k, h.k / 256);
        let st = h.stream.add(h.off[s] as usize);
        let ld = |p: *const u8| _mm512_loadu_si512(p as *const __m512i);
        let (l0, l1, l2, l3) = (ld(t.len.as_ptr()), ld(t.len.as_ptr().add(64)), ld(t.len.as_ptr().add(128)), ld(t.len.as_ptr().add(192)));
        let (s0, s1, s2, s3) = (ld(t.sym.as_ptr()), ld(t.sym.as_ptr().add(64)), ld(t.sym.as_ptr().add(128)), ld(t.sym.as_ptr().add(192)));
        const B3: u64 = 0x8888_8888_8888_8888;
        const B0: u64 = 0x1111_1111_1111_1111;
        // Byte e of each of the 16 chunks of 128 low bytes, to byte 2 of a lane.
        let mut pick = [_mm512_setzero_si512(); 8];
        for (e, p) in pick.iter_mut().enumerate() {
            let mut ix = [0u8; 64];
            for l in 0..16 {
                ix[l * 4 + 2] = (l * 8 + e) as u8;
            }
            *p = ld(ix.as_ptr());
        }
        const B2: u64 = 0x4444_4444_4444_4444;
        let c32 = _mm512_set1_epi32(32);
        for r in 0..4 {
            let sr = st.add(r * 32);
            let col = |w: usize, v: usize| _mm512_loadu_si512(sr.add(w * 128 + v * 16) as *const __m512i);
            let mut hi = [col(0, 0), col(0, 1)];
            let mut lw = [col(1, 0), col(1, 1)];
            let mut cnt = [_mm512_set1_epi32(64); 2];
            let lane = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
            // Word index (from sr) of each lane's next word.
            let mut at = [_mm512_add_epi32(lane, _mm512_set1_epi32(256)), _mm512_add_epi32(lane, _mm512_set1_epi32(272))];
            for g in g0..g1 {
                let mut acc = [_mm512_setzero_ps(); 2];
                let lo = h.lo.add((g * 4 + r) * k);
                for u in 0..nu {
                    let x = xt.as_ptr().add(u * 256);
                    let mut f = [_mm512_setzero_ps(); 2];
                    let mut first = [_mm512_setzero_ps(); 2];
                    for half in 0..2 {
                        for v in 0..2 {
                            let m = _mm512_cmplt_epi32_mask(cnt[v], c32);
                            if m != 0 {
                                let n = _mm512_mask_i32gather_epi32::<4>(_mm512_setzero_si512(), m, at[v], sr as *const i32);
                                hi[v] = _mm512_or_si512(hi[v], _mm512_srlv_epi32(n, cnt[v]));
                                lw[v] = _mm512_or_si512(lw[v], _mm512_sllv_epi32(n, _mm512_sub_epi32(c32, cnt[v])));
                                cnt[v] = _mm512_mask_add_epi32(cnt[v], m, cnt[v], c32);
                                at[v] = _mm512_mask_add_epi32(at[v], m, at[v], _mm512_set1_epi32(128));
                            }
                        }
                        // The low bytes of this block: lanes 0..16, 16..32.
                        let lb = [[ld(lo.add(u * 256)), ld(lo.add(u * 256 + 64))], [ld(lo.add(u * 256 + 128)), ld(lo.add(u * 256 + 192))]];
                        for q in 0..4 {
                            let e = half * 4 + q;
                            for v in 0..2 {
                                let top = _mm512_movepi8_mask(hi[v]);
                                let sy = _mm512_or_si512(
                                    _mm512_maskz_permutex2var_epi8(!top & B3, s0, hi[v], s1),
                                    _mm512_maskz_permutex2var_epi8(top & B3, s2, hi[v], s3),
                                );
                                let ix = _mm512_srli_epi32::<24>(hi[v]);
                                let len = _mm512_or_si512(
                                    _mm512_maskz_permutex2var_epi8(!(top >> 3) & B0, l0, ix, l1),
                                    _mm512_maskz_permutex2var_epi8((top >> 3) & B0, l2, ix, l3),
                                );
                                hi[v] = _mm512_shldv_epi32(hi[v], lw[v], len);
                                lw[v] = _mm512_sllv_epi32(lw[v], len);
                                cnt[v] = _mm512_sub_epi32(cnt[v], len);
                                let lo8 = _mm512_maskz_permutex2var_epi8(B2, lb[v][0], pick[e], lb[v][1]);
                                let w = _mm512_castsi512_ps(_mm512_or_si512(sy, lo8));
                                let xe = |e: usize| _mm512_loadu_ps(x.add(e * 32 + v * 16));
                                match e {
                                    0 => first[v] = w,
                                    1 => {
                                        f[v] = _mm512_mul_ps(w, xe(1));
                                        f[v] = _mm512_fmadd_ps(first[v], xe(0), f[v]);
                                    }
                                    _ => f[v] = _mm512_fmadd_ps(w, xe(e), f[v]),
                                }
                            }
                        }
                    }
                    for v in 0..2 {
                        acc[v] = _mm512_add_ps(acc[v], f[v]);
                    }
                }
                let mut a = [0f32; 32];
                _mm512_storeu_ps(a.as_mut_ptr(), acc[0]);
                _mm512_storeu_ps(a.as_mut_ptr().add(16), acc[1]);
                *y.add(g * 4 + r) = f2bf(tree(&mut a));
            }
        }
    }
}

/// As `slice_avx512`, without its byte permutations: table lookups one by one.
///
/// # Safety
/// As `slice_avx512`.
#[target_feature(enable = "avx2,fma,bmi1")]
unsafe fn slice_avx2(h: &Matrix, t: &Table, s: usize, xt: &[f32], y: *mut u16) {
    unsafe {
        let (g0, g1) = slice_groups(h.n, HZ_ROWS, h.slices, s);
        let (k, nu) = (h.k, h.k / 256);
        let st = h.stream.add(h.off[s] as usize);
        let (c32, top) = (_mm256_set1_epi32(32), _mm256_set1_epi32(0xff00_0000u32 as i32));
        let ff = _mm256_set1_epi32(0xff);
        for r in 0..4 {
            let sr = st.add(r * 32);
            let mut hi = [_mm256_setzero_si256(); 4];
            let (mut lw, mut cnt, mut at) = (hi, [_mm256_set1_epi32(64); 4], hi);
            for v in 0..4 {
                hi[v] = _mm256_loadu_si256(sr.add(v * 8) as *const __m256i);
                lw[v] = _mm256_loadu_si256(sr.add(128 + v * 8) as *const __m256i);
                at[v] = _mm256_add_epi32(_mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7), _mm256_set1_epi32(256 + 8 * v as i32));
            }
            let pick = |p: *const __m256i, ix: __m256i, m: __m256i| -> __m256i {
                let mut i = [0u32; 8];
                _mm256_storeu_si256(i.as_mut_ptr() as *mut __m256i, ix);
                let mut a = [0u32; 8];
                let mut q = _mm256_movemask_ps(_mm256_castsi256_ps(m)) as u32;
                while q != 0 {
                    let l = q.trailing_zeros() as usize;
                    *a.get_unchecked_mut(l) = *(p as *const u32).add(*i.get_unchecked(l) as usize);
                    q &= q - 1;
                }
                _mm256_loadu_si256(a.as_ptr() as *const __m256i)
            };
            let look = |ix: __m256i| -> __m256i {
                let (a, b) = (_mm256_castsi256_si128(ix), _mm256_extracti128_si256::<1>(ix));
                let (a0, a1, b0, b1) =
                    (_mm_cvtsi128_si64(a) as u64, _mm_extract_epi64::<1>(a) as u64, _mm_cvtsi128_si64(b) as u64, _mm_extract_epi64::<1>(b) as u64);
                let g = |q: u64| *t.both.get_unchecked((q & 0xff) as usize) as u64 | (*t.both.get_unchecked((q >> 32) as usize) as u64) << 32;
                _mm256_set_epi64x(g(b1) as i64, g(b0) as i64, g(a1) as i64, g(a0) as i64)
            };
            for g in g0..g1 {
                let mut acc = [_mm256_setzero_ps(); 4];
                let lo = h.lo.add((g * 4 + r) * k);
                for u in 0..nu {
                    let x = xt.as_ptr().add(u * 256);
                    for v in 0..4 {
                        // Low bytes of 8 chunks: dwords of elements 0..4 and 4..8 of each.
                        let p = lo.add(u * 256 + v * 64) as *const __m256i;
                        let (a, b) = (_mm256_loadu_ps(p as *const f32), _mm256_loadu_ps(p.add(1) as *const f32));
                        let fix = |z: __m256| _mm256_permute4x64_epi64::<0b11011000>(_mm256_castps_si256(z));
                        let lbs = [fix(_mm256_shuffle_ps::<0b10001000>(a, b)), fix(_mm256_shuffle_ps::<0b11011101>(a, b))];
                        let (mut f, mut first) = (_mm256_setzero_ps(), _mm256_setzero_ps());
                        for half in 0..2 {
                            let m = _mm256_cmpgt_epi32(c32, cnt[v]);
                            if _mm256_testz_si256(m, m) == 0 {
                                let n = pick(sr as *const __m256i, at[v], m);
                                hi[v] = _mm256_or_si256(hi[v], _mm256_srlv_epi32(n, cnt[v]));
                                lw[v] = _mm256_or_si256(lw[v], _mm256_sllv_epi32(n, _mm256_sub_epi32(c32, cnt[v])));
                                cnt[v] = _mm256_add_epi32(cnt[v], _mm256_and_si256(m, c32));
                                at[v] = _mm256_add_epi32(at[v], _mm256_and_si256(m, _mm256_set1_epi32(128)));
                            }
                            for q in 0..4 {
                                let e = half * 4 + q;
                                let en = look(_mm256_srli_epi32::<24>(hi[v]));
                                let len = _mm256_and_si256(en, ff);
                                hi[v] = _mm256_or_si256(_mm256_sllv_epi32(hi[v], len), _mm256_srlv_epi32(lw[v], _mm256_sub_epi32(c32, len)));
                                lw[v] = _mm256_sllv_epi32(lw[v], len);
                                cnt[v] = _mm256_sub_epi32(cnt[v], len);
                                let b = _mm256_and_si256(_mm256_srlv_epi32(lbs[half], _mm256_set1_epi32(8 * q as i32)), ff);
                                let w = _mm256_castsi256_ps(_mm256_or_si256(_mm256_and_si256(en, top), _mm256_slli_epi32::<16>(b)));
                                let xe = |e: usize| _mm256_loadu_ps(x.add(e * 32 + v * 8));
                                match e {
                                    0 => first = w,
                                    1 => f = _mm256_fmadd_ps(first, xe(0), _mm256_mul_ps(w, xe(1))),
                                    _ => f = _mm256_fmadd_ps(w, xe(e), f),
                                }
                            }
                        }
                        acc[v] = _mm256_add_ps(acc[v], f);
                    }
                }
                let mut a = [0f32; 32];
                for v in 0..4 {
                    _mm256_storeu_ps(a.as_mut_ptr().add(v * 8), acc[v]);
                }
                *y.add(g * 4 + r) = f2bf(tree(&mut a));
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum Simd {
    Avx512,
    Avx2,
}

fn simd() -> Option<Simd> {
    macro_rules! has {
        ($($f:tt),*) => { $(is_x86_feature_detected!($f))&&* };
    }
    if has!("avx512f", "avx512bw", "avx512vl", "avx512dq", "avx512vbmi", "avx512vbmi2", "fma", "bmi1") {
        Some(Simd::Avx512)
    } else if has!("avx2", "fma", "bmi1") {
        Some(Simd::Avx2)
    } else {
        None
    }
}

/// y = bf16(m x) for the rows of slice `s`, x `staged`.
///
/// # Safety
/// The CPU has the features (`simd`); `y` has room for the matrix's rows.
unsafe fn rows(how: Simd, m: &Matrix, t: &Table, s: usize, x: &[f32], y: *mut u16) {
    assert!(x.len() == m.k && m.off.len() > m.slices && s < m.slices);
    // SAFETY: as above.
    unsafe {
        match how {
            Simd::Avx512 => slice_avx512(m, t, s, x, y),
            Simd::Avx2 => slice_avx2(m, t, s, x, y),
        }
    }
}

/// Where a job finds an expert and leaves its output (bf16 [H]): addresses, as it crosses threads.
pub(crate) struct Job {
    pub(crate) layer: usize,
    pub(crate) expert: usize,
    /// gate_up stream and low bytes, down stream and low bytes.
    pub(crate) at: [usize; 4],
    pub(crate) out: usize,
    /// An `AtomicU64` whose bit `.1` says that the output is there.
    pub(crate) have: (usize, usize),
}

/// One of an expert's two GEMVs, its slices handed out to whoever comes.
struct Stage {
    table: Table,
    slices: usize,
    next: AtomicUsize,
    left: AtomicUsize,
    y: Vec<AtomicU16>,
}

impl Stage {
    fn new(m: &Matrix) -> Self {
        let y = (0..m.n).map(|_| AtomicU16::new(0)).collect();
        Self { table: Table::new(m.lut), slices: m.slices, next: AtomicUsize::new(0), left: AtomicUsize::new(m.slices), y }
    }

    /// Compute slices until none is left to take; whether this thread finished the last one.
    fn work(&self, how: Simd, m: &Matrix, x: &[f32]) -> bool {
        let mut last = false;
        loop {
            let s = self.next.fetch_add(1, Ordering::Relaxed);
            if s >= self.slices {
                return last;
            }
            // SAFETY: slices cover disjoint rows; y is read only once all are done (`left`).
            unsafe { rows(how, m, &self.table, s, x, self.y.as_ptr() as *mut u16) };
            last = self.left.fetch_sub(1, Ordering::AcqRel) == 1;
        }
    }

    fn y(&self, i: usize) -> u16 {
        self.y[i].load(Ordering::Relaxed)
    }
}

struct Work {
    job: Job,
    x: Arc<Vec<f32>>,
    up: Stage,
    down: Stage,
    /// The input of `down`, once `up` is done.
    act: OnceLock<Vec<f32>>,
    done: usize,
    seq: u64,
    since: Instant,
}

/// What the threads share.
struct Gang {
    how: Simd,
    /// Per layer the expert file's `small` blob: slice offsets and code tables (u32 aligned).
    small: Vec<Vec<u32>>,
    ne: usize,
    h: usize,
    /// The last jobs, number n at n % RING; how many there were.
    ring: Mutex<[Option<Arc<Work>>; RING]>,
    count: AtomicUsize,
    bell: Condvar,
    stop: AtomicBool,
    /// Experts being computed, and 1 while the layer may get more.
    open: AtomicUsize,
    running: AtomicUsize,
    /// Nanoseconds from an expert's start to its end.
    time: AtomicU64,
}

/// More than the experts of a layer, whose jobs end before the next layer's begin.
const RING: usize = 32;
/// Without work for this long the threads sleep. Awake they are twice as fast: a layer's pause is
/// enough for the cores to slow down (i5-11400H: 0.55 ms per expert instead of 0.3).
const AWAKE: Duration = Duration::from_millis(10);

impl Gang {
    fn matrix(&self, j: &Job, down: bool) -> Matrix<'_> {
        let blob = &self.small[j.layer][..];
        let base = (2 * self.ne * 24).next_multiple_of(256) / 4;
        let m = j.expert + if down { self.ne } else { 0 };
        let r: &[[u32; 2]; 3] = bytemuck::cast_ref::<[u32; 6], _>(blob[m * 6..m * 6 + 6].try_into().unwrap());
        let (off, lut, [slices, n]) = (base + r[0][0] as usize / 4, base + r[1][0] as usize / 4, r[2].map(|v| v as usize));
        let (off, lut) = (&blob[off..off + slices + 1], bytemuck::cast_slice(&blob[lut..lut + 128]));
        let (k, at) = if down { (self.inner(j), &j.at[2..]) } else { (self.h, &j.at[..2]) };
        Matrix { n, k, slices, off, lut, stream: at[0] as *const u32, lo: at[1] as *const u8 }
    }

    /// The experts' inner size: half the rows of gate_up.
    fn inner(&self, j: &Job) -> usize {
        self.small[j.layer][j.expert * 6 + 5] as usize / 2
    }

    fn compute(&self, w: &Work) {
        if w.up.work(self.how, &self.matrix(&w.job, false), &w.x) {
            let im = w.up.y.len() / 2;
            // As moe_down_op stages it.
            let act = staged(|i| f2bf(bf2f(SILU[w.up.y(i) as usize]) * bf2f(w.up.y(im + i))), im);
            let _ = w.act.set(act);
        }
        let act = loop {
            match w.act.get() {
                Some(a) => break a,
                None => std::hint::spin_loop(),
            }
        };
        if w.down.work(self.how, &self.matrix(&w.job, true), act) {
            let out = w.job.out as *mut u16;
            // SAFETY: room for h values (`start`).
            (0..self.h).for_each(|i| unsafe { out.add(i).write(w.down.y(i)) });
            // SAFETY: valid until `finish`.
            unsafe { &*(w.job.have.0 as *const AtomicU64) }.fetch_or(1 << w.job.have.1, Ordering::Release);
            self.time.fetch_add(w.since.elapsed().as_nanos() as u64, Ordering::Relaxed);
            // SAFETY: valid until `finish`, which waits for `running`.
            self.close(unsafe { &*(w.done as *const AtomicU64) }, w.seq);
            self.running.fetch_sub(1, Ordering::AcqRel);
        }
    }

    fn close(&self, done: &AtomicU64, seq: u64) {
        if self.open.fetch_sub(1, Ordering::AcqRel) == 1 {
            done.store(seq, Ordering::Release);
        }
    }

    fn run(&self) {
        let mut seen = 0;
        loop {
            let (mut idle, mut n) = (Instant::now(), 0u32);
            while self.count.load(Ordering::Acquire) == seen {
                if self.stop.load(Ordering::Relaxed) {
                    return;
                }
                n = n.wrapping_add(1);
                if n.is_multiple_of(256) && idle.elapsed() > AWAKE {
                    let mut ring = self.ring.lock().unwrap();
                    while self.count.load(Ordering::Acquire) == seen && !self.stop.load(Ordering::Relaxed) {
                        ring = self.bell.wait(ring).unwrap();
                    }
                    idle = Instant::now();
                }
                std::hint::spin_loop();
            }
            // Jobs further back than the ring ended long ago.
            seen = seen.max(self.count.load(Ordering::Acquire).saturating_sub(RING));
            let w = self.ring.lock().unwrap()[seen % RING].clone();
            seen += 1;
            if let Some(w) = w {
                self.compute(&w);
            }
        }
    }
}

pub(crate) struct CpuExperts {
    gang: Arc<Gang>,
    threads: Vec<JoinHandle<()>>,
    /// The layer's input.
    x: Arc<Vec<f32>>,
}

impl CpuExperts {
    pub(crate) fn new(threads: usize, small: Vec<Vec<u8>>, ne: usize, h: usize) -> Result<Self> {
        let how = simd().context("experts on the CPU need AVX2 and FMA")?;
        ensure!(h.is_multiple_of(256), "experts on the CPU: hidden size {h}");
        let words = |b: Vec<u8>| -> Vec<u32> { b.chunks(4).map(|c| u32::from_le_bytes(std::array::from_fn(|i| c.get(i).copied().unwrap_or(0)))).collect() };
        LazyLock::force(&SILU);
        let gang = Arc::new(Gang {
            how,
            small: small.into_iter().map(words).collect(),
            ne,
            h,
            ring: Mutex::new([const { None }; RING]),
            count: AtomicUsize::new(0),
            bell: Condvar::new(),
            stop: AtomicBool::new(false),
            open: AtomicUsize::new(0),
            running: AtomicUsize::new(0),
            time: AtomicU64::new(0),
        });
        let mut all = Self { gang, threads: Vec::new(), x: Default::default() };
        for i in 0..threads {
            let g = all.gang.clone();
            all.threads.push(std::thread::Builder::new().name(format!("expert-{i}")).spawn(move || g.run())?);
        }
        Ok(all)
    }

    /// A layer begins; its input is the bf16 [H] at `x`.
    ///
    /// # Safety
    /// `x` is readable, and nothing writes it meanwhile.
    pub(crate) unsafe fn begin(&mut self, x: *const u16) {
        self.finish();
        // SAFETY: as above.
        self.x = Arc::new(staged(|i| unsafe { x.add(i).read_volatile() }, self.gang.h));
        self.gang.open.store(1, Ordering::Release);
    }

    /// From the start of each expert to its end, summed.
    pub(crate) fn time(&self) -> Duration {
        Duration::from_nanos(self.gang.time.load(Ordering::Relaxed))
    }

    pub(crate) fn idle(&self) -> bool {
        self.gang.running.load(Ordering::Acquire) == 0
    }

    /// The layer gets no more experts: `done` becomes `seq` once all are computed.
    pub(crate) fn end(&self, done: &AtomicU64, seq: u64) {
        self.gang.close(done, seq);
    }

    /// Wait for the jobs.
    pub(crate) fn finish(&self) {
        while !self.idle() {
            std::hint::spin_loop();
        }
    }

    /// Compute an expert of this layer, at most 16. `done`, `seq`: as in `end`.
    ///
    /// # Safety
    /// The job's memory and `done` stay valid, and the expert unchanged, until `finish`.
    pub(crate) unsafe fn start(&self, job: Job, done: &AtomicU64, seq: u64) {
        let g = &self.gang;
        g.open.fetch_add(1, Ordering::AcqRel);
        g.running.fetch_add(1, Ordering::AcqRel);
        let (up, down) = (Stage::new(&g.matrix(&job, false)), Stage::new(&g.matrix(&job, true)));
        let (x, done, since) = (self.x.clone(), done as *const AtomicU64 as usize, Instant::now());
        let w = Arc::new(Work { job, x, up, down, act: OnceLock::new(), done, seq, since });
        let mut ring = g.ring.lock().unwrap();
        let n = g.count.load(Ordering::Relaxed);
        ring[n % RING] = Some(w);
        g.count.store(n + 1, Ordering::Release);
        drop(ring);
        g.bell.notify_all();
    }
}

impl Drop for CpuExperts {
    fn drop(&mut self) {
        self.finish();
        {
            let _ring = self.gang.ring.lock().unwrap();
            self.gang.stop.store(true, Ordering::Relaxed);
        }
        self.gang.bell.notify_all();
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// dot8 and warp_sum of common.cuh, one value at a time.
    fn plain(w: &[u16], k: usize, x: &[u16]) -> Vec<u16> {
        w.chunks(k)
            .map(|row| {
                let mut acc = [0f32; 32];
                for c in 0..k / 8 {
                    let (v, x) = (|e: usize| bf2f(row[c * 8 + e]), |e: usize| bf2f(x[c * 8 + e]));
                    let mut t = v(1) * x(1);
                    for e in [0, 2, 3, 4, 5, 6, 7] {
                        t = v(e).mul_add(x(e), t);
                    }
                    acc[c % 32] += t;
                }
                f2bf(tree(&mut acc))
            })
            .collect()
    }

    #[test]
    fn same_bits_as_the_plain_sum() {
        let Some(best) = simd() else { return };
        let mut seed = 7u64;
        let mut rnd = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as f32 / (1u64 << 30) as f32 - 1.0
        };
        for (n, k, slices) in [(64, 512, 5), (1024, 2048, 64), (2048, 512, 57)] {
            // Mostly small values, a few large ones: short and long codes.
            let w: Vec<u16> = (0..n * k).map(|_| f2bf(rnd() * rnd().powi(7) * 0.3)).collect();
            let x: Vec<u16> = (0..k).map(|_| f2bf(rnd() * 3.0)).collect();
            let l = amafloat_core::hgemv::encode(&w, n, k, HZ_ROWS, slices, crate::fast::HZ_LB).unwrap();
            let m = Matrix { n, k, slices, off: &l.slice_off, lut: &l.lut, stream: l.stream.as_ptr(), lo: l.lo.as_ptr() };
            for how in [best, Simd::Avx2] {
                let y = Stage::new(&m);
                assert!(y.work(how, &m, &staged(|i| x[i], k)));
                assert!((0..n).map(|i| y.y(i)).eq(plain(&w, k, &x)), "{how:?}, {n} x {k}");
            }
        }
    }
}
