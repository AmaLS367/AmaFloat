//! CPU replicas of the GPU kernels' exact arithmetic (summation order and
//! rounding), for bit-exact checks of any backend.

use crate::OutMode;

pub fn bf2f(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// Round to nearest even, quiet NaN (the kernels' `f2bf`).
pub fn f2bf(f: f32) -> u16 {
    let u = f.to_bits();
    if u & 0x7fff_ffff > 0x7f80_0000 {
        return ((u >> 16) | 0x40) as u16;
    }
    ((u + 0x7fff + ((u >> 16) & 1)) >> 16) as u16
}

/// Flush a denormal to a zero of the same sign.
fn flush(x: f32) -> f32 {
    if x.is_subnormal() { 0.0f32.copysign(x) } else { x }
}

/// The GPU's f32 ops; `ftz`: denormal inputs and results flushed (NVIDIA Vulkan).
#[derive(Clone, Copy)]
struct Fp {
    ftz: bool,
}

impl Fp {
    fn f(self, x: f32) -> f32 {
        if self.ftz { flush(x) } else { x }
    }
    fn fma(self, a: f32, b: f32, c: f32) -> f32 {
        self.f(self.f(a).mul_add(self.f(b), self.f(c)))
    }
    fn add(self, a: f32, b: f32) -> f32 {
        self.f(self.f(a) + self.f(b))
    }
    fn mul(self, a: f32, b: f32) -> f32 {
        self.f(self.f(a) * self.f(b))
    }
}

/// Sum of 32 lane values in the order of the xor butterfly 16, 8, 4, 2, 1.
fn warp_sum(fp: Fp, mut v: [f32; 32]) -> f32 {
    let mut o = 16;
    while o > 0 {
        let p = v;
        for l in 0..32 {
            v[l] = fp.add(p[l], p[l ^ o]);
        }
        o >>= 1;
    }
    v[0]
}

/// Per-row raw sums of `W x` in the kernels' order; `w(row, col)` is the f32 weight.
fn row_sums(fp: Fp, n: usize, k: usize, x: &[f32], w: impl Fn(usize, usize) -> f32) -> Vec<f32> {
    let nu = k / 256;
    (0..n)
        .map(|row| {
            let mut acc = [0f32; 32];
            for (lane, a) in acc.iter_mut().enumerate() {
                for u in 0..nu {
                    let c = (lane + 32 * u) * 8;
                    for e in 0..8 {
                        *a = fp.fma(w(row, c + e), x[c + e], *a);
                    }
                }
            }
            warp_sum(fp, acc)
        })
        .collect()
}

/// `y = W x (+ bias)` for BF16 `W` (`[n][k]`), as `hgemv` / `pgemv` compute it.
/// Each row's result does not depend on the slicing. `ftz`: flush f32 denormals.
pub fn gemv_bf16(w: &[u16], n: usize, k: usize, x: &[u16], bias: Option<&[u16]>, ftz: bool) -> Vec<u16> {
    let fp = Fp { ftz };
    let xf: Vec<f32> = x.iter().map(|&b| bf2f(b)).collect();
    row_sums(fp, n, k, &xf, |r, c| bf2f(w[r * k + c]))
        .into_iter()
        .enumerate()
        .map(|(r, s)| {
            let o = f2bf(s);
            match bias {
                Some(b) => f2bf(fp.add(bf2f(o), bf2f(b[r]))),
                None => o,
            }
        })
        .collect()
}

/// 8-bit GEMV as `hgemv8` / `pgemv8` compute it. `y_in` is the bf16 `y` for
/// [`OutMode::ResidualBf16`]. Returns f32 bits for [`OutMode::F32`], bf16 otherwise.
#[allow(clippy::too_many_arguments)]
pub fn gemv_u8(
    w: &[u8],
    n: usize,
    k: usize,
    val_lut: &[f32; 256],
    row_scale: Option<&[f32]>,
    x: &[u16],
    mode: OutMode,
    y_in: Option<&[u16]>,
    ftz: bool,
) -> Vec<u32> {
    let fp = Fp { ftz };
    let xf: Vec<f32> = x.iter().map(|&b| bf2f(b)).collect();
    row_sums(fp, n, k, &xf, |r, c| val_lut[w[r * k + c] as usize])
        .into_iter()
        .enumerate()
        .map(|(r, mut s)| {
            if let Some(sc) = row_scale {
                s = fp.mul(s, sc[r]);
            }
            match mode {
                OutMode::F32 => s.to_bits(),
                OutMode::Bf16 => f2bf(s) as u32,
                OutMode::ResidualBf16 => f2bf(fp.add(bf2f(y_in.expect("residual needs y")[r]), s)) as u32,
            }
        })
        .collect()
}

/// Rows `ids` of BF16 `W`, optionally scaled (`gather` kernel).
pub fn gather_bf16(w: &[u16], k: usize, ids: &[u32], scale: Option<f32>, ftz: bool) -> Vec<u16> {
    let fp = Fp { ftz };
    ids.iter()
        .flat_map(|&t| {
            let row = &w[t as usize * k..(t as usize + 1) * k];
            row.iter().map(move |&v| match scale {
                Some(s) => f2bf(fp.mul(bf2f(v), s)),
                None => v,
            })
        })
        .collect()
}
