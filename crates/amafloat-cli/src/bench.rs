//! `amafloat bench`: CPU GEMV over every linear weight of a model, plain BF16 vs the
//! Huffman layout (`amafloat_core::cpu::gemv`), the CPU decode path of `--isq amaf`.
//! One pass = one GEMV per matrix, i.e. the weight traffic of one decoded token.

use std::path::Path;
use std::time::Instant;

use amafloat_core::cpu;
use amafloat_core::hgemv::{self, HgemvLayout};
use amafloat_core::safetensors::{SafeTensorsFile, find_files};
use anyhow::{Result, ensure};
use rayon::prelude::*;

/// Rows per group and code length limit used by `--isq amaf`.
const ROWS: usize = 4;
const LB: u32 = 8;

struct Mat {
    name: String,
    n: usize,
    k: usize,
    w: Vec<u16>,
    h: HgemvLayout,
}

/// Linear weights of the text decoder: 2-D BF16 (embedding tables only when they double as
/// `lm_head`; no vision / audio towers). `Some(false)`: such a weight in a shape `--isq amaf`
/// does not compress (it needs `N % 4 == 0`, `K % 256 == 0`), so it is skipped.
fn pick(name: &str, dtype: &str, shape: &[u64], has_lm_head: bool) -> Option<bool> {
    let skip = ["vision", "visual", "audio", "multi_modal", "mtp"];
    let n = name.to_ascii_lowercase();
    if dtype != "BF16" || shape.len() != 2 || skip.iter().any(|s| n.contains(s)) {
        return None;
    }
    if n.contains("embed") && (has_lm_head || n.contains("per_layer") || !n.ends_with("embed_tokens.weight")) {
        return None;
    }
    Some(shape[0].is_multiple_of(ROWS as u64) && shape[1].is_multiple_of(256))
}

#[inline(always)]
fn dot<const FMA: bool>(w: &[u16], x: &[f32]) -> f32 {
    let mut acc = [0f32; 16];
    for (wc, xc) in w.as_chunks::<16>().0.iter().zip(x.as_chunks::<16>().0) {
        for j in 0..16 {
            let a = f32::from_bits((wc[j] as u32) << 16);
            acc[j] = if FMA { a.mul_add(xc[j], acc[j]) } else { acc[j] + a * xc[j] };
        }
    }
    acc.iter().sum()
}

#[inline(always)]
fn rows<const FMA: bool>(w: &[u16], k: usize, x: &[f32], y: &mut [f32]) {
    for (i, v) in y.iter_mut().enumerate() {
        *v = dot::<FMA>(&w[i * k..(i + 1) * k], x);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn rows_avx2(w: &[u16], k: usize, x: &[f32], y: &mut [f32]) {
    rows::<true>(w, k, x, y)
}

/// Plain BF16 GEMV baseline: rows split over threads, 16 accumulators per row
/// (vectorized; AVX2 + FMA picked at run time on x86-64, NEON FMA on ARM64).
fn gemv_bf16(w: &[u16], k: usize, x: &[f32], y: &mut [f32]) {
    const CHUNK: usize = 16;
    y.par_chunks_mut(CHUNK).enumerate().for_each(|(c, ys)| {
        let w = &w[c * CHUNK * k..(c * CHUNK + ys.len()) * k];
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            // SAFETY: the features were detected above.
            return unsafe { rows_avx2(w, k, x, ys) };
        }
        rows::<{ cfg!(target_arch = "aarch64") }>(w, k, x, ys)
    });
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

pub fn run(model: &Path, iters: usize, threads: Option<usize>) -> Result<()> {
    if let Some(t) = threads {
        rayon::ThreadPoolBuilder::new().num_threads(t).build_global()?;
    }
    let threads = rayon::current_num_threads();
    let files = find_files(model)?;
    let opened: Vec<SafeTensorsFile> = files.iter().map(|f| SafeTensorsFile::open(f)).collect::<Result<_>>()?;
    let has_lm_head = opened.iter().flat_map(|f| &f.tensors).any(|t| t.name.ends_with("lm_head.weight"));

    let t = Instant::now();
    let mut mats = Vec::new();
    let (mut skipped, mut skipped_params) = (0usize, 0usize);
    for f in &opened {
        for st in &f.tensors {
            match pick(&st.name, &st.dtype, &st.shape, has_lm_head) {
                None => continue,
                Some(false) => {
                    skipped += 1;
                    skipped_params += (st.shape[0] * st.shape[1]) as usize;
                    continue;
                }
                Some(true) => {}
            }
            let (n, k) = (st.shape[0] as usize, st.shape[1] as usize);
            let w: Vec<u16> = f.data(st).as_chunks::<2>().0.iter().map(|b| u16::from_le_bytes([b[0], b[1]])).collect();
            let h = hgemv::encode(&w, n, k, ROWS, cpu::default_slices(n, ROWS, threads), LB)?;
            mats.push(Mat { name: st.name.clone(), n, k, w, h });
        }
    }
    ensure!(!mats.is_empty(), "no BF16 linear weights in {}", model.display());
    let encode_s = t.elapsed().as_secs_f64();

    // Lossless: the layout decodes back to the original bits.
    let t = Instant::now();
    for m in &mats {
        ensure!(cpu::dequant(&m.h) == m.w, "{}: decoded weights differ", m.name);
    }
    let verify_s = t.elapsed().as_secs_f64();

    let bf16_bytes: usize = mats.iter().map(|m| m.w.len() * 2).sum();
    let hz_bytes: usize = mats.iter().map(|m| m.h.bytes()).sum();
    let params: usize = mats.iter().map(|m| m.n * m.k).sum();

    // Deterministic inputs in [-1, 1).
    let mut seed = 0x9E3779B97F4A7C15u64;
    let xs: Vec<Vec<f32>> = mats
        .iter()
        .map(|m| {
            (0..m.k)
                .map(|_| {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    (seed >> 40) as f32 / (1u64 << 23) as f32 - 1.0
                })
                .collect()
        })
        .collect();
    let mut y0: Vec<Vec<f32>> = mats.iter().map(|m| vec![0.0; m.n]).collect();
    let mut y1 = y0.clone();

    let pass_bf16 = |y: &mut [Vec<f32>]| {
        let t = Instant::now();
        for ((m, x), y) in mats.iter().zip(&xs).zip(y.iter_mut()) {
            gemv_bf16(&m.w, m.k, x, y);
        }
        t.elapsed().as_secs_f64()
    };
    let pass_hz = |y: &mut [Vec<f32>]| {
        let t = Instant::now();
        for ((m, x), y) in mats.iter().zip(&xs).zip(y.iter_mut()) {
            cpu::gemv(&m.h, x, y);
        }
        t.elapsed().as_secs_f64()
    };

    pass_bf16(&mut y0);
    pass_hz(&mut y1);
    let (mut tb, mut th) = (Vec::new(), Vec::new());
    for _ in 0..iters.max(1) {
        tb.push(pass_bf16(&mut y0));
        th.push(pass_hz(&mut y1));
    }
    let (b, h) = (median(&mut tb), median(&mut th));

    // Same weights, different summation order: only rounding differences.
    let rel = y0.iter().flatten().zip(y1.iter().flatten()).map(|(a, b)| ((a - b).abs() / a.abs().max(1e-3)) as f64).fold(0.0, f64::max);

    let mib = |x: usize| x as f64 / (1 << 20) as f64;
    println!(
        "{} matrices, {:.1} M params ({skipped} BF16 2-D tensors, {:.1} M params, skipped: K % 256 != 0), {threads} threads",
        mats.len(),
        params as f64 / 1e6,
        skipped_params as f64 / 1e6
    );
    println!("encode {encode_s:.2}s, lossless check {verify_s:.2}s: OK, decoded weights bit-identical");
    println!("weights: BF16 {:.1} MiB, AmaFloat {:.1} MiB ({:.1} %)", mib(bf16_bytes), mib(hz_bytes), hz_bytes as f64 / bf16_bytes as f64 * 100.0);
    println!(
        "GEMV pass (one token's weights), median of {}: BF16 {:.2} ms ({:.1} GB/s), AmaFloat {:.2} ms ({:.1} GB/s), {:+.1} %",
        tb.len(),
        b * 1e3,
        bf16_bytes as f64 / b / 1e9,
        h * 1e3,
        hz_bytes as f64 / h / 1e9,
        (b / h - 1.0) * 100.0
    );
    println!("max relative output difference (summation order): {rel:.2e}");
    println!(
        "BENCH_JSON {{\"matrices\":{},\"params\":{params},\"threads\":{threads},\"bf16_bytes\":{bf16_bytes},\"amaf_bytes\":{hz_bytes},\
\"skipped\":{skipped},\"skipped_params\":{skipped_params},\"bf16_ms\":{:.4},\"amaf_ms\":{:.4},\"encode_s\":{encode_s:.3},\"lossless\":true,\"max_rel_diff\":{rel:.3e},\"iters\":{}}}",
        mats.len(),
        b * 1e3,
        h * 1e3,
        tb.len()
    );
    Ok(())
}
