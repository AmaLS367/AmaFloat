//! CPU audit of the two tied, single-shard Qwen fixtures (no GPU required).
use amafloat_core::{
    hgemv,
    hgemv2::{self, Alpha, Hg2Layout},
};
use anyhow::{Result, ensure};
use rayon::prelude::*;
use std::{
    fs::File,
    io::{Read, Seek, SeekFrom},
};

// Independent LSB/MSB reader of the actual mega_hz2 metadata and LUT.
fn audit(h: &Hg2Layout, weights: &[u16]) -> [usize; 6] {
    let lut = h.lut_u16_rev();
    let meta = h.meta();
    (0..h.slices)
        .into_par_iter()
        .map(|s| {
            let (a, b) = hgemv2::slice_groups(h.n, h.slices, s);
            let start = meta[s * 2] as usize;
            let m = meta[s * 2 + 1] as usize;
            let height = m & 65535;
            let mut bits = [[0usize; 32]; 4];
            for (r, row) in bits.iter_mut().enumerate() {
                let rev = r % 2 == 1;
                for (l, pos) in row.iter_mut().enumerate() {
                    let col = 32 * (r / 2) + if rev { (l + (m >> (16 + 8 * (r / 2)))) & 31 } else { l };
                    for g in a..b {
                        for j in (l * 8..h.k).step_by(256) {
                            let base = (g * 4 + r) * h.k + j;
                            for i in base..base + 8 {
                                let q = *pos / 32;
                                let shift = *pos % 32;
                                let idx = start + col + 64 * if rev { height - 1 - q } else { q };
                                let x = h.stream[idx] as u64;
                                let entry = if rev {
                                    lut[256 + (((x | (h.stream[idx - 64] as u64) << 32) >> shift) & 255) as usize]
                                } else {
                                    lut[((((x << 32) | h.stream[idx + 64] as u64) << shift) >> 56) as usize]
                                };
                                assert_ne!(entry & 255, 0);
                                assert_eq!((entry & 0xff00) | h.lo[i] as u16, weights[i]);
                                *pos += (entry & 255) as usize;
                            }
                        }
                    }
                }
            }
            let mut separate = 0;
            let mut optimal = 0;
            let mut heights = [0; 2];
            let mut affine = 0;
            let mut sorted = 0;
            for p in 0..2 {
                let rot = (m >> (16 + 8 * p)) & 31;
                let mut x = bits[2 * p];
                let mut y = bits[2 * p + 1];
                let max = (0..32).map(|i| x[i] + y[(i + 32 - rot) & 31]).max().unwrap();
                assert!(max <= height * 32);
                heights[p] = max.div_ceil(32);
                separate += heights[p] * 128;
                // Two spare bits per pair select an odd stride. Each map is a
                // permutation, so a warp still reads one contiguous cache line.
                let best = [1, 31, 9, 23]
                    .into_iter()
                    .flat_map(|stride| (0..32).map(move |offset| (0..32).map(|i| x[(stride * i + offset) & 31] + y[i]).max().unwrap()))
                    .min()
                    .unwrap()
                    .div_ceil(32);
                assert!(best <= heights[p]);
                affine = affine.max(best * 256);
                x.sort_unstable();
                y.sort_unstable();
                let ideal = (0..32).map(|i| x[i] + y[31 - i]).max().unwrap().div_ceil(32);
                optimal += ideal * 128;
                sorted = sorted.max(ideal * 256);
            }
            // Five spare metadata bits after reserving the compact anchor flag.
            // A sign and four magnitude bits shrink the shorter pair by up to
            // 15 rows. Alternatively store two packed 32 x 5-bit permutations
            // only when they reduce the common height (before index overhead).
            let delta = heights[0].abs_diff(heights[1]).min(15) * 128;
            let common = height * 256;
            [bits.iter().flatten().sum(), separate, optimal, delta, common - affine, common.saturating_sub(sorted + 40)]
        })
        .reduce(|| [0; 6], |a, b| std::array::from_fn(|i| a[i] + b[i]))
}

fn main() -> Result<()> {
    for path in std::env::args().skip(1) {
        let mut file = File::open(&path)?;
        let mut len = [0; 8];
        file.read_exact(&mut len)?;
        let len = u64::from_le_bytes(len);
        let d: serde_json::Value = serde_json::from_reader((&mut file).take(len))?;
        let prefix = if d.get("model.embed_tokens.weight").is_some() { "model" } else { "model.language_model" };
        let mut sums = [0usize; 12];
        let mut count = 0;
        let mut matrix = |prefix: &str, names: &[&str], embed: bool| -> Result<()> {
            let mut w = Vec::<u16>::new();
            let mut k = 0;
            for name in names {
                let t = &d[format!("{prefix}.{name}.weight")];
                ensure!(t["dtype"] == "BF16", "{prefix}.{name}");
                let cols = t["shape"][1].as_u64().unwrap() as usize;
                ensure!(k == 0 || k == cols);
                k = cols;
                let at = w.len();
                w.resize(at + k * t["shape"][0].as_u64().unwrap() as usize, 0);
                file.seek(SeekFrom::Start(8 + len + t["data_offsets"][0].as_u64().unwrap()))?;
                file.read_exact(bytemuck::cast_slice_mut(&mut w[at..]))?;
            }
            let n = w.len() / k;
            ensure!(k % 256 == 0);
            let nw = 256;
            let want = (nw * ((n as f64 / 4.0 / (nw * 16) as f64).round() as usize).max(1)).min(n / 4);
            let s = hgemv::best_slices(n, k, 4, want, nw);
            let every = if embed { 4 } else { 0 };
            let (v1, anchors) = hgemv::encode_with_offsets(&w, n, k, 4, s, 8, every)?;
            let old = v1.bytes() + anchors.len() * 2;
            let old_alloc = v1.stream.len() * 4 + v1.lo.len() + v1.slice_off.len() * 4 + 512 + anchors.len() * 2 + 48;
            drop(v1);
            let (v2, go) = hgemv2::encode_with_offsets(&w, n, k, s, Alpha::Hi, 8, 1, every)?;
            assert_eq!(anchors, go);
            if embed {
                let data = hgemv2::pack_anchors(&go).unwrap();
                for (i, &v) in go.iter().enumerate() {
                    assert_eq!(hgemv2::unpack_anchor(&data, go.len() / 32, i), v);
                }
                println!("packed anchors {} bytes", data.len() * 2);
                let spans: Vec<_> = go.as_chunks::<32>().0.iter().map(|row| row.iter().max().unwrap() - row.iter().min().unwrap()).collect();
                println!("anchor rows {} max span {} wider than u8 {}", spans.len(), spans.iter().max().unwrap(), spans.iter().filter(|&&s| s > 255).count());
            }
            let [bits, separate, opt, delta, affine, sorted] = audit(&v2, &w);
            let regions = (v2.stream.len() - hgemv2::PRE - hgemv2::POST) * 4;
            let alloc = v2.stream.len() * 4 + w.len() + s * 8 + 1024 + go.len() * 2 + 48;
            for (x, y) in sums.iter_mut().zip([
                old,
                v2.bytes() + go.len() * 2,
                old_alloc,
                alloc,
                regions * 8 - bits,
                regions - separate,
                regions - opt,
                s * 8,
                go.len() * 2,
                delta,
                affine,
                sorted,
            ]) {
                *x += y;
            }
            count += 1;
            Ok(())
        };
        matrix(prefix, &["embed_tokens"], true)?;
        for i in 0.. {
            let layer = format!("{prefix}.layers.{i}");
            if d.get(format!("{layer}.mlp.up_proj.weight")).is_none() {
                break;
            }
            if d.get(format!("{layer}.linear_attn.out_proj.weight")).is_some() {
                let a = format!("{layer}.linear_attn");
                matrix(&a, &["in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"], false)?;
                matrix(&a, &["out_proj"], false)?;
            } else {
                let a = format!("{layer}.self_attn");
                matrix(&a, &["q_proj", "k_proj", "v_proj"], false)?;
                matrix(&a, &["o_proj"], false)?;
            }
            let a = format!("{layer}.mlp");
            matrix(&a, &["gate_proj", "up_proj"], false)?;
            matrix(&a, &["down_proj"], false)?;
        }
        println!(
            "{path} {count} matrices, legacy v1/v2, allocated v1/v2, padding, separate savings, optimal savings, metadata, anchors, delta/affine/sorted savings (MiB)"
        );
        for (i, v) in sums.iter().enumerate() {
            print!("{:.4} ", *v as f64 / 1048576.0 / if i == 4 { 8.0 } else { 1.0 });
        }
        println!();
    }
    Ok(())
}
