//! Real encoded sizes of the `--bit-split grid` layout on a whole model (no GPU needed):
//! `cargo run --release -p amafloat-core --example grid_audit -- model.safetensors 0.1 0.18`
use amafloat_core::{gridsplit, hgemv, hgemv2, hgemv2::Alpha};
use anyhow::{Context, Result};
use std::{
    fs::File,
    io::{Read, Seek, SeekFrom},
};

/// Warps, and row groups per slice, of the megakernel on an RTX 3050 Laptop.
const WARPS: usize = 256;
const GROUPS: usize = 16;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (path, sets) = args.split_first().context("usage: grid_audit MODEL.safetensors STEP ...")?;
    let sets: Vec<f32> = sets.iter().map(|s| s.parse()).collect::<Result<_, _>>()?;
    let mut file = File::open(path)?;
    let mut len = [0; 8];
    file.read_exact(&mut len)?;
    let len = u64::from_le_bytes(len);
    let d: serde_json::Map<String, serde_json::Value> = serde_json::from_reader((&mut file).take(len))?;
    let mut bf = 0usize;
    // Per setting: Huffman streams, raw bits, the rest (tables, offsets, steps, anchors), host, exceptions.
    let mut sums = vec![[0usize; 5]; sets.len()];
    let mut hz = 0usize;
    for (name, t) in &d {
        let shape: Vec<usize> = t["shape"].as_array().map(|a| a.iter().filter_map(|x| x.as_u64()).map(|x| x as usize).collect()).unwrap_or_default();
        if shape.len() != 2
            || t["dtype"] != "BF16"
            || shape[1] < 256
            || ["vision", "audio", "embed_tokens_per_layer", "lm_head"].iter().any(|s| name.contains(s))
        {
            continue;
        }
        let (n, k) = (shape[0] / 4 * 4, shape[1]);
        let mut w = vec![0u16; n * k];
        file.seek(SeekFrom::Start(8 + len + t["data_offsets"][0].as_u64().context("offset")?))?;
        file.read_exact(bytemuck::cast_slice_mut(&mut w))?;
        let embed = name.contains("embed_tokens");
        let groups = n / 4;
        let want = (WARPS * ((groups as f64 / (WARPS * GROUPS) as f64).round() as usize).max(1)).min(groups);
        let slices = hgemv::best_slices(n, k, 4, want, WARPS);
        let every = if embed { 4 } else { 0 };
        bf += w.len() * 2;
        let (h, go) = hgemv2::encode_with_offsets(&w, n, k, slices, Alpha::Hi, 8, 1, every)?;
        hz += h.stream.len() * 4 + w.len() / 2 + slices * 8 + 1024 + go.len() * 2;
        drop(h);
        for (s, &c) in sums.iter_mut().zip(&sets) {
            let mut v = w.clone();
            let g = gridsplit::split(&mut v, n, k, c)?;
            let l: [u8; 256] = g.lengths[..].try_into()?;
            let (h, go) = hgemv2::encode_symbols(&v, n, k, slices, &l, gridsplit::LB, every, false)?;
            for (a, b) in s.iter_mut().zip([h.stream.len() * 4, g.raw.len(), slices * 8 + 1024 + n + (n + 1) * 4 + go.len() * 2, g.corr_bytes(), g.exceptions])
            {
                *a += b;
            }
        }
    }
    let pct = |b: usize| b as f64 / bf as f64 * 100.0;
    println!("{:.1} MiB of BF16; truncated split, 3 mantissa bits: {:.2} % in VRAM", bf as f64 / (1 << 20) as f64, pct(hz));
    for (s, c) in sums.iter().zip(&sets) {
        println!(
            "grid {c}: VRAM {:.2} % = streams {:.2} + raw {:.2} + tables {:.2}; host {:.2} bits per weight ({:.1} MiB), {:.3} % exceptions",
            pct(s[0] + s[1] + s[2]),
            pct(s[0]),
            pct(s[1]),
            pct(s[2]),
            pct(s[3]) * 0.16,
            s[3] as f64 / (1 << 20) as f64,
            s[4] as f64 / bf as f64 * 200.0
        );
    }
    Ok(())
}
