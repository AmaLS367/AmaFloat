//! `amafloat info`: what is in an `.amaf` (or `.safetensors`) file, without decoding it.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use amafloat_core::container::AmafFile;
use amafloat_core::safetensors::SafeTensorsFile;
use amafloat_core::varbit::dtype_bit_width;
use anyhow::{Result, bail, ensure};

use crate::{gb, pct, trunc};

pub fn run(path: &Path, per_tensor: bool) -> Result<()> {
    let files = files(path)?;
    let (mut src, mut out) = (0u64, 0u64);
    for (i, f) in files.iter().enumerate() {
        if i > 0 {
            println!();
        }
        let (s, o) = match f.extension().and_then(|e| e.to_str()) {
            Some("amaf") => amaf(f, per_tensor)?,
            Some("safetensors") => safetensors(f, per_tensor)?,
            _ => bail!("{}: expected an .amaf or .safetensors file", f.display()),
        };
        src += s;
        out += o;
    }
    if files.len() > 1 {
        println!("\ntotal: {} files, {} -> {} ({:.2}%)", files.len(), gb(src), gb(out), pct(out, src));
    }
    Ok(())
}

fn files(path: &Path) -> Result<Vec<PathBuf>> {
    ensure!(path.exists(), "{} does not exist", path.display());
    if path.is_file() {
        return Ok(vec![path.to_path_buf()]);
    }
    let mut v: Vec<_> = std::fs::read_dir(path)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_file() && p.extension().is_some_and(|e| e == "amaf" || e == "safetensors"))
        .collect();
    v.sort();
    ensure!(!v.is_empty(), "no .amaf or .safetensors files in {}", path.display());
    Ok(v)
}

#[derive(Default)]
struct Row {
    tensors: usize,
    src: u64,
    stored: u64,
    encodings: BTreeMap<String, usize>,
}

/// Returns `(source bytes, file bytes)`.
fn amaf(path: &Path, per_tensor: bool) -> Result<(u64, u64)> {
    let f = AmafFile::open(path)?;
    let m = &f.manifest;
    let src = 8 + m.source_header.len() as u64 + m.source_data_len;
    let crc = m.tensors.iter().filter(|t| t.crc32.is_some()).count();
    println!("{}", path.display());
    println!("  format     .amaf v{}", f.version());
    println!("  size       {} (original .safetensors {}, {:.2}%)", gb(f.file_len()), gb(src), pct(f.file_len(), src));
    println!("  tensors    {}", m.tensors.len());
    println!(
        "  checksums  {}",
        match crc {
            0 => "none (written before format v3)".to_string(),
            c if c == m.tensors.len() => "CRC-32 on every tensor".to_string(),
            c => format!("{c} of {} tensors", m.tensors.len()),
        }
    );

    let mut rows: BTreeMap<&str, Row> = BTreeMap::new();
    for (i, t) in m.tensors.iter().enumerate() {
        let r = rows.entry(&t.dtype).or_default();
        r.tensors += 1;
        r.src += t.src_len();
        // Identical tensors are stored once: count their sections for the first only.
        if !m.tensors[..i].iter().any(|first| first.crc32 == t.crc32 && first.shares_storage(t)) {
            r.stored += t.stored_bytes();
        }
        *r.encodings.entry(t.encoding()).or_default() += 1;
    }
    println!("\n  {:<9} {:>8} {:>12} {:>12} {:>8} {:>10}  encodings", "dtype", "tensors", "original", "stored", "ratio", "bits/w");
    for (dtype, r) in &rows {
        let bpw = dtype_bit_width(dtype).map(|bw| format!("{:.3}", r.stored as f64 * bw as f64 / r.src.max(1) as f64)).unwrap_or_else(|| "-".into());
        let enc = r.encodings.iter().map(|(k, v)| format!("{k} {v}")).collect::<Vec<_>>().join(", ");
        println!("  {dtype:<9} {:>8} {:>12} {:>12} {:>7.2}% {bpw:>10}  {enc}", r.tensors, gb(r.src), gb(r.stored), pct(r.stored, r.src));
    }

    if per_tensor {
        println!("\n  {:<56} {:<7} {:<18} {:<13} {:>12} {:>8}", "tensor", "dtype", "shape", "encoding", "original", "ratio");
        for t in &m.tensors {
            println!(
                "  {:<56} {:<7} {:<18} {:<13} {:>12} {:>7.2}%",
                trunc(&t.name, 56),
                t.dtype,
                trunc(&format!("{:?}", t.shape), 18),
                t.encoding(),
                gb(t.src_len()),
                pct(t.stored_bytes(), t.src_len())
            );
        }
    }
    Ok((src, f.file_len()))
}

fn safetensors(path: &Path, per_tensor: bool) -> Result<(u64, u64)> {
    let f = SafeTensorsFile::open(path)?;
    println!("{}", path.display());
    println!("  format     .safetensors (not compressed; `amafloat analyze` predicts the ratio)");
    println!("  size       {}", gb(f.file_len()));
    println!("  tensors    {}", f.tensors.len());
    let mut by: BTreeMap<&str, (usize, u64)> = BTreeMap::new();
    for t in &f.tensors {
        let e = by.entry(&t.dtype).or_default();
        e.0 += 1;
        e.1 += t.end - t.start;
    }
    println!("\n  {:<9} {:>8} {:>12}", "dtype", "tensors", "size");
    for (d, (n, b)) in &by {
        println!("  {d:<9} {n:>8} {:>12}", gb(*b));
    }
    if per_tensor {
        println!("\n  {:<56} {:<7} {:<18} {:>12}", "tensor", "dtype", "shape", "size");
        for t in &f.tensors {
            println!("  {:<56} {:<7} {:<18} {:>12}", trunc(&t.name, 56), t.dtype, trunc(&format!("{:?}", t.shape), 18), gb(t.end - t.start));
        }
    }
    Ok((f.file_len(), f.file_len()))
}
