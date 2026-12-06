use std::path::{Path, PathBuf};
use std::time::Instant;

use amafloat_core::codec::DEFAULT_BLOCK_SIZE;
use amafloat_core::container::{self, AmafFile};
use amafloat_core::safetensors::{SafeTensorsFile, find_files};
use amafloat_core::stats::{Bf16Stats, hist16};
use anyhow::{Context, Result, ensure};
use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(name = "amafloat", version, about = "Lossless compression of LLM weights")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Entropy of BF16 weights: what lossless coding can save.
    Analyze {
        /// A .safetensors file or a directory of them.
        path: PathBuf,
        /// Print one row per tensor.
        #[arg(long)]
        per_tensor: bool,
    },
    /// .safetensors -> .amaf (a directory maps to a directory).
    Compress {
        input: PathBuf,
        output: PathBuf,
        #[arg(long, default_value_t = DEFAULT_BLOCK_SIZE)]
        block_size: u32,
    },
    /// .amaf -> the original .safetensors, byte for byte.
    Decompress { input: PathBuf, output: PathBuf },
    /// Check that an .amaf decodes to exactly the original .safetensors.
    Verify { original: PathBuf, amaf: PathBuf },
}

fn main() -> Result<()> {
    match Cli::parse().cmd {
        Cmd::Analyze { path, per_tensor } => analyze(&path, per_tensor),
        Cmd::Compress { input, output, block_size } => {
            for (src, dst) in pairs(&input, &output, "amaf")? {
                compress(&src, &dst, block_size)?;
            }
            Ok(())
        }
        Cmd::Decompress { input, output } => {
            let t = Instant::now();
            let n = AmafFile::open(&input)?.decompress_to(&output)?;
            println!("{} -> {}: {} in {:.2}s", input.display(), output.display(), gb(n), t.elapsed().as_secs_f64());
            Ok(())
        }
        Cmd::Verify { original, amaf } => {
            let src = SafeTensorsFile::open(&original)?;
            let a = AmafFile::open(&amaf)?;
            let t = Instant::now();
            let n = a.verify_against(&src)?;
            let s = t.elapsed().as_secs_f64();
            println!(
                "OK: {n} tensors bit-identical, decoded {} in {s:.2}s ({:.2} GB/s)",
                gb(src.data_len()),
                src.data_len() as f64 / s / 1e9
            );
            Ok(())
        }
    }
}

/// Input files and their output paths: file -> file, dir -> dir/<stem>.<ext>.
fn pairs(input: &Path, output: &Path, ext: &str) -> Result<Vec<(PathBuf, PathBuf)>> {
    if input.is_file() {
        return Ok(vec![(input.to_path_buf(), output.to_path_buf())]);
    }
    std::fs::create_dir_all(output).with_context(|| format!("create {}", output.display()))?;
    find_files(input)?
        .into_iter()
        .map(|f| {
            let stem = f.file_stem().context("bad file name")?.to_owned();
            Ok((f, output.join(stem).with_extension(ext)))
        })
        .collect()
}

fn compress(src: &Path, dst: &Path, block_size: u32) -> Result<()> {
    ensure!(block_size > 0, "--block-size must be > 0");
    let t = Instant::now();
    let f = SafeTensorsFile::open(src)?;
    let r = container::compress(&f, dst, block_size)?;
    let s = t.elapsed().as_secs_f64();
    println!(
        "{} -> {}\n  file  {} -> {} ({:.2}%)\n  BF16  {} -> {} ({:.2}%, {:.3} bits/weight)\n  {s:.2}s, {:.2} GB/s",
        src.display(),
        dst.display(),
        gb(r.src_bytes),
        gb(r.out_bytes),
        pct(r.out_bytes, r.src_bytes),
        gb(r.bf16_src_bytes),
        gb(r.bf16_out_bytes),
        pct(r.bf16_out_bytes, r.bf16_src_bytes),
        r.bf16_out_bytes as f64 * 16.0 / r.bf16_src_bytes.max(1) as f64,
        r.src_bytes as f64 / s / 1e9,
    );
    Ok(())
}

fn analyze(path: &Path, per_tensor: bool) -> Result<()> {
    let mut global = vec![0u64; 1 << 16];
    let mut sum = Bf16Stats::default();
    let (mut other_bytes, mut other_n) = (0u64, 0usize);
    let mut dtypes = std::collections::BTreeMap::<String, u64>::new();

    if per_tensor {
        println!(
            "{:<60} {:>12} {:>6} {:>6} {:>6} {:>6} {:>6} {:>5}",
            "tensor", "n", "H16", "Hexp", "Hhi", "huff", "Hlo", "#exp"
        );
    }
    for file in find_files(path)? {
        let f = SafeTensorsFile::open(&file)?;
        for t in &f.tensors {
            *dtypes.entry(t.dtype.clone()).or_default() += t.end - t.start;
            if t.dtype != "BF16" {
                other_bytes += t.end - t.start;
                other_n += 1;
                continue;
            }
            let h = hist16(f.data(t));
            let s = Bf16Stats::from_hist(&h);
            global.iter_mut().zip(&h).for_each(|(g, x)| *g += x);
            accumulate(&mut sum, &s);
            if per_tensor {
                println!(
                    "{:<60} {:>12} {:>6.3} {:>6.3} {:>6.3} {:>6.3} {:>6.3} {:>5}",
                    trunc(&t.name, 60),
                    s.n,
                    s.h_full,
                    s.h_exp,
                    s.h_hi,
                    s.huff_hi,
                    s.h_lo,
                    s.n_exp
                );
            }
        }
    }
    ensure!(sum.n > 0, "no BF16 tensors found");
    let n = sum.n as f64;
    let avg = |x: f64| x / n;
    let g = Bf16Stats::from_hist(&global);

    println!("\ndtypes: {}", dtypes.iter().map(|(k, v)| format!("{k} {}", gb(*v))).collect::<Vec<_>>().join(", "));
    println!("BF16: {} weights ({}); other: {other_n} tensors ({})\n", sum.n, gb(sum.n * 2), gb(other_bytes));
    println!("bits per weight (weighted mean of per-tensor values; 'global' = one model-wide histogram)");
    println!("{:<44} {:>9} {:>9}", "", "per-tensor", "global");
    let rows = [
        ("H(sign)", sum.h_sign, g.h_sign),
        ("H(exponent, 8 bits)", sum.h_exp, g.h_exp),
        ("H(mantissa, 7 bits)", sum.h_mant, g.h_mant),
        ("H(sign+exponent, 9 bits)", sum.h_sign_exp, g.h_sign_exp),
        ("H(high byte)  [coded by v1]", sum.h_hi, g.h_hi),
        ("H(low byte)   [raw in v1]", sum.h_lo, g.h_lo),
        ("H(full 16-bit value)  [order-0 bound]", sum.h_full, g.h_full),
        ("v1 Huffman on high byte (len<=12)", sum.huff_hi, g.huff_hi),
    ];
    for (name, a, b) in rows {
        println!("{name:<44} {:>9.4} {:>9.4}", avg(a), b);
    }
    let v1 = avg(sum.huff_hi) + 8.0;
    let bound = avg(sum.h_full);
    println!("\npredicted BF16 size, codec v1 : {v1:.3} bits/weight = {:.2}% of BF16", v1 / 16.0 * 100.0);
    println!("order-0 bound (per tensor)    : {bound:.3} bits/weight = {:.2}% of BF16", bound / 16.0 * 100.0);
    Ok(())
}

fn accumulate(sum: &mut Bf16Stats, s: &Bf16Stats) {
    let w = s.n as f64;
    sum.n += s.n;
    sum.h_full += s.h_full * w;
    sum.h_sign += s.h_sign * w;
    sum.h_exp += s.h_exp * w;
    sum.h_mant += s.h_mant * w;
    sum.h_sign_exp += s.h_sign_exp * w;
    sum.h_hi += s.h_hi * w;
    sum.h_lo += s.h_lo * w;
    sum.huff_hi += s.huff_hi * w;
}

fn trunc(s: &str, n: usize) -> String {
    if s.len() <= n { s.to_owned() } else { format!("…{}", &s[s.len() - (n - 1)..]) }
}

fn gb(b: u64) -> String {
    format!("{:.3} GB", b as f64 / 1e9)
}

fn pct(a: u64, b: u64) -> f64 {
    a as f64 / b.max(1) as f64 * 100.0
}
