use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use amafloat_core::codec::DEFAULT_BLOCK_SIZE;
use amafloat_core::container::{self, AmafFile};
use amafloat_core::safetensors::{SafeTensorsFile, find_files};
use amafloat_core::stats::{Bf16Stats, VarBitStats, hist16};
use amafloat_core::varbit::dtype_bit_width;
use anyhow::{Context, Result, ensure};
use clap::{Parser, Subcommand};

mod bench;

#[derive(Parser)]
#[command(name = "amafloat", version, about = "Lossless compression of LLM weights")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Entropy of tensor weights across all dtypes: what lossless coding can save.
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
    /// CPU GEMV over every linear weight: plain BF16 vs AmaFloat (lossless check included).
    Bench {
        /// A .safetensors file or a model directory.
        model: PathBuf,
        /// Timed passes of each variant (median is reported).
        #[arg(long, default_value_t = 10)]
        iters: usize,
        /// Worker threads (default: all logical CPUs).
        #[arg(long)]
        threads: Option<usize>,
    },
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
        Cmd::Bench { model, iters, threads } => bench::run(&model, iters, threads),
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
            // Append, not replace: shards such as model.safetensors-00001-of-00004.safetensors
            // have a dot in the stem, with_extension would map them all to model.amaf.
            let mut name = stem;
            name.push(format!(".{ext}"));
            Ok((f, output.join(name)))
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
        "{} -> {}\n  file     {} -> {} ({:.2}%)",
        src.display(),
        dst.display(),
        gb(r.src_bytes),
        gb(r.out_bytes),
        pct(r.out_bytes, r.src_bytes),
    );
    for (dtype, &(src_b, out_b)) in &r.by_dtype {
        if let Some(bw) = dtype_bit_width(dtype) {
            let bpw = out_b as f64 * bw as f64 / src_b.max(1) as f64;
            println!(
                "  {dtype:<8} {} -> {} ({:.2}%, {bpw:.3} bits/weight)",
                gb(src_b),
                gb(out_b),
                pct(out_b, src_b),
            );
        } else {
            println!("  {dtype:<8} {} -> {} ({:.2}%)", gb(src_b), gb(out_b), pct(out_b, src_b));
        }
    }
    println!("  {s:.2}s, {:.2} GB/s", r.src_bytes as f64 / s / 1e9);
    Ok(())
}

#[derive(Default)]
struct DtypeAccum {
    tensors: usize,
    n: u64,
    bytes: u64,
    bit_width: u8,
    h_planes_sum: f64,
    coded_bits_sum: f64,
}

fn analyze(path: &Path, per_tensor: bool) -> Result<()> {
    let mut global_bf16 = vec![0u64; 1 << 16];
    let mut bf16_sum = Bf16Stats::default();
    let mut by_dtype = BTreeMap::<String, DtypeAccum>::new();
    let mut dtypes = BTreeMap::<String, u64>::new();
    let mut total_tensors = 0usize;

    if per_tensor {
        println!(
            "{:<52} {:<7} {:>12} {:>7} {:>7} {:>7}",
            "tensor", "dtype", "n", "Hplane", "coded", "ratio"
        );
    }
    for file in find_files(path)? {
        let f = SafeTensorsFile::open(&file)?;
        for t in &f.tensors {
            total_tensors += 1;
            let t_bytes = t.end - t.start;
            *dtypes.entry(t.dtype.clone()).or_default() += t_bytes;
            let data = f.data(t);
            if t.dtype == "BF16" && !data.is_empty() {
                let h = hist16(data);
                let s = Bf16Stats::from_hist(&h);
                global_bf16.iter_mut().zip(&h).for_each(|(g, x)| *g += x);
                accumulate(&mut bf16_sum, &s);
            }
            if let Some(bw) = dtype_bit_width(&t.dtype) {
                let vs = VarBitStats::analyze_bytes(data, bw)?;
                let acc = by_dtype.entry(t.dtype.clone()).or_default();
                acc.tensors += 1;
                acc.n += vs.n;
                acc.bytes += t_bytes;
                acc.bit_width = bw;
                acc.h_planes_sum += vs.h_planes * vs.n as f64;
                acc.coded_bits_sum += vs.coded_bits * vs.n as f64;
                if per_tensor {
                    println!(
                        "{:<52} {:<7} {:>12} {:>7.3} {:>7.3} {:>6.2}%",
                        trunc(&t.name, 52),
                        t.dtype,
                        vs.n,
                        vs.h_planes,
                        vs.coded_bits,
                        vs.ratio() * 100.0,
                    );
                }
            }
        }
    }
    ensure!(total_tensors > 0, "no tensors found");

    println!(
        "\ndtypes: {}",
        dtypes.iter().map(|(k, v)| format!("{k} {}", gb(*v))).collect::<Vec<_>>().join(", ")
    );

    if !by_dtype.is_empty() {
        println!("\nvariable-length coding summary (per-tensor, MSB-first planes):");
        println!(
            "{:<10} {:>6} {:>12} {:>11} {:>9} {:>9} {:>8}",
            "dtype", "bits", "tensors", "size", "Hplane", "coded", "ratio"
        );
        let (mut tot_src_bits, mut tot_coded_bits) = (0.0f64, 0.0f64);
        for (dtype, acc) in &by_dtype {
            let n = acc.n.max(1) as f64;
            let hp = acc.h_planes_sum / n;
            let cb = acc.coded_bits_sum / n;
            let ratio = cb / acc.bit_width.max(1) as f64 * 100.0;
            tot_src_bits += acc.n as f64 * acc.bit_width as f64;
            tot_coded_bits += acc.coded_bits_sum;
            println!(
                "{dtype:<10} {:>6} {:>12} {:>11} {:>9.3} {:>9.3} {:>7.2}%",
                acc.bit_width,
                acc.tensors,
                gb(acc.bytes),
                hp,
                cb,
                ratio,
            );
        }
        if tot_src_bits > 0.0 {
            println!(
                "\npredicted total across supported dtypes: {:.2}%",
                tot_coded_bits / tot_src_bits * 100.0
            );
        }
    }

    if bf16_sum.n > 0 {
        let n = bf16_sum.n as f64;
        let avg = |x: f64| x / n;
        let g = Bf16Stats::from_hist(&global_bf16);

        println!("\nBF16 detailed breakdown ({} weights, {}):", bf16_sum.n, gb(bf16_sum.n * 2));
        println!("{:<44} {:>9} {:>9}", "", "per-tensor", "global");
        let rows = [
            ("H(sign)", bf16_sum.h_sign, g.h_sign),
            ("H(exponent, 8 bits)", bf16_sum.h_exp, g.h_exp),
            ("H(mantissa, 7 bits)", bf16_sum.h_mant, g.h_mant),
            ("H(sign+exponent, 9 bits)", bf16_sum.h_sign_exp, g.h_sign_exp),
            ("H(high byte)  [coded by v1]", bf16_sum.h_hi, g.h_hi),
            ("H(low byte)   [raw in v1]", bf16_sum.h_lo, g.h_lo),
            ("H(full 16-bit value)  [order-0 bound]", bf16_sum.h_full, g.h_full),
            ("v1 Huffman on high byte (len<=12)", bf16_sum.huff_hi, g.huff_hi),
        ];
        for (name, a, b) in rows {
            println!("{name:<44} {:>9.4} {:>9.4}", avg(a), b);
        }
        let v1 = avg(bf16_sum.huff_hi) + 8.0;
        let bound = avg(bf16_sum.h_full);
        println!("\npredicted BF16 size, codec v1 : {v1:.3} bits/weight = {:.2}% of BF16", v1 / 16.0 * 100.0);
        println!("order-0 bound (per tensor)    : {bound:.3} bits/weight = {:.2}% of BF16", bound / 16.0 * 100.0);
    }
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
