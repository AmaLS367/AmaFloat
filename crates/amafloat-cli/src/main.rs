use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use amafloat_core::codec::DEFAULT_BLOCK_SIZE;
use amafloat_core::container::{self, AmafFile, BaseTensors};
use amafloat_core::safetensors::{SafeTensorsFile, find_files};
use amafloat_core::stats::{Bf16Stats, VarBitStats, hist16};
use amafloat_core::varbit::dtype_bit_width;
use anyhow::{Context, Result, ensure};
use clap::{Parser, Subcommand};

mod bench;
mod catalog;
mod hub;
mod info;
mod launch;
mod mods;
mod progress;
mod scan;

#[derive(Parser)]
#[command(
    name = "amafloat",
    version,
    about = "Run and compress LLMs losslessly",
    after_help = "Examples:\n  amafloat run owner/model\n  amafloat models\n  amafloat compress models/qwen3-0.6b out/qwen3-0.6b   # every .safetensors in a directory\n  amafloat info out/qwen3-0.6b/model.amaf\n  amafloat check out/qwen3-0.6b                        # integrity, no original needed\n  amafloat decompress out/qwen3-0.6b restored/         # byte-identical .safetensors\n  amafloat mod merge out/qwen3-0.6b out/styled -m my-lora@0.8"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Download if needed and chat in the terminal.
    Run(launch::Options),
    /// Start the local OpenAI / Ollama / Anthropic API server.
    Serve(launch::Options),
    /// Measure compressed GPU generation speed.
    Benchmark(launch::Options),
    /// Show optional model shortcuts. Any compatible Hub repository ID also works.
    Models,
    /// List installed models.
    List,
    /// Download and cache a model without starting it.
    Pull { model: String },
    /// Check installation and detect the GPU.
    Doctor,
    /// Entropy of tensor weights across all dtypes: what lossless coding can save.
    Analyze {
        /// A .safetensors file or a directory of them.
        path: PathBuf,
        /// Print one row per tensor.
        #[arg(long)]
        per_tensor: bool,
    },
    /// Find patterns in model weights and count the VRAM bytes they would save.
    Scan {
        /// .gguf, .amaf or .safetensors files, or directories of shards (one model each).
        #[arg(required = true)]
        paths: Vec<PathBuf>,
        /// Write the report as JSON.
        #[arg(long)]
        json: Option<PathBuf>,
        /// Check lossless codecs only, skipping the slower search for potential savings.
        #[arg(long)]
        codecs_only: bool,
        /// Search formulas and decode every finding on the GPU: check it, time it, measure VRAM (build with `--features cuda`).
        #[arg(long)]
        gpu: bool,
    },
    /// .safetensors -> .amaf (a directory maps to a directory).
    Compress {
        /// A .safetensors file or a directory of them.
        input: PathBuf,
        /// The .amaf file, or a directory when the input is one.
        output: PathBuf,
        /// Values per independently decodable block.
        #[arg(long, default_value_t = DEFAULT_BLOCK_SIZE)]
        block_size: u32,
        /// Base model (.safetensors or .amaf): store only the difference from it.
        #[arg(long)]
        base: Option<PathBuf>,
        /// Overwrite existing outputs.
        #[arg(short, long)]
        force: bool,
    },
    /// .amaf -> the original .safetensors, byte for byte (a directory maps to a directory).
    Decompress {
        input: PathBuf,
        output: PathBuf,
        /// The base model a delta .amaf was compressed against.
        #[arg(long)]
        base: Option<PathBuf>,
        /// Overwrite existing outputs.
        #[arg(short, long)]
        force: bool,
    },
    /// Check that an .amaf decodes to exactly the original .safetensors.
    Verify {
        original: PathBuf,
        amaf: PathBuf,
        /// The base model a delta .amaf was compressed against.
        #[arg(long)]
        base: Option<PathBuf>,
    },
    /// Decode every tensor and check its checksum: integrity without the original file.
    Check {
        /// An .amaf file or a directory of them.
        path: PathBuf,
    },
    /// Format version, sizes and compression ratio of an .amaf (or .safetensors) file.
    Info {
        /// A file or a directory of .amaf / .safetensors files.
        path: PathBuf,
        /// One row per tensor.
        #[arg(long)]
        tensors: bool,
    },
    /// Apply LoRA, DoRA, IA3, Heretic, delta and replacement weights to a compressed model: merge or overlay.
    #[command(subcommand)]
    Mod(mods::Cmd),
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
        Cmd::Run(o) => launch::start(o, launch::Mode::Chat),
        Cmd::Serve(o) => launch::start(o, launch::Mode::Serve),
        Cmd::Benchmark(o) => launch::start(o, launch::Mode::Benchmark),
        Cmd::Models => hub::list(false),
        Cmd::List => hub::list(true),
        Cmd::Doctor => launch::doctor(),
        Cmd::Pull { model } => {
            println!("{}", hub::lookup(&model)?.pull(&catalog::root()?, launch::validate)?.display());
            Ok(())
        }
        Cmd::Analyze { path, per_tensor } => analyze(&path, per_tensor),
        Cmd::Scan { paths, json, gpu, codecs_only } => scan::run(&paths, json.as_deref(), gpu, codecs_only),
        Cmd::Compress { input, output, block_size, base, force } => {
            ensure!(block_size > 0, "--block-size must be > 0");
            let base = open_base(base.as_deref(), &input)?;
            let jobs = pairs(&input, &output, "safetensors", "amaf", force)?;
            for (src, dst) in jobs {
                compress(&src, &dst, base.as_deref(), block_size)?;
            }
            Ok(())
        }
        Cmd::Decompress { input, output, base, force } => {
            let base = open_base(base.as_deref(), &input)?;
            for (src, dst) in pairs(&input, &output, "amaf", "safetensors", force)? {
                let t = Instant::now();
                let f = AmafFile::open(&src)?;
                let n = write_atomic(&dst, |tmp| match &base {
                    Some(b) => f.decompress_with(b.as_ref(), tmp),
                    None => f.decompress_to(tmp),
                })?;
                println!("{} -> {}: {} in {:.2}s", src.display(), dst.display(), gb(n), t.elapsed().as_secs_f64());
            }
            Ok(())
        }
        Cmd::Mod(c) => mods::run(c),
        Cmd::Check { path } => check(&path),
        Cmd::Info { path, tensors } => info::run(&path, tensors),
        Cmd::Bench { model, iters, threads } => bench::run(&model, iters, threads),
        Cmd::Verify { original, amaf, base } => {
            let base = open_base(base.as_deref(), &amaf)?;
            let src = SafeTensorsFile::open(&original)?;
            let a = AmafFile::open(&amaf)?;
            let t = Instant::now();
            let n = a.verify_against_with(&src, base.as_deref())?;
            let s = t.elapsed().as_secs_f64();
            println!("OK: {n} tensors bit-identical, decoded {} in {s:.2}s ({:.2} GB/s)", gb(src.data_len()), src.data_len() as f64 / s / 1e9);
            Ok(())
        }
    }
}

/// The base model of a delta. It belongs to one file, so `input` must be one.
fn open_base(path: Option<&Path>, input: &Path) -> Result<Option<Box<dyn BaseTensors>>> {
    let Some(path) = path else { return Ok(None) };
    ensure!(!input.is_dir(), "--base works on single files, {} is a directory", input.display());
    Ok(Some(if path.extension().is_some_and(|e| e == "amaf") { Box::new(AmafFile::open(path)?) } else { Box::new(SafeTensorsFile::open(path)?) }))
}

/// Input files and their output paths: file -> file, dir -> dir/<stem>.<to>.
/// Refuses to overwrite anything (or to write over an input) unless `force`.
fn pairs(input: &Path, output: &Path, from: &str, to: &str, force: bool) -> Result<Vec<(PathBuf, PathBuf)>> {
    ensure!(input.exists(), "{} does not exist", input.display());
    let jobs: Vec<(PathBuf, PathBuf)> = if input.is_file() {
        let out = if output.is_dir() { output.join(out_name(input, to)?) } else { output.to_path_buf() };
        vec![(input.to_path_buf(), out)]
    } else {
        ensure!(!output.is_file(), "input {} is a directory, output {} is a file", input.display(), output.display());
        let files = find_ext(input, from)?;
        std::fs::create_dir_all(output).with_context(|| format!("create {}", output.display()))?;
        files.into_iter().map(|f| Ok((output.join(out_name(&f, to)?), f)).map(|(o, i)| (i, o))).collect::<Result<_>>()?
    };
    for (src, dst) in &jobs {
        if dst.exists() {
            ensure!(!same_file(src, dst), "output {} is the input file", dst.display());
            ensure!(force, "{} exists (use --force to overwrite)", dst.display());
        }
    }
    Ok(jobs)
}

/// `dir/model-00001-of-00002.safetensors` -> `model-00001-of-00002.<ext>`. Appends to the
/// stem: shard names have dots, `with_extension` would map them all to one file.
fn out_name(f: &Path, ext: &str) -> Result<std::ffi::OsString> {
    let mut name = f.file_stem().context("bad file name")?.to_owned();
    name.push(format!(".{ext}"));
    Ok(name)
}

/// Every `*.<ext>` in `dir`, sorted.
fn find_ext(dir: &Path, ext: &str) -> Result<Vec<PathBuf>> {
    let mut v: Vec<_> = std::fs::read_dir(dir)
        .with_context(|| format!("read dir {}", dir.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_file() && p.extension().is_some_and(|e| e == ext))
        .collect();
    v.sort();
    ensure!(!v.is_empty(), "no .{ext} files in {}", dir.display());
    Ok(v)
}

fn same_file(a: &Path, b: &Path) -> bool {
    match (a.canonicalize(), b.canonicalize()) {
        (Ok(x), Ok(y)) => x == y,
        _ => false,
    }
}

/// Write through `<dst>.part` and rename: an interrupted run never leaves a
/// truncated file under the final name.
fn write_atomic<T>(dst: &Path, f: impl FnOnce(&Path) -> Result<T>) -> Result<T> {
    let mut tmp = dst.as_os_str().to_owned();
    tmp.push(".part");
    let tmp = PathBuf::from(tmp);
    match f(&tmp) {
        Ok(v) => {
            std::fs::rename(&tmp, dst).with_context(|| format!("rename to {}", dst.display()))?;
            Ok(v)
        }
        Err(e) => {
            let _ = std::fs::remove_file(&tmp);
            Err(e)
        }
    }
}

fn check(path: &Path) -> Result<()> {
    let files = if path.is_dir() { find_ext(path, "amaf")? } else { vec![path.to_path_buf()] };
    let mut bad = 0;
    for p in &files {
        let t = Instant::now();
        // `open` errors name the file already.
        let res = AmafFile::open(p).and_then(|f| {
            let r = f.check().with_context(|| p.display().to_string())?;
            Ok((f.version(), r))
        });
        match res {
            Ok((ver, r)) => {
                let s = t.elapsed().as_secs_f64();
                let crc = if r.checksummed + r.need_base == r.tensors {
                    "all checksums match".to_string()
                } else {
                    format!("decodes, {} of {} tensors have checksums (format v{ver})", r.checksummed, r.tensors)
                };
                println!("OK   {}: {} tensors, {}, {crc} ({s:.2}s)", p.display(), r.tensors, gb(r.bytes));
                if r.need_base > 0 {
                    println!("     {} tensors need the base model and were not checked (use verify --base)", r.need_base);
                }
            }
            Err(e) => {
                bad += 1;
                println!("FAIL {e:#}");
            }
        }
    }
    ensure!(bad == 0, "{bad} of {} files failed", files.len());
    Ok(())
}

fn compress(src: &Path, dst: &Path, base: Option<&dyn BaseTensors>, block_size: u32) -> Result<()> {
    let t = Instant::now();
    let f = SafeTensorsFile::open(src)?;
    let r = write_atomic(dst, |tmp| match base {
        Some(b) => container::compress_delta(&f, b, tmp, block_size),
        None => container::compress(&f, tmp, block_size),
    })?;
    let s = t.elapsed().as_secs_f64();
    println!("{} -> {}\n  file     {} -> {} ({:.2}%)", src.display(), dst.display(), gb(r.src_bytes), gb(r.out_bytes), pct(r.out_bytes, r.src_bytes),);
    for (dtype, &(src_b, out_b)) in &r.by_dtype {
        if let Some(bw) = dtype_bit_width(dtype) {
            let bpw = out_b as f64 * bw as f64 / src_b.max(1) as f64;
            println!("  {dtype:<8} {} -> {} ({:.2}%, {bpw:.3} bits/weight)", gb(src_b), gb(out_b), pct(out_b, src_b),);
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
        println!("{:<52} {:<7} {:>12} {:>7} {:>7} {:>7}", "tensor", "dtype", "n", "Hplane", "coded", "ratio");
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
                    println!("{:<52} {:<7} {:>12} {:>7.3} {:>7.3} {:>6.2}%", trunc(&t.name, 52), t.dtype, vs.n, vs.h_planes, vs.coded_bits, vs.ratio() * 100.0,);
                }
            }
        }
    }
    ensure!(total_tensors > 0, "no tensors found");

    println!("\ndtypes: {}", dtypes.iter().map(|(k, v)| format!("{k} {}", gb(*v))).collect::<Vec<_>>().join(", "));

    if !by_dtype.is_empty() {
        println!("\nvariable-length coding summary (per-tensor, MSB-first planes):");
        println!("{:<10} {:>6} {:>12} {:>11} {:>9} {:>9} {:>8}", "dtype", "bits", "tensors", "size", "Hplane", "coded", "ratio");
        let (mut tot_src_bits, mut tot_coded_bits) = (0.0f64, 0.0f64);
        for (dtype, acc) in &by_dtype {
            let n = acc.n.max(1) as f64;
            let hp = acc.h_planes_sum / n;
            let cb = acc.coded_bits_sum / n;
            let ratio = cb / acc.bit_width.max(1) as f64 * 100.0;
            tot_src_bits += acc.n as f64 * acc.bit_width as f64;
            tot_coded_bits += acc.coded_bits_sum;
            println!("{dtype:<10} {:>6} {:>12} {:>11} {:>9.3} {:>9.3} {:>7.2}%", acc.bit_width, acc.tensors, gb(acc.bytes), hp, cb, ratio,);
        }
        if tot_src_bits > 0.0 {
            println!("\npredicted total across supported dtypes: {:.2}%", tot_coded_bits / tot_src_bits * 100.0);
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

pub(crate) fn trunc(s: &str, n: usize) -> String {
    let c = s.chars().count();
    if c <= n { s.to_owned() } else { format!("…{}", s.chars().skip(c - (n - 1)).collect::<String>()) }
}

pub(crate) fn gb(b: u64) -> String {
    format!("{:.3} GB", b as f64 / 1e9)
}

pub(crate) fn pct(a: u64, b: u64) -> f64 {
    a as f64 / b.max(1) as f64 * 100.0
}
