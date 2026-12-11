//! Compare a Qwen4 engine's logits at every position with a reference file written by
//! `transformers` (`ref.safetensors`: `ids` I64 `[T]`, `logits` F32 `[T, vocab]`).

use std::path::PathBuf;

use amafloat_core::safetensors::SafeTensorsFile;
use amafloat_engine::{Arch, loader, qwen4};
use anyhow::{Context, Result, bail};
use clap::Parser;

#[derive(Parser)]
struct Args {
    /// Model directory.
    #[arg(long)]
    model: PathBuf,
    /// Reference file (default: MODEL/ref.safetensors).
    #[arg(long)]
    reference: Option<PathBuf>,
    /// Positions to check (default all).
    #[arg(long)]
    tokens: Option<usize>,
    /// Run the CUDA megakernel instead of the CPU reference.
    #[arg(long)]
    fast: bool,
    /// With --fast: Huffman-coded weights.
    #[arg(long)]
    hz: bool,
    /// With --fast: expert VRAM budget in MiB (the rest in mapped host memory).
    #[arg(long)]
    expert_vram: Option<usize>,
    /// With --fast: expert VRAM budget as a cache of the most used experts.
    #[arg(long)]
    expert_cache: bool,
    /// With --fast: KV cache in mapped host memory.
    #[arg(long)]
    kv_host: bool,
    /// With --fast: feed the first N tokens as one prompt (batched prefill), check from there.
    #[arg(long, default_value_t = 0)]
    prefill: usize,
}

fn main() -> Result<()> {
    let a = Args::parse();
    let Arch::Qwen4(cfg) = Arch::from_dir(&a.model)? else { bail!("not a qwen4 model") };
    let rf = SafeTensorsFile::open(&a.reference.clone().unwrap_or(a.model.join("ref.safetensors")))?;
    let get = |n: &str| rf.tensors.iter().find(|t| t.name == n).with_context(|| format!("no {n} in reference"));
    let ids: Vec<u32> = rf.data(get("ids")?).chunks_exact(8).map(|b| i64::from_le_bytes(b.try_into().unwrap()) as u32).collect();
    let lt = get("logits")?;
    let vocab = lt.shape[1] as usize;
    let refl: Vec<f32> = rf.data(lt).chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
    let weights =
        amafloat_core::safetensors::find_files(&a.model)?.into_iter().filter(|p| !p.file_name().is_some_and(|n| n == "ref.safetensors")).collect::<Vec<_>>();
    let n = a.tokens.unwrap_or(ids.len()).min(ids.len());
    let raw = loader::load_raw(&weights, "model.language_model.")?;
    let pre = a.prefill.min(n);
    let mut run: Box<dyn FnMut(&[u32]) -> Result<Vec<f32>>> = if a.fast {
        #[cfg(feature = "cuda")]
        {
            use amafloat_engine::fast_q4::{ExpertMem, Q4Fast};
            let em = a.expert_vram.map_or(ExpertMem::Auto { reserve: 512 << 20 }, |m| ExpertMem::Vram(m << 20));
            let mut f = Q4Fast::new(&cfg, a.hz, n.max(16), raw, em, a.expert_cache, a.kv_host, false)?;
            let (d, h) = f.mem_bytes();
            println!(
                "fast: {:.1} MiB VRAM, {:.1} MiB host; experts {:.1} MiB VRAM, {:.1} MiB host",
                d as f64 / 1048576.0,
                h as f64 / 1048576.0,
                f.experts_dev as f64 / 1048576.0,
                f.experts_host as f64 / 1048576.0
            );
            Box::new(move |t| {
                f.feed(t)?;
                f.logits()
            })
        }
        #[cfg(not(feature = "cuda"))]
        bail!("built without CUDA")
    } else {
        let m = qwen4::Model::new(cfg, raw)?;
        let mut c = m.new_cache();
        Box::new(move |t| {
            let mut l = Vec::new();
            for &x in t {
                l = m.step(x, &mut c)?;
            }
            Ok(l)
        })
    };
    let (mut worst, mut same, mut sum_mean) = (0.0f32, 0, 0.0f64);
    let t0 = std::time::Instant::now();
    for i in pre.max(1) - 1..n {
        let l = if pre > 0 && i + 1 == pre { run(&ids[..pre])? } else { run(&ids[i..i + 1])? };
        let r = &refl[i * vocab..(i + 1) * vocab];
        let max = l.iter().zip(r).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let mean = l.iter().zip(r).map(|(a, b)| (a - b).abs() as f64).sum::<f64>() / vocab as f64;
        let am = |v: &[f32]| v.iter().enumerate().fold(0, |b, (i, &x)| if x > v[b] { i } else { b });
        let ok = am(&l) == am(r);
        same += ok as usize;
        worst = worst.max(max);
        sum_mean += mean;
        if !ok || i < 4 || i % 50 == 0 {
            println!("pos {i:4}: max |diff| {max:.4}, mean {mean:.5}, argmax {}", if ok { "same" } else { "DIFFERENT" });
        }
    }
    let n = n - (pre.max(1) - 1);
    println!(
        "{n} positions in {:.1}s: argmax same {same}/{n}, worst max |diff| {worst:.4}, avg mean |diff| {:.5}",
        t0.elapsed().as_secs_f64(),
        sum_mean / n as f64
    );
    Ok(())
}
