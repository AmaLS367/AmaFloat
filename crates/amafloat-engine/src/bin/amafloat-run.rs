//! Run Qwen3.5 or a Llama-like model (Llama, Mistral, Qwen2/2.5, Qwen3) from
//! `.safetensors` or `.amaf`: generation speed, VRAM, perplexity.

use std::path::{Path, PathBuf};
use std::time::Instant;

use amafloat_engine::fast_q4::{ExpertMem, Q4Fast};
use amafloat_engine::{Arch, fast::FastModel, llama, loader, qwen4, qwen35};
use anyhow::{Context, Result, ensure};
use candle_core::{D, Device, Tensor};
use clap::{Parser, ValueEnum};
use tokenizers::Tokenizer;

#[derive(Clone, Copy, ValueEnum, PartialEq)]
enum Engine {
    /// Hand-written CUDA decode runtime (CUDA graph).
    Fast,
    /// candle reference implementation.
    Candle,
}

#[derive(Parser)]
#[command(about = "Qwen3.5 / Llama-like inference")]
struct Args {
    /// Model directory (config.json, tokenizer.json, *.safetensors).
    #[arg(long)]
    model: PathBuf,
    /// Weight files to use instead of the directory's *.safetensors: .amaf or .safetensors
    /// files, or a directory of .amaf shards.
    #[arg(long, num_args = 1..)]
    weights: Vec<PathBuf>,
    #[arg(long, value_enum, default_value_t = Engine::Fast)]
    engine: Engine,
    /// Fast engine: use the per-op CUDA graph instead of the persistent megakernel.
    #[arg(long)]
    no_mega: bool,
    /// Keep the weights Huffman-coded in VRAM, decoded inside the megakernel's GEMVs.
    #[arg(long)]
    hz: bool,
    /// KV cache length of Llama-like models (fast engine; default 4096).
    #[arg(long)]
    ctx: Option<usize>,
    #[arg(long, default_value = "The capital of France is")]
    prompt: String,
    /// Wrap the prompt in the chat template (ChatML or Llama 3; Qwen3 thinking disabled).
    #[arg(long)]
    chat: bool,
    #[arg(long, default_value_t = 128)]
    max_tokens: usize,
    /// Keep generating past end-of-sequence tokens (fixed-length benchmarks).
    #[arg(long)]
    ignore_eos: bool,
    /// Compute perplexity of this text file instead of generating.
    #[arg(long)]
    ppl: Option<PathBuf>,
    #[arg(long, default_value_t = 512)]
    ppl_tokens: usize,
    /// Write the logits of the prompt's last position to this file (f32 LE).
    #[arg(long)]
    dump_logits: Option<PathBuf>,
    /// Compare the prompt's last-position logits with a file written by --dump-logits.
    #[arg(long)]
    ref_logits: Option<PathBuf>,
    /// candle engine only.
    #[arg(long)]
    cpu: bool,
    /// Qwen4 fast engine: VRAM for the routed experts in MiB (default: all free VRAM but
    /// --reserve); the rest stay in host RAM, read over PCIe.
    #[arg(long)]
    expert_vram: Option<usize>,
    /// Qwen4 fast engine: VRAM to leave free when placing the experts, MiB.
    #[arg(long, default_value_t = 1024)]
    reserve: usize,
    /// Qwen4 fast engine: KV cache in host RAM (long contexts).
    #[arg(long)]
    kv_host: bool,
    /// Fast engine: time every kernel of a decode step (after the prompt) and exit.
    #[arg(long)]
    profile: bool,
}

fn vram_mib() -> String {
    let me = std::process::id().to_string();
    let used = std::process::Command::new("nvidia-smi")
        .args(["--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"])
        .output()
        .ok()
        .and_then(|o| {
            String::from_utf8_lossy(&o.stdout)
                .lines()
                .filter_map(|l| l.split_once(','))
                .find(|(p, _)| p.trim() == me)
                .map(|(_, m)| format!("{} MiB", m.trim()))
        })
        .unwrap_or_else(|| "?".into());
    let free = std::process::Command::new("nvidia-smi")
        .args(["--query-gpu=memory.free,memory.total", "--format=csv,noheader,nounits"])
        .output()
        .ok()
        .and_then(|o| {
            String::from_utf8_lossy(&o.stdout)
                .lines()
                .next()
                .and_then(|l| l.split_once(','))
                .map(|(f, t)| format!("free {} / {} MiB", f.trim(), t.trim()))
        })
        .unwrap_or_else(|| "free ?".into());
    format!("{used} ({free})")
}

/// One interface over both engines.
enum Runner {
    Fast(Box<FastModel>),
    Q4(Box<Q4Fast>),
    Candle { model: CandleModel, dev: Device, last: Option<Tensor> },
}

enum CandleModel {
    Qwen35(qwen35::Model, qwen35::Cache),
    Llama(llama::Model, llama::Cache),
    /// CPU reference (not candle): one token at a time.
    Qwen4(Box<qwen4::Model>, qwen4::Cache),
}

impl Runner {
    fn reset(&mut self) -> Result<()> {
        match self {
            Runner::Fast(m) => m.reset(),
            Runner::Q4(m) => m.reset(),
            Runner::Candle { model, .. } => {
                match model {
                    CandleModel::Qwen35(m, c) => *c = m.new_cache(),
                    CandleModel::Llama(m, c) => *c = m.new_cache(),
                    CandleModel::Qwen4(m, c) => *c = m.new_cache(),
                }
                Ok(())
            }
        }
    }

    /// Feed tokens; return the greedy next token.
    fn feed(&mut self, ids: &[u32]) -> Result<u32> {
        match self {
            Runner::Fast(m) => {
                let mut next = 0;
                for &t in ids {
                    next = m.step(Some(t))?;
                }
                Ok(next)
            }
            Runner::Q4(m) => {
                let mut next = 0;
                for &t in ids {
                    next = m.step(Some(t))?;
                }
                Ok(next)
            }
            Runner::Candle { model, dev, last } => {
                let x = Tensor::new(ids, dev)?.unsqueeze(0)?;
                let l = match model {
                    CandleModel::Qwen35(m, c) => m.forward(&x, c, false)?,
                    CandleModel::Llama(m, c) => m.forward(&x, c)?,
                    CandleModel::Qwen4(m, c) => {
                        let mut l = Vec::new();
                        for &t in ids {
                            l = m.step(t, c)?;
                        }
                        let n = l.len();
                        Tensor::from_vec(l, (1, 1, n), &Device::Cpu)?
                    }
                };
                let next = l.argmax(D::Minus1)?.flatten_all()?.to_vec1::<u32>()?[0];
                *last = Some(l);
                Ok(next)
            }
        }
    }

    /// Continue from the token returned by the previous call.
    fn next(&mut self, prev: u32) -> Result<u32> {
        match self {
            Runner::Fast(m) => m.step(None),
            Runner::Q4(m) => m.step(None),
            _ => self.feed(&[prev]),
        }
    }

    fn logits(&self) -> Result<Vec<f32>> {
        match self {
            Runner::Fast(m) => m.logits(),
            Runner::Q4(m) => m.logits(),
            Runner::Candle { last, .. } => Ok(last.as_ref().unwrap().flatten_all()?.to_vec1::<f32>()?),
        }
    }

    fn sync(&self) -> Result<()> {
        match self {
            Runner::Fast(m) => m.synchronize(),
            Runner::Q4(m) => m.synchronize(),
            Runner::Candle { dev, .. } => Ok(dev.synchronize()?),
        }
    }
}

/// Weight paths, a directory standing for its sorted *.amaf files.
fn expand_weights(paths: &[PathBuf]) -> Result<Vec<PathBuf>> {
    let mut out = Vec::new();
    for p in paths {
        if !p.is_dir() {
            out.push(p.clone());
            continue;
        }
        let mut v: Vec<_> = std::fs::read_dir(p)?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|f| f.extension().is_some_and(|e| e == "amaf"))
            .collect();
        v.sort();
        anyhow::ensure!(!v.is_empty(), "no .amaf files in {}", p.display());
        out.extend(v);
    }
    Ok(out)
}

fn main() -> Result<()> {
    let a = Args::parse();
    let arch = Arch::from_dir(&a.model)?;
    let tok = Tokenizer::from_file(a.model.join("tokenizer.json")).map_err(anyhow::Error::msg)?;
    let weights = if a.weights.is_empty() { amafloat_core::safetensors::find_files(&a.model)? } else { expand_weights(&a.weights)? };
    let prefix = arch.prefix();
    let model_type = match &arch {
        Arch::Qwen35 { .. } => "qwen3_5".to_string(),
        Arch::Llama(c) => c.model_type.clone(),
        Arch::Qwen4(_) => "qwen4_moe".to_string(),
    };

    let t0 = Instant::now();
    let mut r = match a.engine {
        Engine::Fast if matches!(arch, Arch::Qwen4(_)) => {
            let Arch::Qwen4(cfg) = &arch else { unreachable!() };
            let em = a.expert_vram.map_or(ExpertMem::Auto { reserve: a.reserve << 20 }, |m| ExpertMem::Vram(m << 20));
            let m = Q4Fast::new(cfg, a.hz, a.ctx.unwrap_or(4096), loader::load_raw(&weights, prefix)?, em, a.kv_host)?;
            let (d, h) = m.mem_bytes();
            let mib = |b: usize| b as f64 / (1 << 20) as f64;
            println!("qwen4 megakernel: {:.0} MiB VRAM, {:.0} MiB host RAM; experts {:.0} MiB VRAM + {:.0} MiB RAM; context {}",
                     mib(d), mib(h), mib(m.experts_dev), mib(m.experts_host), m.context());
            Runner::Q4(Box::new(m))
        }
        Engine::Fast => {
            let mut m = FastModel::new(&arch, a.hz, a.ctx, &loader::load_raw(&weights, prefix)?)?;
            println!("GEMV weights in VRAM: {:.1} MiB", m.weight_bytes() as f64 / (1 << 20) as f64);
            if !a.no_mega && !m.is_u8() {
                // AMAF_MEGA_PTX: load an alternative megakernel build (A/B benchmarks).
                let alt = std::env::var("AMAF_MEGA_PTX").ok().map(std::fs::read_to_string).transpose()?;
                m.enable_mega(alt.as_deref())?;
                let (g, n) = m.mega_info().unwrap();
                println!("megakernel: {g} blocks, {n} ops, context {}", m.context());
            } else if a.hz && !m.is_u8() {
                anyhow::bail!("--hz on BF16 needs the megakernel");
            } else if matches!(arch, Arch::Llama(_)) {
                anyhow::bail!("Llama-like models run only in the megakernel (BF16 weights)");
            }
            Runner::Fast(Box::new(m))
        }
        Engine::Candle => {
            let dev = if a.cpu || matches!(arch, Arch::Qwen4(_)) { Device::Cpu } else { Device::new_cuda(0)? };
            let model = if let Arch::Qwen4(cfg) = arch {
                let m = qwen4::Model::new(cfg, loader::load_raw(&weights, prefix)?)?;
                let c = m.new_cache();
                CandleModel::Qwen4(Box::new(m), c)
            } else {
            let vb = loader::load(&weights, prefix, &dev)?;
            match arch {
                Arch::Qwen35 { cfg, tied } => {
                    let m = qwen35::Model::new(cfg, tied, vb)?;
                    let c = m.new_cache();
                    CandleModel::Qwen35(m, c)
                }
                Arch::Llama(cfg) => {
                    let m = llama::Model::new(cfg, vb, &dev)?;
                    let c = m.new_cache();
                    CandleModel::Llama(m, c)
                }
                Arch::Qwen4(_) => unreachable!(),
            }
            };
            Runner::Candle { model, dev, last: None }
        }
    };
    r.sync()?;
    println!("weights: {}", weights.iter().map(|p| p.display().to_string()).collect::<Vec<_>>().join(", "));
    println!("load: {:.2}s, VRAM: {}", t0.elapsed().as_secs_f64(), vram_mib());

    if let Some(path) = &a.ppl {
        return perplexity(&mut r, &tok, &std::fs::read_to_string(path)?, a.ppl_tokens, &model_type);
    }

    let text = if !a.chat {
        a.prompt.clone()
    } else if tok.token_to_id("<|im_start|>").is_some() {
        let think = if model_type.starts_with("qwen3") {
            "<think>\n\n</think>\n\n"
        } else if model_type.starts_with("qwen4") {
            "<think></think>"
        } else {
            ""
        };
        format!("<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n{think}", a.prompt)
    } else if tok.token_to_id("<|start_header_id|>").is_some() {
        format!("<|start_header_id|>user<|end_header_id|>\n\n{}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n", a.prompt)
    } else {
        anyhow::bail!("--chat: unknown chat format for this tokenizer");
    };
    let ids = encode(&tok, &text, &model_type)?;
    ensure!(!ids.is_empty(), "empty prompt");
    let eos: Vec<u32> = ["<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|end_of_text|>", "</s>", "<eos>"]
        .iter()
        .filter_map(|s| tok.token_to_id(s))
        .collect();

    // Warm-up (graph capture, cuBLAS init), then reset.
    r.feed(&ids[..1])?;
    r.reset()?;

    let t1 = Instant::now();
    let mut next = r.feed(&ids)?;
    let prefill_s = t1.elapsed().as_secs_f64();
    if a.dump_logits.is_some() || a.ref_logits.is_some() {
        let v = r.logits()?;
        if let Some(p) = &a.dump_logits {
            std::fs::write(p, v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
        }
        if let Some(p) = &a.ref_logits {
            compare_logits(&v, p)?;
        }
    }

    if a.profile {
        let Runner::Fast(m) = &mut r else { anyhow::bail!("--profile needs --engine fast") };
        if m.mega_info().is_some() {
            // Average over 64 steps after 4 warm-up steps.
            let (mut rows, mut total) = (Vec::new(), 0.0);
            for i in 0..68 {
                let (r, t) = m.profile_mega(next)?;
                if i < 4 { continue; }
                if rows.is_empty() { rows = r.iter().map(|x| (x.0, x.1, 0.0)).collect(); }
                for x in &r { rows.iter_mut().find(|y| y.0 == x.0).unwrap().2 += x.2 / 64.0; }
                total += t / 64.0;
            }
            rows.sort_by(|a: &(&str, usize, f64), b| b.2.total_cmp(&a.2));
            println!("\n{:<16} {:>5} {:>9} {:>7}", "op (megakernel)", "calls", "ms", "share");
            for (name, calls, ms) in rows {
                println!("{name:<16} {calls:>5} {ms:>9.3} {:>6.1}%", ms / total * 100.0);
            }
            println!("{:<16} {:>5} {total:>9.3}", "total", "");
            return Ok(());
        }
        let mut res = None;
        for _ in 0..5 {
            res = Some(m.profile_step(next)?); // later runs are warm
        }
        let (rows, total) = res.unwrap();
        println!("\n{:<16} {:>5} {:>9} {:>7} {:>10}", "kernel", "calls", "ms", "share", "GB/s");
        for (name, calls, ms, bytes) in rows {
            let bw = if bytes > 0 { format!("{:.1}", bytes as f64 / ms / 1e6) } else { "-".into() };
            println!("{name:<16} {calls:>5} {ms:>9.3} {:>6.1}% {bw:>10}", ms / total * 100.0);
        }
        println!("{:<16} {:>5} {total:>9.3}", "total", "");
        return Ok(());
    }

    let mut out = vec![next];
    let t2 = Instant::now();
    while out.len() < a.max_tokens && (a.ignore_eos || !eos.contains(&next)) {
        next = r.next(next)?;
        out.push(next);
    }
    let decode_s = t2.elapsed().as_secs_f64();
    let n_dec = out.len() - 1;

    println!("\n--- prompt ---\n{text}\n--- output ---\n{}", tok.decode(&out, false).map_err(anyhow::Error::msg)?);
    println!("---");
    println!("prefill: {} tokens in {:.3}s ({:.1} tok/s)", ids.len(), prefill_s, ids.len() as f64 / prefill_s);
    println!(
        "decode : {n_dec} tokens in {decode_s:.3}s ({:.2} tok/s, {:.3} ms/token)",
        n_dec as f64 / decode_s,
        decode_s * 1e3 / n_dec.max(1) as f64
    );
    println!("VRAM   : {}", vram_mib());
    if let Runner::Q4(m) = &r {
        for (l, ms) in m.profile() {
            println!("profile {l:16} {ms:8.3} ms/token");
        }
    }
    Ok(())
}

fn argmax(v: &[f32]) -> usize {
    v.iter().enumerate().fold(0, |b, (i, &x)| if x > v[b] { i } else { b })
}

fn compare_logits(v: &[f32], path: &Path) -> Result<()> {
    let r: Vec<f32> = std::fs::read(path)?.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
    ensure!(r.len() == v.len(), "logit count differs: {} vs {}", r.len(), v.len());
    let max = v.iter().zip(&r).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let mean = v.iter().zip(&r).map(|(a, b)| (a - b).abs() as f64).sum::<f64>() / v.len() as f64;
    let (ia, ib) = (argmax(v), argmax(&r));
    println!("logits vs {}: max |diff| {max:.4}, mean |diff| {mean:.5}, argmax {ia} vs {ib} ({})", path.display(), if ia == ib { "same" } else { "DIFFERENT" });
    Ok(())
}

/// With special tokens: Llama-style tokenizers prepend BOS. Gemma's tokenizer.json does
/// not (its chat template writes `<bos>`), and the model degenerates without it.
fn encode(tok: &Tokenizer, text: &str, model_type: &str) -> Result<Vec<u32>> {
    let mut ids = tok.encode(text, true).map_err(anyhow::Error::msg)?.get_ids().to_vec();
    if model_type.starts_with("gemma") {
        let bos = tok.token_to_id("<bos>").context("gemma tokenizer without <bos>")?;
        if ids.first() != Some(&bos) {
            ids.insert(0, bos);
        }
    }
    Ok(ids)
}

fn perplexity(r: &mut Runner, tok: &Tokenizer, text: &str, max: usize, model_type: &str) -> Result<()> {
    let mut ids = encode(tok, text, model_type)?;
    ids.truncate(max);
    ensure!(ids.len() >= 2, "text too short");
    let t = Instant::now();
    let mut nll = 0.0f64;
    let n = ids.len() - 1;
    for i in 0..n {
        r.feed(&ids[i..i + 1])?;
        let l = r.logits()?;
        let m = l.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
        let lse = m + l.iter().map(|&x| (x as f64 - m).exp()).sum::<f64>().ln();
        nll += lse - l[ids[i + 1] as usize] as f64;
    }
    let nll = nll / n as f64;
    println!("perplexity over {n} tokens: {:.4} (mean NLL {nll:.4}), {:.2}s", nll.exp(), t.elapsed().as_secs_f64());
    Ok(())
}
