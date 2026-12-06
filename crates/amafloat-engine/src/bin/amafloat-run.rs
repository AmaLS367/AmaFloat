//! Run Qwen3.5 from `.safetensors` or `.amaf`: generation speed, VRAM, perplexity.

use std::path::PathBuf;
use std::time::Instant;

use amafloat_engine::{loader, qwen35};
use anyhow::{Result, ensure};
use candle_core::{D, Device, Tensor};
use clap::Parser;
use tokenizers::Tokenizer;

#[derive(Parser)]
#[command(about = "Qwen3.5 inference baseline")]
struct Args {
    /// Model directory (config.json, tokenizer.json, *.safetensors).
    #[arg(long)]
    model: PathBuf,
    /// Weight files to use instead of the directory's *.safetensors (e.g. an .amaf).
    #[arg(long)]
    weights: Vec<PathBuf>,
    #[arg(long, default_value = "The capital of France is")]
    prompt: String,
    /// Wrap the prompt in the chat template (thinking disabled).
    #[arg(long)]
    chat: bool,
    #[arg(long, default_value_t = 128)]
    max_tokens: usize,
    /// Compute perplexity of this text file instead of generating.
    #[arg(long)]
    ppl: Option<PathBuf>,
    /// Max tokens of the perplexity text.
    #[arg(long, default_value_t = 512)]
    ppl_tokens: usize,
    /// Write the logits of the prompt's last position to this file (f32 LE).
    #[arg(long)]
    dump_logits: Option<PathBuf>,
    #[arg(long)]
    cpu: bool,
}

fn vram_mib() -> Option<u64> {
    let out = std::process::Command::new("nvidia-smi")
        .args(["--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"])
        .output()
        .ok()?;
    let me = std::process::id().to_string();
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter_map(|l| l.split_once(','))
        .find(|(p, _)| p.trim() == me)
        .and_then(|(_, m)| m.trim().parse().ok())
}

fn main() -> Result<()> {
    let a = Args::parse();
    let dev = if a.cpu { Device::Cpu } else { Device::new_cuda(0)? };
    let (cfg, tied) = qwen35::Config::from_file(&a.model.join("config.json"))?;
    let tok = Tokenizer::from_file(a.model.join("tokenizer.json")).map_err(anyhow::Error::msg)?;
    let weights = if a.weights.is_empty() { amafloat_core::safetensors::find_files(&a.model)? } else { a.weights.clone() };

    let t0 = Instant::now();
    let vb = loader::load(&weights, "model.language_model.", &dev)?;
    let model = qwen35::Model::new(cfg, tied, vb)?;
    dev.synchronize()?;
    let load_s = t0.elapsed().as_secs_f64();
    println!("weights: {}", weights.iter().map(|p| p.display().to_string()).collect::<Vec<_>>().join(", "));
    println!("load: {load_s:.2}s, VRAM: {} MiB", vram_mib().map_or("?".into(), |m| m.to_string()));

    if let Some(path) = &a.ppl {
        return perplexity(&model, &tok, &std::fs::read_to_string(path)?, a.ppl_tokens, &dev);
    }

    let text = if a.chat {
        format!("<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", a.prompt)
    } else {
        a.prompt.clone()
    };
    let ids = tok.encode(text.as_str(), false).map_err(anyhow::Error::msg)?.get_ids().to_vec();
    ensure!(!ids.is_empty(), "empty prompt");
    let eos: Vec<u32> = ["<|im_end|>", "<|endoftext|>"].iter().filter_map(|s| tok.token_to_id(s)).collect();

    let mut cache = model.new_cache();
    let t1 = Instant::now();
    let logits = model.forward(&Tensor::new(ids.as_slice(), &dev)?.unsqueeze(0)?, &mut cache, false)?;
    let mut next = logits.argmax(D::Minus1)?.flatten_all()?.to_vec1::<u32>()?[0];
    let prefill_s = t1.elapsed().as_secs_f64();
    if let Some(p) = &a.dump_logits {
        let v = logits.flatten_all()?.to_vec1::<f32>()?;
        std::fs::write(p, v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
    }

    let mut out = vec![next];
    let t2 = Instant::now();
    while out.len() < a.max_tokens && !eos.contains(&next) {
        let logits = model.forward(&Tensor::new(&[next], &dev)?.unsqueeze(0)?, &mut cache, false)?;
        next = logits.argmax(D::Minus1)?.flatten_all()?.to_vec1::<u32>()?[0];
        out.push(next);
    }
    let decode_s = t2.elapsed().as_secs_f64();
    let n_dec = out.len() - 1;

    println!("\n--- prompt ---\n{text}\n--- output ---\n{}", tok.decode(&out, false).map_err(anyhow::Error::msg)?);
    println!("---");
    println!("prefill: {} tokens in {:.3}s ({:.1} tok/s)", ids.len(), prefill_s, ids.len() as f64 / prefill_s);
    println!("decode : {n_dec} tokens in {decode_s:.3}s ({:.2} tok/s, {:.2} ms/token)", n_dec as f64 / decode_s, decode_s * 1e3 / n_dec.max(1) as f64);
    println!("VRAM   : {} MiB", vram_mib().map_or("?".into(), |m| m.to_string()));
    Ok(())
}

fn perplexity(model: &qwen35::Model, tok: &Tokenizer, text: &str, max: usize, dev: &Device) -> Result<()> {
    let mut ids = tok.encode(text, false).map_err(anyhow::Error::msg)?.get_ids().to_vec();
    ids.truncate(max);
    ensure!(ids.len() >= 2, "text too short");
    let t = Instant::now();
    let mut cache = model.new_cache();
    let logits = model.forward(&Tensor::new(ids.as_slice(), dev)?.unsqueeze(0)?, &mut cache, true)?.squeeze(0)?;
    let n = ids.len() - 1;
    let lp = candle_nn::ops::log_softmax(&logits.narrow(0, 0, n)?, D::Minus1)?;
    let target = Tensor::new(&ids[1..], dev)?.unsqueeze(1)?;
    let nll = lp.gather(&target, 1)?.neg()?.mean_all()?.to_scalar::<f32>()?;
    println!("perplexity over {n} tokens: {:.4} (mean NLL {nll:.4}), {:.2}s", nll.exp(), t.elapsed().as_secs_f64());
    Ok(())
}
