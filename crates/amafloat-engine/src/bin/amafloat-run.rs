//! Run Qwen3.5 or a Llama-like model (Llama, Mistral, Qwen2/2.5, Qwen3) from
//! `.safetensors` or `.amaf`: generation speed, VRAM, perplexity.

use std::path::{Path, PathBuf};
use std::time::Instant;

use amafloat_engine::chat::{Channel, Channels, ChatTemplate};
use amafloat_engine::generation::{GenerationOptions, GenerationSession};
use amafloat_engine::runtime::{self, EngineArgs, Runner, encode};
use amafloat_engine::tui::{self, End};
use anyhow::{Context, Result, ensure};
use clap::Parser;
use tokenizers::Tokenizer;

#[derive(Parser)]
#[command(about = "Qwen3.5 / Llama-like inference")]
struct Args {
    /// Check the GPU before downloading weights (used by the CLI).
    #[arg(long, hide = true)]
    probe: bool,
    /// Validate a downloaded config before fetching the weights.
    #[arg(long, hide = true)]
    check_model: bool,
    /// Stream a terminal conversation using the model chat template.
    #[arg(long)]
    interactive: bool,
    /// Model and GPU names for the header of the chat (used by the CLI).
    #[arg(long, hide = true)]
    title: Option<String>,
    #[arg(long, hide = true)]
    gpu_name: Option<String>,
    #[command(flatten)]
    engine: EngineArgs,
    /// Run the weights of this `--variant`.
    #[arg(long, value_name = "NAME")]
    use_variant: Option<String>,
    #[arg(long, default_value = "The capital of France is")]
    prompt: String,
    /// Wrap the prompt in the chat template (ChatML or Llama 3; Qwen3 thinking disabled).
    #[arg(long)]
    chat: bool,
    /// Maximum tokens to generate (default: full remaining context in --interactive / --chat, 128 otherwise).
    #[arg(long)]
    max_tokens: Option<usize>,
    /// Keep generating past end-of-sequence tokens (fixed-length benchmarks).
    #[arg(long)]
    ignore_eos: bool,
    /// Compute perplexity of this text file instead of generating.
    #[arg(long)]
    ppl: Option<PathBuf>,
    #[arg(long, default_value_t = 512)]
    ppl_tokens: usize,
    /// Perplexity: feed the first N tokens as one prompt (batched prefill), score the rest.
    #[arg(long, default_value_t = 0)]
    ppl_prefill: usize,
    /// Write the logits of the prompt's last position to this file (f32 LE).
    #[arg(long)]
    dump_logits: Option<PathBuf>,
    /// Write every generated token id (u32 LE) and its logits (f32 LE). Invalidates timing.
    #[arg(long)]
    dump_trace: Option<PathBuf>,
    /// Compare the prompt's last-position logits with a file written by --dump-logits.
    #[arg(long)]
    ref_logits: Option<PathBuf>,
    /// Fast engine: time every kernel of a decode step (after the prompt) and exit.
    #[arg(long)]
    profile: bool,
    /// Speculative decoding with prompt-lookup drafts, or with --mtp the model's MTP head's,
    /// with --dflash the draft model's (implied by --mtp / --dflash; greedy, output identical).
    #[arg(long)]
    spec: bool,
    /// Prompt lookup: longest suffix n-gram to match.
    #[arg(long, default_value_t = 3)]
    spec_ngram: usize,
}

fn generation_options(a: &Args) -> GenerationOptions {
    GenerationOptions {
        speculate: a.spec || a.engine.mtp || a.engine.dflash.is_some() || a.engine.assistant.is_some(),
        max_ngram: a.spec_ngram,
        ..Default::default()
    }
}

fn vram_mib(r: &Runner, multi: bool) -> String {
    #[cfg(feature = "cuda")]
    if multi
        && let Ok(out) = std::process::Command::new("nvidia-smi").args(["--query-gpu=index,memory.used,memory.total", "--format=csv,noheader,nounits"]).output()
        && out.status.success()
    {
        return String::from_utf8_lossy(&out.stdout)
            .lines()
            .filter_map(|line| {
                let mut fields = line.split(',').map(str::trim);
                Some(format!("GPU {} used {} / {} MiB", fields.next()?, fields.next()?, fields.next()?))
            })
            .collect::<Vec<_>>()
            .join(", ");
    }
    #[cfg(not(feature = "cuda"))]
    let _ = multi;
    let me = std::process::id().to_string();
    let used =
        std::process::Command::new("nvidia-smi").args(["--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"]).output().ok().and_then(|o| {
            String::from_utf8_lossy(&o.stdout).lines().filter_map(|l| l.split_once(',')).find(|(p, _)| p.trim() == me).map(|(_, m)| format!("{} MiB", m.trim()))
        });
    // Not an NVIDIA process: what the Vulkan driver reports for this one.
    #[cfg(feature = "vulkan")]
    if used.is_none()
        && let Runner::Vk(m) = r
        && let Some((used, budget)) = m.device_budget()
    {
        return format!("{} MiB (free {} / {} MiB)", used >> 20, budget.saturating_sub(used) >> 20, budget >> 20);
    }
    let _ = r;
    let used = used.unwrap_or_else(|| "?".into());
    let free = std::process::Command::new("nvidia-smi")
        .args(["--query-gpu=memory.free,memory.total", "--format=csv,noheader,nounits"])
        .output()
        .ok()
        .and_then(|o| {
            String::from_utf8_lossy(&o.stdout).lines().next().and_then(|l| l.split_once(',')).map(|(f, t)| format!("free {} / {} MiB", f.trim(), t.trim()))
        })
        .unwrap_or_else(|| "free ?".into());
    format!("{used} ({free})")
}

fn main() -> Result<()> {
    let a = Args::parse();
    if a.check_model {
        amafloat_engine::Arch::from_dir(&a.engine.model)?;
        let config: serde_json::Value = serde_json::from_slice(&std::fs::read(a.engine.model.join("config.json"))?)?;
        ensure!(config["quantization_config"].is_null(), "Pre-quantized weights are unsupported. Use the BF16 model.");
        return Ok(());
    }
    if a.probe {
        return probe(a.engine.backend, &a.engine.gpus);
    }
    if a.engine.bit_split.bit_split.is_some() {
        ensure!(!(a.spec || a.profile), "--bit-split: not with {}", if a.spec { "--spec" } else { "--profile" });
    }
    let t0 = Instant::now();
    let tui = a.interactive && tui::available();
    runtime::set_quiet(tui);
    let loading = tui.then(|| tui::Loading::start(&format!("Loading {}", title(&a))));
    let runtime::Loaded { runner: mut r, tok, model_type, weights, variants, .. } = runtime::load(&a.engine)?;
    if let Some(name) = &a.use_variant {
        let v = variants.iter().position(|v| v == name).ok_or_else(|| anyhow::anyhow!("--use-variant {name}: no such --variant"))?;
        r.set_variant(Some(v))?;
    }
    r.sync()?;
    if a.interactive {
        let mut chat = Chat::new(&a, &mut r, &tok, &model_type)?;
        drop(loading);
        return if tui { chat.terminal() } else { chat.plain() };
    }
    println!("weights: {}", weights.iter().map(|p| p.display().to_string()).collect::<Vec<_>>().join(", "));
    println!("load: {:.2}s, VRAM: {}", t0.elapsed().as_secs_f64(), vram_mib(&r, !a.engine.gpus.is_empty()));

    if let Some(path) = &a.ppl {
        return perplexity(&mut r, &tok, &std::fs::read_to_string(path)?, a.ppl_tokens, a.ppl_prefill, &model_type);
    }

    let mut chat_rendered = false;
    let text = if !a.chat {
        a.prompt.clone()
    } else if tok.token_to_id("<|assistant|>").is_some() && tok.token_to_id("<|end|>").is_some() {
        // Phi-3 / Phi-4: the model's own template (BOS and newlines differ between versions).
        let t = amafloat_engine::chat::ChatTemplate::from_dir(&a.engine.model, &tok, &model_type)?;
        chat_rendered = true;
        t.render(&serde_json::json!([{"role": "user", "content": a.prompt}]), None, &serde_json::Map::new())?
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
        // Any other tokenizer (Muse Glimmer, ...): the model's own chat template.
        let t = amafloat_engine::chat::ChatTemplate::from_dir(&a.engine.model, &tok, &model_type).context("--chat")?;
        chat_rendered = true;
        t.render(&serde_json::json!([{"role": "user", "content": a.prompt}]), None, &serde_json::Map::new())?
    };
    let ids = runtime::encode_with(&tok, &text, &model_type, !chat_rendered)?;
    ensure!(!ids.is_empty(), "empty prompt");
    let eos = runtime::eos_ids(&tok, &a.engine.model);

    // Warm-up (graph capture, batched prefill setup, cuBLAS init), then reset.
    r.feed(&ids[..ids.len().min(16)])?;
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
        return profile(&mut r, next);
    }

    let spec = a.spec || a.engine.mtp || a.engine.dflash.is_some() || a.engine.assistant.is_some();
    ensure!(!(spec && a.dump_trace.is_some()), "--dump-trace does not work with --spec / --mtp / --dflash");
    let mut trace = a.dump_trace.as_ref().map(std::fs::File::create).transpose()?;
    let mut record = |r: &Runner, token: u32| -> Result<()> {
        use std::io::Write;
        if let Some(f) = trace.as_mut() {
            f.write_all(&token.to_le_bytes())?;
            f.write_all(&r.logits()?.into_iter().flat_map(f32::to_le_bytes).collect::<Vec<_>>())?;
        }
        Ok(())
    };
    record(&r, next)?;
    let mut out = vec![next];
    let mut session = GenerationSession::new(&mut r, &ids, next, generation_options(&a));
    let st = session.decoder().map_or(0, |d| d.t);
    if spec && st == 0 {
        println!("--spec: not supported for this model / engine, decoding normally");
    }
    let room = r.context().saturating_sub(ids.len());
    let max_tokens = a.max_tokens.unwrap_or(if a.chat { room } else { 128 }).min(room);
    let t2 = Instant::now();
    'decode: while out.len() < max_tokens && (a.ignore_eos || !eos.contains(&next)) {
        let fed = ids.len() + out.len() - 1;
        for t in session.advance(&mut r, next, fed, max_tokens - out.len(), None)?.tokens {
            record(&r, t)?;
            out.push(t);
            next = t;
            if out.len() >= max_tokens || (!a.ignore_eos && eos.contains(&t)) {
                break 'decode;
            }
        }
    }
    let decode_s = t2.elapsed().as_secs_f64();
    let n_dec = out.len() - 1;

    let channels = if a.chat { amafloat_engine::chat::Channels::for_tokenizer(&tok) } else { None };
    if let Some(mut c) = channels {
        // Muse Glimmer: reasoning and answer are addressed messages; show them apart.
        let raw = tok.decode(&out, false).map_err(anyhow::Error::msg)?;
        println!("\n--- prompt ---\n{text}");
        print_channels(c.push(&raw).into_iter().chain(c.finish()));
    } else {
        println!("\n--- prompt ---\n{text}\n--- output ---\n{}", tok.decode(&out, false).map_err(anyhow::Error::msg)?);
    }
    println!("---");
    println!("prefill: {} tokens in {:.3}s ({:.1} tok/s)", ids.len(), prefill_s, ids.len() as f64 / prefill_s);
    println!("decode : {n_dec} tokens in {decode_s:.3}s ({:.2} tok/s, {:.3} ms/token)", n_dec as f64 / decode_s, decode_s * 1e3 / n_dec.max(1) as f64);
    if let Some(sd) = session.decoder().filter(|d| d.verifies > 0) {
        let src = if sd.dflash {
            " (dflash drafts)"
        } else if sd.assist {
            " (assistant drafts)"
        } else if sd.mtp {
            " (mtp drafts)"
        } else {
            ""
        };
        println!("spec   : {} verify steps of {st} tokens, {:.2} tokens each{src}", sd.verifies, sd.verified as f64 / sd.verifies as f64);
    }
    println!("VRAM   : {}", vram_mib(&r, !a.engine.gpus.is_empty()));
    stats(&r)?;
    Ok(())
}

/// Print addressed messages under one heading per channel change.
fn print_channels(parts: impl IntoIterator<Item = (amafloat_engine::chat::Channel, String)>) {
    use amafloat_engine::chat::Channel;
    let mut last = None;
    for (ch, body) in parts {
        if last.as_ref() != Some(&ch) {
            match &ch {
                Channel::Reasoning => println!("--- reasoning ---"),
                Channel::Answer => println!("--- output ---"),
                Channel::Other(to) => println!("--- to {to} ---"),
            }
        }
        if !body.is_empty() {
            print!("{body}");
            if !body.ends_with('\n') {
                println!();
            }
        }
        last = Some(ch);
    }
}

#[cfg(not(feature = "cuda"))]
fn stats(r: &Runner) -> Result<()> {
    #[cfg(feature = "vulkan")]
    if let Runner::Vk(m) = r
        && let Some(b) = m.device_usage()
    {
        println!("Vulkan : {:.0} MiB device-local memory in use ({})", b as f64 / (1 << 20) as f64, m.device_name());
    }
    let _ = r;
    Ok(())
}

#[cfg(feature = "cuda")]
fn stats(r: &Runner) -> Result<()> {
    #[cfg(feature = "vulkan")]
    if let Runner::Vk(m) = r
        && let Some(b) = m.device_usage()
    {
        println!("Vulkan : {:.0} MiB device-local memory in use ({})", b as f64 / (1 << 20) as f64, m.device_name());
    }
    if let Runner::Fast(m) = r
        && let Some(b) = m.kvz_overflow_bytes()?
    {
        println!("KVZ    : {:.2} MiB of raw rows in the overflow pool", b as f64 / (1 << 20) as f64);
    }
    if let Some(s) = r.split_stats()
        && s.checks > 0
    {
        let c = s.checks as f64;
        println!(
            "split  : {} checks, {:.1} % of {} drafts accepted, {:.2} tokens and {:.1} ms each",
            s.checks,
            100.0 * s.accepted as f64 / s.drafted.max(1) as f64,
            s.drafted,
            (s.accepted + s.checks) as f64 / c,
            s.ms / c
        );
    }
    if let Runner::Q4(m) = r {
        if let Some((hit, all, swaps)) = m.expert_stats() {
            println!("experts: {:.1} % of {all} selections from VRAM, {swaps} copied into the cache", 100.0 * hit as f64 / all.max(1) as f64);
        }
        if let Some(s) = m.ssd_stats().filter(|s| s.tokens > 0) {
            let (t, pct) = (s.tokens as f64, |a: u64, b: u64| 100.0 * a as f64 / b.max(1) as f64);
            println!(
                "ssd    : {} tokens, {:.1} % of the experts in memory, {:.1} % of the guesses right; per token {:.0} MB read, {:.1} experts asked for too late, {:.1} ms waiting for them, {:.1} copied to VRAM, {:.1} ms waiting for them; {:.1} read on a guess, {:.1} of them used; {:.1} computed by the CPU in {:.1} ms",
                s.tokens,
                pct(s.hits, s.reads),
                pct(s.right, s.guesses),
                s.bytes as f64 / 1e6 / t,
                s.late as f64 / t,
                s.wait.as_secs_f64() * 1e3 / t,
                s.copies as f64 / t,
                s.copy_wait.as_secs_f64() * 1e3 / t,
                s.fetched as f64 / t,
                s.useful as f64 / t,
                s.cpu as f64 / t,
                s.cpu_time.as_secs_f64() * 1e3 / t
            );
        }
        for (l, ms) in m.profile() {
            println!("profile {l:16} {ms:8.3} ms/token");
        }
    }
    Ok(())
}

#[cfg(not(feature = "cuda"))]
fn profile(_r: &mut Runner, _next: u32) -> Result<()> {
    anyhow::bail!("--profile needs the CUDA fast engine")
}

#[cfg(feature = "cuda")]
fn profile(r: &mut Runner, next: u32) -> Result<()> {
    let Runner::Fast(m) = r else { anyhow::bail!("--profile needs --engine fast") };
    if m.mega_info().is_some() {
        // Average over 64 steps after 4 warm-up steps.
        let (mut rows, mut total) = (Vec::new(), 0.0);
        for i in 0..68 {
            let (r, t) = m.profile_mega(next)?;
            if i < 4 {
                continue;
            }
            if rows.is_empty() {
                rows = r.iter().map(|x| (x.0, x.1, 0.0)).collect();
            }
            for x in &r {
                rows.iter_mut().find(|y| y.0 == x.0).unwrap().2 += x.2 / 64.0;
            }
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
    Ok(())
}

fn argmax(v: &[f32]) -> usize {
    v.iter().enumerate().fold(0, |b, (i, &x)| if x > v[b] { i } else { b })
}

fn compare_logits(v: &[f32], path: &Path) -> Result<()> {
    let r: Vec<f32> = std::fs::read(path)?.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
    ensure!(r.len() == v.len(), "logit count differs: {} vs {}", r.len(), v.len());
    let max = v.iter().zip(&r).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let mean = v.iter().zip(&r).map(|(a, b)| (a - b).abs() as f64).sum::<f64>() / v.len() as f64;
    let (ia, ib) = (argmax(v), argmax(&r));
    println!("logits vs {}: max |diff| {max:.4}, mean |diff| {mean:.5}, argmax {ia} vs {ib} ({})", path.display(), if ia == ib { "same" } else { "DIFFERENT" });
    Ok(())
}

fn perplexity(r: &mut Runner, tok: &Tokenizer, text: &str, max: usize, prefill: usize, model_type: &str) -> Result<()> {
    let mut ids = encode(tok, text, model_type)?;
    ids.truncate(max);
    ensure!(ids.len() >= prefill + 2, "text too short");
    let t = Instant::now();
    let mut nll = 0.0f64;
    let p = prefill.max(1);
    let n = ids.len() - p;
    for i in p - 1..ids.len() - 1 {
        if i + 1 == p {
            r.feed(&ids[..p])?;
        } else {
            r.feed(&ids[i..i + 1])?;
        }
        let l = r.logits()?;
        let m = l.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
        let lse = m + l.iter().map(|&x| (x as f64 - m).exp()).sum::<f64>().ln();
        nll += lse - l[ids[i + 1] as usize] as f64;
    }
    let nll = nll / n as f64;
    println!("perplexity over {n} tokens: {:.4} (mean NLL {nll:.4}), {:.2}s", nll.exp(), t.elapsed().as_secs_f64());
    Ok(())
}

// Machine-readable handshake with the launcher. Probe the same device as runtime::load.
fn probe(requested: Option<runtime::Backend>, gpus: &[usize]) -> Result<()> {
    use runtime::Backend;
    let backend = requested.unwrap_or_else(Backend::default_for_build);
    if !gpus.is_empty() {
        ensure!(backend == Backend::Cuda && cfg!(feature = "cuda"), "--gpus requires CUDA");
        runtime::validate_gpus(gpus)?;
        #[cfg(feature = "cuda")]
        {
            let mut names = Vec::new();
            let mut free = 0;
            for &id in gpus {
                let ctx = cudarc::driver::CudaContext::new(id)?;
                names.push(format!("{id}: {}", ctx.name()?));
                free += ctx.mem_get_info()?.0 >> 20;
            }
            println!("{}", serde_json::json!({"backend":"cuda","name":names.join(" + "),"free_mib":free}));
            return Ok(());
        }
    }
    #[cfg(feature = "cuda")]
    if backend == Backend::Cuda {
        match cudarc::driver::CudaContext::new(0) {
            Ok(ctx) => {
                println!("{}", serde_json::json!({"backend":"cuda","name":ctx.name()?,"free_mib":ctx.mem_get_info()?.0 >> 20}));
                return Ok(());
            }
            #[cfg(feature = "vulkan")]
            Err(_) if requested.is_none() => return probe(Some(Backend::Vulkan), &[]),
            Err(e) => return Err(e.into()),
        }
    }
    #[cfg(feature = "opengl")]
    if backend == Backend::Opengl {
        let gl = amafloat_gpu::gl::Gl::new(None)?;
        println!("{}", serde_json::json!({"backend":"opengl","name":gl.name,"free_mib":null}));
        return Ok(());
    }
    #[cfg(feature = "gpu")]
    if matches!(backend, Backend::Vulkan | Backend::Metal) {
        use amafloat_gpu::device::{Api, Gpu};
        let api = if backend == Backend::Vulkan { Api::Vulkan } else { Api::Metal };
        let gpu = Gpu::new(api, None)?;
        ensure!(gpu.ops, "{} lacks required GPU features", gpu.name);
        let free = gpu.device_budget().map(|(used, budget)| budget.saturating_sub(used) >> 20);
        println!("{}", serde_json::json!({"backend":api.name().to_lowercase(),"name":gpu.name,"free_mib":free}));
        return Ok(());
    }
    anyhow::bail!("{backend:?} unavailable in this build")
}

/// The model's name for people.
fn title(a: &Args) -> String {
    a.title.clone().unwrap_or_else(|| {
        let dir = a.engine.model.canonicalize().unwrap_or_else(|_| a.engine.model.clone());
        dir.file_name().map_or_else(|| "model".into(), |n| n.to_string_lossy().into_owned())
    })
}

/// Tokens to keep from the runner's current state and the new suffix to feed.
struct Turn {
    keep: usize,
    delta: Vec<u32>,
}

/// How many leading tokens of `want` a state holding `have` can keep (at least one token is
/// always fed, for the logits). `rewind_floor`: the first position the engine can rewind to.
fn usable_prefix(have: &[u32], want: &[u32], rewind_floor: Option<usize>) -> usize {
    let lcp = have.iter().zip(want).take_while(|(a, b)| a == b).count().min(want.len().saturating_sub(1));
    if rewind_floor.is_some_and(|floor| lcp >= floor) || lcp == have.len() { lcp } else { 0 }
}

/// A terminal conversation (`--interactive`).
struct Chat<'a> {
    a: &'a Args,
    r: &'a mut Runner,
    tok: &'a Tokenizer,
    model_type: &'a str,
    template: ChatTemplate,
    eos: Vec<u32>,
    options: serde_json::Map<String, serde_json::Value>,
    history: Vec<serde_json::Value>,
    /// Exact tokens currently inside `r`'s KV / recurrent state.
    fed: Vec<u32>,
    /// Last displayed token of the previous turn if generation stopped before feeding it.
    pending: Option<u32>,
}

const TOO_LONG: &str = "Prompt exceeds context. Use /clear or shorten the message.";
const TURN_SENTINEL: &str = "AMAF_TURN_BOUNDARY_7f3a9c";

impl<'a> Chat<'a> {
    fn new(a: &'a Args, r: &'a mut Runner, tok: &'a Tokenizer, model_type: &'a str) -> Result<Self> {
        let template = ChatTemplate::from_dir(&a.engine.model, tok, model_type)?;
        let eos = runtime::eos_ids(tok, &a.engine.model);
        let mut options = serde_json::Map::new();
        options.insert("enable_thinking".into(), serde_json::json!(false));
        Ok(Self { a, r, tok, model_type, template, eos, options, history: Vec::new(), fed: Vec::new(), pending: None })
    }

    fn clear(&mut self) -> Result<()> {
        self.history.clear();
        self.fed.clear();
        self.pending = None;
        self.r.reset()
    }

    /// Encode just the template text between the end of the previous assistant message and the
    /// start of the next generation prompt (fallback when the template rewrites earlier turns on
    /// an engine that cannot rewind).
    fn incremental_suffix(&self, message: &str) -> Option<Vec<u32>> {
        if message.contains(TURN_SENTINEL) {
            return None;
        }
        let probe = serde_json::json!([
            {"role": "user", "content": "u"},
            {"role": "assistant", "content": TURN_SENTINEL},
            {"role": "user", "content": message},
        ]);
        let rendered = self.template.render(&probe, None, &self.options).ok()?;
        let (_, suffix) = rendered.split_once(TURN_SENTINEL)?;
        let ids = self.tok.encode(suffix, false).ok()?.get_ids().to_vec();
        (!ids.is_empty()).then_some(ids)
    }

    /// The tokens to keep and feed after adding a message, `None` (and no message) if too long.
    fn prompt(&mut self, message: &str) -> Result<Option<Turn>> {
        self.history.push(serde_json::json!({"role":"user","content":message}));
        let text = self.template.render(&serde_json::json!(self.history), None, &self.options)?;
        let ids = runtime::encode_with(self.tok, &text, self.model_type, false)?;
        let rw = self.r.can_rewind().then(|| self.r.rewind_floor(0));
        let keep = usable_prefix(&self.fed, &ids, rw);
        let (keep, delta) = if keep > 0 {
            (keep, ids[keep..].to_vec())
        } else if !self.fed.is_empty() && !self.r.can_rewind() {
            if let Some(mut suffix_ids) = self.incremental_suffix(message) {
                if let Some(t) = self.pending {
                    suffix_ids.insert(0, t);
                }
                (self.fed.len(), suffix_ids)
            } else {
                (0, ids)
            }
        } else {
            (0, ids)
        };
        if delta.is_empty() || keep + delta.len() >= self.r.context() {
            self.history.pop();
            return Ok(None);
        }
        Ok(Some(Turn { keep, delta }))
    }

    /// Generate the answer. `on` gets the text of every token and returns `false` to stop.
    /// Returns the tokens in the context.
    fn reply(&mut self, turn: Turn, on: &mut dyn FnMut(Vec<(Channel, String)>) -> Result<bool>) -> Result<(usize, End)> {
        if turn.keep == 0 {
            self.r.reset()?;
            self.fed.clear();
        } else if turn.keep < self.fed.len() {
            self.r.rewind(turn.keep)?;
            self.fed.truncate(turn.keep);
        }
        self.pending = None;
        let prompt_len = self.fed.len() + turn.delta.len();
        let room = self.r.context() - prompt_len;
        let limit = self.a.max_tokens.map_or(room, |m| m.min(room));
        let mut token = self.r.feed(&turn.delta)?;
        self.fed.extend_from_slice(&turn.delta);
        let mut session = GenerationSession::new(self.r, &self.fed, token, generation_options(self.a));
        let mut ahead = std::collections::VecDeque::new();
        // Muse Glimmer: keep the markup to tell reasoning from the answer.
        let mut channels = Channels::for_tokenizer(self.tok);
        let mut stream = self.tok.decode_stream(channels.is_none());
        let mut answer = String::new();
        let mut show = |parts: Vec<(Channel, String)>| {
            parts.iter().filter(|(ch, _)| *ch == Channel::Answer).for_each(|(_, s)| answer.push_str(s));
            on(parts)
        };
        let (mut n, mut end) = (0, End::Limit);
        while n < limit {
            if self.eos.contains(&token) {
                end = End::Done;
                break;
            }
            n += 1;
            let parts = match (stream.step(token).map_err(anyhow::Error::msg)?, channels.as_mut()) {
                (Some(chunk), Some(c)) => c.push(&chunk),
                (Some(chunk), None) => vec![(Channel::Answer, chunk)],
                (None, _) => Vec::new(),
            };
            if !show(parts)? {
                self.pending = Some(token);
                end = End::Stopped;
                break;
            }
            if n < limit {
                let prev = token;
                token = if let Some(t) = ahead.pop_front() {
                    t // The verify already fed `prev`.
                } else {
                    let got = session.advance(self.r, prev, self.fed.len(), limit - n, None)?.tokens;
                    ahead.extend(got.iter().skip(1).copied());
                    got[0]
                };
                self.fed.push(prev);
            } else {
                self.pending = Some(token);
            }
        }
        if !ahead.is_empty() {
            // Interrupted inside a verified run: unseen tokens are already in the model.
            // Keep the conversation text and rebuild its cache on the next turn. This also
            // works for recurrent models whose verify state cannot be rewound arbitrarily.
            self.r.reset()?;
            self.fed.clear();
            self.pending = None;
        }
        if let Some(c) = channels.as_mut() {
            show(c.finish())?;
        }
        self.history.push(serde_json::json!({"role":"assistant","content":answer}));
        Ok((prompt_len + n, end))
    }

    fn terminal(&mut self) -> Result<()> {
        let title = title(self.a);
        let mut info = vec![("Model", title.clone())];
        if let Some(b) = self.r.weight_bytes() {
            info.push(("Weights", format!("{:.0} MiB in VRAM, lossless", b as f64 / (1 << 20) as f64)));
        }
        if let Some(g) = &self.a.gpu_name {
            info.push(("GPU", g.clone()));
        }
        info.push(("Context", format!("{} tokens", self.r.context())));
        let mut ui = tui::Ui::new(&title, info, self.r.context())?;
        loop {
            let message = match ui.read()? {
                tui::Input::Exit => return Ok(()),
                tui::Input::Clear => {
                    self.clear()?;
                    ui.clear();
                    continue;
                }
                tui::Input::Message(m) => m,
            };
            let Some(turn) = self.prompt(&message)? else {
                ui.error(TOO_LONG);
                continue;
            };
            ui.used = ui.answer(|sink| {
                self.reply(turn, &mut |parts| {
                    for (ch, text) in parts {
                        sink.text(text, ch != Channel::Answer);
                    }
                    Ok(sink.token())
                })
            })?;
        }
    }

    /// Without a terminal (pipes, scripts): plain text.
    fn plain(&mut self) -> Result<()> {
        use std::io::{self, IsTerminal, Write};
        let dim = io::stdout().is_terminal();
        println!("Ready. /clear resets the conversation. /exit quits.");
        loop {
            print!(">>> ");
            io::stdout().flush()?;
            let mut line = String::new();
            if io::stdin().read_line(&mut line)? == 0 {
                return Ok(());
            }
            let turn = match line.trim() {
                "" => continue,
                "/exit" | "/quit" => return Ok(()),
                "/clear" => {
                    self.clear()?;
                    continue;
                }
                message => self.prompt(message)?,
            };
            let Some(turn) = turn else {
                eprintln!("{TOO_LONG}");
                continue;
            };
            self.reply(turn, &mut |parts| {
                for (ch, body) in parts {
                    if ch != Channel::Answer && dim { print!("\x1b[2m{body}\x1b[0m") } else { print!("{body}") }
                }
                io::stdout().flush()?;
                Ok(true)
            })?;
            println!();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use amafloat_engine::mock::{MockModel, byte_tokenizer};

    fn test_tokenizer() -> Tokenizer {
        byte_tokenizer(&["<|im_start|>", "<|im_end|>"])
    }

    fn test_chat<'a>(args: &'a Args, runner: &'a mut Runner, tok: &'a Tokenizer) -> Chat<'a> {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("chat_template.jinja"),
            "{%- for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content | trim }}<|im_end|>\n{% endfor %}{%- if add_generation_prompt %}<|im_start|>assistant\n{% endif %}",
        )
        .unwrap();
        let template = ChatTemplate::from_dir(dir.path(), tok, "qwen4_moe").unwrap();
        let eos = vec![tok.token_to_id("<|im_end|>").unwrap()];
        let mut options = serde_json::Map::new();
        options.insert("enable_thinking".into(), serde_json::json!(false));
        Chat { a: args, r: runner, tok, model_type: "qwen4_moe", template, eos, options, history: Vec::new(), fed: Vec::new(), pending: None }
    }

    #[test]
    fn usable_prefix_rules() {
        assert_eq!(usable_prefix(&[1, 2, 3], &[1, 2, 3, 4, 5], None), 3);
        assert_eq!(usable_prefix(&[1, 2, 9], &[1, 2, 3, 4], None), 0);
        assert_eq!(usable_prefix(&[1, 2, 9], &[1, 2, 3, 4], Some(2)), 2);
        assert_eq!(usable_prefix(&[1, 2, 9], &[1, 2, 3, 4], Some(3)), 0);
        assert_eq!(usable_prefix(&[1, 2, 3, 4], &[1, 2, 3, 4], Some(0)), 3);
        assert_eq!(usable_prefix(&[1, 2, 3, 4], &[1, 2, 3, 4], None), 0);
        assert_eq!(usable_prefix(&[], &[1, 2], None), 0);
    }

    #[test]
    fn chat_reuses_prefix_and_clears() {
        let tok = test_tokenizer();
        let eos = tok.token_to_id("<|im_end|>").unwrap();
        let args = Args::parse_from(["amafloat-run", "--model", "unused"]);
        let mut runner = Runner::Mock(Box::new(MockModel::new(tok.clone(), eos, 2048)));
        let mut chat = test_chat(&args, &mut runner, &tok);

        // Turn 1: full prompt is fed.
        let t1 = chat.prompt("<<reply>>one<</reply>>").unwrap().unwrap();
        assert_eq!(t1.keep, 0);
        let t1_len = t1.delta.len();
        let (used1, end1) = chat.reply(t1, &mut |_| Ok(true)).unwrap();
        assert!(matches!(end1, End::Done));
        assert_eq!(chat.history.len(), 2);
        assert!(used1 > t1_len);
        let fed_after_1 = chat.fed.len();
        assert!(fed_after_1 > t1_len);

        // Turn 2: reuses the entire fed prefix instead of resetting.
        let t2 = chat.prompt("<<reply>>two<</reply>>").unwrap().unwrap();
        assert_eq!(t2.keep, fed_after_1);
        assert!(t2.delta.len() < fed_after_1);
        let (_, end2) = chat.reply(t2, &mut |_| Ok(true)).unwrap();
        assert!(matches!(end2, End::Done));
        let fed_after_2 = chat.fed.len();
        assert!(fed_after_2 > fed_after_1);

        // Turn 3: continues growing monotonically without re-feeding turns 1-2.
        let t3 = chat.prompt("<<reply>>three<</reply>>").unwrap().unwrap();
        assert_eq!(t3.keep, fed_after_2);
        assert!(t3.delta.len() < fed_after_2);
        let (_, end3) = chat.reply(t3, &mut |_| Ok(true)).unwrap();
        assert!(matches!(end3, End::Done));
        assert!(chat.fed.len() > fed_after_2);

        // incremental_suffix handles templates with `| trim` cleanly.
        let suffix = chat.incremental_suffix("next").unwrap();
        let suffix_text = tok.decode(&suffix, false).unwrap();
        assert!(suffix_text.starts_with("<|im_end|>"));
        assert!(suffix_text.contains("next"));
        assert!(suffix_text.ends_with("<|im_start|>assistant\n"));

        // Clear resets history, fed tokens, pending token, and runner state.
        chat.pending = Some(b'x' as u32);
        chat.clear().unwrap();
        assert!(chat.history.is_empty());
        assert!(chat.fed.is_empty());
        assert_eq!(chat.pending, None);
    }

    #[test]
    fn interactive_speculation_and_interruption_keep_model_state_consistent() {
        let tok = test_tokenizer();
        let eos = tok.token_to_id("<|im_end|>").unwrap();
        let args = Args::parse_from(["amafloat-run", "--model", "unused", "--interactive", "--spec"]);
        let mut runner = Runner::Mock(Box::new(MockModel::new(tok.clone(), eos, 2048)));
        let mut chat = test_chat(&args, &mut runner, &tok);
        let mut turn = chat.prompt("<<reply>>abcabcabc<</reply>>").unwrap().unwrap();
        // End the prompt in a known reply prefix so prompt lookup accepts a multi-token
        // draft immediately (rather than matching a letter of the assistant role header).
        turn.delta.extend([b'a' as u32, b'b' as u32, b'c' as u32]);
        // Stop on the first token of a verified chunk, after the initial greedy token.
        let mut seen = 0;
        let (_, end) = chat
            .reply(turn, &mut |_| {
                seen += 1;
                Ok(seen < 2)
            })
            .unwrap();
        assert!(matches!(end, End::Stopped));
        let Runner::Mock(m) = &*chat.r else { unreachable!() };
        assert!(m.verification_count() > 0, "interactive --spec must actually verify drafts");
        assert_eq!(m.tokens(), chat.fed, "no hidden verified tokens may leak into the next turn");
        assert!(chat.fed.is_empty(), "an interrupted verified run rebuilds its cache");
        let turn = chat.prompt("<<reply>>next<</reply>>").unwrap().unwrap();
        assert_eq!(turn.keep, 0);
        let (_, end) = chat.reply(turn, &mut |_| Ok(true)).unwrap();
        assert!(matches!(end, End::Done));
        assert_eq!(chat.history.last().unwrap()["content"], "next");
    }

    #[test]
    fn interactive_eos_at_both_verify_boundaries_keeps_next_turn_correct() {
        for (script, rebuild) in [("abc", false), ("abc<|im_end|>tail", true)] {
            let tok = test_tokenizer();
            let eos = tok.token_to_id("<|im_end|>").unwrap();
            let args = Args::parse_from(["amafloat-run", "--model", "unused", "--interactive", "--spec"]);
            let mut runner = Runner::Mock(Box::new(MockModel::new(tok.clone(), eos, 2048)));
            let mut chat = test_chat(&args, &mut runner, &tok);
            // EOS is either the verify's final unfed token, or an already fed token with
            // hidden continuations. Only the latter needs to discard the live cache.
            let mut turn = chat.prompt(&format!("<<reply>>{script}<</reply>>")).unwrap().unwrap();
            turn.delta.extend([b'a' as u32, b'b' as u32]);
            let (_, end) = chat.reply(turn, &mut |_| Ok(true)).unwrap();
            assert!(matches!(end, End::Done));
            assert_eq!(chat.history.last().unwrap()["content"], "c");
            let Runner::Mock(m) = &*chat.r else { unreachable!() };
            assert!(m.verification_count() > 0);
            assert_eq!(m.tokens(), chat.fed);
            assert_eq!(chat.fed.is_empty(), rebuild);
            let turn = chat.prompt("<<reply>>next<</reply>>").unwrap().unwrap();
            let (_, end) = chat.reply(turn, &mut |_| Ok(true)).unwrap();
            assert!(matches!(end, End::Done));
            assert_eq!(chat.history.last().unwrap()["content"], "next");
        }
    }

    #[test]
    fn chat_tracks_pending_token_on_early_stop() {
        let tok = test_tokenizer();
        let eos = tok.token_to_id("<|im_end|>").unwrap();
        let args = Args::parse_from(["amafloat-run", "--model", "unused"]);
        let mut runner = Runner::Mock(Box::new(MockModel::new(tok.clone(), eos, 2048)));
        let mut chat = test_chat(&args, &mut runner, &tok);

        let t1 = chat.prompt("<<reply>>hello world<</reply>>").unwrap().unwrap();
        let (_, end1) = chat.reply(t1, &mut |_| Ok(false)).unwrap();
        assert!(matches!(end1, End::Stopped));
        let pending = chat.pending.expect("pending token recorded on stop");
        let fed_len = chat.fed.len();

        let t2 = chat.prompt("more").unwrap().unwrap();
        assert_eq!(t2.keep, fed_len);
        assert_eq!(t2.delta.first().copied(), Some(pending));
    }
}
