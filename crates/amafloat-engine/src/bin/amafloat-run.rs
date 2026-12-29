//! Run Qwen3.5 or a Llama-like model (Llama, Mistral, Qwen2/2.5, Qwen3) from
//! `.safetensors` or `.amaf`: generation speed, VRAM, perplexity.

use std::path::{Path, PathBuf};
use std::time::Instant;

use amafloat_engine::chat::{Channel, Channels, ChatTemplate};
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

fn vram_mib(multi: bool) -> String {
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
    let used = std::process::Command::new("nvidia-smi")
        .args(["--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"])
        .output()
        .ok()
        .and_then(|o| {
            String::from_utf8_lossy(&o.stdout).lines().filter_map(|l| l.split_once(',')).find(|(p, _)| p.trim() == me).map(|(_, m)| format!("{} MiB", m.trim()))
        })
        .unwrap_or_else(|| "?".into());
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
    println!("load: {:.2}s, VRAM: {}", t0.elapsed().as_secs_f64(), vram_mib(!a.engine.gpus.is_empty()));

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
    let mut trace = a.dump_trace.map(std::fs::File::create).transpose()?;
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
    let st = if spec { r.spec_tokens() } else { 0 };
    if spec && st == 0 {
        println!("--spec: not supported for this model / engine, decoding normally");
    }
    let mut sd = amafloat_engine::spec::SpecDecoder::new(st, &ids);
    sd.max_n = a.spec_ngram;
    sd.mtp = a.engine.mtp;
    sd.dflash = r.has_dflash();
    sd.assist = r.has_assistant();
    sd.push(next);
    let room = r.context().saturating_sub(ids.len());
    let max_tokens = a.max_tokens.unwrap_or_else(|| if a.chat { room } else { 128 });
    let t2 = Instant::now();
    'decode: while out.len() < max_tokens && (a.ignore_eos || !eos.contains(&next)) {
        if st == 0 {
            next = r.next(next)?;
            record(&r, next)?;
            out.push(next);
            continue;
        }
        for t in sd.next(&mut r, next)? {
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
    if sd.verifies > 0 {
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
    println!("VRAM   : {}", vram_mib(!a.engine.gpus.is_empty()));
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
                "ssd    : {} tokens, {:.1} % of the experts in memory, {:.1} % of the guesses right; per token {:.0} MB read, {:.1} experts asked for too late, {:.1} ms waiting for them, {:.1} copied to VRAM, {:.1} ms waiting for them",
                s.tokens,
                pct(s.hits, s.reads),
                pct(s.right, s.guesses),
                s.bytes as f64 / 1e6 / t,
                s.late as f64 / t,
                s.wait.as_secs_f64() * 1e3 / t,
                s.copies as f64 / t,
                s.copy_wait.as_secs_f64() * 1e3 / t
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
    #[cfg(feature = "gpu")]
    if backend != Backend::Cuda {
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
}

const TOO_LONG: &str = "Prompt exceeds context. Use /clear or shorten the message.";

impl<'a> Chat<'a> {
    fn new(a: &'a Args, r: &'a mut Runner, tok: &'a Tokenizer, model_type: &'a str) -> Result<Self> {
        let template = ChatTemplate::from_dir(&a.engine.model, tok, model_type)?;
        let eos = runtime::eos_ids(tok, &a.engine.model);
        let mut options = serde_json::Map::new();
        options.insert("enable_thinking".into(), serde_json::json!(false));
        Ok(Self { a, r, tok, model_type, template, eos, options, history: Vec::new() })
    }

    /// The prompt's tokens after adding a message, `None` (and no message) if it is too long.
    fn prompt(&mut self, message: &str) -> Result<Option<Vec<u32>>> {
        self.history.push(serde_json::json!({"role":"user","content":message}));
        let text = self.template.render(&serde_json::json!(self.history), None, &self.options)?;
        let ids = runtime::encode_with(self.tok, &text, self.model_type, false)?;
        if ids.is_empty() || ids.len() >= self.r.context() {
            self.history.pop();
            return Ok(None);
        }
        Ok(Some(ids))
    }

    /// Generate the answer. `on` gets the text of every token and returns `false` to stop.
    /// Returns the tokens in the context.
    fn reply(&mut self, ids: &[u32], on: &mut dyn FnMut(Vec<(Channel, String)>) -> Result<bool>) -> Result<(usize, End)> {
        let room = self.r.context() - ids.len();
        let limit = self.a.max_tokens.map_or(room, |m| m.min(room));
        self.r.reset()?;
        let mut token = self.r.feed(ids)?;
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
                end = End::Stopped;
                break;
            }
            if n < limit {
                token = self.r.next(token)?;
            }
        }
        if let Some(c) = channels.as_mut() {
            show(c.finish())?;
        }
        self.history.push(serde_json::json!({"role":"assistant","content":answer}));
        Ok((ids.len() + n, end))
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
                    self.history.clear();
                    ui.clear();
                    continue;
                }
                tui::Input::Message(m) => m,
            };
            let Some(ids) = self.prompt(&message)? else {
                ui.error(TOO_LONG);
                continue;
            };
            ui.used = ui.answer(|sink| {
                self.reply(&ids, &mut |parts| {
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
            let ids = match line.trim() {
                "" => continue,
                "/exit" | "/quit" => return Ok(()),
                "/clear" => {
                    self.history.clear();
                    continue;
                }
                message => self.prompt(message)?,
            };
            let Some(ids) = ids else {
                eprintln!("{TOO_LONG}");
                continue;
            };
            self.reply(&ids, &mut |parts| {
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
