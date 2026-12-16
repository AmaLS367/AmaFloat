//! Check the Vulkan / Metal engine against the candle reference: both decode greedily from the same
//! prompt; per step the tokens must agree and the logits are compared (max |diff|, and the
//! margin of the reference's top token over the runner-up, which bounds how far the
//! logits may drift before the greedy choice could change).

use std::time::Instant;

use amafloat_engine::runtime::{self, Backend, Engine, EngineArgs, Runner, encode};
use anyhow::{Result, bail, ensure};
use clap::Parser;

#[derive(Parser)]
#[command(about = "Vulkan / Metal engine vs candle reference: greedy tokens and logits per step")]
struct Args {
    #[command(flatten)]
    engine: EngineArgs,
    #[arg(long, default_value = "Write a short story about a lighthouse keeper.")]
    prompt: String,
    /// Wrap the prompt in the ChatML template (Qwen3 thinking disabled).
    #[arg(long)]
    chat: bool,
    #[arg(long, default_value_t = 200)]
    tokens: usize,
    /// Reference on the CPU (default when built without CUDA).
    #[arg(long)]
    ref_cpu: bool,
    /// Also run the other weight format (BF16 if --hz, else --hz) and require identical logits.
    #[arg(long)]
    both: bool,
    /// Also run with the other KV cache (plain if --kvz, else KVZ) and require identical logits.
    #[arg(long)]
    both_kv: bool,
    /// Fail when a teacher-forced logit differs from the reference by more than this (a
    /// broken op shows as diffs of several units; bf16 rounding paths stay well below 1).
    #[arg(long, default_value_t = 1.0)]
    max_diff: f32,
    /// Also compare with the CUDA megakernel (same weight format).
    #[cfg(feature = "cuda")]
    #[arg(long)]
    cuda: bool,
    /// Skip the candle reference (models whose CPU reference does not fit in RAM next to the
    /// engine; use with --cuda).
    #[arg(long)]
    no_ref: bool,
}

/// Teacher-forced comparison of `fl` (logits on the reference tokens `rt`) with the
/// reference logits `rl`: (max |diff|, near-tie argmax diffs, other argmax diffs).
fn compare(fl: &[Vec<f32>], rl: &[Vec<f32>], rt: &[u32], verbose: bool) -> (f32, usize, Vec<usize>) {
    let (mut worst, mut ties, mut bad) = (0.0f32, 0usize, Vec::new());
    for i in 0..rt.len() {
        let d = fl[i].iter().zip(&rl[i]).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        worst = worst.max(d);
        let (va, m) = (argmax(&fl[i]), margin(&rl[i]));
        if va as u32 != rt[i] {
            // Near-tie: the reference's lead is within the logit difference.
            if m <= d { ties += 1 } else { bad.push(i) }
        }
        if verbose && (i < 4 || i % 50 == 0 || va as u32 != rt[i]) {
            println!("step {i:4}: argmax {va} vs {}  max |diff| {d:.4}  ref margin {m:.4}", rt[i]);
        }
    }
    (worst, ties, bad)
}

fn run(r: &mut Runner, ids: &[u32], n: usize) -> Result<(Vec<u32>, Vec<Vec<f32>>, f64)> {
    r.reset()?;
    let t = Instant::now();
    let mut toks = vec![r.feed(ids)?];
    let mut logits = vec![r.logits()?];
    while toks.len() < n {
        let nx = r.next(*toks.last().unwrap())?;
        toks.push(nx);
        logits.push(r.logits()?);
    }
    Ok((toks, logits, t.elapsed().as_secs_f64()))
}

/// Teacher-forced: feed the prompt, then the reference tokens; logits after each.
fn forced(r: &mut Runner, ids: &[u32], toks: &[u32]) -> Result<Vec<Vec<f32>>> {
    r.reset()?;
    r.feed(ids)?;
    let mut logits = vec![r.logits()?];
    for &t in &toks[..toks.len() - 1] {
        r.feed(&[t])?;
        logits.push(r.logits()?);
    }
    Ok(logits)
}

fn argmax(l: &[f32]) -> usize {
    l.iter().enumerate().fold(0, |b, (i, &x)| if x > l[b] { i } else { b })
}

fn margin(l: &[f32]) -> f32 {
    let (mut a, mut b) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
    for &x in l {
        if x > a {
            b = a;
            a = x;
        } else if x > b {
            b = x;
        }
    }
    a - b
}

fn main() -> Result<()> {
    let a = Args::parse();
    let model_ref = EngineArgs { engine: Engine::Candle, cpu: a.ref_cpu || !cfg!(feature = "cuda"), hz: false, backend: None, ..a.engine.clone() };
    let backend = a.engine.backend.filter(|b| *b != Backend::Cuda).unwrap_or(if cfg!(all(feature = "metal", target_vendor = "apple")) {
        Backend::Metal
    } else {
        Backend::Vulkan
    });
    let api = if backend == Backend::Metal { "metal" } else { "vulkan" };
    let vk_args = EngineArgs { engine: Engine::Fast, backend: Some(backend), ..a.engine.clone() };
    let loaded = runtime::load(&vk_args)?;
    let tok = loaded.tok.clone();
    let text = if a.chat {
        if loaded.model_type.starts_with("gemma") {
            format!("<|turn>user\n{}<turn|>\n<|turn>model\n", a.prompt)
        } else {
            let think = if loaded.model_type.starts_with("qwen3") { "<think>\n\n</think>\n\n" } else { "" };
            format!("<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n{think}", a.prompt)
        }
    } else {
        a.prompt.clone()
    };
    let ids = encode(&tok, &text, &loaded.model_type)?;
    let mut vr = loaded.runner;
    let (vt, vl, vs) = run(&mut vr, &ids, a.tokens)?;
    let fmt = |hz: bool| if hz { "--hz" } else { "BF16" };
    println!("{api} {}: {} tokens in {vs:.2}s ({:.1} tok/s incl. logits readback)", fmt(vk_args.hz), vt.len(), vt.len() as f64 / vs);
    if a.both {
        let other = EngineArgs { hz: !vk_args.hz, ..vk_args.clone() };
        let mut r = runtime::load(&other)?.runner;
        let (ot, ol, _) = run(&mut r, &ids, a.tokens)?;
        let same = ot == vt && ol.iter().zip(&vl).all(|(x, y)| x.iter().zip(y).all(|(p, q)| p.to_bits() == q.to_bits()));
        println!("{api} {} vs {}: {} steps, tokens and logits bit-identical: {same}", fmt(other.hz), fmt(vk_args.hz), ot.len());
        if !same {
            bail!("BF16 and --hz logits differ");
        }
    }
    if a.both_kv {
        if let Runner::Vk(m) = &vr {
            println!("KVZ overflow pool: {:?} bytes", m.kvz_overflow_bytes()?);
        }
        // One engine at a time (big models).
        drop(vr);
        let other = EngineArgs { kvz: !vk_args.kvz, ..vk_args.clone() };
        let mut r = runtime::load(&other)?.runner;
        let (ot, ol, _) = run(&mut r, &ids, a.tokens)?;
        if let Runner::Vk(m) = &r {
            println!("KVZ overflow pool: {:?} bytes", m.kvz_overflow_bytes()?);
        }
        drop(r);
        let same = ot == vt && ol.iter().zip(&vl).all(|(x, y)| x.iter().zip(y).all(|(p, q)| p.to_bits() == q.to_bits()));
        let kv = |z: bool| if z { "KVZ" } else { "plain" };
        println!("{api} {} vs {} KV cache: {} steps, tokens and logits bit-identical: {same}", kv(other.kvz), kv(vk_args.kvz), ot.len());
        if !same {
            bail!("KVZ and plain KV cache logits differ");
        }
        vr = runtime::load(&vk_args)?.runner;
    }
    #[cfg(feature = "cuda")]
    if a.cuda {
        let ca = EngineArgs { backend: Some(Backend::Cuda), ..vk_args.clone() };
        drop(vr);
        let mut r = runtime::load(&ca)?.runner;
        let (ct, cl, _) = run(&mut r, &ids, a.tokens)?;
        let n = ct.iter().zip(&vt).take_while(|(x, y)| x == y).count();
        let (mut same, mut worst) = (0, 0.0f32);
        for (x, y) in cl.iter().zip(&vl).take(n) {
            same += x.iter().zip(y).all(|(p, q)| p.to_bits() == q.to_bits()) as usize;
            worst = worst.max(x.iter().zip(y).map(|(p, q)| (p - q).abs()).fold(0.0, f32::max));
        }
        println!(
            "cuda megakernel {}: greedy tokens identical for {n} of {} steps; logits bit-identical in {same} of them, max |diff| {worst:.4}",
            fmt(ca.hz),
            ct.len()
        );
        drop(r);
        vr = runtime::load(&vk_args)?.runner;
        let fl = forced(&mut vr, &ids, &ct)?;
        let (worst, ties, bad) = compare(&fl, &cl, &ct, false);
        println!(
            "{api} teacher-forced on the megakernel's tokens: max |logit diff| {worst:.4}, argmax differs at {ties} near-tie step(s) and {} other step(s)",
            bad.len()
        );
        if a.no_ref {
            ensure!(bad.is_empty() && worst <= a.max_diff, "{api} vs cuda megakernel: steps {bad:?}, max |diff| {worst:.4}");
            println!("PASS (vs the CUDA megakernel)");
            return Ok(());
        }
    }
    ensure!(!a.no_ref, "--no-ref needs --cuda (nothing to compare with)");
    let mut cr = runtime::load(&model_ref)?.runner;
    let (ct, cl, cs) = run(&mut cr, &ids, a.tokens)?;
    println!("candle reference ({}): {} tokens in {cs:.2}s", if model_ref.cpu { "cpu" } else { "cuda" }, ct.len());
    let greedy_same = vt.iter().zip(&ct).take_while(|(x, y)| x == y).count();
    println!("free-running greedy: identical for {greedy_same} of {} tokens", ct.len());
    // Teacher-forced on the reference tokens: every step comparable.
    let fl = forced(&mut vr, &ids, &ct)?;
    let (worst, ties, bad) = compare(&fl, &cl, &ct, true);
    println!("--- {api} (free-running) ---\n{}", tok.decode(&vt, false).map_err(anyhow::Error::msg)?);
    if greedy_same < ct.len() {
        println!("--- candle ---\n{}", tok.decode(&ct, false).map_err(anyhow::Error::msg)?);
    }
    println!(
        "teacher-forced over {} steps: max |logit diff| {worst:.4}, argmax differs at {} near-tie step(s) (ref margin <= diff) and {} other step(s)",
        ct.len(),
        ties,
        bad.len()
    );
    if !bad.is_empty() {
        bail!("argmax differs where the reference has a clear lead: steps {bad:?}");
    }
    if worst > a.max_diff {
        bail!("max |logit diff| {worst:.4} above --max-diff {}", a.max_diff);
    }
    println!("PASS");
    Ok(())
}
