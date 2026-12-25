//! Compare a Dory 2.0 engine's logits with a reference file: raw f32 `[tokens][vocab]`, one
//! row per position, as dumped from llama.cpp.

use std::path::PathBuf;

use amafloat_engine::runtime::{self, EngineArgs};
use anyhow::{Result, ensure};
use clap::Parser;

#[derive(Parser)]
struct Args {
    #[command(flatten)]
    engine: EngineArgs,
    /// Reference logits.
    #[arg(long)]
    reference: PathBuf,
    /// The reference's token ids.
    #[arg(long, value_delimiter = ',')]
    ids: Vec<u32>,
    /// Feed the first N tokens as one prompt (batched prefill), check from there.
    #[arg(long, default_value_t = 1)]
    prefill: usize,
    /// Write the engine's logits of the checked positions here.
    #[arg(long)]
    dump: Option<PathBuf>,
}

fn main() -> Result<()> {
    let a = Args::parse();
    let bytes = std::fs::read(&a.reference)?;
    let rf: Vec<f32> = bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
    ensure!(!a.ids.is_empty() && rf.len().is_multiple_of(a.ids.len()) && (1..=a.ids.len()).contains(&a.prefill), "reference and ids do not match");
    let vocab = rf.len() / a.ids.len();
    let mut m = runtime::load(&a.engine)?.runner;
    let (mut worst, mut top1, mut kl_sum, mut n, mut dump) = (0f64, 0, 0f64, 0, Vec::new());
    for i in a.prefill - 1..a.ids.len() {
        let next = m.feed(if n == 0 { &a.ids[..=i] } else { &a.ids[i..=i] })?;
        let (l, r) = (m.logits()?, &rf[i * vocab..(i + 1) * vocab]);
        ensure!(l.len() == vocab, "{} logits, reference {vocab}", l.len());
        let rms = (l.iter().zip(r).map(|(a, b)| ((a - b) as f64).powi(2)).sum::<f64>() / r.iter().map(|b| (*b as f64).powi(2)).sum::<f64>()).sqrt();
        let best = (0..vocab).fold(0, |b, j| if r[j] > r[b] { j } else { b });
        let lse = |v: &[f32]| {
            let m = v.iter().copied().fold(f32::MIN, f32::max) as f64;
            m + v.iter().map(|&x| (x as f64 - m).exp()).sum::<f64>().ln()
        };
        let (zl, zr) = (lse(&l), lse(r));
        let kl: f64 = l.iter().zip(r).map(|(&a, &b)| (b as f64 - zr).exp() * ((b as f64 - zr) - (a as f64 - zl))).sum();
        println!("pos {i:3}: relative error {rms:.2e}, KL {kl:.2e}, next {next} (reference {best})");
        worst = worst.max(rms);
        kl_sum += kl;
        top1 += usize::from(next as usize == best);
        n += 1;
        dump.extend(l.iter().flat_map(|x| x.to_le_bytes()));
    }
    println!("{n} positions: worst relative error {worst:.2e}, mean KL {:.2e}, same next token {top1}/{n}", kl_sum / n as f64);
    if let Some(p) = a.dump {
        std::fs::write(p, dump)?;
    }
    Ok(())
}
