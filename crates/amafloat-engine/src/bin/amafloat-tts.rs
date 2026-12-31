//! Text to speech with Qwen3-TTS: text in, .wav out.

use std::io::Read;
use std::path::PathBuf;

use amafloat_engine::tts::{self, Options, Request, Stats, Tts};
use anyhow::{Context, Result};
use clap::Parser;

#[derive(Parser)]
#[command(name = "amafloat-tts", version, about)]
struct Args {
    /// Model directory (Qwen3-TTS CustomVoice or VoiceDesign, with speech_tokenizer/).
    #[arg(long)]
    model: PathBuf,
    /// Weight files in place of the directory's: .amaf or .safetensors.
    #[arg(long, num_args = 1..)]
    weights: Vec<PathBuf>,
    /// What to say (default: standard input).
    #[arg(short, long)]
    text: Option<String>,
    /// Output file.
    #[arg(short, long, default_value = "speech.wav")]
    out: PathBuf,
    /// Speaker (--voices lists them).
    #[arg(long, default_value = "")]
    voice: String,
    #[arg(long, default_value = "auto")]
    language: String,
    /// How to say it, in plain words; for VoiceDesign, the voice itself.
    #[arg(long, default_value = "")]
    instruct: String,
    /// List the voices and languages and exit.
    #[arg(long)]
    voices: bool,
    /// Keep the weights Huffman-coded in VRAM.
    #[arg(long)]
    hz: bool,
    /// Prompt and audio frames that fit (default 4096).
    #[arg(long)]
    ctx: Option<usize>,
    /// Longest speech, in frames of 80 ms.
    #[arg(long, default_value_t = 4096)]
    max_frames: usize,
    /// 0: always the most likely code (default: the model's own setting).
    #[arg(long)]
    temperature: Option<f32>,
    #[arg(long, default_value_t = 0)]
    seed: u64,
    /// Run the audio decoder on the CPU.
    #[arg(long)]
    codec_cpu: bool,
    /// Also write the codes, one frame of 16 per line.
    #[arg(long)]
    codes: Option<PathBuf>,
    /// For comparisons: read codes from here instead of generating them, decode them, and write
    /// the prompt rows and every logit (f32) next to it as .rows and .logits.
    #[arg(long, value_name = "CODES")]
    replay: Option<PathBuf>,
}

fn main() -> Result<()> {
    let a = Args::parse();
    if a.voices {
        let c = tts::Config::from_file(&a.model.join("config.json"))?;
        println!("voices: {}\nlanguages: auto, {}", c.voices().join(", "), c.languages().join(", "));
        return Ok(());
    }
    let text = match a.text {
        Some(t) => t,
        None => {
            let mut s = String::new();
            std::io::stdin().read_to_string(&mut s)?;
            s
        }
    };
    let t0 = std::time::Instant::now();
    let mut m = Tts::load(&a.model, &Options { weights: a.weights, hz: a.hz, ctx: a.ctx, codec_cpu: a.codec_cpu })?;
    let (vram, host) = m.bytes();
    println!("load: {:.2} s, weights {} MiB in VRAM, embeddings {} MiB in RAM", t0.elapsed().as_secs_f64(), vram >> 20, host >> 20);
    let mut sampling = m.sampling.clone();
    for p in &mut sampling {
        p.seed = a.seed;
        if let Some(t) = a.temperature {
            p.temperature = t;
        }
    }
    let r = Request { text, voice: a.voice, language: a.language, instruct: a.instruct };
    let rate = m.rate();
    if let Some(path) = &a.replay {
        let frames = std::fs::read_to_string(path)?
            .lines()
            .map(|l| l.split_whitespace().map(str::parse).collect::<Result<Vec<u32>, _>>()?.try_into().map_err(|_| anyhow::anyhow!("16 codes a line")))
            .collect::<Result<Vec<tts::Frame>>>()?;
        let (rows, logits) = m.replay(&r, &frames)?;
        std::fs::write(path.with_extension("rows"), rows.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
        std::fs::write(path.with_extension("logits"), logits.iter().flatten().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
        let wav = m.decode(&frames)?;
        std::fs::write(path.with_extension("f32"), wav.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
        return Ok(());
    }
    let mut wav = Vec::new();
    let st: Stats = if let Some(path) = &a.codes {
        let mut st = Stats::default();
        let f = m.codes(&r, &sampling, a.max_frames, &mut st, |_, _| Ok(true))?;
        let lines: Vec<String> = f.iter().map(|f| f.map(|c| c.to_string()).join(" ")).collect();
        std::fs::write(path, lines.join("\n") + "\n")?;
        let t = std::time::Instant::now();
        wav = m.decode(&f)?;
        st.codec_secs = t.elapsed().as_secs_f64();
        st
    } else {
        m.speak(&r, &sampling, a.max_frames, 0, |x| {
            wav.extend(x);
            Ok(true)
        })?
    };
    let pcm = tts::pcm16(&wav);
    let mut out = tts::wav_header(rate, Some(pcm.len() as u32));
    out.extend(pcm);
    std::fs::write(&a.out, out).with_context(|| format!("write {}", a.out.display()))?;
    let secs = wav.len() as f64 / rate as f64;
    println!(
        "{}: {secs:.2} s of audio; prompt {} rows in {:.0} ms, {} frames at {:.1}/s, codec {:.0} ms: {:.2}x real time",
        a.out.display(),
        st.prompt,
        st.prompt_secs * 1e3,
        st.frames,
        st.frames as f64 / st.frame_secs,
        st.codec_secs * 1e3,
        secs / (st.prompt_secs + st.frame_secs + st.codec_secs)
    );
    Ok(())
}
