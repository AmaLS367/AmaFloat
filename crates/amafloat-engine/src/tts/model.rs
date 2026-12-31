//! Qwen3-TTS on the GPU: CUDA or Vulkan.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use tokenizers::Tokenizer;

use super::codec::{Decoder, Place};
use super::dec::{Dec, Gpu};
use super::host::Embeds;
use super::voice::{Cloner, Voice};
use super::{CODES, Config, Frame, Prompt, Request};
use crate::loader::{self, RawTensor};
use crate::runtime::Backend;
use crate::sampling::{Sampler, SamplingParams};

/// How to load a model.
#[derive(Clone, Debug, Default)]
pub struct Options {
    /// Weight files in place of the directory's (.amaf or .safetensors).
    pub weights: Vec<PathBuf>,
    /// Huffman-coded weights in VRAM.
    pub hz: bool,
    /// Prompt and audio frames that fit (default 4096: more than 5 minutes).
    pub ctx: Option<usize>,
    /// The codec on the CPU.
    pub codec_cpu: bool,
    /// Default: CUDA in a build with it, else Vulkan.
    pub backend: Option<Backend>,
    /// Vulkan device index (default: the first discrete GPU, or AMAF_VK_DEVICE).
    pub device: Option<usize>,
}

/// Times of one `generate`.
#[derive(Clone, Copy, Debug, Default)]
pub struct Stats {
    pub prompt: usize,
    /// Frames of the recording before the speech.
    pub sample: usize,
    pub frames: usize,
    /// Seconds: prompt, frames (talker and predictor), codec, and up to the first audio.
    pub prompt_secs: f64,
    pub frame_secs: f64,
    pub codec_secs: f64,
    pub first_audio: f64,
}

pub struct Tts {
    pub cfg: Config,
    tok: Tokenizer,
    talker: Dec,
    predictor: Dec,
    embeds: Embeds,
    codec: Decoder,
    pad: Vec<f32>,
    /// The encoders of a Base model, and the last recording with its voice.
    cloner: Option<Cloner>,
    last: Option<(Arc<Vec<f32>>, Arc<Voice>)>,
    /// The model's own sampling settings (generation_config.json): first codes, the others.
    pub sampling: [SamplingParams; 2],
}

/// A decoder of the checkpoint under the names of a Qwen3 model.
fn decoder(w: &mut HashMap<String, RawTensor>, layers: &str, head: &str) -> Result<HashMap<String, RawTensor>> {
    let names: Vec<String> = w.keys().filter(|n| n.starts_with(layers) && !n.contains("_embedding.")).cloned().collect();
    let mut out: HashMap<String, RawTensor> = names.into_iter().map(|n| (format!("model.{}", &n[layers.len()..]), w.remove(&n).unwrap())).collect();
    out.insert("lm_head.weight".into(), w.remove(head).with_context(|| format!("missing tensor {head}"))?);
    Ok(out)
}

fn open(o: &Options) -> Result<Gpu> {
    match o.backend.unwrap_or_else(Backend::default_for_build) {
        #[cfg(feature = "cuda")]
        Backend::Cuda => Ok(Gpu::Cuda),
        #[cfg(feature = "gpu")]
        Backend::Vulkan => Ok(Gpu::Vk(std::rc::Rc::new(amafloat_gpu::device::Gpu::new(amafloat_gpu::device::Api::Vulkan, o.device)?))),
        b => anyhow::bail!("text to speech: no {b:?} in this build (it runs on CUDA and Vulkan)"),
    }
}

/// The codec's place beside the decoders on `gpu`.
fn codec_place(gpu: &Gpu, cpu: bool) -> Result<Place> {
    Ok(match gpu {
        _ if cpu => Place::Candle(candle_core::Device::Cpu),
        #[cfg(feature = "cuda")]
        Gpu::Cuda => Place::Candle(candle_core::Device::new_cuda(0)?),
        #[cfg(feature = "gpu")]
        Gpu::Vk(g) if super::convs::supported(g) => Place::Gpu(g.clone()),
        #[cfg(feature = "gpu")]
        Gpu::Vk(_) => Place::Candle(candle_core::Device::Cpu),
    })
}

impl Tts {
    pub fn load(dir: &Path, o: &Options) -> Result<Self> {
        let cfg = Config::from_file(&dir.join("config.json"))?;
        let tok = super::tokenizer(dir)?;
        let files = if o.weights.is_empty() {
            crate::runtime::expand_weights(&[dir.to_path_buf()]).or_else(|_| amafloat_core::safetensors::find_files(dir))?
        } else {
            crate::runtime::expand_weights(&o.weights)?
        };
        let mut w = loader::load_raw(&files, "talker.")?;
        let embeds = Embeds::new(&w, cfg.text_hidden, cfg.talker.hidden_size)?;
        let pw = decoder(&mut w, "talker.code_predictor.model.", "talker.code_predictor.lm_head.0.weight")?;
        let heads = (1..CODES - 1)
            .map(|i| {
                let n = format!("talker.code_predictor.lm_head.{i}.weight");
                w.get(&n).with_context(|| format!("missing tensor {n}"))?.bf16()
            })
            .collect::<Result<Vec<_>>>()?;
        let tw = decoder(&mut w, "talker.model.", "talker.codec_head.weight")?;
        let gpu = open(o)?;
        let talker = Dec::new(&gpu, &cfg.talker, o.hz, o.ctx.unwrap_or(crate::DEFAULT_CONTEXT), &tw).context("talker")?;
        let mut predictor = Dec::new(&gpu, &cfg.predictor, o.hz, 32, &pw).context("code predictor")?;
        predictor.add_heads(heads)?;
        let cloner = if cfg.kind == "base" { Some(Cloner::load(&files, &dir.join("speech_tokenizer"))?) } else { None };
        let codec = Decoder::load(&dir.join("speech_tokenizer"), codec_place(&gpu, o.codec_cpu)?)?;
        let pad = embeds.text(cfg.text_pad)?;
        let g: serde_json::Value = std::fs::read(dir.join("generation_config.json")).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default();
        let params = |pre: &str| {
            let f = |k: &str, d: f64| g[format!("{pre}{k}")].as_f64().unwrap_or(d);
            SamplingParams { temperature: f("temperature", 0.9) as f32, top_k: f("top_k", 50.0) as usize, top_p: f("top_p", 1.0) as f32, ..Default::default() }
        };
        let first = SamplingParams { repetition_penalty: g["repetition_penalty"].as_f64().unwrap_or(1.05) as f32, ..params("") };
        let sampling = [first, params("subtalker_")];
        Ok(Self { cfg, tok, talker, predictor, embeds, codec, pad, cloner, last: None, sampling })
    }

    /// The audio of `frames` without that of the first `skip` (the recording).
    pub fn decode(&self, frames: &[Frame], skip: usize) -> Result<Vec<f32>> {
        Ok(self.codec.decode(frames)?.split_off(skip * self.codec.hop))
    }

    /// The voice of the recording in `r`; the last one is kept.
    pub fn voice(&mut self, r: &Request) -> Result<Option<Arc<Voice>>> {
        let (Some(s), Some(c)) = (&r.sample, &self.cloner) else { return Ok(None) };
        let known = !s.text.trim().is_empty();
        if let Some((a, v)) = &self.last
            && *a == s.audio
            && (!known || !v.frames.is_empty())
        {
            return Ok(Some(v.clone()));
        }
        let v = Arc::new(c.voice(&s.audio, known).context("reference recording")?);
        self.last = Some((s.audio.clone(), v.clone()));
        Ok(Some(v))
    }

    /// The prompt of `r`, its input rows and the recording's frames (if its text is known).
    fn start(&mut self, r: &Request) -> Result<(Prompt, Vec<u16>, Vec<Frame>)> {
        let encode = |s: &str| Ok(self.tok.encode(s, false).map_err(anyhow::Error::msg)?.get_ids().to_vec());
        let p = self.cfg.prompt(r, encode)?;
        ensure!(p.rows.len() < self.talker.context(), "the text takes {} positions of the context of {}", p.rows.len(), self.talker.context());
        let v = self.voice(r)?;
        let rows = self.embeds.prompt(&p.rows, v.as_deref())?;
        let known = r.sample.as_ref().is_some_and(|s| !s.text.trim().is_empty());
        Ok((p, rows, v.filter(|_| known).map_or(Vec::new(), |v| v.frames.clone())))
    }

    /// The talker's input row after frame `i` of the speech.
    fn next_row(&self, p: &Prompt, i: usize, f: &Frame) -> Result<Vec<u16>> {
        match p.rest.get(i) {
            Some(&t) => self.embeds.frame(f, &self.embeds.text(t)?),
            None => self.embeds.frame(f, &self.pad),
        }
    }

    /// Samples per second.
    pub fn rate(&self) -> u32 {
        self.codec.rate
    }

    /// VRAM of the two decoders' weights, host RAM of the embeddings.
    pub fn bytes(&self) -> (usize, usize) {
        (self.talker.weight_bytes() + self.predictor.weight_bytes(), self.embeds.bytes())
    }

    /// The codes for `r`. `sampling`: as `self.sampling`; `frame` gets each new frame and all of
    /// them so far, and stops the speech by returning false. Before the speech come the frames of
    /// the recording to clone, `st.sample` of them.
    pub fn codes(
        &mut self,
        r: &Request,
        sampling: &[SamplingParams; 2],
        max_frames: usize,
        st: &mut Stats,
        mut frame: impl FnMut(&Decoder, &[Frame]) -> Result<bool>,
    ) -> Result<Vec<Frame>> {
        let t0 = Instant::now();
        let (prompt, rows, mut frames) = self.start(r)?;
        let skip = frames.len();
        st.sample = skip;
        let max = skip + max_frames.min(self.talker.context() - prompt.rows.len());
        self.talker.reset()?;
        self.talker.feed_rows(&rows)?;
        st.prompt = prompt.rows.len();
        st.prompt_secs = t0.elapsed().as_secs_f64();
        let mut first = Sampler::new(sampling[0].clone(), &[]);
        // (A generator of its own: with the same seed both would draw the same numbers.)
        let mut rest = Sampler::new(SamplingParams { seed: sampling[1].seed ^ 0x5bd1_e995_9d1b_58d3, ..sampling[1].clone() }, &[]);
        let (eos, codes) = (self.cfg.eos as usize, self.cfg.predictor.vocab_size);
        while frames.len() < max {
            let t = Instant::now();
            // Only codes and, after two frames, the end: no other control tokens.
            let mut l = self.talker.logits()?;
            for (i, x) in l.iter_mut().enumerate().skip(codes) {
                if i != eos || frames.len() < skip + 2 {
                    *x = f32::NEG_INFINITY;
                }
            }
            let c0 = first.sample(&mut l);
            if c0 as usize == eos {
                break;
            }
            first.accept(c0);
            let mut f: Frame = [0; CODES];
            f[0] = c0;
            self.predictor.reset()?;
            let mut row = self.embeds.predictor_start(&self.talker.hidden()?, c0)?;
            for i in 1..CODES {
                self.predictor.set_head(i - 1)?;
                let best = self.predictor.feed_rows(&row)?;
                f[i] = if rest.is_greedy() { best } else { rest.sample(&mut self.predictor.logits()?) };
                if i + 1 < CODES {
                    row = self.embeds.predictor_row(i, f[i])?;
                }
            }
            frames.push(f);
            if frames.len() < max {
                self.talker.feed_rows(&self.next_row(&prompt, frames.len() - skip - 1, &f)?)?;
            }
            st.frame_secs += t.elapsed().as_secs_f64();
            if !frame(&self.codec, &frames)? {
                break;
            }
        }
        st.frames = frames.len() - skip;
        Ok(frames)
    }

    /// The prompt's input rows (BF16), and the logits of every code when the speech is `frames`:
    /// 16 vectors per frame, unchanged by sampling settings. For comparisons with other
    /// implementations.
    pub fn replay(&mut self, r: &Request, frames: &[Frame]) -> Result<(Vec<u16>, Vec<Vec<f32>>)> {
        let (prompt, rows, _) = self.start(r)?;
        self.talker.reset()?;
        self.talker.feed_rows(&rows)?;
        let mut out = Vec::with_capacity(frames.len() * CODES);
        for (n, f) in frames.iter().enumerate() {
            out.push(self.talker.logits()?);
            self.predictor.reset()?;
            let mut row = self.embeds.predictor_start(&self.talker.hidden()?, f[0])?;
            for i in 1..CODES {
                self.predictor.set_head(i - 1)?;
                self.predictor.feed_rows(&row)?;
                out.push(self.predictor.logits()?);
                row = self.embeds.predictor_row(i, f[i])?;
            }
            self.talker.feed_rows(&self.next_row(&prompt, n, f)?)?;
        }
        Ok((rows, out))
    }

    /// Speak `r`: `audio` gets the samples in pieces of `piece` frames (the first after a third
    /// of that; 0: all at once, decoded like the reference) and stops the speech by returning false.
    pub fn speak(
        &mut self,
        r: &Request,
        sampling: &[SamplingParams; 2],
        max_frames: usize,
        piece: usize,
        mut audio: impl FnMut(Vec<f32>) -> Result<bool>,
    ) -> Result<Stats> {
        let t0 = Instant::now();
        let mut st = Stats::default();
        let (mut done, mut codec_secs, mut first_audio, mut go) = (None, 0.0, 0.0, true);
        // `at`: the frames whose audio is out (or is the recording's).
        let mut send = |d: &Decoder, f: &[Frame], at: usize| -> Result<bool> {
            let t = Instant::now();
            // All at once: with everything before it, like the reference.
            let wav = if piece == 0 { d.decode(f)?.split_off(at * d.hop) } else { d.decode_from(f, at)? };
            codec_secs += t.elapsed().as_secs_f64();
            if first_audio == 0.0 {
                first_audio = t0.elapsed().as_secs_f64();
            }
            audio(wav)
        };
        let mut sample = None;
        let frames = self.codes(r, sampling, max_frames, &mut st, |d, f| {
            // (The first call comes with the first frame of the speech.)
            let skip = *sample.get_or_insert(f.len() - 1);
            let due = if done.is_none() { (piece / 3).max(1) } else { piece };
            let at = done.unwrap_or(skip);
            if piece > 0 && f.len() - at >= due {
                go = send(d, f, at)?;
                done = Some(f.len());
            }
            Ok(go)
        })?;
        let at = done.unwrap_or(st.sample);
        if go && at < frames.len() {
            send(&self.codec, &frames, at)?;
        }
        st.codec_secs = codec_secs;
        st.first_audio = first_audio;
        Ok(st)
    }
}
