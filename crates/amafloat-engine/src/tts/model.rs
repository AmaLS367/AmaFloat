//! Qwen3-TTS on the CUDA megakernel.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use tokenizers::Tokenizer;

use super::codec::Decoder;
use super::host::Embeds;
use super::{CODES, Config, Frame, Request};
use crate::Arch;
use crate::fast::FastModel;
use crate::loader::{self, RawTensor};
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
}

/// Times of one `generate`.
#[derive(Clone, Copy, Debug, Default)]
pub struct Stats {
    pub prompt: usize,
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
    talker: FastModel,
    predictor: FastModel,
    embeds: Embeds,
    codec: Decoder,
    pad: Vec<f32>,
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
        let build = |c: &crate::llama::Config, ctx: usize, w: &HashMap<String, RawTensor>| -> Result<FastModel> {
            let mut m = FastModel::new(&Arch::Llama(c.clone()), o.hz, false, Some(ctx), w)?;
            m.enable_mega(None)?;
            Ok(m)
        };
        let talker = build(&cfg.talker, o.ctx.unwrap_or(crate::DEFAULT_CONTEXT), &tw).context("talker")?;
        let mut predictor = build(&cfg.predictor, 32, &pw).context("code predictor")?;
        predictor.add_heads(heads)?;
        let codec = Decoder::load(&dir.join("speech_tokenizer"), super::codec::device(o.codec_cpu)?)?;
        let pad = embeds.pad_row(cfg.text_pad)?;
        let g: serde_json::Value = std::fs::read(dir.join("generation_config.json")).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default();
        let params = |pre: &str| {
            let f = |k: &str, d: f64| g[format!("{pre}{k}")].as_f64().unwrap_or(d);
            SamplingParams { temperature: f("temperature", 0.9) as f32, top_k: f("top_k", 50.0) as usize, top_p: f("top_p", 1.0) as f32, ..Default::default() }
        };
        let first = SamplingParams { repetition_penalty: g["repetition_penalty"].as_f64().unwrap_or(1.05) as f32, ..params("") };
        let sampling = [first, params("subtalker_")];
        Ok(Self { cfg, tok, talker, predictor, embeds, codec, pad, sampling })
    }

    /// The audio of `frames`.
    pub fn decode(&self, frames: &[Frame]) -> Result<Vec<f32>> {
        self.codec.decode(frames)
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
    /// them so far, and stops the speech by returning false.
    pub fn codes(
        &mut self,
        r: &Request,
        sampling: &[SamplingParams; 2],
        max_frames: usize,
        st: &mut Stats,
        mut frame: impl FnMut(&Decoder, &[Frame]) -> Result<bool>,
    ) -> Result<Vec<Frame>> {
        let t0 = Instant::now();
        let encode = |s: &str| Ok(self.tok.encode(s, false).map_err(anyhow::Error::msg)?.get_ids().to_vec());
        let prompt = self.cfg.prompt(r, encode)?;
        ensure!(prompt.len() < self.talker.context(), "the text takes {} positions of the context of {}", prompt.len(), self.talker.context());
        let max = max_frames.min(self.talker.context() - prompt.len());
        let rows = self.embeds.prompt(&prompt)?;
        self.talker.reset()?;
        self.talker.feed_rows(&rows)?;
        st.prompt = prompt.len();
        st.prompt_secs = t0.elapsed().as_secs_f64();
        let mut first = Sampler::new(sampling[0].clone(), &[]);
        // (A generator of its own: with the same seed both would draw the same numbers.)
        let mut rest = Sampler::new(SamplingParams { seed: sampling[1].seed ^ 0x5bd1_e995_9d1b_58d3, ..sampling[1].clone() }, &[]);
        let mut frames: Vec<Frame> = Vec::new();
        let (eos, codes) = (self.cfg.eos as usize, self.cfg.predictor.vocab_size);
        while frames.len() < max {
            let t = Instant::now();
            // Only codes and, after two frames, the end: no other control tokens.
            let mut l = self.talker.logits()?;
            for (i, x) in l.iter_mut().enumerate().skip(codes) {
                if i != eos || frames.len() < 2 {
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
                self.talker.feed_rows(&self.embeds.frame(&f, &self.pad)?)?;
            }
            st.frame_secs += t.elapsed().as_secs_f64();
            if !frame(&self.codec, &frames)? {
                break;
            }
        }
        st.frames = frames.len();
        Ok(frames)
    }

    /// The prompt's input rows (BF16), and the logits of every code when the speech is `frames`:
    /// 16 vectors per frame, unchanged by sampling settings. For comparisons with other
    /// implementations.
    pub fn replay(&mut self, r: &Request, frames: &[Frame]) -> Result<(Vec<u16>, Vec<Vec<f32>>)> {
        let encode = |s: &str| Ok(self.tok.encode(s, false).map_err(anyhow::Error::msg)?.get_ids().to_vec());
        let rows = self.embeds.prompt(&self.cfg.prompt(r, encode)?)?;
        self.talker.reset()?;
        self.talker.feed_rows(&rows)?;
        let mut out = Vec::with_capacity(frames.len() * CODES);
        for f in frames {
            out.push(self.talker.logits()?);
            self.predictor.reset()?;
            let mut row = self.embeds.predictor_start(&self.talker.hidden()?, f[0])?;
            for i in 1..CODES {
                self.predictor.set_head(i - 1)?;
                self.predictor.feed_rows(&row)?;
                out.push(self.predictor.logits()?);
                row = self.embeds.predictor_row(i, f[i])?;
            }
            self.talker.feed_rows(&self.embeds.frame(f, &self.pad)?)?;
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
        let (mut done, mut codec_secs, mut first_audio, mut go) = (0, 0.0, 0.0, true);
        let mut send = |d: &Decoder, f: &[Frame], done: &mut usize| -> Result<bool> {
            let t = Instant::now();
            let wav = if *done == 0 { d.decode(f)? } else { d.decode_from(f, *done)? };
            *done = f.len();
            codec_secs += t.elapsed().as_secs_f64();
            if first_audio == 0.0 {
                first_audio = t0.elapsed().as_secs_f64();
            }
            audio(wav)
        };
        let frames = self.codes(r, sampling, max_frames, &mut st, |d, f| {
            let due = if done == 0 { (piece / 3).max(1) } else { piece };
            if piece > 0 && f.len() - done >= due {
                go = send(d, f, &mut done)?;
            }
            Ok(go)
        })?;
        if go && done < frames.len() {
            send(&self.codec, &frames, &mut done)?;
        }
        st.codec_secs = codec_secs;
        st.first_audio = first_audio;
        Ok(st)
    }
}
