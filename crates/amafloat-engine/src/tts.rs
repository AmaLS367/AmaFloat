//! Text to speech: Qwen3-TTS (12 Hz tokenizer; the CustomVoice and VoiceDesign models).
//!
//! Two decoders run in the megakernel: the talker (Qwen3 layers) writes the first code of each
//! 80 ms frame, the code predictor (5 more layers, a head per code) the other 15. Their inputs
//! are sums of embeddings, made on the host (`host`), so the text embedding, a third of the
//! small model, takes no VRAM. `codec` turns the codes into 24 kHz audio.

pub mod codec;
pub mod host;
#[cfg(feature = "cuda")]
mod model;
#[cfg(feature = "cuda")]
pub use model::{Options, Stats, Tts};

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result, ensure};
use serde_json::Value;

/// Codes per frame.
pub const CODES: usize = 16;
/// One frame of audio.
pub type Frame = [u32; CODES];

/// What to say and how.
#[derive(Clone, Debug, Default)]
pub struct Request {
    pub text: String,
    /// A speaker of a CustomVoice model (empty: its first by name); not for VoiceDesign.
    pub voice: String,
    /// `english`, `russian`, ... or empty / `auto`.
    pub language: String,
    /// Style, or for VoiceDesign the voice, in plain words.
    pub instruct: String,
}

/// config.json of a Qwen3-TTS model.
pub struct Config {
    /// The talker and the code predictor as Qwen3 decoders.
    pub talker: crate::llama::Config,
    pub predictor: crate::llama::Config,
    /// Width of the text embedding.
    pub text_hidden: usize,
    /// `custom_voice` or `voice_design`.
    pub kind: String,
    /// The 0.6B models were not trained on instructions.
    pub instruct: bool,
    voices: HashMap<String, u32>,
    dialects: HashMap<String, String>,
    languages: HashMap<String, u32>,
    pub eos: u32,
    bos: u32,
    pad: u32,
    think: u32,
    nothink: u32,
    think_bos: u32,
    think_eos: u32,
    text_bos: u32,
    text_eos: u32,
    text_pad: u32,
}

/// Whether config.json describes a Qwen3-TTS model.
pub fn is_tts(dir: &Path) -> bool {
    let v = std::fs::read(dir.join("config.json")).ok().and_then(|b| serde_json::from_slice::<Value>(&b).ok());
    v.is_some_and(|v| v["model_type"] == "qwen3_tts")
}

impl Config {
    pub fn from_file(path: &Path) -> Result<Self> {
        let v: Value = serde_json::from_slice(&std::fs::read(path).with_context(|| format!("read {}", path.display()))?).context("parse config.json")?;
        Self::from_value(&v)
    }

    fn from_value(v: &Value) -> Result<Self> {
        ensure!(v["model_type"] == "qwen3_tts", "model_type {} is not qwen3_tts", v["model_type"]);
        ensure!(v["tokenizer_type"] == "qwen3_tts_tokenizer_12hz", "speech tokenizer {} is not supported (12 Hz only)", v["tokenizer_type"]);
        let kind = v["tts_model_type"].as_str().unwrap_or_default().to_string();
        ensure!(matches!(kind.as_str(), "custom_voice" | "voice_design"), "Qwen3-TTS {kind:?}: only the CustomVoice and VoiceDesign models so far");
        let t = &v["talker_config"];
        // The three position axes of its M-RoPE are equal without images: plain RoPE.
        let decoder = |c: &Value| -> Result<crate::llama::Config> {
            let mut c = c.clone();
            let o = c.as_object_mut().context("decoder config")?;
            o.insert("model_type".into(), "qwen3".into());
            o.insert("tie_word_embeddings".into(), false.into());
            o.remove("rope_scaling");
            let mut c = crate::llama::Config::from_value(Value::Object(o.clone()))?;
            c.rows_input = true;
            Ok(c)
        };
        ensure!(t["num_code_groups"] == CODES, "{} codes per frame, expected {CODES}", t["num_code_groups"]);
        let id = |v: &Value, k: &str| v[k].as_u64().map(|x| x as u32).with_context(|| format!("config.json: {k}"));
        let ids = |v: &Value| -> HashMap<String, u32> {
            v.as_object().into_iter().flatten().filter_map(|(k, x)| Some((k.to_lowercase(), x.as_u64()? as u32))).collect()
        };
        Ok(Self {
            talker: decoder(t).context("talker")?,
            predictor: decoder(&t["code_predictor_config"]).context("code predictor")?,
            text_hidden: id(t, "text_hidden_size")? as usize,
            instruct: v["tts_model_size"] != "0b6",
            kind,
            voices: ids(&t["spk_id"]),
            dialects: t["spk_is_dialect"].as_object().into_iter().flatten().filter_map(|(k, x)| Some((k.to_lowercase(), x.as_str()?.to_string()))).collect(),
            languages: ids(&t["codec_language_id"]),
            eos: id(t, "codec_eos_token_id")?,
            bos: id(t, "codec_bos_id")?,
            pad: id(t, "codec_pad_id")?,
            think: id(t, "codec_think_id")?,
            nothink: id(t, "codec_nothink_id")?,
            think_bos: id(t, "codec_think_bos_id")?,
            think_eos: id(t, "codec_think_eos_id")?,
            text_bos: id(v, "tts_bos_token_id")?,
            text_eos: id(v, "tts_eos_token_id")?,
            text_pad: id(v, "tts_pad_token_id")?,
        })
    }

    /// The speakers, sorted.
    pub fn voices(&self) -> Vec<&str> {
        let mut v: Vec<&str> = self.voices.keys().map(String::as_str).collect();
        v.sort_unstable();
        v
    }

    /// The languages, sorted (dialects come with their speakers).
    pub fn languages(&self) -> Vec<&str> {
        let mut v: Vec<&str> = self.languages.keys().map(String::as_str).filter(|l| !l.contains("dialect")).collect();
        v.sort_unstable();
        v
    }

    /// The prompt as (text token, codec token) pairs, a row being the sum of their embeddings.
    /// `encode`: the text tokenizer. All the text comes first, as the reference does by default.
    pub fn prompt(&self, r: &Request, encode: impl Fn(&str) -> Result<Vec<u32>>) -> Result<Vec<(Option<u32>, Option<u32>)>> {
        ensure!(!r.text.trim().is_empty(), "no text to speak");
        let (voice, lang) = (r.voice.to_lowercase(), r.language.to_lowercase());
        let speaker = if self.kind == "custom_voice" {
            let v = if voice.is_empty() { self.voices().first().context("the model has no speakers")?.to_string() } else { voice };
            Some((*self.voices.get(&v).with_context(|| format!("no voice {v:?}: the model has {}", self.voices().join(", ")))?, v))
        } else {
            ensure!(voice.is_empty(), "a VoiceDesign model has no named voices: describe the voice in the instructions");
            None
        };
        ensure!(r.instruct.is_empty() || self.instruct, "the 0.6B models do not take instructions");
        let auto = lang.is_empty() || lang == "auto";
        let mut language = if auto {
            None
        } else {
            ensure!(self.languages().contains(&lang.as_str()), "no language {lang:?}: the model has auto, {}", self.languages().join(", "));
            Some(self.languages[&lang])
        };
        if (auto || lang == "chinese")
            && let Some(d) = speaker.as_ref().and_then(|(_, v)| self.dialects.get(v))
        {
            language = Some(*self.languages.get(d).with_context(|| format!("no dialect {d}"))?);
        }

        let mut p: Vec<(Option<u32>, Option<u32>)> = Vec::new();
        if !r.instruct.is_empty() {
            p.extend(encode(&format!("<|im_start|>user\n{}<|im_end|>\n", r.instruct))?.into_iter().map(|t| (Some(t), None)));
        }
        p.extend(encode("<|im_start|>assistant\n")?.into_iter().map(|t| (Some(t), None)));
        let mut tags = match language {
            Some(l) => vec![self.think, self.think_bos, l, self.think_eos],
            None => vec![self.nothink, self.think_bos, self.think_eos],
        };
        tags.extend(speaker.map(|s| s.0));
        p.extend(tags.into_iter().map(|c| (Some(self.text_pad), Some(c))));
        p.push((Some(self.text_bos), Some(self.pad)));
        p.extend(encode(&r.text)?.into_iter().chain([self.text_eos]).map(|t| (Some(t), Some(self.pad))));
        p.push((Some(self.text_pad), Some(self.bos)));
        Ok(p)
    }
}

/// The text tokenizer: tokenizer.json, or Qwen's vocab.json + merges.txt (what the TTS
/// repositories have).
pub fn tokenizer(dir: &Path) -> Result<tokenizers::Tokenizer> {
    use tokenizers::models::bpe::BPE;
    use tokenizers::pre_tokenizers::{PreTokenizerWrapper, byte_level::ByteLevel, sequence::Sequence, split::Split, split::SplitPattern};
    use tokenizers::{AddedToken, SplitDelimiterBehavior, Tokenizer};
    let err = anyhow::Error::msg::<tokenizers::Error>;
    let json = dir.join("tokenizer.json");
    if json.exists() {
        return Tokenizer::from_file(json).map_err(err);
    }
    let file = |n: &str| dir.join(n).to_str().map(str::to_string).with_context(|| format!("path of {n}"));
    let bpe = BPE::from_file(&file("vocab.json")?, &file("merges.txt")?).build().map_err(err).context("vocab.json / merges.txt")?;
    let mut t = Tokenizer::new(bpe);
    let re = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
    let split = Split::new(SplitPattern::Regex(re.into()), SplitDelimiterBehavior::Isolated, false).map_err(err)?;
    let bytes = ByteLevel::new(false, false, false);
    t.with_normalizer(Some(tokenizers::normalizers::unicode::NFC)).map_err(err)?;
    t.with_pre_tokenizer(Some(Sequence::new(vec![PreTokenizerWrapper::Split(split), PreTokenizerWrapper::ByteLevel(bytes)])));
    t.with_decoder(Some(bytes));
    let v: Value = serde_json::from_slice(&std::fs::read(dir.join("tokenizer_config.json")).context("tokenizer_config.json")?)?;
    let mut added: Vec<(u32, &Value)> =
        v["added_tokens_decoder"].as_object().context("added_tokens_decoder")?.iter().filter_map(|(k, x)| Some((k.parse().ok()?, x))).collect();
    added.sort_by_key(|a| a.0);
    for (id, x) in added {
        let s = x["content"].as_str().context("added token")?;
        let tok = AddedToken::from(s, x["special"].as_bool().unwrap_or(false)).normalized(false);
        t.add_tokens([tok]).map_err(err)?;
        ensure!(t.token_to_id(s) == Some(id), "added token {s:?}: id {:?}, expected {id}", t.token_to_id(s));
    }
    Ok(t)
}

/// 16-bit samples.
pub fn pcm16(wav: &[f32]) -> Vec<u8> {
    wav.iter().flat_map(|x| ((x.clamp(-1.0, 1.0) * 32767.0).round() as i16).to_le_bytes()).collect()
}

/// A mono 16-bit .wav header for `bytes` of samples (None: a stream of unknown length).
pub fn wav_header(rate: u32, bytes: Option<u32>) -> Vec<u8> {
    let n = bytes.unwrap_or(u32::MAX - 36);
    let mut h = Vec::with_capacity(44);
    h.extend(b"RIFF");
    h.extend((n + 36).to_le_bytes());
    h.extend(b"WAVEfmt ");
    h.extend(16u32.to_le_bytes());
    h.extend(1u16.to_le_bytes()); // PCM
    h.extend(1u16.to_le_bytes()); // mono
    h.extend(rate.to_le_bytes());
    h.extend((rate * 2).to_le_bytes());
    h.extend(2u16.to_le_bytes());
    h.extend(16u16.to_le_bytes());
    h.extend(b"data");
    h.extend(n.to_le_bytes());
    h
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn config(kind: &str, size: &str) -> Config {
        let dec = json!({
            "hidden_size": 1024, "intermediate_size": 3072, "num_hidden_layers": 5, "num_attention_heads": 16,
            "num_key_value_heads": 8, "head_dim": 128, "rms_norm_eps": 1e-6, "vocab_size": 2048, "rope_theta": 1e6,
            "rope_scaling": {"type": "default", "mrope_section": [24, 20, 20]},
        });
        let mut t = dec.clone();
        for (k, x) in json!({
            "code_predictor_config": dec, "num_code_groups": 16, "text_hidden_size": 2048,
            "spk_id": {"Ryan": 11, "eric": 12}, "spk_is_dialect": {"Ryan": false, "eric": "sichuan_dialect"},
            "codec_language_id": {"english": 21, "chinese": 22, "sichuan_dialect": 23},
            "codec_eos_token_id": 1, "codec_bos_id": 2, "codec_pad_id": 3, "codec_think_id": 4, "codec_nothink_id": 5,
            "codec_think_bos_id": 6, "codec_think_eos_id": 7,
        })
        .as_object()
        .unwrap()
        {
            t[k] = x.clone();
        }
        Config::from_value(&json!({
            "model_type": "qwen3_tts", "tokenizer_type": "qwen3_tts_tokenizer_12hz", "tts_model_type": kind, "tts_model_size": size,
            "talker_config": t, "tts_bos_token_id": 101, "tts_eos_token_id": 102, "tts_pad_token_id": 103,
        }))
        .unwrap()
    }

    fn enc(s: &str) -> Result<Vec<u32>> {
        Ok(s.split_whitespace().map(|w| 1000 + w.len() as u32).collect())
    }

    #[test]
    fn prompt_layout() {
        let c = config("custom_voice", "0b6");
        let r = Request { text: "hi all".into(), voice: "RYAN".into(), language: "English".into(), ..Default::default() };
        let codec: Vec<_> = c.prompt(&r, enc).unwrap().into_iter().map(|p| p.1).collect();
        assert_eq!(codec, [None, Some(4), Some(6), Some(21), Some(7), Some(11), Some(3), Some(3), Some(3), Some(3), Some(2)]);
        let text: Vec<_> = c.prompt(&r, enc).unwrap().into_iter().skip(1).map(|p| p.0.unwrap()).collect();
        assert_eq!(text, [103, 103, 103, 103, 103, 101, 1002, 1003, 102, 103]);
        // A dialect speaker brings the dialect, unless another language is asked for.
        let of = |lang: &str| c.prompt(&Request { voice: "eric".into(), language: lang.into(), ..r.clone() }, enc).unwrap()[3].1;
        assert_eq!((of(""), of("chinese"), of("english")), (Some(23), Some(23), Some(21)));
        let bad = |r: Request| c.prompt(&r, enc).unwrap_err().to_string();
        assert!(bad(Request { voice: "bob".into(), ..r.clone() }).contains("eric, ryan"));
        assert!(bad(Request { language: "sichuan_dialect".into(), ..r.clone() }).contains("chinese, english"));
        assert!(bad(Request { instruct: "sad".into(), ..r.clone() }).contains("0.6B"));
        assert!(bad(Request { text: " ".into(), ..r }).contains("no text"));
    }

    #[test]
    fn voice_design_prompt() {
        let c = config("voice_design", "1b7");
        let r = Request { text: "hi".into(), instruct: "a calm voice".into(), ..Default::default() };
        let p = c.prompt(&r, enc).unwrap();
        // (`enc` splits the instruction's turn into 4 words, the assistant's tag is 1.)
        assert!(p[..5].iter().all(|x| x.1.is_none()));
        assert_eq!(p[5..].iter().map(|x| x.1.unwrap()).collect::<Vec<_>>(), [5, 6, 7, 3, 3, 3, 2]);
        assert!(c.prompt(&Request { voice: "ryan".into(), ..r }, enc).is_err());
    }

    #[test]
    fn wav_bytes() {
        assert_eq!(wav_header(24000, Some(4)).len(), 44);
        assert_eq!(pcm16(&[0.0, 1.0, -2.0]), [0, 0, 0xff, 0x7f, 0x01, 0x80]);
    }
}
