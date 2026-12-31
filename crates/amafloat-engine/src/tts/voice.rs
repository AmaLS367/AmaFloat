//! Voice cloning (Qwen3-TTS Base): what the talker needs to know about a recorded voice. An
//! ECAPA-TDNN makes a speaker embedding from the recording's mel spectrogram; `encoder` turns the
//! recording into codes. F32 on the CPU: it runs once per recording and takes no VRAM.

use std::collections::HashMap;
use std::f64::consts::PI;
use std::path::PathBuf;

use anyhow::{Context, Result, bail, ensure};
use candle_core::{D, Device, Tensor};

use super::Frame;
use super::codec::get;
use super::encoder::Encoder;
use super::host::bf16;
use crate::loader::{self, RawTensor};

/// The sampling rate of the recordings that the encoders take.
pub const RATE: u32 = 24000;
/// Samples of a recording per frame of codes.
pub const FRAME: usize = 1920;
/// Seconds of a recording.
const SHORTEST: f64 = 0.5;
const LONGEST: f64 = 60.0;

const FFT: usize = 1024;
const HOP: usize = 256;
const MELS: usize = 128;

/// A recorded voice as the talker sees it.
pub struct Voice {
    /// Speaker embedding, BF16, as wide as the talker.
    pub speaker: Vec<u16>,
    /// The recording's codes; empty when its text is not known.
    pub frames: Vec<Frame>,
}

/// Samples of a .wav file (PCM or float, channels averaged) at `RATE`.
pub fn read_wav(b: &[u8]) -> Result<Vec<f32>> {
    ensure!(b.len() > 12 && &b[..4] == b"RIFF" && &b[8..12] == b"WAVE", "the recording is not a .wav file (ffmpeg -i IN OUT.wav converts it)");
    let u16_at = |at: usize| u16::from_le_bytes([b[at], b[at + 1]]);
    let u32_at = |at: usize| u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]]);
    let mut fmt = None;
    let mut at = 12;
    while at + 8 <= b.len() {
        let (start, len) = (at + 8, u32_at(at + 4) as usize);
        // (Streamed files leave the length of the samples open.)
        let end = start.saturating_add(len).min(b.len());
        match &b[at..at + 4] {
            b"fmt " => {
                ensure!(end - start >= 16, ".wav: short fmt chunk");
                let mut kind = u16_at(start);
                if kind == 0xfffe && end - start >= 26 {
                    kind = u16_at(start + 24);
                }
                fmt = Some((kind, u16_at(start + 2) as usize, u32_at(start + 4), u16_at(start + 14)));
            }
            b"data" => {
                let (kind, channels, rate, bits) = fmt.context(".wav: samples before the format")?;
                ensure!(channels > 0 && (8000..=384_000).contains(&rate), ".wav: {channels} channels at {rate} Hz");
                let d = &b[start..end];
                let int = |x: i32, bits: u32| x as f32 / (1u32 << (bits - 1)) as f32;
                let x: Vec<f32> = match (kind, bits) {
                    (1, 8) => d.iter().map(|&x| int(x as i32 - 128, 8)).collect(),
                    (1, 16) => d.as_chunks::<2>().0.iter().map(|x| int(i16::from_le_bytes([x[0], x[1]]) as i32, 16)).collect(),
                    (1, 24) => d.as_chunks::<3>().0.iter().map(|x| int(i32::from_le_bytes([0, x[0], x[1], x[2]]) >> 8, 24)).collect(),
                    (1, 32) => d.as_chunks::<4>().0.iter().map(|&x| int(i32::from_le_bytes(x), 32)).collect(),
                    (3, 32) => d.as_chunks::<4>().0.iter().map(|&x| f32::from_le_bytes(x)).collect(),
                    (3, 64) => d.as_chunks::<8>().0.iter().map(|&x| f64::from_le_bytes(x) as f32).collect(),
                    _ => bail!(".wav: format {kind} with {bits} bits is not supported (PCM or float only)"),
                };
                let secs = (x.len() / channels) as f64 / rate as f64;
                ensure!((SHORTEST..=LONGEST).contains(&secs), "the recording is {secs:.1} s long: {SHORTEST} to {LONGEST} s work, 3 to 15 s are best");
                ensure!(x.iter().all(|x| x.is_finite()), ".wav: samples that are not numbers");
                let mono: Vec<f32> = x.chunks_exact(channels).map(|c| c.iter().sum::<f32>() / channels as f32).collect();
                return Ok(resample(&mono, rate, RATE));
            }
            _ => {}
        }
        at = end + (len & 1);
    }
    bail!(".wav: no samples")
}

/// Modified Bessel function of order 0 (Kaiser window).
fn bessel(x: f64) -> f64 {
    let (mut sum, mut term, mut k) = (1.0, 1.0, 1.0);
    while term > sum * 1e-12 {
        term *= (x / (2.0 * k)).powi(2);
        sum += term;
        k += 1.0;
    }
    sum
}

/// Band-limited interpolation: a sinc under a Kaiser window, one filter per phase.
fn resample(x: &[f32], from: u32, to: u32) -> Vec<f32> {
    if from == to {
        return x.to_vec();
    }
    let gcd = |mut a: u32, mut b: u32| {
        while b > 0 {
            (a, b) = (b, a % b);
        }
        a
    };
    let g = gcd(from, to);
    let (up, down) = ((to / g) as usize, (from / g) as usize);
    let cut = 0.95 * (up as f64 / down as f64).min(1.0);
    let half = (48.0 / cut).ceil();
    let (taps, beta) = (2 * half as usize, 12.0);
    let filters: Vec<Vec<f32>> = (0..up)
        .map(|p| {
            // Tap t weighs the sample `t - (half - 1)` after the one left of the output.
            let h: Vec<f64> = (0..taps)
                .map(|t| {
                    let d = t as f64 - (half - 1.0) - p as f64 / up as f64;
                    let sinc = if d == 0.0 { 1.0 } else { (PI * cut * d).sin() / (PI * cut * d) };
                    sinc * bessel(beta * (1.0 - (d / half).powi(2)).max(0.0).sqrt())
                })
                .collect();
            let sum: f64 = h.iter().sum();
            h.iter().map(|h| (h / sum) as f32).collect()
        })
        .collect();
    (0..(x.len() * up).div_ceil(down))
        .map(|i| {
            let (at, first) = (i * down, half as isize - 1);
            let left = (at / up) as isize - first;
            filters[at % up].iter().enumerate().map(|(t, h)| usize::try_from(left + t as isize).ok().and_then(|j| x.get(j)).map_or(0.0, |x| x * h)).sum()
        })
        .collect()
}

/// librosa's mel filters (Slaney scale and norm) up to half the sampling rate: [mels][bins].
fn mel_filters() -> Vec<f32> {
    let (step, knee, log) = (200.0 / 3.0, 1000.0f64, 6.4f64.ln() / 27.0);
    let to_mel = |hz: f64| if hz < knee { hz / step } else { knee / step + (hz / knee).ln() / log };
    let to_hz = |mel: f64| if mel < knee / step { mel * step } else { knee * (log * (mel - knee / step)).exp() };
    let top = to_mel(RATE as f64 / 2.0);
    let f: Vec<f64> = (0..MELS + 2).map(|i| to_hz(top * i as f64 / (MELS + 1) as f64)).collect();
    let mut out = Vec::with_capacity(MELS * (FFT / 2 + 1));
    for m in f.windows(3) {
        for b in 0..=FFT / 2 {
            let hz = b as f64 * RATE as f64 / FFT as f64;
            let w = ((hz - m[0]) / (m[1] - m[0])).min((m[2] - hz) / (m[2] - m[1])).max(0.0);
            out.push((w * 2.0 / (m[2] - m[0])) as f32);
        }
    }
    out
}

/// Log mel spectrogram: [1, mels, frames].
fn mel(x: &[f32]) -> Result<Tensor> {
    let (dev, pad, bins) = (Device::Cpu, (FFT - HOP) / 2, FFT / 2 + 1);
    ensure!(x.len() > FFT, "the recording is too short");
    // Reflected at both ends.
    let y: Vec<f32> = (1..=pad).rev().map(|i| x[i]).chain(x.iter().copied()).chain((1..=pad).map(|i| x[x.len() - 1 - i])).collect();
    let n = (y.len() - FFT) / HOP + 1;
    let window: Vec<f32> = (0..FFT).map(|i| (0.5 - 0.5 * (2.0 * PI * i as f64 / FFT as f64).cos()) as f32).collect();
    let frames: Vec<f32> = (0..n).flat_map(|f| y[f * HOP..f * HOP + FFT].iter().zip(&window).map(|(y, w)| y * w)).collect();
    let frames = Tensor::from_vec(frames, (n, FFT), &dev)?;
    // The transform as a product with its matrix: fast enough for a minute of audio.
    let part = |f: fn(f64) -> f64| -> Result<Tensor> {
        let m: Vec<f32> = (0..FFT).flat_map(|t| (0..bins).map(move |b| f(2.0 * PI * ((t * b) % FFT) as f64 / FFT as f64) as f32)).collect();
        Ok(frames.matmul(&Tensor::from_vec(m, (FFT, bins), &dev)?)?.sqr()?)
    };
    let spec = ((part(f64::cos)? + part(f64::sin)?)? + 1e-9)?.sqrt()?;
    let filters = Tensor::from_vec(mel_filters(), (MELS, bins), &dev)?;
    Ok(spec.matmul(&filters.t()?)?.clamp(1e-5f32, f32::MAX)?.log()?.t()?.contiguous()?.unsqueeze(0)?)
}

/// Convolution that keeps the length, reflecting the input at both ends.
struct Conv {
    w: Tensor,
    b: Tensor,
    dilation: usize,
}

impl Conv {
    fn run(&self, x: &Tensor) -> Result<Tensor> {
        let (pad, n) = ((self.w.dim(2)? - 1) * self.dilation / 2, x.dim(2)?);
        let x = if pad > 0 {
            ensure!(n > pad, "the recording is too short");
            let at: Vec<u32> = (1..=pad).rev().chain(0..n).chain((1..=pad).map(|i| n - 1 - i)).map(|i| i as u32).collect();
            x.index_select(&Tensor::new(at, x.device())?, 2)?
        } else {
            x.contiguous()?
        };
        Ok(x.conv1d(&self.w, 0, 1, self.dilation, 1)?.broadcast_add(&self.b)?)
    }

    fn relu(&self, x: &Tensor) -> Result<Tensor> {
        Ok(self.run(x)?.relu()?)
    }
}

/// TDNN, Res2Net, TDNN, squeeze and excitation.
struct Block {
    first: Conv,
    parts: Vec<Conv>,
    last: Conv,
    squeeze: [Conv; 2],
}

struct Speaker {
    first: Conv,
    blocks: Vec<Block>,
    mfa: Conv,
    attention: [Conv; 2],
    fc: Conv,
}

/// Mean and standard deviation over time, weighted.
fn statistics(x: &Tensor, w: &Tensor) -> Result<(Tensor, Tensor)> {
    let mean = x.broadcast_mul(w)?.sum_keepdim(2)?;
    let var = x.broadcast_sub(&mean)?.sqr()?.broadcast_mul(w)?.sum_keepdim(2)?;
    Ok((mean, var.clamp(1e-12f32, f32::MAX)?.sqrt()?))
}

impl Speaker {
    fn new(w: &HashMap<String, RawTensor>) -> Result<Self> {
        let conv = |n: &str, dilation: usize| -> Result<Conv> {
            let t = |s: &str| get(w, &format!("speaker_encoder.{n}.{s}"), &Device::Cpu);
            Ok(Conv { w: t("weight")?, b: t("bias")?.reshape((1, (), 1))?, dilation })
        };
        let blocks = (1..=3)
            .map(|i| {
                let n = format!("blocks.{i}");
                Ok(Block {
                    first: conv(&format!("{n}.tdnn1.conv"), 1)?,
                    parts: (0..7).map(|j| conv(&format!("{n}.res2net_block.blocks.{j}.conv"), i + 1)).collect::<Result<_>>()?,
                    last: conv(&format!("{n}.tdnn2.conv"), 1)?,
                    squeeze: [conv(&format!("{n}.se_block.conv1"), 1)?, conv(&format!("{n}.se_block.conv2"), 1)?],
                })
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            first: conv("blocks.0.conv", 1)?,
            blocks,
            mfa: conv("mfa.conv", 1)?,
            attention: [conv("asp.tdnn.conv", 1)?, conv("asp.conv", 1)?],
            fc: conv("fc", 1)?,
        })
    }

    fn run(&self, x: &[f32]) -> Result<Vec<f32>> {
        let mut x = self.first.relu(&mel(x)?)?;
        let mut all = Vec::new();
        for b in &self.blocks {
            let parts = b.first.relu(&x)?.chunk(8, 1)?;
            let mut out = vec![parts[0].clone()];
            for (i, c) in b.parts.iter().enumerate() {
                let p = if i == 0 { parts[1].clone() } else { (&parts[i + 1] + &out[i])? };
                out.push(c.relu(&p)?);
            }
            let h = b.last.relu(&Tensor::cat(&out, 1)?)?;
            let s = b.squeeze[1].run(&b.squeeze[0].relu(&h.mean_keepdim(2)?)?)?;
            x = (h.broadcast_mul(&candle_nn::ops::sigmoid(&s)?)? + x)?;
            all.push(x.clone());
        }
        let x = self.mfa.relu(&Tensor::cat(&all, 1)?)?;
        let n = x.dim(2)?;
        let (mean, std) = statistics(&x, &Tensor::full(1.0 / n as f32, (1, 1, n), x.device())?)?;
        let h = Tensor::cat(&[&x, &mean.broadcast_as(x.shape())?, &std.broadcast_as(x.shape())?], 1)?;
        let h = self.attention[1].run(&self.attention[0].relu(&h)?.tanh()?)?;
        let (mean, std) = statistics(&x, &candle_nn::ops::softmax(&h, D::Minus1)?)?;
        Ok(self.fc.run(&Tensor::cat(&[&mean, &std], 1)?)?.flatten_all()?.to_vec1()?)
    }
}

/// Both encoders of a Base model.
pub struct Cloner {
    speaker: Speaker,
    codes: Encoder,
}

impl Cloner {
    /// `files`: the model's weights; `codec`: those of its `speech_tokenizer/`.
    pub fn load(files: &[PathBuf], codec: &std::path::Path) -> Result<Self> {
        Ok(Self { speaker: Speaker::new(&loader::load_raw(files, "speaker_encoder.")?).context("speaker encoder")?, codes: Encoder::load(codec)? })
    }

    /// `audio`: at `RATE`; `codes`: whether its text is known, so that its codes are of use.
    pub fn voice(&self, audio: &[f32], codes: bool) -> Result<Voice> {
        let speaker = self.speaker.run(audio)?.into_iter().map(bf16).collect();
        Ok(Voice { speaker, frames: if codes { self.codes.run(audio)? } else { Vec::new() } })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wav(kind: u16, bits: u16, channels: u16, rate: u32, data: &[u8]) -> Vec<u8> {
        let mut b = b"RIFF\0\0\0\0WAVEfmt \x10\0\0\0".to_vec();
        b.extend(kind.to_le_bytes());
        b.extend(channels.to_le_bytes());
        b.extend(rate.to_le_bytes());
        b.extend([0; 6]);
        b.extend(bits.to_le_bytes());
        b.extend(b"LIST\x03\0\0\0abc\0data"); // an odd chunk and its padding
        b.extend((data.len() as u32).to_le_bytes());
        b.extend(data);
        b
    }

    #[test]
    fn wav_formats() {
        let n = 24000;
        let i16s: Vec<u8> = (0..n).flat_map(|_| [16384i16.to_le_bytes(), 0i16.to_le_bytes()].concat()).collect();
        assert_eq!(read_wav(&wav(1, 16, 2, 24000, &i16s)).unwrap(), vec![0.25; n]);
        let i24s: Vec<u8> = (0..n).flat_map(|_| [0, 0, 0xc0]).collect();
        assert_eq!(read_wav(&wav(1, 24, 1, 24000, &i24s)).unwrap(), vec![-0.5; n]);
        let floats: Vec<u8> = (0..n).flat_map(|_| 0.75f32.to_le_bytes()).collect();
        assert_eq!(read_wav(&wav(3, 32, 1, 24000, &floats)).unwrap(), vec![0.75; n]);
        assert!(read_wav(&wav(1, 16, 1, 24000, &[0; 200])).unwrap_err().to_string().contains("0.0 s long"));
        assert!(read_wav(&wav(85, 16, 1, 24000, &i16s)).unwrap_err().to_string().contains("format 85"));
        assert!(read_wav(b"ID3 something else").is_err());
        for cut in 0..60 {
            let _ = read_wav(&wav(1, 16, 2, 24000, &i16s)[..cut]);
        }
    }

    #[test]
    fn resampling_keeps_a_tone_and_drops_what_does_not_fit() {
        let tone = |hz: f64, rate: u32| -> Vec<f32> { (0..rate).map(|i| (2.0 * PI * hz * i as f64 / rate as f64).sin() as f32).collect() };
        for rate in [16000, 44100, 48000] {
            let y = resample(&tone(440.0, rate), rate, RATE);
            assert_eq!(y.len(), RATE as usize);
            let want = tone(440.0, RATE);
            // (The ends see silence outside the recording.)
            let worst = y.iter().zip(&want).skip(500).take(23000).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
            assert!(worst < 1e-4, "{rate}: {worst}");
        }
        let y = resample(&tone(15000.0, 48000), 48000, RATE);
        assert!(y[500..23500].iter().all(|x| x.abs() < 1e-4));
    }

    #[test]
    fn mel_of_a_tone_peaks_at_its_filter() {
        let x: Vec<f32> = (0..RATE).map(|i| (2.0 * PI * 1000.0 * i as f64 / RATE as f64).sin() as f32).collect();
        let m = mel(&x).unwrap();
        assert_eq!(m.dims(), [1, MELS, (24000 + 768 - 1024) / 256 + 1]);
        let col: Vec<f32> = m.get(0).unwrap().narrow(1, 40, 1).unwrap().flatten_all().unwrap().to_vec1().unwrap();
        let best = (0..MELS).max_by(|&a, &b| col[a].total_cmp(&col[b])).unwrap();
        // 1000 Hz is mel 15 of a scale that ends at 51.4 for 12 kHz.
        assert!((best as f64 + 1.0 - 15.0 / ((12.0f64.ln() / (6.4f64.ln() / 27.0) + 15.0) / 129.0)).abs() <= 1.0, "{best}");
    }
}
