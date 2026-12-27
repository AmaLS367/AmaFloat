//! Contextual range asymmetric numeral systems (rANS). Independent streams
//! use one 32-bit state and 16-bit refills. Each lookup gives the symbol,
//! its frequency and the offset within that symbol's interval.

use anyhow::{Context, Result, ensure};
use rayon::prelude::*;

use super::{Kind, Tables, put_scale_min, scale_min, u16at, zero_bucket};

// Q4/Q5 contexts are dominated by small alphabets. A 1024-entry table
// costs a quarter as much as a 4096-entry table. See RANS_DECODER.
fn precision(kind: Kind) -> u32 {
    match kind {
        Kind::Q4K | Kind::Q5K | Kind::Q4_0 | Kind::Q5_0 => 10,
        _ => 12,
    }
}
const LOW: u32 = 1 << 15;
const GROUP: usize = 256;

pub(super) struct Model {
    // Encoder-only thresholds. The stream carries the chosen class.
    cuts: [u32; 15],
    signed: bool,
    // (frequency, interval start) packed into one word.
    codes: Vec<[u32; 256]>,
}

fn magnitude(kind: Kind, group: &[u8], signed: bool) -> u32 {
    let sum = match kind {
        Kind::Half => group.as_chunks::<2>().0.iter().map(|&b| u32::from(u16::from_le_bytes(b) & 32767)).sum::<u32>(),
        _ if signed => group.iter().map(|&x| u32::from((x as i8).unsigned_abs())).sum(),
        _ => group.iter().map(|&x| u32::from(x & 127)).sum(),
    };
    sum * kind.block_bytes() as u32 * GROUP as u32 / group.len() as u32
}

fn thresholds(kind: Kind, tensors: &[&[u8]], signed: bool) -> [u32; 15] {
    if !matches!(kind, Kind::Half | Kind::Byte) {
        return [0; 15];
    }
    let mut samples = Vec::new();
    for data in tensors {
        for group in data.chunks(GROUP * kind.block_bytes()).step_by(64) {
            samples.push(magnitude(kind, group, signed));
        }
    }
    samples.sort_unstable();
    std::array::from_fn(|i| samples[(i + 1) * samples.len() / 16])
}

/// Store the first extreme explicitly. Before that position it is impossible,
/// afterwards it is allowed. Position 32 means absent, so arbitrary bit
/// patterns also round-trip, including blocks from nonstandard quantizers.
fn group(values: &[u8; 32], ctx: usize, q8: bool, emit: &mut impl FnMut(usize, u8)) {
    let pos = values.iter().position(|&v| if q8 { v == 127 || v == 129 } else { v == 0 }).unwrap_or(32);
    emit(32, pos as u8);
    for (j, &x) in values.iter().enumerate() {
        if j != pos {
            emit(2 * ctx + usize::from(j > pos), x);
        } else if q8 {
            emit(35, x);
        }
    }
}

impl Model {
    fn visit(&self, kind: Kind, data: &[u8], mut emit: impl FnMut(usize, u8)) {
        let size = kind.block_bytes();
        if matches!(kind, Kind::Half | Kind::Byte) {
            for part in data.chunks(GROUP * size) {
                let m = magnitude(kind, part, self.signed);
                let ctx = self.cuts.partition_point(|&cut| cut < m);
                emit(16, ctx as u8);
                if kind == Kind::Byte {
                    for &x in part {
                        emit(ctx, x);
                    }
                } else {
                    for &[lo, hi] in part.as_chunks::<2>().0 {
                        let top = (hi << 1) | (lo >> 7);
                        emit(ctx, top);
                        emit(17 + usize::from(top & 7), (hi & 128) | (lo & 127));
                    }
                }
            }
            return;
        }
        for b in data.chunks_exact(size) {
            match kind {
                Kind::Q4K | Kind::Q5K => {
                    let five = kind == Kind::Q5K;
                    for i in 0..4 {
                        emit(33 + i, b[i]);
                    }
                    for g in 0..8 {
                        let (sc, mn) = scale_min(b, g);
                        emit(37, sc);
                        emit(38 + usize::from(sc >> 3), mn);
                        let ctx = zero_bucket(u16at(b, 0), u16at(b, 2), sc, mn, five);
                        let off = size - 128 + (g / 2) * 32;
                        let q = std::array::from_fn(|j| {
                            let x = (b[off + j] >> (4 * (g & 1))) & 15;
                            if five { x | (((b[16 + j] >> g) & 1) << 4) } else { x }
                        });
                        group(&q, ctx, false, &mut emit);
                    }
                }
                Kind::Q6K => {
                    emit(16, b[208]);
                    emit(17, b[209]);
                    for g in 0..16 {
                        let sc = b[192 + g];
                        emit(18, sc);
                        let ctx = usize::from((sc as i8).unsigned_abs() >> 4);
                        for j in 0..16 {
                            let index = g * 16 + j;
                            let low = b[(index / 128) * 64 + index % 64] >> (4 * (g / 4 % 2));
                            let high = b[128 + (index / 128) * 32 + index % 32] >> (g & 6);
                            emit(ctx, (low & 15) | ((high & 3) << 4));
                        }
                    }
                }
                Kind::Q4_0 | Kind::Q5_0 | Kind::Q8_0 => {
                    emit(33, b[0]);
                    emit(34, b[1]);
                    let q = std::array::from_fn(|j| match kind {
                        Kind::Q8_0 => b[2 + j],
                        _ => {
                            let lo = (b[size - 16 + j % 16] >> (4 * (j / 16))) & 15;
                            if kind == Kind::Q5_0 { lo | (((b[2 + j / 8] >> (j % 8)) & 1) << 4) } else { lo }
                        }
                    });
                    group(&q, usize::from(b[1] & 15), kind == Kind::Q8_0, &mut emit);
                }
                _ => unreachable!(),
            }
        }
    }

    pub(super) fn encode(&self, kind: Kind, data: &[u8]) -> Result<Vec<u32>> {
        let mut symbols = Vec::with_capacity(data.len() * 2);
        self.visit(kind, data, |t, x| symbols.push(self.codes[t][usize::from(x)]));
        let bits = precision(kind);
        let mut state = LOW;
        let mut payload = Vec::with_capacity(data.len() / 2);
        for code in symbols.into_iter().rev() {
            let freq = code >> 16;
            ensure!(freq != 0, "rANS: missing symbol");
            if state >= freq * ((LOW >> bits) << 16) {
                payload.push(state as u16);
                state >>= 16;
            }
            state = ((state / freq) << bits) + state % freq + (code & 65535);
        }
        let mut words = Vec::with_capacity(1 + payload.len().div_ceil(2));
        words.push(state);
        while let Some(lo) = payload.pop() {
            words.push(u32::from(lo) | (u32::from(payload.pop().unwrap_or(0)) << 16));
        }
        Ok(words)
    }
}

/// Normalize to a power of two. Every observed symbol has at least one slot.
/// Assign remaining slots by largest remainder, with deterministic ties.
fn normalize(h: &[u64; 256], slots: u32) -> [u32; 256] {
    let total: u64 = h.iter().sum();
    let mut freq = [0; 256];
    let mut fractions = Vec::new();
    let mut sum = 0;
    for (i, &n) in h.iter().enumerate().filter(|&(_, n)| *n != 0) {
        let q = n * u64::from(slots);
        freq[i] = (q / total).max(1) as u32;
        sum += freq[i];
        fractions.push((q % total, i));
    }
    fractions.sort_unstable();
    for &(_, i) in fractions.iter().rev().take((slots).saturating_sub(sum) as usize) {
        freq[i] += 1;
    }
    while sum > slots {
        let i = (0..256).max_by_key(|&i| freq[i]).unwrap_or(0);
        freq[i] -= 1;
        sum -= 1;
    }
    freq
}

impl Tables {
    /// Alternative to the Huffman codec. `signed` distinguishes I8 from FP8
    /// for choosing the local magnitude class. It isn't needed by the decoder.
    pub fn build_rans(kind: Kind, tensors: &[&[u8]], signed: bool) -> Result<Option<Self>> {
        let n = match kind {
            Kind::Half | Kind::Byte => 25,
            Kind::Q4K | Kind::Q5K => 46,
            Kind::Q6K => 19,
            Kind::Q4_0 | Kind::Q5_0 | Kind::Q8_0 => 36,
            _ => return Ok(None),
        };
        if tensors.iter().all(|d| d.is_empty()) {
            return Ok(None);
        }
        let bb = kind.block_bytes();
        ensure!(tensors.iter().all(|d| d.len().is_multiple_of(bb)), "rANS: partial block");
        let mut model = Model { signed, cuts: thresholds(kind, tensors, signed), codes: vec![[0; 256]; n] };
        let empty = || vec![[0u64; 256]; n];
        let counts = tensors
            .par_iter()
            .flat_map(|d| d.par_chunks(bb * kind.stream_blocks() * 256))
            .fold(empty, |mut h, part| {
                model.visit(kind, part, |t, x| h[t][usize::from(x)] += 1);
                h
            })
            .reduce(empty, |mut h, other| {
                for (row, inc) in h.iter_mut().zip(other) {
                    for (x, y) in row.iter_mut().zip(inc) {
                        *x += y;
                    }
                }
                h
            });
        let slots = 1 << precision(kind);
        let mut words = vec![0; n];
        for (t, h) in counts.iter().enumerate() {
            if h.iter().all(|&x| x == 0) {
                continue;
            }
            words[t] = words.len() as u32;
            let mut start = 0;
            for (s, f) in normalize(h, slots).into_iter().enumerate().filter(|&(_, f)| f > 0) {
                model.codes[t][s] = (f << 16) | start;
                for offset in 0..f {
                    words.push(((f - 1) << 20) | (offset << 8) | s as u32);
                }
                start += f;
            }
            debug_assert_eq!(start, slots);
        }
        Ok(Some(Self { kind, zeros: 0, words, codes: Vec::new(), ans: Some(model) }))
    }

    pub fn is_rans(&self) -> bool {
        self.ans.is_some()
    }

    pub(super) fn decode_ans(&self, src: &[u32], out: &mut [u8]) -> Result<()> {
        let mut state = *src.first().context("rANS: missing state")?;
        ensure!((LOW..LOW << 16).contains(&state), "rANS: invalid state");
        let bits = precision(self.kind);
        let mut pos = 2;
        let mut get = |t: usize| -> Result<u8> {
            let base = self.words[t] as usize;
            ensure!(base != 0, "rANS: empty context");
            let entry = self.words[base + state as usize % (1 << bits)];
            state = ((entry >> 20) + 1) * (state >> bits) + ((entry >> 8) & 4095);
            if state < LOW {
                let pair = src.get(pos / 2).context("rANS: missing refill")?;
                state = (state << 16) | ((pair >> ((pos & 1) * 16)) & 65535);
                pos += 1;
            }
            Ok(entry as u8)
        };
        let size = self.kind.block_bytes();
        match self.kind {
            Kind::Half | Kind::Byte => {
                for part in out.chunks_mut(size * GROUP) {
                    let ctx = usize::from(get(16)?);
                    ensure!(ctx < 16, "rANS: invalid class");
                    for b in part.chunks_exact_mut(size) {
                        let top = get(ctx)?;
                        if size == 1 {
                            b[0] = top;
                        } else {
                            let rest = get(17 + usize::from(top & 7))?;
                            b[0] = (rest & 127) | (top << 7);
                            b[1] = (rest & 128) | (top >> 1);
                        }
                    }
                }
            }
            Kind::Q6K => {
                for b in out.chunks_exact_mut(size) {
                    b[208] = get(16)?;
                    b[209] = get(17)?;
                    for g in 0..16 {
                        b[192 + g] = get(18)?;
                        let ctx = usize::from((b[192 + g] as i8).unsigned_abs() >> 4);
                        for j in 0..16 {
                            let i = 16 * g + j;
                            let v = get(ctx)?;
                            b[(i / 128) * 64 + i % 64] |= (v & 15) << (4 * (g / 4 % 2));
                            b[128 + (i / 128) * 32 + i % 32] |= (v >> 4) << (g & 6);
                        }
                    }
                }
            }
            kind => {
                let affine = matches!(kind, Kind::Q4K | Kind::Q5K);
                let five = matches!(kind, Kind::Q5K | Kind::Q5_0);
                for b in out.chunks_exact_mut(size) {
                    for i in 0..if affine { 4 } else { 2 } {
                        b[i] = get(33 + i)?;
                    }
                    for g in 0..if affine { 8 } else { 1 } {
                        let ctx = if affine {
                            let sc = get(37)?;
                            let mn = get(38 + usize::from(sc >> 3))?;
                            put_scale_min(b, g, sc, mn);
                            zero_bucket(u16at(b, 0), u16at(b, 2), sc, mn, five)
                        } else {
                            usize::from(b[1] & 15)
                        };
                        let first = usize::from(get(32)?);
                        for j in 0..32 {
                            let v = if j != first {
                                get(ctx * 2 + usize::from(j > first))?
                            } else if kind == Kind::Q8_0 {
                                get(35)?
                            } else {
                                0
                            };
                            if affine {
                                b[size - 128 + g / 2 * 32 + j] |= (v & 15) << (4 * (g & 1));
                                if five {
                                    b[16 + j] |= (v >> 4) << g;
                                }
                            } else if kind == Kind::Q8_0 {
                                b[2 + j] = v;
                            } else {
                                b[size - 16 + j % 16] |= (v & 15) << (4 * (j / 16));
                                if five {
                                    b[2 + j / 8] |= (v >> 4) << (j % 8);
                                }
                            }
                        }
                    }
                }
            }
        }
        ensure!(state == LOW && pos.div_ceil(2) == src.len(), "rANS: invalid final state");
        Ok(())
    }
}
