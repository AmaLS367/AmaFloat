//! Enumerate all 256 trits jointly. For z zeros, the position mask has
//! C(256,z) states. Store its rank as a small integer and a bit stack. The
//! decoder only does one table lookup, a comparison and shifts per trit.
//! With 84 zeros a pair of blocks takes 803 bits including 344 sign bits.

use anyhow::{Result, ensure};

use super::{N_TABLES, Reader, Tables, Writer, u16at, width};

const MASK: u32 = (1 << 24) - 1;
const HEADER: usize = 3;

const fn unpack() -> [[u8; 6]; 256] {
    let mut out = [[0; 6]; 256];
    let mut byte = 0;
    while byte < 256 {
        let mut q = byte * 243 / 256;
        let mut i = 5;
        while i > 0 {
            i -= 1;
            out[byte][i] = (q % 3) as u8;
            out[byte][5] += (q % 3 == 1) as u8;
            q /= 3;
        }
        byte += 1;
    }
    out
}

static TRITS: [[u8; 6]; 256] = unpack();

/// The last four bytes have four trits each and a zero low digit.
pub(super) fn zeros(b: &[u8]) -> Option<u32> {
    let mut z = 0;
    for (i, &byte) in b[..52].iter().enumerate() {
        let q = usize::from(byte) * 243 / 256;
        if (q * 256).div_ceil(243) != usize::from(byte) || (i >= 48 && q % 3 != 0) {
            return None;
        }
        z += u32::from(TRITS[usize::from(byte)][5]);
    }
    Some(z)
}

/// Rounded-up size of an interval of ranks: mantissa * 2^shift. Rounding
/// leaves unused ranks, so every valid mask still maps to a distinct rank.
#[derive(Clone, Copy, Default)]
struct Size {
    mantissa: u32,
    shift: u32,
}

impl Size {
    fn units(self, shift: u32) -> u32 {
        if self.mantissa == 0 { 0 } else { self.mantissa.div_ceil(1 << (shift - self.shift)) }
    }
}

/// Pascal recurrence, with both child intervals aligned to the parent unit.
/// Entries pack the split point in 24 bits and both renormalization shifts
/// in four bits each. Adjacent nonempty children differ by at most 256x.
pub(super) fn append(words: &mut Vec<u32>, zeros: usize) {
    let start = words.len();
    words.resize(start + HEADER, 0);
    let mut row = vec![Size::default(); zeros + 1];
    row[0].mantissa = 1;
    for n in 1..=256 {
        let mut right = Size::default();
        for (k, item) in row.iter_mut().enumerate() {
            let left = *item;
            let mut shift = left.shift.max(right.shift);
            if left.units(shift) + right.units(shift) > MASK {
                shift += 1;
            }
            let split = left.units(shift);
            *item = Size { mantissa: split + right.units(shift), shift };
            let drop = |s: Size| if s.mantissa == 0 { 0 } else { shift - s.shift };
            debug_assert!(drop(left) < 16 && drop(right) < 16);
            words.push(split | (drop(left) << 24) | (drop(right) << 28));
            right = left;
            debug_assert!(k <= n || item.mantissa == 0);
        }
    }
    let root = row[zeros];
    words[start] = root.mantissa;
    words[start + 1] = root.shift + 256 - zeros as u32;
    words[start + 2] = width(u64::from(root.mantissa).pow(2));
}

/// Stack of renormalization bits and signs, consumed in reverse order.
#[derive(Default)]
struct Rank {
    head: u32,
    tail: [u32; 16],
    acc: u64,
    bits: u32,
    len: usize,
}

impl Rank {
    fn push(&mut self, value: u32, bits: u32) {
        self.acc = (self.acc << bits) | u64::from(value);
        self.bits += bits;
        if self.bits >= 32 {
            self.bits -= 32;
            self.tail[self.len] = (self.acc >> self.bits) as u32;
            self.len += 1;
        }
    }

    fn write(&self, w: &mut Writer) {
        w.put(self.acc & ((1 << self.bits) - 1), self.bits);
        for &word in self.tail[..self.len].iter().rev() {
            w.put(u64::from(word), 32);
        }
    }
}

fn rank(b: &[u8], zeros: usize, tree: &[u32]) -> Result<Rank> {
    ensure!(self::zeros(b) == Some(zeros as u32), "TQ1: invalid packing or zero count");
    let mut rank = Rank::default();
    let mut k = 0;
    let mut row = 0;
    for i in (0..52).rev() {
        let digits = &TRITS[usize::from(b[i])];
        for &x in digits[..if i < 48 { 5 } else { 4 }].iter().rev() {
            let zero = x == 1;
            k += usize::from(zero);
            let e = tree[row + k];
            row += zeros + 1;
            let shift = (e >> if zero { 28 } else { 24 }) & 15;
            let bits = (rank.head & ((1 << shift) - 1)) | (u32::from(x >> 1) << shift);
            rank.push(bits, shift + u32::from(!zero));
            rank.head = (rank.head >> shift) + if zero { e & MASK } else { 0 };
        }
    }
    Ok(rank)
}

fn unrank(mut head: u32, r: &mut Reader, b: &mut [u8], zeros: usize, tree: &[u32]) -> Result<()> {
    let mut k = zeros;
    let mut row = 256 * (zeros + 1);
    for (i, byte) in b[..52].iter_mut().enumerate() {
        let mut q = 0;
        for _ in 0..if i < 48 { 5 } else { 4 } {
            row -= zeros + 1;
            let e = tree[row + k];
            let split = e & MASK;
            let zero = head >= split;
            ensure!(!zero || k > 0, "TQ1: invalid rank");
            k -= usize::from(zero);
            let shift = (e >> if zero { 28 } else { 24 }) & 15;
            let bits = r.get(shift + u32::from(!zero)) as u32;
            head = ((head - if zero { split } else { 0 }) << shift) | (bits & ((1 << shift) - 1));
            q = 3 * q + if zero { 1 } else { 2 * (bits >> shift) };
        }
        if i >= 48 {
            q *= 3;
        }
        *byte = (q * 256).div_ceil(243) as u8;
    }
    ensure!(head == 0 && k == 0, "TQ1: invalid final state");
    Ok(())
}

/// First FP16 scale literal, then differences of the bit patterns, modulo 2^16.
pub(super) fn scales(blocks: &[u8]) -> impl Iterator<Item = (usize, usize)> + '_ {
    let mut last = 0;
    blocks.as_chunks::<54>().0.iter().enumerate().map(move |(i, b)| {
        let scale = u16at(b, 52);
        let diff = scale.wrapping_sub(last);
        last = scale;
        (usize::from(i == 0), usize::from(diff))
    })
}

impl Tables {
    fn tq_tree(&self) -> &[u32] {
        &self.words[self.words[2 * N_TABLES] as usize..]
    }

    pub(super) fn encode_tq(&self, blocks: &[u8], w: &mut Writer) -> Result<()> {
        let t = self.tq_tree();
        let radix = u64::from(t[0]);
        for pair in blocks.chunks(108) {
            let first = rank(pair, self.zeros as usize, &t[HEADER..])?;
            if pair.len() == 108 {
                let second = rank(&pair[54..], self.zeros as usize, &t[HEADER..])?;
                w.put(u64::from(first.head) + u64::from(second.head) * radix, t[2]);
                first.write(w);
                second.write(w);
            } else {
                w.put(u64::from(first.head), width(radix));
                first.write(w);
            }
        }
        for (table, s) in scales(blocks) {
            let (code, len) = self.codes[table][s];
            ensure!(len > 0, "TQ1: missing scale symbol");
            w.put(u64::from(code), u32::from(len));
        }
        Ok(())
    }

    pub(super) fn decode_tq(&self, r: &mut Reader, blocks: &mut [u8]) -> Result<()> {
        let t = self.tq_tree();
        let radix = u64::from(t[0]);
        for pair in blocks.chunks_mut(108) {
            let both = pair.len() == 108;
            let heads = r.get(if both { t[2] } else { width(radix) });
            ensure!(heads < if both { radix * radix } else { radix }, "TQ1: impossible head");
            let mut heads = heads;
            for b in pair.as_chunks_mut::<54>().0 {
                let pos = r.pos;
                unrank((heads % radix) as u32, r, b, self.zeros as usize, &t[HEADER..])?;
                ensure!(r.pos - pos == t[1] as usize, "TQ1: invalid tail length");
                heads /= radix;
            }
        }
        let mut last = 0u16;
        for (i, b) in blocks.as_chunks_mut::<54>().0.iter_mut().enumerate() {
            last = last.wrapping_add(self.symbol(r, usize::from(i == 0))? as u16);
            b[52..].copy_from_slice(&last.to_le_bytes());
        }
        Ok(())
    }
}
