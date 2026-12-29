//! GGML block types: sizes, fields and native codes (AmaBits `ggufDequant.ts`, `ggufLayout.ts`).

use rayon::prelude::*;

use amafloat_core::blockcodec::Kind as Codec;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Kind {
    Scale,
    Min,
    SubScales,
    Codes,
    CodesHi,
    HighMask,
}

pub(crate) struct Field {
    pub name: &'static str,
    pub kind: Kind,
    pub offset: usize,
    pub len: usize,
    /// Byte values the packing can produce.
    pub alphabet: usize,
    pub description: &'static str,
}

pub(crate) struct Spec {
    pub name: &'static str,
    pub ty: u64,
    pub block_size: usize,
    pub block_bytes: usize,
    pub code_bits: usize,
    pub code_min: i16,
    pub code_max: i16,
    pub ternary: bool,
    /// Weights per scale value in the scale map.
    pub sub_block: usize,
    pub scales_per_block: usize,
    pub fields: &'static [Field],
}

const fn field(name: &'static str, kind: Kind, offset: usize, len: usize, description: &'static str) -> Field {
    Field { name, kind, offset, len, alphabet: 256, description }
}

const fn packed(name: &'static str, kind: Kind, offset: usize, len: usize, alphabet: usize, description: &'static str) -> Field {
    Field { name, kind, offset, len, alphabet, description }
}

macro_rules! spec {
    ($name:literal, $ty:literal, $size:literal, $bytes:expr, $bits:literal, $min:literal, $max:literal, $tern:literal, $sub:literal, $per:literal, $fields:expr) => {
        Spec {
            name: $name,
            ty: $ty,
            block_size: $size,
            block_bytes: $bytes,
            code_bits: $bits,
            code_min: $min,
            code_max: $max,
            ternary: $tern,
            sub_block: $sub,
            scales_per_block: $per,
            fields: $fields,
        }
    };
}

use Kind::{Codes, CodesHi, HighMask, Min, Scale, SubScales};

#[rustfmt::skip]
pub(crate) static SPECS: [Spec; 13] = [
    spec!("Q4_0", 2, 32, Codec::Q4_0.block_bytes(), 4, -8, 7, false, 32, 1, &[field("d", Scale, 0, 2, "F16 block scale"), field("qs", Codes, 2, 16, "Packed 4-bit quantized weights")]),
    spec!("Q4_1", 3, 32, 20, 4, 0, 15, false, 32, 1, &[field("d", Scale, 0, 2, "F16 block scale"), field("m", Min, 2, 2, "F16 block minimum"), field("qs", Codes, 4, 16, "Packed 4-bit quantized weights")]),
    spec!("Q5_0", 6, 32, Codec::Q5_0.block_bytes(), 5, -16, 15, false, 32, 1, &[field("d", Scale, 0, 2, "F16 block scale"), field("qh", CodesHi, 2, 4, "5th-bit sign/high mask"), field("qs", Codes, 6, 16, "Packed low 4-bit weights")]),
    spec!("Q5_1", 7, 32, 24, 5, 0, 31, false, 32, 1, &[field("d", Scale, 0, 2, "F16 block scale"), field("m", Min, 2, 2, "F16 block minimum"), field("qh", CodesHi, 4, 4, "5th-bit high mask"), field("qs", Codes, 8, 16, "Packed low 4-bit weights")]),
    spec!("Q8_0", 8, 32, Codec::Q8_0.block_bytes(), 8, -128, 127, false, 32, 1, &[field("d", Scale, 0, 2, "F16 block scale"), field("qs", Codes, 2, 32, "Signed 8-bit quantized weights")]),
    spec!("Q8_1", 9, 32, 36, 8, -128, 127, false, 32, 1, &[field("d", Scale, 0, 2, "F16 block scale"), field("s", Min, 2, 2, "F16 block sum"), field("qs", Codes, 4, 32, "Signed 8-bit quantized weights")]),
    spec!("Q2_K", 10, 256, Codec::Q2K.block_bytes(), 2, 0, 3, false, 16, 16, &[field("scales", SubScales, 0, 16, "Packed 4-bit sub-block scales/mins"), field("qs", Codes, 16, 64, "Packed 2-bit quantized weights"), field("d", Scale, 80, 2, "F16 super-block scale"), field("dmin", Min, 82, 2, "F16 super-block min")]),
    spec!("Q3_K", 11, 256, Codec::Q3K.block_bytes(), 3, -4, 3, false, 16, 16, &[field("hmask", HighMask, 0, 32, "3rd-bit high mask"), field("qs", Codes, 32, 64, "Packed low 2-bit weights"), field("scales", SubScales, 96, 12, "Packed 6-bit sub-block scales"), field("d", Scale, 108, 2, "F16 super-block scale")]),
    spec!("Q4_K", 12, 256, Codec::Q4K.block_bytes(), 4, 0, 15, false, 32, 8, &[field("d", Scale, 0, 2, "F16 super-block scale"), field("dmin", Min, 2, 2, "F16 super-block min"), field("scales", SubScales, 4, 12, "Packed 6-bit sub-block scales/mins"), field("qs", Codes, 16, 128, "Packed 4-bit quantized weights")]),
    spec!("Q5_K", 13, 256, Codec::Q5K.block_bytes(), 5, 0, 31, false, 32, 8, &[field("d", Scale, 0, 2, "F16 super-block scale"), field("dmin", Min, 2, 2, "F16 super-block min"), field("scales", SubScales, 4, 12, "Packed 6-bit sub-block scales/mins"), field("qh", CodesHi, 16, 32, "5th-bit high mask"), field("qs", Codes, 48, 128, "Packed low 4-bit weights")]),
    spec!("Q6_K", 14, 256, Codec::Q6K.block_bytes(), 6, -32, 31, false, 16, 16, &[field("ql", Codes, 0, 128, "Packed low 4-bit weights"), field("qh", CodesHi, 128, 64, "Packed high 2-bit weights"), field("scales", SubScales, 192, 16, "Signed 8-bit sub-block scales"), field("d", Scale, 208, 2, "F16 super-block scale")]),
    spec!("TQ1_0", 34, 256, Codec::Tq1.block_bytes(), 2, -1, 1, true, 256, 1, &[packed("qs", Codes, 0, 48, 243, "Base-3 packed trits (5 trits/byte, 243/256 states)"), packed("qh", CodesHi, 48, 4, 81, "Base-3 packed tail trits (4 trits/byte, 81/256 states)"), field("d", Scale, 52, 2, "F16 super-block scale")]),
    spec!("TQ2_0", 35, 256, 66, 2, -1, 1, true, 256, 1, &[field("qs", Codes, 0, 64, "2-bit packed ternary codes (4 trits/byte)"), field("d", Scale, 64, 2, "F16 super-block scale")]),
];

/// How the codes of each sub-block turn into weights: `step * code + base`.
pub(crate) struct Grid {
    pub step: [f32; 16],
    pub base: [f32; 16],
}

pub(crate) fn by_type(ty: u64) -> Option<&'static Spec> {
    SPECS.iter().find(|s| s.ty == ty)
}

impl Spec {
    pub fn field(&self, kind: Kind) -> Option<&'static Field> {
        self.fields.iter().find(|f| f.kind == kind)
    }

    /// Weights per step of a [`Grid`].
    pub fn group(&self) -> usize {
        self.block_size / self.scales_per_block
    }

    /// The steps of one block; code `i` belongs to step `i / group()`.
    pub fn grid(&self, b: &[u8]) -> Grid {
        let half = |kind| self.field(kind).map_or(0.0, |f| f16_to_f32(u16::from_le_bytes([b[f.offset], b[f.offset + 1]])) as f32);
        let (d, m) = (half(Kind::Scale), half(Kind::Min));
        let (mut step, mut base) = ([d; 16], [0f32; 16]);
        let at = self.field(Kind::SubScales).map_or(0, |f| f.offset);
        match self.ty {
            3 | 7 => base = [m; 16],
            10 => {
                for i in 0..16 {
                    step[i] = d * f32::from(b[at + i] & 15);
                    base[i] = -m * f32::from(b[at + i] >> 4);
                }
            }
            11 => {
                for i in 0..16 {
                    let low = if i < 8 { b[at + i] & 15 } else { b[at + i - 8] >> 4 };
                    step[i] = d * (f32::from(low | (b[at + 8 + i % 4] >> (2 * (i / 4)) & 3) << 4) - 32.0);
                }
            }
            12 | 13 => {
                for i in 0..4 {
                    let (s, l, both) = (b[at + i], b[at + 4 + i], b[at + 8 + i]);
                    step[i] = d * f32::from(s & 63);
                    step[i + 4] = d * f32::from(both & 15 | s >> 6 << 4);
                    base[i] = -m * f32::from(l & 63);
                    base[i + 4] = -m * f32::from(both >> 4 | l >> 6 << 4);
                }
            }
            14 => {
                for i in 0..16 {
                    step[i] = d * f32::from(b[at + i] as i8);
                }
            }
            _ => {}
        }
        Grid { step, base }
    }

    /// The weights a tensor's blocks stand for, as ggml decodes them.
    pub fn weights(&self, data: &[u8]) -> Vec<f32> {
        let mut out = vec![0f32; data.len() / self.block_bytes * self.block_size];
        out.par_chunks_mut(self.block_size).zip(data.par_chunks_exact(self.block_bytes)).for_each(|(out, b)| {
            let mut codes = [0i16; 256];
            self.native(b, &mut codes);
            let g = self.grid(b);
            for (i, v) in out.iter_mut().enumerate() {
                *v = g.step[i / self.group()] * f32::from(codes[i]) + g.base[i / self.group()];
            }
        });
        out
    }

    /// The `block_size` integer codes of one block, without scales or minimums.
    pub fn native(&self, b: &[u8], out: &mut [i16; 256]) {
        let low = |x: u8| i16::from(x & 15);
        let high = |x: u8| i16::from(x >> 4);
        match self.ty {
            2 | 3 => {
                let (qs, bias) = if self.ty == 2 { (2, 8) } else { (4, 0) };
                for j in 0..16 {
                    out[j] = low(b[qs + j]) - bias;
                    out[j + 16] = high(b[qs + j]) - bias;
                }
            }
            6 | 7 => {
                let (at, qs, bias) = if self.ty == 6 { (2, 6, 16) } else { (4, 8, 0) };
                let qh = u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]]);
                for j in 0..16 {
                    let h0 = ((qh >> j) << 4 & 16) as i16;
                    let h1 = (qh >> (j + 12) & 16) as i16;
                    out[j] = (low(b[qs + j]) | h0) - bias;
                    out[j + 16] = (high(b[qs + j]) | h1) - bias;
                }
            }
            8 | 9 => {
                let qs = if self.ty == 8 { 2 } else { 4 };
                for j in 0..32 {
                    out[j] = i16::from(b[qs + j] as i8);
                }
            }
            10 | 11 => {
                let (mut q, mut y, mut m) = (if self.ty == 10 { 16 } else { 32 }, 0, 1u8);
                for _ in 0..2 {
                    for j in 0..4 {
                        for l in 0..32 {
                            let v = i16::from(b[q + l] >> (2 * j) & 3);
                            out[y] = if self.ty == 11 && b[l] & m == 0 { v - 4 } else { v };
                            y += 1;
                        }
                        m = m.wrapping_shl(1);
                    }
                    q += 32;
                }
            }
            12 => {
                for (j, chunk) in b[16..144].as_chunks::<32>().0.iter().enumerate() {
                    for l in 0..32 {
                        out[j * 64 + l] = low(chunk[l]);
                        out[j * 64 + 32 + l] = high(chunk[l]);
                    }
                }
            }
            13 => {
                for (j, chunk) in b[48..176].as_chunks::<32>().0.iter().enumerate() {
                    for l in 0..32 {
                        let hi = |bit: usize| if b[16 + l] & 1 << bit != 0 { 16 } else { 0 };
                        out[j * 64 + l] = low(chunk[l]) + hi(2 * j);
                        out[j * 64 + 32 + l] = high(chunk[l]) + hi(2 * j + 1);
                    }
                }
            }
            14 => {
                for n in 0..2 {
                    for l in 0..32 {
                        let (q, qh, y) = (n * 64, b[128 + n * 32 + l], n * 128 + l);
                        let top = |shift: u8| i16::from(qh >> shift & 3) << 4;
                        out[y] = (low(b[q + l]) | top(0)) - 32;
                        out[y + 32] = (low(b[q + l + 32]) | top(2)) - 32;
                        out[y + 64] = (high(b[q + l]) | top(4)) - 32;
                        out[y + 96] = (high(b[q + l + 32]) | top(6)) - 32;
                    }
                }
            }
            34 => {
                let trit = |x: u8, n: u32| (((u16::from(x.wrapping_mul(3u8.pow(n))) * 3) >> 8) as i16) - 1;
                let mut y = 0;
                for (start, len, digits) in [(0, 32, 5), (32, 16, 5), (48, 4, 4)] {
                    for n in 0..digits {
                        for m in 0..len {
                            out[y] = trit(b[start + m], n);
                            y += 1;
                        }
                    }
                }
            }
            35 => {
                let mut y = 0;
                for j in [0, 32] {
                    for l in 0..4 {
                        for m in 0..32 {
                            out[y] = i16::from(b[j + m] >> (2 * l) & 3) - 1;
                            y += 1;
                        }
                    }
                }
            }
            _ => unreachable!("type without a spec"),
        }
    }
}

pub(crate) fn f16_to_f32(h: u16) -> f64 {
    let (e, m) = (h >> 10 & 31, f64::from(h & 0x3ff));
    let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    match e {
        0 => sign * m * 2f64.powi(-24),
        31 if m == 0.0 => sign * f64::INFINITY,
        31 => f64::NAN,
        _ => sign * (1024.0 + m) * 2f64.powi(i32::from(e) - 25),
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::path::Path;

    #[derive(serde::Deserialize)]
    struct Reference {
        tensor: String,
        weights: Vec<Option<f32>>,
    }

    #[test]
    fn weights_match_ggml() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
        let expected: BTreeMap<String, Reference> = serde_json::from_str(&std::fs::read_to_string(dir.join("quant.dequant.json")).unwrap()).unwrap();
        let file = std::fs::read(dir.join("quant.gguf")).unwrap();
        let (tensors, ranges) = crate::gguf::parse(&file).unwrap();
        for (name, r) in &expected {
            let i = tensors.iter().position(|t| t.name == r.tensor).unwrap();
            let ty = tensors[i].dtype.strip_prefix("ggml:").unwrap().parse().unwrap();
            let spec = super::by_type(ty).unwrap();
            assert_eq!(spec.name, name);
            let got = spec.weights(&file[ranges[i].0..ranges[i].1]);
            for (k, (got, want)) in got.iter().step_by(7).zip(&r.weights).enumerate() {
                let Some(want) = *want else { continue };
                assert!((got - want).abs() <= 1e-5 * want.abs().max(1e-6), "{name} weight {}: {got}, ggml has {want}", 7 * k);
            }
        }
        assert_eq!(expected.len(), 12);
    }
}
