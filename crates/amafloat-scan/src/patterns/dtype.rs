//! Float layouts AmaBits understands, and conversions between their bit patterns and values.

use super::stats::f16_to_f32;

pub(crate) struct Dtype {
    pub id: &'static str,
    pub bytes: usize,
    pub sign_bits: usize,
    pub exp_bits: usize,
    pub mantissa_bits: usize,
}

impl Dtype {
    pub fn total_bits(&self) -> usize {
        self.bytes * 8
    }

    pub fn exponent(&self, element: &[u8]) -> u32 {
        let mut x = [0u8; 8];
        x[..self.bytes].copy_from_slice(&element[..self.bytes]);
        (u64::from_le_bytes(x) >> self.mantissa_bits) as u32 & ((1 << self.exp_bits) - 1)
    }
}

#[rustfmt::skip]
static DTYPES: [Dtype; 9] = [
    Dtype { id: "BF16", bytes: 2, sign_bits: 1, exp_bits: 8, mantissa_bits: 7 },
    Dtype { id: "F16", bytes: 2, sign_bits: 1, exp_bits: 5, mantissa_bits: 10 },
    Dtype { id: "F32", bytes: 4, sign_bits: 1, exp_bits: 8, mantissa_bits: 23 },
    Dtype { id: "F64", bytes: 8, sign_bits: 1, exp_bits: 11, mantissa_bits: 52 },
    Dtype { id: "F8_E4M3", bytes: 1, sign_bits: 1, exp_bits: 4, mantissa_bits: 3 },
    Dtype { id: "F8_E5M2", bytes: 1, sign_bits: 1, exp_bits: 5, mantissa_bits: 2 },
    Dtype { id: "F8_E8M0", bytes: 1, sign_bits: 0, exp_bits: 8, mantissa_bits: 0 },
    Dtype { id: "F8_E4M3FNUZ", bytes: 1, sign_bits: 1, exp_bits: 4, mantissa_bits: 3 },
    Dtype { id: "F8_E5M2FNUZ", bytes: 1, sign_bits: 1, exp_bits: 5, mantissa_bits: 2 },
];

pub(crate) fn dtype_of(name: &str) -> Option<&'static Dtype> {
    DTYPES.iter().find(|d| d.id == name)
}

/// The formats whose values predictors work on.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Arith {
    Bf16,
    F16,
    F32,
}

impl Arith {
    pub fn of(d: &Dtype) -> Option<Arith> {
        match d.id {
            "BF16" => Some(Arith::Bf16),
            "F16" => Some(Arith::F16),
            "F32" => Some(Arith::F32),
            _ => None,
        }
    }

    pub fn bytes(self) -> usize {
        if self == Arith::F32 { 4 } else { 2 }
    }

    pub fn value(self, bits: u32) -> f32 {
        match self {
            Arith::Bf16 => f32::from_bits(bits << 16),
            Arith::F16 => f16_to_f32(bits as u16) as f32,
            Arith::F32 => f32::from_bits(bits),
        }
    }

    /// The bits of `v` (computed in `f64`), rounded to this format through `f32`.
    pub fn round(self, v: f64) -> u32 {
        let single = v as f32;
        match self {
            Arith::Bf16 => bf16_bits(single),
            Arith::F16 => u32::from(f16_bits(single)),
            Arith::F32 => single.to_bits(),
        }
    }

    /// Order-preserving integer of a bit pattern.
    pub fn ordered(self, bits: u32) -> u32 {
        let (mask, sign) = if self == Arith::F32 { (u32::MAX, 0x8000_0000) } else { (0xffff, 0x8000) };
        let u = bits & mask;
        if u & sign != 0 { !u & mask } else { u ^ sign }
    }

    pub fn unordered(self, ordered: u32) -> u32 {
        let (mask, sign) = if self == Arith::F32 { (u32::MAX, 0x8000_0000) } else { (0xffff, 0x8000) };
        let o = ordered & mask;
        if o & sign != 0 { o ^ sign } else { !o & mask }
    }

    pub fn zero_ordered(self) -> u32 {
        if self == Arith::F32 { 0x8000_0000 } else { 0x8000 }
    }
}

fn bf16_bits(v: f32) -> u32 {
    if v.is_nan() {
        return 0x7fc0;
    }
    let u = v.to_bits();
    if u & 0x7fff_ffff >= 0x7f80_0000 {
        return u >> 16;
    }
    (u.wrapping_add(0x7fff + (u >> 16 & 1)) >> 16) & 0xffff
}

pub(crate) fn f16_bits(v: f32) -> u16 {
    if v.is_nan() {
        return 0x7e00;
    }
    let x = v.to_bits();
    let sign = (x >> 16) as u16 & 0x8000;
    let exp = x >> 23 & 0xff;
    let mant = x & 0x7f_ffff;
    if exp == 0xff {
        return sign | if mant != 0 { 0x7e00 } else { 0x7c00 };
    }
    if exp >= 143 {
        return sign | 0x7c00;
    }
    if exp <= 112 {
        if exp < 102 {
            return sign;
        }
        let shift = 113 - exp + 13;
        let full = 0x80_0000 | mant;
        let (half, rest) = (1u32 << (shift - 1), full & ((1 << shift) - 1));
        let mut sub = full >> shift;
        sub += u32::from(rest > half || (rest == half && sub & 1 == 1));
        return sign | sub as u16;
    }
    let mut h_exp = (exp - 112) as u16;
    let rest = mant & 0x1fff;
    let mut h_mant = (mant >> 13) as u16;
    if rest > 0x1000 || (rest == 0x1000 && h_mant & 1 == 1) {
        h_mant += 1;
        if h_mant == 0x400 {
            h_mant = 0;
            h_exp += 1;
            if h_exp >= 31 {
                return sign | 0x7c00;
            }
        }
    }
    sign | h_exp << 10 | h_mant
}

/// `v` rounded to the nearest `f16`, as a value.
pub(crate) fn round_f16(v: f64) -> f32 {
    f16_to_f32(f16_bits(v as f32)) as f32
}
