//! Float dtypes to and from f32.

use anyhow::{Result, bail, ensure};
use half::f16;

pub fn size(dtype: &str) -> Result<usize> {
    Ok(match dtype {
        "BF16" | "F16" => 2,
        "F32" => 4,
        "F64" => 8,
        _ => bail!("dtype {dtype} is not a float this can edit"),
    })
}

/// Dtypes whose weights can be edited (others can only be replaced by the same dtype).
pub fn editable(dtype: &str) -> bool {
    matches!(dtype, "BF16" | "F16" | "F32")
}

pub fn load(dtype: &str, src: &[u8], out: &mut [f32]) -> Result<()> {
    ensure!(src.len() == out.len() * size(dtype)?, "size mismatch");
    match dtype {
        "BF16" => out.iter_mut().zip(src.as_chunks::<2>().0).for_each(|(o, b)| *o = f32::from_bits((u16::from_le_bytes(*b) as u32) << 16)),
        "F16" => out.iter_mut().zip(src.as_chunks::<2>().0).for_each(|(o, b)| *o = f16::from_le_bytes(*b).to_f32()),
        "F32" => out.iter_mut().zip(src.as_chunks::<4>().0).for_each(|(o, b)| *o = f32::from_le_bytes(*b)),
        _ => out.iter_mut().zip(src.as_chunks::<8>().0).for_each(|(o, b)| *o = f64::from_le_bytes(*b) as f32),
    }
    Ok(())
}

pub fn to_f32(dtype: &str, src: &[u8]) -> Result<Vec<f32>> {
    let mut v = vec![0f32; src.len() / size(dtype)?];
    load(dtype, src, &mut v)?;
    Ok(v)
}

/// Nearest BF16, ties to even, as PyTorch rounds.
#[inline]
pub fn bf16_bits(x: f32) -> u16 {
    if x.is_nan() {
        return 0x7fc0;
    }
    let b = x.to_bits();
    ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16
}

/// Round `w` over the old values in `dst`; the number of finite values that stopped being so.
pub(crate) fn store(dtype: &str, w: &[f32], dst: &mut [u8]) -> Result<usize> {
    ensure!(dst.len() == w.len() * size(dtype)?, "size mismatch");
    let mut bad = 0;
    match dtype {
        "BF16" => {
            for (d, &x) in dst.as_chunks_mut::<2>().0.iter_mut().zip(w) {
                let (old, new) = (u16::from_le_bytes(*d), bf16_bits(x));
                bad += (new & 0x7f80 == 0x7f80 && old & 0x7f80 != 0x7f80) as usize;
                *d = new.to_le_bytes();
            }
        }
        "F16" => {
            for (d, &x) in dst.as_chunks_mut::<2>().0.iter_mut().zip(w) {
                let (old, new) = (f16::from_le_bytes(*d), f16::from_f32(x));
                bad += (!new.is_finite() && old.is_finite()) as usize;
                *d = new.to_le_bytes();
            }
        }
        "F32" => {
            for (d, &x) in dst.as_chunks_mut::<4>().0.iter_mut().zip(w) {
                bad += (!x.is_finite() && f32::from_le_bytes(*d).is_finite()) as usize;
                *d = x.to_le_bytes();
            }
        }
        _ => bail!("dtype {dtype} cannot be edited"),
    }
    Ok(bad)
}
