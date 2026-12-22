//! GGUF v2/v3 header: tensor names, types and where their bytes are.

use anyhow::{Context, Result, bail, ensure};

use crate::model::TensorRef;

struct Reader<'a> {
    b: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: u64) -> Result<&'a [u8]> {
        ensure!(n <= (self.b.len() - self.pos) as u64, "truncated GGUF header");
        let s = &self.b[self.pos..self.pos + n as usize];
        self.pos += n as usize;
        Ok(s)
    }

    fn uint(&mut self, size: u64) -> Result<u64> {
        let mut x = [0u8; 8];
        x[..size as usize].copy_from_slice(self.take(size)?);
        Ok(u64::from_le_bytes(x))
    }

    fn string(&mut self) -> Result<String> {
        let n = self.uint(8)?;
        Ok(String::from_utf8_lossy(self.take(n)?).into_owned())
    }

    /// Skips a metadata value; returns it when it is an unsigned integer.
    fn value(&mut self, ty: u64, depth: u32) -> Result<Option<u64>> {
        let size = match ty {
            0 | 1 | 7 => 1,
            2 | 3 => 2,
            4..=6 => 4,
            10..=12 => 8,
            8 => {
                self.string()?;
                return Ok(None);
            }
            9 => {
                ensure!(depth < 4, "GGUF arrays nested too deeply");
                let elem = self.uint(4)?;
                for _ in 0..self.uint(8)? {
                    self.value(elem, depth + 1)?;
                }
                return Ok(None);
            }
            _ => bail!("unknown GGUF metadata type {ty}"),
        };
        let x = self.uint(size)?;
        Ok(matches!(ty, 0 | 2 | 4 | 10).then_some(x))
    }
}

/// Bytes per 256-weight block of the quantized types that are coded.
fn quant_block(ty: u64) -> Option<u64> {
    match ty {
        10 => Some(84),  // Q2_K
        11 => Some(110), // Q3_K
        34 => Some(54),  // TQ1_0
        _ => None,
    }
}

/// Tensors and, for each, its byte range in the file.
pub(crate) fn parse(b: &[u8]) -> Result<(Vec<TensorRef>, Vec<(usize, usize)>)> {
    let mut r = Reader { b, pos: 0 };
    ensure!(r.take(4)? == b"GGUF", "not a GGUF file");
    let version = r.uint(4)?;
    ensure!(version == 2 || version == 3, "unsupported GGUF version {version}");
    let n_tensors = r.uint(8)?;
    let n_kv = r.uint(8)?;
    let mut align = 32;
    for _ in 0..n_kv {
        let key = r.string()?;
        let ty = r.uint(4)?;
        let v = r.value(ty, 0)?;
        match (key.as_str(), v) {
            ("general.alignment", Some(a)) => align = a,
            ("split.count", Some(n)) => ensure!(n <= 1, "split GGUF ({n} parts) is not supported: merge it first"),
            _ => {}
        }
    }
    ensure!(align > 0 && align <= 1 << 20, "bad GGUF alignment {align}");

    let mut raw = Vec::new();
    for _ in 0..n_tensors {
        let name = r.string()?;
        let n_dims = r.uint(4)?;
        ensure!(n_dims <= 8, "tensor {name}: {n_dims} dimensions");
        let mut shape = (0..n_dims).map(|_| r.uint(8)).collect::<Result<Vec<_>>>()?;
        shape.reverse();
        let ty = r.uint(4)?;
        let offset = r.uint(8)?;
        raw.push((name, shape, ty, offset));
    }

    let base = (r.pos as u64).next_multiple_of(align);
    let len = b.len() as u64;
    let mut starts: Vec<u64> = raw.iter().map(|t| t.3).collect();
    starts.sort_unstable();

    let mut tensors = Vec::with_capacity(raw.len());
    let mut ranges = Vec::with_capacity(raw.len());
    for (name, shape, ty, offset) in raw {
        let start = base.checked_add(offset).filter(|&s| s <= len).with_context(|| format!("tensor {name}: offset past end of file"))?;
        let known = match ty {
            0 => Some(("F32", 4)),
            1 => Some(("F16", 2)),
            30 => Some(("BF16", 2)),
            _ => None,
        };
        let (dtype, bytes) = match known {
            Some((dtype, size)) => {
                let bytes = shape.iter().try_fold(size, |a: u64, &d| a.checked_mul(d)).with_context(|| format!("tensor {name}: size overflows"))?;
                (dtype.to_string(), bytes)
            }
            // Quantized rows are whole 256-weight blocks.
            None if quant_block(ty).is_some() && shape.last().is_some_and(|&d| d % 256 == 0) => {
                let blocks = shape.iter().try_fold(1u64, |a, &d| a.checked_mul(d)).with_context(|| format!("tensor {name}: size overflows"))? / 256;
                let bytes = blocks.checked_mul(quant_block(ty).unwrap_or(0)).with_context(|| format!("tensor {name}: size overflows"))?;
                (format!("ggml:{ty}"), bytes)
            }
            None => {
                let next = starts.get(starts.partition_point(|&s| s <= offset)).map_or(len, |&s| base.saturating_add(s).min(len));
                (format!("ggml:{ty}"), next.saturating_sub(start))
            }
        };
        ensure!(bytes <= len - start, "tensor {name}: data past end of file");
        ranges.push((start as usize, (start + bytes) as usize));
        tensors.push(TensorRef { name, dtype, shape, stored_bytes: bytes });
    }
    Ok((tensors, ranges))
}
