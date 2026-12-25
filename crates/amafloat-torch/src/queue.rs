//! Huffman-coded 8-bit tensors (e.g. int8 weights): encode on the CPU, decode a whole tensor
//! on the GPU (`byte_decode_<nt>` in `kernels/flat.cu`).
//!
//! The `n` bytes, zero-padded, are `runs` runs of [`K`](crate::K) bytes; warp `w` of `warps`
//! decodes runs `[w runs / warps, (w + 1) runs / warps)`. Lane `l` owns bytes `8 l .. 8 l + 8`
//! of every run: one canonical Huffman stream (MSB-first, codes of at most [`LB`] bits).
//!
//! Dense alphabets gain only ~10 %, so padding every stream to the longest one of its slice (as
//! the BF16 layout does) would cost a good part of it. Here the 32 streams of a warp share one
//! queue of 32-bit words: before every 2 symbols, the lanes with fewer than `2 LB` valid bits
//! take the next words of the queue, in lane order. The encoder replays the same schedule.

use amafloat_core::huffman::{Codebook, code_lengths};
use anyhow::{Result, ensure};
use rayon::prelude::*;

use crate::{K, align};

/// Code length limit = LUT index bits.
pub const LB: u32 = 12;
/// Default runs per warp: smaller = more threads, larger = fewer unused bits at the stream ends.
pub const RUNS: usize = 128;
const LANES: usize = 32;
const CHUNK: usize = K / LANES;

/// One encoded tensor. `blob` = LUT (`1 << LB` u16: `len | sym << 8`) | `warps + 1` word
/// offsets (u32) | queues, each part 256-byte aligned; the offsets are bytes into `blob`.
pub struct Encoded {
    pub n: usize,
    pub runs: usize,
    pub warps: usize,
    pub blob: Vec<u8>,
    pub off_lut: usize,
    pub off_off: usize,
    pub off_stream: usize,
}

fn warp_runs(runs: usize, warps: usize, w: usize) -> std::ops::Range<usize> {
    w * runs / warps..(w + 1) * runs / warps
}

/// Encode bytes `src`; `per_warp` runs per warp (0 = [`RUNS`]).
pub fn encode(src: &[u8], per_warp: usize) -> Result<Encoded> {
    ensure!(!src.is_empty(), "empty tensor");
    let n = src.len();
    let runs = n.div_ceil(K);
    let warps = runs.div_ceil(if per_warp == 0 { RUNS } else { per_warp });
    let at = |i: usize| src.get(i).copied().unwrap_or(0) as usize;

    let mut hist = src
        .par_chunks(1 << 20)
        .map(|c| {
            let mut h = [0u64; 256];
            c.iter().for_each(|&b| h[b as usize] += 1);
            h
        })
        .reduce(|| [0u64; 256], |a, b| std::array::from_fn(|i| a[i] + b[i]));
    hist[0] += (runs * K - n) as u64;
    let lengths = code_lengths(&hist, LB);
    let cb = Codebook::from_lengths(&lengths)?;
    let lut: Vec<u16> = cb.lut.iter().map(|e| e >> 8 | (e & 0xff) << 8).collect();
    ensure!(lut.len() == 1 << LB, "unexpected code table");

    let queues: Vec<Vec<u32>> = (0..warps)
        .into_par_iter()
        .map(|w| {
            let mine = warp_runs(runs, warps, w);
            let mut words: Vec<Vec<u32>> = (0..LANES).map(|_| Vec::with_capacity(mine.len() * CHUNK / 4 + 1)).collect();
            for (l, ws) in words.iter_mut().enumerate() {
                let (mut buf, mut cnt) = (0u64, 0u32);
                for r in mine.clone() {
                    for e in 0..CHUNK {
                        let s = at(r * K + l * CHUNK + e);
                        let len = lengths[s] as u32;
                        buf = buf << len | cb.codes[s] as u64;
                        cnt += len;
                        if cnt >= 32 {
                            cnt -= 32;
                            ws.push((buf >> cnt) as u32);
                        }
                    }
                }
                if cnt > 0 {
                    ws.push((buf << (32 - cnt)) as u32);
                }
            }
            // Replay the decoder's refills to order the words.
            let mut queue = Vec::with_capacity(words.iter().map(Vec::len).sum::<usize>() + LANES);
            let (mut next, mut cnt) = ([0usize; LANES], [0u32; LANES]);
            for r in mine {
                for e in (0..CHUNK).step_by(2) {
                    for l in 0..LANES {
                        if cnt[l] < 2 * LB {
                            queue.push(words[l].get(next[l]).copied().unwrap_or(0));
                            next[l] += 1;
                            cnt[l] += 32;
                        }
                        let i = r * K + l * CHUNK + e;
                        cnt[l] -= lengths[at(i)] as u32 + lengths[at(i + 1)] as u32;
                    }
                }
            }
            queue
        })
        .collect();

    let mut off = Vec::with_capacity(warps + 1);
    let mut total = 0usize;
    for q in &queues {
        off.push(total as u32);
        total += q.len();
    }
    ensure!(total <= u32::MAX as usize, "stream exceeds 16 GiB");
    off.push(total as u32);

    let mut blob = Vec::with_capacity(total * 4 + off.len() * 4 + lut.len() * 2 + 1024);
    blob.extend_from_slice(bytemuck::cast_slice(&lut));
    let off_off = align(&mut blob);
    blob.extend_from_slice(bytemuck::cast_slice(&off));
    let off_stream = align(&mut blob);
    for q in &queues {
        blob.extend_from_slice(bytemuck::cast_slice(q));
    }
    align(&mut blob);
    Ok(Encoded { n, runs, warps, blob, off_lut: 0, off_off, off_stream })
}

/// CPU replica of the GPU decoder: the `n` bytes of an [`Encoded`] blob.
pub fn decode_cpu(blob: &[u8], n: usize, runs: usize, warps: usize, off: [usize; 3]) -> Result<Vec<u8>> {
    let [off_lut, off_off, off_stream] = off;
    ensure!(n <= runs * K && (warps > 0 || n == 0), "bad geometry");
    let part = |a: usize, len: usize| a.checked_add(len).and_then(|b| blob.get(a..b)).ok_or_else(|| anyhow::anyhow!("blob too short"));
    let lut: Vec<u16> = bytemuck::pod_collect_to_vec(part(off_lut, 2 << LB)?);
    let slices: Vec<u32> = bytemuck::pod_collect_to_vec(part(off_off, (warps + 1) * 4)?);
    let stream = blob.get(off_stream..).unwrap_or(&[]);
    let mut out = vec![0u8; runs * K];
    // Warps own consecutive runs: split the output at their borders.
    let mut parts = Vec::with_capacity(warps);
    let mut rest = &mut out[..];
    for w in 0..warps {
        let (a, b) = rest.split_at_mut(warp_runs(runs, warps, w).len() * K);
        parts.push(a);
        rest = b;
    }
    parts.into_par_iter().enumerate().try_for_each(|(w, out)| -> Result<()> {
        let mut p = slices[w] as usize * 4;
        let (mut buf, mut cnt) = ([0u64; LANES], [0u32; LANES]);
        for run in out.as_chunks_mut::<K>().0 {
            for e in (0..CHUNK).step_by(2) {
                for l in 0..LANES {
                    if cnt[l] < 2 * LB {
                        let word = stream.get(p..p + 4).ok_or_else(|| anyhow::anyhow!("stream too short"))?;
                        buf[l] |= (u32::from_le_bytes(word.try_into().unwrap()) as u64) << (32 - cnt[l]);
                        p += 4;
                        cnt[l] += 32;
                    }
                    for i in 0..2 {
                        let ent = lut[(buf[l] >> (64 - LB)) as usize];
                        let len = (ent & 0xff) as u32;
                        ensure!(len > 0 && len <= cnt[l], "corrupt stream");
                        buf[l] <<= len;
                        cnt[l] -= len;
                        run[l * CHUNK + e + i] = (ent >> 8) as u8;
                    }
                }
            }
        }
        Ok(())
    })?;
    out.truncate(n);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_cpu() {
        let mut s = 0x9e37_79b9u32;
        let mut rnd = || {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            s
        };
        for n in [1usize, 255, 256, 257, 40_000, 300_001] {
            for kind in 0..3 {
                let src: Vec<u8> = (0..n)
                    .map(|_| match kind {
                        0 => 7,                                                          // one symbol
                        1 => rnd() as u8,                                                // incompressible
                        _ => (0..6).map(|_| rnd() as i32 % 24).sum::<i32>() as i8 as u8, // bell-shaped
                    })
                    .collect();
                let e = encode(&src, 16).unwrap();
                let off = [e.off_lut, e.off_off, e.off_stream];
                assert_eq!(decode_cpu(&e.blob, n, e.runs, e.warps, off).unwrap(), src, "n = {n}, kind {kind}");
                assert!(decode_cpu(&e.blob[..e.off_stream], n, e.runs, e.warps, off).is_err());
            }
        }
    }
}
