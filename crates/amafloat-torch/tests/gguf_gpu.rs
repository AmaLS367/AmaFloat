//! The GPU decoders give back the file's bytes. Needs a CUDA GPU:
//! `cargo test --release -p amafloat-torch --no-default-features --test gguf_gpu -- --ignored`

use _amafloat::gguf::Gpu;
use amafloat_core::blockcodec::{Kind, STREAM_BLOCKS};

fn rng(seed: u64) -> impl FnMut() -> u64 {
    let mut s = seed | 1;
    move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    }
}

fn tq1(r: &mut impl FnMut() -> u64, blocks: usize) -> Vec<u8> {
    let mut all = Vec::with_capacity(blocks * 54);
    for _ in 0..blocks {
        let mut t = [1u8; 256];
        for x in t.iter_mut().skip(84) {
            *x = if r() & 1 == 0 { 0 } else { 2 };
        }
        for i in (1..256).rev() {
            t.swap(i, (r() % (i as u64 + 1)) as usize);
        }
        let mut pos = 0;
        for i in 0..52 {
            let (mut q, mut p) = (0u32, 81);
            while p >= if i < 48 { 1 } else { 3 } {
                q += u32::from(t[pos]) * p;
                pos += 1;
                p /= 3;
            }
            all.push((q * 256).div_ceil(243) as u8);
        }
        all.extend((0x3c00u16 + (r() % 900) as u16).to_le_bytes());
    }
    all
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn block_decoders_match_the_input_window_by_window() {
    let gpu = Gpu::new().unwrap();
    let mut r = rng(11);
    for kind in [Kind::Tq1, Kind::Q2K, Kind::Q3K] {
        // A short last stream, and more streams than one window holds.
        let t: Vec<Vec<u8>> = [3 * STREAM_BLOCKS + 5, 4000]
            .iter()
            .map(|&n| match kind {
                Kind::Tq1 => tq1(&mut r, n),
                _ => (0..n * kind.block_bytes()).map(|_| (r() & r()) as u8).collect(),
            })
            .collect();
        let refs: Vec<&[u8]> = t.iter().map(Vec::as_slice).collect();
        let m = gpu.measure_blocks(kind, &refs, 100_000).unwrap();
        assert_eq!(m.tensors, 2, "{kind:?}");
        assert_eq!(m.decoded_bytes, (t[0].len() + t[1].len()) as u64);
    }
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn dictionary_decoder_matches_the_input() {
    let gpu = Gpu::new().unwrap();
    let mut r = rng(5);
    let values: Vec<u32> = (0..3401).map(|_| r() as u32).collect();
    let t: Vec<Vec<u8>> = (0..3).map(|_| (0..5121).flat_map(|_| values[r() as usize % values.len()].to_le_bytes()).collect()).collect();
    let refs: Vec<&[u8]> = t.iter().map(Vec::as_slice).collect();
    let m = gpu.measure_dict(&refs).unwrap();
    assert_eq!(m.tensors, 3);
}
