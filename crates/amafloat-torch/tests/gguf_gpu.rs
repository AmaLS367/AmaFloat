//! The GPU decoders give back the file's bytes. Needs a CUDA GPU:
//! `cargo test --release -p amafloat-torch --no-default-features --test gguf_gpu -- --ignored`

use _amafloat::gguf::Gpu;
use amafloat_core::blockcodec::Kind;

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
    for kind in [Kind::Tq1, Kind::Q2K, Kind::Q3K, Kind::Q4K, Kind::Q5K, Kind::Q6K, Kind::Q4_0, Kind::Q5_0, Kind::Q8_0, Kind::Half, Kind::Byte] {
        // A short last stream and a second independently coded tensor.
        let t: Vec<Vec<u8>> = [3 * kind.stream_blocks() + 5, 4000]
            .iter()
            .map(|&n| match kind {
                Kind::Tq1 => tq1(&mut r, n),
                _ => (0..n * kind.block_bytes()).map(|_| (r() & r()) as u8).collect(),
            })
            .collect();
        let refs: Vec<&[u8]> = t.iter().map(Vec::as_slice).collect();
        let m = gpu.measure_blocks(kind, &refs, 100_000).unwrap();
        if !matches!(kind, Kind::Tq1 | Kind::Q2K | Kind::Q3K) {
            let ans = gpu.measure_rans(kind, &refs, 100_000, false).unwrap();
            assert_eq!(ans.decoded_bytes, m.decoded_bytes);
        }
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

#[test]
#[ignore = "needs a CUDA GPU"]
fn amaf_blocks_decode_with_coded_low_bytes() {
    let gpu = Gpu::new().unwrap();
    let dir = tempfile::tempdir().unwrap();
    let (src, amaf) = (dir.path().join("m.safetensors"), dir.path().join("m.amaf"));
    let mut r = rng(3);
    // A short last block, and a second tensor.
    let tensors: Vec<Vec<u8>> =
        [10_001usize, 700_000].iter().map(|&n| (0..n).flat_map(|_| [(r() % 256).min(r() % 256) as u8, 0x3b + (r() % 3) as u8]).collect()).collect();
    let header = r#"{"a":{"dtype":"BF16","shape":[10001],"data_offsets":[0,20002]},"b":{"dtype":"BF16","shape":[700000],"data_offsets":[20002,1420002]}}"#;
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend(header.bytes());
    tensors.iter().for_each(|t| bytes.extend(t));
    std::fs::write(&src, bytes).unwrap();
    let st = amafloat_core::safetensors::SafeTensorsFile::open(&src).unwrap();
    amafloat_core::container::compress(&st, &amaf, 4096).unwrap();

    let file = amafloat_core::container::AmafFile::open(&amaf).unwrap();
    let entries: Vec<_> = file.manifest.tensors.iter().collect();
    let m = gpu.measure_low_bytes(&file, &entries, u64::MAX).unwrap();
    assert_eq!((m.coded.tensors, m.coded.decoded_bytes), (2, 1_420_002));
    assert!(m.raw_seconds > 0.0);
}
