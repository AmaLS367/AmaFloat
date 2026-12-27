//! Block Huffman coding of GGUF quantized tensors: exact round trip, honest refusal.

use amafloat_core::blockcodec::{Kind, Tables};

fn rng(seed: u64) -> impl FnMut() -> u64 {
    let mut s = seed | 1;
    move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    }
}

/// Canonical TQ1 block: 84 zero-valued trits out of 256, few distinct scales.
fn tq1_block(r: &mut impl FnMut() -> u64) -> [u8; 54] {
    ternary_block(r, 84)
}

fn ternary_block(r: &mut impl FnMut() -> u64, zeros: usize) -> [u8; 54] {
    let mut t = [1u8; 256];
    for x in t.iter_mut().skip(zeros) {
        *x = if r() & 1 == 0 { 0 } else { 2 };
    }
    for i in (1..256).rev() {
        t.swap(i, (r() % (i as u64 + 1)) as usize);
    }
    let mut out = [0u8; 54];
    let mut pos = 0;
    for (i, b) in out.iter_mut().enumerate().take(52) {
        let (mut q, mut p) = (0u32, 81);
        while p >= if i < 48 { 1 } else { 3 } {
            q += u32::from(t[pos]) * p;
            pos += 1;
            p /= 3;
        }
        *b = (q * 256).div_ceil(243) as u8;
    }
    out[52..].copy_from_slice(&(0x3c00u16 + (r() % 7) as u16).to_le_bytes());
    out
}

/// Skewed bytes, so that every field has something to gain.
fn skewed(r: &mut impl FnMut() -> u64, len: usize) -> Vec<u8> {
    (0..len).map(|_| (r() & r() & r()) as u8).collect()
}

fn tensors(kind: Kind) -> Vec<Vec<u8>> {
    let mut r = rng(0x5eed);
    [1, kind.stream_blocks(), 3 * kind.stream_blocks() + 5, 700.max(16 * kind.stream_blocks())]
        .iter()
        .map(|&n| match kind {
            Kind::Tq1 => (0..n).flat_map(|_| tq1_block(&mut r)).collect(),
            _ => skewed(&mut r, n * kind.block_bytes()),
        })
        .collect()
}

#[test]
fn every_kind_restores_every_byte() {
    for kind in [Kind::Tq1, Kind::Q2K, Kind::Q3K, Kind::Q4K, Kind::Q5K, Kind::Q6K, Kind::Q4_0, Kind::Q5_0, Kind::Q8_0, Kind::Half, Kind::Byte] {
        let t = tensors(kind);
        let refs: Vec<&[u8]> = t.iter().map(Vec::as_slice).collect();
        let tables = Tables::build(kind, &refs).unwrap().unwrap();
        for original in &t {
            let coded = tables.encode(original).unwrap();
            assert_eq!(&tables.decode(&coded).unwrap(), original, "{kind:?}");
        }
        let big = tables.encode(&t[3]).unwrap();
        assert!(big.bytes() < t[3].len() as u64, "{kind:?}: {} >= {}", big.bytes(), t[3].len());
    }
}

#[test]
fn a_window_of_streams_decodes_on_its_own() {
    let t = tensors(Kind::Tq1);
    let tables = Tables::build(Kind::Tq1, &[&t[3]]).unwrap().unwrap();
    let coded = tables.encode(&t[3]).unwrap();
    let window = tables.decode_streams(&coded, 2, 3).unwrap();
    let per = Kind::Tq1.stream_blocks() * 54;
    assert_eq!(window, t[3][2 * per..5 * per]);
    assert!(tables.decode_streams(&coded, coded.streams(), 1).is_err());
}

#[test]
fn input_that_cannot_be_coded_exactly_is_refused() {
    let t = tensors(Kind::Tq1);
    let mut non_canonical = t[3].clone();
    non_canonical[0] = 1; // no trit triple packs to this byte
    assert!(Tables::build(Kind::Tq1, &[&non_canonical]).unwrap().is_none());
    assert!(Tables::build(Kind::Tq1, &[&t[3][..53]]).is_err());
    assert!(Tables::build(Kind::Tq1, &[]).unwrap().is_none());
    // Tables of one group cannot code a symbol they never saw.
    let tables = Tables::build(Kind::Tq1, &[&t[0]]).unwrap().unwrap();
    assert!(tables.encode(&t[3]).is_err());
}

#[test]
fn a_damaged_stream_is_an_error_not_a_panic() {
    let t = tensors(Kind::Q2K);
    let tables = Tables::build(Kind::Q2K, &[&t[3]]).unwrap().unwrap();
    let mut coded = tables.encode(&t[3]).unwrap();
    coded.offsets[1] = u32::MAX;
    assert!(tables.decode(&coded).is_err());
}

#[test]
fn zero_point_selects_the_pair_table_without_storing_a_selector() {
    // The same marginal codes in both tensors. Vary the scale ratio so
    // that only one of them can predict each pair from the zero point.
    for kind in [Kind::Q4K, Kind::Q5K] {
        let mut aligned = Vec::new();
        let mut blind = Vec::new();
        for i in 0..4096 {
            let mut b = vec![0u8; kind.block_bytes()];
            b[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
            b[2..4].copy_from_slice(&0x3c00u16.to_le_bytes());
            let z = if kind == Kind::Q4K { 4 + i % 7 } else { 10 + i % 12 } as u8;
            b[4..8].fill(1);
            b[8..12].fill(z);
            b[12..16].fill(1 | (z << 4));
            if kind == Kind::Q5K && z >= 16 {
                b[8..12].fill(64 | z);
                b[16..48].fill(255);
            }
            b[kind.block_bytes() - 128..].fill((z & 15) * 17);
            aligned.extend_from_slice(&b);
            b[2..4].fill(0);
            blind.extend_from_slice(&b);
        }
        let cost = |data: &[u8]| {
            let tables = Tables::build(kind, &[data]).unwrap().unwrap();
            let encoded = tables.encode(data).unwrap();
            assert_eq!(tables.decode(&encoded).unwrap(), data);
            encoded.bytes() + tables.bytes()
        };
        assert!(cost(&aligned) + 65536 < cost(&blind), "{kind:?}");
    }
}

#[test]
fn flat_scale_handles_more_symbols_than_a_15_bit_table_can_hold() {
    let mut data = vec![0; 110 * 32769];
    for (i, block) in data.as_chunks_mut::<110>().0.iter_mut().enumerate() {
        block[108..].copy_from_slice(&(i as u16).to_le_bytes());
    }
    let tables = Tables::build(Kind::Q3K, &[&data]).unwrap().unwrap();
    let coded = tables.encode(&data).unwrap();
    assert_eq!(tables.decode(&coded).unwrap(), data);
}

#[test]
fn half_preserves_every_bit_pattern_and_partial_streams() {
    let mut data: Vec<u8> = (0..=u16::MAX).flat_map(u16::to_le_bytes).collect();
    data.extend([1, 128]);
    let tables = Tables::build(Kind::Half, &[&data]).unwrap().unwrap();
    let mut coded = tables.encode(&data).unwrap();
    assert_eq!(tables.decode(&coded).unwrap(), data);
    assert_eq!(tables.decode_streams(&coded, coded.streams() - 1, 1).unwrap(), [1, 128]);
    assert!(tables.decode_streams(&coded, 1, usize::MAX).is_err());
    coded.offsets[1] -= 1;
    assert!(tables.decode_streams(&coded, 0, 1).is_err());
}

#[test]
fn rans_is_exact_with_extremes_absent_repeated_or_at_each_position() {
    let mut random = rng(31);
    for kind in [Kind::Q4K, Kind::Q5K, Kind::Q6K, Kind::Q4_0, Kind::Q5_0, Kind::Q8_0, Kind::Half, Kind::Byte] {
        let size = kind.block_bytes();
        let mut data: Vec<u8> = (0..size * (kind.stream_blocks() * 5 + 3)).map(|_| random() as u8).collect();
        data[..size].fill(0);
        data[size..2 * size].fill(255);
        if kind == Kind::Q8_0 {
            for (j, b) in data.chunks_exact_mut(size).skip(2).take(32).enumerate() {
                b[2..].fill(5);
                b[2 + j] = if j % 2 == 0 { 127 } else { 129 };
            }
        }
        let t = Tables::build_rans(kind, &[&data], true).unwrap().unwrap();
        let mut c = t.encode(&data).unwrap();
        assert_eq!(t.decode(&c).unwrap(), data, "{kind:?}");
        assert_eq!(t.decode_streams(&c, 5, 1).unwrap(), data[data.len() - 3 * size..]);
        c.words[0] = 0;
        assert!(t.decode(&c).is_err());
    }
}

#[test]
fn paired_ternary_ranks_preserve_dense_sparse_and_odd_tails() {
    let mut r = rng(8);
    for zeros in [0, 1, 2, 32, 63, 83, 84, 85, 127, 128, 192, 254, 255, 256] {
        let data: Vec<u8> = (0..131).flat_map(|_| ternary_block(&mut r, zeros)).collect();
        let t = Tables::build(Kind::Tq1, &[&data]).unwrap().unwrap();
        let c = t.encode(&data).unwrap();
        assert_eq!(t.decode(&c).unwrap(), data, "{zeros}");
        if zeros == 84 {
            // The first 128 blocks share 64 * 803 rank/sign bits. Even
            // with literal scales there is no extra per-part count field.
            assert!(c.offsets[1] <= (64u32 * 803 + 128 * 16).div_ceil(32));
            assert!(t.encode(&ternary_block(&mut r, 85)).is_err());
        }
    }
}
