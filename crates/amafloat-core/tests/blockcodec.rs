//! Block Huffman coding of GGUF quantized tensors: exact round trip, honest refusal.

use amafloat_core::blockcodec::{Kind, STREAM_BLOCKS, Tables};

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
    let mut t = [1u8; 256];
    for x in t.iter_mut().skip(84) {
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
    [1, STREAM_BLOCKS, 3 * STREAM_BLOCKS + 5, 700]
        .iter()
        .map(|&n| match kind {
            Kind::Tq1 => (0..n).flat_map(|_| tq1_block(&mut r)).collect(),
            _ => skewed(&mut r, n * kind.block_bytes()),
        })
        .collect()
}

#[test]
fn every_kind_restores_every_byte() {
    for kind in [Kind::Tq1, Kind::Q2K, Kind::Q3K] {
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
    let per = STREAM_BLOCKS * 54;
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
