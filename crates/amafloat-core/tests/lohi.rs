//! Low bytes of BF16 coded by the high byte.

use amafloat_core::lohi::{self, TOP_BITS};

/// `(hi, lo)` planes where the top bits of `lo` are skewed for the common `hi` values.
fn planes(n: usize) -> (Vec<u8>, Vec<u8>) {
    let mut s = 0x9e37_79b9u32;
    let mut r = move || {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        s
    };
    (0..n)
        .map(|_| {
            let hi = [0x3b, 0x3c, 0xbc, 0x80][r() as usize % 4] as u8;
            let top = if hi == 0x80 { r() % 32 } else { (r() % 32).min(r() % 32).min(r() % 32) };
            (hi, (top << (8 - TOP_BITS)) as u8 | (r() % (1 << (8 - TOP_BITS))) as u8)
        })
        .unzip()
}

#[test]
fn restores_every_low_byte_and_saves() {
    for (n, block) in [(1, 4096), (4096, 4096), (100_001, 4096), (5000, 128)] {
        let (hi, lo) = planes(n);
        let c = lohi::encode(&hi, &lo, block).unwrap();
        assert_eq!(c.decode(&hi).unwrap(), lo, "n = {n}");
        if n > 50_000 {
            assert!(c.bytes() < n as u64 * 98 / 100, "{} of {n}", c.bytes());
        }
    }
}

#[test]
fn uniform_low_bytes_cost_no_tables() {
    let hi = vec![7u8; 100_000];
    let lo: Vec<u8> = (0..100_000u32).map(|i| (i.wrapping_mul(2_654_435_761) >> 24) as u8).collect();
    let c = lohi::encode(&hi, &lo, 4096).unwrap();
    assert_eq!(c.tables.len(), 256, "directory only");
    assert_eq!(c.decode(&hi).unwrap(), lo);
}

#[test]
fn bad_input_is_an_error_not_a_panic() {
    assert!(lohi::encode(&[0; 4], &[0; 5], 4096).is_err());
    assert!(lohi::encode(&[0; 4], &[0; 4], 0).is_err());
    let (hi, lo) = planes(10_000);
    let mut c = lohi::encode(&hi, &lo, 4096).unwrap();
    assert!(c.decode(&hi[1..]).is_err());
    c.offsets[1] = u32::MAX;
    assert!(c.decode(&hi).is_err());
}

#[test]
fn a_coded_tensor_is_walked_in_bounded_chunks() {
    use amafloat_core::codec::encode_bf16;
    let (hi, lo) = planes(10_000);
    let data: Vec<u8> = hi.iter().zip(&lo).flat_map(|(&h, &l)| [l, h]).collect();
    let e = encode_bf16(&data, 128).unwrap();
    let crc = crc32fast::hash(&data);
    let (mut got, mut firsts) = (Vec::new(), Vec::new());
    lohi::for_each_chunk(&e.view(), Some(crc), 1000, |first_block, h, l| {
        assert!(h.len() <= 1024 && h.len() == l.len());
        firsts.push(first_block);
        got.extend(h.iter().zip(l).flat_map(|(&h, &l)| [l, h]));
        Ok(())
    })
    .unwrap();
    assert_eq!(got, data);
    // Chunks are whole blocks: 1000 values round up to 8 blocks of 128.
    assert_eq!(&firsts[..3], &[0, 8, 16]);
    assert!(lohi::for_each_chunk(&e.view(), Some(crc ^ 1), 1000, |_, _, _| Ok(())).is_err());
}
