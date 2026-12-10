//! Property tests (lossless roundtrips on random data) and corruption tests: a damaged
//! `.amaf` must fail with an error, never panic, and never decode to wrong bytes.

use std::io::Write;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};

use amafloat_core::codec::{decode_bf16, decode_bf16_range, encode_bf16};
use amafloat_core::container::{self, AmafFile, TAIL};
use amafloat_core::huffman::Codebook;
use amafloat_core::safetensors::SafeTensorsFile;
use amafloat_core::varbit::{decode_u64, encode_u64};
use proptest::prelude::*;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n.max(1) as u64) as usize
    }
    fn gauss(&mut self) -> f64 {
        let u1 = ((self.next() >> 11) as f64 / (1u64 << 53) as f64).max(1e-300);
        let u2 = (self.next() >> 11) as f64 / (1u64 << 53) as f64;
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }
}

fn tmp_dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("amaf_{tag}_{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// A `.safetensors` file; tensors are laid out in the given order.
fn write_safetensors(path: &Path, tensors: &[(String, &str, Vec<u64>, Vec<u8>)]) {
    let mut header = serde_json::Map::new();
    let mut off = 0u64;
    for (name, dtype, shape, bytes) in tensors {
        let end = off + bytes.len() as u64;
        header.insert(
            name.clone(),
            serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [off, end]}),
        );
        off = end;
    }
    let h = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
    let mut f = std::fs::File::create(path).unwrap();
    f.write_all(&(h.len() as u64).to_le_bytes()).unwrap();
    f.write_all(&h).unwrap();
    for (_, _, _, b) in tensors {
        f.write_all(b).unwrap();
    }
}

/// Weight-like tensors of several dtypes (all codecs and plane modes get used).
fn sample_tensors(seed: u64, n: usize) -> Vec<(String, &'static str, Vec<u64>, Vec<u8>)> {
    let mut r = Rng(seed | 1);
    let g: Vec<f64> = (0..n).map(|_| r.gauss() * 0.02).collect();
    let bf16 = g.iter().flat_map(|&x| (((x as f32).to_bits() >> 16) as u16).to_le_bytes()).collect();
    let f32b = g.iter().flat_map(|&x| (x as f32).to_le_bytes()).collect();
    let i8b = g.iter().map(|&x| (x * 500.0).clamp(-127.0, 127.0) as i8 as u8).collect();
    let zeros = vec![0u8; n * 2];
    let rand: Vec<u8> = (0..n).map(|_| r.next() as u8).collect();
    let s = vec![n as u64];
    vec![
        ("a.bf16".into(), "BF16", s.clone(), bf16),
        ("b.f32".into(), "F32", s.clone(), f32b),
        ("c.i8".into(), "I8", s.clone(), i8b),
        ("d.zeros".into(), "F16", s.clone(), zeros),
        ("e.random".into(), "U8", s.clone(), rand),
        ("f.empty".into(), "BF16", vec![0], vec![]),
        ("g.other".into(), "F8_E8M0", vec![3], vec![1, 2, 3]),
    ]
}

/// Compressed bytes of `tensors`, plus the source file's bytes.
fn compress_bytes(tag: &str, tensors: &[(String, &str, Vec<u64>, Vec<u8>)], block: u32) -> (Vec<u8>, Vec<u8>) {
    let d = tmp_dir(tag);
    let (src, dst) = (d.join("m.safetensors"), d.join("m.amaf"));
    write_safetensors(&src, tensors);
    let st = SafeTensorsFile::open(&src).unwrap();
    container::compress(&st, &dst, block).unwrap();
    let out = (std::fs::read(&dst).unwrap(), std::fs::read(&src).unwrap());
    let _ = std::fs::remove_dir_all(&d);
    out
}

/// The `.safetensors` bytes an `.amaf` decodes to.
fn rebuild(f: &AmafFile) -> anyhow::Result<Vec<u8>> {
    let h = f.manifest.source_header.as_bytes();
    let mut out = (h.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(h);
    for t in &f.manifest.tensors {
        let mut buf = vec![0u8; t.src_len() as usize];
        f.decode_tensor(t, &mut buf)?;
        out.extend_from_slice(&buf);
    }
    Ok(out)
}

/// Opens and fully decodes `bytes`: `Ok(Some(..))` decoded, `Ok(None)` rejected with an
/// error, `Err` panicked.
fn try_decode(bytes: &[u8]) -> Result<Option<Vec<u8>>, String> {
    catch_unwind(AssertUnwindSafe(|| {
        let f = AmafFile::from_bytes(bytes).ok()?;
        f.check().ok()?;
        rebuild(&f).ok()
    }))
    .map_err(|e| {
        e.downcast_ref::<String>()
            .cloned()
            .or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()))
            .unwrap_or_default()
    })
}

/// Manifest bounds of a v3 file: `(offset, len)`.
fn manifest_range(b: &[u8]) -> (usize, usize) {
    let f = &b[b.len() - 32..];
    (
        u64::from_le_bytes(f[..8].try_into().unwrap()) as usize,
        u64::from_le_bytes(f[8..16].try_into().unwrap()) as usize,
    )
}

/// Replace the manifest of a v3 file (and its CRC), as a buggy or hostile writer would.
fn with_manifest(b: &[u8], json: &[u8]) -> Vec<u8> {
    let (moff, _) = manifest_range(b);
    let mut out = b[..moff].to_vec();
    out.extend_from_slice(json);
    out.extend_from_slice(&(moff as u64).to_le_bytes());
    out.extend_from_slice(&(json.len() as u64).to_le_bytes());
    out.extend_from_slice(&crc32fast::hash(json).to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(TAIL);
    out
}

#[test]
fn corrupted_files_fail_cleanly() {
    let (amaf, src) = compress_bytes("corrupt", &sample_tensors(11, 3000), 256);
    assert_eq!(try_decode(&amaf).unwrap().as_deref(), Some(&src[..]));

    let mut r = Rng(0x9e37_79b9_7f4a_7c15);
    let (mut rejected, mut survived) = (0, 0);
    for i in 0..3000 {
        let mut b = amaf.clone();
        match i % 4 {
            // Flip a few bits anywhere.
            0 | 1 => {
                for _ in 0..1 + r.below(4) {
                    let p = r.below(b.len());
                    b[p] ^= 1 << r.below(8);
                }
            }
            // Overwrite a run of bytes.
            2 => {
                let p = r.below(b.len());
                let n = (1 + r.below(64)).min(b.len() - p);
                b[p..p + n].iter_mut().for_each(|x| *x = r.next() as u8);
            }
            // Truncate.
            _ => b.truncate(r.below(b.len())),
        }
        match try_decode(&b) {
            Err(msg) => panic!("iteration {i}: panic on corrupt input: {msg}"),
            Ok(None) => rejected += 1,
            Ok(Some(out)) => {
                // Only harmless damage (alignment padding) may decode, and then exactly.
                assert_eq!(out, src, "iteration {i}: corrupt file decoded to wrong bytes");
                survived += 1;
            }
        }
    }
    assert!(rejected > 2500, "rejected {rejected}, survived {survived}");
}

#[test]
fn hostile_manifests_fail_cleanly() {
    let (amaf, _) = compress_bytes("hostile", &sample_tensors(12, 2000), 300);
    let (moff, mlen) = manifest_range(&amaf);
    let json = &amaf[moff..moff + mlen];
    let mut r = Rng(77);
    // Rewrite single numbers in the manifest (sizes, offsets, lengths, widths).
    let digits: Vec<usize> = (0..json.len()).filter(|&i| json[i].is_ascii_digit()).collect();
    for i in 0..3000 {
        let mut j = json.to_vec();
        let p = digits[r.below(digits.len())];
        match i % 3 {
            0 => j[p] = b'0' + r.below(10) as u8,
            1 => j.splice(p..p, std::iter::repeat_n(b'9', 1 + r.below(19))).for_each(drop),
            _ => {
                j.remove(p);
            }
        }
        if let Err(msg) = try_decode(&with_manifest(&amaf, &j)) {
            panic!("iteration {i}: panic on manifest edit: {msg}");
        }
    }
    // Structural edits: missing fields, wrong types, empty tensors list.
    let v: serde_json::Value = serde_json::from_slice(json).unwrap();
    let mut edits = Vec::new();
    for key in ["tensors", "source_header", "source_data_len", "format_version"] {
        let mut e = v.clone();
        e.as_object_mut().unwrap().remove(key);
        edits.push(e);
    }
    let mut e = v.clone();
    e["tensors"] = serde_json::json!([]);
    edits.push(e);
    let mut e = v.clone();
    e["source_header"] = serde_json::json!("[1,2]");
    edits.push(e);
    for k in 0..v["tensors"].as_array().unwrap().len() {
        for field in ["lengths", "planes", "n", "block_size", "bit_width", "encoding", "crc32"] {
            let mut e = v.clone();
            if let Some(o) = e["tensors"][k].as_object_mut()
                && o.remove(field).is_some()
            {
                edits.push(e);
            }
        }
        let mut e = v.clone();
        e["tensors"][k]["block_size"] = serde_json::json!(0);
        edits.push(e);
        let mut e = v.clone();
        e["tensors"][k]["lengths"] = serde_json::json!(vec![13u8; 256]);
        edits.push(e);
    }
    for e in edits {
        let r = try_decode(&with_manifest(&amaf, &serde_json::to_vec(&e).unwrap()));
        assert!(r.is_ok(), "panic on manifest {e}: {r:?}");
    }
}

#[test]
fn error_messages() {
    let (amaf, _) = compress_bytes("errors", &sample_tensors(13, 500), 4096);
    let err = |b: &[u8]| format!("{:#}", AmafFile::from_bytes(b).err().expect("should fail"));

    assert!(err(b"").contains("empty"));
    assert!(err(b"PK\x03\x04 not amaf at all").contains("bad magic"));
    let mut b = amaf.clone();
    b[4..8].copy_from_slice(&9u32.to_le_bytes());
    assert!(err(&b).contains("newer amafloat"), "{}", err(&b));
    assert!(err(&amaf[..amaf.len() - 5]).contains("truncated"));
    let (moff, _) = manifest_range(&amaf);
    let mut b = amaf.clone();
    b[moff + 3] ^= 1;
    assert!(err(&b).contains("manifest checksum"));

    // Damage inside a tensor's data: the CRC catches what the decoder cannot.
    let f = AmafFile::from_bytes(&amaf).unwrap();
    let t = f.manifest.tensors.iter().find(|t| t.name == "b.f32").unwrap();
    let container::Payload::VarBit { planes, .. } = &t.payload else { panic!("{}", t.encoding()) };
    let raw = planes
        .iter()
        .find_map(|p| match p {
            container::PlanePayload::Raw { data, .. } => Some(*data),
            _ => None,
        })
        .expect("f32 mantissa planes are raw");
    let mut b = amaf.clone();
    b[raw.offset as usize + 5] ^= 0x10;
    let f = AmafFile::from_bytes(&b).unwrap();
    let e = format!("{:#}", f.check().err().unwrap());
    assert!(e.contains("b.f32") && e.contains("checksum mismatch"), "{e}");
}

/// Files written before v3 (24-byte footer, no CRCs) still open and decode.
#[test]
fn reads_format_v2() {
    let (amaf, src) = compress_bytes("v2", &sample_tensors(14, 1000), 512);
    let (moff, mlen) = manifest_range(&amaf);
    let mut v: serde_json::Value = serde_json::from_slice(&amaf[moff..moff + mlen]).unwrap();
    v["format_version"] = serde_json::json!(2);
    for t in v["tensors"].as_array_mut().unwrap() {
        t.as_object_mut().unwrap().remove("crc32");
    }
    let json = serde_json::to_vec(&v).unwrap();
    let mut b = amaf[..moff].to_vec();
    b[4..8].copy_from_slice(&2u32.to_le_bytes());
    b.extend_from_slice(&json);
    b.extend_from_slice(&(moff as u64).to_le_bytes());
    b.extend_from_slice(&(json.len() as u64).to_le_bytes());
    b.extend_from_slice(TAIL);

    let f = AmafFile::from_bytes(&b).unwrap();
    assert_eq!(f.version(), 2);
    let rep = f.check().unwrap();
    assert_eq!((rep.tensors, rep.checksummed), (7, 0));
    assert_eq!(rebuild(&f).unwrap(), src);
}

fn bf16_data() -> impl Strategy<Value = Vec<u8>> {
    prop_oneof![
        // Arbitrary bit patterns.
        prop::collection::vec(any::<u16>(), 0..3000),
        // Weight-like: few exponents, arbitrary mantissas.
        prop::collection::vec((0u16..6, any::<u8>(), any::<bool>()), 0..3000).prop_map(|v| v
            .into_iter()
            .map(|(e, m, s)| (s as u16) << 15 | (0x3c - e) << 7 | (m as u16 & 0x7f))
            .collect()),
        // One value repeated.
        (any::<u16>(), 0usize..3000).prop_map(|(x, n)| vec![x; n]),
    ]
    .prop_map(|v| v.iter().flat_map(|x| x.to_le_bytes()).collect())
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(200))]

    #[test]
    fn bf16_codec_roundtrip(data in bf16_data(), bs in 1u32..5000, a in any::<prop::sample::Index>(), b in any::<prop::sample::Index>()) {
        let enc = encode_bf16(&data, bs).unwrap();
        let mut out = vec![0u8; data.len()];
        decode_bf16(&enc.view(), &mut out).unwrap();
        prop_assert_eq!(&out, &data);

        let n = data.len() / 2;
        let (s, e) = if n == 0 { (0, 0) } else {
            let (x, y) = (a.index(n + 1), b.index(n + 1));
            (x.min(y), x.max(y))
        };
        let cb = Codebook::from_lengths(&enc.lengths).unwrap();
        let mut part = vec![0u16; e - s];
        decode_bf16_range(&enc.view(), &cb, s as u64, &mut part).unwrap();
        let want: Vec<u16> = data[2 * s..2 * e].chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
        prop_assert_eq!(part, want);
    }

    #[test]
    fn varbit_roundtrip(bw in 1u8..=64, vals in prop::collection::vec(any::<u64>(), 0..2000), skew in 0u32..64, bs in 1u32..3000) {
        let mask = if bw == 64 { u64::MAX } else { (1u64 << bw) - 1 };
        // `skew` concentrates values (low entropy high bits) so Huffman planes appear too.
        let vals: Vec<u64> = vals.iter().map(|v| (v >> skew.min(63)) & mask).collect();
        let enc = encode_u64(&vals, bw, bs).unwrap();
        let mut out = vec![0u64; vals.len()];
        decode_u64(&enc.view(), &mut out).unwrap();
        prop_assert_eq!(out, vals);
    }

    #[test]
    fn container_roundtrip(seed in any::<u64>(), n in 0usize..1500, bs in 1u32..5000, order in any::<prop::sample::Index>()) {
        let mut t = sample_tensors(seed, n);
        let k = order.index(t.len());
        t.rotate_left(k);
        let (amaf, src) = compress_bytes(&format!("prop{}", seed % 1000), &t, bs);
        let f = AmafFile::from_bytes(&amaf).unwrap();
        prop_assert_eq!(f.check().unwrap().checksummed, t.len());
        prop_assert_eq!(rebuild(&f).unwrap(), src);
    }
}
