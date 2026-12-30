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
        header.insert(name.clone(), serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [off, end]}));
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
    .map_err(|e| e.downcast_ref::<String>().cloned().or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_default())
}

/// Manifest bounds of a v3 file: `(offset, len)`.
fn manifest_range(b: &[u8]) -> (usize, usize) {
    let f = &b[b.len() - 32..];
    (u64::from_le_bytes(f[..8].try_into().unwrap()) as usize, u64::from_le_bytes(f[8..16].try_into().unwrap()) as usize)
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
fn empty_tensors_at_shared_offsets_roundtrip() {
    let d = tmp_dir("empty_offsets");
    let (src, dst) = (d.join("m.safetensors"), d.join("m.amaf"));
    // The header is not required to follow the physical data order. Empty
    // tensors can share the next nonempty tensor's starting offset.
    let h = concat!(
        r#"{"head":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]},"#,
        r#""empty0":{"dtype":"BF16","shape":[0],"data_offsets":[0,0]},"#,
        r#""tail":{"dtype":"BF16","shape":[1],"data_offsets":[2,4]},"#,
        r#""empty1":{"dtype":"BF16","shape":[0],"data_offsets":[2,2]}}"#,
    )
    .as_bytes();
    let mut bytes = (h.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(h);
    bytes.extend_from_slice(&[0x80, 0x3f, 0x00, 0x40]);
    std::fs::write(&src, &bytes).unwrap();
    let st = SafeTensorsFile::open(&src).unwrap();
    container::compress(&st, &dst, 256).unwrap();
    let f = AmafFile::open(&dst).unwrap();
    assert_eq!(rebuild(&f).unwrap(), bytes);
    let _ = std::fs::remove_dir_all(&d);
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

/// Format v4 tensors: RowInt (int4 w/ -0.0 & exceptions, asymmetric w/ offsets, FP8 tiles)
/// and F32Wide (wrapping bf16_hi_huff and wrapping row_int).
fn sample_v4_tensors() -> Vec<(String, &'static str, Vec<u64>, Vec<u8>)> {
    use amafloat_core::rowint::{Codebook, bf16_rne};
    let mut r = Rng(0x2026_1219);
    // 1. int4 group grid with -0.0 and exceptions.
    let (rows, cols, g) = (32usize, 256usize, 64usize);
    let mut int4 = Vec::with_capacity(rows * cols * 2);
    for i in 0..rows {
        for j in 0..cols {
            let s = 1e-3 * (1.0 + ((i * (cols / g) + j / g) % 23) as f32 * 0.27);
            let c = (r.next() % 16) as i64 - 8;
            let b = bf16_rne(c as f32 * s);
            let b = if b == 0 && r.next().is_multiple_of(2) { 0x8000u16 } else { b };
            int4.extend(b.to_le_bytes());
        }
    }
    int4[100..102].copy_from_slice(&0x3f81u16.to_le_bytes());
    // 2. Asymmetric int8 groups (uses per-unit offsets).
    let (ar, ac, ag) = (16usize, 256usize, 128usize);
    let mut asym = Vec::with_capacity(ar * ac * 2);
    for _ in 0..ar * ac / ag {
        let s = 1e-4 * (1.0 + (r.next() % 300) as f32 / 10.0);
        let z = if r.next().is_multiple_of(2) { 20 + (r.next() % 40) as i64 } else { 195 + (r.next() % 40) as i64 };
        for _ in 0..ag {
            let bell: i64 = (0..4).map(|_| (r.next() % 101) as i64).sum::<i64>() - 200;
            let q = (z + bell).clamp(0, 254);
            asym.extend(bf16_rne((q - z) as f32 * s).to_le_bytes());
        }
    }
    // 3. FP8 E4M3 128x128 tile grid.
    let (fr, fc) = (128usize, 256usize);
    let mut fp8 = Vec::with_capacity(fr * fc * 2);
    for i in 0..fr {
        for j in 0..fc {
            let s = 2.1e-4 * (1.0 + (j / 128) as f32 * 0.31 + (i / 128) as f32 * 0.1);
            let v = loop {
                let v = Codebook::E4m3.value((r.next() % 256) as u8);
                if v.is_finite() {
                    break v;
                }
            };
            fp8.extend(bf16_rne(v * s).to_le_bytes());
        }
    }
    // 4. F32Wide wrapping bf16_hi_huff with low-half exceptions.
    let n4 = 2048usize;
    let mut wide_huff: Vec<u8> = (0..n4)
        .flat_map(|_| {
            let x = (r.gauss() * 0.02) as f32;
            let h = ((x.to_bits() >> 16) as u16).to_le_bytes();
            [0, 0, h[0], h[1]]
        })
        .collect();
    wide_huff[16..18].copy_from_slice(&0x1234u16.to_le_bytes());
    wide_huff[400..402].copy_from_slice(&0x0001u16.to_le_bytes());
    // 5. F32Wide wrapping row_int.
    let (wr, wc) = (32usize, 128usize);
    let mut wide_grid = Vec::with_capacity(wr * wc * 4);
    for _ in 0..wr {
        let s = 1e-3 * (1.0 + (r.next() % 500) as f32 / 50.0);
        for _ in 0..wc {
            let c = (r.next() % 4) as i64 - 2;
            let h = bf16_rne(c as f32 * s).to_le_bytes();
            wide_grid.extend([0, 0, h[0], h[1]]);
        }
    }
    vec![
        ("v4.int4".into(), "BF16", vec![rows as u64, cols as u64], int4),
        ("v4.asym".into(), "BF16", vec![ar as u64, ac as u64], asym),
        ("v4.fp8".into(), "BF16", vec![fr as u64, fc as u64], fp8),
        ("v4.wide_huff".into(), "F32", vec![n4 as u64], wide_huff),
        ("v4.wide_grid".into(), "F32", vec![wr as u64, wc as u64], wide_grid),
    ]
}

#[test]
fn corrupted_and_hostile_v4_files_fail_cleanly() {
    let tensors = sample_v4_tensors();
    let (amaf, src) = compress_bytes("v4_robust", &tensors, 256);
    let f = AmafFile::from_bytes(&amaf).unwrap();
    assert_eq!(f.version(), 4);
    let encs: Vec<String> = f.manifest.tensors.iter().map(|t| t.encoding()).collect();
    assert_eq!(encs[0], "group_int");
    assert_eq!(encs[1], "group_int");
    assert_eq!(encs[2], "tile_e4m3");
    assert_eq!(encs[3], "f32_wide+bf16_hi_huff");
    assert_eq!(encs[4], "f32_wide+row_int");
    assert_eq!(try_decode(&amaf).unwrap().as_deref(), Some(&src[..]));

    // 1. Corruption fuzzing.
    let mut r = Rng(0x5eed_4f4b_0004);
    let (mut rejected, mut survived) = (0, 0);
    for i in 0..1500 {
        let mut b = amaf.clone();
        match i % 4 {
            0 | 1 => {
                for _ in 0..1 + r.below(4) {
                    let p = r.below(b.len());
                    b[p] ^= 1 << r.below(8);
                }
            }
            2 => {
                let p = r.below(b.len());
                let n = (1 + r.below(64)).min(b.len() - p);
                b[p..p + n].iter_mut().for_each(|x| *x = r.next() as u8);
            }
            _ => b.truncate(r.below(b.len())),
        }
        match try_decode(&b) {
            Err(msg) => panic!("v4 iteration {i}: panic on corrupt input: {msg}"),
            Ok(None) => rejected += 1,
            Ok(Some(out)) => {
                assert_eq!(out, src, "v4 iteration {i}: corrupt file decoded to wrong bytes");
                survived += 1;
            }
        }
    }
    assert!(rejected > 1200, "v4 rejected {rejected}, survived {survived}");

    // 2. Random digit edits in the manifest.
    let (moff, mlen) = manifest_range(&amaf);
    let json = &amaf[moff..moff + mlen];
    let digits: Vec<usize> = (0..json.len()).filter(|&i| json[i].is_ascii_digit()).collect();
    for i in 0..1500 {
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
            panic!("v4 iteration {i}: panic on manifest edit: {msg}");
        }
    }

    // 3. Targeted structural hostile edits on v4 fields.
    let v: serde_json::Value = serde_json::from_slice(json).unwrap();
    let mut edits = Vec::new();
    // Claim format_version 3 while carrying v4 payloads.
    let mut downgraded = v.clone();
    downgraded["format_version"] = serde_json::json!(3);
    edits.push(("downgrade_v3".to_string(), downgraded));
    // Nested f32_wide inside f32_wide.
    let mut nested = v.clone();
    let inner_clone = nested["tensors"][3]["inner"].clone();
    nested["tensors"][3]["inner"] = serde_json::json!({
        "encoding": "f32_wide",
        "n": nested["tensors"][3]["n"],
        "inner": inner_clone,
        "exc_idx": nested["tensors"][3]["exc_idx"],
        "exc_lo": nested["tensors"][3]["exc_lo"],
    });
    edits.push(("nested_f32_wide".to_string(), nested));
    for k in 0..v["tensors"].as_array().unwrap().len() {
        for field in [
            "layout", "codebook", "tile_h", "rows", "cols", "unit_len", "code_min", "neg_zero", "offsets", "codes", "scales", "exc_idx", "exc_val", "inner",
            "exc_lo",
        ] {
            let mut e = v.clone();
            if let Some(o) = e["tensors"][k].as_object_mut()
                && o.remove(field).is_some()
            {
                // Removing optional fields like codebook/neg_zero/offsets can still be valid JSON,
                // so only assert rejection for required fields; for all of them assert no panic.
                let is_optional = matches!(field, "codebook" | "neg_zero" | "offsets" | "tile_h");
                if !is_optional {
                    edits.push((format!("t{k}_remove_{field}"), e));
                } else {
                    let res = try_decode(&with_manifest(&amaf, &serde_json::to_vec(&e).unwrap()));
                    assert!(res.is_ok(), "panic on removing optional {field} from tensor {k}: {res:?}");
                }
            }
        }
        for field in ["rows", "cols", "unit_len", "tile_h", "block_size"] {
            if v["tensors"][k].get(field).is_some() {
                let mut e = v.clone();
                e["tensors"][k][field] = serde_json::json!(0);
                edits.push((format!("t{k}_zero_{field}"), e));
            }
        }
    }
    for (label, e) in edits {
        let res = try_decode(&with_manifest(&amaf, &serde_json::to_vec(&e).unwrap()));
        assert_eq!(res.unwrap(), None, "hostile edit {label} should be rejected cleanly");
    }
}

fn bf16_data() -> impl Strategy<Value = Vec<u8>> {
    prop_oneof![
        // Arbitrary bit patterns.
        prop::collection::vec(any::<u16>(), 0..3000),
        // Weight-like: few exponents, arbitrary mantissas.
        prop::collection::vec((0u16..6, any::<u8>(), any::<bool>()), 0..3000)
            .prop_map(|v| v.into_iter().map(|(e, m, s)| (s as u16) << 15 | (0x3c - e) << 7 | (m as u16 & 0x7f)).collect()),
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
        let want: Vec<u16> = data[2 * s..2 * e].as_chunks::<2>().0.iter().map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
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

/// AWQ-like packed int4: every group of 128 rows of a column has its own centre.
fn sample_v6_tensors() -> Vec<(String, &'static str, Vec<u64>, Vec<u8>)> {
    let (rows, words) = (256usize, 32usize);
    let mut r = Rng(0x5eed);
    let mids: Vec<f64> = (0..rows / 128 * words * 8).map(|_| 3.0 + r.below(10) as f64).collect();
    let mut w = vec![0u32; rows * words];
    for i in 0..rows {
        for j in 0..words * 8 {
            let q = (mids[i / 128 * words * 8 + j] + r.gauss()).round().clamp(0.0, 15.0) as u32;
            w[i * words + j / 8] |= q << (4 * (j % 8));
        }
    }
    vec![("a.qweight".into(), "I32", vec![rows as u64, words as u64], w.iter().flat_map(|x| x.to_le_bytes()).collect())]
}

#[test]
fn corrupted_and_hostile_v6_files_fail_cleanly() {
    let (amaf, src) = compress_bytes("corrupt_v6", &sample_v6_tensors(), 4096);
    let f = AmafFile::from_bytes(&amaf).unwrap();
    assert_eq!((f.version(), f.manifest.tensors[0].encoding().as_str()), (6, "tile_book"));
    assert_eq!(try_decode(&amaf).unwrap().as_deref(), Some(&src[..]));

    let mut r = Rng(0x0bad_cafe);
    for i in 0..1000 {
        let mut b = amaf.clone();
        if i % 4 == 0 {
            b.truncate(r.below(amaf.len()));
        } else {
            let p = r.below(b.len());
            b[p] ^= 1 << r.below(8);
        }
        match try_decode(&b) {
            Err(msg) => panic!("v6 iteration {i}: panic on corrupt input: {msg}"),
            Ok(Some(out)) => assert_eq!(out, src, "v6 iteration {i}: decoded to wrong bytes"),
            Ok(None) => {}
        }
    }

    let (moff, mlen) = manifest_range(&amaf);
    let json = &amaf[moff..moff + mlen];
    let digits: Vec<usize> = (0..json.len()).filter(|&i| json[i].is_ascii_digit()).collect();
    for i in 0..1000 {
        let mut j = json.to_vec();
        let p = digits[r.below(digits.len())];
        match i % 3 {
            0 => j[p] = b'0' + r.below(10) as u8,
            1 => j.splice(p..p, std::iter::repeat_n(b'9', 1 + r.below(19))).for_each(drop),
            _ => drop(j.remove(p)),
        }
        match try_decode(&with_manifest(&amaf, &j)) {
            Err(msg) => panic!("v6 iteration {i}: panic on manifest edit: {msg}"),
            // Digits of names, shapes and the like do not change the weights.
            Ok(Some(out)) => assert!(out.ends_with(&src[src.len() - 32 * 1024..]), "v6 iteration {i}: decoded to wrong bytes"),
            Ok(None) => {}
        }
    }

    let v: serde_json::Value = serde_json::from_slice(json).unwrap();
    for (key, val) in [("format_version", 5), ("lane_bits", 0), ("tile_rows", 0), ("lane_bits", 12), ("rows", 0), ("block_size", 0)] {
        let mut e = v.clone();
        if key == "format_version" {
            e[key] = val.into()
        } else {
            e["tensors"][0][key] = val.into()
        }
        assert!(matches!(try_decode(&with_manifest(&amaf, e.to_string().as_bytes())), Ok(None)), "{key} = {val} accepted");
    }
}

/// Rewriting some tensors: the others keep their coded bytes, and every result is what a
/// fresh compression decodes to.
#[test]
fn rewrite_changes_only_what_it_is_told() {
    let dir = tmp_dir("rewrite");
    let (src, a, b, back) = (dir.join("s.safetensors"), dir.join("a.amaf"), dir.join("b.amaf"), dir.join("back.safetensors"));
    let mut tensors = sample_tensors(11, 20_000);
    tensors.extend(sample_v4_tensors());
    // Tied: stored once, and one of the two changes below.
    let tied = tensors[0].3.clone();
    tensors.push(("y.tied".into(), "BF16", vec![tied.len() as u64 / 2], tied));
    write_safetensors(&src, &tensors);
    container::compress(&SafeTensorsFile::open(&src).unwrap(), &a, 4096).unwrap();
    let old = AmafFile::open(&a).unwrap();
    let before = std::fs::read(&a).unwrap();

    // Nothing changes: the same tensors, and the safetensors file comes back.
    let r = container::rewrite(&old, &b, 4096, |_| Ok(None)).unwrap();
    assert_eq!(r.changed, 0);
    assert_eq!(std::fs::metadata(&a).unwrap().len(), std::fs::metadata(&b).unwrap().len());
    AmafFile::open(&b).unwrap().decompress_to(&back).unwrap();
    assert!(std::fs::read(&back).unwrap() == std::fs::read(&src).unwrap());

    // Each tensor in turn.
    for k in 0..tensors.len() {
        let mut want = tensors.clone();
        want[k].3.iter_mut().step_by(7).for_each(|x| *x ^= 1);
        let (name, new) = (want[k].0.clone(), want[k].3.clone());
        let r = container::rewrite(&old, &b, 4096, |t| Ok((t.name == name).then(|| new.clone()))).unwrap();
        assert_eq!(r.changed, 1, "{name}");
        let got = AmafFile::open(&b).unwrap();
        got.check().unwrap();
        for ((t, u), (n, _, _, data)) in old.manifest.tensors.iter().zip(&got.manifest.tensors).zip(&want) {
            let mut out = vec![0u8; u.src_len() as usize];
            got.decode_tensor(u, &mut out).unwrap();
            assert!(&out == data, "{n} after a change of {name}");
            assert_eq!(old.same_stored(t, &got, u).unwrap(), t.name != name || data.is_empty(), "{n} after a change of {name}");
        }
    }
    // A wrong size is refused, and the source was only read.
    assert!(container::rewrite(&old, &b, 4096, |_| Ok(Some(vec![0; 5]))).is_err());
    assert!(std::fs::read(&a).unwrap() == before);
    std::fs::remove_dir_all(&dir).unwrap();
}
