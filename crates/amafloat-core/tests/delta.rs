use amafloat_core::delta::{TensorDelta, predict};
use amafloat_core::hgemv::bf16_to_f32;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    /// A finite BF16 of weight-like magnitude.
    fn weight(&mut self) -> u16 {
        let r = self.next();
        ((r & 0x8000) | (0x3b00 + (r >> 16) % 0x300)) as u16
    }
}

fn weights(n: usize, seed: u64) -> Vec<u16> {
    let mut r = Rng(seed);
    (0..n).map(|_| r.weight()).collect()
}

/// base plus a rank-1 edit computed the way the codec predicts it.
fn edited(base: &[u16], n: usize, k: usize) -> Vec<u16> {
    let u: Vec<f32> = (0..n).map(|i| (i as f32 * 0.37).sin() * 0.02).collect();
    let v: Vec<f32> = (0..k).map(|j| (j as f32 * 0.11).cos() * 0.3).collect();
    (0..n * k).map(|i| predict(base[i], u[i / k], v[i % k])).collect()
}

#[test]
fn restores_every_bit_pattern() {
    let (n, k) = (4, 256);
    let mut base = weights(n * k, 1);
    let mut target = edited(&base, n, k);
    let odd = [0x8000u16, 0x0000, 0x7fc0, 0x7fc1, 0x7f80, 0xff80, 0x0001, 0x8001, 0x7f7f, 0xff7f];
    for (i, &w) in odd.iter().enumerate() {
        target[i * 97 + 3] = w;
        base[i * 89 + 5] = w;
    }
    let d = TensorDelta::encode(&base, &target, n, k).unwrap();
    let mut out = vec![0u16; n * k];
    d.apply(&base, &mut out).unwrap();
    assert_eq!(out, target);
}

#[test]
fn rank1_edit_leaves_a_sparse_residual() {
    let (n, k) = (512, 512);
    let base = weights(n * k, 4);
    let target = edited(&base, n, k);
    assert!(target.iter().zip(&base).filter(|(a, b)| a != b).count() > n * k / 2);
    assert!(bf16_to_f32(target[0]).is_finite());
    let d = TensorDelta::encode(&base, &target, n, k).unwrap();
    assert!(d.idx.len() + d.exc.len() < n * k / 10, "{} residuals", d.idx.len());
}

#[test]
fn rejects_shapes() {
    let base = weights(4 * 100, 5);
    assert!(TensorDelta::encode(&base, &base[1..], 4, 100).is_err());
}

// --- delta .amaf -------------------------------------------------------------

use amafloat_core::codec::DEFAULT_BLOCK_SIZE;
use amafloat_core::container::{self, AmafFile};
use amafloat_core::safetensors::SafeTensorsFile;
use std::path::{Path, PathBuf};

const N: usize = 256;
const K: usize = 512;

fn write_st(path: &Path, tensors: &[(&str, &[usize], &[u16])]) {
    let mut at = 0;
    let header: Vec<String> = tensors
        .iter()
        .map(|(name, shape, w)| {
            let e = at + w.len() * 2;
            let s = format!("\"{name}\":{{\"dtype\":\"BF16\",\"shape\":{shape:?},\"data_offsets\":[{at},{e}]}}");
            at = e;
            s
        })
        .collect();
    let header = format!("{{{}}}", header.join(","));
    let mut out = (header.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(header.as_bytes());
    for (_, _, w) in tensors {
        out.extend(w.iter().flat_map(|x| x.to_le_bytes()));
    }
    std::fs::write(path, out).unwrap();
}

struct Pair {
    dir: PathBuf,
    base: PathBuf,
    derived: PathBuf,
    amaf: PathBuf,
}

/// Three tensors: unchanged, rank-1 edited, unrelated.
fn pair(name: &str) -> Pair {
    let dir = std::env::temp_dir().join(format!("amaf_delta_{name}_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (a, b, c) = (weights(N * K, 11), weights(N * K, 12), weights(N * K, 13));
    let b2 = edited(&b, N, K);
    let c2 = weights(N * K, 14);
    let p = Pair { base: dir.join("base.safetensors"), derived: dir.join("derived.safetensors"), amaf: dir.join("d.amaf"), dir };
    write_st(&p.base, &[("a", &[N, K], &a), ("b", &[N, K], &b), ("c", &[N, K], &c)]);
    write_st(&p.derived, &[("a", &[N, K], &a), ("b", &[N, K], &b2), ("c", &[N, K], &c2)]);
    let (base, derived) = (SafeTensorsFile::open(&p.base).unwrap(), SafeTensorsFile::open(&p.derived).unwrap());
    container::compress_delta(&derived, &base, &p.amaf, DEFAULT_BLOCK_SIZE).unwrap();
    p
}

#[test]
fn delta_round_trips_byte_identical() {
    let p = pair("round");
    let f = AmafFile::open(&p.amaf).unwrap();
    assert!(f.needs_base());
    assert_eq!(f.version(), 5);
    let modes: Vec<String> = f.manifest.tensors.iter().map(|t| t.encoding()).collect();
    assert_eq!(modes[..2], ["same", "delta"]);
    assert!(modes[2] != "same" && modes[2] != "delta", "{modes:?}");
    let base = SafeTensorsFile::open(&p.base).unwrap();
    let out = p.dir.join("out.safetensors");
    f.decompress_with(&base, &out).unwrap();
    assert!(std::fs::read(&out).unwrap() == std::fs::read(&p.derived).unwrap());
    // An .amaf of the base serves as the base too.
    let based = p.dir.join("base.amaf");
    container::compress(&base, &based, DEFAULT_BLOCK_SIZE).unwrap();
    std::fs::remove_file(&out).unwrap();
    f.decompress_with(&AmafFile::open(&based).unwrap(), &out).unwrap();
    assert!(std::fs::read(&out).unwrap() == std::fs::read(&p.derived).unwrap());
}

#[test]
fn wrong_base_is_named() {
    let p = pair("wrong");
    let other = p.dir.join("other.safetensors");
    let (a, b, c) = (weights(N * K, 11), weights(N * K, 99), weights(N * K, 13));
    write_st(&other, &[("a", &[N, K], &a), ("b", &[N, K], &b), ("c", &[N, K], &c)]);
    let out = p.dir.join("out.safetensors");
    let e = AmafFile::open(&p.amaf).unwrap().decompress_with(&SafeTensorsFile::open(&other).unwrap(), &out).unwrap_err();
    assert!(format!("{e:#}").contains("tensor b"), "{e:#}");
    assert!(!out.exists());
}

#[test]
fn plain_decompress_of_a_delta_asks_for_the_base() {
    let p = pair("plain");
    let e = AmafFile::open(&p.amaf).unwrap().decompress_to(&p.dir.join("o")).unwrap_err();
    assert!(format!("{e:#}").contains("--base"), "{e:#}");
}

#[test]
fn truncated_or_flipped_is_an_error() {
    let p = pair("damage");
    let bytes = std::fs::read(&p.amaf).unwrap();
    let base = SafeTensorsFile::open(&p.base).unwrap();
    let want = std::fs::read(&p.derived).unwrap();
    let out = p.dir.join("out");
    let step = bytes.len() / 150;
    for cut in (0..bytes.len()).step_by(step) {
        assert!(AmafFile::from_bytes(&bytes[..cut]).is_err());
    }
    for i in 0..200 {
        let mut b = bytes.clone();
        b[(i * 7919 * 131) % bytes.len()] ^= 0x40;
        let Ok(f) = AmafFile::from_bytes(&b) else { continue };
        if f.decompress_with(&base, &out).is_ok() {
            assert!(std::fs::read(&out).unwrap() == want, "flip {i} changed the output");
        }
    }
}

#[test]
fn duplicate_target_tensors_with_distinct_or_missing_bases() {
    let dir = std::env::temp_dir().join(format!("amaf_delta_duplicate_same_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (base_path, target_path, amaf_path, out) =
        (dir.join("base.safetensors"), dir.join("target.safetensors"), dir.join("d.amaf"), dir.join("out.safetensors"));
    let a = [0x3f80u16, 0x4000];
    let b = [0x4040u16, 0x4080];
    write_st(&base_path, &[("a", &[2], &a), ("b", &[2], &b)]);
    write_st(&target_path, &[("a", &[2], &a), ("b", &[2], &a), ("c", &[2], &a)]);
    let base = SafeTensorsFile::open(&base_path).unwrap();
    let target = SafeTensorsFile::open(&target_path).unwrap();
    container::compress_delta(&target, &base, &amaf_path, DEFAULT_BLOCK_SIZE).unwrap();
    let file = AmafFile::open(&amaf_path).unwrap();
    assert_eq!(file.verify_against_with(&target, Some(&base)).unwrap(), 3);
    let t = &file.manifest.tensors;
    assert_eq!(t[0].encoding(), "same");
    assert!(t[1].shares_storage(&t[2]));
    file.decompress_with(&base, &out).unwrap();
    assert_eq!(std::fs::read(&out).unwrap(), std::fs::read(&target_path).unwrap());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn duplicate_target_tensor_does_not_reuse_named_delta() {
    let dir = std::env::temp_dir().join(format!("amaf_delta_duplicate_edit_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (base_path, target_path, amaf_path, out) =
        (dir.join("base.safetensors"), dir.join("target.safetensors"), dir.join("d.amaf"), dir.join("out.safetensors"));
    let a = weights(N * K, 12);
    let a2 = edited(&a, N, K);
    write_st(&base_path, &[("a", &[N, K], &a)]);
    write_st(&target_path, &[("a", &[N, K], &a2), ("b", &[N, K], &a2)]);
    let base = SafeTensorsFile::open(&base_path).unwrap();
    let target = SafeTensorsFile::open(&target_path).unwrap();
    container::compress_delta(&target, &base, &amaf_path, DEFAULT_BLOCK_SIZE).unwrap();
    let file = AmafFile::open(&amaf_path).unwrap();
    assert_eq!(file.manifest.tensors[0].encoding(), "delta");
    assert_eq!(file.verify_against_with(&target, Some(&base)).unwrap(), 2);
    file.decompress_with(&base, &out).unwrap();
    assert_eq!(std::fs::read(&out).unwrap(), std::fs::read(&target_path).unwrap());
    let _ = std::fs::remove_dir_all(&dir);
}
