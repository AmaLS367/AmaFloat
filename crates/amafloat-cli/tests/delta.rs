use std::path::Path;
use std::process::Command;

fn write_st(path: &Path, w: &[u16]) {
    let header = format!("{{\"w\":{{\"dtype\":\"BF16\",\"shape\":[256,512],\"data_offsets\":[0,{}]}}}}", w.len() * 2);
    let mut out = (header.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(header.as_bytes());
    out.extend(w.iter().flat_map(|x| x.to_le_bytes()));
    std::fs::write(path, out).unwrap();
}

fn run(args: &[&std::ffi::OsStr]) -> (bool, String) {
    let o = Command::new(env!("CARGO_BIN_EXE_amafloat")).args(args).output().unwrap();
    (o.status.success(), String::from_utf8_lossy(&o.stdout).into_owned() + &String::from_utf8_lossy(&o.stderr))
}

#[test]
fn delta_compress_info_check_verify_decompress() {
    let dir = std::env::temp_dir().join(format!("amaf_cli_delta_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let [base, derived, amaf, out] = ["base.safetensors", "derived.safetensors", "d.amaf", "out.safetensors"].map(|n| dir.join(n));
    let a: Vec<u16> = (0..256 * 512u32).map(|i| 0x3c00 + (i.wrapping_mul(2654435761) >> 22) as u16).collect();
    let mut b = a.clone();
    b.iter_mut().step_by(97).for_each(|x| *x += 1);
    write_st(&base, &a);
    write_st(&derived, &b);
    let s = |p: &str| std::ffi::OsString::from(p);
    let p = |p: &Path| p.as_os_str().to_owned();
    let go = |v: &[std::ffi::OsString]| run(&v.iter().map(|x| x.as_os_str()).collect::<Vec<_>>());

    let (ok, log) = go(&[s("compress"), s("--base"), p(&base), p(&derived), p(&amaf)]);
    assert!(ok, "{log}");
    assert!(std::fs::metadata(&amaf).unwrap().len() < 40_000);
    let (ok, log) = go(&[s("info"), p(&amaf)]);
    assert!(ok && log.contains("delta 1"), "{log}");
    let (ok, log) = go(&[s("check"), p(&amaf)]);
    assert!(ok && log.contains("need the base model"), "{log}");
    let (ok, log) = go(&[s("decompress"), p(&amaf), p(&out)]);
    assert!(!ok && log.contains("--base"), "{log}");
    let (ok, log) = go(&[s("verify"), p(&derived), p(&amaf), s("--base"), p(&base)]);
    assert!(ok, "{log}");
    let (ok, log) = go(&[s("decompress"), p(&amaf), p(&out), s("--base"), p(&base)]);
    assert!(ok, "{log}");
    assert!(std::fs::read(&out).unwrap() == std::fs::read(&derived).unwrap());
}
