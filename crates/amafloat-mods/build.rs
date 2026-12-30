//! Compile kernels/edit.cu to PTX with the `cuda` feature (lowest architecture the toolkit has;
//! `AMAF_PTX_ARCH` overrides), JIT-compiled by the driver for the GPU at hand.
use std::{env, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rerun-if-changed=kernels");
    for v in ["AMAF_PTX_ARCH", "CUDA_ROOT", "CUDA_PATH", "CUDA_HOME", "NVCC_APPEND_FLAGS"] {
        println!("cargo:rerun-if-env-changed={v}");
    }
    if env::var_os("CARGO_FEATURE_CUDA").is_none() {
        return;
    }
    let (nvcc, _) = find_nvcc();
    let cap: u32 = match env::var("AMAF_PTX_ARCH") {
        Ok(v) => v.trim().trim_start_matches("sm_").parse().expect("AMAF_PTX_ARCH: a compute capability like 75"),
        Err(_) => {
            let out = Command::new(&nvcc)
                .arg("--list-gpu-arch")
                .output()
                .unwrap_or_else(|e| panic!("failed to run {}: {e} (is the CUDA toolkit installed and CUDA_PATH / CUDA_ROOT set?)", nvcc.display()));
            let list = String::from_utf8_lossy(&out.stdout).to_string();
            [60, 70, 75, 80].into_iter().find(|c| list.contains(&format!("compute_{c}"))).unwrap_or(80)
        }
    };
    let out = PathBuf::from(env::var("OUT_DIR").unwrap()).join("edit.ptx");
    let mut cmd = Command::new(&nvcc);
    // No contraction: a * b + c is fused only where the source says fmaf, as on the CPU.
    cmd.args(["-ptx", "-O3", "-std=c++17", "--fmad=false", &format!("-arch=sm_{cap}")]);
    if env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc") {
        cmd.args(["-Xcompiler", "/Zc:preprocessor"]);
    }
    let status = cmd.args(["kernels/edit.cu", "-o"]).arg(&out).status().unwrap_or_else(|e| panic!("failed to run {}: {e}", nvcc.display()));
    assert!(status.success(), "nvcc failed on kernels/edit.cu");
}

/// Locate `nvcc` and the CUDA toolkit root from env vars, `PATH`, or standard install paths.
fn find_nvcc() -> (PathBuf, Option<PathBuf>) {
    let exe = if cfg!(windows) { "nvcc.exe" } else { "nvcc" };
    for var in ["CUDA_ROOT", "CUDA_PATH", "CUDA_HOME"] {
        if let Ok(val) = env::var(var) {
            let root = PathBuf::from(&val);
            let p = root.join("bin").join(exe);
            if p.is_file() {
                return (p, Some(root));
            }
        }
    }
    if let Some(paths) = env::var_os("PATH") {
        for dir in env::split_paths(&paths) {
            let p = dir.join(exe);
            if p.is_file() {
                return (p, dir.parent().map(PathBuf::from));
            }
        }
    }
    for dir in ["/usr/local/cuda", "/opt/cuda"] {
        let root = PathBuf::from(dir);
        let p = root.join("bin").join(exe);
        if p.is_file() {
            return (p, Some(root));
        }
    }
    (PathBuf::from(exe), None)
}
