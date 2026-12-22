//! Compile kernels/*.cu to PTX (sm_75, or sm_60 with CUDA 12; `AMAF_PTX_ARCH` overrides),
//! JIT-compiled by the driver for the GPU at hand.
use std::{env, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rerun-if-changed=kernels");
    println!("cargo:rerun-if-env-changed=AMAF_PTX_ARCH");
    println!("cargo:rerun-if-env-changed=CUDA_ROOT");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=NVCC_APPEND_FLAGS");
    let (nvcc, cuda_root) = find_nvcc();
    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows")
        && let Some(root) = &cuda_root
    {
        for dir in [root.join("bin").join("x64"), root.join("bin")] {
            if dir.is_dir() {
                println!("cargo:rustc-link-search=native={}", dir.display());
            }
        }
    }
    let is_msvc = env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc");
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
    for kernel in ["flat", "gguf"] {
        let out = PathBuf::from(env::var("OUT_DIR").unwrap()).join(format!("{kernel}.ptx"));
        let mut cmd = Command::new(&nvcc);
        cmd.args(["-ptx", "-O3", "-std=c++17", "-lineinfo", &format!("-arch=sm_{cap}")]);
        if is_msvc {
            cmd.args(["-Xcompiler", "/Zc:preprocessor"]);
        }
        let source = format!("kernels/{kernel}.cu");
        let status = cmd
            .args([source.as_str(), "-o"])
            .arg(&out)
            .status()
            .unwrap_or_else(|e| panic!("failed to run {}: {e} (is the CUDA toolkit installed and CUDA_PATH / CUDA_ROOT set?)", nvcc.display()));
        assert!(status.success(), "nvcc failed on {source}");
    }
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
