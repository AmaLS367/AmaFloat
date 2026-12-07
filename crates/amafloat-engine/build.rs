//! Compile the CUDA kernels to PTX with nvcc.
use std::{env, path::PathBuf, process::Command};

fn main() {
    for f in ["kernels/common.cuh", "kernels/decode.cu", "kernels/mega.cu", "kernels/hgemv.cu"] {
        println!("cargo:rerun-if-changed={f}");
    }
    println!("cargo:rerun-if-env-changed=CUDA_COMPUTE_CAP");
    println!("cargo:rerun-if-env-changed=CUDA_ROOT");
    if env::var_os("CARGO_FEATURE_CUDA").is_none() {
        return;
    }
    let cap = env::var("CUDA_COMPUTE_CAP").unwrap_or_else(|_| "86".into());
    let nvcc = env::var("CUDA_ROOT").map(|r| PathBuf::from(r).join("bin/nvcc")).unwrap_or_else(|_| "nvcc".into());
    for name in ["decode", "mega", "hgemv"] {
        let src = format!("kernels/{name}.cu");
        let out = PathBuf::from(env::var("OUT_DIR").unwrap()).join(format!("{name}.ptx"));
        let status = Command::new(&nvcc)
            .args(["-ptx", "-O3", "-std=c++17", "-lineinfo", &format!("-arch=sm_{cap}"), &src, "-o"])
            .arg(&out)
            .status()
            .expect("failed to run nvcc");
        assert!(status.success(), "nvcc failed on {src}");
    }
}
