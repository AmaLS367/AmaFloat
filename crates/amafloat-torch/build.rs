//! Compile kernels/flat.cu to PTX (sm_75, or sm_70 with CUDA 12; `AMAF_PTX_ARCH` overrides),
//! JIT-compiled by the driver for the GPU at hand.
use std::{env, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rerun-if-changed=kernels/flat.cu");
    println!("cargo:rerun-if-env-changed=AMAF_PTX_ARCH");
    println!("cargo:rerun-if-env-changed=CUDA_ROOT");
    let nvcc = env::var("CUDA_ROOT").map(|r| PathBuf::from(r).join("bin/nvcc")).unwrap_or_else(|_| "nvcc".into());
    let cap: u32 = match env::var("AMAF_PTX_ARCH") {
        Ok(v) => v.trim().trim_start_matches("sm_").parse().expect("AMAF_PTX_ARCH: a compute capability like 75"),
        Err(_) => {
            let out = Command::new(&nvcc).arg("--list-gpu-arch").output().expect("failed to run nvcc");
            let list = String::from_utf8_lossy(&out.stdout).to_string();
            [70, 75, 80].into_iter().find(|c| list.contains(&format!("compute_{c}"))).unwrap_or(80)
        }
    };
    let out = PathBuf::from(env::var("OUT_DIR").unwrap()).join("flat.ptx");
    let status = Command::new(&nvcc)
        .args(["-ptx", "-O3", "-std=c++17", "-lineinfo", &format!("-arch=sm_{cap}"), "kernels/flat.cu", "-o"])
        .arg(&out)
        .status()
        .expect("failed to run nvcc");
    assert!(status.success(), "nvcc failed on kernels/flat.cu");
}
