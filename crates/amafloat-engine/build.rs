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
    // mega_hz: the megakernel with Huffman-coded weights; mega_hz_anyk: also K % 256 != 0.
    for (name, src, defs) in [
        ("decode", "decode", ""),
        ("mega", "mega", ""),
        ("mega_hz", "mega", "-DHZ"),
        ("mega_hz_anyk", "mega", "-DHZ -DHZ_ANYK"),
        // _sw: sandwich-norm models (LFM3).
        ("mega_sw", "mega", "-DSW"),
        ("mega_hz_sw", "mega", "-DHZ -DSW"),
        ("mega_hz_anyk_sw", "mega", "-DHZ -DHZ_ANYK -DSW"),
        // _pk: SwiGLU MLP input staged as packed bf16 (intermediate size > 12288).
        ("mega_hz_pk", "mega", "-DHZ -DSWIGLU_PK"),
        ("mega_hz_anyk_pk", "mega", "-DHZ -DHZ_ANYK -DSWIGLU_PK"),
        ("hgemv", "hgemv", ""),
    ] {
        let src = format!("kernels/{src}.cu");
        let out = PathBuf::from(env::var("OUT_DIR").unwrap()).join(format!("{name}.ptx"));
        let status = Command::new(&nvcc)
            .args(["-ptx", "-O3", "-std=c++17", "-lineinfo", &format!("-arch=sm_{cap}")])
            .args(defs.split_whitespace())
            .args([&src, "-o"])
            .arg(&out)
            .status()
            .expect("failed to run nvcc");
        assert!(status.success(), "nvcc failed on {src}");
    }
}
