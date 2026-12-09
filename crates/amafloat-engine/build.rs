//! Compile the CUDA kernels to PTX with nvcc.
//!
//! The PTX targets the oldest architecture the toolkit supports (sm_70 with CUDA 12, sm_75
//! with CUDA 13), not the local GPU: the driver JIT-compiles it for whatever GPU runs it
//! (T4, A10/A100, L4, H100, B200, RTX 20xx-50xx ...). nvcc emits the same PTX for sm_75..sm_90
//! except for the `.target` line, so this costs nothing on newer GPUs.
//! `AMAF_PTX_ARCH=<cap>` overrides the target. `CUDA_COMPUTE_CAP` is only read by candle.
use std::{env, path::PathBuf, process::Command};

fn main() {
    for f in ["kernels/common.cuh", "kernels/op.cuh", "kernels/fattn.cu", "kernels/decode.cu", "kernels/mega.cu", "kernels/hgemv.cu", "kernels/q4.cuh", "kernels/kvz.cuh"] {
        println!("cargo:rerun-if-changed={f}");
    }
    println!("cargo:rerun-if-env-changed=AMAF_PTX_ARCH");
    println!("cargo:rerun-if-env-changed=CUDA_ROOT");
    if env::var_os("CARGO_FEATURE_CUDA").is_none() {
        return;
    }
    let nvcc = env::var("CUDA_ROOT").map(|r| PathBuf::from(r).join("bin/nvcc")).unwrap_or_else(|_| "nvcc".into());
    let cap: u32 = match env::var("AMAF_PTX_ARCH") {
        Ok(v) => v.trim().trim_start_matches("sm_").parse().expect("AMAF_PTX_ARCH: a compute capability like 75"),
        Err(_) => lowest_arch(&nvcc),
    };
    // The kernels need sm_70 (red.release / ld.acquire grid barrier).
    assert!(cap >= 70, "AMAF_PTX_ARCH={cap}: the kernels need sm_70 or newer");
    println!("cargo:rustc-env=AMAF_PTX_ARCH={cap}");
    // mega_hz: the megakernel with Huffman-coded weights; mega_hz_anyk: also K % 256 != 0.
    let builds = [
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
        // _sp: BF16 with split-K GEMVs (wide GPUs; the Huffman builds have it built in).
        ("mega_sp", "mega", "-DSPLIT"),
        ("mega_sw_sp", "mega", "-DSW -DSPLIT"),
        // _q4: Qwen4 MoE (hyper-connections, routed experts, QSA attention).
        ("mega_q4", "mega", "-DQ4 -DSPLIT"),
        ("mega_hz_q4", "mega", "-DHZ -DQ4"),
        ("hgemv", "hgemv", ""),
        // Prefill attention on tensor cores (bf16 mma): sm_80+, loaded only on such GPUs.
        ("fattn", "fattn", ""),
    ];
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    // Independent nvcc runs: in parallel.
    std::thread::scope(|s| {
        let jobs: Vec<_> = builds
            .iter()
            .map(|&(name, src, defs)| {
                let (nvcc, out) = (&nvcc, out_dir.join(format!("{name}.ptx")));
                s.spawn(move || {
                    let src = format!("kernels/{src}.cu");
                    let cap = if name == "fattn" { cap.max(80) } else { cap };
                    let status = Command::new(nvcc)
                        .args(["-ptx", "-O3", "-std=c++17", "-lineinfo", &format!("-arch=sm_{cap}")])
                        .args(defs.split_whitespace())
                        .args([&src, "-o"])
                        .arg(&out)
                        .status()
                        .expect("failed to run nvcc");
                    assert!(status.success(), "nvcc failed on {src} {defs}");
                })
            })
            .collect();
        for j in jobs {
            j.join().unwrap();
        }
    });
}

/// The oldest of sm_70 / sm_75 / sm_80 this nvcc can target.
fn lowest_arch(nvcc: &PathBuf) -> u32 {
    let out = Command::new(nvcc).arg("--list-gpu-arch").output().expect("failed to run nvcc");
    let list = String::from_utf8_lossy(&out.stdout);
    let caps: Vec<u32> = list.split_whitespace().filter_map(|a| a.strip_prefix("compute_")?.parse().ok()).collect();
    [70, 75, 80].into_iter().find(|c| caps.contains(c)).unwrap_or(80)
}
