//! Compile the Vulkan kernels (shaders/amafloat.comp) to SPIR-V with glslc.
use std::{env, path::PathBuf, process::Command};

/// (output name, KERNEL, extra defines)
const VARIANTS: &[(&str, &str, &[&str])] = &[
    ("hgemv", "K_HGEMV", &[]),
    ("hgemv_hx", "K_HGEMV", &["HX"]),
    ("pgemv", "K_PGEMV", &[]),
    ("pgemv_hx", "K_PGEMV", &["HX"]),
    ("hgemv8_lb8", "K_HGEMV8", &["LB=8"]),
    ("hgemv8_lb12", "K_HGEMV8", &["LB=12"]),
    ("pgemv8", "K_PGEMV8", &[]),
    ("dequant", "K_DEQUANT", &[]),
    ("gather", "K_GATHER", &[]),
];

fn main() {
    println!("cargo:rerun-if-changed=shaders/amafloat.comp");
    println!("cargo:rerun-if-env-changed=GLSLC");
    println!("cargo:rerun-if-env-changed=AMAF_GLSL_DEFS");
    if env::var_os("CARGO_FEATURE_VULKAN").is_none() {
        return;
    }
    let glslc = env::var("GLSLC").unwrap_or_else(|_| "glslc".into());
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    // Each kernel in 4 builds: stream buffer as 32-bit pair or u64 (`_u64`), and
    // with f32 DenormPreserve (`_dp`) or without.
    let builds: Vec<_> = VARIANTS
        .iter()
        .flat_map(|v| [(v, false, false), (v, false, true), (v, true, false), (v, true, true)])
        .collect();
    std::thread::scope(|sc| {
        for &((name, kernel, defs), u64, dp) in &builds {
            let (glslc, out) = (&glslc, &out);
            sc.spawn(move || {
                let dst = out.join(format!("{name}{}{}.spv", if u64 { "_u64" } else { "" }, if dp { "_dp" } else { "" }));
                let status = Command::new(glslc)
                    .args(["--target-env=vulkan1.1", "-O", &format!("-DKERNEL={kernel}")])
                    .args(defs.iter().map(|d| format!("-D{d}")))
                    .args(u64.then_some("-DU64"))
                    .args(dp.then_some("-DDENORM_PRESERVE"))
                    .args(env::var("AMAF_GLSL_DEFS").unwrap_or_default().split_whitespace().map(|d| format!("-D{d}")))
                    .arg("shaders/amafloat.comp")
                    .arg("-o")
                    .arg(&dst)
                    .status()
                    .unwrap_or_else(|e| panic!("failed to run {glslc} (install shaderc / the Vulkan SDK or set GLSLC): {e}"));
                assert!(status.success(), "glslc failed on {}", dst.display());
            });
        }
    });
}
