//! Compile the Vulkan kernels (shaders/amafloat.comp) to SPIR-V with glslc.
use std::{env, path::PathBuf, process::Command};

/// (output name, source, KERNEL, extra defines)
const VARIANTS: &[(&str, &str, &str, &[&str])] = &[
    ("hgemv", "amafloat.comp", "K_HGEMV", &[]),
    ("hgemv_hx", "amafloat.comp", "K_HGEMV", &["HX"]),
    ("pgemv", "amafloat.comp", "K_PGEMV", &[]),
    ("pgemv_hx", "amafloat.comp", "K_PGEMV", &["HX"]),
    ("hgemv8_lb8", "amafloat.comp", "K_HGEMV8", &["LB=8"]),
    ("hgemv8_lb12", "amafloat.comp", "K_HGEMV8", &["LB=12"]),
    ("pgemv8", "amafloat.comp", "K_PGEMV8", &[]),
    ("dequant", "amafloat.comp", "K_DEQUANT", &[]),
    ("gather", "amafloat.comp", "K_GATHER", &[]),
    // Decode ops of the per-op Vulkan engine (amafloat-engine vkfast.rs).
    ("op_gemv", "ops.comp", "K_GEMV", &[]),
    ("op_gemv_hz", "ops.comp", "K_GEMV", &["HZ"]),
    ("op_attn_std", "ops.comp", "K_ATTN_STD", &[]),
    ("op_attn_std_kvz", "ops.comp", "K_ATTN_STD", &["KVZ"]),
    ("op_misc", "ops.comp", "K_MISC", &[]),
    ("op_delta", "ops.comp", "K_DELTA", &[]),
    ("op_q4", "ops.comp", "K_Q4", &[]),
    ("op_q4_kvz", "ops.comp", "K_Q4", &["KVZ"]),
    ("op_moe", "ops.comp", "K_MOE", &[]),
    ("op_moe_hz", "ops.comp", "K_MOE", &["HZ"]),
    ("op_gemm", "ops.comp", "K_GEMM", &[]),
    ("op_gemv_pfs", "ops.comp", "K_GEMV", &["PF_STAGE"]),
    ("op_gemv_pff", "ops.comp", "K_GEMV", &["PF_FINISH"]),
    ("op_dequant", "ops.comp", "K_GEMV", &["HZ", "PF_DEQUANT"]),
];

fn main() {
    println!("cargo:rerun-if-changed=shaders");
    println!("cargo:rerun-if-env-changed=GLSLC");
    println!("cargo:rerun-if-env-changed=AMAF_GLSL_DEFS");
    if env::var_os("CARGO_FEATURE_VULKAN").is_none() {
        return;
    }
    let glslc = env::var("GLSLC").unwrap_or_else(|_| "glslc".into());
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    // Each kernel in 4 builds: stream buffer as 32-bit pair or u64 (`_u64`), and
    // with f32 DenormPreserve (`_dp`) or without.
    let builds: Vec<_> = VARIANTS.iter().flat_map(|v| [(v, false, false), (v, false, true), (v, true, false), (v, true, true)]).collect();
    std::thread::scope(|sc| {
        for &((name, src, kernel, defs), u64, dp) in &builds {
            let (glslc, out) = (&glslc, &out);
            sc.spawn(move || {
                let dst = out.join(format!("{name}{}{}.spv", if u64 { "_u64" } else { "" }, if dp { "_dp" } else { "" }));
                let status = Command::new(glslc)
                    .args([if *src == "ops.comp" { "--target-env=vulkan1.2" } else { "--target-env=vulkan1.1" }, "-O", &format!("-DKERNEL={kernel}")])
                    .args(defs.iter().map(|d| format!("-D{d}")))
                    .args(u64.then_some("-DU64"))
                    .args(dp.then_some("-DDENORM_PRESERVE"))
                    .args(env::var("AMAF_GLSL_DEFS").unwrap_or_default().split_whitespace().map(|d| format!("-D{d}")))
                    .arg(format!("shaders/{src}"))
                    .arg("-o")
                    .arg(&dst)
                    .status()
                    .unwrap_or_else(|e| panic!("failed to run {glslc} (install shaderc / the Vulkan SDK or set GLSLC): {e}"));
                assert!(status.success(), "glslc failed on {}", dst.display());
            });
        }
    });
}
