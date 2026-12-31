//! Compile the Vulkan kernels (shaders/*.comp) to SPIR-V with glslc and, for Metal,
//! translate the ops.comp kernels to MSL with spirv-cross (one GLSL source for both).
use std::{env, path::Path, path::PathBuf, process::Command};

/// (output name, source, KERNEL, extra defines)
const VARIANTS: &[(&str, &str, &str, &[&str])] = &[
    ("hgemv", "amafloat.comp", "K_HGEMV", &[]),
    ("hgemv_hx", "amafloat.comp", "K_HGEMV", &["HX"]),
    ("pgemv", "amafloat.comp", "K_PGEMV", &[]),
    ("pgemv_hx", "amafloat.comp", "K_PGEMV", &["HX"]),
    ("hgemv8_lb8", "amafloat.comp", "K_HGEMV8", &["LB=8"]),
    ("hgemv8_lb10", "amafloat.comp", "K_HGEMV8", &["LB=10"]),
    ("hgemv8_lb12", "amafloat.comp", "K_HGEMV8", &["LB=12"]),
    ("pgemv8", "amafloat.comp", "K_PGEMV8", &[]),
    ("dequant", "amafloat.comp", "K_DEQUANT", &[]),
    ("gather", "amafloat.comp", "K_GATHER", &[]),
    // Decode ops of the per-op Vulkan engine (amafloat-engine vkfast.rs).
    ("op_gemv", "ops.comp", "K_GEMV", &[]),
    ("op_gemv_hz", "ops.comp", "K_GEMV", &["HZ"]),
    ("op_gemv_xg", "ops.comp", "K_GEMV", &["XG"]),
    ("op_gemv_hz_xg", "ops.comp", "K_GEMV", &["HZ", "XG"]),
    ("op_gemv_t4", "ops.comp", "K_GEMV", &["SPEC=4"]),
    ("op_gemv_hz_t4", "ops.comp", "K_GEMV", &["HZ", "SPEC=4"]),
    ("op_gemv_t2", "ops.comp", "K_GEMV", &["SPEC=2"]),
    ("op_gemv_hz_t2", "ops.comp", "K_GEMV", &["HZ", "SPEC=2"]),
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
    // The DFlash 2 drafter (amafloat-engine vkdflash.rs; Vulkan only).
    ("op_df_rmsnorm", "dflash.comp", "K_RMSNORM", &[]),
    ("op_df_gather", "dflash.comp", "K_GATHER", &[]),
    ("op_df_conv", "dflash.comp", "K_CONV", &[]),
    ("op_df_norm_rope", "dflash.comp", "K_NORM_ROPE", &[]),
    ("op_df_silu_mul", "dflash.comp", "K_SILU_MUL", &[]),
    ("op_df_attn", "dflash.comp", "K_ATTN", &[]),
    ("op_df_merge", "dflash.comp", "K_MERGE", &[]),
    ("op_df_topk", "dflash.comp", "K_TOPK", &[]),
    ("op_df_select", "dflash.comp", "K_SELECT", &[]),
    ("op_df_tobf", "dflash.comp", "K_TOBF", &[]),
    // The convolutions of the speech codec (amafloat-engine tts/convs.rs; Vulkan only).
    ("op_tts_conv", "codec.comp", "K_CONV", &[]),
    ("op_tts_snake", "codec.comp", "K_SNAKE", &[]),
];

fn main() {
    println!("cargo:rerun-if-changed=shaders");
    println!("cargo:rerun-if-env-changed=GLSLC");
    println!("cargo:rerun-if-env-changed=AMAF_GLSL_DEFS");
    println!("cargo:rerun-if-env-changed=SPIRV_CROSS");
    println!("cargo:rerun-if-env-changed=AMAF_MSL");
    let glslc = env::var("GLSLC").unwrap_or_else(|_| "glslc".into());
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    // MSL: for Apple targets, or anywhere with AMAF_MSL=1 (the CPU emulator of the Metal kernels).
    let apple = env::var("CARGO_CFG_TARGET_VENDOR").is_ok_and(|v| v == "apple");
    let emu = env::var_os("CARGO_FEATURE_METAL_EMU").is_some() && !apple;
    if env::var_os("CARGO_FEATURE_METAL").is_some() && (apple || emu || env::var_os("AMAF_MSL").is_some_and(|v| v == "1")) {
        msl(&glslc, &out);
    }
    #[cfg(feature = "metal-emu")]
    if emu {
        metal_emu(&out);
    }
    if env::var_os("CARGO_FEATURE_VULKAN").is_none() {
        return;
    }
    // Each kernel in 4 builds: stream buffer as 32-bit pair or u64 (`_u64`), and
    // with f32 DenormPreserve (`_dp`) or without.
    let builds: Vec<_> = VARIANTS.iter().flat_map(|v| [(v, false, false), (v, false, true), (v, true, false), (v, true, true)]).collect();
    std::thread::scope(|sc| {
        for &((name, src, kernel, defs), u64, dp) in &builds {
            let (glslc, out) = (&glslc, &out);
            sc.spawn(move || {
                let dst = out.join(format!("{name}{}{}.spv", if u64 { "_u64" } else { "" }, if dp { "_dp" } else { "" }));
                let status = Command::new(glslc)
                    .args([if *src != "amafloat.comp" { "--target-env=vulkan1.2" } else { "--target-env=vulkan1.1" }, "-O", &format!("-DKERNEL={kernel}")])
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

/// The ops.comp kernels as MSL 3.0 (buffer device addresses -> `device` pointers from
/// `gpuAddress`): glslc (no DenormPreserve: SPV_KHR_float_controls has no MSL form) ->
/// spirv-cross, entry point renamed to the kernel name. Each kernel with 32-bit and
/// 64-bit (`_u64`) stream buffers. Writes `msl_ops.rs`: `OPS: &[(name, source)]`.
/// Specialization constant 0 (x staging length, sizes a threadgroup array) becomes the
/// macro SPIRV_CROSS_CONSTANT_ID_0, constants 1 and 2 function constants.
fn msl(glslc: &str, out: &Path) {
    let cross = env::var("SPIRV_CROSS").unwrap_or_else(|_| "spirv-cross".into());
    let ops: Vec<_> =
        VARIANTS.iter().filter(|v| v.1 == "ops.comp" && !v.3.iter().any(|d| d.starts_with("SPEC="))).flat_map(|v| [(v, false), (v, true)]).collect();
    std::thread::scope(|sc| {
        for &(&(name, src, kernel, defs), u64) in &ops {
            let cross = &cross;
            sc.spawn(move || {
                let base = format!("{name}{}", if u64 { "_u64" } else { "" });
                let spv = out.join(format!("msl_{base}.spv"));
                let status = Command::new(glslc)
                    .args(["--target-env=vulkan1.2", "-O", &format!("-DKERNEL={kernel}")])
                    .args(defs.iter().map(|d| format!("-D{d}")))
                    .args(u64.then_some("-DU64"))
                    .args(env::var("AMAF_GLSL_DEFS").unwrap_or_default().split_whitespace().map(|d| format!("-D{d}")))
                    .arg(format!("shaders/{src}"))
                    .arg("-o")
                    .arg(&spv)
                    .status()
                    .unwrap_or_else(|e| panic!("failed to run {glslc} (install shaderc, e.g. `brew install shaderc`, or set GLSLC): {e}"));
                assert!(status.success(), "glslc failed on {}", spv.display());
                let dst = out.join(format!("{base}.metal"));
                let status = Command::new(cross)
                    .arg(&spv)
                    // --force-temporary: no expression forwarding. spirv-cross otherwise moves a
                    // load through a buffer pointer past a store to the same address (the LFM3 /
                    // Qwen4 conv ring read its new value: wrong logits).
                    .args(["--msl", "--msl-version", "30000", "--force-temporary", "--rename-entry-point", "main", &base, "comp", "--output"])
                    .arg(&dst)
                    .status()
                    .unwrap_or_else(|e| panic!("failed to run {cross} (install spirv-cross, e.g. `brew install spirv-cross`, or set SPIRV_CROSS): {e}"));
                assert!(status.success(), "spirv-cross failed on {}", spv.display());
                // The shaders have none: a workgroup barrier was narrowed (see cache_barrier in ops.comp).
                let msl = std::fs::read_to_string(&dst).unwrap();
                assert!(!msl.contains("simdgroup_barrier"), "spirv-cross lost a workgroup barrier in {}", dst.display());
            });
        }
    });
    let mut rs = String::from("/// ops.comp kernels as MSL (build.rs): (name, source).\npub const OPS: &[(&str, &str)] = &[\n");
    for &(&(name, ..), u64) in &ops {
        let base = format!("{name}{}", if u64 { "_u64" } else { "" });
        rs += &format!("    (\"{base}\", include_str!(concat!(env!(\"OUT_DIR\"), \"/{base}.metal\"))),\n");
    }
    rs += "];\n";
    std::fs::write(out.join("msl_ops.rs"), rs).unwrap();
}

/// The CPU emulator of the Metal decode kernels: every MSL kernel (32-bit streams) through
/// tools/metal-emu/ops2cpp.py, amafloat.metal through msl2cpp.py (gather), compiled with
/// ops_emu.cpp into a static library.
#[cfg(feature = "metal-emu")]
fn metal_emu(out: &Path) {
    let tools = Path::new("tools/metal-emu");
    println!("cargo:rerun-if-changed=tools/metal-emu");
    let py = env::var("PYTHON").unwrap_or_else(|_| "python3".into());
    let names: Vec<&str> = VARIANTS.iter().filter(|v| v.1 == "ops.comp" && !v.3.iter().any(|d| d.starts_with("SPEC="))).map(|v| v.0).collect();
    let mut b = cc::Build::new();
    b.cpp(true).std("c++20").opt_level(2).flag_if_supported("-ffp-contract=off").flag("-pthread").warnings(false);
    // Threadgroup arrays sized by the x staging length (uvec4) get this many elements x 4.
    b.define("EMU_XS_MAX", "2048").include(tools).include(out);
    for n in &names {
        let cpp = out.join(format!("emu_{n}.cpp"));
        let st = Command::new(&py).arg(tools.join("ops2cpp.py")).arg(out.join(format!("{n}.metal"))).arg(&cpp).arg(n).status().expect("python3");
        assert!(st.success(), "ops2cpp.py failed on {n}");
        b.file(cpp);
    }
    let st = Command::new(&py).arg(tools.join("msl2cpp.py")).arg("shaders/amafloat.metal").arg(out.join("amafloat_metal.cpp")).status().expect("python3");
    assert!(st.success(), "msl2cpp.py failed");
    std::fs::copy(tools.join("metal_emu.h"), out.join("metal_emu.h")).unwrap();
    let list: String = names.iter().map(|n| format!("K({n})\n")).collect();
    std::fs::write(out.join("ops_emu_kernels.h"), list).unwrap();
    b.file(tools.join("ops_emu.cpp"));
    b.compile("amaf_metal_emu");
}
