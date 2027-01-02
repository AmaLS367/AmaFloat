//! Compile the CUDA kernels to PTX with nvcc.
//!
//! The PTX targets the oldest architecture the toolkit supports (sm_70 with CUDA 12, sm_75
//! with CUDA 13), not the local GPU: the driver JIT-compiles it for whatever GPU runs it
//! (T4, A10/A100, L4, H100, B200, RTX 20xx-50xx ...). nvcc emits the same PTX for sm_75..sm_90
//! except for the `.target` line, so this costs nothing on newer GPUs.
//! `AMAF_PTX_ARCH=<cap>` overrides the target; 60 builds for Pascal (GTX 10xx, P100) and needs
//! CUDA 12 (13 dropped sm_60). `CUDA_COMPUTE_CAP` is only read by candle.
//! `AMAF_PTX_CACHE=<dir>` reuses kernels compiled before (build/ptx_cache.rs).
use std::{
    env,
    path::{Path, PathBuf},
    process::Command,
    time::SystemTime,
};

#[path = "build/ptx_cache.rs"]
mod ptx_cache;

fn main() {
    for f in [
        "kernels/common.cuh",
        "kernels/op.cuh",
        "kernels/fattn.cu",
        "kernels/decode.cu",
        "kernels/mega.cu",
        "kernels/hgemv.cu",
        "kernels/q4.cuh",
        "kernels/dory.cuh",
        "kernels/kvz.cuh",
        "kernels/dflash.cu",
        "kernels/assist.cu",
    ] {
        println!("cargo:rerun-if-changed={f}");
    }
    // AMAF_PTX_CACHE is left out on purpose: it never changes the result.
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=build/ptx_cache.rs");
    println!("cargo:rerun-if-env-changed=AMAF_PTX_ARCH");
    println!("cargo:rerun-if-env-changed=CUDA_ROOT");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=NVCC_APPEND_FLAGS");
    if env::var_os("CARGO_FEATURE_CUDA").is_none() {
        return;
    }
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
        Err(_) => lowest_arch(&nvcc),
    };
    // Below sm_70 the grid barrier uses fences (BARRIER_FENCE in mega.cu) and loads bypass L1 (`uncached_loads`).
    assert!(cap >= 60, "AMAF_PTX_ARCH={cap}: the kernels need sm_60 or newer");
    assert!(cap >= 70 || target_archs(&nvcc).contains(&cap), "AMAF_PTX_ARCH={cap}: {} cannot target sm_{cap}, use a CUDA 12 toolkit", nvcc.display());
    println!("cargo:rustc-env=AMAF_PTX_ARCH={cap}");
    // mega_hz: the megakernel with Huffman-coded weights; mega_hz_anyk: also K % 256 != 0.
    let builds = [
        ("decode", "decode", ""),
        ("mega", "mega", ""),
        ("mega_hz", "mega", "-DHZ"),
        ("mega_hz_anyk", "mega", "-DHZ -DHZ_ANYK"),
        // _hz2: stream layout v2, the --hz default (amafloat-core hgemv2.rs; AMAF_HZ2=0 for v1).
        ("mega_hz2", "mega", "-DHZ -DHZ2"),
        ("mega_hz2_anyk", "mega", "-DHZ -DHZ2 -DHZ_ANYK"),
        ("mega_hz2_sw", "mega", "-DHZ -DHZ2 -DSW"),
        ("mega_hz2_anyk_sw", "mega", "-DHZ -DHZ2 -DHZ_ANYK -DSW"),
        ("mega_hz2_pk", "mega", "-DHZ -DHZ2 -DSWIGLU_PK"),
        ("mega_hz2_anyk_pk", "mega", "-DHZ -DHZ2 -DHZ_ANYK -DSWIGLU_PK"),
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
        // _dory: Dory 2.0 (Gated DeltaProduct, passes modulated by loop conditioning).
        ("mega_dory", "mega", "-DDORY -DSPLIT"),
        ("mega_hz2_dory", "mega", "-DHZ -DHZ2 -DDORY"),
        // _spec: speculative verify, every GEMV over SPEC_T tokens (fast.rs `Spec`).
        ("mega_spec", "mega", "-DSPEC=4"),
        ("mega_hz_spec", "mega", "-DHZ -DSPEC=4"),
        ("mega_hz_anyk_spec", "mega", "-DHZ -DHZ_ANYK -DSPEC=4"),
        ("mega_hz2_spec", "mega", "-DHZ -DHZ2 -DSPEC=4"),
        ("mega_hz2_anyk_spec", "mega", "-DHZ -DHZ2 -DHZ_ANYK -DSPEC=4"),
        ("mega_sw_spec", "mega", "-DSW -DSPEC=4"),
        ("mega_sp_spec", "mega", "-DSPLIT -DSPEC=4"),
        ("mega_q4_spec", "mega", "-DQ4 -DSPLIT -DSPEC=4"),
        ("mega_hz_q4_spec", "mega", "-DHZ -DQ4 -DSPEC=4"),
        ("mega_sw_sp_spec", "mega", "-DSW -DSPLIT -DSPEC=4"),
        ("mega_hz_sw_spec", "mega", "-DHZ -DSW -DSPEC=4"),
        ("mega_hz_anyk_sw_spec", "mega", "-DHZ -DHZ_ANYK -DSW -DSPEC=4"),
        ("mega_hz2_sw_spec", "mega", "-DHZ -DHZ2 -DSW -DSPEC=4"),
        ("mega_hz2_anyk_sw_spec", "mega", "-DHZ -DHZ2 -DHZ_ANYK -DSW -DSPEC=4"),
        // _xg: verify builds that stage the MLP down projection's inputs partly in global memory
        // (SPEC_T x intermediate size beyond shared memory: Nanbeige 4.3 on sm_75).
        ("mega_spec_xg", "mega", "-DSPEC=4 -DSPEC_XG"),
        ("mega_hz_spec_xg", "mega", "-DHZ -DSPEC=4 -DSPEC_XG"),
        ("mega_hz_anyk_spec_xg", "mega", "-DHZ -DHZ_ANYK -DSPEC=4 -DSPEC_XG"),
        ("mega_hz2_spec_xg", "mega", "-DHZ -DHZ2 -DSPEC=4 -DSPEC_XG"),
        ("mega_hz2_anyk_spec_xg", "mega", "-DHZ -DHZ2 -DHZ_ANYK -DSPEC=4 -DSPEC_XG"),
        ("mega_sp_spec_xg", "mega", "-DSPLIT -DSPEC=4 -DSPEC_XG"),
        // _spec2: two tokens, for two sequences at once (fast/lanes.rs `batch_step`).
        ("mega_spec2", "mega", "-DSPEC=2"),
        ("mega_sp_spec2", "mega", "-DSPLIT -DSPEC=2"),
        ("mega_hz2_spec2", "mega", "-DHZ -DHZ2 -DSPEC=2"),
        ("mega_hz2_anyk_spec2", "mega", "-DHZ -DHZ2 -DHZ_ANYK -DSPEC=2"),
        ("mega_sw_spec2", "mega", "-DSW -DSPEC=2"),
        ("mega_sw_sp_spec2", "mega", "-DSW -DSPLIT -DSPEC=2"),
        ("mega_hz2_sw_spec2", "mega", "-DHZ -DHZ2 -DSW -DSPEC=2"),
        ("mega_hz2_anyk_sw_spec2", "mega", "-DHZ -DHZ2 -DHZ_ANYK -DSW -DSPEC=2"),
        // _bs<k>: the draft model of --bit-split, k mantissa bits per weight (HZ2 layout).
        ("mega_hz2_bs3", "mega", "-DHZ -DHZ2 -DBS=3"),
        ("mega_hz2_anyk_bs3", "mega", "-DHZ -DHZ2 -DHZ_ANYK -DBS=3"),
        ("mega_hz2_sw_bs3", "mega", "-DHZ -DHZ2 -DSW -DBS=3"),
        ("mega_hz2_pk_bs3", "mega", "-DHZ -DHZ2 -DSWIGLU_PK -DBS=3"),
        ("mega_hz2_anyk_pk_bs3", "mega", "-DHZ -DHZ2 -DHZ_ANYK -DSWIGLU_PK -DBS=3"),
        ("mega_hz2_bs4", "mega", "-DHZ -DHZ2 -DBS=4"),
        ("mega_hz2_anyk_bs4", "mega", "-DHZ -DHZ2 -DHZ_ANYK -DBS=4"),
        ("mega_hz2_sw_bs4", "mega", "-DHZ -DHZ2 -DSW -DBS=4"),
        ("mega_hz2_pk_bs4", "mega", "-DHZ -DHZ2 -DSWIGLU_PK -DBS=4"),
        ("mega_hz2_anyk_pk_bs4", "mega", "-DHZ -DHZ2 -DHZ_ANYK -DSWIGLU_PK -DBS=4"),
        // _bg: the same with a grid in VRAM (--bit-split grid).
        ("mega_hz2_bg", "mega", "-DHZ -DHZ2 -DBG"),
        ("mega_hz2_anyk_bg", "mega", "-DHZ -DHZ2 -DHZ_ANYK -DBG"),
        ("mega_hz2_sw_bg", "mega", "-DHZ -DHZ2 -DSW -DBG"),
        ("mega_hz2_pk_bg", "mega", "-DHZ -DHZ2 -DSWIGLU_PK -DBG"),
        ("mega_hz2_anyk_pk_bg", "mega", "-DHZ -DHZ2 -DHZ_ANYK -DSWIGLU_PK -DBG"),
        ("mega_hz2_dory_bs3", "mega", "-DHZ -DHZ2 -DDORY -DBS=3"),
        ("mega_hz2_dory_bs4", "mega", "-DHZ -DHZ2 -DDORY -DBS=4"),
        ("mega_hz2_dory_bg", "mega", "-DHZ -DHZ2 -DDORY -DBG"),
        // The check of those drafts.
        ("mega_dory_spec", "mega", "-DDORY -DSPLIT -DSPEC=4 -DSPEC_XG"),
        // Several sequences at once with --hz (fast/dory.rs `batch_step`; BF16: the check above).
        ("mega_hz2_dory_spec", "mega", "-DHZ -DHZ2 -DDORY -DSPEC=4 -DSPEC_XG"),
        ("hgemv", "hgemv", ""),
        // DFlash 2 draft models (dflash.rs).
        ("dflash", "dflash", ""),
        // Their matrices with --hz: 8 rows, one pass over the weights.
        ("dflash_hz", "mega", "-DHZ -DHZ2 -DSPEC=8 -DSPEC_XG -DDF8"),
        // The Gemma 4 assistant (assist.rs).
        ("assist", "assist", ""),
        // Prefill attention on tensor cores (bf16 mma): sm_80+, loaded only on such GPUs.
        ("fattn", "fattn", ""),
    ];
    // _kvz: the same megakernel builds with KVZ caches (lossless compressed KV, kvz.cuh);
    // Dory and --bit-split do not take them.
    let kvz: Vec<(String, &str, String)> = builds
        .iter()
        .filter(|b| b.1 == "mega" && !b.0.contains("_dory") && !b.0.contains("_bs") && !b.0.contains("_bg") && b.0 != "dflash_hz")
        .map(|&(name, src, defs)| (format!("{name}_kvz"), src, format!("{defs} -DKVZ")))
        .collect();
    let builds: Vec<(String, &str, String)> = builds.iter().map(|&(n, s, d)| (n.to_string(), s, d.to_string())).chain(kvz).collect();
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    // mega_ptx(name): every megakernel build by name.
    let table: String = builds
        .iter()
        .filter(|b| b.1 == "mega")
        .map(|b| format!("        \"{0}\" => Some(include_str!(concat!(env!(\"OUT_DIR\"), \"/{0}.ptx\"))),\n", b.0))
        .collect();
    std::fs::write(
        out_dir.join("mega_ptx.rs"),
        format!("/// PTX of the megakernel build `name` (build.rs).\npub(crate) fn mega_ptx(name: &str) -> Option<&'static str> {{\n    match name {{\n{table}        _ => None,\n    }}\n}}\n"),
    )
    .unwrap();
    let start = SystemTime::now();
    let cache = ptx_cache::PtxCache::from_env(&nvcc);
    // Independent nvcc runs: in parallel.
    std::thread::scope(|s| {
        let jobs: Vec<_> = builds
            .iter()
            .map(|(name, src, defs)| {
                let (nvcc, cache, out) = (&nvcc, &cache, out_dir.join(format!("{name}.ptx")));
                s.spawn(move || {
                    let src = format!("kernels/{src}.cu");
                    let cap = if name == "fattn" { cap.max(80) } else { cap };
                    let mut args: Vec<String> = ["-ptx", "-O3", "-std=c++17", "-lineinfo"].map(String::from).into();
                    args.push(format!("-arch=sm_{cap}"));
                    if is_msvc {
                        args.extend(["-Xcompiler", "/Zc:preprocessor"].map(String::from));
                    }
                    args.extend(defs.split_whitespace().map(String::from));
                    let entry = cache.as_ref().and_then(|c| Some((c, c.entry(&args, &src)?)));
                    if !entry.as_ref().is_some_and(|(c, e)| c.load(e, &out)) {
                        let status =
                            Command::new(nvcc).args(&args).args([&src, "-o"]).arg(&out).status().unwrap_or_else(|e| {
                                panic!("failed to run {}: {e} (is the CUDA toolkit installed and CUDA_PATH / CUDA_ROOT set?)", nvcc.display())
                            });
                        assert!(status.success(), "nvcc failed on {src} {defs}");
                        if let Some((c, e)) = &entry {
                            c.store(e, &out);
                        }
                    }
                    if cap < 70 && src == "kernels/mega.cu" {
                        let ptx = std::fs::read_to_string(&out).unwrap();
                        std::fs::write(&out, uncached_loads(&ptx)).unwrap();
                    }
                })
            })
            .collect();
        for j in jobs {
            j.join().unwrap();
        }
    });
    if let Some(c) = &cache {
        c.prune(start);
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

/// Plain global loads (`ld.global.<type>`) as `ld.global.cg`: before sm_70 the L1 caches of
/// different SMs are not coherent within a launch, and the ops of the megakernel pass
/// activations between blocks. `nc` loads (weights, never written) keep using L1.
fn uncached_loads(ptx: &str) -> String {
    let mut out = String::with_capacity(ptx.len() + ptx.len() / 64);
    let mut parts = ptx.split("ld.global.");
    out.push_str(parts.next().unwrap());
    for rest in parts {
        out.push_str("ld.global.");
        if !["cg.", "nc.", "ca.", "cs."].iter().any(|c| rest.starts_with(c)) {
            out.push_str("cg.");
        }
        out.push_str(rest);
    }
    out
}

/// The oldest of sm_70 / sm_75 / sm_80 this nvcc can target. Not sm_60, which would cost
/// newer GPUs the acquire / release barrier: Pascal builds ask for it (`AMAF_PTX_ARCH=60`).
fn lowest_arch(nvcc: &Path) -> u32 {
    let caps = target_archs(nvcc);
    [70, 75, 80].into_iter().find(|c| caps.contains(c)).unwrap_or(80)
}

/// Compute capabilities this nvcc can target.
fn target_archs(nvcc: &Path) -> Vec<u32> {
    let out = Command::new(nvcc)
        .arg("--list-gpu-arch")
        .output()
        .unwrap_or_else(|e| panic!("failed to run {}: {e} (is the CUDA toolkit installed and CUDA_PATH / CUDA_ROOT set?)", nvcc.display()));
    let list = String::from_utf8_lossy(&out.stdout);
    list.split_whitespace().filter_map(|a| a.strip_prefix("compute_")?.parse().ok()).collect()
}
