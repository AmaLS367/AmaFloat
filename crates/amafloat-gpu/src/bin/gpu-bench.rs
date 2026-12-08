//! Correctness + speed of the Vulkan / Metal kernels on real weights.
//!
//! `gpu-bench [--backend vulkan|metal] [--device N] [--model DIR] [hg|hg8|all]`
//! Every output is compared bit for bit with the CPU replica (`reference`).
use anyhow::{Result, bail};
use clap::Parser;

#[derive(Parser)]
struct Args {
    /// hg (BF16 Huffman GEMV, dequant, gather), hg8 (8-bit), all, or list (devices).
    #[arg(default_value = "all")]
    what: String,
    #[arg(long, default_value = "vulkan")]
    backend: String,
    /// Device index (see `list`).
    #[arg(long)]
    device: Option<usize>,
    #[arg(long, default_value = "models/qwen3.5-0.8B")]
    model: String,
    /// Row groups per slice target.
    #[arg(long, default_value_t = 16)]
    gps: usize,
    /// Skip timing.
    #[arg(long)]
    check_only: bool,
}

/// BF16 test matrices from layer 0 of the model (as the CUDA `gemv-bench hg`).
#[allow(clippy::type_complexity)]
pub fn bf16_cases(model: &str) -> Result<Vec<(String, Vec<u16>, usize, usize)>> {
    use amafloat_core::safetensors::{SafeTensorsFile, find_files};
    let files = find_files(std::path::Path::new(model))?;
    let st = SafeTensorsFile::open(&files[0])?;
    let get = |names: &[String]| -> Result<(Vec<u16>, usize, usize)> {
        let (mut v, mut n, mut k) = (Vec::new(), 0, 0);
        for name in names {
            let t = st.tensors.iter().find(|t| t.name == *name).ok_or_else(|| anyhow::anyhow!("no tensor {name}"))?;
            n += t.shape[0] as usize;
            k = t.shape[1] as usize;
            v.extend(st.data(t).chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])));
        }
        Ok((v, n, k))
    };
    let p = "model.language_model.layers.0.";
    let cases = [
        ("mlp.gate_up", vec![format!("{p}mlp.gate_proj.weight"), format!("{p}mlp.up_proj.weight")]),
        ("mlp.down", vec![format!("{p}mlp.down_proj.weight")]),
        ("delta.in_proj", vec![format!("{p}linear_attn.in_proj_qkv.weight"), format!("{p}linear_attn.in_proj_z.weight")]),
        ("delta.out_proj", vec![format!("{p}linear_attn.out_proj.weight")]),
        ("lm_head", vec!["model.language_model.embed_tokens.weight".into()]),
    ];
    cases
        .into_iter()
        .map(|(l, names)| {
            let (w, n, k) = get(&names)?;
            Ok((l.to_string(), w, n, k))
        })
        .collect()
}

/// Synthetic Gaussian INT8 matrices with per-row scales.
#[allow(clippy::type_complexity)]
pub fn i8_cases() -> Vec<(String, Vec<u8>, usize, usize, Vec<f32>)> {
    let mut seed = 42u64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 11) as f64 / (1u64 << 53) as f64
    };
    [("mlp.gate_up", 7168usize, 1024usize), ("mlp.down", 1024, 3584), ("lm_head_sub", 16384, 1024)]
        .into_iter()
        .map(|(label, n, k)| {
            let w: Vec<u8> = (0..n * k)
                .map(|_| {
                    let (u1, u2) = (next().max(1e-300), next());
                    let g = (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos() * 14.0;
                    g.clamp(-127.0, 127.0).round() as i8 as u8
                })
                .collect();
            let scales: Vec<f32> = (0..n).map(|i| 0.01 + (i as f32) * 1e-5).collect();
            (label.into(), w, n, k, scales)
        })
        .collect()
}

pub fn test_x(k: usize) -> Vec<u16> {
    (0..k).map(|i| ((((i * 7919) % 2001) as f32 / 1000.0 - 1.0).to_bits() >> 16) as u16).collect()
}

pub fn mismatches<T: PartialEq>(a: &[T], b: &[T]) -> usize {
    a.iter().zip(b).filter(|(x, y)| x != y).count() + a.len().abs_diff(b.len())
}

fn main() -> Result<()> {
    let args = Args::parse();
    match args.backend.as_str() {
        #[cfg(feature = "vulkan")]
        "vulkan" => vk::main(&args),
        #[cfg(all(feature = "metal", target_vendor = "apple"))]
        "metal" => mtl::main(&args),
        b => bail!("backend {b} not built in (features: vulkan, metal on Apple targets)"),
    }
}

#[cfg(feature = "vulkan")]
mod vk {
    use super::*;
    use amafloat_core::hgemv::{self, WeightDtype};
    use amafloat_gpu::{OutMode, reference as rf, suggest_slices, vulkan::Vulkan};

    pub fn main(args: &Args) -> Result<()> {
        if args.what == "list" {
            for (i, n) in amafloat_gpu::vulkan::devices()?.iter().enumerate() {
                println!("{i}: {n}");
            }
            return Ok(());
        }
        let v = Vulkan::new(args.device)?;
        println!(
            "Vulkan device: {} ({} cores, warps {}, f32 denormals {})",
            v.name,
            v.cores,
            v.warps(),
            if v.denorm_preserve { "kept" } else { "flushed" }
        );
        let mut fails = 0;
        if args.what == "hg" || args.what == "all" {
            fails += hg(&v, args)?;
        }
        if args.what == "hg8" || args.what == "all" {
            fails += hg8(&v, args)?;
        }
        if fails > 0 {
            bail!("{fails} checks failed");
        }
        println!("all checks bit-exact");
        Ok(())
    }

    /// Best-of-3 average time per launch (us) of `iters` launches.
    fn time(v: &Vulkan, d: &[amafloat_gpu::vulkan::Dispatch], iters: usize) -> Result<f64> {
        v.run(d, 2)?;
        let mut best = f64::MAX;
        for _ in 0..3 {
            best = best.min(v.run(d, iters)? / 1e3 / (iters * d.len()) as f64);
        }
        Ok(best)
    }

    fn hg(v: &Vulkan, args: &Args) -> Result<usize> {
        let mut fails = 0;
        let ftz = !v.denorm_preserve;
        for (label, w, n, k) in bf16_cases(&args.model)? {
            let slices = suggest_slices(n, v.warps(), args.gps);
            let h = hgemv::encode(&w, n, k, 4, slices, 8)?;
            let g = v.upload_hgemv(&h)?;
            let xh = test_x(k);
            let x = v.upload(&xh)?;
            let wd = v.upload(&w)?;
            let (yh, yp) = (v.alloc(n * 2)?, v.alloc(n * 2)?);
            let bias_h: Vec<u16> = (0..n).map(|i| rf::f2bf((i % 17) as f32 * 0.125 - 1.0)).collect();
            let bias = v.upload(&bias_h)?;
            let yb = v.alloc(n * 2)?;
            v.run(&[v.hgemv(&g, &x, None, &yh)?, v.pgemv(&wd, n, k, slices, &x, &yp)?, v.hgemv(&g, &x, Some(&bias), &yb)?], 1)?;
            let (a, b, c) = (v.read::<u16>(&yh, n)?, v.read::<u16>(&yp, n)?, v.read::<u16>(&yb, n)?);
            let want = rf::gemv_bf16(&w, n, k, &xh, None, ftz);
            let want_b = rf::gemv_bf16(&w, n, k, &xh, Some(&bias_h), ftz);
            let (m_h, m_p, m_b) = (mismatches(&a, &want), mismatches(&b, &want), mismatches(&c, &want_b));

            // Dequant + gather.
            let dq = v.alloc(n * k * 2)?;
            let ids_h: Vec<u32> = [0, 1, 5, n / 3, n / 2 + 1, n - 4, n - 1].iter().map(|&i| i as u32).collect();
            let ids = v.upload(&ids_h)?;
            let (go, gs) = (v.alloc(ids_h.len() * k * 2)?, v.alloc(ids_h.len() * k * 2)?);
            v.run(&[v.dequant(&g, &dq), v.gather(&g, &ids, ids_h.len(), &go, None), v.gather(&g, &ids, ids_h.len(), &gs, Some(0.37))], 1)?;
            let m_dq = mismatches(&v.read::<u16>(&dq, n * k)?, &w);
            let m_g = mismatches(&v.read::<u16>(&go, ids_h.len() * k)?, &rf::gather_bf16(&w, k, &ids_h, None, ftz));
            let m_gs = mismatches(&v.read::<u16>(&gs, ids_h.len() * k)?, &rf::gather_bf16(&w, k, &ids_h, Some(0.37), ftz));
            let bad = m_h + m_p + m_b + m_dq + m_g + m_gs;
            fails += (bad > 0) as usize;

            let plain = (n * k * 2) as f64;
            let comp = h.bytes() as f64;
            let timing = if args.check_only {
                String::new()
            } else {
                // Copies so the weights do not stay in L2.
                let copies = ((64usize << 20) as f64 / comp) as usize + 1;
                let gs: Vec<_> = (0..copies).map(|_| v.upload_hgemv(&h)).collect::<Result<_>>()?;
                let ws: Vec<_> = (0..copies).map(|_| v.upload(&w)).collect::<Result<_>>()?;
                let dh: Vec<_> = gs.iter().map(|g| v.hgemv(g, &x, None, &yh)).collect::<Result<_>>()?;
                let dp: Vec<_> = ws.iter().map(|wd| v.pgemv(wd, n, k, slices, &x, &yp)).collect::<Result<_>>()?;
                let iters = (if n * k > 100 << 20 { 10usize } else { 100 }).div_ceil(copies).max(1);
                let (mut th, mut tp) = (0.0, 0.0);
                for _ in 0..3 {
                    tp += time(v, &dp, iters)?;
                    th += time(v, &dh, iters)?;
                }
                let (th, tp) = (th / 3.0, tp / 3.0);
                format!(
                    "bf16 {tp:8.2} us ({:5.1} GB/s)  huff {th:8.2} us ({:5.1} GB/s eff)  x{:.2}  ",
                    plain / tp / 1e3,
                    comp / th / 1e3,
                    tp / th
                )
            };
            println!(
                "{label:<15} {n:>6}x{k:<5} slices {slices:>5}: ratio {:5.1}%  {timing}mismatches hgemv {m_h} pgemv {m_p} bias {m_b} dequant {m_dq} gather {m_g}/{m_gs}",
                100.0 * comp / plain
            );
        }
        Ok(fails)
    }

    fn hg8(v: &Vulkan, args: &Args) -> Result<usize> {
        let mut fails = 0;
        let ftz = !v.denorm_preserve;
        for (label, w, n, k, scales) in i8_cases() {
            let slices = suggest_slices(n, v.warps(), args.gps);
            let h = hgemv::encode_u8(&w, WeightDtype::I8, n, k, 4, slices, 0)?;
            let lut = h.value_lut();
            let g = v.upload_hgemv8(&h)?;
            let xh = test_x(k);
            let x = v.upload(&xh)?;
            let wd = v.upload(&w)?;
            let vl = v.upload(&lut)?;
            let sc = v.upload(&scales)?;
            let y0: Vec<u16> = (0..n).map(|i| rf::f2bf(i as f32 * 0.01)).collect();
            let mut bad_s = String::new();
            for mode in [OutMode::Bf16, OutMode::ResidualBf16, OutMode::F32] {
                let (yh, yp) = (v.upload(&y0)?, v.upload(&y0)?);
                let (yh, yp) = if mode == OutMode::F32 { (v.alloc(n * 4)?, v.alloc(n * 4)?) } else { (yh, yp) };
                v.run(&[v.hgemv8(&g, Some(&sc), &x, &yh, mode)?, v.pgemv8(&wd, &vl, Some(&sc), n, k, slices, &x, &yp, mode)?], 1)?;
                let want = rf::gemv_u8(&w, n, k, &lut, Some(&scales), &xh, mode, Some(&y0), ftz);
                let (a, b): (Vec<u32>, Vec<u32>) = if mode == OutMode::F32 {
                    (v.read(&yh, n)?, v.read(&yp, n)?)
                } else {
                    (v.read::<u16>(&yh, n)?.into_iter().map(u32::from).collect(), v.read::<u16>(&yp, n)?.into_iter().map(u32::from).collect())
                };
                let (mh, mp) = (mismatches(&a, &want), mismatches(&b, &want));
                fails += (mh + mp > 0) as usize;
                bad_s += &format!(" {mode:?} {mh}/{mp}");
            }
            let comp = h.bytes() as f64;
            let timing = if args.check_only {
                String::new()
            } else {
                let y = v.alloc(n * 2)?;
                let dh = [v.hgemv8(&g, Some(&sc), &x, &y, OutMode::Bf16)?];
                let dp = [v.pgemv8(&wd, &vl, Some(&sc), n, k, slices, &x, &y, OutMode::Bf16)?];
                let (tp, th) = (time(v, &dp, 100)?, time(v, &dh, 100)?);
                format!("plain8 {tp:7.2} us  huff8 {th:7.2} us  x{:.2}  ", tp / th)
            };
            println!("{label:<12} lb={:<2} {n:>6}x{k:<5}: ratio {:5.1}%  {timing}mismatches h/p:{bad_s}", h.lb, 100.0 * comp / (n * k) as f64);
        }
        Ok(fails)
    }
}

#[cfg(all(feature = "metal", target_vendor = "apple"))]
mod mtl {
    use super::*;
    use amafloat_core::hgemv::{self, WeightDtype};
    use amafloat_gpu::{OutMode, metal::Metal, reference as rf, suggest_slices};

    pub fn main(args: &Args) -> Result<()> {
        let m = Metal::new()?;
        println!("Metal device: {}", m.name);
        // Metal compiles with fast math off; f32 denormals are kept on Apple GPUs.
        let ftz = false;
        let mut fails = 0;
        if args.what == "hg" || args.what == "all" {
            for (label, w, n, k) in bf16_cases(&args.model)? {
                let slices = suggest_slices(n, m.warps(), args.gps);
                let h = hgemv::encode(&w, n, k, 4, slices, 8)?;
                let g = m.upload_hgemv(&h)?;
                let xh = test_x(k);
                let x = m.upload(&xh);
                let wd = m.upload(&w);
                let (yh, yp) = (m.alloc(n * 2), m.alloc(n * 2));
                let dq = m.alloc(n * k * 2);
                let ids_h: Vec<u32> = [0, 1, 5, n / 3, n / 2 + 1, n - 4, n - 1].iter().map(|&i| i as u32).collect();
                let ids = m.upload(&ids_h);
                let go = m.alloc(ids_h.len() * k * 2);
                m.run(
                    &[
                        m.hgemv(&g, &x, None, &yh)?,
                        m.pgemv(&wd, n, k, slices, &x, &yp)?,
                        m.dequant(&g, &dq),
                        m.gather(&g, &ids, ids_h.len(), &go, None),
                    ],
                    1,
                )?;
                let want = rf::gemv_bf16(&w, n, k, &xh, None, ftz);
                let mh = mismatches(&m.read::<u16>(&yh, n), &want);
                let mp = mismatches(&m.read::<u16>(&yp, n), &want);
                let md = mismatches(&m.read::<u16>(&dq, n * k), &w);
                let mg = mismatches(&m.read::<u16>(&go, ids_h.len() * k), &rf::gather_bf16(&w, k, &ids_h, None, ftz));
                fails += (mh + mp + md + mg > 0) as usize;
                let timing = if args.check_only {
                    String::new()
                } else {
                    let dh = [m.hgemv(&g, &x, None, &yh)?];
                    let dp = [m.pgemv(&wd, n, k, slices, &x, &yp)?];
                    let (tp, th) = (m.run(&dp, 100)? / 1e5, m.run(&dh, 100)? / 1e5);
                    format!("bf16 {tp:8.2} us  huff {th:8.2} us  x{:.2}  ", tp / th)
                };
                println!("{label:<15} {n:>6}x{k:<5}: {timing}mismatches hgemv {mh} pgemv {mp} dequant {md} gather {mg}");
            }
        }
        if args.what == "hg8" || args.what == "all" {
            for (label, w, n, k, scales) in i8_cases() {
                let slices = suggest_slices(n, m.warps(), args.gps);
                let h = hgemv::encode_u8(&w, WeightDtype::I8, n, k, 4, slices, 0)?;
                let lut = h.value_lut();
                let g = m.upload_hgemv8(&h)?;
                let xh = test_x(k);
                let (x, sc) = (m.upload(&xh), m.upload(&scales));
                let y = m.alloc(n * 4);
                m.run(&[m.hgemv8(&g, Some(&sc), &x, &y, OutMode::F32)?], 1)?;
                let want = rf::gemv_u8(&w, n, k, &lut, Some(&scales), &xh, OutMode::F32, None, ftz);
                let mh = mismatches(&m.read::<u32>(&y, n), &want);
                fails += (mh > 0) as usize;
                println!("{label:<12} lb={:<2} {n:>6}x{k:<5}: mismatches {mh}", h.lb);
            }
        }
        if fails > 0 {
            bail!("{fails} checks failed");
        }
        println!("all checks bit-exact");
        Ok(())
    }
}
