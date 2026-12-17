//! Micro-benchmark of the decode GEMV kernels on the model's matrix shapes.
use anyhow::Result;
use cudarc::driver::sys::CUevent_flags;
use cudarc::driver::{CudaContext, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::Ptx;

const PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/decode.ptx"));
const HG_PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/hgemv.ptx"));

fn main() -> Result<()> {
    let ctx = CudaContext::new(0)?;
    unsafe { ctx.disable_event_tracking() };
    let s = ctx.new_stream()?;
    let m = ctx.load_module(Ptx::from_src(PTX))?;
    let f = m.load_function("gemv_res")?;
    let shapes = [(1024, 2048), (1024, 3584), (7168, 1024), (8224, 1024), (248320, 1024)];
    if let Some(p) = std::env::var_os("BARRIER_PTX") {
        let ptx = std::fs::read_to_string(p)?;
        for g in [16, 32, 48] {
            println!("barrier, {g} blocks: {:.2} us", barrier_bench(&ptx, g, 2000)?);
        }
        return Ok(());
    }
    if std::env::args().nth(1).as_deref() == Some("hg") {
        return hg_bench(&ctx, std::env::args().nth(2).as_deref().unwrap_or("models/qwen3.5-0.8B"));
    }
    if std::env::args().nth(1).as_deref() == Some("hgc") {
        return hgc_bench(&ctx, &std::env::args().skip(2).collect::<Vec<_>>());
    }
    if std::env::args().nth(1).as_deref() == Some("hg2") {
        return hg2_bench(&ctx, &std::env::args().skip(2).collect::<Vec<_>>());
    }
    if std::env::args().nth(1).as_deref() == Some("hg8") {
        return hg8_bench(&ctx, std::env::args().nth(2).as_deref());
    }
    let blocks_opts: Vec<u32> = std::env::args().skip(1).map(|a| a.parse().unwrap()).collect();
    let blocks_opts = if blocks_opts.is_empty() { vec![0] } else { blocks_opts };
    for (n, k) in shapes {
        // Several copies so the matrices do not sit in L2 (4 MB on this GPU).
        let copies = (64 << 20) / (n * k * 2) + 1;
        let ws: Vec<_> = (0..copies).map(|i| s.clone_htod(&vec![(0x3c00 + i as u16) % 0x3f80; n * k])).collect::<Result<_, _>>()?;
        let x = s.clone_htod(&vec![0x3c00u16; k])?;
        let mut y = s.alloc_zeros::<u16>(n)?;
        let (ni, ki) = (n as i32, k as i32);
        for &b in &blocks_opts {
            let blocks = if b == 0 { (n as u32).div_ceil(16).min(16 * 64) } else { b };
            let cfg = LaunchConfig { grid_dim: (blocks, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: (k * 4) as u32 };
            let iters = 200;
            let mut run = |i: usize| unsafe { s.launch_builder(&f).arg(&ws[i % copies]).arg(&x).arg(&mut y).arg(&ni).arg(&ki).launch(cfg) };
            for i in 0..20 {
                run(i)?;
            }
            let e0 = s.record_event(Some(CUevent_flags::CU_EVENT_DEFAULT))?;
            for i in 0..iters {
                run(i)?;
            }
            let e1 = s.record_event(Some(CUevent_flags::CU_EVENT_DEFAULT))?;
            s.synchronize()?;
            let us = e0.elapsed_ms(&e1)? as f64 * 1e3 / iters as f64;
            let bytes = (n * k * 2) as f64;
            // Same launches captured into one CUDA graph.
            s.begin_capture(cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
            for i in 0..iters {
                run(i)?;
            }
            let g = s.end_capture(cudarc::driver::sys::CUgraphInstantiate_flags_enum(0))?.unwrap();
            g.launch()?;
            let e2 = s.record_event(Some(CUevent_flags::CU_EVENT_DEFAULT))?;
            g.launch()?;
            let e3 = s.record_event(Some(CUevent_flags::CU_EVENT_DEFAULT))?;
            s.synchronize()?;
            let gus = e2.elapsed_ms(&e3)? as f64 * 1e3 / iters as f64;
            println!(
                "{n:>7} x {k:<5} blocks {blocks:>5}: stream {us:8.2} us, graph {gus:8.2} us  {:6.1} GB/s  (ideal@176: {:.2} us)",
                bytes / gus / 1e3,
                bytes / 176e3
            );
        }
    }
    // Pure streaming reads of the same sizes.
    let probe = m.load_function("read_probe")?;
    let out = s.alloc_zeros::<u32>(1)?;
    for mb in [4usize, 7, 15, 64, 512] {
        let bytes = mb << 20;
        let copies = (64 << 20) / bytes + 1;
        let bufs: Vec<_> = (0..copies).map(|_| s.alloc_zeros::<u8>(bytes)).collect::<Result<_, _>>()?;
        let n = (bytes / 16) as i64;
        for blocks in [16u32 * 6, 16 * 24] {
            let cfg = LaunchConfig { grid_dim: (blocks, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            let iters = if mb > 100 { 10 } else { 200 };
            let run = |i: usize| unsafe { s.launch_builder(&probe).arg(&bufs[i % copies]).arg(&n).arg(&out).launch(cfg) };
            for i in 0..5 {
                run(i)?;
            }
            let e0 = s.record_event(Some(CUevent_flags::CU_EVENT_DEFAULT))?;
            for i in 0..iters {
                run(i)?;
            }
            let e1 = s.record_event(Some(CUevent_flags::CU_EVENT_DEFAULT))?;
            s.synchronize()?;
            let us = e0.elapsed_ms(&e1)? as f64 * 1e3 / iters as f64;
            println!("read {mb:>4} MiB blocks {blocks:>4}: {us:9.2} us  {:6.1} GB/s", bytes as f64 / us / 1e3);
        }
    }
    Ok(())
}

/// Grid-barrier cost: a megakernel run of `n` no-op ops on `grid` blocks.
#[allow(dead_code)]
pub fn barrier_bench(ptx: &str, grid: u32, n: usize) -> Result<f64> {
    let ctx = CudaContext::new(0)?;
    let s = ctx.new_stream()?;
    let m = ctx.load_module(Ptx::from_src(ptx))?;
    let f = m.load_function("mega_step")?;
    // Op is 120 bytes; type at offset 0.
    let mut ops = vec![0u8; 120 * n];
    for i in 0..n {
        ops[i * 120..i * 120 + 4].copy_from_slice(&5i32.to_le_bytes());
    }
    let ops = s.clone_htod(&ops)?;
    let mut bar = s.alloc_zeros::<u64>(1)?;
    let null = 0u64;
    let nops = n as i32;
    let mut base = 0u64;
    let cfg = LaunchConfig { grid_dim: (grid, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 14336 };
    let mut t = 0.0;
    for rep in 0..6 {
        let e0 = s.record_event(Some(CUevent_flags::CU_EVENT_DEFAULT))?;
        unsafe {
            s.launch_builder(&f).arg(&ops).arg(&nops).arg(&mut bar).arg(&base).arg(&null).launch_cooperative(cfg)?;
        }
        let e1 = s.record_event(Some(CUevent_flags::CU_EVENT_DEFAULT))?;
        s.synchronize()?;
        base += (n as u64 - 1) * grid as u64;
        if rep > 0 {
            t += e0.elapsed_ms(&e1)? as f64;
        }
    }
    Ok(t / 5.0 * 1e3 / (n - 1) as f64)
}

/// Compressed (Huffman) GEMV vs the same loop on BF16, on real weights.
/// `gemv-bench hg [model dir]`; HG_PTX = alternative hgemv build, HG_R / HG_LB = its rows per group / code length limit.
fn hg_bench(ctx: &std::sync::Arc<CudaContext>, model: &str) -> Result<()> {
    use amafloat_core::{hgemv, safetensors::SafeTensorsFile};
    let rows: usize = std::env::var("HG_R").ok().map(|v| v.parse()).transpose()?.unwrap_or(4);
    let lb: u32 = std::env::var("HG_LB").ok().map(|v| v.parse()).transpose()?.unwrap_or(8);
    let ptx = std::env::var("HG_PTX").ok().map(std::fs::read_to_string).transpose()?;
    let s = ctx.new_stream()?;
    let m = ctx.load_module(Ptx::from_src(ptx.as_deref().unwrap_or(HG_PTX)))?;
    let (fh, fp) = (m.load_function("hgemv")?, m.load_function("pgemv")?);
    let sms = ctx.attribute(cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)? as u32;
    let files = amafloat_core::safetensors::find_files(std::path::Path::new(model))?;
    let st = SafeTensorsFile::open(&files[0])?;
    let get = |names: &[&str]| -> Result<(Vec<u16>, usize, usize)> {
        let mut v = Vec::new();
        let mut n = 0;
        let mut k = 0;
        for name in names {
            let t = st.tensors.iter().find(|t| t.name == *name).ok_or_else(|| anyhow::anyhow!("no tensor {name}"))?;
            n += t.shape[0] as usize;
            k = t.shape[1] as usize;
            v.extend(st.data(t).as_chunks::<2>().0.iter().map(|b| u16::from_le_bytes(*b)));
        }
        Ok((v, n, k))
    };
    let p = "model.language_model.layers.0.";
    let cases: Vec<(&str, Vec<String>)> = vec![
        ("mlp.gate_up", vec![format!("{p}mlp.gate_proj.weight"), format!("{p}mlp.up_proj.weight")]),
        ("mlp.down", vec![format!("{p}mlp.down_proj.weight")]),
        ("delta.in_proj", vec![format!("{p}linear_attn.in_proj_qkv.weight"), format!("{p}linear_attn.in_proj_z.weight")]),
        ("delta.out_proj", vec![format!("{p}linear_attn.out_proj.weight")]),
        ("lm_head", vec!["model.language_model.embed_tokens.weight".into()]),
    ];
    println!("rows/group {rows}, code length limit {lb}");
    for (label, names) in cases {
        let names: Vec<&str> = names.iter().map(String::as_str).collect();
        let (w, n, k) = get(&names)?;
        let smem_h = (k * 4) as u32;
        let smem_p = (k * 4) as u32;
        let occ_h = fh.occupancy_max_active_blocks_per_multiprocessor(256, smem_h as usize, None)?;
        let occ_p = fp.occupancy_max_active_blocks_per_multiprocessor(256, smem_p as usize, None)?;
        let grid = sms * occ_h.min(occ_p);
        // Slices: a multiple of the warp count, about HG_GPS row groups each.
        let gps: usize = std::env::var("HG_GPS").ok().map(|v| v.parse()).transpose()?.unwrap_or(16);
        let nw = grid as usize * 8;
        let slices = (nw * ((n / rows) as f64 / (nw * gps) as f64).round().max(1.0) as usize).min(n / rows);
        let t0 = std::time::Instant::now();
        let h = hgemv::encode(&w, n, k, rows, slices, lb)?;
        let enc_s = t0.elapsed().as_secs_f64();
        let lut = &h.lut;
        let plain = (n * k * 2) as f64;
        let comp = h.bytes() as f64;
        // Copies so the data does not stay in L2.
        let copies = ((64usize << 20) as f64 / comp) as usize + 1;
        let wd: Vec<_> = (0..copies).map(|_| s.clone_htod(&w)).collect::<Result<_, _>>()?;
        let sd: Vec<_> = (0..copies).map(|_| s.clone_htod(&h.stream)).collect::<Result<_, _>>()?;
        let ld: Vec<_> = (0..copies).map(|_| s.clone_htod(&h.lo)).collect::<Result<_, _>>()?;
        let od = s.clone_htod(&h.slice_off)?;
        let lutd = s.clone_htod(lut)?;
        let xh: Vec<u16> = (0..k).map(|i| ((((i * 7919) % 2001) as f32 / 1000.0 - 1.0).to_bits() >> 16) as u16).collect();
        let x = s.clone_htod(&xh)?;
        let mut yh = s.alloc_zeros::<u16>(n)?;
        let mut yp = s.alloc_zeros::<u16>(n)?;
        let (ni, ki, si) = (n as i32, k as i32, slices as i32);
        let ch = LaunchConfig { grid_dim: (grid, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: smem_h };
        let cp = LaunchConfig { grid_dim: (grid, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: smem_p };
        // Correctness: identical summation order, so outputs must match bit for bit.
        unsafe {
            s.launch_builder(&fh).arg(&sd[0]).arg(&od).arg(&ld[0]).arg(&lutd).arg(&x).arg(&mut yh).arg(&ni).arg(&ki).arg(&si).launch(ch)?;
            s.launch_builder(&fp).arg(&wd[0]).arg(&x).arg(&mut yp).arg(&ni).arg(&ki).arg(&si).launch(cp)?;
        }
        let (a, b) = (s.clone_dtoh(&yh)?, s.clone_dtoh(&yp)?);
        let bad = a.iter().zip(&b).filter(|(x, y)| x != y).count();
        let iters = if n * k > 100 << 20 { 20 } else { 200 };
        let mut time = |hg: bool| -> Result<f64> {
            let run = |i: usize, y: &mut cudarc::driver::CudaSlice<u16>| unsafe {
                if hg {
                    s.launch_builder(&fh).arg(&sd[i % copies]).arg(&od).arg(&ld[i % copies]).arg(&lutd).arg(&x).arg(y).arg(&ni).arg(&ki).arg(&si).launch(ch)
                } else {
                    s.launch_builder(&fp).arg(&wd[i % copies]).arg(&x).arg(y).arg(&ni).arg(&ki).arg(&si).launch(cp)
                }
            };
            s.begin_capture(cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
            for i in 0..iters {
                run(i, &mut yh)?;
            }
            let g = s.end_capture(cudarc::driver::sys::CUgraphInstantiate_flags_enum(0))?.unwrap();
            g.launch()?;
            let mut best = f64::MAX;
            for _ in 0..3 {
                let e0 = s.record_event(Some(CUevent_flags::CU_EVENT_DEFAULT))?;
                g.launch()?;
                let e1 = s.record_event(Some(CUevent_flags::CU_EVENT_DEFAULT))?;
                s.synchronize()?;
                best = best.min(e0.elapsed_ms(&e1)? as f64 * 1e3 / iters as f64);
            }
            Ok(best)
        };
        let (mut th, mut tp) = (0.0, 0.0);
        for _ in 0..3 {
            tp += time(false)?;
            th += time(true)?;
        }
        let (th, tp) = (th / 3.0, tp / 3.0);
        println!(
            "{label:<15} {n:>6}x{k:<5} grid {grid:>3} slices {slices:>5}: ratio {:5.1}%  bf16 {tp:8.2} us ({:5.1} GB/s)  huff {th:8.2} us ({:5.1} GB/s eff, {:5.1} Gsym/s)  x{:.2}  mismatches {bad}  (encode {enc_s:.2}s)",
            100.0 * comp / plain,
            plain / tp / 1e3,
            comp / th / 1e3,
            (n * k) as f64 / th / 1e3,
            tp / th
        );
    }
    Ok(())
}

/// Read a 2-D little-endian uint16 `.npy` (C order).
fn read_npy_u16(path: &str) -> Result<(Vec<u16>, usize, usize)> {
    let b = std::fs::read(path)?;
    let hl = u16::from_le_bytes([b[8], b[9]]) as usize;
    let h = std::str::from_utf8(&b[10..10 + hl])?;
    anyhow::ensure!(h.contains("<u2") && h.contains("'fortran_order': False"), "{path}: need <u2 C-order");
    let sh = &h[h.find("'shape': (").unwrap() + 10..];
    let dims: Vec<usize> = sh[..sh.find(')').unwrap()].split(',').filter(|x| !x.trim().is_empty()).map(|x| x.trim().parse().unwrap()).collect();
    let v = b[10 + hl..].as_chunks::<2>().0.iter().map(|x| u16::from_le_bytes(*x)).collect();
    Ok((v, dims[0], dims[1]))
}

/// Block-context Huffman (`hgemv_cb`) vs plain Huffman (`hgemv`) vs BF16 on `.npy` matrices.
/// Env: HGC_PTX_DIR with `cb{CBS}_{NCB}.ptx` (hgemv.cu built with -DCBS -DNCB),
/// HGC_CFG = `block:books,...` (default 256:4,256:8,256:16,64:8,1024:8).
fn hgc_bench(ctx: &std::sync::Arc<CudaContext>, files: &[String]) -> Result<()> {
    use amafloat_core::{hgemv, hgemv_cb};
    let rows = 4usize;
    let lb = 8u32;
    let dir = std::env::var("HGC_PTX_DIR")?;
    // HGC_ALPHA=e8: code the full exponent (PTX built with -DE8).
    let alpha = if std::env::var("HGC_ALPHA").as_deref() == Ok("e8") { hgemv_cb::Alpha::Exp8 } else { hgemv_cb::Alpha::Hi };
    let cfg: Vec<(usize, usize)> = std::env::var("HGC_CFG")
        .unwrap_or("256:4,256:8,256:16,64:8,1024:8".into())
        .split(',')
        .map(|c| {
            let (a, b) = c.split_once(':').unwrap();
            (a.parse().unwrap(), b.parse().unwrap())
        })
        .collect();
    let s = ctx.new_stream()?;
    let m0 = ctx.load_module(Ptx::from_src(HG_PTX))?;
    let (fh, fp) = (m0.load_function("hgemv")?, m0.load_function("pgemv")?);
    let sms = ctx.attribute(cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)? as u32;
    for path in files {
        // A failing tensor or config is reported, the rest still run.
        let res = (|| -> Result<()> {
            let (w, n, k) = read_npy_u16(path)?;
            if k % 256 != 0 || n % rows != 0 || n < 64 {
                return Ok(());
            }
            let label = std::path::Path::new(path).file_stem().unwrap().to_string_lossy().replace("model.language_model.", "").replace("model.", "");
            let smem = (k * 4) as u32;
            let occ = fh.occupancy_max_active_blocks_per_multiprocessor(256, smem as usize, None)?.min(fp.occupancy_max_active_blocks_per_multiprocessor(
                256,
                smem as usize,
                None,
            )?);
            let grid = sms * occ;
            let nw = grid as usize * 8;
            let slices = (nw * ((n / rows) as f64 / (nw * 16) as f64).round().max(1.0) as usize).min(n / rows);
            let h = hgemv::encode(&w, n, k, rows, slices, lb)?;
            let plain = (n * k * 2) as f64;
            let xh: Vec<u16> = (0..k).map(|i| ((((i * 7919) % 2001) as f32 / 1000.0 - 1.0).to_bits() >> 16) as u16).collect();
            let x = s.clone_htod(&xh)?;
            let (ni, ki, si) = (n as i32, k as i32, slices as i32);
            let copies = ((64usize << 20) as f64 / h.bytes() as f64) as usize + 1;
            let wd: Vec<_> = (0..copies).map(|_| s.clone_htod(&w)).collect::<Result<_, _>>()?;
            let sd: Vec<_> = (0..copies).map(|_| s.clone_htod(&h.stream)).collect::<Result<_, _>>()?;
            let ld: Vec<_> = (0..copies).map(|_| s.clone_htod(&h.lo)).collect::<Result<_, _>>()?;
            let od = s.clone_htod(&h.slice_off)?;
            let lutd = s.clone_htod(&h.lut)?;
            let mut yp = s.alloc_zeros::<u16>(n)?;
            let yh = std::cell::RefCell::new(s.alloc_zeros::<u16>(n)?);
            let lc = LaunchConfig { grid_dim: (grid, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: smem };
            unsafe { s.launch_builder(&fp).arg(&wd[0]).arg(&x).arg(&mut yp).arg(&ni).arg(&ki).arg(&si).launch(lc)? };
            let yref = s.clone_dtoh(&yp)?;
            let iters = 200;
            // CUDA-graph timing of `iters` launches; best of 3.
            let time = |run: &dyn Fn(usize) -> Result<()>| -> Result<f64> {
                s.begin_capture(cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
                for i in 0..iters {
                    run(i)?;
                }
                let g = s.end_capture(cudarc::driver::sys::CUgraphInstantiate_flags_enum(0))?.unwrap();
                g.launch()?;
                let mut best = f64::MAX;
                for _ in 0..3 {
                    let e0 = s.record_event(Some(CUevent_flags::CU_EVENT_DEFAULT))?;
                    g.launch()?;
                    let e1 = s.record_event(Some(CUevent_flags::CU_EVENT_DEFAULT))?;
                    s.synchronize()?;
                    best = best.min(e0.elapsed_ms(&e1)? as f64 * 1e3 / iters as f64);
                }
                Ok(best)
            };
            let run_p = |i: usize| -> Result<()> {
                unsafe {
                    s.launch_builder(&fp).arg(&wd[i % copies]).arg(&x).arg(&mut *yh.borrow_mut()).arg(&ni).arg(&ki).arg(&si).launch(lc)?;
                }
                Ok(())
            };
            let hc: u64 = w.iter().map(|&v| h.lengths[(v >> 8) as usize] as u64).sum();
            println!(
                "{label:<45} {n:>6}x{k:<5} huff ratio {:5.2}% (codes {:5.3} b/w, payload {:5.2}%)",
                100.0 * h.bytes() as f64 / plain,
                hc as f64 / (n * k) as f64,
                100.0 * (hc as f64 / (n * k) as f64 + 8.0) / 16.0
            );
            for &(block, books) in &cfg {
                if block > k || k % block != 0 {
                    continue;
                }
                // NCB tables + x must fit the default 48 KB of shared memory.
                if (books.next_power_of_two().max(2) << lb) * if alpha == hgemv_cb::Alpha::Exp8 { 4 } else { 2 } + k * 4 > 48 << 10 {
                    println!("   B={block:<5} books={books:<3} skipped: shared memory");
                    continue;
                }
                let cbs = (block / 8).trailing_zeros();
                let ncb = books.next_power_of_two().max(2);
                let ptx = std::fs::read_to_string(format!("{dir}/cb{cbs}_{ncb}.ptx"))?;
                let m = ctx.load_module(Ptx::from_src(ptx))?;
                let fc = m.load_function("hgemv_cb")?;
                // Baseline from the same PTX (same target and flags) for a fair A/B.
                let fh = m.load_function("hgemv")?;
                let run_h = |i: usize| -> Result<()> {
                    unsafe {
                        s.launch_builder(&fh)
                            .arg(&sd[i % copies])
                            .arg(&od)
                            .arg(&ld[i % copies])
                            .arg(&lutd)
                            .arg(&x)
                            .arg(&mut *yh.borrow_mut())
                            .arg(&ni)
                            .arg(&ki)
                            .arg(&si)
                            .launch(lc)?;
                    }
                    Ok(())
                };
                let t0 = std::time::Instant::now();
                let (lens, ids) = hgemv_cb::cluster(&w, alpha, block, books, lb);
                let c = hgemv_cb::encode(&w, alpha, n, k, rows, slices, lb, block, lens, ids)?;
                let enc = t0.elapsed().as_secs_f64();
                let csd: Vec<_> = (0..copies).map(|_| s.clone_htod(&c.stream)).collect::<Result<_, _>>()?;
                let cod = s.clone_htod(&c.slice_off)?;
                // The kernel loads NCB tables: pad with zeros.
                let clut = if alpha == hgemv_cb::Alpha::Exp8 {
                    let mut v = c.lut_e8();
                    v.resize(ncb << lb, 0);
                    s.clone_htod(bytemuck::cast_slice::<u32, u16>(&v))?
                } else {
                    let mut v = c.lut.clone();
                    v.resize(ncb << lb, 0);
                    s.clone_htod(&v)?
                };
                let cld: Vec<_> = (0..copies).map(|_| s.clone_htod(&c.lo)).collect::<Result<_, _>>()?;
                let cid = s.clone_htod(&c.gids)?;
                let nb = c.lengths.len() as i32;
                let run_c = |i: usize| -> Result<()> {
                    unsafe {
                        s.launch_builder(&fc)
                            .arg(&csd[i % copies])
                            .arg(&cod)
                            .arg(&cld[i % copies])
                            .arg(&clut)
                            .arg(&cid)
                            .arg(&x)
                            .arg(&mut *yh.borrow_mut())
                            .arg(&ni)
                            .arg(&ki)
                            .arg(&si)
                            .arg(&nb)
                            .launch(lc)?;
                    }
                    Ok(())
                };
                run_c(0)?;
                s.synchronize()?;
                let bad = s.clone_dtoh(&*yh.borrow())?.iter().zip(&yref).filter(|(a, b)| a != b).count();
                let (mut tp, mut th, mut tc) = (0.0, 0.0, 0.0);
                // Rotate the order every round: a power-capped GPU slows down over a round.
                for round in 0..3 {
                    for f in 0..3 {
                        match (f + round) % 3 {
                            0 => tp += time(&run_p)?,
                            1 => th += time(&run_h)?,
                            _ => tc += time(&run_c)?,
                        }
                    }
                }
                let (tp, th, tc) = (tp / 3.0, th / 3.0, tc / 3.0);
                println!(
                    "   B={block:<5} books={books:<3} ratio {:5.2}% (codes {:5.3} b/w, ids {:.3} b/w, payload {:5.2}%)  bf16 {tp:7.2}  huff {th:7.2}  cb {tc:7.2} us  cb/huff x{:.3}  mism {bad}  enc {enc:.1}s",
                    100.0 * c.bytes() as f64 / plain,
                    c.code_bits(&w) as f64 / (n * k) as f64,
                    c.id_bits() as f64 / block as f64,
                    100.0 * (c.code_bits(&w) as f64 / (n * k) as f64 + c.id_bits() as f64 / block as f64 + 8.0) / 16.0,
                    th / tc
                );
            }
            Ok(())
        })();
        if let Err(e) = res {
            println!("{path}: error {e}");
        }
    }
    Ok(())
}

/// 8-bit Huffman GEMV (`hgemv8`) vs plain 8-bit (`pgemv8`).
/// `gemv-bench hg8 [8bit.safetensors]`: benchmarks real 8-bit tensors if a path is given,
/// or synthetic Gaussian INT8 matrices otherwise.
fn hg8_bench(ctx: &std::sync::Arc<CudaContext>, model: Option<&str>) -> Result<()> {
    use amafloat_core::{
        hgemv::{self, WeightDtype},
        safetensors::SafeTensorsFile,
    };
    let rows = 4usize;
    let s = ctx.new_stream()?;
    let m = ctx.load_module(Ptx::from_src(HG_PTX))?;
    let (fh8, fh10, fh12, fp) = (m.load_function("hgemv8_lb8")?, m.load_function("hgemv8_lb10")?, m.load_function("hgemv8_lb12")?, m.load_function("pgemv8")?);
    let sms = ctx.attribute(cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)? as u32;

    let mut cases: Vec<(String, WeightDtype, usize, usize, Vec<u8>, Vec<f32>)> = Vec::new();
    if let Some(path) = model {
        let files = amafloat_core::safetensors::find_files(std::path::Path::new(path))?;
        let st = SafeTensorsFile::open(&files[0])?;
        for t in &st.tensors {
            let dt = match t.dtype.as_str() {
                "F8_E4M3" => WeightDtype::F8E4M3,
                "F8_E5M2" => WeightDtype::F8E5M2,
                "I8" => WeightDtype::I8,
                "U8" => WeightDtype::U8,
                _ => continue,
            };
            if t.shape.len() != 2 {
                continue;
            }
            let (n, k) = (t.shape[0] as usize, t.shape[1] as usize);
            if n % rows != 0 || k % 256 != 0 || n * k < 1 << 20 {
                continue;
            }
            let sc_name = format!("{}_scale", t.name);
            let scales = if let Some(sc_t) = st.tensors.iter().find(|x| x.name == sc_name && x.dtype == "F32") {
                st.data(sc_t).as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()
            } else {
                vec![1.0f32; n]
            };
            cases.push((t.name.clone(), dt, n, k, st.data(t).to_vec(), scales));
            if cases.len() >= 5 {
                break;
            }
        }
        anyhow::ensure!(!cases.is_empty(), "no compatible 2D 8-bit tensors found in {path}");
    } else {
        let mut seed = 42u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as f64 / (1u64 << 53) as f64
        };
        for (label, n, k) in [("mlp.gate_up", 7168usize, 1024usize), ("mlp.down", 1024, 3584), ("lm_head_sub", 16384, 1024)] {
            let w: Vec<u8> = (0..n * k)
                .map(|_| {
                    let (u1, u2) = (next().max(1e-300), next());
                    let g = (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos() * 14.0;
                    g.clamp(-127.0, 127.0).round() as i8 as u8
                })
                .collect();
            let scales: Vec<f32> = (0..n).map(|i| 0.01 + (i as f32) * 1e-5).collect();
            cases.push((label.into(), WeightDtype::I8, n, k, w, scales));
        }
    }

    for (label, dtype, n, k, w, scales) in cases {
        let smem = (k * 4) as u32;
        let nw_est = sms as usize * 16;
        let slices_est = (nw_est * ((n / rows) as f64 / (nw_est * 16) as f64).round().max(1.0) as usize).min(n / rows);
        let h_probe = hgemv::encode_u8(&w, dtype, n, k, rows, slices_est, 0)?;
        let fh = match h_probe.lb {
            12 => &fh12,
            10 => &fh10,
            _ => &fh8,
        };
        let occ = fh.occupancy_max_active_blocks_per_multiprocessor(256, smem as usize, None)?.min(fp.occupancy_max_active_blocks_per_multiprocessor(
            256,
            smem as usize,
            None,
        )?);
        let grid = sms * occ;
        let nw = grid as usize * 8;
        let slices = (nw * ((n / rows) as f64 / (nw * 16) as f64).round().max(1.0) as usize).min(n / rows);
        let h = if slices == slices_est { h_probe } else { hgemv::encode_u8(&w, dtype, n, k, rows, slices, 0)? };
        let val_lut = h.value_lut();
        let plain = (n * k) as f64;
        let comp = h.bytes() as f64;

        let copies = ((64usize << 20) as f64 / comp) as usize + 1;
        let wd: Vec<_> = (0..copies).map(|_| s.clone_htod(&w)).collect::<Result<_, _>>()?;
        let sd: Vec<_> = (0..copies).map(|_| s.clone_htod(&h.stream)).collect::<Result<_, _>>()?;
        let od = s.clone_htod(&h.slice_off)?;
        let lutd = s.clone_htod(&h.lut)?;
        let vlutd = s.clone_htod(&val_lut)?;
        let scaled = s.clone_htod(&scales)?;
        let xh: Vec<u16> = (0..k).map(|i| ((((i * 7919) % 2001) as f32 / 1000.0 - 1.0).to_bits() >> 16) as u16).collect();
        let x = s.clone_htod(&xh)?;
        let mut yh = s.alloc_zeros::<u16>(n)?;
        let mut yp = s.alloc_zeros::<u16>(n)?;
        let (ni, ki, si, mode) = (n as i32, k as i32, slices as i32, 0i32);
        let cfg = LaunchConfig { grid_dim: (grid, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: smem };

        unsafe {
            s.launch_builder(fh)
                .arg(&sd[0])
                .arg(&od)
                .arg(&lutd)
                .arg(&vlutd)
                .arg(&scaled)
                .arg(&x)
                .arg(&mut yh)
                .arg(&ni)
                .arg(&ki)
                .arg(&si)
                .arg(&mode)
                .launch(cfg)?;
            s.launch_builder(&fp).arg(&wd[0]).arg(&vlutd).arg(&scaled).arg(&x).arg(&mut yp).arg(&ni).arg(&ki).arg(&si).arg(&mode).launch(cfg)?;
        }
        let (a, b) = (s.clone_dtoh(&yh)?, s.clone_dtoh(&yp)?);
        let bad = a.iter().zip(&b).filter(|(x, y)| x != y).count();

        let iters = if n * k > 100 << 20 { 20 } else { 200 };
        let mut time = |hg: bool| -> Result<f64> {
            let run = |i: usize, y: &mut cudarc::driver::CudaSlice<u16>| unsafe {
                if hg {
                    s.launch_builder(fh)
                        .arg(&sd[i % copies])
                        .arg(&od)
                        .arg(&lutd)
                        .arg(&vlutd)
                        .arg(&scaled)
                        .arg(&x)
                        .arg(y)
                        .arg(&ni)
                        .arg(&ki)
                        .arg(&si)
                        .arg(&mode)
                        .launch(cfg)
                } else {
                    s.launch_builder(&fp).arg(&wd[i % copies]).arg(&vlutd).arg(&scaled).arg(&x).arg(y).arg(&ni).arg(&ki).arg(&si).arg(&mode).launch(cfg)
                }
            };
            s.begin_capture(cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
            for i in 0..iters {
                run(i, &mut yh)?;
            }
            let g = s.end_capture(cudarc::driver::sys::CUgraphInstantiate_flags_enum(0))?.unwrap();
            g.launch()?;
            let mut best = f64::MAX;
            for _ in 0..3 {
                let e0 = s.record_event(Some(CUevent_flags::CU_EVENT_DEFAULT))?;
                g.launch()?;
                let e1 = s.record_event(Some(CUevent_flags::CU_EVENT_DEFAULT))?;
                s.synchronize()?;
                best = best.min(e0.elapsed_ms(&e1)? as f64 * 1e3 / iters as f64);
            }
            Ok(best)
        };
        let (mut th, mut tp) = (0.0, 0.0);
        for _ in 0..3 {
            tp += time(false)?;
            th += time(true)?;
        }
        let (th, tp) = (th / 3.0, tp / 3.0);
        let short = if label.len() > 36 { format!("…{}", &label[label.len() - 35..]) } else { label };
        println!(
            "{short:<36} {dtype:?} lb={:<2} {n:>6}x{k:<5}: ratio {:5.1}%  plain8 {tp:7.2} us ({:5.1} GB/s)  huff8 {th:7.2} us ({:5.1} GB/s eff)  x{:.2}  mismatches {bad}",
            h.lb,
            100.0 * comp / plain,
            plain / tp / 1e3,
            comp / th / 1e3,
            tp / th
        );
    }
    Ok(())
}

/// Layout v2 (`hgemv2`: paired streams, e8 alphabet, longer codes) vs v1 (`hgemv`) vs BF16
/// on `.npy` matrices. HG2_PTX_DIR holds `{variant}.ptx` (hgemv.cu with -DH2E8 / -DH2LB);
/// HG2_VARIANTS = comma list of `hi8`, `e8_8`, `hi10`, `e8_10`, ... (alphabet_lb).
/// HG2_NW = warps for the slice count (default: 16 per SM, as the megakernel).
fn hg2_bench(ctx: &std::sync::Arc<CudaContext>, files: &[String]) -> Result<()> {
    use amafloat_core::{hgemv, hgemv2};
    let dir = std::env::var("HG2_PTX_DIR")?;
    let variants: Vec<String> = std::env::var("HG2_VARIANTS").unwrap_or("hi_8,e8_8,e8_10".into()).split(',').map(String::from).collect();
    let s = ctx.new_stream()?;
    let sms = ctx.attribute(cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)? as usize;
    let nw: usize = std::env::var("HG2_NW").ok().map(|v| v.parse()).transpose()?.unwrap_or(sms * 16);
    let gps: usize = std::env::var("HG2_GPS").ok().map(|v| v.parse()).transpose()?.unwrap_or(16);
    anyhow::ensure!(gps > 0 && nw > 0 && nw.checked_mul(gps).is_some(), "need valid HG2_GPS and HG2_NW");
    let mods: Vec<_> = variants
        .iter()
        .map(|v| -> Result<_> {
            let m = ctx.load_module(Ptx::from_src(std::fs::read_to_string(format!("{dir}/{v}.ptx"))?))?;
            Ok((m.load_function("hgemv")?, m.load_function("hgemv2")?, m.load_function("pgemv")?))
        })
        .collect::<Result<_>>()?;
    let mut tot = vec![(0.0f64, 0.0f64, 0.0f64, 0.0f64); variants.len()]; // (v1 bytes, v2 bytes, v1 us, v2 us)
    let mut tot_plain = 0.0;
    for path in files {
        let (w, n, k) = read_npy_u16(path)?;
        if k == 0 || n == 0 || k % 256 != 0 || n % 4 != 0 {
            continue;
        }
        let label = std::path::Path::new(path).file_stem().unwrap().to_string_lossy().replace("model.language_model.", "").replace("model.", "");
        let g = n / 4;
        let slices = (nw * ((g as f64 / (nw * gps) as f64).round() as usize).max(1)).min(g);
        let smem = (k * 4) as u32;
        // Match occupancy across variants, including the larger experimental LUTs.
        let limit = ctx.attribute(cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN)? as u32;
        let mut occ = u32::MAX;
        for (fh, f2, fp) in &mods {
            for f in [fh, f2, fp] {
                use cudarc::driver::sys::CUfunction_attribute as Attr;
                let fixed = f.get_attribute(Attr::CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES)? as u32;
                anyhow::ensure!(fixed + smem <= limit, "K={k}: {fixed} static + {smem} dynamic exceeds {limit} B");
                f.set_attribute(Attr::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem as i32)?;
                occ = occ.min(f.occupancy_max_active_blocks_per_multiprocessor(256, smem as usize, None)?);
            }
        }
        anyhow::ensure!(occ > 0, "no resident block at K={k}");
        let (_, _, fp0) = &mods[0];
        let grid = sms as u32 * occ;
        let lc = LaunchConfig { grid_dim: (grid, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: smem };
        let plain = (n * k * 2) as f64;
        tot_plain += plain;
        let h1 = hgemv::encode(&w, n, k, 4, slices, 8)?;
        let copies = ((64usize << 20) as f64 / h1.bytes() as f64) as usize + 1;
        let xh: Vec<u16> = (0..k).map(|i| ((((i * 7919) % 2001) as f32 / 1000.0 - 1.0).to_bits() >> 16) as u16).collect();
        let x = s.clone_htod(&xh)?;
        let (ni, ki, si) = (n as i32, k as i32, slices as i32);
        let wd = s.clone_htod(&w)?;
        let s1: Vec<_> = (0..copies).map(|_| s.clone_htod(&h1.stream)).collect::<Result<_, _>>()?;
        let l1: Vec<_> = (0..copies).map(|_| s.clone_htod(&h1.lo)).collect::<Result<_, _>>()?;
        let o1 = s.clone_htod(&h1.slice_off)?;
        let lut1 = s.clone_htod(&h1.lut)?;
        let y = std::cell::RefCell::new(s.alloc_zeros::<u16>(n)?);
        unsafe { s.launch_builder(fp0).arg(&wd).arg(&x).arg(&mut *y.borrow_mut()).arg(&ni).arg(&ki).arg(&si).launch(lc)? };
        let yref = s.clone_dtoh(&*y.borrow())?;
        let iters = 200;
        let time = |run: &dyn Fn(usize) -> Result<()>| -> Result<f64> {
            s.begin_capture(cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
            for i in 0..iters {
                run(i)?;
            }
            let gr = s.end_capture(cudarc::driver::sys::CUgraphInstantiate_flags_enum(0))?.unwrap();
            gr.launch()?;
            let mut samples = [0.0; 3];
            for sample in &mut samples {
                let e0 = s.record_event(Some(CUevent_flags::CU_EVENT_DEFAULT))?;
                gr.launch()?;
                let e1 = s.record_event(Some(CUevent_flags::CU_EVENT_DEFAULT))?;
                s.synchronize()?;
                *sample = e0.elapsed_ms(&e1)? as f64 * 1e3 / iters as f64;
            }
            samples.sort_by(f64::total_cmp);
            Ok(samples[1])
        };
        print!("{label:<48} {n:>6}x{k:<5} sl {slices:>5} blocks/SM {occ} v1 {:5.2}%", 100.0 * h1.bytes() as f64 / plain);
        for (vi, v) in variants.iter().enumerate() {
            // Variant name: alphabet (hi / e8), lb, optional b<books>: hi8, e8_10, hi8b4.
            let (vb, books) = v.split_once('b').map(|(a, b)| (a, b.parse().unwrap())).unwrap_or((v.as_str(), 1usize));
            let (alpha, lb) = vb.split_once('_').unwrap_or((&vb[..2], &vb[2..]));
            let alpha = if alpha == "e8" { hgemv2::Alpha::Exp8 } else { hgemv2::Alpha::Hi };
            let lb: u32 = lb.parse()?;
            let h2 = hgemv2::encode(&w, n, k, slices, alpha, lb, books)?;
            if std::env::var_os("HG2_CHECK").is_some() {
                let d = hgemv2::decode(&h2);
                let bad = d.iter().zip(&w).filter(|(a, b)| a != b).count();
                anyhow::ensure!(bad == 0, "{label} {v}: {bad} CPU mismatches");
            }
            let fbn = h2.rot.iter().step_by(2).filter(|&&r| r >> 5 != 0).count();
            let (fh, f2, _) = &mods[vi];
            let s2: Vec<_> = (0..copies).map(|_| s.clone_htod(&h2.stream)).collect::<Result<_, _>>()?;
            let l2: Vec<_> = (0..copies).map(|_| s.clone_htod(&h2.lo)).collect::<Result<_, _>>()?;
            let o2 = s.clone_htod(&h2.meta())?;
            let mut rot = h2.rot.clone();
            rot.resize(rot.len() + 4, 0);
            let r2 = s.clone_htod(&rot)?;
            let lut2 = s.clone_htod(&h2.lut)?;
            let run1 = |i: usize| -> Result<()> {
                unsafe {
                    s.launch_builder(fh)
                        .arg(&s1[i % copies])
                        .arg(&o1)
                        .arg(&l1[i % copies])
                        .arg(&lut1)
                        .arg(&x)
                        .arg(&mut *y.borrow_mut())
                        .arg(&ni)
                        .arg(&ki)
                        .arg(&si)
                        .launch(lc)?;
                }
                Ok(())
            };
            let run2 = |i: usize| -> Result<()> {
                unsafe {
                    s.launch_builder(f2)
                        .arg(&s2[i % copies])
                        .arg(&o2)
                        .arg(&r2)
                        .arg(&l2[i % copies])
                        .arg(&lut2)
                        .arg(&x)
                        .arg(&mut *y.borrow_mut())
                        .arg(&ni)
                        .arg(&ki)
                        .arg(&si)
                        .launch(lc)?;
                }
                Ok(())
            };
            // A missing store must not inherit the expected output from the previous kernel.
            let poison: Vec<u16> = yref.iter().map(|v| !v).collect();
            s.memcpy_htod(&poison, &mut *y.borrow_mut())?;
            run2(0)?;
            let bad2 = s.clone_dtoh(&*y.borrow())?.iter().zip(&yref).filter(|(a, b)| a != b).count();
            s.memcpy_htod(&poison, &mut *y.borrow_mut())?;
            run1(0)?;
            let bad1 = s.clone_dtoh(&*y.borrow())?.iter().zip(&yref).filter(|(a, b)| a != b).count();
            anyhow::ensure!(bad1 + bad2 == 0, "{label} {v}: mismatches v1 {bad1}, v2 {bad2}");
            let (mut t1, mut t2) = (0.0, 0.0);
            for _ in 0..2 {
                t1 += time(&run1)?;
                t2 += time(&run2)?;
                t2 += time(&run2)?;
                t1 += time(&run1)?;
            }
            let t = &mut tot[vi];
            t.0 += h1.bytes() as f64;
            t.1 += h2.bytes() as f64;
            t.2 += t1 / 4.0;
            t.3 += t2 / 4.0;
            print!(" | {v}: {:5.2}% x{:.3}{}", 100.0 * h2.bytes() as f64 / plain, t1 / t2, if fbn > 0 { format!(" fb{fbn}") } else { String::new() },);
        }
        println!();
    }
    anyhow::ensure!(tot_plain > 0.0, "no aligned hg2 matrices");
    for (vi, v) in variants.iter().enumerate() {
        let t = tot[vi];
        println!(
            "TOTAL {v}: v1 {:6.3}% -> v2 {:6.3}% ({:+.3} pt), time sum v1 {:9.1} us v2 {:9.1} us, speed x{:.3}",
            100.0 * t.0 / tot_plain,
            100.0 * t.1 / tot_plain,
            100.0 * (t.1 - t.0) / tot_plain,
            t.2,
            t.3,
            t.2 / t.3
        );
    }
    Ok(())
}
