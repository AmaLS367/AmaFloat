//! Micro-benchmark of the decode GEMV kernels on the model's matrix shapes.
use anyhow::Result;
use cudarc::driver::{CudaContext, LaunchConfig, PushKernelArg};
use cudarc::driver::sys::CUevent_flags;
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
            for i in 0..20 { run(i)?; }
            let e0 = s.record_event(Some(CUevent_flags::CU_EVENT_DEFAULT))?;
            for i in 0..iters { run(i)?; }
            let e1 = s.record_event(Some(CUevent_flags::CU_EVENT_DEFAULT))?;
            s.synchronize()?;
            let us = e0.elapsed_ms(&e1)? as f64 * 1e3 / iters as f64;
            let bytes = (n * k * 2) as f64;
            // Same launches captured into one CUDA graph.
            s.begin_capture(cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
            for i in 0..iters { run(i)?; }
            let g = s.end_capture(cudarc::driver::sys::CUgraphInstantiate_flags_enum(0))?.unwrap();
            g.launch()?;
            let e2 = s.record_event(Some(CUevent_flags::CU_EVENT_DEFAULT))?;
            g.launch()?;
            let e3 = s.record_event(Some(CUevent_flags::CU_EVENT_DEFAULT))?;
            s.synchronize()?;
            let gus = e2.elapsed_ms(&e3)? as f64 * 1e3 / iters as f64;
            println!("{n:>7} x {k:<5} blocks {blocks:>5}: stream {us:8.2} us, graph {gus:8.2} us  {:6.1} GB/s  (ideal@176: {:.2} us)", bytes / gus / 1e3, bytes / 176e3);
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
            for i in 0..5 { run(i)?; }
            let e0 = s.record_event(Some(CUevent_flags::CU_EVENT_DEFAULT))?;
            for i in 0..iters { run(i)?; }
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
        unsafe { s.launch_builder(&f).arg(&ops).arg(&nops).arg(&mut bar).arg(&base).arg(&null).launch_cooperative(cfg)?; }
        let e1 = s.record_event(Some(CUevent_flags::CU_EVENT_DEFAULT))?;
        s.synchronize()?;
        base += (n as u64 - 1) * grid as u64;
        if rep > 0 { t += e0.elapsed_ms(&e1)? as f64; }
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
            v.extend(st.data(t).chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])));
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
            for i in 0..iters { run(i, &mut yh)?; }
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
        for _ in 0..3 { tp += time(false)?; th += time(true)?; }
        let (th, tp) = (th / 3.0, tp / 3.0);
        println!(
            "{label:<15} {n:>6}x{k:<5} grid {grid:>3} slices {slices:>5}: ratio {:5.1}%  bf16 {tp:8.2} us ({:5.1} GB/s)  huff {th:8.2} us ({:5.1} GB/s eff, {:5.1} Gsym/s)  x{:.2}  mismatches {bad}  (encode {enc_s:.2}s)",
            100.0 * comp / plain, plain / tp / 1e3, comp / th / 1e3, (n * k) as f64 / th / 1e3, tp / th
        );
    }
    Ok(())
}
