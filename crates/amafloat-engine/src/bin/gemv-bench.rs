//! Micro-benchmark of the decode GEMV kernels on the model's matrix shapes.
use anyhow::Result;
use cudarc::driver::{CudaContext, LaunchConfig, PushKernelArg};
use cudarc::driver::sys::CUevent_flags;
use cudarc::nvrtc::Ptx;

const PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/decode.ptx"));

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
