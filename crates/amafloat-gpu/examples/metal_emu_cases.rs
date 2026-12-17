//! Test cases for tools/metal-emu: layouts, inputs and reference outputs as
//! length-prefixed blobs. `metal_emu_cases OUT_FILE [MODEL_DIR]`
use std::io::Write;

use amafloat_core::hgemv::{self, WeightDtype};
use amafloat_gpu::{OutMode, reference as rf};
use anyhow::Result;

struct Out(Vec<u8>);

impl Out {
    fn u32(&mut self, v: u32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn arr<T: bytemuck::Pod>(&mut self, a: &[T]) {
        let b: &[u8] = bytemuck::cast_slice(a);
        self.0.extend_from_slice(&(b.len() as u64).to_le_bytes());
        self.0.extend_from_slice(b);
    }
}

fn rng(seed: &mut u64) -> f64 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    (*seed >> 11) as f64 / (1u64 << 53) as f64
}

fn gauss(seed: &mut u64) -> f64 {
    let (u1, u2) = (rng(seed).max(1e-300), rng(seed));
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let mut o = Out(Vec::new());
    let mut seed = 7u64;
    // BF16: real rows (lm_head) if a model is given, synthetic otherwise; plus a
    // k > 6144 case (x staged as bf16).
    let real: Option<Vec<u16>> = args
        .get(2)
        .map(|m| -> Result<Vec<u16>> {
            let files = amafloat_core::safetensors::find_files(std::path::Path::new(m))?;
            let st = amafloat_core::safetensors::SafeTensorsFile::open(&files[0])?;
            let t = st.tensors.iter().find(|t| t.name.ends_with("embed_tokens.weight")).ok_or_else(|| anyhow::anyhow!("no embeddings"))?;
            Ok(st.data(t)[..256 * 1024 * 2].as_chunks::<2>().0.iter().map(|b| u16::from_le_bytes([b[0], b[1]])).collect())
        })
        .transpose()?;
    let mut bf16_cases: Vec<(Vec<u16>, usize, usize, usize)> = Vec::new();
    let synth = |seed: &mut u64, n: usize, k: usize, sd: f64| -> Vec<u16> { (0..n * k).map(|_| rf::f2bf((gauss(seed) * sd) as f32)).collect() };
    bf16_cases.push((real.unwrap_or_else(|| synth(&mut seed, 256, 1024, 0.02)), 256, 1024, 24));
    bf16_cases.push((synth(&mut seed, 64, 6400, 0.05), 64, 6400, 8));
    o.u32(bf16_cases.len() as u32);
    for (w, n, k, slices) in bf16_cases {
        let h = hgemv::encode(&w, n, k, 4, slices, 8)?;
        let x: Vec<u16> = (0..k).map(|i| rf::f2bf(((i * 7919) % 2001) as f32 / 1000.0 - 1.0)).collect();
        let bias: Vec<u16> = (0..n).map(|i| rf::f2bf((i % 17) as f32 * 0.125 - 1.0)).collect();
        let ids: Vec<u32> = [0, 1, 5, n / 3, n / 2 + 1, n - 4, n - 1].iter().map(|&i| i as u32).collect();
        for v in [n, k, slices] {
            o.u32(v as u32);
        }
        o.arr(&h.stream);
        o.arr(&h.slice_off);
        o.arr(&h.lo);
        o.arr(&h.lut);
        o.arr(&w);
        o.arr(&x);
        o.arr(&bias);
        o.arr(&ids);
        o.arr(&rf::gemv_bf16(&w, n, k, &x, None, false));
        o.arr(&rf::gemv_bf16(&w, n, k, &x, Some(&bias), false));
        o.arr(&rf::gather_bf16(&w, k, &ids, None, false));
        o.arr(&rf::gather_bf16(&w, k, &ids, Some(0.37), false));
    }
    // 8-bit: lb chosen automatically (10 for Gaussian INT8) and forced 8 and 12.
    let u8_cases = [(256usize, 512usize, 16usize, 0u32), (128, 768, 8, 8), (128, 512, 8, 12)];
    o.u32(u8_cases.len() as u32);
    for (n, k, slices, lb) in u8_cases {
        let w: Vec<u8> = (0..n * k).map(|_| (gauss(&mut seed) * 14.0).clamp(-127.0, 127.0).round() as i8 as u8).collect();
        let h = hgemv::encode_u8(&w, WeightDtype::I8, n, k, 4, slices, lb)?;
        let lut = h.value_lut();
        let scales: Vec<f32> = (0..n).map(|i| 0.01 + i as f32 * 1e-5).collect();
        let x: Vec<u16> = (0..k).map(|i| rf::f2bf(((i * 7919) % 2001) as f32 / 1000.0 - 1.0)).collect();
        let y0: Vec<u16> = (0..n).map(|i| rf::f2bf(i as f32 * 0.01)).collect();
        for v in [n, k, slices, h.lb as usize] {
            o.u32(v as u32);
        }
        o.arr(&h.stream);
        o.arr(&h.slice_off);
        o.arr(&h.lut);
        o.arr(&w);
        o.arr(&lut);
        o.arr(&scales);
        o.arr(&x);
        o.arr(&y0);
        for mode in [OutMode::Bf16, OutMode::ResidualBf16, OutMode::F32] {
            o.arr(&rf::gemv_u8(&w, n, k, &lut, Some(&scales), &x, mode, Some(&y0), false));
        }
    }
    std::fs::File::create(&args[1])?.write_all(&o.0)?;
    Ok(())
}
