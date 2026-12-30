//! Bit-exact checks of every Vulkan kernel against `reference` on synthetic
//! matrices, on each Vulkan device (skipped when there is none).
#![cfg(feature = "vulkan")]

use amafloat_core::hgemv::{self, WeightDtype};
use amafloat_gpu::{OutMode, reference as rf, vulkan::Vulkan};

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

fn xvec(k: usize) -> Vec<u16> {
    (0..k).map(|i| rf::f2bf(((i * 7919) % 2001) as f32 / 1000.0 - 1.0)).collect()
}

/// Buffers set by one `write_new`: around and past the 64 MiB staging buffer, sizes that are no
/// multiple of 16 (zeros to the end), after the memory held something else.
fn check_uploads(v: &Vulkan) {
    let bytes = |n: usize, s: usize| (0..n).map(|i| (i * 31 + i / 251 + s) as u8 | 1).collect::<Vec<u8>>();
    let data = [bytes(5, 1), bytes(0, 2), bytes((64 << 20) - 40, 3), bytes((70 << 20) + 7, 4), bytes(48, 5)];
    for round in 0..2 {
        let bufs: Vec<_> = data.iter().map(|d| v.alloc_uninit(d.len()).unwrap()).collect();
        v.write_new(&bufs.iter().zip(&data).map(|(b, d)| (b, d.as_slice())).collect::<Vec<_>>()).unwrap();
        for (i, (b, d)) in bufs.iter().zip(&data).enumerate() {
            let got = v.read::<u8>(b, b.size as usize).unwrap();
            assert!(got[..d.len()] == d[..] && got[d.len()..].iter().all(|&x| x == 0), "round {round}, buffer {i} on {}", v.name);
        }
        v.free_stage();
    }
    assert_eq!(v.read::<u16>(&v.upload(&[7u16, 8, 9]).unwrap(), 8).unwrap(), [7, 8, 9, 0, 0, 0, 0, 0]);
    let small = v.alloc_uninit(16).unwrap();
    assert!(v.write_new(&[(&small, &[0; 17])]).is_err());
}

fn check_device(v: &Vulkan) {
    check_uploads(v);
    let ftz = !v.denorm_preserve;
    let mut seed = 11u64;
    // f32 x staging and bf16 staging (k > 6144); slices not a multiple of the grid.
    for (n, k, slices) in [(512usize, 1024usize, 37usize), (64, 6400, 8)] {
        let w: Vec<u16> = (0..n * k).map(|_| rf::f2bf((gauss(&mut seed) * 0.03) as f32)).collect();
        let h = hgemv::encode(&w, n, k, 4, slices, 8).unwrap();
        let g = v.upload_hgemv(&h).unwrap();
        let xh = xvec(k);
        let bias_h: Vec<u16> = (0..n).map(|i| rf::f2bf(i as f32 * 0.01 - 1.0)).collect();
        let (x, bias, wd) = (v.upload(&xh).unwrap(), v.upload(&bias_h).unwrap(), v.upload(&w).unwrap());
        let (y, yb, yp, dq) = (v.alloc(n * 2).unwrap(), v.alloc(n * 2).unwrap(), v.alloc(n * 2).unwrap(), v.alloc(n * k * 2).unwrap());
        let ids_h = vec![0u32, 3, n as u32 / 2, n as u32 - 1];
        let ids = v.upload(&ids_h).unwrap();
        let (go, gs) = (v.alloc(ids_h.len() * k * 2).unwrap(), v.alloc(ids_h.len() * k * 2).unwrap());
        v.run(
            &[
                v.hgemv(&g, &x, None, &y).unwrap(),
                v.hgemv(&g, &x, Some(&bias), &yb).unwrap(),
                v.pgemv(&wd, n, k, slices, &x, &yp).unwrap(),
                v.dequant(&g, &dq),
                v.gather(&g, &ids, ids_h.len(), &go, None),
                v.gather(&g, &ids, ids_h.len(), &gs, Some(0.37)),
            ],
            1,
        )
        .unwrap();
        let want = rf::gemv_bf16(&w, n, k, &xh, None, ftz);
        assert_eq!(v.read::<u16>(&y, n).unwrap(), want, "hgemv {n}x{k} on {}", v.name);
        assert_eq!(v.read::<u16>(&yp, n).unwrap(), want, "pgemv {n}x{k} on {}", v.name);
        assert_eq!(v.read::<u16>(&yb, n).unwrap(), rf::gemv_bf16(&w, n, k, &xh, Some(&bias_h), ftz), "hgemv+bias");
        assert_eq!(v.read::<u16>(&dq, n * k).unwrap(), w, "dequant");
        assert_eq!(v.read::<u16>(&go, ids_h.len() * k).unwrap(), rf::gather_bf16(&w, k, &ids_h, None, ftz), "gather");
        assert_eq!(v.read::<u16>(&gs, ids_h.len() * k).unwrap(), rf::gather_bf16(&w, k, &ids_h, Some(0.37), ftz), "gather scaled");
    }
    // 8-bit, lb 12 (auto) and 8, every output mode.
    for (n, k, slices, lb) in [(256usize, 512usize, 16usize, 0u32), (128, 768, 9, 8), (128, 512, 8, 10), (128, 512, 8, 12)] {
        let w: Vec<u8> = (0..n * k).map(|_| (gauss(&mut seed) * 14.0).clamp(-127.0, 127.0).round() as i8 as u8).collect();
        let h = hgemv::encode_u8(&w, WeightDtype::I8, n, k, 4, slices, lb).unwrap();
        let lut = h.value_lut();
        let g = v.upload_hgemv8(&h).unwrap();
        let scales: Vec<f32> = (0..n).map(|i| 0.01 + i as f32 * 1e-5).collect();
        let xh = xvec(k);
        let y0: Vec<u16> = (0..n).map(|i| rf::f2bf(i as f32 * 0.01)).collect();
        let (x, sc, wd, vl) = (v.upload(&xh).unwrap(), v.upload(&scales).unwrap(), v.upload(&w).unwrap(), v.upload(&lut).unwrap());
        for mode in [OutMode::Bf16, OutMode::ResidualBf16, OutMode::F32] {
            let (yh, yp) =
                if mode == OutMode::F32 { (v.alloc(n * 4).unwrap(), v.alloc(n * 4).unwrap()) } else { (v.upload(&y0).unwrap(), v.upload(&y0).unwrap()) };
            v.run(&[v.hgemv8(&g, Some(&sc), &x, &yh, mode).unwrap(), v.pgemv8(&wd, &vl, Some(&sc), n, k, slices, &x, &yp, mode).unwrap()], 1).unwrap();
            let want = rf::gemv_u8(&w, n, k, &lut, Some(&scales), &xh, mode, Some(&y0), ftz);
            let get = |b| -> Vec<u32> {
                if mode == OutMode::F32 { v.read(b, n).unwrap() } else { v.read::<u16>(b, n).unwrap().into_iter().map(u32::from).collect() }
            };
            assert_eq!(get(&yh), want, "hgemv8 lb {} {mode:?}", h.lb);
            assert_eq!(get(&yp), want, "pgemv8 {mode:?}");
        }
    }
}

#[test]
fn kernels_bit_exact_on_every_device() {
    let require = std::env::var("AMAF_REQUIRE_VULKAN").is_ok_and(|v| v != "0");
    let devs = match amafloat_gpu::vulkan::devices() {
        Ok(d) => d,
        Err(e) => {
            if require {
                panic!("AMAF_REQUIRE_VULKAN is set, but loading Vulkan failed: {e:#}");
            }
            eprintln!("no Vulkan loader: skipped");
            return;
        }
    };
    let mut ran = 0usize;
    for (i, name) in devs.iter().enumerate() {
        match Vulkan::new(Some(i)) {
            Ok(v) => {
                check_device(&v);
                eprintln!("{name}: ok");
                ran += 1;
            }
            Err(e) => eprintln!("{name}: skipped ({e:#})"),
        }
    }
    if require && ran == 0 {
        panic!("AMAF_REQUIRE_VULKAN is set, but no usable Vulkan device ran (devices: {devs:?})");
    }
}
