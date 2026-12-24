//! The CPU reference of SenseNova-Loop (src/qwen35.rs) against the model's own Python code:
//! tests/fixtures/sensenova_loop, made by scripts/sensenova_loop/make_fixture.py.

use std::path::Path;

use amafloat_engine::qwen35::{Config, Model};
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;

#[test]
fn matches_the_reference_code() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/sensenova_loop");
    let dev = Device::Cpu;
    let (cfg, tied) = Config::from_file(&dir.join("config.json")).unwrap();
    assert_eq!(cfg.plan, [0, 1, 2, 3, 1, 2, 3, 4]);
    // FP32 throughout, as the fixture: no rounding hides a wrong term.
    // SAFETY: the file is not modified while mapped.
    let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[dir.join("model.safetensors")], DType::F32, &dev).unwrap() };
    let model = Model::new(cfg, tied, vb).unwrap();
    let want = candle_core::safetensors::load(dir.join("expected.safetensors"), &dev).unwrap();
    let ids: Vec<u32> = want["ids"].to_vec1::<i64>().unwrap().iter().map(|&i| i as u32).collect();
    let logits = want["logits"].to_vec2::<f32>().unwrap();
    let mut worst = 0.0f32;
    // The prompt at once, then token by token on the caches; and all of it token by token.
    for prompt in [9, 1] {
        let mut cache = model.new_cache();
        let mut got = Vec::new();
        let mut at = 0;
        while at < ids.len() {
            let n = if at == 0 { prompt } else { 1 };
            let x = Tensor::new(&ids[at..at + n], &dev).unwrap().unsqueeze(0).unwrap();
            got.extend(model.forward(&x, &mut cache, true).unwrap().squeeze(0).unwrap().to_vec2::<f32>().unwrap());
            at += n;
        }
        assert_eq!(got.len(), logits.len());
        for (g, w) in got.iter().flatten().zip(logits.iter().flatten()) {
            worst = worst.max((g - w).abs());
        }
    }
    let scale = logits.iter().flatten().fold(0.0f32, |m, x| m.max(x.abs()));
    assert!(worst < 1e-4 * scale, "max |logit diff| {worst}, logits up to {scale}");
}
