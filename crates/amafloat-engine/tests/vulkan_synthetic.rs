//! The Vulkan / Metal engines on 2-layer synthetic models (random weights, byte tokenizer)
//! against the CPU references: teacher-forced logits close, greedy argmax equal up to
//! near-ties, BF16 and `--hz` bit-identical. Skipped (passes) without a device the engine
//! can use. `AMAF_TEST_BACKEND=metal` selects Metal (on Linux: the `metal-emu` CPU emulator).
#![cfg(feature = "gpu")]

mod common;
use common::*;

use std::path::Path;

use amafloat_engine::runtime::{self, Backend, Engine, EngineArgs, Runner};
use amafloat_engine::sampling::{Sampler, SamplingParams};
use serde_json::json;

/// Qwen3-like: 2 layers, H 256, 4 heads x 64 (2 KV heads), FFN 512.
fn qwen3() -> tempfile::TempDir {
    qwen3_like(1, "qwen3", &json!({}), false)
}

/// Qwen3-like with zero channels in the KV rows (KVZ: every K row has four zero values
/// (raw in the overflow pool), every V row two (escapes)).
fn qwen3_zero_kv() -> tempfile::TempDir {
    qwen3_like(5, "qwen3", &json!({}), true)
}

/// Nanbeige 4.3: the Qwen3-like stack looped 3 times per token.
fn nanbeige() -> tempfile::TempDir {
    qwen3_like(3, "nanbeige", &json!({"num_loops": 3}), false)
}

/// Phi-4-mini-like: fused qkv_proj / gate_up_proj, partial rotary in the Phi-3 layout (48 of
/// 64 dims), longrope with the short factors (context 256 <= 4096), tied embeddings.
fn phi4_mini() -> tempfile::TempDir {
    phi3_like(7, 256, 4, 2, 0.75, true, 4096)
}

/// Phi-3.5-mini-like: H 768, head_dim 96 (a key on 16 lanes), full rotary, longrope with the
/// long factors (context 256 > 128), untied lm_head.
fn phi35_mini() -> tempfile::TempDir {
    phi3_like(8, 768, 8, 4, 1.0, false, 128)
}

/// head_dim = hidden / heads (Phi-3 configs carry no head_dim).
fn phi3_like(seed: u64, h: usize, nh: usize, nkv: usize, partial: f64, tied: bool, orig: usize) -> tempfile::TempDir {
    let (f, hd) = (512, h / nh);
    let mut r = Rng(seed);
    let mut st = St::default();
    st.bf(&mut r, "model.embed_tokens.weight", &[VOCAB, h], 1.0, 0.0);
    st.bf(&mut r, "model.norm.weight", &[h], 0.1, 1.0);
    if !tied {
        st.bf(&mut r, "lm_head.weight", &[VOCAB, h], 1.0, 0.0);
    }
    for l in 0..2 {
        let p = format!("model.layers.{l}");
        st.bf(&mut r, &format!("{p}.input_layernorm.weight"), &[h], 0.1, 1.0);
        st.bf(&mut r, &format!("{p}.post_attention_layernorm.weight"), &[h], 0.1, 1.0);
        st.bf(&mut r, &format!("{p}.self_attn.qkv_proj.weight"), &[(nh + 2 * nkv) * hd, h], 1.0, 0.0);
        st.bf(&mut r, &format!("{p}.self_attn.o_proj.weight"), &[h, nh * hd], 1.0, 0.0);
        st.bf(&mut r, &format!("{p}.mlp.gate_up_proj.weight"), &[2 * f, h], 1.0, 0.0);
        st.bf(&mut r, &format!("{p}.mlp.down_proj.weight"), &[h, f], 1.0, 0.0);
    }
    let pairs = (hd as f64 * partial) as usize / 2;
    let short: Vec<f64> = (0..pairs).map(|i| 1.0 + i as f64 * 0.05).collect();
    let long: Vec<f64> = (0..pairs).map(|i| 1.0 + i as f64 * 1.5).collect();
    let cfg = json!({
        "model_type": "phi3", "hidden_size": h, "intermediate_size": f, "num_hidden_layers": 2,
        "num_attention_heads": nh, "num_key_value_heads": nkv, "rms_norm_eps": 1e-5,
        "vocab_size": VOCAB, "rope_theta": 10000.0, "tie_word_embeddings": tied, "hidden_act": "silu",
        "max_position_embeddings": 32 * orig, "original_max_position_embeddings": orig,
        "partial_rotary_factor": partial, "sliding_window": 262144, "attention_bias": false,
        "rope_scaling": {"type": "longrope", "short_factor": short, "long_factor": long},
    });
    model_dir(cfg, &st)
}

/// Muse Glimmer: 3 sliding (window 8, RoPE) and 1 global NoPE layer, per-channel attention
/// gates, weightless q / k norms (q scaled), sandwich (1 + w) norms with their own eps, a
/// normed embedding, the logit multiplier and softcap; H 256, untied head.
/// Qwen4 MoE: a Gated DeltaNet layer with n-gram PLE, then a QSA layer (budget 2 groups of
/// 4, so the selection runs after 12 tokens); 2 streams, 8 experts top 2.
fn qwen4() -> tempfile::TempDir {
    qwen4_like(false)
}

fn args(model: &Path, engine: Engine, hz: bool) -> EngineArgs {
    EngineArgs {
        model: model.to_path_buf(),
        weights: Vec::new(),
        engine,
        backend: Some(backend()),
        device: None,
        gpus: vec![],
        gpu_layers: vec![],
        variants: vec![],
        no_mega: false,
        hz,
        kvz: false,
        ctx: Some(256),
        cpu: true,
        expert_vram: None,
        expert_cache: false,
        reserve: 0,
        kv_host: false,
        bit_split: Default::default(),
        mtp: false,
        dflash: None,
        assistant: None,
        overlay: None,
        offload: Default::default(),
    }
}

/// Logits after the prompt and after each of `toks` fed one by one.
fn forced(r: &mut Runner, prompt: &[u32], toks: &[u32]) -> Vec<Vec<f32>> {
    r.reset().unwrap();
    r.feed(prompt).unwrap();
    let mut out = vec![r.logits().unwrap()];
    for &t in &toks[..toks.len() - 1] {
        r.feed(&[t]).unwrap();
        out.push(r.logits().unwrap());
    }
    out
}

fn argmax(v: &[f32]) -> usize {
    (0..v.len()).fold(0, |b, i| if v[i] > v[b] { i } else { b })
}

/// Vulkan, or Metal with `AMAF_TEST_BACKEND=metal` (the default of a Metal-only build).
fn backend() -> Backend {
    match std::env::var("AMAF_TEST_BACKEND").as_deref() {
        Ok("metal") => Backend::Metal,
        Ok("vulkan") => Backend::Vulkan,
        _ if cfg!(feature = "vulkan") => Backend::Vulkan,
        _ => Backend::Metal,
    }
}

fn require_vulkan() -> bool {
    std::env::var("AMAF_REQUIRE_VULKAN").is_ok_and(|v| v != "0")
}

/// Whether the device the engine would pick (or AMAF_VK_DEVICE) has what it needs.
fn have_vulkan() -> bool {
    let api = if backend() == Backend::Metal { amafloat_gpu::device::Api::Metal } else { amafloat_gpu::device::Api::Vulkan };
    match amafloat_gpu::device::Gpu::new(api, None) {
        Ok(vk) if vk.ops => true,
        Ok(vk) => {
            if require_vulkan() {
                panic!("AMAF_REQUIRE_VULKAN is set, but {} lacks Vulkan 1.2 features for the engine", vk.name);
            }
            eprintln!("{}: no Vulkan 1.2 features for the engine: skipped", vk.name);
            false
        }
        Err(e) => {
            if require_vulkan() {
                panic!("AMAF_REQUIRE_VULKAN is set, but no usable Vulkan device was found: {e:#}");
            }
            eprintln!("no usable Vulkan device ({e:#}): skipped");
            false
        }
    }
}

const PROMPT: &[u8] = b"The lighthouse keeper";

/// Greedy tokens and their logits of `r` from PROMPT.
fn greedy(r: &mut Runner, steps: usize) -> (Vec<u32>, Vec<Vec<f32>>) {
    let prompt: Vec<u32> = PROMPT.iter().map(|&b| b as u32).collect();
    r.reset().unwrap();
    let mut toks = vec![r.feed(&prompt).unwrap()];
    let mut l = vec![r.logits().unwrap()];
    while toks.len() < steps {
        let t = r.next(*toks.last().unwrap()).unwrap();
        l.push(r.logits().unwrap());
        toks.push(t);
    }
    (toks, l)
}

fn check(dir: &Path, steps: usize, max_diff: f32) {
    if !have_vulkan() {
        return;
    }
    let prompt: Vec<u32> = PROMPT.iter().map(|&b| b as u32).collect();
    // Reference greedy tokens (CPU).
    let mut cr = runtime::load(&args(dir, Engine::Candle, false)).unwrap().runner;
    let (toks, cl) = greedy(&mut cr, steps);
    compare(dir, &prompt, &toks, &cl, max_diff);
}

/// Vulkan BF16 and --hz teacher-forced on `toks` against the logits `cl`.
fn compare(dir: &Path, prompt: &[u32], toks: &[u32], cl: &[Vec<f32>], max_diff: f32) {
    compare_on(backend(), dir, prompt, toks, cl, max_diff)
}

fn compare_on(be: Backend, dir: &Path, prompt: &[u32], toks: &[u32], cl: &[Vec<f32>], max_diff: f32) {
    let steps = toks.len();
    let mut vr = runtime::load(&EngineArgs { backend: Some(be), ..args(dir, Engine::Fast, false) }).unwrap().runner;
    let vl = forced(&mut vr, prompt, toks);
    // --hz with every routed expert in host-visible memory (Qwen4): the same logits.
    let mut hr = runtime::load(&EngineArgs { expert_vram: Some(0), backend: Some(be), ..args(dir, Engine::Fast, true) }).unwrap().runner;
    let hl = forced(&mut hr, prompt, toks);
    assert!(vl == hl, "BF16 and --hz logits differ");
    let mut worst = 0.0f32;
    for (i, (v, c)) in vl.iter().zip(cl).enumerate() {
        let d = v.iter().zip(c).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        worst = worst.max(d);
        let a = argmax(v);
        assert!(a as u32 == toks[i] || c[toks[i] as usize] - c[a] <= d, "step {i}: argmax {a} vs {} (diff {d})", toks[i]);
    }
    eprintln!("{steps} steps: max |logit diff| {worst}");
    assert!(worst <= max_diff, "max |logit diff| {worst}");
}

#[test]
fn qwen3_2_layers() {
    let d = qwen3();
    check(d.path(), 40, 0.5);
}

#[test]
fn qwen4_moe_2_layers() {
    let d = qwen4();
    check(d.path(), 40, 0.5);
}

#[test]
fn nanbeige_looped_2_layers() {
    let d = nanbeige();
    check(d.path(), 40, 0.5);
}

#[test]
fn sensenova_loop_5_layers() {
    // 512 embedding rows are too few for the split-K of CUDA's --hz.
    // SAFETY: only the CUDA engine reads it; no other thread writes the environment.
    unsafe { std::env::set_var("AMAF_HZ_SPLIT", "0") };
    let d = sensenova_loop_like();
    let prompt: Vec<u32> = PROMPT.iter().map(|&b| b as u32).collect();
    let (toks, cpu) = greedy(&mut runtime::load(&args(d.path(), Engine::Candle, false)).unwrap().runner, 40);
    // The error of BF16 arithmetic, against FP32 logits: the GPU's must be like the CPU's.
    let exact = sensenova_fp32(d.path(), &prompt, &toks);
    let rms = |l: &[Vec<f32>]| {
        let e: Vec<f32> = l.iter().flatten().zip(exact.iter().flatten()).map(|(a, b)| (a - b) * (a - b)).collect();
        (e.iter().sum::<f32>() / e.len() as f32).sqrt()
    };
    let want = rms(&cpu);
    let backends = [have_vulkan().then(backend), cfg!(feature = "cuda").then_some(Backend::Cuda)];
    for be in backends.into_iter().flatten() {
        compare_on(be, d.path(), &prompt, &toks, &cpu, 0.6);
        // (On CUDA the KVZ attention sums DeltaNet models' keys with other last bits.)
        for kvz in [false, true] {
            let mut r = runtime::load(&EngineArgs { backend: Some(be), kvz, ..args(d.path(), Engine::Fast, false) }).unwrap().runner;
            let got = rms(&forced(&mut r, &prompt, &toks));
            eprintln!("{be:?}, kvz {kvz}: RMS error {got}, CPU {want}");
            assert!(got < 1.3 * want, "{be:?}, kvz {kvz}: RMS error {got}, CPU {want}");
        }
    }
}

/// FP32 logits of the CPU reference after `prompt` and after each of `toks` but the last.
fn sensenova_fp32(dir: &Path, prompt: &[u32], toks: &[u32]) -> Vec<Vec<f32>> {
    use amafloat_engine::qwen35::{Config, Model};
    use candle_core::{DType, Device, Tensor};
    let (cfg, tied) = Config::from_file(&dir.join("config.json")).unwrap();
    // SAFETY: the file is not modified while mapped.
    let vb = unsafe { candle_nn::VarBuilder::from_mmaped_safetensors(&[dir.join("model.safetensors")], DType::F32, &Device::Cpu).unwrap() };
    let model = Model::new(cfg, tied, vb).unwrap();
    let ids: Vec<u32> = prompt.iter().chain(&toks[..toks.len() - 1]).copied().collect();
    let x = Tensor::new(ids, &Device::Cpu).unwrap().unsqueeze(0).unwrap();
    let l = model.forward(&x, &mut model.new_cache(), true).unwrap().squeeze(0).unwrap().to_vec2::<f32>().unwrap();
    l[prompt.len() - 1..].to_vec()
}

#[test]
fn phi4_mini_2_layers() {
    let d = phi4_mini();
    check(d.path(), 40, 0.5);
    check_cuda(d.path(), 40, 0.5);
}

#[test]
fn phi35_mini_2_layers() {
    let d = phi35_mini();
    check(d.path(), 40, 0.5);
    check_cuda(d.path(), 40, 0.5);
}

/// The CUDA megakernel (BF16 and --hz) against the CPU reference, where it is built.
fn check_cuda(dir: &Path, steps: usize, max_diff: f32) {
    #[cfg(feature = "cuda")]
    {
        // 512 embedding rows are too few for the split-K of --hz.
        // SAFETY: only the CUDA engine reads it; no other thread writes the environment.
        unsafe { std::env::set_var("AMAF_HZ_SPLIT", "0") };
        let prompt: Vec<u32> = PROMPT.iter().map(|&b| b as u32).collect();
        let mut cr = runtime::load(&args(dir, Engine::Candle, false)).unwrap().runner;
        let (toks, cl) = greedy(&mut cr, steps);
        drop(cr);
        compare_on(Backend::Cuda, dir, &prompt, &toks, &cl, max_diff);
        // KVZ caches: the logits of the plain caches.
        let cu = |kvz: bool| EngineArgs { backend: Some(Backend::Cuda), kvz, ..args(dir, Engine::Fast, false) };
        let pl = forced(&mut runtime::load(&cu(false)).unwrap().runner, &prompt, &toks);
        let zl = forced(&mut runtime::load(&cu(true)).unwrap().runner, &prompt, &toks);
        assert!(pl == zl, "CUDA KVZ logits differ from the plain cache");
    }
    let _ = (dir, steps, max_diff);
}

/// LFM3 has no CPU reference: the CUDA megakernel is the reference where it is built.
#[test]
fn lfm3_3_layers() {
    if !have_vulkan() {
        return;
    }
    let d = lfm3_like();
    #[cfg(feature = "cuda")]
    {
        let mut cr = runtime::load(&EngineArgs { backend: Some(Backend::Cuda), ..args(d.path(), Engine::Fast, false) }).unwrap().runner;
        let (toks, cl) = greedy(&mut cr, 40);
        drop(cr);
        let prompt: Vec<u32> = PROMPT.iter().map(|&b| b as u32).collect();
        compare(d.path(), &prompt, &toks, &cl, 0.05);
    }
    // Without CUDA: BF16 and --hz agree, and the logits are finite and not constant.
    let mut vr = runtime::load(&args(d.path(), Engine::Fast, false)).unwrap().runner;
    let (toks, vl) = greedy(&mut vr, 24);
    let mut hr = runtime::load(&args(d.path(), Engine::Fast, true)).unwrap().runner;
    let (ht, hl) = greedy(&mut hr, 24);
    assert!(toks == ht && vl == hl, "BF16 and --hz differ");
    assert!(vl.iter().flatten().all(|x| x.is_finite()) && vl[0].iter().any(|&x| x != vl[0][0]));
}

/// Muse Glimmer has no CPU reference: the CUDA megakernel is the reference where it is built.
#[test]
fn muse_glimmer_4_layers() {
    if !have_vulkan() {
        return;
    }
    let d = muse_like();
    muse_matches(d.path(), true, 24);
}

/// An MLP wider than shared memory holds (#51: Muse Glimmer 30B on Metal): its input is staged
/// in device memory, in the decode, the batched prefill and the verify.
#[test]
fn muse_glimmer_wide_mlp() {
    if !have_vulkan() {
        return;
    }
    let api = if backend() == Backend::Metal { amafloat_gpu::device::Api::Metal } else { amafloat_gpu::device::Api::Vulkan };
    let shared = amafloat_gpu::device::Gpu::new(api, None).unwrap().max_shared();
    // The input alone (2 bytes a value) fills the shared memory.
    let d = muse_with_mlp((shared / 2).next_multiple_of(256));
    muse_matches(d.path(), false, 4);
    // (Slow in the Metal emulator.)
    if backend() == Backend::Vulkan {
        verify_same(d.path());
    }
}

/// BF16, --hz and KVZ of the Muse-like model in `d` agree; `cuda`: with the megakernel too.
fn muse_matches(d: &Path, #[cfg_attr(not(feature = "cuda"), allow(unused_variables))] cuda: bool, steps: usize) {
    #[cfg(feature = "cuda")]
    if cuda {
        let prompt: Vec<u32> = PROMPT.iter().map(|&b| b as u32).collect();
        let mut cr = runtime::load(&EngineArgs { backend: Some(Backend::Cuda), ..args(d, Engine::Fast, false) }).unwrap().runner;
        let (toks, cl) = greedy(&mut cr, 40);
        drop(cr);
        compare(d, &prompt, &toks, &cl, 0.1);
    }
    // Without CUDA: BF16, --hz and KVZ agree, and the logits are finite, softcapped and not constant.
    let mut vr = runtime::load(&args(d, Engine::Fast, false)).unwrap().runner;
    let (toks, vl) = greedy(&mut vr, steps);
    let mut hr = runtime::load(&args(d, Engine::Fast, true)).unwrap().runner;
    let (ht, hl) = greedy(&mut hr, steps);
    assert!(toks == ht && vl == hl, "BF16 and --hz differ");
    let (zt, zl) = greedy(&mut runtime::load(&args_kvz(d, true)).unwrap().runner, steps);
    assert!(zt == toks && zl == vl, "KVZ logits differ from the plain cache");
    assert!(vl.iter().flatten().all(|x| x.is_finite() && x.abs() <= 20.0) && vl[0].iter().any(|&x| x != vl[0][0]));
}

/// save / restore (and rewind where it works) give the logits of an uninterrupted run.
fn snapshot_roundtrip(dir: &Path) {
    if have_vulkan() {
        for kvz in [false, true] {
            snapshot_on(backend(), dir, kvz);
        }
    }
}

fn snapshot_on(be: Backend, dir: &Path, kvz: bool) {
    snapshot_with(&EngineArgs { backend: Some(be), kvz, ..args(dir, Engine::Fast, false) });
}

fn snapshot_with(a: &EngineArgs) {
    let kvz = a.kvz;
    let mut r = runtime::load(a).unwrap().runner;
    assert!(r.can_snapshot());
    let (toks, mut want) = greedy(&mut r, 12);
    let prompt: Vec<u32> = PROMPT.iter().map(|&b| b as u32).collect();
    // The uninterrupted run gets its tokens in the same chunks: a batched prefill's last bits
    // are not those of single steps.
    r.reset().unwrap();
    r.feed(&prompt).unwrap();
    r.feed(&toks[..4]).unwrap();
    for i in 4..11 {
        r.feed(&[toks[i]]).unwrap();
        want[i + 1] = r.logits().unwrap();
    }
    // Snapshot after the prompt and the first 4 tokens; then something else; then back.
    r.reset().unwrap();
    r.feed(&prompt).unwrap();
    r.feed(&toks[..4]).unwrap();
    let mut snap = r.save().unwrap();
    for z in [false, true] {
        if z {
            snap.compress();
        }
        r.reset().unwrap();
        r.feed(b"Something else entirely".map(|b| b as u32).as_slice()).unwrap();
        r.restore(&snap).unwrap();
        let mut got = Vec::new();
        for &t in &toks[4..11] {
            r.feed(&[t]).unwrap();
            got.push(r.logits().unwrap());
        }
        assert!(got == want[5..12], "logits after restore differ, compressed {z}, KVZ {kvz}");
    }
    if r.can_rewind() {
        r.rewind(prompt.len() + 4).unwrap();
        // One by one, as `want` was made.
        r.feed(&toks[4..5]).unwrap();
        r.feed(&toks[5..6]).unwrap();
        assert!(r.logits().unwrap() == want[6], "logits after rewind differ");
    }
}

#[test]
fn snapshots_qwen3() {
    snapshot_roundtrip(qwen3().path());
}

#[test]
fn snapshots_qwen35() {
    snapshot_roundtrip(qwen35_like().path());
}

#[test]
fn snapshots_lfm3() {
    snapshot_roundtrip(lfm3_like().path());
}

#[test]
fn snapshots_nanbeige() {
    snapshot_roundtrip(nanbeige().path());
}

#[test]
fn snapshots_sensenova_loop() {
    let d = sensenova_loop_like();
    snapshot_roundtrip(d.path());
    #[cfg(feature = "cuda")]
    for kvz in [false, true] {
        snapshot_on(Backend::Cuda, d.path(), kvz);
    }
}

/// Qwen4: indexer keys and the n-gram context too; KV caches in host memory.
#[test]
fn snapshots_qwen4() {
    let d = qwen4_like(true);
    snapshot_roundtrip(d.path());
    let check = |be: Backend, kvz: bool| snapshot_with(&EngineArgs { backend: Some(be), kvz, kv_host: true, ..args(d.path(), Engine::Fast, false) });
    for kvz in [false, true] {
        if have_vulkan() {
            check(backend(), kvz);
        }
        #[cfg(feature = "cuda")]
        if cudarc::driver::CudaContext::new(0).is_ok() {
            snapshot_on(Backend::Cuda, d.path(), kvz);
            check(Backend::Cuda, kvz);
        }
    }
}

/// KVZ rows in the overflow pool are saved too, and rewinds do not fill it with stale rows.
#[test]
fn snapshots_kvz_pool() {
    let d = qwen3_zero_kv();
    snapshot_roundtrip(d.path());
    if have_vulkan() {
        kvz_rewinds(backend(), d.path());
    }
    #[cfg(feature = "cuda")]
    if cudarc::driver::CudaContext::new(0).is_ok() {
        snapshot_on(Backend::Cuda, d.path(), true);
        kvz_rewinds(Backend::Cuda, d.path());
    }
}

fn kvz_rewinds(be: Backend, dir: &Path) {
    let mut r = runtime::load(&EngineArgs { backend: Some(be), kvz: true, ..args(dir, Engine::Fast, false) }).unwrap().runner;
    let prompt: Vec<u32> = PROMPT.iter().map(|&b| b as u32).collect();
    r.feed(&prompt).unwrap();
    let (mut want, mut most) = (None, 0);
    for _ in 0..12 {
        for t in 0..40 {
            r.feed(&[65 + t]).unwrap();
        }
        let l = r.logits().unwrap();
        assert!(*want.get_or_insert(l.clone()) == l, "logits after a rewind differ");
        r.rewind(prompt.len()).unwrap();
        let pool = match &r {
            #[cfg(feature = "cuda")]
            Runner::Fast(m) => m.kvz_overflow_bytes(),
            Runner::Vk(m) => m.kvz_overflow_bytes(),
            _ => unreachable!(),
        };
        most = most.max(pool.unwrap().unwrap());
    }
    // 12 x 40 tokens of raw K rows (at least 2 layers x 2 KV heads x 128 bytes each) without
    // the compaction; its threshold is 16 steps of the worst case (2 layers x 4 heads x K, V).
    eprintln!("KVZ pool after rewinds: at most {most} bytes");
    assert!(most > 0 && most < 12 * 40 * 2 * 2 * 128, "stale rows pile up: {most}");
}

fn prefill_batched() -> bool {
    std::env::var("AMAF_VK_PREFILL").map_or(true, |v| v != "0")
}

fn args_kvz(dir: &Path, kvz: bool) -> EngineArgs {
    EngineArgs { kvz, ..args(dir, Engine::Fast, false) }
}

/// KVZ caches are lossless: the same tokens and logits as the plain ones.
fn kvz_same(dir: &Path, expect_pool: bool) {
    if !have_vulkan() {
        return;
    }
    let mut pr = runtime::load(&args_kvz(dir, false)).unwrap().runner;
    let (pt, pl) = greedy(&mut pr, 64);
    let mut zr = runtime::load(&args_kvz(dir, true)).unwrap().runner;
    // Twice: the pool starts over after reset.
    for _ in 0..2 {
        let (zt, zl) = greedy(&mut zr, 64);
        assert!(zt == pt && zl == pl, "KVZ logits differ from the plain cache");
    }
    let Runner::Vk(m) = &zr else { unreachable!() };
    let pool = m.kvz_overflow_bytes().unwrap().unwrap();
    eprintln!("KVZ overflow pool {pool} bytes");
    // 2 layers x 2 KV heads of 64-value K rows raw (8 uvec4): written once per KV head by the
    // batched prefill (all prompt tokens but the last), by every q head (GQA 2) on the decode
    // path (the last prompt token and 63 more).
    assert_eq!(pool > 0, expect_pool);
    if expect_pool {
        let rows = if prefill_batched() { PROMPT.len() - 1 + 64 * 2 } else { (PROMPT.len() + 63) * 2 };
        assert_eq!(pool, rows * 2 * 2 * 8 * 16, "K rows raw");
    }
}

#[test]
fn kvz_qwen3_escapes_and_pool() {
    kvz_same(qwen3_zero_kv().path(), true);
}

#[test]
fn kvz_lfm3_nanbeige() {
    kvz_same(lfm3_like().path(), false);
    kvz_same(nanbeige().path(), false);
}

#[test]
fn kvz_sensenova_loop() {
    kvz_same(sensenova_loop_like().path(), false);
}

/// Phi-3 RoPE and head_dim 96 with KVZ caches.
#[test]
fn kvz_phi3() {
    kvz_same(phi4_mini().path(), false);
    kvz_same(phi35_mini().path(), false);
}

/// Qwen4: KVZ caches, KV caches in host memory and the expert cache (2 of 16 experts in
/// device slots) give the logits of the plain run.
#[test]
fn qwen4_kvz_kv_host_expert_cache() {
    if !have_vulkan() {
        return;
    }
    let d = qwen4_like(true);
    let base = args(d.path(), Engine::Fast, false);
    let (bt, bl) = greedy(&mut runtime::load(&base).unwrap().runner, 48);
    let variants = [
        ("kvz", EngineArgs { kvz: true, ..base.clone() }),
        ("kv_host", EngineArgs { kv_host: true, ..base.clone() }),
        ("kvz + kv_host", EngineArgs { kvz: true, kv_host: true, ..base.clone() }),
        ("expert cache", EngineArgs { expert_cache: true, expert_vram: Some(1), ..base.clone() }),
        ("expert cache --hz", EngineArgs { expert_cache: true, expert_vram: Some(1), hz: true, ..base.clone() }),
    ];
    for (name, a) in variants {
        let mut r = runtime::load(&a).unwrap().runner;
        // Twice: state (KVZ pool, cache scores) carried over a reset.
        for _ in 0..2 {
            let (t, l) = greedy(&mut r, 48);
            assert!(t == bt && l == bl, "{name}: logits differ from the plain run");
        }
        let Runner::VkQ4(m) = &r else { unreachable!() };
        if a.kvz {
            let pool = m.kvz_overflow_bytes().unwrap().unwrap();
            eprintln!("{name}: KVZ overflow pool {pool} bytes");
            assert!(pool > 0);
        }
        if let Some((slots, swaps, hits, reads)) = m.cache_stats() {
            eprintln!("{name}: {slots} slots, {swaps} copies, {hits} of {reads} selections from device memory");
            // 2 slots in 1 MiB; with --hz the slot size follows the device's Huffman slice
            // count (its core count), so a smaller GPU fits one more.
            assert!((2..=3).contains(&slots) && swaps > 0 && hits > 0 && hits < reads);
        }
    }
}

/// Dynamic prefill allocation (starts at 16, grows on demand), bounded graph cache (<= 16),
/// and seamless fallback to sequential prefill when the VRAM budget cannot fit a slab.
#[test]
fn prefill_dynamic_cache_and_fallback() {
    if !have_vulkan() || !prefill_batched() {
        return;
    }
    for hz in [false, true] {
        let d = qwen3();
        let mut r = runtime::load(&args(d.path(), Engine::Fast, hz)).unwrap().runner;
        let Runner::Vk(m) = &mut r else { unreachable!() };
        assert_eq!(m.prefill_stats(), Some((0, 0)), "prefill buffers should be lazy at load");

        // 21-token prompt -> allocates 16-token slab (not 256).
        let p21: Vec<u32> = PROMPT.iter().map(|&b| b as u32).collect();
        m.feed(&p21).unwrap();
        assert_eq!(m.prefill_stats().unwrap().0, 16, "initial slab should fit 16 tokens");

        // 100-token prompt -> grows dynamically beyond 16 tokens and matches sequential fallback.
        let p100: Vec<u32> = (0..100).map(|i| 32 + (i % 64) as u32).collect();
        m.reset().unwrap();
        let tok_batched = m.feed(&p100).unwrap();
        let logits_batched = m.logits().unwrap();
        assert!(m.prefill_stats().unwrap().0 >= 32, "slab should grow dynamically (got {:?})", m.prefill_stats());

        // Bounded graph cache: 25 distinct prompt lengths -> cached graphs stay <= 16.
        for len in 2..=26 {
            m.reset().unwrap();
            let p: Vec<u32> = (0..len).map(|i| 32 + (i % 64) as u32).collect();
            m.feed(&p).unwrap();
            assert!(m.prefill_stats().unwrap().1 <= 16, "graph cache exceeded 16 entries");
        }

        // Tight budget (0 bytes) -> cleanly disables batched prefill and falls back to token-by-token.
        let mut fb = runtime::load(&args(d.path(), Engine::Fast, hz)).unwrap().runner;
        let Runner::Vk(fm) = &mut fb else { unreachable!() };
        fm.set_prefill_budget(0);
        let tok_seq = fm.feed(&p100).unwrap();
        let logits_seq = fm.logits().unwrap();
        assert_eq!(fm.prefill_stats(), None, "batched prefill should disable on 0 budget");
        let worst = logits_batched.iter().zip(&logits_seq).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(worst <= 0.1, "fallback max |logit diff| {worst} (hz={hz})");
        assert!(
            tok_batched == tok_seq || (logits_seq[tok_seq as usize] - logits_seq[tok_batched as usize]) <= worst,
            "fallback token differs: {tok_batched} vs {tok_seq} (diff {worst}, hz={hz})"
        );
    }

    // Qwen4 MoE: tight budget fallback matches batched prefill within FP32 GEMM/GEMV rounding.
    let qd = qwen4();
    let mut qr = runtime::load(&args(qd.path(), Engine::Fast, false)).unwrap().runner;
    let p40: Vec<u32> = (0..40).map(|i| 32 + (i % 64) as u32).collect();
    let qtok = qr.feed(&p40).unwrap();
    let qlog = qr.logits().unwrap();

    let mut qfb = runtime::load(&args(qd.path(), Engine::Fast, false)).unwrap().runner;
    let Runner::VkQ4(qm) = &mut qfb else { unreachable!() };
    qm.set_prefill_budget(0);
    let qtok_seq = qm.feed(&p40).unwrap();
    let qlog_seq = qm.logits().unwrap();
    assert_eq!(qm.prefill_stats(), None);
    let qworst = qlog.iter().zip(&qlog_seq).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(qworst <= 0.1, "qwen4 fallback max |logit diff| {qworst}");
    assert!(qtok == qtok_seq || (qlog_seq[qtok_seq as usize] - qlog_seq[qtok as usize]) <= qworst);
}

/// Speculative verify: the tokens of plain decoding, with wrong, partly right and right drafts.
fn verify_same(dir: &Path) {
    if have_vulkan() {
        verify_on(backend(), dir);
    }
}

fn verify_on(be: Backend, dir: &Path) {
    for hz in [false, true] {
        let mut r = runtime::load(&EngineArgs { backend: Some(be), ..args(dir, Engine::Fast, hz) }).unwrap().runner;
        let (want, _) = greedy(&mut r, 40);
        let prompt: Vec<u32> = PROMPT.iter().map(|&b| b as u32).collect();
        r.reset().unwrap();
        let first = r.feed(&prompt).unwrap();
        let t = r.spec_tokens();
        assert_eq!(t, 4);
        let (mut got, mut round) = (vec![first], 0);
        while got.len() < 36 {
            let n = got.len();
            // 0..=3 right guesses, then wrong ones.
            let drafts: Vec<u32> = (0..t - 1).map(|i| if i < round % t { want[n + i] } else { (want[n + i] + 1) % 500 }).collect();
            let out = r.verify(*got.last().unwrap(), &drafts).unwrap();
            assert_eq!(out.len(), (round % t + 1).min(t), "hz {hz} round {round}");
            got.extend(out);
            round += 1;
        }
        assert_eq!(got[..36], want[..36], "hz {hz}");
        // Plain steps go on after a verify.
        let n = got.len();
        let next = r.feed(&[got[n - 1]]).unwrap();
        assert_eq!(next, want[n], "hz {hz}: step after verify");
        sampled_on(&mut r, &format!("hz {hz}"));
    }
}

/// Sampled tokens of plain steps and of verifies with wrong, partly right and right drafts (or
/// the MTP head's): the same tokens from bit-identical logits.
fn sampled_on(r: &mut Runner, what: &str) {
    let prompt: Vec<u32> = PROMPT.iter().map(|&b| b as u32).collect();
    let sampler = || Sampler::new(SamplingParams { temperature: 1.5, repetition_penalty: 1.1, seed: 7, ..Default::default() }, &prompt);
    let bits = |l: &[f32]| l.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    r.reset().unwrap();
    r.feed(&prompt).unwrap();
    let (mut s, mut want, mut rows, mut other) = (sampler(), Vec::new(), Vec::new(), 0);
    for _ in 0..40 {
        let mut l = r.logits().unwrap();
        rows.push(bits(&l));
        let t = s.sample(&mut l);
        s.accept(t);
        want.push(t);
        other += usize::from(r.feed(&[t]).unwrap() != t);
    }
    assert!(other > 0);

    r.reset().unwrap();
    r.feed(&prompt).unwrap();
    let (mut s, t, mtp) = (sampler(), r.spec_tokens(), r.has_mtp());
    let mut l = r.logits().unwrap();
    assert!(bits(&l) == rows[0], "{what}: logits after the prompt");
    let first = s.sample(&mut l);
    s.accept(first);
    let (mut got, mut round) = (vec![first], 0);
    while got.len() < 36 {
        let n = got.len();
        let drafts: Vec<u32> = if mtp && round % 2 == 0 {
            r.mtp_drafts_after(Some(got[n - 1]), t - 1).unwrap()
        } else {
            (0..t - 1).map(|i| if i < round % t { want[n + i] } else { (want[n + i] + 1) % 500 }).collect()
        };
        let mut at = n;
        let mut choose = |l: &mut [f32]| {
            let max = l.iter().zip(&rows[at]).map(|(a, b)| (a - f32::from_bits(*b)).abs()).fold(0.0, f32::max);
            assert!(bits(l) == rows[at], "{what}: round {round}, logits after token {at} off by up to {max}");
            at += 1;
            let t = s.sample(l);
            s.accept(t);
            Some(t)
        };
        got.extend(r.verify_with(got[n - 1], &drafts, Some(&mut choose)).unwrap());
        assert_eq!(at, got.len());
        round += 1;
    }
    assert_eq!(got, want[..got.len()], "{what}: sampled");
    // Plain steps go on after a verify.
    r.feed(&[got[got.len() - 1]]).unwrap();
    assert!(bits(&r.logits().unwrap()) == rows[got.len()], "{what}: step after a sampled verify");
}

#[test]
fn verify_qwen3() {
    verify_same(qwen3().path());
}

#[test]
fn verify_nanbeige() {
    verify_same(nanbeige().path());
}

#[cfg(feature = "cuda")]
#[test]
fn verify_cuda() {
    // SAFETY: only the CUDA engine reads it; every test that sets it sets the same.
    unsafe { std::env::set_var("AMAF_HZ_SPLIT", "0") };
    for d in [qwen3(), nanbeige(), muse_like(), common::qwen4_like(false)] {
        verify_on(Backend::Cuda, d.path());
    }
}

/// DeltaNet layers: verified on CUDA only.
#[cfg(feature = "cuda")]
#[test]
fn verify_sensenova_loop_cuda() {
    // 512 embedding rows are too few for the split-K of --hz.
    // SAFETY: only the CUDA engine reads it; no other thread writes the environment.
    unsafe { std::env::set_var("AMAF_HZ_SPLIT", "0") };
    let d = sensenova_loop_like();
    verify_on(Backend::Cuda, d.path());
    // Drafts of the MTP head: the same tokens.
    let a = EngineArgs { backend: Some(Backend::Cuda), ..args(d.path(), Engine::Fast, false) };
    let (want, _) = greedy(&mut runtime::load(&a).unwrap().runner, 40);
    let mut r = runtime::load(&EngineArgs { mtp: true, ..a }).unwrap().runner;
    let t = r.spec_tokens();
    let mut got = vec![r.feed(&PROMPT.iter().map(|&b| b as u32).collect::<Vec<_>>()).unwrap()];
    while got.len() < 36 {
        let drafts = r.mtp_drafts(t - 1).unwrap();
        assert_eq!(drafts.len(), t - 1);
        got.extend(r.verify(*got.last().unwrap(), &drafts).unwrap());
    }
    assert_eq!(got[..36], want[..36]);
    // Drafting anew from the hidden state gives the drafts of the run itself, for its own token.
    let Runner::Fast(m) = &mut r else { unreachable!() };
    for _ in 0..4 {
        let prev = *got.last().unwrap();
        let drafts = m.mtp_drafts(t - 1).unwrap();
        assert_eq!(m.mtp_redo(prev, t - 1).unwrap(), drafts);
        got.push(m.step(Some(prev)).unwrap());
        got.extend(m.verify(*got.last().unwrap(), &drafts[1..]).unwrap());
    }
    // The draft a run leaves, checked by the 2-token pass (as are right and wrong ones).
    assert!(r.has_pair_verify());
    r.reset().unwrap();
    let mut got = vec![r.feed(&PROMPT.iter().map(|&b| b as u32).collect::<Vec<_>>()).unwrap()];
    for round in 0.. {
        let n = got.len();
        if n >= 36 {
            break;
        }
        let (d, p) = r.mtp_first(None).unwrap().unwrap();
        assert!(p > 0.0 && p <= 1.0, "{p}");
        assert_eq!(r.mtp_first(Some(got[n - 1])).unwrap(), Some((d, p)));
        assert_eq!(r.mtp_first(Some(got[n - 1] + 1)).unwrap(), None, "a draft after another token");
        assert_eq!(r.mtp_drafts(t - 1).unwrap()[0], d);
        let draft = [d, want[n], (want[n] + 1) % 500][round % 3];
        let out = r.verify(got[n - 1], &[draft]).unwrap();
        assert_eq!(out.len(), 1 + usize::from(draft == want[n]));
        got.extend(out);
    }
    assert_eq!(got[..36], want[..36]);
    sampled_on(&mut r, "mtp");
}

#[test]
fn verify_muse() {
    verify_same(muse_like().path());
}

/// The Vulkan drafter against the z-lab reference fixtures (scripts/dflash2/make_fixture.py),
/// as tests/dflash_cuda.rs holds the CUDA one.
fn drafter_matches(name: &str, bound: f32) {
    use amafloat_engine::loader::load_raw;
    use amafloat_engine::vkdflash::{DflashConfig, VkDflash};
    use amafloat_gpu::device::{Api, Gpu};
    // The drafter's kernels are Vulkan only.
    if !have_vulkan() || backend() == Backend::Metal {
        return;
    }
    let f = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(name);
    let cfg = DflashConfig::from_file(&f.join("draft/config.json")).unwrap();
    let w = load_raw(&[f.join("draft/model.safetensors")], "").unwrap();
    let t = load_raw(&[f.join("target.safetensors")], "").unwrap();
    let (embed, head) = (t["model.embed_tokens.weight"].bf16().unwrap(), t["lm_head.weight"].bf16().unwrap());
    let vk = Gpu::new(Api::Vulkan, None).unwrap();
    let mut d = VkDflash::new(&vk, cfg.clone(), &w, &embed, &head, 256).unwrap();
    let fx: serde_json::Value = serde_json::from_slice(&std::fs::read(f.join("cycles.json")).unwrap()).unwrap();
    let nums = |v: &serde_json::Value| -> Vec<f32> {
        v.as_array().unwrap().iter().flat_map(|r| r.as_array().unwrap().iter().map(|x| x.as_f64().unwrap() as f32)).collect()
    };
    let append = |d: &mut VkDflash, v: &serde_json::Value| {
        let r: Vec<u16> = nums(v).into_iter().map(bf16).collect();
        let n = r.len() / (cfg.target_layer_ids.len() * cfg.hidden);
        if n > 0 {
            let buf = vk.upload(&r).unwrap();
            let pos0 = d.len();
            d.append(&vk, &buf, cfg.target_layer_ids.len() * cfg.hidden * 2, n, pos0).unwrap();
        }
    };
    append(&mut d, &fx["feats"]);
    let (mut same, mut total) = (0, 0);
    for (ci, c) in fx["cycles"].as_array().unwrap().iter().enumerate() {
        append(&mut d, &c["append"]);
        let pos = c["pos"].as_u64().unwrap() as usize;
        assert_eq!(d.len(), pos, "cycle {ci}: context length");
        let drafts = d.propose(&vk, c["anchor"].as_u64().unwrap() as u32, pos).unwrap();
        let want: Vec<u32> = c["drafts"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect();
        let (hid, rf) = (d.draft_hidden(&vk).unwrap(), nums(&c["draft_hidden"]));
        assert_eq!(hid.len(), rf.len(), "cycle {ci}: draft hidden size");
        let err = hid.iter().zip(&rf).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
        let bf16_err = c["bf16_err"].as_f64().unwrap() as f32;
        eprintln!("cycle {ci}: hidden max |diff| {err:.4} (BF16 reference {bf16_err:.4}), drafts {drafts:?} ref {want:?}");
        assert!(err <= bound * bf16_err, "cycle {ci}: draft hidden off by {err}, the BF16 reference by {bf16_err}");
        total += c["bf16_same"].as_u64().unwrap() as usize;
        let alt = c["bf16_drafts"].as_array();
        same += drafts.iter().zip(&want).enumerate().filter(|&(j, (a, b))| a == b || alt.is_some_and(|x| x[j].as_u64() == Some(u64::from(*a)))).count();
    }
    assert!(same + 1 >= total, "drafts: {same} positions agree with the fp32 reference, its BF16 run {total}");
}

#[test]
fn drafter_matches_reference() {
    drafter_matches("dflash2", 1.25);
}

#[test]
fn sliding_drafter_matches_reference() {
    drafter_matches("dflash2_sliding", 1.25);
}

/// With a drafter attached (captures, context appends): the tokens of the plain run, from
/// plain steps and from its drafts + verify, and the same drafts at the same positions.
fn dflash_same(dir: &Path, ids: &[usize]) {
    // The drafter's kernels are Vulkan only.
    if !have_vulkan() || backend() == Backend::Metal {
        return;
    }
    let drafter = common::drafter(ids);
    let mut bf16: Vec<Vec<u32>> = Vec::new();
    for hz in [false, true] {
        let (want, _) = greedy(&mut runtime::load(&args(dir, Engine::Fast, hz)).unwrap().runner, 40);
        let mut a = args(dir, Engine::Fast, hz);
        a.dflash = Some(drafter.path().to_path_buf());
        let mut r = runtime::load(&a).unwrap().runner;
        assert!(r.has_dflash());
        let prompt: Vec<u32> = PROMPT.iter().map(|&b| b as u32).collect();
        let mut plain = vec![r.feed(&prompt).unwrap()];
        let mut drafts = Vec::new();
        for _ in 0..36 {
            drafts.push(r.dflash_drafts(*plain.last().unwrap()).unwrap());
            assert!(!drafts.last().unwrap().is_empty(), "hz {hz}: the drafter is out of step");
            plain.push(r.next(*plain.last().unwrap()).unwrap());
        }
        assert_eq!(plain[..36], want[..36], "hz {hz}: plain steps");
        // The compressed embedding and lm_head draft what the BF16 ones do (but for near-ties: the
        // sums run in another order).
        if hz {
            let same = drafts.iter().flatten().zip(bf16.iter().flatten()).filter(|(a, b)| a == b).count();
            assert!(same >= 36 * 3 * 9 / 10, "hz drafts: {same} of {} as BF16", 36 * 3);
        } else {
            bf16.clone_from(&drafts);
        }
        r.reset().unwrap();
        let mut got = vec![r.feed(&prompt).unwrap()];
        assert_eq!(r.spec_tokens(), 4);
        while got.len() < 36 {
            let prev = *got.last().unwrap();
            let d = r.dflash_drafts(prev).unwrap();
            assert_eq!(d, drafts[got.len() - 1], "hz {hz}: drafts after {} tokens", got.len());
            // The drafter's guesses, then right ones now and then, so verifies of every length append.
            let n = got.len();
            let guess = if n % 3 == 0 { d } else { want[n..(n + 1 + n % 3).min(40)].to_vec() };
            got.extend(r.verify(prev, &guess).unwrap());
        }
        assert_eq!(got[..36], want[..36], "hz {hz}: verify");
    }
}

#[test]
fn dflash_qwen3() {
    dflash_same(qwen3().path(), &[0, 1]);
}

#[test]
fn dflash_muse() {
    dflash_same(muse_like().path(), &[0, 2]);
}

#[test]
fn verify_qwen4() {
    verify_same(common::qwen4_like(false).path());
}

#[test]
fn dflash_qwen4() {
    dflash_same(common::qwen4_like(false).path(), &[0, 1]);
}
