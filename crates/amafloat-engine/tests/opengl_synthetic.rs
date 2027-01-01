//! The OpenGL engine on 2-layer synthetic models against the CPU reference. Skipped (passes)
//! without an OpenGL 4.3 device; AMAF_REQUIRE_OPENGL=1 fails instead.
#![cfg(feature = "opengl")]

mod common;
use common::*;

use std::path::{Path, PathBuf};

use amafloat_engine::runtime::{self, Backend, Engine, EngineArgs, Runner};
use serde_json::json;

/// Positions: past one block (256) of the attention.
const CTX: usize = 600;

fn have_opengl() -> bool {
    match amafloat_gpu::gl::Gl::new(None) {
        Ok(_) => true,
        Err(e) if std::env::var("AMAF_REQUIRE_OPENGL").is_ok_and(|v| v != "0") => panic!("no usable OpenGL device: {e:#}"),
        Err(e) => {
            eprintln!("no usable OpenGL device ({e:#}): skipped");
            false
        }
    }
}

fn load(model: &Path, engine: Engine) -> Runner {
    let a = EngineArgs {
        model: model.to_path_buf(),
        weights: Vec::new(),
        engine,
        backend: Some(Backend::Opengl),
        device: None,
        gpus: vec![],
        gpu_layers: vec![],
        variants: vec![],
        no_mega: false,
        hz: false,
        kvz: false,
        ctx: Some(CTX),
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
    };
    runtime::load(&a).unwrap().runner
}

/// Llama (or Qwen2 with `bias`), sizes that are not whole texels or workgroups, untied head.
fn llama(model_type: &str, bias: bool, extra: serde_json::Value) -> tempfile::TempDir {
    let (h, f, nh, nkv, hd) = (196, 516, 3, 1, 64);
    let (mut r, mut st) = (Rng(11), St::default());
    st.bf(&mut r, "model.embed_tokens.weight", &[VOCAB, h], 1.0, 0.0);
    st.bf(&mut r, "lm_head.weight", &[VOCAB, h], 1.0, 0.0);
    st.bf(&mut r, "model.norm.weight", &[h], 0.1, 1.0);
    for l in 0..2 {
        let p = format!("model.layers.{l}");
        for n in ["input_layernorm", "post_attention_layernorm"] {
            st.bf(&mut r, &format!("{p}.{n}.weight"), &[h], 0.1, 1.0);
        }
        for (n, rows) in [("q", nh * hd), ("k", nkv * hd), ("v", nkv * hd)] {
            st.bf(&mut r, &format!("{p}.self_attn.{n}_proj.weight"), &[rows, h], 1.0, 0.0);
            if bias {
                st.bf(&mut r, &format!("{p}.self_attn.{n}_proj.bias"), &[rows], 0.2, 0.1);
            }
        }
        st.bf(&mut r, &format!("{p}.self_attn.o_proj.weight"), &[h, nh * hd], 1.0, 0.0);
        st.bf(&mut r, &format!("{p}.mlp.gate_proj.weight"), &[f, h], 1.0, 0.0);
        st.bf(&mut r, &format!("{p}.mlp.up_proj.weight"), &[f, h], 1.0, 0.0);
        st.bf(&mut r, &format!("{p}.mlp.down_proj.weight"), &[h, f], 1.0, 0.0);
    }
    let mut cfg = json!({
        "model_type": model_type, "hidden_size": h, "intermediate_size": f, "num_hidden_layers": 2,
        "num_attention_heads": nh, "num_key_value_heads": nkv, "head_dim": hd, "rms_norm_eps": 1e-5,
        "vocab_size": VOCAB, "rope_theta": 1e4, "tie_word_embeddings": false, "max_position_embeddings": 4096,
    });
    cfg.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
    model_dir(cfg, &st)
}

/// More than two chunks of the prefill and a rest.
fn prompt() -> Vec<u32> {
    (0..75).map(|i| (i * 37 + 11) % 256).collect()
}

/// Logits after the prompt (`chunk` tokens per call) and after each of `toks` but the last.
fn forced(r: &mut Runner, chunk: usize, toks: &[u32]) -> Vec<Vec<f32>> {
    r.reset().unwrap();
    for c in prompt().chunks(chunk) {
        r.feed(c).unwrap();
    }
    let mut out = vec![r.logits().unwrap()];
    for &t in &toks[..toks.len() - 1] {
        r.feed(&[t]).unwrap();
        out.push(r.logits().unwrap());
    }
    out
}

fn greedy(r: &mut Runner, ids: &[u32], n: usize) -> (Vec<u32>, Vec<Vec<f32>>) {
    r.reset().unwrap();
    let mut toks = vec![r.feed(ids).unwrap()];
    let mut logits = vec![r.logits().unwrap()];
    while toks.len() < n {
        toks.push(r.next(*toks.last().unwrap()).unwrap());
        logits.push(r.logits().unwrap());
    }
    (toks, logits)
}

fn top(v: &[f32]) -> usize {
    (0..v.len()).fold(0, |b, i| if v[i] > v[b] { i } else { b })
}

/// Largest difference of the logits; the greedy tokens may differ at near-ties only.
fn compare(got: &[Vec<f32>], want: &[Vec<f32>]) -> f32 {
    let mut worst = 0.0f32;
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        let d = g.iter().zip(w).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        let (a, b) = (top(g), top(w));
        assert!(a == b || w[b] - w[a] <= 2.0 * d, "step {i}: argmax {a} vs {b} (diff {d})");
        worst = worst.max(d);
    }
    worst
}

fn check(dir: &Path) {
    if !have_opengl() {
        return;
    }
    let (toks, want) = greedy(&mut load(dir, Engine::Candle), &prompt(), 24);
    let mut r = load(dir, Engine::Fast);
    let got = forced(&mut r, usize::MAX, &toks);
    let worst = compare(&got, &want);
    eprintln!("max |logit diff| {worst}");
    assert!(worst < 0.5, "max |logit diff| {worst}");

    // The prompt in chunks, or token by token: the same logits, bit for bit.
    for chunk in [1, 7, 32] {
        assert!(forced(&mut r, chunk, &toks) == got, "chunks of {chunk} change the logits");
    }

    // `next` is `feed` of the greedy token.
    let (own, logits) = greedy(&mut r, &prompt(), 24);
    assert!(logits == forced(&mut r, 32, &own));

    // A saved state goes on as it was, also after another sequence and a rewind.
    r.reset().unwrap();
    r.feed(&prompt()).unwrap();
    let s = r.save().unwrap();
    r.reset().unwrap();
    r.feed(&[1, 2, 3]).unwrap();
    r.restore(&s).unwrap();
    r.feed(&[own[0]]).unwrap();
    assert!(r.logits().unwrap() == logits[1], "restored state");
    r.rewind(40).unwrap();
    r.feed(&prompt()[40..]).unwrap();
    assert!(r.logits().unwrap() == logits[0], "rewound state");

    // Several blocks of the attention, up to the context's last position; one more is an error.
    let ids: Vec<u32> = (0..CTX as u32 - 1).map(|i| (i * 37 + 11) % 256).collect();
    let mut cpu = load(dir, Engine::Candle);
    r.reset().unwrap();
    assert_eq!(cpu.feed(&ids).unwrap() as usize, top(&cpu.logits().unwrap()));
    r.feed(&ids).unwrap();
    let worst = compare(&[r.logits().unwrap()], &[cpu.logits().unwrap()]);
    eprintln!("max |logit diff| after {} tokens: {worst}", ids.len());
    assert!(worst < 0.5, "long prompt: {worst}");
    r.feed(&[6]).unwrap();
    assert!(r.feed(&[7]).is_err());
}

#[test]
fn llama_odd_sizes() {
    check(llama("llama", false, json!({})).path());
}

#[test]
fn qwen2_bias() {
    check(llama("qwen2", true, json!({})).path());
}

#[test]
fn mistral_window() {
    check(llama("mistral", false, json!({"sliding_window": 20})).path());
}

#[test]
fn qwen3() {
    check(qwen3_like(1, "qwen3", &json!({}), false).path());
}

#[test]
fn qwen3_head_per_kv_head() {
    check(qwen3_heads(2, "qwen3", &json!({}), false, 4, 4).path());
}

/// Refused with a reason, not decoded wrongly.
#[test]
fn unsupported() {
    if !have_opengl() {
        return;
    }
    let d = qwen3_like(3, "nanbeige", &json!({"num_loops": 3}), false);
    let w = amafloat_engine::loader::load_raw(&[d.path().join("model.safetensors")], "").unwrap();
    let arch = amafloat_engine::Arch::from_dir(d.path()).unwrap();
    let e = amafloat_engine::glfast::GlModel::new(&arch, Some(256), None, &w).err().unwrap();
    assert!(e.to_string().contains("loops"), "{e:#}");
}

/// A real model (AMAF_TEST_MODEL: its directory) against the CPU reference.
#[test]
#[ignore = "needs AMAF_TEST_MODEL"]
fn real_model() {
    let dir = PathBuf::from(std::env::var_os("AMAF_TEST_MODEL").expect("AMAF_TEST_MODEL"));
    let (toks, want) = greedy(&mut load(&dir, Engine::Candle), &prompt(), 32);
    let mut r = load(&dir, Engine::Fast);
    let worst = compare(&forced(&mut r, usize::MAX, &toks), &want);
    eprintln!("max |logit diff| {worst}");
    assert!(worst < 1.0);
}
