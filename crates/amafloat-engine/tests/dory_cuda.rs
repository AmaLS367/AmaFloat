//! Dory 2.0 on a synthetic model (random weights): the CUDA engine against the f32 reference,
//! `--hz` against BF16 bit by bit, batched prefill against token by token. Skipped (passes)
//! without a CUDA device.
#![cfg(feature = "cuda")]

mod common;
use common::*;

use amafloat_engine::runtime::{self, EngineArgs, Runner};
use clap::Parser;
use serde_json::json;

#[derive(Parser)]
struct Args {
    #[command(flatten)]
    engine: EngineArgs,
}

/// Input: GDP. Recurrent (2 passes): GDP, attention, MLP. Output: MLP. The GDP shape is the
/// released model's (the kernels are built for it).
fn dory() -> tempfile::TempDir {
    let (h, f, r, cond) = (3072, 1024, 256, 256);
    let (nh, nkv, hd) = (24, 8, 128);
    let types = ["linear_attention", "linear_attention", "full_attention", "mlp", "mlp"];
    let mut g = Rng(11);
    let mut st = St::default();
    st.bf(&mut g, "model.embed_tokens.weight", &[VOCAB, h], 1.0, 0.0);
    st.bf(&mut g, "lm_head.weight", &[VOCAB, h], 1.0, 0.0);
    st.f32(&mut g, "model.norm_f.weight", &[h], 0.1, 1.0);
    let head = |st: &mut St, g: &mut Rng, name: String, n: usize, mean: f32| {
        st.bf(g, &format!("{name}.weight"), &[n, cond], 0.3, 0.0);
        st.f32(g, &format!("{name}.bias"), &[n], 0.1, mean);
    };
    for (i, t) in types.iter().enumerate() {
        let (p, m) = (format!("model.layers.{i}"), format!("model.layers.{i}.mixer"));
        st.f32(&mut g, &format!("{p}.norm.weight"), &[h], 0.1, 1.0);
        let mats: &[(&str, usize, usize)] = match *t {
            "linear_attention" => {
                st.f32(&mut g, &format!("{m}.A_log"), &[96], 0.5, 0.0);
                st.f32(&mut g, &format!("{m}.dt_bias"), &[96], 0.5, -3.0);
                st.f32(&mut g, &format!("{m}.conv1d.weight"), &[11264, 1, 4], 0.4, 0.2);
                st.f32(&mut g, &format!("{m}.norm.weight"), &[h], 0.1, 1.0);
                &[("q", 512, 3072), ("k", 1536, 3072), ("v", 9216, 3072), ("z", 3072, 3072), ("a", 96, 3072), ("b", 288, 3072), ("out", 3072, 3072)]
            }
            "full_attention" => &[("q", 3072, 3072), ("k", 1024, 3072), ("v", 1024, 3072), ("o", 3072, 3072)],
            _ => &[("up", 1024, 3072), ("down", 3072, 1024)],
        };
        for (n, rows, k) in mats {
            st.bf(&mut g, &format!("{m}.{n}_proj.weight"), &[*rows, *k], 1.0, 0.0);
        }
        if i > 0 {
            let l = format!("{p}.loop_conditioning");
            for (n, size) in [("gamma_head", h), ("beta_head", h), ("gate_head", h), ("adapter_gate", r)] {
                head(&mut st, &mut g, format!("{l}.{n}"), size, 0.0);
            }
            st.bf(&mut g, &format!("{l}.down_proj.weight"), &[r, h], 1.0, 0.0);
            st.bf(&mut g, &format!("{l}.up_proj.weight"), &[h, r], 1.0, 0.0);
        }
    }
    st.bf(&mut g, "model.loop_conditioner.mlp.0.weight", &[cond, 2 * cond], 1.0, 0.0);
    st.f32(&mut g, "model.loop_conditioner.mlp.0.bias", &[cond], 0.1, 0.0);
    st.bf(&mut g, "model.loop_conditioner.mlp.2.weight", &[cond, cond], 1.0, 0.0);
    st.f32(&mut g, "model.loop_conditioner.mlp.2.bias", &[cond], 0.1, 0.0);
    for (n, mean) in [("entry_gamma", 0.0), ("entry_beta", 0.0), ("exit_gate", 0.5), ("input_mix", 0.5)] {
        head(&mut st, &mut g, format!("model.loop_seam.{n}"), h, mean);
    }
    st.f32(&mut g, "model.loop_seam.entry_norm.weight", &[h], 0.1, 1.0);
    st.bf(&mut g, "model.state_update.proj.weight", &[h, h], 1.0, 0.0);
    st.f32(&mut g, "model.state_update.proj.bias", &[h], 0.1, 0.0);
    st.f32(&mut g, "model.state_update.base_alpha_raw", &[h], 0.1, 0.5);
    let cfg = json!({
        "model_type": "dory2", "vocab_size": VOCAB, "hidden_size": h, "num_hidden_layers": types.len(),
        "num_attention_heads": nh, "num_key_value_heads": nkv, "head_dim": hd, "intermediate_size": f,
        "rms_norm_eps": 1e-5, "hidden_act": "relu2", "tie_word_embeddings": false,
        "linear_num_value_heads": 96, "linear_value_head_dim": 32, "linear_num_key_heads": 8, "linear_key_head_dim": 64,
        "linear_conv_kernel_dim": 4, "linear_num_householder": 3,
        "n_input_layers": 1, "n_recurrent_layers": 3, "n_output_layers": 1, "n_recurrent_loops": 2,
        "loop_conditioning_hidden_size": cond, "loop_conditioning_max_loops": 4, "loop_adapter_rank": r,
        "loop_input_mixing": true, "layer_types": types,
    });
    model_dir(cfg, &st)
}

fn load(dir: &std::path::Path, extra: &[&str]) -> Runner {
    let mut args = vec!["test", "--model", dir.to_str().unwrap(), "--ctx", "256"];
    args.extend(extra);
    runtime::load(&Args::parse_from(args).engine).unwrap().runner
}

/// Logits after `prompt` and after each of `rest`.
fn run(m: &mut Runner, prompt: &[u32], rest: &[u32]) -> Vec<Vec<f32>> {
    m.reset().unwrap();
    m.feed(prompt).unwrap();
    let mut out = vec![m.logits().unwrap()];
    for t in rest {
        m.feed(&[*t]).unwrap();
        out.push(m.logits().unwrap());
    }
    out
}

fn worst(a: &[Vec<f32>], b: &[Vec<f32>]) -> f32 {
    let err = |(a, b): (&Vec<f32>, &Vec<f32>)| {
        let d: f32 = a.iter().zip(b).map(|(a, b)| (a - b).powi(2)).sum();
        (d / b.iter().map(|b| b * b).sum::<f32>()).sqrt()
    };
    a.iter().zip(b).map(err).fold(0.0, f32::max)
}

#[test]
fn matches_the_reference() {
    if cudarc::driver::CudaContext::new(0).is_err() {
        eprintln!("no CUDA device: skipped");
        return;
    }
    let dir = dory();
    let ids: Vec<u32> = (0..70).map(|i| (i * 37 + 5) % VOCAB as u32).collect();
    let (prompt, rest) = ids.split_at(60);
    let want = run(&mut load(dir.path(), &["--engine", "candle", "--cpu"]), prompt, rest);
    let mut bf = load(dir.path(), &[]);
    let batched = run(&mut bf, prompt, rest);
    let err = worst(&batched, &want);
    assert!(err < 0.05, "batched prefill, then decode: relative error {err}");
    // The first token alone, then one by one: no batched prefill.
    let single = run(&mut bf, &ids[..1], &ids[1..]);
    let err = worst(&single[59..], &want);
    assert!(err < 0.05, "decode: relative error {err}");
    // Saved after token 40, compressed, another chat, back.
    assert!(bf.can_snapshot());
    run(&mut bf, &ids[..1], &ids[1..40]);
    let mut snap = bf.save().unwrap();
    for z in [false, true] {
        if z {
            snap.compress();
        }
        run(&mut bf, prompt, rest);
        bf.restore(&snap).unwrap();
        for (i, &t) in ids.iter().enumerate().skip(40) {
            bf.feed(&[t]).unwrap();
            assert!(bf.logits().unwrap() == single[i], "token {i} after a restore differs, compressed {z}");
        }
    }
    drop(bf);
    let hz = run(&mut load(dir.path(), &["--hz"]), &ids[..1], &ids[1..]);
    assert!(hz == single, "--hz differs from BF16");
}
