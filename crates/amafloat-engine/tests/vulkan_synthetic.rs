//! The Vulkan / Metal engines on 2-layer synthetic models (random weights, byte tokenizer)
//! against the CPU references: teacher-forced logits close, greedy argmax equal up to
//! near-ties, BF16 and `--hz` bit-identical. Skipped (passes) without a device the engine
//! can use. `AMAF_TEST_BACKEND=metal` selects Metal (on Linux: the `metal-emu` CPU emulator).
#![cfg(feature = "gpu")]

use std::path::Path;

use amafloat_engine::mock::byte_tokenizer;
use amafloat_engine::runtime::{self, Backend, Engine, EngineArgs, Runner};
use serde_json::json;

/// xorshift64* with Box-Muller normals.
struct Rng(u64);

impl Rng {
    fn u(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        ((self.0.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }

    fn normal(&mut self) -> f32 {
        ((-2.0 * self.u().ln()).sqrt() * (std::f64::consts::TAU * self.u()).cos()) as f32
    }
}

fn bf16(x: f32) -> u16 {
    let u = x.to_bits();
    ((u + 0x7fff + ((u >> 16) & 1)) >> 16) as u16
}

/// Tensors of a safetensors file: name, dtype, shape, bytes.
#[derive(Default)]
struct St(Vec<(String, &'static str, Vec<usize>, Vec<u8>)>);

impl St {
    /// BF16 values of N(mean, scale^2) / sqrt(fan_in) (fan_in = last dim).
    fn bf(&mut self, r: &mut Rng, name: &str, shape: &[usize], scale: f32, mean: f32) {
        let n: usize = shape.iter().product();
        let k = if mean == 0.0 { *shape.last().unwrap() as f32 } else { 1.0 };
        let v: Vec<u16> = (0..n).map(|_| bf16(mean + r.normal() * scale / k.sqrt())).collect();
        self.0.push((name.into(), "BF16", shape.to_vec(), bytemuck::cast_slice(&v).to_vec()));
    }

    fn f32(&mut self, r: &mut Rng, name: &str, shape: &[usize], scale: f32, mean: f32) {
        let n: usize = shape.iter().product();
        let v: Vec<f32> = (0..n).map(|_| mean + r.normal() * scale).collect();
        self.0.push((name.into(), "F32", shape.to_vec(), bytemuck::cast_slice(&v).to_vec()));
    }

    fn i64(&mut self, name: &str, v: &[i64]) {
        self.0.push((name.into(), "I64", vec![v.len()], bytemuck::cast_slice(v).to_vec()));
    }

    fn write(&self, path: &Path) {
        let (mut hdr, mut off) = (serde_json::Map::new(), 0usize);
        for (n, dt, shape, b) in &self.0 {
            hdr.insert(n.clone(), json!({"dtype": dt, "shape": shape, "data_offsets": [off, off + b.len()]}));
            off += b.len();
        }
        let mut h = serde_json::Value::Object(hdr).to_string().into_bytes();
        h.resize(h.len().next_multiple_of(8), b' ');
        let mut out = (h.len() as u64).to_le_bytes().to_vec();
        out.extend(h);
        for (.., b) in &self.0 {
            out.extend(b);
        }
        std::fs::write(path, out).unwrap();
    }
}

const VOCAB: usize = 512;

fn model_dir(cfg: serde_json::Value, st: &St) -> tempfile::TempDir {
    let d = tempfile::tempdir().unwrap();
    std::fs::write(d.path().join("config.json"), cfg.to_string()).unwrap();
    byte_tokenizer(&["<|im_end|>"]).save(d.path().join("tokenizer.json"), false).unwrap();
    st.write(&d.path().join("model.safetensors"));
    d
}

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

fn qwen3_like(seed: u64, model_type: &str, extra: &serde_json::Value, zero_kv: bool) -> tempfile::TempDir {
    let (h, f, nh, nkv, hd) = (256, 512, 4, 2, 64);
    let mut r = Rng(seed);
    let mut st = St::default();
    st.bf(&mut r, "model.embed_tokens.weight", &[VOCAB, h], 1.0, 0.0);
    st.bf(&mut r, "model.norm.weight", &[h], 0.1, 1.0);
    for l in 0..2 {
        let p = format!("model.layers.{l}");
        st.bf(&mut r, &format!("{p}.input_layernorm.weight"), &[h], 0.1, 1.0);
        st.bf(&mut r, &format!("{p}.post_attention_layernorm.weight"), &[h], 0.1, 1.0);
        st.bf(&mut r, &format!("{p}.self_attn.q_proj.weight"), &[nh * hd, h], 1.0, 0.0);
        st.bf(&mut r, &format!("{p}.self_attn.k_proj.weight"), &[nkv * hd, h], 1.0, 0.0);
        st.bf(&mut r, &format!("{p}.self_attn.v_proj.weight"), &[nkv * hd, h], 1.0, 0.0);
        st.bf(&mut r, &format!("{p}.self_attn.o_proj.weight"), &[h, nh * hd], 1.0, 0.0);
        if zero_kv {
            // K: channels 0, 1 and their RoPE partners 32, 33 (stay zero after norm and RoPE); V: 5, 9.
            let n = st.0.len();
            for (t, chans) in [(n - 3, [0, 1, 32, 33].as_slice()), (n - 2, [5, 9].as_slice())] {
                let rows = &mut st.0[t].3;
                for kh in 0..nkv {
                    for &c in chans {
                        let at = (kh * hd + c) * h * 2;
                        rows[at..at + h * 2].fill(0);
                    }
                }
            }
        }
        st.bf(&mut r, &format!("{p}.self_attn.q_norm.weight"), &[hd], 0.1, 1.0);
        st.bf(&mut r, &format!("{p}.self_attn.k_norm.weight"), &[hd], 0.1, 1.0);
        st.bf(&mut r, &format!("{p}.mlp.gate_proj.weight"), &[f, h], 1.0, 0.0);
        st.bf(&mut r, &format!("{p}.mlp.up_proj.weight"), &[f, h], 1.0, 0.0);
        st.bf(&mut r, &format!("{p}.mlp.down_proj.weight"), &[h, f], 1.0, 0.0);
    }
    let mut cfg = json!({
        "model_type": model_type, "hidden_size": h, "intermediate_size": f, "num_hidden_layers": 2,
        "num_attention_heads": nh, "num_key_value_heads": nkv, "head_dim": hd, "rms_norm_eps": 1e-6,
        "vocab_size": VOCAB, "rope_theta": 1e6, "tie_word_embeddings": true, "max_position_embeddings": 4096,
    });
    cfg.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
    model_dir(cfg, &st)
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

/// LFM3: a gated short-conv layer, a full and a sliding (window 8, partial rotary) attention
/// layer with output gates; sandwich norms; H 256 (FFN 768: K % 256 == 0 for --hz).
fn lfm3() -> tempfile::TempDir {
    let (h, f, nh, nkv, hd, wd) = (256, 768, 4, 2, 64, 3);
    let mut r = Rng(4);
    let mut st = St::default();
    st.bf(&mut r, "model.embed_tokens.weight", &[VOCAB, h], 1.0, 0.0);
    st.bf(&mut r, "model.embedding_norm.weight", &[h], 0.1, 1.0);
    let types = ["conv", "full_attention", "sliding_attention"];
    for (l, ty) in types.iter().enumerate() {
        let p = format!("model.layers.{l}");
        for n in ["operator_norm", "ffn_norm", "post_operator_norm", "post_ffn_norm"] {
            st.bf(&mut r, &format!("{p}.{n}.weight"), &[h], 0.1, 1.0);
        }
        if *ty == "conv" {
            st.bf(&mut r, &format!("{p}.conv.in_proj.weight"), &[3 * h, h], 1.0, 0.0);
            st.bf(&mut r, &format!("{p}.conv.out_proj.weight"), &[h, h], 1.0, 0.0);
            st.bf(&mut r, &format!("{p}.conv.conv.weight"), &[h, 1, wd], 0.5, 0.0);
        } else {
            let a = format!("{p}.self_attn");
            st.bf(&mut r, &format!("{a}.q_proj.weight"), &[nh * hd, h], 1.0, 0.0);
            st.bf(&mut r, &format!("{a}.k_proj.weight"), &[nkv * hd, h], 1.0, 0.0);
            st.bf(&mut r, &format!("{a}.v_proj.weight"), &[nkv * hd, h], 1.0, 0.0);
            st.bf(&mut r, &format!("{a}.gate_proj.weight"), &[nh, h], 1.0, 0.0);
            st.bf(&mut r, &format!("{a}.o_proj.weight"), &[h, nh * hd], 1.0, 0.0);
            st.bf(&mut r, &format!("{a}.q_norm.weight"), &[hd], 0.1, 1.0);
            st.bf(&mut r, &format!("{a}.k_norm.weight"), &[hd], 0.1, 1.0);
        }
        st.bf(&mut r, &format!("{p}.feed_forward.w1.weight"), &[f, h], 1.0, 0.0);
        st.bf(&mut r, &format!("{p}.feed_forward.w3.weight"), &[f, h], 1.0, 0.0);
        st.bf(&mut r, &format!("{p}.feed_forward.w2.weight"), &[h, f], 1.0, 0.0);
    }
    let cfg = json!({
        "model_type": "lfm3", "hidden_size": h, "intermediate_size": f, "num_hidden_layers": 3,
        "num_attention_heads": nh, "num_key_value_heads": nkv, "head_dim": hd, "norm_eps": 1e-5,
        "vocab_size": VOCAB, "tie_word_embeddings": true, "use_sandwich_norm": true, "conv_L_cache": wd,
        "sliding_window": 8, "layer_types": types,
        "rope_parameters": {
            "full_attention": {"rope_type": "default", "rope_theta": 1e6},
            "sliding_attention": {"rope_type": "default", "rope_theta": 1e4, "partial_rotary_factor": 0.5},
        },
    });
    model_dir(cfg, &st)
}

/// Muse Glimmer: 3 sliding (window 8, RoPE) and 1 global NoPE layer, per-channel attention
/// gates, weightless q / k norms (q scaled), sandwich (1 + w) norms with their own eps, a
/// normed embedding, the logit multiplier and softcap; H 256, untied head.
fn muse() -> tempfile::TempDir {
    let (h, f, nh, nkv, hd) = (256, 768, 4, 2, 64);
    let mut r = Rng(6);
    let mut st = St::default();
    let m = "model.language_model";
    st.bf(&mut r, &format!("{m}.embed_tokens.weight"), &[VOCAB, h], 1.0, 0.0);
    st.bf(&mut r, &format!("{m}.norm.weight"), &[h], 0.1, 1.0);
    st.bf(&mut r, "lm_head.weight", &[VOCAB, h], 4.0, 0.0);
    let types = ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"];
    for l in 0..types.len() {
        let p = format!("{m}.layers.{l}");
        for n in ["input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"] {
            st.bf(&mut r, &format!("{p}.{n}.weight"), &[h], 0.3, 0.0);
        }
        let a = format!("{p}.self_attn");
        st.bf(&mut r, &format!("{a}.q_proj.weight"), &[nh * hd, h], 1.0, 0.0);
        st.bf(&mut r, &format!("{a}.k_proj.weight"), &[nkv * hd, h], 1.0, 0.0);
        st.bf(&mut r, &format!("{a}.v_proj.weight"), &[nkv * hd, h], 1.0, 0.0);
        st.bf(&mut r, &format!("{a}.gate_proj.weight"), &[nh * hd, h], 1.0, 0.0);
        st.bf(&mut r, &format!("{a}.o_proj.weight"), &[h, nh * hd], 1.0, 0.0);
        st.bf(&mut r, &format!("{p}.mlp.gate_proj.weight"), &[f, h], 1.0, 0.0);
        st.bf(&mut r, &format!("{p}.mlp.up_proj.weight"), &[f, h], 1.0, 0.0);
        st.bf(&mut r, &format!("{p}.mlp.down_proj.weight"), &[h, f], 1.0, 0.0);
    }
    let cfg = json!({
        "model_type": "muse_glimmer",
        "text_config": {
            "model_type": "muse_glimmer_text", "hidden_size": h, "intermediate_size": f, "num_hidden_layers": types.len(),
            "num_attention_heads": nh, "num_key_value_heads": nkv, "head_dim": hd, "rms_norm_eps": 1e-5,
            "post_norm_eps": 1e-8, "qk_scale_factor": 3.87, "output_multiplier": 0.196, "final_logit_softcapping": 20.0,
            "vocab_size": VOCAB, "tie_word_embeddings": false, "sliding_window": 8, "layer_types": types,
            "layer_rope_theta": [5e5, 5e5, 5e5, 0], "rope_parameters": {"rope_type": "default", "rope_theta": 5e5},
        },
    });
    model_dir(cfg, &st)
}

/// Qwen4 MoE: a Gated DeltaNet layer with n-gram PLE, then a QSA layer (budget 2 groups of
/// 4, so the selection runs after 12 tokens); 2 streams, 8 experts top 2.
fn qwen4() -> tempfile::TempDir {
    qwen4_like(false)
}

/// `zero_kv`: zero K channels 100..104 (past the rotary dims) and V channels 7, 9 (KVZ: K rows
/// raw in the overflow pool, escapes in V).
fn qwen4_like(zero_kv: bool) -> tempfile::TempDir {
    let (h, ns, lr, nh, nkv, hd) = (256, 2, 256, 2, 1, 256);
    let (nk, nv, dk, dv, ne, im, ni, di) = (2, 2, 128, 128, 8, 256, 2, 128);
    let nsh = ns * h;
    let mut r = Rng(2);
    let mut st = St::default();
    let p = "model.language_model";
    let hc = |st: &mut St, r: &mut Rng, pre: &str, inject: bool| {
        st.f32(r, &format!("{pre}.hc_norm.weight"), &[nsh], 0.1, 0.0);
        st.bf(r, &format!("{pre}.input_mix_weight_down.weight"), &[lr, nsh], 1.0, 0.0);
        st.bf(r, &format!("{pre}.input_mix_weight_up.weight"), &[nsh, lr], 1.0, 0.0);
        if inject {
            st.bf(r, &format!("{pre}.block_inject_weight.weight"), &[ns, nsh], 1.0, 0.0);
        }
    };
    for (i, attn) in [false, true].into_iter().enumerate() {
        let l = format!("{p}.layers.{i}");
        hc(&mut st, &mut r, &format!("{l}.attn_hyper_connection"), true);
        hc(&mut st, &mut r, &format!("{l}.mlp_hyper_connection"), true);
        if attn {
            let x = format!("{l}.self_attn");
            st.bf(&mut r, &format!("{x}.q_proj.weight"), &[nh * 2 * hd, h], 1.0, 0.0);
            st.bf(&mut r, &format!("{x}.k_proj.weight"), &[nkv * hd, h], 1.0, 0.0);
            st.bf(&mut r, &format!("{x}.v_proj.weight"), &[nkv * hd, h], 1.0, 0.0);
            st.bf(&mut r, &format!("{x}.o_proj.weight"), &[h, nh * hd], 1.0, 0.0);
            if zero_kv {
                let n = st.0.len();
                for (t, chans) in [(n - 3, [100, 101, 102, 103].as_slice()), (n - 2, [7, 9].as_slice())] {
                    for &c in chans {
                        st.0[t].3[c * h * 2..(c + 1) * h * 2].fill(0);
                    }
                }
            }
            st.f32(&mut r, &format!("{x}.q_norm.weight"), &[hd], 0.1, 0.0);
            st.f32(&mut r, &format!("{x}.k_norm.weight"), &[hd], 0.1, 0.0);
            st.bf(&mut r, &format!("{x}.indexer.index_qk_proj.weight"), &[ni * di + di, h], 1.0, 0.0);
            st.f32(&mut r, &format!("{x}.indexer.q_layernorm.weight"), &[di], 0.1, 0.0);
            st.f32(&mut r, &format!("{x}.indexer.k_layernorm.weight"), &[di], 0.1, 0.0);
        } else {
            let x = format!("{l}.linear_attn");
            let cd = 2 * nk * dk + nv * dv;
            st.bf(&mut r, &format!("{x}.in_proj_qkv.weight"), &[cd, h], 1.0, 0.0);
            st.bf(&mut r, &format!("{x}.in_proj_z.weight"), &[nv * dv, h], 1.0, 0.0);
            st.bf(&mut r, &format!("{x}.in_proj_b.weight"), &[nv, h], 1.0, 0.0);
            st.bf(&mut r, &format!("{x}.in_proj_a.weight"), &[nv, h], 1.0, 0.0);
            st.bf(&mut r, &format!("{x}.out_proj.weight"), &[h, nv * dv], 1.0, 0.0);
            st.f32(&mut r, &format!("{x}.conv1d.weight"), &[cd, 1, 4], 0.5, 0.0);
            st.f32(&mut r, &format!("{x}.A_log"), &[nv], 0.5, 0.0);
            st.f32(&mut r, &format!("{x}.dt_bias"), &[nv], 0.5, 0.0);
            st.f32(&mut r, &format!("{x}.norm.weight"), &[dv], 0.1, 1.0);
            let q = format!("{l}.ple");
            let sizes = [101i64, 103];
            st.bf(&mut r, &format!("{q}.ple_embedding.ngram_embedding.weight"), &[204, 128], 1.0, 0.0);
            st.i64(&format!("{q}.ple_embedding.layer_multipliers"), &[1000003, 999983, 998111]);
            st.i64(&format!("{q}.ple_embedding.ngram_heads_vocab_sizes"), &sizes);
            st.i64(&format!("{q}.ple_embedding.ngram_heads_offsets"), &[0, sizes[0]]);
            st.bf(&mut r, &format!("{q}.key_proj.weight"), &[nsh, 256], 1.0, 0.0);
            st.bf(&mut r, &format!("{q}.value_proj.weight"), &[h, 256], 1.0, 0.0);
            for n in ["norm_key", "norm_query", "norm_conv"] {
                st.f32(&mut r, &format!("{q}.{n}.weight"), &[nsh], 0.1, 0.0);
            }
            st.f32(&mut r, &format!("{q}.conv1d.weight"), &[nsh, 1, 4], 0.5, 0.0);
        }
        let m = format!("{l}.mlp");
        st.bf(&mut r, &format!("{m}.gate.weight"), &[ne, h], 4.0, 0.0);
        st.bf(&mut r, &format!("{m}.experts.gate_up_proj"), &[ne, 2 * im, h], 1.0, 0.0);
        st.bf(&mut r, &format!("{m}.experts.down_proj"), &[ne, h, im], 1.0, 0.0);
        st.bf(&mut r, &format!("{m}.shared_expert.gate_proj.weight"), &[im, h], 1.0, 0.0);
        st.bf(&mut r, &format!("{m}.shared_expert.up_proj.weight"), &[im, h], 1.0, 0.0);
        st.bf(&mut r, &format!("{m}.shared_expert.down_proj.weight"), &[h, im], 1.0, 0.0);
        st.bf(&mut r, &format!("{m}.shared_expert_gate.weight"), &[1, h], 1.0, 0.0);
    }
    st.bf(&mut r, &format!("{p}.embed_tokens.weight"), &[VOCAB, h], 1.0 * (h as f32).sqrt(), 0.0);
    st.bf(&mut r, "lm_head.weight", &[VOCAB, h], 4.0, 0.0);
    hc(&mut st, &mut r, &format!("{p}.hyper_connection_mixer"), false);
    let cfg = json!({
        "architectures": ["Qwen4MoeForCausalLM"],
        "model_type": "qwen4_moe",
        "text_config": {
            "model_type": "qwen4_moe_text", "hidden_size": h, "num_hidden_layers": 2, "num_attention_heads": nh,
            "num_key_value_heads": nkv, "head_dim": hd, "rms_norm_eps": 1e-6, "vocab_size": VOCAB,
            "layer_types": ["linear_attention", "indexed_attention"], "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": dk, "linear_num_key_heads": nk, "linear_num_value_heads": nv,
            "linear_value_head_dim": dv, "rope_parameters": {"rope_theta": 1e6, "partial_rotary_factor": 0.25},
            "eos_token_id": 256, "num_experts": ne, "num_experts_per_tok": 2, "moe_intermediate_size": im,
            "shared_expert_intermediate_size": im, "norm_topk_prob": true, "hc_count": ns, "hc_lowrank": lr,
            "ple_layer_ids": [1], "ple_conv_kernel_size": 4, "ngram_size": 3, "heads_per_ngram": 1,
            "indexer_n_heads": ni, "indexer_kv_heads": 1, "indexer_head_dim": di, "indexer_budget": 8,
            "indexer_compress_ratio": 4, "output_gate_type": "sigmoid", "hidden_act": "silu",
            "tie_word_embeddings": false,
        },
    });
    model_dir(cfg, &st)
}

fn args(model: &Path, engine: Engine, hz: bool) -> EngineArgs {
    EngineArgs {
        model: model.to_path_buf(),
        weights: Vec::new(),
        engine,
        backend: Some(backend()),
        device: None,
        no_mega: false,
        hz,
        kvz: false,
        ctx: Some(256),
        cpu: true,
        expert_vram: None,
        expert_cache: false,
        reserve: 0,
        kv_host: false,
        mtp: false,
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
    let d = lfm3();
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
    let d = muse();
    #[cfg(feature = "cuda")]
    {
        let prompt: Vec<u32> = PROMPT.iter().map(|&b| b as u32).collect();
        let mut cr = runtime::load(&EngineArgs { backend: Some(Backend::Cuda), ..args(d.path(), Engine::Fast, false) }).unwrap().runner;
        let (toks, cl) = greedy(&mut cr, 40);
        drop(cr);
        compare(d.path(), &prompt, &toks, &cl, 0.1);
    }
    // Without CUDA: BF16, --hz and KVZ agree, and the logits are finite, softcapped and not constant.
    let mut vr = runtime::load(&args(d.path(), Engine::Fast, false)).unwrap().runner;
    let (toks, vl) = greedy(&mut vr, 24);
    let mut hr = runtime::load(&args(d.path(), Engine::Fast, true)).unwrap().runner;
    let (ht, hl) = greedy(&mut hr, 24);
    assert!(toks == ht && vl == hl, "BF16 and --hz differ");
    let (zt, zl) = greedy(&mut runtime::load(&args_kvz(d.path(), true)).unwrap().runner, 24);
    assert!(zt == toks && zl == vl, "KVZ logits differ from the plain cache");
    assert!(vl.iter().flatten().all(|x| x.is_finite() && x.abs() <= 20.0) && vl[0].iter().any(|&x| x != vl[0][0]));
}

/// save / restore (and rewind where it works) give the logits of an uninterrupted run.
fn snapshot_roundtrip(dir: &Path) {
    if !have_vulkan() {
        return;
    }
    let mut r = runtime::load(&args(dir, Engine::Fast, false)).unwrap().runner;
    assert!(r.can_snapshot());
    let (toks, want) = greedy(&mut r, 12);
    let prompt: Vec<u32> = PROMPT.iter().map(|&b| b as u32).collect();
    // Snapshot after the prompt and the first 4 tokens; then something else; then back.
    r.reset().unwrap();
    r.feed(&prompt).unwrap();
    r.feed(&toks[..4]).unwrap();
    let snap = r.save().unwrap();
    r.reset().unwrap();
    r.feed(b"Something else entirely".map(|b| b as u32).as_slice()).unwrap();
    r.restore(&snap).unwrap();
    let mut got = Vec::new();
    for &t in &toks[4..11] {
        r.feed(&[t]).unwrap();
        got.push(r.logits().unwrap());
    }
    assert!(got == want[5..12], "logits after restore differ");
    if r.can_rewind() {
        r.rewind(prompt.len() + 4).unwrap();
        r.feed(&toks[4..6]).unwrap();
        assert!(r.logits().unwrap() == want[6], "logits after rewind differ");
    }
}

#[test]
fn snapshots_qwen3() {
    snapshot_roundtrip(qwen3().path());
}

#[test]
fn snapshots_lfm3() {
    snapshot_roundtrip(lfm3().path());
}

#[test]
fn snapshots_nanbeige() {
    snapshot_roundtrip(nanbeige().path());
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
    assert!(!zr.can_snapshot());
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
    kvz_same(lfm3().path(), false);
    kvz_same(nanbeige().path(), false);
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
