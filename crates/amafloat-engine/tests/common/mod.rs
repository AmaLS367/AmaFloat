//! Synthetic models for the GPU tests: random BF16 weights, byte tokenizer.
#![allow(dead_code)]

pub mod lanes;

use std::path::Path;

use amafloat_engine::mock::byte_tokenizer;
use serde_json::json;

/// xorshift64* with Box-Muller normals.
pub struct Rng(pub u64);

impl Rng {
    pub fn u(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        ((self.0.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }

    pub fn normal(&mut self) -> f32 {
        ((-2.0 * self.u().ln()).sqrt() * (std::f64::consts::TAU * self.u()).cos()) as f32
    }
}

pub fn bf16(x: f32) -> u16 {
    let u = x.to_bits();
    ((u + 0x7fff + ((u >> 16) & 1)) >> 16) as u16
}

/// Tensors of a safetensors file: name, dtype, shape, bytes.
#[derive(Default)]
pub struct St(pub Vec<(String, &'static str, Vec<usize>, Vec<u8>)>);

impl St {
    /// BF16 values of N(mean, scale^2) / sqrt(fan_in) (fan_in = last dim).
    pub fn bf(&mut self, r: &mut Rng, name: &str, shape: &[usize], scale: f32, mean: f32) {
        let n: usize = shape.iter().product();
        let k = if mean == 0.0 { *shape.last().unwrap() as f32 } else { 1.0 };
        let v: Vec<u16> = (0..n).map(|_| bf16(mean + r.normal() * scale / k.sqrt())).collect();
        self.0.push((name.into(), "BF16", shape.to_vec(), bytemuck::cast_slice(&v).to_vec()));
    }

    pub fn f32(&mut self, r: &mut Rng, name: &str, shape: &[usize], scale: f32, mean: f32) {
        let n: usize = shape.iter().product();
        let v: Vec<f32> = (0..n).map(|_| mean + r.normal() * scale).collect();
        self.0.push((name.into(), "F32", shape.to_vec(), bytemuck::cast_slice(&v).to_vec()));
    }

    pub fn i64(&mut self, name: &str, v: &[i64]) {
        self.0.push((name.into(), "I64", vec![v.len()], bytemuck::cast_slice(v).to_vec()));
    }

    pub fn write(&self, path: &Path) {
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

pub const VOCAB: usize = 512;

pub fn model_dir(cfg: serde_json::Value, st: &St) -> tempfile::TempDir {
    let d = tempfile::tempdir().unwrap();
    std::fs::write(d.path().join("config.json"), cfg.to_string()).unwrap();
    byte_tokenizer(&["<|im_end|>"]).save(d.path().join("tokenizer.json"), false).unwrap();
    st.write(&d.path().join("model.safetensors"));
    d
}

pub fn qwen3_like(seed: u64, model_type: &str, extra: &serde_json::Value, zero_kv: bool) -> tempfile::TempDir {
    qwen3_heads(seed, model_type, extra, zero_kv, 4, 2)
}

/// `nh` heads x 64, `nkv` KV heads.
pub fn qwen3_heads(seed: u64, model_type: &str, extra: &serde_json::Value, zero_kv: bool, nh: usize, nkv: usize) -> tempfile::TempDir {
    qwen3_sized(seed, model_type, extra, zero_kv, nh, nkv, 512)
}

/// `f`: the MLP's width.
pub fn qwen3_sized(seed: u64, model_type: &str, extra: &serde_json::Value, zero_kv: bool, nh: usize, nkv: usize, f: usize) -> tempfile::TempDir {
    let (h, hd) = (256, 64);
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

/// Qwen4: a DeltaNet and a QSA layer with MoE.
/// `zero_kv`: zero K channels 100..104 (past the rotary dims) and V channels 7, 9 (KVZ: K rows
/// raw in the overflow pool, escapes in V).
pub fn qwen4_like(zero_kv: bool) -> tempfile::TempDir {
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

/// Muse Glimmer: sandwich norms, gated attention, 3 sliding layers and a full one.
pub fn muse_like() -> tempfile::TempDir {
    muse_with_mlp(768)
}

/// `muse_like` with MLPs of width `f`.
pub fn muse_with_mlp(f: usize) -> tempfile::TempDir {
    let (h, nh, nkv, hd) = (256, 4, 2, 64);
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

/// The fixture drafter cut to the target layers `ids` (hidden 256, vocab 512).
pub fn drafter(ids: &[usize]) -> tempfile::TempDir {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/dflash2_sliding/draft");
    let mut cfg: serde_json::Value = serde_json::from_slice(&std::fs::read(src.join("config.json")).unwrap()).unwrap();
    cfg["dflash_config"]["target_layer_ids"] = json!(ids);
    let w = amafloat_engine::loader::load_raw(&[src.join("model.safetensors")], "").unwrap();
    let mut st = St::default();
    for (name, t) in w {
        let (mut shape, mut v) = (t.shape.clone(), t.bf16().unwrap());
        if name == "fc.weight" {
            v = v.chunks(shape[1]).flat_map(|r| r[..ids.len() * 256].to_vec()).collect();
            shape[1] = ids.len() * 256;
        }
        st.0.push((name, "BF16", shape, v.iter().flat_map(|x| x.to_le_bytes()).collect()));
    }
    model_dir(cfg, &st)
}

/// Qwen3.5: two Gated DeltaNet layers around a gated attention layer, H 256, tied embedding.
pub fn qwen35_like() -> tempfile::TempDir {
    qwen35_with(9, &["linear_attention", "full_attention", "linear_attention"], None)
}

/// SenseNova-Loop: Qwen3.5 layers 1..4 of 5 run twice per token with two mHC streams, YaRN RoPE.
pub fn sensenova_loop_like() -> tempfile::TempDir {
    let types = ["linear_attention", "linear_attention", "full_attention", "linear_attention", "full_attention"];
    qwen35_with(11, &types, Some((1, 4)))
}

/// `looped`: the SenseNova-Loop layer range.
fn qwen35_with(seed: u64, types: &[&str], looped: Option<(usize, usize)>) -> tempfile::TempDir {
    let (h, f, nh, nkv, hd, nk, dk) = (256, 768, 2, 1, 256, 2, 128);
    let mut r = Rng(seed);
    let mut st = St::default();
    let p = "model.language_model";
    st.bf(&mut r, &format!("{p}.embed_tokens.weight"), &[VOCAB, h], 1.0, 0.0);
    st.bf(&mut r, &format!("{p}.norm.weight"), &[h], 0.1, 1.0);
    for (i, ty) in types.iter().enumerate() {
        let l = format!("{p}.layers.{i}");
        for n in ["input_layernorm", "post_attention_layernorm"] {
            st.bf(&mut r, &format!("{l}.{n}.weight"), &[h], 0.1, 1.0);
        }
        if *ty == "full_attention" {
            let x = format!("{l}.self_attn");
            st.bf(&mut r, &format!("{x}.q_proj.weight"), &[nh * 2 * hd, h], 1.0, 0.0);
            st.bf(&mut r, &format!("{x}.k_proj.weight"), &[nkv * hd, h], 1.0, 0.0);
            st.bf(&mut r, &format!("{x}.v_proj.weight"), &[nkv * hd, h], 1.0, 0.0);
            st.bf(&mut r, &format!("{x}.o_proj.weight"), &[h, nh * hd], 1.0, 0.0);
            st.bf(&mut r, &format!("{x}.q_norm.weight"), &[hd], 0.1, 0.0);
            st.bf(&mut r, &format!("{x}.k_norm.weight"), &[hd], 0.1, 0.0);
        } else {
            let x = format!("{l}.linear_attn");
            let cd = 3 * nk * dk;
            st.bf(&mut r, &format!("{x}.in_proj_qkv.weight"), &[cd, h], 1.0, 0.0);
            st.bf(&mut r, &format!("{x}.in_proj_z.weight"), &[nk * dk, h], 1.0, 0.0);
            st.bf(&mut r, &format!("{x}.in_proj_b.weight"), &[nk, h], 1.0, 0.0);
            st.bf(&mut r, &format!("{x}.in_proj_a.weight"), &[nk, h], 1.0, 0.0);
            st.bf(&mut r, &format!("{x}.out_proj.weight"), &[h, nk * dk], 1.0, 0.0);
            st.bf(&mut r, &format!("{x}.conv1d.weight"), &[cd, 1, 4], 0.5, 0.0);
            st.bf(&mut r, &format!("{x}.A_log"), &[nk], 0.5, 0.0);
            st.bf(&mut r, &format!("{x}.dt_bias"), &[nk], 0.5, 0.0);
            st.bf(&mut r, &format!("{x}.norm.weight"), &[dk], 0.1, 1.0);
        }
        st.bf(&mut r, &format!("{l}.mlp.gate_proj.weight"), &[f, h], 1.0, 0.0);
        st.bf(&mut r, &format!("{l}.mlp.up_proj.weight"), &[f, h], 1.0, 0.0);
        st.bf(&mut r, &format!("{l}.mlp.down_proj.weight"), &[h, f], 1.0, 0.0);
        if looped.is_some_and(|(a, b)| (a..b).contains(&i)) {
            for n in ["mhc_attn", "mhc_ffn"] {
                st.f32(&mut r, &format!("{l}.{n}.weight"), &[8, 2 * h], 0.05, 0.0);
                st.f32(&mut r, &format!("{l}.{n}.bias"), &[8], 1.0, 0.0);
            }
        }
    }
    let mut cfg = json!({
        "model_type": "qwen3_5", "tie_word_embeddings": true,
        "text_config": {
            "hidden_size": h, "intermediate_size": f, "num_hidden_layers": types.len(), "num_attention_heads": nh,
            "num_key_value_heads": nkv, "head_dim": hd, "rms_norm_eps": 1e-6, "vocab_size": VOCAB, "layer_types": types,
            "linear_conv_kernel_dim": 4, "linear_key_head_dim": dk, "linear_num_key_heads": nk, "linear_num_value_heads": nk,
            "linear_value_head_dim": dk,
            "rope_parameters": {"rope_type": "default", "rope_theta": 1e7, "partial_rotary_factor": 0.25},
        },
    });
    if let Some((start, end)) = looped {
        // The MTP head (read with --mtp only).
        let l = "mtp.layers.0";
        st.bf(&mut r, "mtp.fc.weight", &[h, 2 * h], 1.0, 0.0);
        for n in ["mtp.pre_fc_norm_embedding", "mtp.pre_fc_norm_hidden", "mtp.norm", "mtp.layers.0.input_layernorm", "mtp.layers.0.post_attention_layernorm"] {
            st.bf(&mut r, &format!("{n}.weight"), &[h], 0.1, 0.0);
        }
        for (n, shape) in [
            ("self_attn.q_proj", [nh * 2 * hd, h]),
            ("self_attn.k_proj", [nkv * hd, h]),
            ("self_attn.v_proj", [nkv * hd, h]),
            ("self_attn.o_proj", [h, nh * hd]),
            ("mlp.gate_proj", [f, h]),
            ("mlp.up_proj", [f, h]),
            ("mlp.down_proj", [h, f]),
        ] {
            st.bf(&mut r, &format!("{l}.{n}.weight"), &shape, 1.0, 0.0);
        }
        for n in ["self_attn.q_norm", "self_attn.k_norm"] {
            st.bf(&mut r, &format!("{l}.{n}.weight"), &[hd], 0.1, 0.0);
        }
        cfg["model_type"] = json!("sensenova_loop");
        cfg["loop_settings"] = json!({"counts": [2], "eval_count": 2, "start": start, "end": end});
        cfg["mhc"] = json!({"start": start, "end": end, "streams": 2, "iterations": 20, "fixed_identity": false, "pre_scale": 1.0});
        cfg["text_config"]["rope_parameters"] = json!({
            // The factor on cos and sin far from 1: without it the logits are visibly off.
            "rope_type": "yarn", "rope_theta": 1e4, "partial_rotary_factor": 0.25, "factor": 4.0,
            "original_max_position_embeddings": 64, "attention_factor": 2.0,
        });
    }
    model_dir(cfg, &st)
}

/// LFM3: a gated short-conv layer, a full and a sliding (window 8, partial rotary) attention
/// layer with output gates; sandwich norms; H 256 (FFN 768: K % 256 == 0 for --hz).
pub fn lfm3_like() -> tempfile::TempDir {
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

/// Gemma 4: sliding and global layers, the last two on shared KV with a double-wide MLP.
pub fn gemma4_like() -> tempfile::TempDir {
    let (mut st, mut r) = (St::default(), Rng(42));
    let p = "model.language_model";
    let (h, f, n) = (256, 512, 5);
    st.bf(&mut r, &format!("{p}.embed_tokens.weight"), &[VOCAB, h], 1., 0.);
    st.bf(&mut r, &format!("{p}.embed_tokens_per_layer.weight"), &[VOCAB, n * h], 1., 0.);
    st.bf(&mut r, &format!("{p}.per_layer_model_projection.weight"), &[n * h, h], 1., 0.);
    for key in ["norm", "per_layer_projection_norm"] {
        st.bf(&mut r, &format!("{p}.{key}.weight"), &[h], 0.1, 1.);
    }
    for i in 0..n {
        let l = format!("{p}.layers.{i}");
        let hd = if i % 2 == 0 { 256 } else { 512 };
        for name in ["input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm", "post_per_layer_input_norm"] {
            st.bf(&mut r, &format!("{l}.{name}.weight"), &[h], 0.1, 1.);
        }
        st.bf(&mut r, &format!("{l}.layer_scalar"), &[1], 0.1, 1.);
        for name in ["q", "k", "v"] {
            if name != "q" && i >= 3 {
                continue;
            }
            st.bf(&mut r, &format!("{l}.self_attn.{name}_proj.weight"), &[hd, h], 1., 0.);
            if name != "v" {
                st.bf(&mut r, &format!("{l}.self_attn.{name}_norm.weight"), &[hd], 0.1, 1.);
            }
        }
        st.bf(&mut r, &format!("{l}.self_attn.o_proj.weight"), &[h, hd], 1., 0.);
        let ff = if i >= 3 { 2 * f } else { f };
        for name in ["gate", "up"] {
            st.bf(&mut r, &format!("{l}.mlp.{name}_proj.weight"), &[ff, h], 1., 0.);
        }
        st.bf(&mut r, &format!("{l}.mlp.down_proj.weight"), &[h, ff], 1., 0.);
        for name in ["per_layer_input_gate", "per_layer_projection"] {
            st.bf(&mut r, &format!("{l}.{name}.weight"), &[h, h], 1., 0.);
        }
    }
    let cfg = serde_json::json!({"model_type":"gemma4","text_config":{
        "model_type":"gemma4_text","hidden_activation":"gelu_pytorch_tanh","hidden_size":h,"intermediate_size":f,
        "num_attention_heads":1,"num_key_value_heads":1,"head_dim":256,"global_head_dim":512,"num_hidden_layers":n,
        "num_kv_shared_layers":2,"use_double_wide_mlp":true,"vocab_size":VOCAB,"sliding_window":8,
        "layer_types":["sliding_attention","full_attention","sliding_attention","full_attention","sliding_attention"],
        "rope_parameters":{"sliding_attention":{"rope_theta":10000.0},"full_attention":{"rope_theta":100000.0}},
        "hidden_size_per_layer_input":256,"final_logit_softcapping":30.0}});
    model_dir(cfg, &st)
}

/// An assistant (`--assistant`) for `gemma4_like`.
pub fn assistant_like() -> tempfile::TempDir {
    let (mut st, mut r) = (St::default(), Rng(7));
    let (h, f, clusters) = (256, 512, 64);
    st.bf(&mut r, "pre_projection.weight", &[h, 2 * h], 1., 0.);
    st.bf(&mut r, "post_projection.weight", &[h, h], 1., 0.);
    st.bf(&mut r, "model.norm.weight", &[h], 0.1, 1.);
    st.bf(&mut r, "model.embed_tokens.weight", &[VOCAB, h], 1., 0.);
    st.bf(&mut r, "masked_embedding.centroids.weight", &[clusters, h], 1., 0.);
    let order: Vec<i64> = (0..VOCAB as i64).map(|i| (i * 37 + 5) % VOCAB as i64).collect();
    st.i64("masked_embedding.token_ordering", &order);
    for i in 0..4 {
        let l = format!("model.layers.{i}");
        let q = if i == 3 { 512 } else { 256 };
        for name in ["input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"] {
            st.bf(&mut r, &format!("{l}.{name}.weight"), &[h], 0.1, 1.);
        }
        st.bf(&mut r, &format!("{l}.layer_scalar"), &[1], 0.1, 1.);
        st.bf(&mut r, &format!("{l}.self_attn.q_proj.weight"), &[q, h], 1., 0.);
        st.bf(&mut r, &format!("{l}.self_attn.q_norm.weight"), &[q], 0.1, 1.);
        st.bf(&mut r, &format!("{l}.self_attn.o_proj.weight"), &[h, q], 1., 0.);
        for name in ["gate", "up"] {
            st.bf(&mut r, &format!("{l}.mlp.{name}_proj.weight"), &[f, h], 1., 0.);
        }
        st.bf(&mut r, &format!("{l}.mlp.down_proj.weight"), &[h, f], 1., 0.);
    }
    let cfg = serde_json::json!({"model_type":"gemma4_assistant","backbone_hidden_size":h,"num_centroids":clusters,
        "centroid_intermediate_top_k":32,"use_ordered_embeddings":true,"text_config":{
        "hidden_size":h,"intermediate_size":f,"num_attention_heads":1,"head_dim":256,"global_head_dim":512,
        "vocab_size":VOCAB,"rms_norm_eps":1e-6,"num_kv_shared_layers":4,
        "layer_types":["sliding_attention","sliding_attention","sliding_attention","full_attention"]}});
    model_dir(cfg, &st)
}

/// Dory 2.0. Input: GDP. Recurrent (2 passes): GDP, attention, MLP. Output: MLP. The GDP shape is the
/// released model's (the kernels are built for it).
pub fn dory_like() -> tempfile::TempDir {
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
