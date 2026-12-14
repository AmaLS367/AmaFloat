//! The Vulkan engines on 2-layer synthetic models (random weights, byte tokenizer) against
//! the CPU references: teacher-forced logits close, greedy argmax equal up to near-ties,
//! BF16 and `--hz` bit-identical. Skipped (passes) without a Vulkan device the engine can use.
#![cfg(feature = "vulkan")]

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
    let (h, f, nh, nkv, hd) = (256, 512, 4, 2, 64);
    let mut r = Rng(1);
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
        st.bf(&mut r, &format!("{p}.self_attn.q_norm.weight"), &[hd], 0.1, 1.0);
        st.bf(&mut r, &format!("{p}.self_attn.k_norm.weight"), &[hd], 0.1, 1.0);
        st.bf(&mut r, &format!("{p}.mlp.gate_proj.weight"), &[f, h], 1.0, 0.0);
        st.bf(&mut r, &format!("{p}.mlp.up_proj.weight"), &[f, h], 1.0, 0.0);
        st.bf(&mut r, &format!("{p}.mlp.down_proj.weight"), &[h, f], 1.0, 0.0);
    }
    let cfg = json!({
        "model_type": "qwen3", "hidden_size": h, "intermediate_size": f, "num_hidden_layers": 2,
        "num_attention_heads": nh, "num_key_value_heads": nkv, "head_dim": hd, "rms_norm_eps": 1e-6,
        "vocab_size": VOCAB, "rope_theta": 1e6, "tie_word_embeddings": true, "max_position_embeddings": 4096,
    });
    model_dir(cfg, &st)
}

/// Qwen4 MoE: a Gated DeltaNet layer with n-gram PLE, then a QSA layer (budget 2 groups of
/// 4, so the selection runs after 12 tokens); 2 streams, 8 experts top 2.
fn qwen4() -> tempfile::TempDir {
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
        backend: Some(Backend::Vulkan),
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

fn check(dir: &Path, steps: usize, max_diff: f32) {
    // The device the engine would pick (or AMAF_VK_DEVICE) must have what it needs.
    match amafloat_gpu::vulkan::Vulkan::new(None) {
        Ok(vk) if vk.ops => {}
        Ok(vk) => return eprintln!("{}: no Vulkan 1.2 features for the engine: skipped", vk.name),
        Err(e) => return eprintln!("no usable Vulkan device ({e:#}): skipped"),
    }
    let prompt: Vec<u32> = b"The lighthouse keeper".iter().map(|&b| b as u32).collect();
    // Reference greedy tokens (CPU).
    let mut cr = runtime::load(&args(dir, Engine::Candle, false)).unwrap().runner;
    let mut toks = vec![cr.feed(&prompt).unwrap()];
    let mut cl = vec![cr.logits().unwrap()];
    while toks.len() < steps {
        let t = cr.next(*toks.last().unwrap()).unwrap();
        cl.push(cr.logits().unwrap());
        toks.push(t);
    }
    let mut vr = runtime::load(&args(dir, Engine::Fast, false)).unwrap().runner;
    let vl = forced(&mut vr, &prompt, &toks);
    // --hz with every routed expert in host-visible memory (Qwen4): the same logits.
    let mut hr = runtime::load(&EngineArgs { expert_vram: Some(0), ..args(dir, Engine::Fast, true) }).unwrap().runner;
    let hl = forced(&mut hr, &prompt, &toks);
    assert!(vl == hl, "BF16 and --hz logits differ");
    let mut worst = 0.0f32;
    for (i, (v, c)) in vl.iter().zip(&cl).enumerate() {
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
