//! Synthetic models for the GPU tests: random BF16 weights, byte tokenizer.
#![allow(dead_code)]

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
