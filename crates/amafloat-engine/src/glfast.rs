//! OpenGL decode engine (`--backend opengl`): OpenGL 4.3 compute, for GPUs with neither Vulkan
//! nor a current CUDA. Llama-like models (Llama, SmolLM2, Mistral, Qwen2/2.5, Qwen3), BF16
//! weights as they are in the model, one dispatch per op (kernels/gl.comp).
//!
//! Unlike the other engines it rounds only the KV cache to BF16, not the activations.
//! A prompt goes through in chunks of `CHUNK` tokens, a matrix read once for several of them.

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};

use amafloat_gpu::gl::{Buffer, Gl, Program};
use anyhow::{Context, Result, bail, ensure};

use crate::Arch;
use crate::llama::{Config, Family, LayerKind};
use crate::loader::RawTensor;
use crate::snapshot::{KvRows, Snapshot};

/// Tokens of a prompt per pass over the layers.
const CHUNK: usize = 32;
/// Shapes of K_GEMV: tokens per workgroup, rows per lane, and how x is read. The fastest on a
/// GF108 (GT 730) for one token and for a prompt.
const SHAPES: [(usize, usize, &str); 2] = [(1, 8, ""), (4, 4, "#define XTEX")];
/// Lanes that share a row: the same in both shapes, so that they add up in the same order and a
/// prompt gives the same bits in chunks as token by token.
const LANES: usize = 8;
/// Weights are split over buffers of about this size.
const PART: usize = 512 << 20;
const NONE: u32 = u32::MAX;

/// BF16 values per texel of the weights.
const TEXEL: usize = 8;

/// A matrix (or several on top of each other) in the weight buffers.
#[derive(Clone, Copy)]
struct Mat {
    part: usize,
    /// First texel, texels per row, rows.
    at: u32,
    k: u32,
    n: u32,
}

struct Layer {
    qkv: Mat,
    o: Mat,
    gate_up: Mat,
    down: Mat,
    kv: Buffer,
    /// Offsets in `state` (floats): norms, q/k/v bias, q and k norms.
    ln1: usize,
    ln2: usize,
    bias: Option<usize>,
    qk_norm: Option<(usize, usize)>,
    window: usize,
    rope: usize,
}

/// K_GEMV doing `rows` rows and `batch` tokens per workgroup.
struct Gemv {
    p: Program,
    rows: usize,
    batch: usize,
}

struct Kernels {
    heads: usize,
    embed: Program,
    one: Gemv,
    many: Gemv,
    norm: Program,
    qk_norm: Program,
    bias: Program,
    swiglu: Program,
    rope: Program,
    attn: Program,
    argmax: Program,
}

/// Offsets (floats) of a token's activations in its row of `state`.
#[derive(Clone, Copy, Default)]
struct Acts {
    x: usize,
    h: usize,
    qkv: usize,
    ao: usize,
    gu: usize,
    m: usize,
    /// Row length.
    stride: usize,
}

pub struct GlModel {
    gl: Gl,
    k: Kernels,
    weights: Vec<Buffer>,
    layers: Vec<Layer>,
    embed: Mat,
    head: Mat,
    final_norm: usize,
    /// Activations of a chunk, then the logits, norms, biases and RoPE tables (f32).
    state: Buffer,
    /// Token ids by position; the argmax writes the next one.
    tokens: Buffer,
    stage: Buffer,
    acts: Acts,
    logits: usize,
    hidden: usize,
    inter: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
    eps: f32,
    vocab: usize,
    ctx: usize,
    pos: usize,
    weight_bytes: usize,
    /// AMAF_GL_PROFILE=1: seconds and dispatches per kernel, each waited for.
    profile: Option<RefCell<BTreeMap<&'static str, (f64, usize)>>>,
}

impl Drop for GlModel {
    fn drop(&mut self) {
        for (name, (s, n)) in self.profile.iter().flat_map(|p| p.take()) {
            eprintln!("{name:8} {:9.1} ms {n:7} dispatches", s * 1e3);
        }
    }
}

/// Places the matrices in the weight buffers before anything is uploaded.
#[derive(Default)]
struct Plan<'a> {
    sizes: Vec<usize>,
    /// (part, byte offset, tensor)
    tensors: Vec<(usize, usize, &'a RawTensor)>,
}

impl<'a> Plan<'a> {
    fn add(&mut self, w: &'a HashMap<String, RawTensor>, names: &[String], rows: usize, cols: usize) -> Result<Mat> {
        let row = cols.div_ceil(TEXEL);
        let bytes = row * rows * 16;
        if self.sizes.last().is_none_or(|&s| s > 0 && s + bytes > PART) {
            self.sizes.push(0);
        }
        let part = self.sizes.len() - 1;
        let mat = Mat { part, at: (self.sizes[part] / 16) as u32, k: row as u32, n: rows as u32 };
        let mut n = 0;
        for name in names {
            let t = w.get(name).with_context(|| format!("no tensor {name}"))?;
            ensure!(t.dtype == "BF16", "--backend opengl: {name} is {}, BF16 weights only", t.dtype);
            ensure!(t.shape.len() == 2 && t.shape[1] == cols, "{name}: shape {:?}, expected {cols} columns", t.shape);
            self.tensors.push((part, self.sizes[part] + n * row * 16, t));
            n += t.shape[0];
        }
        ensure!(n == rows, "{names:?}: {n} rows, expected {rows}");
        self.sizes[part] += bytes;
        Ok(mat)
    }

    fn upload(&self, gl: &Gl) -> Result<Vec<Buffer>> {
        let mut parts = Vec::new();
        for &size in &self.sizes {
            let mut b = gl.alloc(size, false)?;
            gl.texture(&mut b, false)?;
            parts.push(b);
        }
        for &(part, at, t) in &self.tensors {
            let d = t.data()?;
            let (src, dst) = (t.shape[1] * 2, t.shape[1].div_ceil(TEXEL) * 16);
            if src == dst {
                gl.write(&parts[part], at, &d);
            } else {
                let mut v = vec![0u8; t.shape[0] * dst];
                v.chunks_exact_mut(dst).zip(d.chunks_exact(src)).for_each(|(a, b)| a[..src].copy_from_slice(b));
                gl.write(&parts[part], at, &v);
            }
        }
        gl.check("uploading the weights")?;
        Ok(parts)
    }
}

/// Appends `v` to `s`, padded to whole workgroups of vec4s; its offset.
fn push(s: &mut Vec<f32>, v: &[f32]) -> usize {
    let at = s.len();
    s.extend(v);
    s.resize(s.len().next_multiple_of(64), 0.0);
    at
}

impl GlModel {
    pub fn new(arch: &Arch, ctx: Option<usize>, device: Option<usize>, w: &HashMap<String, RawTensor>) -> Result<Self> {
        let Arch::Llama(c) = arch else { bail!("--backend opengl: Llama-like models only (Llama, SmolLM2, Mistral, Qwen2, Qwen3)") };
        supported(c)?;
        let (hidden, inter, hd, vocab) = (c.hidden_size, c.intermediate_size, c.head_dim, c.vocab_size);
        let (nh, nkv, ctx) = (c.num_attention_heads, c.num_key_value_heads, ctx.unwrap_or(crate::DEFAULT_CONTEXT));
        ensure!(ctx > 0, "--ctx 0");
        let gl = Gl::new(device)?;

        // Weights.
        let mut plan = Plan::default();
        let embed = plan.add(w, &["model.embed_tokens.weight".into()], vocab, hidden)?;
        let head = if c.tie_word_embeddings { embed } else { plan.add(w, &["lm_head.weight".into()], vocab, hidden)? };
        let mut mats = Vec::new();
        for i in 0..c.num_hidden_layers {
            let n = |s: &str| format!("model.layers.{i}.{s}.weight");
            mats.push([
                plan.add(w, &["q", "k", "v"].map(|x| n(&format!("self_attn.{x}_proj"))), (nh + 2 * nkv) * hd, hidden)?,
                plan.add(w, &[n("self_attn.o_proj")], hidden, nh * hd)?,
                plan.add(w, &[n("mlp.gate_proj"), n("mlp.up_proj")], 2 * inter, hidden)?,
                plan.add(w, &[n("mlp.down_proj")], hidden, inter)?,
            ]);
        }
        let weight_bytes = plan.sizes.iter().sum();

        // Activations of a chunk of tokens, then the constants.
        let mut acts = Acts::default();
        for (at, n) in [
            (&mut acts.x, hidden),
            (&mut acts.h, hidden),
            (&mut acts.qkv, (nh + 2 * nkv) * hd),
            (&mut acts.ao, nh * hd),
            (&mut acts.gu, 2 * inter),
            (&mut acts.m, inter),
        ] {
            *at = acts.stride;
            // (Inputs are read in whole texels.)
            acts.stride += n.next_multiple_of(64);
        }
        let logits = acts.stride * CHUNK;
        let mut consts = Vec::new();
        let base = logits + vocab.next_multiple_of(64);
        let vec = |name: &str, n: usize| -> Result<Option<Vec<f32>>> {
            let Some(t) = w.get(name) else { return Ok(None) };
            let v = t.f32().with_context(|| name.to_string())?;
            ensure!(v.len() == n, "{name}: {} values, expected {n}", v.len());
            Ok(Some(v))
        };
        let need = |name: &str, n: usize| vec(name, n)?.with_context(|| format!("no tensor {name}"));
        let final_norm = base + push(&mut consts, &need("model.norm.weight", hidden)?);
        let ropes: Vec<usize> = c.ropes.iter().map(|f| base + push(&mut consts, &rope_table(f, ctx))).collect();
        let kv_size = 2 * nkv * ctx * hd * 2;
        ensure!(kv_size <= gl.max_ssbo, "a layer's KV cache ({} MiB) is larger than {} can bind: use a smaller --ctx", kv_size >> 20, gl.name);
        let mut layers = Vec::new();
        for (i, [qkv, o, gate_up, down]) in mats.into_iter().enumerate() {
            let n = |s: &str| format!("model.layers.{i}.{s}");
            let LayerKind::Attn { window, rope } = c.layers[i] else { bail!("--backend opengl: layer {i} is not attention") };
            let bias = match vec(&n("self_attn.q_proj.bias"), nh * hd)? {
                Some(mut b) => {
                    b.extend(need(&n("self_attn.k_proj.bias"), nkv * hd)?);
                    b.extend(need(&n("self_attn.v_proj.bias"), nkv * hd)?);
                    Some(base + push(&mut consts, &b))
                }
                None => None,
            };
            let qk_norm = match vec(&n("self_attn.q_norm.weight"), hd)? {
                Some(q) => Some((base + push(&mut consts, &q), base + push(&mut consts, &need(&n("self_attn.k_norm.weight"), hd)?))),
                None => None,
            };
            layers.push(Layer {
                qkv,
                o,
                gate_up,
                down,
                kv: gl.alloc(kv_size, false)?,
                ln1: base + push(&mut consts, &need(&n("input_layernorm.weight"), hidden)?),
                ln2: base + push(&mut consts, &need(&n("post_attention_layernorm.weight"), hidden)?),
                bias,
                qk_norm,
                window,
                rope: ropes[rope],
            });
        }
        let mut state = gl.alloc((base + consts.len()) * 4, true)?;
        gl.texture(&mut state, true)?;
        ensure!(state.size <= gl.max_ssbo, "{} binds at most {} MiB, the activations need {}", gl.name, gl.max_ssbo >> 20, state.size >> 20);
        gl.write(&state, base * 4, bytemuck::cast_slice(&consts));
        let weights = plan.upload(&gl)?;

        let src = |defs: &str| {
            format!(
                "#version 430\n#define D {hd}u\n#define NH {nh}u\n#define NK {nkv}u\n#define CTX {ctx}u\n#define TS {}u\n{defs}\n{}",
                acts.stride,
                include_str!("../kernels/gl.comp")
            )
        };
        let p = |name: &str, more: &str| gl.program(name, &src(&format!("#define {name}\n{more}")));
        let gemv = |(batch, rows, more): (usize, usize, &str)| -> Result<Gemv> {
            let p = p("K_GEMV", &format!("#define B {batch}u\n#define R {rows}u\n#define T {LANES}u\n{more}"))?;
            Ok(Gemv { p, rows: rows * 32 / LANES, batch })
        };
        // Query heads per workgroup of the attention (more do not fit in registers).
        let heads = (1..=4).rev().find(|q| (nh / nkv).is_multiple_of(*q)).unwrap_or(1);
        let k = Kernels {
            heads,
            embed: p("K_EMBED", "")?,
            one: gemv(SHAPES[0])?,
            many: gemv(SHAPES[1])?,
            norm: p("K_NORM", "")?,
            qk_norm: p("K_QKNORM", "#define K_NORM")?,
            bias: p("K_BIAS", "")?,
            swiglu: p("K_SWIGLU", "")?,
            rope: p("K_ROPE", "")?,
            attn: p("K_ATTN", &format!("#define Q {heads}u"))?,
            argmax: p("K_ARGMAX", "")?,
        };
        let groups = vocab.max(2 * inter).div_ceil(k.one.rows.min(k.many.rows));
        ensure!(groups <= gl.max_groups(), "{} runs at most {} workgroups, the largest matrix needs {groups}", gl.name, gl.max_groups());
        let (tokens, stage) = (gl.alloc((ctx + 1) * 4, true)?, gl.stage(vocab * 4)?);
        Ok(Self {
            gl,
            k,
            weights,
            layers,
            embed,
            head,
            final_norm,
            state,
            tokens,
            stage,
            acts,
            logits,
            hidden,
            inter,
            nh,
            nkv,
            hd,
            eps: c.rms_norm_eps as f32,
            vocab,
            ctx,
            pos: 0,
            weight_bytes,
            profile: std::env::var("AMAF_GL_PROFILE").is_ok_and(|v| v != "0").then(Default::default),
        })
    }

    fn op(&self, name: &'static str, p: &Program, u: &[u32], x: u32, y: u32) {
        let Some(prof) = &self.profile else { return self.gl.run(p, u, x, y) };
        self.gl.finish();
        let t = std::time::Instant::now();
        self.gl.run(p, u, x, y);
        self.gl.finish();
        let mut prof = prof.borrow_mut();
        let e = prof.entry(name).or_default();
        *e = (e.0 + t.elapsed().as_secs_f64(), e.1 + 1);
    }

    /// `y = m x (+ residual)` for tokens `t .. t + n`; offsets in a token's row.
    fn gemv(&self, m: &Mat, x: usize, y: usize, residual: Option<usize>, n: usize) {
        self.gl.bind_texture(0, &self.weights[m.part]);
        let u = [m.at, m.k, (x / 4) as u32, y as u32, residual.map_or(NONE, |r| r as u32), m.n];
        let (name, g) = if n == 1 { ("gemv", &self.k.one) } else { ("gemv x4", &self.k.many) };
        self.op(name, &g.p, &u, (m.n as usize).div_ceil(g.rows) as u32, n.div_ceil(g.batch) as u32);
    }

    /// Run the tokens at `pos .. pos + n` (their ids are in `tokens`); `head`: and choose the next.
    fn run(&self, n: usize, head: bool) -> Result<()> {
        let (gl, k, a, pos) = (&self.gl, &self.k, &self.acts, self.pos as u32);
        let (y, v4) = (n as u32, |i: usize| (i / 4) as u32);
        let (h4, eps) = (self.hidden.div_ceil(4) as u32, self.eps.to_bits());
        gl.bind();
        gl.bind_storage(0, &self.state);
        gl.bind_storage(1, &self.state);
        gl.bind_storage(3, &self.tokens);
        gl.bind_texture(1, &self.state);
        gl.bind_texture(0, &self.weights[self.embed.part]);
        self.op("embed", &k.embed, &[self.embed.at, self.embed.k, a.x as u32, pos], 1, y);
        for l in &self.layers {
            gl.bind_storage(2, &l.kv);
            self.op("norm", &k.norm, &[v4(a.x), v4(l.ln1), a.h as u32, h4, eps], 1, y);
            self.gemv(&l.qkv, a.h, a.qkv, None, n);
            if let Some(b) = l.bias {
                self.op("bias", &k.bias, &[v4(a.qkv), v4(b), l.qkv.n / 4], l.qkv.n.div_ceil(128), y);
            }
            if let Some((qn, kn)) = l.qk_norm {
                self.op("qk_norm", &k.qk_norm, &[v4(a.qkv), v4(qn), a.qkv as u32, v4(self.hd), eps, v4(kn)], (self.nh + self.nkv) as u32, y);
            }
            self.op("rope", &k.rope, &[v4(a.qkv), v4(l.rope), pos], ((self.nh + self.nkv) * self.hd / 16).div_ceil(32) as u32, y);
            let scale = (1.0 / (self.hd as f32).sqrt()).to_bits();
            self.op("attn", &k.attn, &[v4(a.qkv), a.ao as u32, pos, l.window as u32, scale], (self.nh / k.heads) as u32, y);
            self.gemv(&l.o, a.ao, a.x, Some(a.x), n);
            self.op("norm", &k.norm, &[v4(a.x), v4(l.ln2), a.h as u32, h4, eps], 1, y);
            self.gemv(&l.gate_up, a.h, a.gu, None, n);
            let f4 = self.inter.div_ceil(4) as u32;
            self.op("swiglu", &k.swiglu, &[v4(a.gu), v4(a.gu + self.inter), a.m as u32, f4], f4.div_ceil(32), y);
            self.gemv(&l.down, a.m, a.x, Some(a.x), n);
        }
        if head {
            let t = (n - 1) * a.stride;
            self.op("norm", &k.norm, &[v4(a.x + t), v4(self.final_norm), (a.h + t) as u32, h4, eps], 1, 1);
            self.gemv(&self.head, a.h + t, self.logits, None, 1);
            self.op("argmax", &k.argmax, &[v4(self.logits), self.vocab as u32, pos + n as u32], 1, 1);
        }
        gl.check("decoding")
    }

    fn next_token(&self) -> Result<u32> {
        let mut b = [0u8; 4];
        self.gl.read_staged(&self.tokens, self.pos * 4, &self.stage, &mut b);
        self.gl.check("reading the token")?;
        let t = u32::from_le_bytes(b);
        ensure!((t as usize) < self.vocab, "OpenGL: the GPU returned token {t}");
        Ok(t)
    }

    /// Feed tokens; the greedy next one.
    pub fn feed(&mut self, ids: &[u32]) -> Result<u32> {
        ensure!(!ids.is_empty(), "empty feed");
        ensure!(self.pos + ids.len() <= self.ctx, "context full ({} positions)", self.ctx);
        ensure!(ids.iter().all(|&t| (t as usize) < self.vocab), "token id past the vocabulary");
        self.gl.write(&self.tokens, self.pos * 4, bytemuck::cast_slice(ids));
        let mut left = ids.len();
        while left > 0 {
            let n = left.min(CHUNK);
            left -= n;
            self.run(n, left == 0)?;
            self.pos += n;
            if left > 0 {
                // (A desktop may be waiting for the same GPU.)
                self.gl.finish();
            }
        }
        self.next_token()
    }

    /// Feed the token the last call returned.
    pub fn step(&mut self) -> Result<u32> {
        ensure!(self.pos > 0, "no step yet");
        ensure!(self.pos < self.ctx, "context full ({} positions)", self.ctx);
        self.run(1, true)?;
        self.pos += 1;
        self.next_token()
    }

    pub fn logits(&self) -> Result<Vec<f32>> {
        let mut v = vec![0f32; self.vocab];
        self.gl.read_staged(&self.state, self.logits * 4, &self.stage, bytemuck::cast_slice_mut(&mut v));
        self.gl.check("reading the logits")?;
        Ok(v)
    }

    pub fn reset(&mut self) {
        self.pos = 0;
    }

    pub fn rewind(&mut self, p: usize) -> Result<()> {
        ensure!(p <= self.pos, "rewind forward");
        self.pos = p;
        Ok(())
    }

    /// Byte offsets of each head's rows in a layer's cache, K then V.
    fn kv_heads(&self) -> impl Iterator<Item = usize> + use<> {
        let row = self.ctx * self.hd * 2;
        (0..2 * self.nkv).map(move |h| h * row)
    }

    pub fn save(&self) -> Result<Snapshot> {
        let (n, mut kv) = (self.pos * self.hd, Vec::new());
        for l in &self.layers {
            let mut data = vec![0u16; 2 * self.nkv * n];
            for (at, row) in self.kv_heads().zip(data.chunks_exact_mut(n.max(1))) {
                self.gl.read(&l.kv, at, bytemuck::cast_slice_mut(row));
            }
            let v = data.split_off(self.nkv * n);
            kv.extend([data, v].map(|data| KvRows { hd: self.hd, data }));
        }
        self.gl.check("saving the KV cache")?;
        Ok(Snapshot::new(self.pos, kv, Vec::new()))
    }

    pub fn restore(&mut self, s: &Snapshot) -> Result<()> {
        let r = s.reader();
        ensure!(r.len() == (2 * self.layers.len(), 0) && s.pos <= self.ctx, "snapshot of another model");
        let n = s.pos * self.hd;
        for (i, l) in self.layers.iter().enumerate() {
            let (k, v) = (r.kv(2 * i)?, r.kv(2 * i + 1)?);
            ensure!(k.len() == self.nkv * n && v.len() == k.len(), "snapshot of another model");
            for (at, row) in self.kv_heads().zip(k.chunks_exact(n.max(1)).chain(v.chunks_exact(n.max(1)))) {
                self.gl.write(&l.kv, at, bytemuck::cast_slice(row));
            }
        }
        self.gl.check("restoring the KV cache")?;
        self.pos = s.pos;
        Ok(())
    }

    pub fn sync(&self) {
        self.gl.finish();
    }
    pub fn context(&self) -> usize {
        self.ctx
    }
    pub fn weight_bytes(&self) -> usize {
        self.weight_bytes
    }
    pub fn kv_bytes(&self) -> usize {
        self.layers.iter().map(|l| l.kv.size).sum()
    }
    pub fn device_name(&self) -> &str {
        &self.gl.name
    }
}

/// [ctx][cos of each pair | sin of each pair]
fn rope_table(inv_freq: &[f32], ctx: usize) -> Vec<f32> {
    let angles = |p: usize| inv_freq.iter().map(move |f| p as f32 * f);
    (0..ctx).flat_map(|p| angles(p).map(f32::cos).chain(angles(p).map(f32::sin))).collect()
}

/// The configurations the kernels cover.
fn supported(c: &Config) -> Result<()> {
    let no = |what: &str| format!("--backend opengl: {} {what} not supported yet", c.model_type);
    ensure!(c.family == Family::Llama && !c.fused && c.rope_dim == 0 && !c.rows_input, no("models are"));
    ensure!(c.loops == 1 && c.norm_groups == 1, no("loops / grouped norms are"));
    let (nh, nkv, hd) = (c.num_attention_heads, c.num_key_value_heads, c.head_dim);
    ensure!(matches!(hd, 32 | 64 | 96 | 128 | 256), no(&format!("with head_dim {hd} is")));
    ensure!(nkv > 0 && nh % nkv == 0, "num_attention_heads must be a multiple of num_key_value_heads");
    ensure!(c.intermediate_size.is_multiple_of(4) && c.hidden_size.is_multiple_of(4), no("with sizes not divisible by 4 is"));
    Ok(())
}
