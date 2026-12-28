//! The Gemma 4 assistant (`--assistant`, google/gemma-4-*-it-assistant): a 4-layer draft model
//! of width 256 for speculative decoding. It has no KV cache: its layers attend to the target's
//! last sliding and last global one. A pass takes the last token's (target) embedding and the
//! target's hidden state before it, and gives a token and the hidden state for the next pass. All
//! drafts of a round stand at the last token's position, as in the reference (transformers
//! `SinglePositionMultiTokenCandidateGenerator`).
//!
//! The lm_head scores 32 of 2048 token clusters. Kernels: kernels/assist.cu.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use cudarc::driver::{CudaContext, CudaFunction, CudaSlice, CudaStream, DevicePtr, LaunchConfig, PushKernelArg, sys as cu};

use crate::fast::load_ptx;
use crate::loader::{self, RawTensor};

const PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/assist.ptx"));
/// Most drafts of a round.
pub const MAX_DRAFTS: usize = 16;
/// assist.cu HEAD_KEYS, TOP.
const PART_KEYS: usize = 512;
const TOP: usize = 32;

/// One of the target's KV caches: BF16 `[kv heads][rows][hd]`, position p in row p % rows.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Kv {
    pub k: u64,
    pub v: u64,
    pub heads: usize,
    pub hd: usize,
    pub rows: usize,
    /// 0: every position.
    pub window: usize,
    pub inv_freq: u64,
}

/// What the assistant reads of the target; the addresses live as long as the target.
pub(crate) struct Target {
    pub hidden: usize,
    pub vocab: usize,
    pub ctx: usize,
    pub eps: f32,
    /// f32 weight of the final norm.
    pub final_norm: u64,
    pub embed_scale: f32,
    pub embed: Embed,
    pub sliding: Kv,
    pub global: Kv,
}

/// The target's embedding, rows of `k` values (the first `hidden` count).
pub(crate) enum Embed {
    Bf16 {
        w: u64,
        k: usize,
    },
    /// Compressed: `hz_embed` of the target's megakernel build.
    Hz {
        desc: u64,
        k: usize,
        f: CudaFunction,
    },
}

struct Layer {
    global: bool,
    ln1: CudaSlice<u16>,
    ln2: CudaSlice<u16>,
    post1: CudaSlice<u16>,
    post2: CudaSlice<u16>,
    q: CudaSlice<u16>,
    qn: CudaSlice<u16>,
    o: CudaSlice<u16>,
    gate_up: CudaSlice<u16>,
    down: CudaSlice<u16>,
    scale: f32,
}

struct Kernels {
    lin: CudaFunction,
    input: CudaFunction,
    res: CudaFunction,
    norm: CudaFunction,
    attn: CudaFunction,
    merge: CudaFunction,
    top: CudaFunction,
    score: CudaFunction,
    pick: CudaFunction,
    row: CudaFunction,
}

/// Scratch of a pass (f32 unless named otherwise).
struct Bufs {
    tok: CudaSlice<u32>,
    out: CudaSlice<u32>,
    row: CudaSlice<u16>,
    x: CudaSlice<f32>,
    h: CudaSlice<f32>,
    q: CudaSlice<f32>,
    part: CudaSlice<f32>,
    att: CudaSlice<f32>,
    o: CudaSlice<f32>,
    gu: CudaSlice<f32>,
    last: CudaSlice<f32>,
    /// The hidden state for the next pass, in the target's width.
    next: CudaSlice<f32>,
    cent: CudaSlice<f32>,
    top: CudaSlice<i32>,
    /// as_score's `Best` per cluster, 4 words each.
    best: CudaSlice<u32>,
}

pub struct Assistant {
    s: Arc<CudaStream>,
    f: Kernels,
    t: Target,
    c: Config,
    layers: Vec<Layer>,
    norm: CudaSlice<u16>,
    pre: CudaSlice<u16>,
    post: CudaSlice<u16>,
    centroids: CudaSlice<u16>,
    /// The lm_head's rows, cluster by cluster, and their token ids.
    head: CudaSlice<u16>,
    ids: CudaSlice<u32>,
    b: Bufs,
    grid: u32,
}

#[derive(Clone, Debug)]
struct Config {
    hidden: usize,
    backbone: usize,
    inter: usize,
    heads: usize,
    /// Head dims of sliding and global layers.
    hd: [usize; 2],
    vocab: usize,
    clusters: usize,
    eps: f32,
    /// Per layer: global attention.
    global: Vec<bool>,
}

impl Config {
    fn from_file(path: &Path) -> Result<Self> {
        let v: serde_json::Value = serde_json::from_slice(&std::fs::read(path).with_context(|| format!("reading {}", path.display()))?)?;
        ensure!(v["model_type"] == "gemma4_assistant", "{}: not a Gemma 4 assistant (model_type)", path.display());
        let t = &v["text_config"];
        let us = |v: &serde_json::Value, k: &str| v[k].as_u64().map(|x| x as usize).with_context(|| format!("{}: no {k}", path.display()));
        let kinds = t["layer_types"].as_array().context("no layer_types")?;
        let c = Self {
            hidden: us(t, "hidden_size")?,
            backbone: us(&v, "backbone_hidden_size")?,
            inter: us(t, "intermediate_size")?,
            heads: us(t, "num_attention_heads")?,
            hd: [us(t, "head_dim")?, us(t, "global_head_dim")?],
            vocab: us(t, "vocab_size")?,
            clusters: us(&v, "num_centroids")?,
            eps: t["rms_norm_eps"].as_f64().context("no rms_norm_eps")? as f32,
            global: kinds.iter().map(|k| k == "full_attention").collect(),
        };
        ensure!(v["use_ordered_embeddings"] == true, "assistant without ordered embeddings: not supported");
        ensure!(us(&v, "centroid_intermediate_top_k")? == TOP, "assistant: centroid_intermediate_top_k is not {TOP}");
        ensure!(t["num_kv_shared_layers"].as_u64() == Some(c.global.len() as u64), "assistant with KV caches of its own: not supported");
        ensure!(c.clusters > 0 && c.vocab.is_multiple_of(c.clusters), "assistant: {} tokens in {} clusters", c.vocab, c.clusters);
        // The kernels take whole rows of 256 values.
        for k in [c.hidden, 2 * c.backbone, c.inter, c.heads * c.hd[0], c.heads * c.hd[1]] {
            ensure!(k > 0 && k.is_multiple_of(256), "assistant: a matrix of {k} columns");
        }
        ensure!(c.hd.iter().all(|h| [256, 512].contains(h)), "assistant: head dims {:?}", c.hd);
        Ok(c)
    }
}

fn ptr<T>(x: &CudaSlice<T>, s: &CudaStream) -> u64 {
    x.device_ptr(s).0
}

impl Assistant {
    pub(crate) fn load(ctx: &Arc<CudaContext>, s: &Arc<CudaStream>, dir: &Path, t: Target) -> Result<Self> {
        let c = Config::from_file(&dir.join("config.json"))?;
        ensure!(c.backbone == t.hidden, "the assistant is for a model of width {}, this one has {}", c.backbone, t.hidden);
        ensure!(c.vocab == t.vocab, "the assistant has {} tokens, the model {}", c.vocab, t.vocab);
        for (hd, kv) in [(c.hd[0], &t.sliding), (c.hd[1], &t.global)] {
            ensure!(kv.hd == hd && c.heads.is_multiple_of(kv.heads), "the assistant's heads ({} x {hd}) do not fit the model's KV cache {kv:?}", c.heads);
        }
        let w: HashMap<String, RawTensor> = loader::load_raw(&amafloat_core::safetensors::find_files(dir)?, "")?;
        let bf = |name: &str, n: usize| -> Result<Vec<u16>> {
            let v = w.get(name).with_context(|| format!("assistant: no {name}"))?.bf16().with_context(|| name.to_string())?;
            ensure!(v.len() == n, "assistant: {name} has {} values, expected {n}", v.len());
            Ok(v)
        };
        let up = |name: &str, n: usize| -> Result<CudaSlice<u16>> { Ok(s.clone_htod(&bf(name, n)?)?) };
        let h = c.hidden;
        let mut layers = Vec::new();
        for (l, &global) in c.global.iter().enumerate() {
            let p = format!("model.layers.{l}");
            let hd = c.hd[global as usize];
            let mut gate_up = bf(&format!("{p}.mlp.gate_proj.weight"), c.inter * h)?;
            gate_up.extend(bf(&format!("{p}.mlp.up_proj.weight"), c.inter * h)?);
            layers.push(Layer {
                global,
                ln1: up(&format!("{p}.input_layernorm.weight"), h)?,
                ln2: up(&format!("{p}.pre_feedforward_layernorm.weight"), h)?,
                post1: up(&format!("{p}.post_attention_layernorm.weight"), h)?,
                post2: up(&format!("{p}.post_feedforward_layernorm.weight"), h)?,
                q: up(&format!("{p}.self_attn.q_proj.weight"), c.heads * hd * h)?,
                qn: up(&format!("{p}.self_attn.q_norm.weight"), hd)?,
                o: up(&format!("{p}.self_attn.o_proj.weight"), h * c.heads * hd)?,
                gate_up: s.clone_htod(&gate_up)?,
                down: up(&format!("{p}.mlp.down_proj.weight"), h * c.inter)?,
                scale: f32::from_bits((bf(&format!("{p}.layer_scalar"), 1)?[0] as u32) << 16),
            });
        }
        let ord = w.get("masked_embedding.token_ordering").context("assistant: no masked_embedding.token_ordering")?;
        let od = ord.data()?;
        ensure!(ord.dtype == "I64" && od.len() == c.vocab * 8, "assistant: token_ordering is {} of {} bytes", ord.dtype, od.len());
        let ids: Vec<u32> = od.as_chunks::<8>().0.iter().map(|b| i64::from_le_bytes(*b).clamp(0, u32::MAX as i64) as u32).collect();
        ensure!(ids.iter().all(|&i| (i as usize) < c.vocab), "assistant: token_ordering names tokens past the vocabulary");
        let e = bf("model.embed_tokens.weight", c.vocab * h)?;
        let head: Vec<u16> = ids.iter().flat_map(|&i| &e[i as usize * h..(i as usize + 1) * h]).copied().collect();
        drop(e);

        let m = load_ptx(ctx, PTX)?;
        let widest = [2 * c.backbone, h, c.inter, c.heads * c.hd[0], c.heads * c.hd[1]].into_iter().max().unwrap();
        let load = |n: &str, smem: usize| -> Result<CudaFunction> {
            let f = m.load_function(n)?;
            f.set_attribute(cu::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem as i32)?;
            Ok(f)
        };
        let f = Kernels {
            lin: load("as_lin", widest * 4)?,
            input: load("as_input", 0)?,
            res: load("as_res", 0)?,
            norm: load("as_norm", 0)?,
            attn: load("as_attn", 0)?,
            merge: load("as_merge", 0)?,
            top: load("as_top", 0)?,
            score: load("as_score", h * 4)?,
            pick: load("as_pick", 0)?,
            row: load("as_row", 0)?,
        };
        let parts = t.ctx.div_ceil(PART_KEYS) + 1;
        let (hd, k) = (
            c.hd[0].max(c.hd[1]),
            match t.embed {
                Embed::Bf16 { k, .. } | Embed::Hz { k, .. } => k,
            },
        );
        let b = Bufs {
            tok: s.alloc_zeros(1)?,
            out: s.alloc_zeros(2 * MAX_DRAFTS)?,
            row: s.alloc_zeros(k)?,
            x: s.alloc_zeros(2 * c.backbone)?,
            h: s.alloc_zeros(h)?,
            q: s.alloc_zeros(c.heads * hd)?,
            part: s.alloc_zeros(c.heads * parts * (hd + 2))?,
            att: s.alloc_zeros(c.heads * hd)?,
            o: s.alloc_zeros(h)?,
            gu: s.alloc_zeros(2 * c.inter)?,
            last: s.alloc_zeros(h)?,
            next: s.alloc_zeros(c.backbone)?,
            cent: s.alloc_zeros(c.clusters)?,
            top: s.alloc_zeros(TOP)?,
            best: s.alloc_zeros(4 * TOP)?,
        };
        let sms = ctx.attribute(cu::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)? as u32;
        Ok(Self {
            f,
            t,
            layers,
            norm: up("model.norm.weight", h)?,
            pre: up("pre_projection.weight", h * 2 * c.backbone)?,
            post: up("post_projection.weight", c.backbone * h)?,
            centroids: up("masked_embedding.centroids.weight", c.clusters * h)?,
            head: s.clone_htod(&head)?,
            ids: s.clone_htod(&ids)?,
            b,
            grid: sms * 2,
            s: s.clone(),
            c,
        })
    }

    /// y = W x for `n` rows of `k`; the input normed by `norm` (0: as it is), or GeGLU.
    fn lin(&self, w: &CudaSlice<u16>, n: usize, k: usize, x: &CudaSlice<f32>, norm: u64, geglu: bool, y: &CudaSlice<f32>) -> Result<()> {
        let s = &self.s;
        let (w, x, y, n, k, g) = (ptr(w, s), ptr(x, s), ptr(y, s), n as i32, k as i32, geglu as i32);
        let cfg = LaunchConfig { grid_dim: (self.grid.min((n as u32).div_ceil(8)), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: k as u32 * 4 };
        // SAFETY: as_lin(W, n, k, x, norm, eps, geglu, y); sizes checked at load.
        unsafe { s.launch_builder(&self.f.lin).arg(&w).arg(&n).arg(&k).arg(&x).arg(&norm).arg(&self.c.eps).arg(&g).arg(&y).launch(cfg)? };
        Ok(())
    }

    fn residual(&self, norm: &CudaSlice<u16>, scale: f32) -> Result<()> {
        let s = &self.s;
        let (h, o, w, n) = (ptr(&self.b.h, s), ptr(&self.b.o, s), ptr(norm, s), self.c.hidden as i32);
        // SAFETY: as_res(h, o, norm, eps, scale, n), all of n values.
        unsafe { s.launch_builder(&self.f.res).arg(&h).arg(&o).arg(&w).arg(&self.c.eps).arg(&scale).arg(&n).launch(ONE)? };
        Ok(())
    }

    /// Drafts `from .. n` after `prev`, the token at `pos`, with their probabilities: the target
    /// has read `pos` tokens, and `hidden` (BF16, on the device) is its last hidden state before
    /// the final norm. `from` > 0 goes on after the previous call's `from` drafts.
    pub(crate) fn drafts(&mut self, prev: u32, pos: usize, hidden: u64, from: usize, n: usize) -> Result<Vec<(u32, f32)>> {
        let n = n.min(MAX_DRAFTS);
        if n <= from || pos == 0 || pos >= self.t.ctx {
            return Ok(Vec::new());
        }
        let s = self.s.clone();
        if from == 0 {
            s.memcpy_htod(&[prev], &mut self.b.tok)?;
        }
        let (b, c, t) = (&self.b, &self.c, &self.t);
        let (tok, row) = (ptr(&b.tok, &s), ptr(&b.row, &s));
        let (h, eps, zero) = (c.hidden, c.eps, 0u64);
        for i in from..n {
            if i > 0 {
                self.lin(&self.post, c.backbone, h, &b.last, 0, false, &b.next)?;
            }
            // SAFETY (all launches): the kernels' arguments in order; buffers sized in `load`.
            match &t.embed {
                Embed::Bf16 { w, k } => {
                    let ki = *k as i32;
                    let cfg = LaunchConfig { grid_dim: ((*k as u32).div_ceil(256), 1, 1), ..ONE };
                    unsafe { s.launch_builder(&self.f.row).arg(w).arg(&tok).arg(&ki).arg(&row).launch(cfg)? };
                }
                Embed::Hz { desc, k, f } => {
                    let ki = *k as i32;
                    let cfg = LaunchConfig { shared_mem_bytes: crate::fast::hz_row_smem(*k), ..ONE };
                    unsafe { s.launch_builder(f).arg(desc).arg(&ki).arg(&tok).arg(&row).launch(cfg)? };
                }
            }
            let (x, next, bn) = (ptr(&b.x, &s), ptr(&b.next, &s), c.backbone as i32);
            let (hf, hb, fnorm) = if i == 0 { (zero, hidden, t.final_norm) } else { (next, zero, zero) };
            unsafe { s.launch_builder(&self.f.input).arg(&row).arg(&t.embed_scale).arg(&hf).arg(&hb).arg(&fnorm).arg(&t.eps).arg(&bn).arg(&x).launch(ONE)? };
            self.lin(&self.pre, h, 2 * c.backbone, &b.x, 0, false, &b.h)?;
            for l in &self.layers {
                let (hd, kv) = (c.hd[l.global as usize], if l.global { &t.global } else { &t.sliding });
                let nq = c.heads * hd;
                self.lin(&l.q, nq, h, &b.h, ptr(&l.ln1, &s), false, &b.q)?;
                // Keys before `pos` (its own is not there yet) within the window.
                let j0 = if kv.window > 0 { (pos + 1).saturating_sub(kv.window) } else { 0 };
                let parts = (pos - j0).div_ceil(PART_KEYS);
                let (q, qn, part, att) = (ptr(&b.q, &s), ptr(&l.qn, &s), ptr(&b.part, &s), ptr(&b.att, &s));
                let (nkv, hdi, rows, p, j0, j1, np) = (kv.heads as i32, hd as i32, kv.rows as i32, pos as i32, j0 as i32, pos as i32, parts as i32);
                let cfg = LaunchConfig { grid_dim: (c.heads as u32, parts as u32, 1), ..ONE };
                unsafe {
                    s.launch_builder(&self.f.attn)
                        .arg(&q)
                        .arg(&qn)
                        .arg(&eps)
                        .arg(&kv.inv_freq)
                        .arg(&kv.k)
                        .arg(&kv.v)
                        .arg(&nkv)
                        .arg(&hdi)
                        .arg(&rows)
                        .arg(&p)
                        .arg(&j0)
                        .arg(&j1)
                        .arg(&part)
                        .launch(cfg)?
                };
                let cfg = LaunchConfig { grid_dim: (c.heads as u32, 1, 1), ..ONE };
                unsafe { s.launch_builder(&self.f.merge).arg(&part).arg(&np).arg(&hdi).arg(&att).launch(cfg)? };
                self.lin(&l.o, h, nq, &b.att, 0, false, &b.o)?;
                self.residual(&l.post1, 1.0)?;
                self.lin(&l.gate_up, 2 * c.inter, h, &b.h, ptr(&l.ln2, &s), false, &b.gu)?;
                self.lin(&l.down, h, c.inter, &b.gu, 0, true, &b.o)?;
                self.residual(&l.post2, l.scale)?;
            }
            let (hp, nm, last, hi) = (ptr(&b.h, &s), ptr(&self.norm, &s), ptr(&b.last, &s), h as i32);
            unsafe { s.launch_builder(&self.f.norm).arg(&hp).arg(&nm).arg(&eps).arg(&hi).arg(&last).launch(ONE)? };
            self.lin(&self.centroids, c.clusters, h, &b.last, 0, false, &b.cent)?;
            let (cent, nc, top, best) = (ptr(&b.cent, &s), c.clusters as i32, ptr(&b.top, &s), ptr(&b.best, &s));
            unsafe { s.launch_builder(&self.f.top).arg(&cent).arg(&nc).arg(&top).launch(ONE)? };
            let (head, ids, per) = (ptr(&self.head, &s), ptr(&self.ids, &s), (c.vocab / c.clusters) as i32);
            let cfg = LaunchConfig { grid_dim: (TOP as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: hi as u32 * 4 };
            unsafe { s.launch_builder(&self.f.score).arg(&head).arg(&ids).arg(&top).arg(&per).arg(&hi).arg(&last).arg(&best).launch(cfg)? };
            let out = ptr(&b.out, &s) + 8 * i as u64;
            let cfg = LaunchConfig { block_dim: (32, 1, 1), ..ONE };
            unsafe { s.launch_builder(&self.f.pick).arg(&best).arg(&tok).arg(&out).launch(cfg)? };
        }
        let out = s.clone_dtoh(&b.out.slice(2 * from..2 * n))?;
        Ok(out.as_chunks::<2>().0.iter().map(|&[t, p]| (t, f32::from_bits(p))).collect())
    }
}

/// One block of 256 threads.
const ONE: LaunchConfig = LaunchConfig { grid_dim: (1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
