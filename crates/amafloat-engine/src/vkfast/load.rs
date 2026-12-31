//! Loading model weights into Vulkan buffers and initializing `VkModel`.
use super::*;

impl VkModel {
    /// `kvz`: lossless compressed KV caches (ops.comp KVZ builds; kvz.cuh format).
    pub fn new(arch: &Arch, hz: bool, kvz: bool, ctx: Option<usize>, api: Api, device: Option<usize>, w: &HashMap<String, RawTensor>) -> Result<Self> {
        Self::on(Rc::new(Gpu::new(api, device)?), arch, hz, kvz, ctx, w)
    }

    /// As `new`, on a device shared with others.
    pub fn on(vk: Rc<Gpu>, arch: &Arch, hz: bool, kvz: bool, ctx: Option<usize>, w: &HashMap<String, RawTensor>) -> Result<Self> {
        let api = vk.api;
        ensure!(vk.ops, "{}: the {} engine needs bufferDeviceAddress, scalarBlockLayout and 16-bit storage (Vulkan 1.2) / Metal 3", vk.name, vk.api.name());
        match arch {
            Arch::Llama(c) if matches!(c.family, Family::Llama | Family::Lfm3 | Family::Muse) => Self::new_llama(vk, c, hz, kvz, ctx, w),
            Arch::Llama(c) if c.family == Family::Gemma4 => Self::new_gemma(vk, c, hz, kvz, ctx, w),
            Arch::Qwen35 { cfg, tied } => Self::new_q35(vk, cfg, *tied, hz, kvz, ctx, w),
            Arch::Llama(c) => bail!("--backend {}: {} is not supported yet", api.name(), c.model_type),
            Arch::Qwen4(_) => bail!("--backend {}: qwen4_moe is not supported yet", api.name()),
            Arch::Dory(_) => bail!("--backend {}: dory2 is not supported yet", api.name()),
        }
    }

    /// Llama-like models (Nanbeige loops included), LFM3 and Muse Glimmer.
    pub(super) fn new_llama(vk: Rc<Gpu>, c: &crate::llama::Config, hz: bool, kvz: bool, ctx: Option<usize>, w: &HashMap<String, RawTensor>) -> Result<Self> {
        let (nh, nkv, hd) = (c.num_attention_heads, c.num_key_value_heads, c.head_dim);
        let lfm = c.family == Family::Lfm3;
        let muse = c.muse.as_ref();
        if let Some(m) = muse {
            ensure!(m.softcap.fract() == 0.0 && m.softcap > 0.0, "final_logit_softcapping must be a positive integer");
        }
        let pre = if muse.is_some() { "model.language_model" } else { "model" };
        ensure!(matches!(hd, 64 | 96 | 128 | 256), "attention needs head_dim 64, 96, 128 or 256 (got {hd})");
        ensure!(nh % nkv == 0, "num_attention_heads must be a multiple of num_key_value_heads");
        ensure!(c.hidden_size.is_multiple_of(8) && c.intermediate_size.is_multiple_of(8), "dims must be multiples of 8");
        ensure!((1..=8).contains(&c.norm_groups) && c.hidden_size.is_multiple_of(8 * c.norm_groups), "RMSNorm groups: 1..=8");
        let ctx = ctx.unwrap_or(DEFAULT_CONTEXT);
        let (h, inter, q) = (c.hidden_size, c.intermediate_size, nh * hd);
        let kpad = [h, inter, q].iter().any(|k| k % 256 != 0);
        let p = |k: usize| if hz { k.next_multiple_of(256) } else { k };
        let d = Dims {
            q35: false,
            rd: hd,
            nvh: 0,
            nkh: 0,
            hidden: h,
            hp: p(h),
            ip: p(inter),
            nh,
            nkv,
            hd,
            qp: p(q),
            eps: c.rms_norm_eps as f32,
            vocab: c.vocab_size,
            ctx,
            kpad,
            norm_once: c.norm_once,
            norm_groups: c.norm_groups,
            loops: c.loops,
            sandwich: lfm || muse.is_some(),
            kvz,
            rows_input: c.rows_input,
            xcap: xcap(&vk),
            rope_mode: c.rope_mode(),
            muse: c.muse.as_ref().map(|m| (m.post_eps as f32, m.output_multiplier, m.softcap as i32)),
        };
        ensure!(!hz || c.vocab_size.is_multiple_of(HZ_ROWS), "vocab_size must be a multiple of {HZ_ROWS} for --hz");
        ensure!(d.hp <= 8192, "hidden size {} above 8192", d.hidden);
        let warps = vk.cores as usize * WG_PER_CORE * 8;
        let g = |n: &str| w.get(n).with_context(|| format!("missing tensor {n}"));
        let load = |names: &[String], k_dim: usize, kd: usize| load_mat(&vk, w, hz, warps, names, k_dim, kd, None);
        let norm_w = |n: &str, len: usize| -> Result<Buffer> {
            let mut v = g(n)?.f32()?;
            v.resize(len, 0.0);
            vk.upload(&v)
        };
        // Muse Glimmer's layer norms: weights 1 + w (zero padding stays 0).
        let hnorm = |n: &str| -> Result<Buffer> {
            if muse.is_none() {
                return norm_w(n, d.hp);
            }
            let mut v: Vec<f32> = g(n)?.f32()?.iter().map(|x| 1.0 + x).collect();
            v.resize(d.hp, 0.0);
            vk.upload(&v)
        };
        let mut layers = Vec::new();
        for (i, kind) in c.layers.iter().enumerate() {
            let l = format!("{pre}.layers.{i}");
            let a = format!("{l}.self_attn");
            let mixer = match *kind {
                LayerKind::Attn { window, rope } => {
                    let qkv = |s: &str| ["q", "k", "v"].map(|x| format!("{a}.{x}_proj.{s}"));
                    let mut names = if c.fused { vec![format!("{a}.qkv_proj.weight")] } else { qkv("weight").to_vec() };
                    if lfm || muse.is_some() {
                        names.push(format!("{a}.gate_proj.weight"));
                    }
                    let w_in = load(&names, h, d.hp)?;
                    let bias = if w.contains_key(&qkv("bias")[0]) {
                        let mut b = Vec::new();
                        for n in qkv("bias") {
                            b.extend(g(&n)?.f32()?);
                        }
                        ensure!(b.len() == w_in.n(), "q/k/v bias length");
                        Some(vk.upload(&b)?)
                    } else {
                        None
                    };
                    let qk = |x: &str| -> Result<Option<Buffer>> {
                        if let Some(m) = muse {
                            // Weightless q / k norms (rounded), q then times qk_scale_factor (rounded).
                            return Ok(Some(vk.upload(&vec![if x == "q" { m.qk_scale } else { 1.0 }; hd])?));
                        }
                        let n = format!("{a}.{x}_norm.weight");
                        if w.contains_key(&n) { Ok(Some(norm_w(&n, hd)?)) } else { Ok(None) }
                    };
                    let kv = (0..d.loops)
                        .map(|_| Ok((vk.alloc(kv_bytes(nkv, ctx, hd, kvz))?, vk.alloc(kv_bytes(nkv, ctx, hd, kvz))?)))
                        .collect::<Result<Vec<_>>>()?;
                    Mixer::Std(AttnLayer {
                        w_in,
                        w_out: load(&[format!("{a}.o_proj.weight")], q, d.qp)?,
                        bias,
                        q_norm: qk("q")?,
                        k_norm: qk("k")?,
                        kv,
                        window,
                        rope,
                        gate: if muse.is_some() { 2 } else { lfm as i32 },
                    })
                }
                LayerKind::Conv => {
                    let cv = format!("{l}.conv");
                    let w_in = load(&[format!("{cv}.in_proj.weight")], h, d.hp)?;
                    ensure!(w_in.n() == 3 * h, "{cv}.in_proj: {} rows", w_in.n());
                    let wd = c.conv_width;
                    ensure!((1..=8).contains(&wd), "conv width {wd} > 8");
                    let cw = g(&format!("{cv}.conv.weight"))?.f32()?;
                    ensure!(cw.len() == h * wd, "{cv}.conv.weight size");
                    let mut cw8 = vec![0.0f32; h * 8];
                    for (ch, taps) in cw.chunks_exact(wd).enumerate() {
                        cw8[ch * 8..ch * 8 + wd].copy_from_slice(taps);
                    }
                    Mixer::Conv(ConvLayer {
                        w_in,
                        w_out: load(&[format!("{cv}.out_proj.weight")], h, d.hp)?,
                        conv_w: vk.upload(&cw8)?,
                        ring: vk.alloc(h * 8 * 4)?,
                        width: wd,
                    })
                }
            };
            let (gate, up, down, ln1, ln2) = if lfm {
                ("feed_forward.w1", "feed_forward.w3", "feed_forward.w2", "operator_norm", "ffn_norm")
            } else if muse.is_some() {
                ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj", "input_layernorm", "pre_feedforward_layernorm")
            } else {
                ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj", "input_layernorm", "post_attention_layernorm")
            };
            let post = |n: &str, mn: &str| -> Result<Option<Buffer>> {
                if lfm {
                    Ok(Some(norm_w(&format!("{l}.{n}.weight"), d.hp)?))
                } else if muse.is_some() {
                    Ok(Some(hnorm(&format!("{l}.{mn}.weight"))?))
                } else {
                    Ok(None)
                }
            };
            // gate and up rows each padded to the down projection's (padded) K.
            let gu = if c.fused {
                ensure!(d.ip == inter, "fused gate_up_proj with padded rows");
                vec![format!("{l}.mlp.gate_up_proj.weight")]
            } else {
                vec![format!("{l}.{gate}.weight"), format!("{l}.{up}.weight")]
            };
            let gu_rows = if c.fused { Some(2 * d.ip) } else { Some(d.ip) };
            layers.push(Layer {
                mhc: None,
                mixer,
                ln1: hnorm(&format!("{l}.{ln1}.weight"))?,
                ln2: hnorm(&format!("{l}.{ln2}.weight"))?,
                post1: post("post_operator_norm", "post_attention_layernorm")?,
                post2: post("post_ffn_norm", "post_feedforward_layernorm")?,
                w_gate_up: load_mat(&vk, w, hz, warps, &gu, h, d.hp, gu_rows)?,
                w_down: load(&[format!("{l}.{down}.weight")], inter, d.ip)?,
            });
        }
        // Rows input: the "embedding" is the rows to feed, and the token ids count them.
        let embed = if c.rows_input {
            ensure!(d.hp == h, "embedding input: hidden size {h} needs padding");
            VMat::Bf { buf: vk.alloc_host(PF_TOKENS * h * 2, true)?, n: PF_TOKENS, k: h }
        } else {
            load(&[format!("{pre}.embed_tokens.weight")], h, d.hp)?
        };
        let lm_head = if c.tie_word_embeddings { None } else { Some(load(&["lm_head.weight".into()], h, d.hp)?) };
        let final_name = if lfm { "model.embedding_norm.weight".to_string() } else { format!("{pre}.norm.weight") };
        let final_norm = norm_w(&final_name, d.hp)?;
        let ropes = c.ropes.iter().map(|f| rope_table_scaled(&vk, f, ctx, c.rope_mscale)).collect::<Result<Vec<_>>>()?;
        let act = d.qp.max(d.hp);
        Self::finish(vk, hz, d, layers, embed, lm_head, final_norm, ropes, act)
    }

    pub(super) fn new_gemma(vk: Rc<Gpu>, c: &crate::llama::Config, hz: bool, kvz: bool, ctx: Option<usize>, w: &HashMap<String, RawTensor>) -> Result<Self> {
        let gm = c.gemma.as_ref().unwrap();
        let ctx = ctx.unwrap_or(DEFAULT_CONTEXT);
        let (nh, nkv) = (c.num_attention_heads, c.num_key_value_heads);
        let (h, nl) = (c.hidden_size, c.num_hidden_layers);
        let ip = *gm.layer_inter.iter().max().unwrap();
        let qmax = nh * *gm.layer_hd.iter().max().unwrap();
        ensure!(gm.layer_hd.iter().all(|&x| x == 256 || x == 512), "Gemma 4 attention needs head_dim 256 or 512");
        ensure!(gm.ple_dim == 256, "Gemma 4 per-layer input width {} != 256", gm.ple_dim);
        ensure!([h, ip, qmax].iter().all(|k| k % 256 == 0), "Gemma 4: K % 256 != 0 is not supported on the GPU engine");
        ensure!(c.tie_word_embeddings, "Gemma 4 with an untied lm_head is not supported");
        ensure!(ip <= 16384 && h <= 8192, "GEMV input too wide for the shared-memory staging");
        let d = Dims {
            q35: false,
            rd: 0,
            nvh: 0,
            nkh: 0,
            hidden: h,
            hp: h,
            ip,
            nh,
            nkv,
            hd: c.head_dim,
            qp: qmax,
            eps: c.rms_norm_eps as f32,
            vocab: c.vocab_size,
            ctx,
            kpad: false,
            norm_once: true,
            norm_groups: 1,
            loops: 1,
            sandwich: false,
            kvz,
            rows_input: false,
            xcap: xcap(&vk),
            rope_mode: 0,
            muse: None,
        };
        let warps = vk.cores as usize * WG_PER_CORE * 8;
        let g = |n: &str| w.get(n).with_context(|| format!("missing tensor {n}"));
        let load = |names: &[String], k: usize| load_mat(&vk, w, hz, warps, names, k, k, None);
        let norm_w = |n: &str| -> Result<Buffer> { vk.upload(&g(n)?.f32()?) };
        let p = "model.language_model";
        let (mut layers, mut post, mut ple, mut inter) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for (i, kind) in c.layers.iter().enumerate() {
            let l = format!("{p}.layers.{i}");
            let a = format!("{l}.self_attn");
            let LayerKind::Attn { window, rope } = *kind else { bail!("Gemma 4: layer {i} is not attention") };
            let (lhd, donor) = (gm.layer_hd[i], gm.kv_donor[i]);
            ensure!(c.ropes[rope].len() == lhd / 2, "Gemma 4 layer {i}: RoPE table width");
            let mut names = vec![format!("{a}.q_proj.weight")];
            if donor.is_none() {
                names.extend([format!("{a}.k_proj.weight"), format!("{a}.v_proj.weight")]);
            }
            let kv = if donor.is_none() { Some((vk.alloc(kv_bytes(nkv, ctx, lhd, kvz))?, vk.alloc(kv_bytes(nkv, ctx, lhd, kvz))?)) } else { None };
            let mixer = Mixer::Gemma(GemmaAttn {
                w_in: load(&names, h)?,
                w_out: load(&[format!("{a}.o_proj.weight")], nh * lhd)?,
                q_norm: norm_w(&format!("{a}.q_norm.weight"))?,
                k_norm: if donor.is_none() { Some(norm_w(&format!("{a}.k_norm.weight"))?) } else { None },
                kv,
                donor,
                window,
                rope,
                hd: lhd,
            });
            let m = format!("{l}.mlp");
            let li = gm.layer_inter[i];
            layers.push(Layer {
                mhc: None,
                mixer,
                ln1: norm_w(&format!("{l}.input_layernorm.weight"))?,
                ln2: norm_w(&format!("{l}.pre_feedforward_layernorm.weight"))?,
                post1: None,
                post2: None,
                w_gate_up: load(&[format!("{m}.gate_proj.weight"), format!("{m}.up_proj.weight")], h)?,
                w_down: load(&[format!("{m}.down_proj.weight")], li)?,
            });
            post.push((norm_w(&format!("{l}.post_attention_layernorm.weight"))?, norm_w(&format!("{l}.post_feedforward_layernorm.weight"))?));
            ple.push(PleLayer {
                gate: load(&[format!("{l}.per_layer_input_gate.weight")], h)?,
                proj: load(&[format!("{l}.per_layer_projection.weight")], gm.ple_dim)?,
                norm: norm_w(&format!("{l}.post_per_layer_input_norm.weight"))?,
                scalar: g(&format!("{l}.layer_scalar"))?.f32()?[0],
            });
            inter.push(li);
        }
        let ropes = c.ropes.iter().map(|f| rope_table(&vk, f, ctx)).collect::<Result<Vec<_>>>()?;
        let embed = load(&[format!("{p}.embed_tokens.weight")], h)?;
        let final_norm = norm_w(&format!("{p}.norm.weight"))?;
        // Per-layer embeddings (vocab x layers x 256 bf16, ~4.7 GB for E2B) stay in host-visible
        // memory, as CUDA's mapped pinned buffer; two halves keep each under 4 GB buffers.
        let t = g(&format!("{p}.embed_tokens_per_layer.weight"))?;
        ensure!(t.dtype == "BF16" && t.shape == [c.vocab_size, nl * gm.ple_dim], "embed_tokens_per_layer: {} {:?}", t.dtype, t.shape);
        let row = nl * gm.ple_dim * 2;
        let split = c.vocab_size.div_ceil(2);
        let mut tables = Vec::new();
        for (lo, hi) in [(0, split), (split, c.vocab_size)] {
            let mut b = vk.alloc_host((hi - lo) * row, false)?;
            t.read_range(lo * row, &mut b.host_mut().unwrap()[..(hi - lo) * row])?;
            tables.push(b);
        }
        let he = (h as f32).sqrt().to_bits();
        let gs = GemmaState {
            proj: load(&[format!("{p}.per_layer_model_projection.weight")], h)?,
            norm: norm_w(&format!("{p}.per_layer_projection_norm.weight"))?,
            tables,
            split,
            raw: vk.alloc(nl * gm.ple_dim * 2)?,
            buf: vk.alloc(nl * 2 * gm.ple_dim * 2)?,
            tmp: vk.alloc(h * 2)?,
            // transformers scales by the bf16-cast sqrt(hidden).
            embed_scale: f32::from_bits((he + 0x7fff + ((he >> 16) & 1)) & 0xffff0000),
            softcap: gm.softcap,
            post,
            ple,
            inter,
        };
        Self::finish_g(vk, hz, d, layers, embed, None, final_norm, ropes, qmax.max(h), Some(gs))
    }

    pub(super) fn new_q35(
        vk: Rc<Gpu>,
        cfg: &crate::qwen35::Config,
        tied: bool,
        hz: bool,
        kvz: bool,
        ctx: Option<usize>,
        w: &HashMap<String, RawTensor>,
    ) -> Result<Self> {
        ensure!(cfg.linear_key_head_dim == 128 && cfg.linear_value_head_dim == 128, "delta kernel assumes 128-dim heads");
        ensure!(cfg.linear_num_value_heads.is_multiple_of(cfg.linear_num_key_heads), "value heads not a multiple of key heads");
        ensure!(cfg.head_dim == 256 && cfg.linear_conv_kernel_dim == 4, "unsupported attention/conv shape");
        let ctx = ctx.unwrap_or(DEFAULT_CONTEXT);
        let (nh, nkv, hd) = (cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim);
        let (h, inter) = (cfg.hidden_size, cfg.intermediate_size);
        let nv = cfg.linear_num_value_heads;
        ensure!([h, inter, nh * hd, nv * 128].iter().all(|k| k % 256 == 0), "Qwen3.5: K % 256 != 0 is not supported on the GPU engine");
        let rd = cfg.rotary_dim();
        let d = Dims {
            q35: true,
            rd,
            nvh: nv,
            nkh: cfg.linear_num_key_heads,
            hidden: h,
            hp: h,
            ip: inter,
            nh,
            nkv,
            hd,
            qp: nh * hd,
            eps: cfg.rms_norm_eps as f32,
            vocab: cfg.vocab_size,
            ctx,
            kpad: false,
            norm_once: true,
            norm_groups: 1,
            loops: 1,
            sandwich: false,
            kvz,
            rows_input: false,
            xcap: xcap(&vk),
            rope_mode: 0,
            muse: None,
        };
        let warps = vk.cores as usize * WG_PER_CORE * 8;
        let g = |n: &str| w.get(n).with_context(|| format!("missing tensor {n}"));
        // A looped model: one `Layer` per visit, with its own caches and states; the visits of
        // a layer share its matrices.
        let looped = cfg.plan.len() > cfg.num_hidden_layers;
        let mut mats: HashMap<String, Arc<VMat>> = HashMap::new();
        let mut routers = HashMap::new();
        let mut load = |names: &[String], k: usize| -> Result<VMat> {
            if let Some(m) = mats.get(&names[0]) {
                return Ok(VMat::Shared(m.clone(), false));
            }
            let m = load_mat(&vk, w, hz, warps, names, k, k, None)?;
            if !looped {
                return Ok(m);
            }
            let m = Arc::new(m);
            mats.insert(names[0].clone(), m.clone());
            Ok(VMat::Shared(m, true))
        };
        let up = |v: &[f32]| vk.upload(v);
        let norm1 = |n: &str| -> Result<Buffer> { up(&g(n)?.f32()?.iter().map(|x| 1.0 + x).collect::<Vec<_>>()) };
        let p = "model.language_model";
        let mut layers = Vec::new();
        for &i in &cfg.plan {
            let l = format!("{p}.layers.{i}");
            let mixer = if cfg.layer_types[i] == "linear_attention" {
                let a = format!("{l}.linear_attn");
                let conv_dim = (2 * cfg.linear_num_key_heads + nv) * 128;
                let w_in = load(&["in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"].map(|x| format!("{a}.{x}.weight")), h)?;
                Mixer::Delta(DeltaLayer {
                    w_in,
                    w_out: load(&[format!("{a}.out_proj.weight")], nv * 128)?,
                    conv_w: up(&g(&format!("{a}.conv1d.weight"))?.f32()?)?,
                    neg_a: up(&g(&format!("{a}.A_log"))?.f32()?.iter().map(|x| -x.exp()).collect::<Vec<_>>())?,
                    dt_bias: up(&g(&format!("{a}.dt_bias"))?.f32()?)?,
                    norm_w: up(&g(&format!("{a}.norm.weight"))?.f32()?)?,
                    ring: vk.alloc(conv_dim * 4 * 4)?,
                    state: vk.alloc(nv * 128 * 128 * 4)?,
                })
            } else {
                let a = format!("{l}.self_attn");
                Mixer::Gated(GatedAttn {
                    w_in: load(&["q_proj", "k_proj", "v_proj"].map(|x| format!("{a}.{x}.weight")), h)?,
                    w_out: load(&[format!("{a}.o_proj.weight")], nh * hd)?,
                    q_w1: norm1(&format!("{a}.q_norm.weight"))?,
                    k_w1: norm1(&format!("{a}.k_norm.weight"))?,
                    kc: vk.alloc(kv_bytes(nkv, ctx, hd, kvz))?,
                    vc: vk.alloc(kv_bytes(nkv, ctx, hd, kvz))?,
                })
            };
            let mhc = match (&cfg.mhc, cfg.mhc_at(i)) {
                (Some(m), Some((first, last))) => {
                    let routers = match routers.entry(i) {
                        Entry::Occupied(e) => e.into_mut(),
                        Entry::Vacant(e) => {
                            let r = |n: &str| -> Result<_> {
                                let (w, b) = (g(&format!("{l}.{n}.weight"))?.f32()?, g(&format!("{l}.{n}.bias"))?.f32()?);
                                ensure!(w.len() == 16 * h && b.len() == 8, "{l}.{n}: unexpected shape");
                                Ok((up(&w)?, up(&b)?))
                            };
                            e.insert(Arc::new([r("mhc_attn")?, r("mhc_ffn")?]))
                        }
                    };
                    Some(MhcLayer { routers: routers.clone(), first, last, iterations: m.iterations as i32 })
                }
                _ => None,
            };
            layers.push(Layer {
                mhc,
                mixer,
                ln1: norm1(&format!("{l}.input_layernorm.weight"))?,
                ln2: norm1(&format!("{l}.post_attention_layernorm.weight"))?,
                post1: None,
                post2: None,
                w_gate_up: load(&[format!("{l}.mlp.gate_proj.weight"), format!("{l}.mlp.up_proj.weight")], h)?,
                w_down: load(&[format!("{l}.mlp.down_proj.weight")], inter)?,
            });
        }
        let (inv_freq, scale) = cfg.rope()?;
        let ropes = vec![rope_table_scaled(&vk, &inv_freq, ctx, scale)?];
        let load = |name: String| load_mat(&vk, w, hz, warps, &[name], h, h, None);
        let embed = load(format!("{p}.embed_tokens.weight"))?;
        let lm_head = if tied { None } else { Some(load("lm_head.weight".into())?) };
        let final_norm = norm1(&format!("{p}.norm.weight"))?;
        let act = (nh * hd).max(nv * 128);
        Self::finish(vk, hz, d, layers, embed, lm_head, final_norm, ropes, act)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn finish(
        vk: Rc<Gpu>,
        hz: bool,
        d: Dims,
        layers: Vec<Layer>,
        embed: VMat,
        lm_head: Option<VMat>,
        final_norm: Buffer,
        ropes: Vec<Buffer>,
        act: usize,
    ) -> Result<Self> {
        Self::finish_g(vk, hz, d, layers, embed, lm_head, final_norm, ropes, act, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn finish_g(
        vk: Rc<Gpu>,
        hz: bool,
        d: Dims,
        layers: Vec<Layer>,
        embed: VMat,
        lm_head: Option<VMat>,
        final_norm: Buffer,
        ropes: Vec<Buffer>,
        act: usize,
        gemma: Option<GemmaState>,
    ) -> Result<Self> {
        let max_in = layers.iter().map(|l| l.mixer.mats()[0].n()).chain([2 * d.ip]).max().unwrap();
        let weight_bytes =
            layers.iter().map(|l| l.mixer.mats().iter().map(|m| m.bytes()).sum::<usize>() + l.w_gate_up.bytes() + l.w_down.bytes()).sum::<usize>()
                + if d.rows_input { 0 } else { embed.bytes() }
                + lm_head.as_ref().map_or(0, |m| m.bytes())
                + gemma.as_ref().map_or(0, |g| g.proj.bytes() + g.ple.iter().map(|p| p.gate.bytes() + p.proj.bytes()).sum::<usize>());
        let ctx = d.ctx;
        let mhc = layers.iter().any(|l| l.mhc.is_some());
        let rows = if d.rows_input { Some(embeds::Rows::new(&vk, &d, &final_norm)?) } else { None };
        let mut m = Self {
            rows,
            decode: None,
            prefill: None,
            pf: None,
            hz,
            layers,
            embed,
            lm_head,
            final_norm,
            _ropes: ropes,
            gemma,
            h: vk.alloc(d.hp * 2)?,
            // SenseNova-Loop: two residual streams, the block input and 6 coefficients (OP_MHC).
            h2: vk.alloc(if mhc { 6 * d.hidden + 16 } else { d.hp * 2 })?,
            tmp: vk.alloc(d.hp * 2)?,
            proj: vk.alloc(max_in * 2)?,
            act: vk.alloc(act * 2)?,
            ebuf: vk.alloc(d.hp * 2)?,
            xstage: None,
            logits: vk.alloc(d.vocab * 4)?,
            state: if d.rows_input { vk.alloc_host(16, true)? } else { vk.alloc(16)? },
            readback: vk.alloc_host(16, false)?,
            ids: vk.alloc(ctx * 4)?,
            table: vk.alloc(16)?,
            ops: Vec::new(),
            labels: Vec::new(),
            host_pos: 0,
            weight_bytes,
            kvz: None,
            verify_body: Vec::new(),
            spec: None,
            spec_tried: false,
            lanes: None,
            dflash: None,
            cap_ids: Vec::new(),
            cap: None,
            heads: Vec::new(),
            head: 0,
            d,
            vk,
        };
        if m.d.kvz {
            // Worst case per token: every q-head workgroup writes its kv head's k and v rows raw.
            let nh = m.d.nh;
            let step = m.kv_bufs().iter().map(|&(_, _, hd)| nh * hd / 8).sum();
            m.kvz = Some(VkKvz::new(&m.vk, step)?);
        }
        m.build()?;
        Ok(m)
    }
}

/// Row-concatenated BF16 matrices, columns zero-padded from `k_dim` to `kd` (and each part's
/// rows to `rows` with zero rows); Huffman-coded under `hz` (slices for `warps`).
#[allow(clippy::too_many_arguments)]
pub(super) fn load_mat(
    vk: &Gpu,
    w: &HashMap<String, RawTensor>,
    hz: bool,
    warps: usize,
    names: &[String],
    k_dim: usize,
    kd: usize,
    rows: Option<usize>,
) -> Result<VMat> {
    let mut v = Vec::new();
    for name in names {
        let part = w.get(name).with_context(|| format!("missing tensor {name}"))?.bf16()?;
        ensure!(part.len() % k_dim == 0, "{name}: {} values, not rows of {k_dim}", part.len());
        let start = v.len();
        if kd == k_dim {
            v.extend(&part);
        } else {
            for r in part.chunks_exact(k_dim) {
                v.extend(r);
                v.resize(v.len() + kd - k_dim, 0);
            }
        }
        if let Some(r) = rows {
            ensure!((v.len() - start) / kd <= r, "{name}: more than {r} rows");
            v.resize(start + r * kd, 0);
        }
    }
    upload_mat(vk, v, kd, hz, warps)
}

/// `v` as rows of `kd` values; Huffman-coded under `hz`.
pub(super) fn upload_mat(vk: &Gpu, v: Vec<u16>, kd: usize, hz: bool, warps: usize) -> Result<VMat> {
    let n = v.len() / kd;
    if !hz {
        return Ok(VMat::Bf { buf: vk.upload(&v)?, n, k: kd });
    }
    ensure!(kd.is_multiple_of(256) && n.is_multiple_of(HZ_ROWS), "--hz: matrix {n} x {kd} needs K % 256 == 0 and N % 4 == 0");
    let slices = amafloat_gpu::suggest_slices(n, warps, 16);
    let l = amafloat_core::hgemv::encode(&v, n, kd, HZ_ROWS, slices, HZ_LB)?;
    let bytes = l.bytes();
    let (g, desc) = vk.upload_hgemv(&l)?;
    Ok(VMat::Hz { g, desc, bytes })
}
