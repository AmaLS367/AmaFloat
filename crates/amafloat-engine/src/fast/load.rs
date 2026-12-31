//! Loading model weights from checkpoints into a `FastModel` shard on GPU.
use super::*;

impl FastModel {
    /// With `hz`, matrices are Huffman-coded at load time (`HgemvLayout`, slices of
    /// about `AMAF_HZ_GPS` row groups, default 16) and only the megakernel runs.
    /// `ctx`: KV cache length of Llama-like models (default `DEFAULT_CONTEXT`).
    /// `kvz`: lossless compressed KV caches (kvz.cuh; Llama-like models, Gemma 4, Qwen3.5; megakernel only).
    pub fn new(arch: &Arch, hz: bool, kvz: bool, ctx: Option<usize>, w: &HashMap<String, RawTensor>) -> Result<Self> {
        Self::new_shard(arch, hz, kvz, ctx, w, Shard::default(), None, None)
    }

    /// `new` with the last layers in host RAM.
    pub fn new_offload(arch: &Arch, hz: bool, kvz: bool, ctx: Option<usize>, w: &HashMap<String, RawTensor>, o: Option<Offload>) -> Result<Self> {
        Self::new_shard(arch, hz, kvz, ctx, w, Shard::default(), o, None)
    }

    /// `new` with bit-split weights (`--bit-split`): `bits` says what stays in VRAM, the rest goes to
    /// host RAM. `enable_split` after `enable_mega`.
    pub fn new_split(arch: &Arch, ctx: Option<usize>, w: &HashMap<String, RawTensor>, bits: SplitMode) -> Result<Self> {
        let vocab = match arch {
            Arch::Llama(c) => c.vocab_size,
            Arch::Qwen35 { cfg, .. } => cfg.vocab_size,
            _ => anyhow::bail!("--bit-split: Llama-like and Qwen3.5 models only"),
        };
        ensure!(vocab % HZ_ROWS == 0, "--bit-split: vocab_size must be a multiple of {HZ_ROWS}");
        let values: usize = w.values().filter(|t| t.shape.len() == 2 && t.file.is_none()).map(|t| t.shape.iter().product::<usize>()).sum();
        bitsplit::check_host_ram((values as f64 * bits.host_bits() / 8.0) as usize)?;
        Self::new_shard(arch, false, false, ctx, w, Shard::default(), None, Some(bits))
    }

    /// Set up the draft and the exact pass of a `new_split` model.
    pub fn enable_split(&mut self, opt: crate::bitsplit::BitSplit) -> Result<()> {
        ensure!(self.mat_layout.bits == Some(opt.mode) && self.mega.is_some(), "enable_split needs a new_split model after enable_mega");
        self.split_setup(opt)
    }

    pub(super) fn new_shard(
        arch: &Arch,
        hz: bool,
        kvz: bool,
        ctx: Option<usize>,
        w: &HashMap<String, RawTensor>,
        shard: Shard,
        off: Option<Offload>,
        bits: Option<SplitMode>,
    ) -> Result<Self> {
        ensure!(!kvz || matches!(arch, Arch::Llama(_) | Arch::Qwen35 { .. }), "--kvz: not for this model yet");
        let mut d = match arch {
            Arch::Qwen4(_) => anyhow::bail!("qwen4 runs in fast_q4::Q4Fast"),
            Arch::Dory(_) => anyhow::bail!("dory2 runs in fast::dory::DoryFast"),
            Arch::Qwen35 { cfg, .. } => {
                ensure!(cfg.linear_key_head_dim == 128 && cfg.linear_value_head_dim == 128, "delta kernel assumes 128-dim heads");
                ensure!(cfg.linear_num_value_heads % cfg.linear_num_key_heads == 0, "value heads not a multiple of key heads");
                ensure!(cfg.head_dim <= 256 && cfg.linear_conv_kernel_dim == 4, "unsupported attention/conv shape");
                let qd = cfg.num_attention_heads * cfg.head_dim;
                Dims {
                    llama: false,
                    hidden: cfg.hidden_size,
                    hp: cfg.hidden_size,
                    inter: cfg.intermediate_size,
                    ip: cfg.intermediate_size,
                    nh: cfg.num_attention_heads,
                    nkv: cfg.num_key_value_heads,
                    hd: cfg.head_dim,
                    qp: qd,
                    rd: cfg.rotary_dim(),
                    rope_scale: cfg.rope()?.1,
                    eps: cfg.rms_norm_eps as f32,
                    vocab: cfg.vocab_size,
                    nvh: cfg.linear_num_value_heads,
                    nkh: cfg.linear_num_key_heads,
                    ctx: MAX_CONTEXT,
                    kpad: false,
                    sandwich: false,
                    norm_once: true,
                    norm_groups: 1,
                    conv_width: 0,
                    loops: 1,
                    rope_mode: 0,
                    muse: None,
                }
            }
            Arch::Llama(c) => {
                let (nh, nkv, hd) = (c.num_attention_heads, c.num_key_value_heads, c.head_dim);
                ensure!(matches!(hd, 64 | 96 | 128 | 256), "attention needs head_dim 64, 96, 128 or 256 (got {hd})");
                // Gemma 4: widest layer (global head_dim, double-wide MLP).
                let (hd_max, inter_max) =
                    c.gemma.as_ref().map_or((hd, c.intermediate_size), |g| (*g.layer_hd.iter().max().unwrap(), *g.layer_inter.iter().max().unwrap()));
                if let Some(g) = &c.gemma {
                    ensure!(g.layer_hd.iter().all(|&h| h == 256 || h == 512), "Gemma 4 attention needs head_dim 256 or 512");
                    ensure!(g.ple_dim == 256, "Gemma 4 per-layer input width {} != 256", g.ple_dim);
                }
                ensure!(nh % nkv == 0, "num_attention_heads must be a multiple of num_key_value_heads");
                ensure!(c.loops == 1 || c.family == Family::Llama, "looped layer stacks need the pre-norm Llama path");
                ensure!(c.hidden_size % 8 == 0 && c.intermediate_size % 8 == 0, "dims must be multiples of 8");
                // RMS staging: K <= 4096, 8192 in the sandwich builds (mega.cu XCH).
                let hmax = if c.family == Family::Llama { 4096 } else { 8192 };
                ensure!(c.hidden_size <= hmax, "hidden_size > {hmax} not supported yet (RMS staging)");
                if let Some(m) = &c.muse {
                    ensure!(m.softcap == m.softcap.round() && m.softcap >= 0.0, "Muse Glimmer: non-integer logit softcap {}", m.softcap);
                }
                ensure!(
                    (1..=8).contains(&c.norm_groups) && c.hidden_size % (8 * c.norm_groups) == 0,
                    "RMSNorm groups: 1..=8 groups of a multiple of 8 (got {})",
                    c.norm_groups
                );
                ensure!(c.vocab_size % HZ_ROWS == 0 || !hz, "vocab_size must be a multiple of {HZ_ROWS} for --hz");
                Dims {
                    llama: true,
                    hidden: c.hidden_size,
                    hp: c.hidden_size,
                    inter: inter_max,
                    ip: inter_max,
                    nh,
                    nkv,
                    hd,
                    qp: nh * hd_max,
                    rd: hd,
                    rope_scale: 1.0,
                    eps: c.rms_norm_eps as f32,
                    vocab: c.vocab_size,
                    nvh: 0,
                    nkh: 0,
                    ctx: ctx.unwrap_or(DEFAULT_CONTEXT),
                    kpad: false,
                    sandwich: c.family != Family::Llama,
                    norm_once: c.family != Family::Llama || c.norm_once,
                    norm_groups: c.norm_groups,
                    conv_width: c.conv_width,
                    loops: c.loops,
                    rope_mode: c.rope_mode(),
                    muse: c.muse.as_ref().map(|m| (m.post_eps as f32, m.output_multiplier, m.softcap as i32)),
                }
            }
        };

        let ctx = CudaContext::new(shard.device)?;
        check_device(&ctx)?;
        // SAFETY: single stream; no cross-stream synchronisation needed.
        unsafe { ctx.disable_event_tracking() };
        let stream = ctx.new_stream()?;
        let m = load_ptx(&ctx, PTX)?;
        let mh = load_ptx(&ctx, HG_PTX)?;
        let f = |n: &str| m.load_function(n).with_context(|| format!("kernel {n}"));
        let fh = |n: &str| mh.load_function(n).with_context(|| format!("kernel {n}"));
        let k = Kernels {
            gemv_norm: f("gemv_norm")?,
            gemv_norm_f32: f("gemv_norm_f32")?,
            gemv_res: f("gemv_res")?,
            gemv_swiglu_res: f("gemv_swiglu_res")?,
            embed: f("embed")?,
            delta_mix: f("delta_mix")?,
            attn_qk: f("attn_qk")?,
            attn_decode: f("attn_decode")?,
            argmax_partial: f("argmax_partial")?,
            argmax_final: f("argmax_final")?,
            hgemv8_lb8: fh("hgemv8_lb8")?,
            hgemv8_lb10: fh("hgemv8_lb10")?,
            hgemv8_lb12: fh("hgemv8_lb12")?,
            pgemv8: fh("pgemv8")?,
            rms_norm_bf16: fh("rms_norm_bf16")?,
            swiglu_bf16: fh("swiglu_bf16")?,
            embed_u8: fh("embed_u8")?,
            embed_hz8: fh("embed_hz8")?,
        };
        let sms = ctx.attribute(cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)? as u32;

        let g = |n: &str| w.get(n).with_context(|| format!("missing tensor {n}"));
        let up32 = |v: &[f32]| stream.clone_htod(v);
        let gps: usize = std::env::var("AMAF_HZ_GPS").ok().map(|v| v.parse()).transpose()?.unwrap_or(16);
        // Warps of the megakernel grid (2 blocks of 8 warps per SM), for the slice count.
        let nw: usize = std::env::var("AMAF_HZ_WARPS").ok().map(|v| v.parse()).transpose()?.unwrap_or(sms as usize * 16);
        ensure!(nw > 0 && gps > 0 && nw.checked_mul(gps).is_some(), "invalid AMAF_HZ_WARPS or AMAF_HZ_GPS");
        // Split-K needs K % 256 == 0 in every GEMV of the model (no padding, no native
        // K % 256 != 0 layout: their builds lack it).
        // Select the layout once, before uploading any matrices.
        // HZ2 (paired streams) is the default on sm_70+; below sm_70 (Pascal) HZ v1 is
        // faster (GTX 1080: 69.7 vs 61.0 tok/s). AMAF_HZ2=1/0 overrides either way.
        let cap = ctx.attribute(cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)? * 10
            + ctx.attribute(cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)?;
        let hz2 = hz && std::env::var("AMAF_HZ2").map_or(cap >= 70, |v| v != "0");
        let compact = hz2 && std::env::var("AMAF_HZ2_ANCHORS").is_ok_and(|v| v == "1");
        let split: usize =
            if [d.hp, d.ip, d.qp].iter().all(|k| k % 256 == 0) { std::env::var("AMAF_HZ_SPLIT").ok().map(|v| v.parse()).transpose()?.unwrap_or(1) } else { 0 };
        let u8_dtype = |dt: &str| -> Option<amafloat_core::hgemv::WeightDtype> {
            use amafloat_core::hgemv::WeightDtype;
            match dt {
                "F8_E4M3" => Some(WeightDtype::F8E4M3),
                "F8_E5M2" => Some(WeightDtype::F8E5M2),
                "I8" => Some(WeightDtype::I8),
                "U8" => Some(WeightDtype::U8),
                _ => None,
            }
        };
        // Load one or more row-concatenated matrices (BF16 or 8-bit FP8/INT8). Each BF16
        // part is zero-padded to `part_rows` rows if given.
        let slices_for = |n: usize, k: usize| MatLayout { hz, hz2, compact, nw, gps, split, host: None, bits }.slices_for(n, k);
        let lay = MatLayout { hz, hz2, compact, nw, gps, split, host: None, bits };
        // Set for each layer in turn; what is loaded after the layers goes to VRAM.
        let place = std::cell::Cell::new(None);
        // KV rings for layers with an attention window. AMAF_KV_RING=0: the whole context (A/B).
        let ring = (!kvz && !shard.split() && std::env::var("AMAF_KV_RING").map_or(true, |v| v != "0")).then(|| prefill_len(hz || off.is_some()));
        let rows_of = |i: usize| match arch {
            Arch::Llama(c) => match c.layers.get(i) {
                Some(&LayerKind::Attn { window, .. }) => ring_rows(window, d.ctx, ring),
                _ => d.ctx,
            },
            _ => d.ctx,
        };
        let mut placer = offload::Placer::new(off, arch, w, hz, |i| match arch {
            Arch::Qwen4(_) | Arch::Dory(_) => 0,
            Arch::Qwen35 { cfg, .. } if cfg.layer_types[i] == "linear_attention" => d.nvh * 128 * 128 * 4 + (2 * d.nkh + d.nvh) * 128 * 7 * 4,
            Arch::Qwen35 { .. } => kv_len(d.nkv, MAX_CONTEXT, d.hd, kvz) * 4,
            Arch::Llama(c) => match (&c.layers.get(i), &c.gemma) {
                (Some(LayerKind::Conv), _) => 0,
                (_, Some(g)) if g.kv_donor[i].is_some() => 0,
                (_, Some(g)) => kv_len(d.nkv, rows_of(i), g.layer_hd[i], kvz) * 4,
                _ => kv_len(d.nkv, rows_of(i), d.hd, kvz) * 4 * d.loops,
            },
        })?;
        let from_bf16 = |v: Vec<u16>, kd: usize, rows: bool| MatLayout { host: place.get(), ..lay }.upload(&stream, v, kd, rows);
        // BF16 matrices, columns zero-padded from k_dim to kd.
        let load_mat_k = |names: &[String], k_dim: usize, kd: usize, rows: bool, part_rows: Option<usize>| -> Result<(Mat, usize)> {
            let first = g(&names[0])?;
            if let Some(dt) = u8_dtype(&first.dtype) {
                ensure!(off.is_none(), "--offload: BF16 weights only");
                ensure!(part_rows.is_none() && (!hz || k_dim.is_multiple_of(256)), "8-bit Huffman weights need K % 256 == 0");
                let mut raw = Vec::new();
                let mut scales = Vec::new();
                for name in names {
                    let t = g(name)?;
                    ensure!(t.dtype == first.dtype, "mixed dtypes in concat: {} vs {}", t.dtype, first.dtype);
                    let data = t.data()?;
                    let n_part = data.len() / k_dim;
                    raw.extend_from_slice(&data);
                    let sc_name = format!("{name}_scale");
                    if let Some(sc_t) = w.get(&sc_name) {
                        scales.extend(sc_t.f32()?);
                    } else {
                        scales.extend(std::iter::repeat_n(1.0f32, n_part));
                    }
                }
                let n = raw.len() / k_dim;
                let g_cnt = n / HZ_ROWS;
                let slices = (nw * ((g_cnt as f64 / (nw * gps) as f64).round() as usize).max(1)).min(g_cnt);
                let val_lut_d = stream.clone_htod(&dt.lut_256().unwrap())?;
                let scale_d = stream.clone_htod(&scales)?;
                if !hz {
                    let bytes = raw.len() + scales.len() * 4 + 256 * 4;
                    return Ok((Mat::U8(U8Mat { data: stream.clone_htod(&raw)?, val_lut: val_lut_d, scale: scale_d, slices: slices as i32, bytes }), n));
                }
                let (l, go) = amafloat_core::hgemv::encode_u8_with_offsets(&raw, dt, n, k_dim, HZ_ROWS, slices, 0, if rows { HZ_EVERY } else { 0 })?;
                let st = stream.clone_htod(&l.stream)?;
                let off = stream.clone_htod(&l.slice_off)?;
                let lut = stream.clone_htod(&l.lut)?;
                let goff = if rows { Some(stream.clone_htod(&go)?) } else { None };
                let bytes = l.bytes() + scales.len() * 4 + goff.as_ref().map_or(0, |g| g.len() * 2);
                return Ok((Mat::Hz8(Hz8Mat { stream: st, off, lut, val_lut: val_lut_d, scale: scale_d, goff, slices: slices as i32, lb: l.lb, bytes }), n));
            }
            let mut v = Vec::new();
            for name in names {
                let part = g(name)?.bf16()?;
                if kd == k_dim {
                    v.extend(&part);
                } else {
                    for r in part.chunks_exact(k_dim) {
                        v.extend(r);
                        v.resize(v.len() + kd - k_dim, 0);
                    }
                }
                if let Some(pr) = part_rows {
                    let nr = part.len() / k_dim;
                    ensure!(nr <= pr, "{name}: {nr} rows > {pr}");
                    v.resize(v.len() + (pr - nr) * kd, 0);
                }
            }
            from_bf16(v, kd, rows)
        };
        let load_mat = |names: &[String], k_dim: usize, rows: bool, part_rows: Option<usize>| load_mat_k(names, k_dim, k_dim, rows, part_rows);
        // Qwen3.5 zero-centred norm weights (1 + w); Llama-like weights as they are,
        // zero-padded to hp.
        let norm1 = |n: &str| -> Result<CudaSlice<f32>> { Ok(up32(&g(n)?.f32()?.iter().map(|x| 1.0 + x).collect::<Vec<_>>())?) };
        let norm_w = |n: &str, len: usize| -> Result<CudaSlice<f32>> {
            let mut v = g(n)?.f32()?;
            v.resize(len, 0.0);
            Ok(up32(&v)?)
        };

        let (nh, nkv, hd) = (d.nh, d.nkv, d.hd);
        let mut layers = Vec::new();
        let (embed, lm_head, final_norm, inv_freq, act_len);
        let mut ropes = Vec::new();
        let mut boundary_norm = None;
        let mut gemma = None;
        let mut mtp = None;
        match arch {
            Arch::Qwen4(_) | Arch::Dory(_) => unreachable!(),
            Arch::Qwen35 { cfg, tied } => {
                let p = "model.language_model";
                // A looped model: one `Layer` per visit, with its own caches and states; the
                // visits of a layer share its matrices.
                let looped = cfg.plan.len() > cfg.num_hidden_layers;
                ensure!(off.is_none() || !(looped || cfg.mhc.is_some()), "--offload: not for SenseNova-Loop yet");
                let mut mats: HashMap<String, (Arc<Mat>, usize)> = HashMap::new();
                let mut routers = HashMap::new();
                let mut load_layer_mat = |names: &[String], k: usize| -> Result<(Mat, usize)> {
                    if !looped {
                        return load_mat(names, k, false, None);
                    }
                    if let Some((m, n)) = mats.get(&names[0]) {
                        return Ok((Mat::Shared(m.clone(), false), *n));
                    }
                    let (m, n) = load_mat(names, k, false, None)?;
                    let m = Arc::new(m);
                    mats.insert(names[0].clone(), (m.clone(), n));
                    Ok((Mat::Shared(m, true), n))
                };
                for &i in cfg.plan.iter().filter(|i| shard.layers.contains(i)) {
                    place.set(placer.at(i, &ctx)?);
                    let l = format!("{p}.layers.{i}");
                    let mixer = if cfg.layer_types[i] == "linear_attention" {
                        let a = format!("{l}.linear_attn");
                        let (w_in, n_in) = load_layer_mat(
                            &[
                                format!("{a}.in_proj_qkv.weight"),
                                format!("{a}.in_proj_z.weight"),
                                format!("{a}.in_proj_b.weight"),
                                format!("{a}.in_proj_a.weight"),
                            ],
                            cfg.hidden_size,
                        )?;
                        let nv = cfg.linear_num_value_heads;
                        let conv_dim = (2 * cfg.linear_num_key_heads + nv) * 128;
                        let (w_out, _) = load_layer_mat(&[format!("{a}.out_proj.weight")], nv * 128)?;
                        Mixer::Delta(DeltaLayer {
                            w_in,
                            w_out,
                            conv_w: up32(&g(&format!("{a}.conv1d.weight"))?.f32()?)?,
                            neg_a: up32(&g(&format!("{a}.A_log"))?.f32()?.iter().map(|x| -x.exp()).collect::<Vec<_>>())?,
                            dt_bias: up32(&g(&format!("{a}.dt_bias"))?.f32()?)?,
                            norm_w: up32(&g(&format!("{a}.norm.weight"))?.f32()?)?,
                            conv_state: stream.alloc_zeros(conv_dim * 3)?,
                            ring: stream.alloc_zeros(conv_dim * 4)?,
                            state: stream.alloc_zeros(nv * 128 * 128)?,
                            n_in: n_in as i32,
                        })
                    } else {
                        let a = format!("{l}.self_attn");
                        let (w_in, n_in) =
                            load_layer_mat(&[format!("{a}.q_proj.weight"), format!("{a}.k_proj.weight"), format!("{a}.v_proj.weight")], cfg.hidden_size)?;
                        let (w_out, _) = load_layer_mat(&[format!("{a}.o_proj.weight")], nh * hd)?;
                        Mixer::Attn(AttnLayer {
                            w_in,
                            w_out,
                            q_w1: norm1(&format!("{a}.q_norm.weight"))?,
                            k_w1: norm1(&format!("{a}.k_norm.weight"))?,
                            kc: stream.alloc_zeros(kv_len(nkv, MAX_CONTEXT, hd, kvz))?,
                            vc: stream.alloc_zeros(kv_len(nkv, MAX_CONTEXT, hd, kvz))?,
                            n_in: n_in as i32,
                        })
                    };
                    let (w_gate_up, _) = load_layer_mat(&[format!("{l}.mlp.gate_proj.weight"), format!("{l}.mlp.up_proj.weight")], cfg.hidden_size)?;
                    let (w_down, _) = load_layer_mat(&[format!("{l}.mlp.down_proj.weight")], cfg.intermediate_size)?;
                    let mhc = match (&cfg.mhc, cfg.mhc_at(i)) {
                        (Some(m), Some((first, last))) => {
                            let routers = match routers.entry(i) {
                                Entry::Occupied(e) => e.into_mut(),
                                Entry::Vacant(e) => {
                                    let up = |n: &str, len: usize| -> Result<CudaSlice<f32>> {
                                        let v = g(&format!("{l}.{n}"))?.f32()?;
                                        ensure!(v.len() == len, "{l}.{n}: {} values, not {len}", v.len());
                                        Ok(up32(&v)?)
                                    };
                                    let r = |n: &str| -> Result<_> { Ok((up(&format!("{n}.weight"), 16 * cfg.hidden_size)?, up(&format!("{n}.bias"), 8)?)) };
                                    e.insert(Arc::new([r("mhc_attn")?, r("mhc_ffn")?]))
                                }
                            };
                            Some(MhcLayer { routers: routers.clone(), first, last, iterations: m.iterations as i32 })
                        }
                        _ => None,
                    };
                    layers.push(Layer {
                        mixer,
                        ln1: norm1(&format!("{l}.input_layernorm.weight"))?,
                        ln2: norm1(&format!("{l}.post_attention_layernorm.weight"))?,
                        post1: None,
                        post2: None,
                        w_gate_up,
                        w_down,
                        inter: d.ip,
                        ple: None,
                        mhc,
                    });
                }
                place.set(None);
                inv_freq = up32(&cfg.rope()?.0)?;
                act_len = (nh * hd).max(cfg.linear_num_value_heads * 128);
                embed = if shard.first() { Some(load_mat(&[format!("{p}.embed_tokens.weight")], cfg.hidden_size, true, None)?.0) } else { None };
                lm_head = if !shard.head || *tied { None } else { Some(load_mat(&["lm_head.weight".into()], cfg.hidden_size, false, None)?.0) };
                final_norm = norm1(&format!("{p}.norm.weight"))?;
                if shard.first() && w.contains_key("mtp.fc.weight") && !kvz {
                    let h = cfg.hidden_size;
                    // fc [h][2h] = [embedding half | hidden half].
                    let fc = g("mtp.fc.weight")?.bf16()?;
                    let half = |o: usize| fc.chunks_exact(2 * h).flat_map(|r| r[o..o + h].iter().copied()).collect::<Vec<u16>>();
                    let a = "mtp.layers.0.self_attn";
                    let (w_in, n_in) = load_mat(&[format!("{a}.q_proj.weight"), format!("{a}.k_proj.weight"), format!("{a}.v_proj.weight")], h, false, None)?;
                    let vocab: usize = std::env::var("AMAF_MTP_VOCAB").ok().map(|v| v.parse()).transpose()?.unwrap_or(32768);
                    let vocab = (vocab.min(cfg.vocab_size) / HZ_ROWS * HZ_ROWS).max(HZ_ROWS);
                    // A BF16 target on this GPU: its matrix starts with these rows.
                    let shared = matches!(if *tied { embed.as_ref() } else { lm_head.as_ref() }, Some(Mat::Bf(_)));
                    let head = if shared {
                        None
                    } else {
                        let v = g(if *tied { "model.language_model.embed_tokens.weight" } else { "lm_head.weight" })?.bf16()?;
                        Some(from_bf16(v[..vocab * h].to_vec(), h, false)?.0)
                    };
                    mtp = Some(MtpHead {
                        fc_e: from_bf16(half(0), h, false)?.0,
                        fc_h: from_bf16(half(h), h, false)?.0,
                        norm_e: norm1("mtp.pre_fc_norm_embedding.weight")?,
                        norm_h: norm1("mtp.pre_fc_norm_hidden.weight")?,
                        attn: AttnLayer {
                            w_in,
                            w_out: load_mat(&[format!("{a}.o_proj.weight")], nh * hd, false, None)?.0,
                            q_w1: norm1(&format!("{a}.q_norm.weight"))?,
                            k_w1: norm1(&format!("{a}.k_norm.weight"))?,
                            kc: stream.alloc_zeros(kv_len(nkv, MAX_CONTEXT, hd, false))?,
                            vc: stream.alloc_zeros(kv_len(nkv, MAX_CONTEXT, hd, false))?,
                            n_in: n_in as i32,
                        },
                        ln1: norm1("mtp.layers.0.input_layernorm.weight")?,
                        ln2: norm1("mtp.layers.0.post_attention_layernorm.weight")?,
                        w_gate_up: load_mat(&["mtp.layers.0.mlp.gate_proj.weight".into(), "mtp.layers.0.mlp.up_proj.weight".into()], h, false, None)?.0,
                        w_down: load_mat(&["mtp.layers.0.mlp.down_proj.weight".into()], cfg.intermediate_size, false, None)?.0,
                        norm: norm1("mtp.norm.weight")?,
                        head,
                        vocab,
                        mtok: stream.alloc_zeros(SPEC_T)?,
                        mpos: stream.alloc_zeros(SPEC_T)?,
                        dlogits: stream.alloc_zeros(vocab)?,
                        ctok: stream.alloc_zeros(MTP_CHAIN + 1)?,
                        cpos: stream.alloc_zeros(1)?,
                        chain: None,
                        redo: None,
                        src: None,
                    });
                }
            }
            Arch::Llama(c) if c.family == Family::Gemma4 => {
                let gm = c.gemma.as_ref().unwrap();
                ensure!([d.hidden, d.ip, d.qp].iter().all(|k| k % 256 == 0), "Gemma 4: K % 256 != 0 not wired yet");
                let (hp, p) = (d.hp, "model.language_model");
                let mut mirrors = HashMap::new();
                let mut boundary_scale = 0.;
                if !shard.first() || shard.return_head {
                    let prev = if shard.return_head { c.num_hidden_layers - 1 } else { shard.layers.start - 1 };
                    let l = format!("{p}.layers.{prev}");
                    boundary_norm = Some(norm_w(&format!("{l}.post_per_layer_input_norm.weight"), hp)?);
                    boundary_scale = g(&format!("{l}.layer_scalar"))?.f32()?[0];
                }
                for (i, kind) in c.layers.iter().enumerate().filter(|(i, _)| shard.layers.contains(i)) {
                    place.set(placer.at(i, &ctx)?);
                    let l = format!("{p}.layers.{i}");
                    let a = format!("{l}.self_attn");
                    let LayerKind::Attn { window, rope } = *kind else { anyhow::bail!("Gemma 4: layer {i} is not attention") };
                    let (lhd, donor) = (gm.layer_hd[i], gm.kv_donor[i]);
                    if let Some(dn) = donor.filter(|dn| !shard.layers.contains(dn)) {
                        ensure!(!kvz, "Gemma KVZ requires shared KV layers and donors on one GPU");
                        if let std::collections::hash_map::Entry::Vacant(e) = mirrors.entry(dn) {
                            let n = kv_len(nkv, d.ctx, lhd, false);
                            e.insert((stream.alloc_zeros(n)?, stream.alloc_zeros(n)?));
                        }
                    }
                    let mut names = vec![format!("{a}.q_proj.weight")];
                    if donor.is_none() {
                        names.extend([format!("{a}.k_proj.weight"), format!("{a}.v_proj.weight")]);
                    }
                    let (w_in, n_in) = load_mat_k(&names, d.hidden, hp, false, None)?;
                    let (w_out, _) = load_mat_k(&[format!("{a}.o_proj.weight")], nh * lhd, nh * lhd, false, None)?;
                    let rows = rows_of(i);
                    ensure!(donor.is_none_or(|dn| rows_of(dn) == rows), "Gemma 4: layer {i} shares the KV of a layer with another window");
                    let kv = if donor.is_none() { kv_len(nkv, rows, lhd, kvz) } else { 8 };
                    let mixer = Mixer::Std(StdAttnLayer {
                        w_in,
                        w_out,
                        bias: None,
                        q_norm: Some(norm_w(&format!("{a}.q_norm.weight"), lhd)?),
                        k_norm: if donor.is_none() { Some(norm_w(&format!("{a}.k_norm.weight"), lhd)?) } else { None },
                        kc: stream.alloc_zeros(kv)?,
                        vc: stream.alloc_zeros(kv)?,
                        n_in: n_in as i32,
                        window,
                        rope,
                        gate: 0,
                        hd: lhd,
                        rows,
                        donor,
                        kv_loops: Vec::new(),
                    });
                    let inter = gm.layer_inter[i];
                    let m = format!("{l}.mlp");
                    let (w_gate_up, _) = load_mat_k(&[format!("{m}.gate_proj.weight"), format!("{m}.up_proj.weight")], d.hidden, hp, false, None)?;
                    let (w_down, _) = load_mat_k(&[format!("{m}.down_proj.weight")], inter, inter, false, None)?;
                    // Small, and not among the matrices the CPU can take over (`cpu_mats`).
                    place.set(None);
                    let ple = PleLayer {
                        gate: load_mat_k(&[format!("{l}.per_layer_input_gate.weight")], d.hidden, hp, false, None)?.0,
                        proj: load_mat_k(&[format!("{l}.per_layer_projection.weight")], gm.ple_dim, gm.ple_dim, false, None)?.0,
                        norm: norm_w(&format!("{l}.post_per_layer_input_norm.weight"), hp)?,
                        scalar: g(&format!("{l}.layer_scalar"))?.f32()?[0],
                    };
                    let nw = |n: &str| norm_w(&format!("{l}.{n}.weight"), hp);
                    layers.push(Layer {
                        mixer,
                        ln1: nw("input_layernorm")?,
                        ln2: nw("pre_feedforward_layernorm")?,
                        post1: Some(nw("post_attention_layernorm")?),
                        post2: Some(nw("post_feedforward_layernorm")?),
                        w_gate_up,
                        w_down,
                        inter,
                        ple: Some(ple),
                        mhc: None,
                    });
                }
                place.set(None);
                inv_freq = up32(&c.inv_freq)?;
                for r in &c.ropes {
                    ropes.push(up32(r)?);
                }
                act_len = d.qp.max(d.hidden);
                embed = if shard.first() { Some(load_mat_k(&[format!("{p}.embed_tokens.weight")], d.hidden, hp, true, None)?.0) } else { None };
                ensure!(c.tie_word_embeddings, "Gemma 4 with an untied lm_head is not supported");
                lm_head = None;
                final_norm = norm_w(&format!("{p}.norm.weight"), hp)?;
                let nl = c.num_hidden_layers;
                let t = g(&format!("{p}.embed_tokens_per_layer.weight"))?;
                ensure!(t.dtype == "BF16" && t.shape == [c.vocab_size, nl * gm.ple_dim], "embed_tokens_per_layer: {} {:?}", t.dtype, t.shape);
                ctx.bind_to_thread()?;
                let ple_file = bits.map(|_| bitsplit::PleFile::new(t, &stream)).transpose()?;
                let table = match &ple_file {
                    Some(f) => Some(f.rows(bitsplit::PLE_ROWS)?),
                    None => shard.first().then(|| Pinned::from_tensor(t, c.vocab_size * nl * gm.ple_dim * 2)).transpose()?,
                };
                gemma = Some(GemmaState {
                    proj: if shard.first() {
                        Some(load_mat_k(&[format!("{p}.per_layer_model_projection.weight")], d.hidden, hp, false, None)?.0)
                    } else {
                        None
                    },
                    boundary_scale,
                    mirrors,
                    norm: norm_w(&format!("{p}.per_layer_projection_norm.weight"), gm.ple_dim)?,
                    table,
                    ple_file,
                    raw: stream.alloc_zeros(nl * gm.ple_dim)?,
                    buf: stream.alloc_zeros(nl * 2 * gm.ple_dim)?,
                    // transformers scales by the bf16-cast sqrt(hidden).
                    embed_scale: f32::from_bits(((d.hidden as f32).sqrt().to_bits() + 0x7fff + (((d.hidden as f32).sqrt().to_bits() >> 16) & 1)) & 0xffff0000),
                    softcap: gm.softcap,
                });
            }
            Arch::Llama(c) => {
                // K % 256 != 0: native layout or zero padding to multiples of 256, whichever
                // takes fewer decode windows (gemv_windows); the native loop (mega_hz_anyk)
                // costs ~5 % more per window. AMAF_HZ_KPAD=0/1 forces the choice. The same
                // choice without --hz keeps both builds summing in the same order.
                let (h, inter, q) = (d.hidden, d.inter, nh * hd);
                if [h, inter, q].iter().any(|k| k % 256 != 0) {
                    let p = |k: usize| k.next_multiple_of(256);
                    let est = |n: usize, k: usize| amafloat_core::hgemv::gemv_windows(n, k, HZ_ROWS, slices_for(n, k), nw);
                    // o_proj reads `act`, whose tail past nh * hd stays zero: in the native
                    // layout it is padded alone when that is cheaper (small matrices, where
                    // the dummy chunks of unaligned slices cost more than the padding).
                    let qn = if est(h, p(q)) < est(h, q) { p(q) } else { q };
                    let layer = |h: usize, i: usize, q: usize| est((nh + 2 * nkv) * hd, h) + est(h, q) + est(2 * i, h) + est(h, i);
                    let native = (c.num_hidden_layers * layer(h, inter, qn) + est(c.vocab_size, h)) * 105 / 100;
                    let padded = c.num_hidden_layers * layer(p(h), p(inter), p(q)) + est(c.vocab_size, p(h));
                    d.kpad = match std::env::var("AMAF_HZ_KPAD").as_deref() {
                        Ok("1") => true,
                        Ok("0") => false,
                        _ => padded < native,
                    };
                    if hz {
                        let how = if d.kpad { "zero-padded to multiples of 256" } else { "native layout" };
                        eprintln!("--hz: K % 256 != 0, {how} (decode windows: native {native}, padded {padded})");
                    }
                    if d.kpad {
                        if hz {
                            (d.hp, d.ip, d.qp) = (p(h), p(inter), p(q));
                        }
                    } else {
                        d.qp = qn;
                    }
                }
                let hp = d.hp;
                let lfm = c.family == Family::Lfm3;
                let muse = c.family == Family::Muse;
                let pre = if muse { "model.language_model" } else { "model" };
                // Muse Glimmer: centred hidden norms (1 + w), zero-padded to hp.
                let hnorm = |n: &str| -> Result<CudaSlice<f32>> {
                    if !muse {
                        return norm_w(n, hp);
                    }
                    let mut v: Vec<f32> = g(n)?.f32()?.iter().map(|x| 1.0 + x).collect();
                    v.resize(hp, 0.0);
                    Ok(up32(&v)?)
                };
                let (p1, p2) = if muse { ("post_attention_layernorm", "post_feedforward_layernorm") } else { ("post_operator_norm", "post_ffn_norm") };
                if d.sandwich && (!shard.first() || shard.return_head) {
                    let previous = if shard.return_head { c.num_hidden_layers - 1 } else { shard.layers.start - 1 };
                    boundary_norm = Some(hnorm(&format!("{pre}.layers.{previous}.{p2}.weight"))?);
                }
                for (i, kind) in c.layers.iter().enumerate().filter(|(i, _)| shard.layers.contains(i)) {
                    place.set(placer.at(i, &ctx)?);
                    let l = format!("{pre}.layers.{i}");
                    let a = format!("{l}.self_attn");
                    let mixer = match *kind {
                        LayerKind::Attn { window, rope } => {
                            let qkv = |s: &str| ["q", "k", "v"].map(|x| format!("{a}.{x}_proj.{s}"));
                            let mut names = if c.fused { vec![format!("{a}.qkv_proj.weight")] } else { qkv("weight").to_vec() };
                            if lfm || muse {
                                names.push(format!("{a}.gate_proj.weight"));
                            }
                            let (w_in, n_in) = load_mat_k(&names, d.hidden, hp, false, None)?;
                            let bias = if w.contains_key(&qkv("bias")[0]) {
                                let mut b = Vec::with_capacity(n_in);
                                for n in qkv("bias") {
                                    b.extend(g(&n)?.f32()?);
                                }
                                ensure!(b.len() == n_in, "q/k/v bias length");
                                Some(up32(&b)?)
                            } else {
                                None
                            };
                            let (w_out, _) = load_mat_k(&[format!("{a}.o_proj.weight")], nh * hd, d.qp, false, None)?;
                            let qk = |x: &str| -> Result<Option<CudaSlice<f32>>> {
                                if let Some(m) = &c.muse {
                                    // Weightless q / k norms; q then times qk_scale_factor
                                    // (bf16(bf16(x * inv) * s), as transformers rounds).
                                    let s = if x == "q" { m.qk_scale } else { 1.0 };
                                    return Ok(Some(up32(&vec![s; hd])?));
                                }
                                let n = format!("{a}.{x}_norm.weight");
                                if w.contains_key(&n) { Ok(Some(norm_w(&n, hd)?)) } else { Ok(None) }
                            };
                            Mixer::Std(StdAttnLayer {
                                w_in,
                                w_out,
                                bias,
                                q_norm: qk("q")?,
                                k_norm: qk("k")?,
                                kc: stream.alloc_zeros(kv_len(nkv, rows_of(i), hd, kvz))?,
                                vc: stream.alloc_zeros(kv_len(nkv, rows_of(i), hd, kvz))?,
                                n_in: n_in as i32,
                                window,
                                rope,
                                gate: if muse { 2 } else { lfm as i32 },
                                hd,
                                rows: rows_of(i),
                                donor: None,
                                kv_loops: (1..d.loops)
                                    .map(|_| Ok((stream.alloc_zeros(kv_len(nkv, rows_of(i), hd, kvz))?, stream.alloc_zeros(kv_len(nkv, rows_of(i), hd, kvz))?)))
                                    .collect::<Result<_>>()?,
                            })
                        }
                        LayerKind::Conv => {
                            let cv = format!("{l}.conv");
                            let (w_in, n_in) = load_mat_k(&[format!("{cv}.in_proj.weight")], d.hidden, hp, false, None)?;
                            ensure!(n_in == 3 * d.hidden, "{cv}.in_proj: {n_in} rows");
                            let (w_out, _) = load_mat_k(&[format!("{cv}.out_proj.weight")], d.hidden, hp, false, None)?;
                            let wd = c.conv_width;
                            ensure!((1..=8).contains(&wd), "conv width {wd} > 8");
                            let cw = g(&format!("{cv}.conv.weight"))?.f32()?;
                            ensure!(cw.len() == d.hidden * wd, "{cv}.conv.weight size");
                            let mut cw8 = vec![0.0f32; d.hidden * 8];
                            for (ch, taps) in cw.chunks_exact(wd).enumerate() {
                                cw8[ch * 8..ch * 8 + wd].copy_from_slice(taps);
                            }
                            Mixer::Conv(ConvLayer { w_in, w_out, conv_w: up32(&cw8)?, ring: stream.alloc_zeros(d.hidden * 16)?, n_in: n_in as i32 })
                        }
                    };
                    let gu_rows = (d.ip != d.inter).then_some(d.ip);
                    let (gate, up, down, ln1, ln2) = if lfm {
                        ("feed_forward.w1", "feed_forward.w3", "feed_forward.w2", "operator_norm", "ffn_norm")
                    } else if muse {
                        ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj", "input_layernorm", "pre_feedforward_layernorm")
                    } else {
                        ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj", "input_layernorm", "post_attention_layernorm")
                    };
                    let gu_names =
                        if c.fused { vec![format!("{l}.mlp.gate_up_proj.weight")] } else { vec![format!("{l}.{gate}.weight"), format!("{l}.{up}.weight")] };
                    ensure!(!c.fused || gu_rows.is_none(), "fused gate_up_proj with padded rows");
                    let (w_gate_up, _) = load_mat_k(&gu_names, d.hidden, hp, false, gu_rows)?;
                    let (w_down, _) = load_mat_k(&[format!("{l}.{down}.weight")], d.inter, d.ip, false, None)?;
                    let post = |n: &str| -> Result<Option<CudaSlice<f32>>> { if d.sandwich { Ok(Some(hnorm(&format!("{l}.{n}.weight"))?)) } else { Ok(None) } };
                    layers.push(Layer {
                        mixer,
                        ln1: hnorm(&format!("{l}.{ln1}.weight"))?,
                        ln2: hnorm(&format!("{l}.{ln2}.weight"))?,
                        post1: post(p1)?,
                        post2: post(p2)?,
                        w_gate_up,
                        w_down,
                        inter: d.ip,
                        ple: None,
                        mhc: None,
                    });
                }
                place.set(None);
                inv_freq = up32(&c.inv_freq)?;
                for i in 0..c.ropes.len() {
                    ropes.push(up32(&c.kernel_rope(i, hd))?);
                }
                act_len = d.qp.max(d.hidden);
                ensure!(
                    !c.rows_input || (!shard.split() && !d.sandwich && !c.tie_word_embeddings),
                    "embedding input: one GPU, pre-norm Llama layers and an untied lm_head"
                );
                embed =
                    if shard.first() && !c.rows_input { Some(load_mat_k(&[format!("{pre}.embed_tokens.weight")], d.hidden, hp, true, None)?.0) } else { None };
                lm_head = if !shard.head || c.tie_word_embeddings { None } else { Some(load_mat_k(&["lm_head.weight".into()], d.hidden, hp, false, None)?.0) };
                // (Muse Glimmer: the final norm is a plain w * x * inv.)
                final_norm = norm_w(&if lfm { "model.embedding_norm.weight".to_string() } else { format!("{pre}.norm.weight") }, hp)?;
            }
        }

        let max_in = layers.iter().map(|l| l.mixer.mats().2 as usize).chain([2 * d.ip]).chain(mtp.iter().map(|t| t.attn.n_in as usize)).max().unwrap();
        Ok(Self {
            shard,
            boundary_norm,
            embed,
            lm_head,
            mat_layout: lay,
            variants: Vec::new(),
            variant: None,
            lfm3: matches!(arch, Arch::Llama(c) if c.family == Family::Lfm3) && !d.kpad,
            hz,
            hz2,
            final_norm,
            inv_freq,
            ropes,
            h: stream.alloc_zeros(d.hp)?,
            // SenseNova-Loop: two residual streams, the block input and its coefficients (mhc_op).
            h2: stream.alloc_zeros(if layers.iter().any(|l| l.mhc.is_some()) { 3 * d.hidden + 24 } else { d.hp })?,
            proj: stream.alloc_zeros(max_in)?,
            act: stream.alloc_zeros(act_len)?,
            tmp: stream.alloc_zeros(d.hidden.max(d.inter))?,
            qbuf: stream.alloc_zeros(nh * hd)?,
            logits: stream.alloc_zeros(d.vocab)?,
            inp: if matches!(arch, Arch::Llama(c) if c.rows_input) { Some(stream.alloc_zeros(d.hp)?) } else { None },
            pv: stream.alloc_zeros(ARGMAX_PARTS as usize)?,
            pi: stream.alloc_zeros(ARGMAX_PARTS as usize)?,
            tok: stream.alloc_zeros(1)?,
            pos: stream.alloc_zeros(1)?,
            layers,
            k,
            stream,
            _ctx: ctx,
            graph: None,
            mega: None,
            cpu_plan: None,
            prefill: None,
            split_part: None,
            split_bits: None,
            attn_part: None,
            pf_tried: false,
            cap_ids: Vec::new(),
            cap_step: None,
            cap_pf: None,
            dflash: None,
            assist: None,
            assist_src: None,
            spec_pair: None,
            spec_xcap: None,
            spec: None,
            spec_tried: false,
            lanes: None,
            heads: Vec::new(),
            head: 0,
            gemma,
            mtp,
            kvz_on: kvz,
            kvz: None,
            host_pos: 0,
            ring_pos: RingPos::default(),
            sms,
            nw,
            split,
            d,
        })
    }
}
