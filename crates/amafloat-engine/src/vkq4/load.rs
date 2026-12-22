//! Checkpoint loading, memory layout, and graph construction for `VkQ4`.
use super::*;

impl VkQ4 {
    /// `expert_budget`: device bytes for routed experts (None: free device memory minus
    /// `reserve` and the rest of the model); with `expert_cache` the budget holds copies of the
    /// most used experts. `kv_host`: KV caches in host-visible memory; `kvz`: KVZ caches.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        cfg: &Config,
        hz: bool,
        kvz: bool,
        kv_host: bool,
        expert_cache: bool,
        ctx: usize,
        api: Api,
        device: Option<usize>,
        mut w: HashMap<String, RawTensor>,
        expert_budget: Option<usize>,
        reserve: usize,
    ) -> Result<Self> {
        let vk = Gpu::new(api, device)?;
        ensure!(vk.ops, "{}: the {} engine needs bufferDeviceAddress, scalarBlockLayout and 16-bit storage (Vulkan 1.2) / Metal 3", vk.name, vk.api.name());
        let c = cfg;
        let (h, ns) = (c.hidden_size, c.hc_count);
        let nsh = ns * h;
        let (nh, nkv, hd) = (c.num_attention_heads, c.num_key_value_heads, c.head_dim);
        let (nk, nv, dk, dv) = (c.linear_num_key_heads, c.linear_num_value_heads, c.linear_key_head_dim, c.linear_value_head_dim);
        let (ne, topk, im, si) = (c.num_experts, c.num_experts_per_tok, c.moe_intermediate_size, c.shared_expert_intermediate_size);
        let (ni, di, ratio) = (c.indexer_n_heads, c.indexer_head_dim, c.indexer_compress_ratio);
        let lr = c.hc_lowrank;
        ensure!(hd == 256, "qwen4 vulkan: head_dim {hd} (the attention kernel needs 256)");
        ensure!(dk == 128 && dv == 128, "qwen4 vulkan: linear head dims must be 128");
        ensure!(di <= 256 && h <= 4096 && nv * dv <= 4096, "qwen4 vulkan: dims too large");
        ensure!(si == im, "qwen4 vulkan: shared expert size {si} != expert size {im}");
        ensure!(topk <= 16 && ne <= 1024, "qwen4 vulkan: at most 16 of 1024 experts");
        ensure!(c.ple_conv_kernel_size == 4 && c.linear_conv_kernel_dim == 4, "qwen4 vulkan: conv kernel 4 only");
        ensure!([h, nsh, lr, im, nh * hd, nv * dv].iter().all(|k| k % 8 == 0), "qwen4 vulkan: dims must be multiples of 8");
        let maxt = ctx.next_multiple_of(ratio);
        let (budget_g, eps) = (c.indexer_budget / ratio, c.rms_norm_eps as f32);
        let nw = vk.warps();
        let enc = Enc { hz, nw };
        let mut mem = Mem::default();
        let mut state_bufs = Vec::new();
        let p = "model.language_model";
        let kvb = kv_bytes(nkv, maxt, hd, kvz);
        let n_attn_layers = (0..c.num_hidden_layers).filter(|&l| c.is_attn(l)).count();
        let kv_bytes = n_attn_layers * (2 * kvb + di * maxt * 2);
        let dl_host = vk.unified;

        let expert_budget = match expert_budget {
            Some(b) => b,
            None => {
                let free = match vk.device_budget() {
                    Some((used, budget)) => budget.saturating_sub(used) as usize,
                    None => vk.memory().0 as usize,
                };
                let other: usize = w
                    .iter()
                    .filter(|(n, _)| !n.contains(".experts.") && !n.contains("ngram_embedding"))
                    .map(|(_, t)| t.shape.iter().product::<usize>() * 2)
                    .sum();
                free.saturating_sub(reserve + other + if kv_host { 0 } else { kv_bytes })
            }
        };

        let n_delta = 2 * nk * dk + 2 * nv * dv + 2 * nv;
        let n_attn = nh * 2 * hd + 2 * nkv * hd + ni * di + di;
        let n1 = (ne + 2 * si + 1).next_multiple_of(HZ_ROWS);
        let proj_n = n_delta.max(n_attn).max(n1).max(nsh + h).next_multiple_of(HZ_ROWS);
        let rd = 2 * c.inv_freq().len();
        let d = Dims {
            h,
            ns,
            lr,
            nh,
            nkv,
            hd,
            nk,
            nv,
            dk,
            dv,
            ne,
            topk,
            im,
            si,
            ni,
            di,
            ratio,
            budget_g,
            rd,
            maxt,
            eps,
            norm_topk: c.norm_topk_prob,
            vocab: c.vocab_size,
        };
        let mut acts = Vec::new();
        let mut z = |n: usize| -> Result<u64> {
            let a = mem.zeros(&vk, n)?.0;
            acts.push((a, n));
            Ok(a)
        };
        let mut b = Bufs {
            hs: z(nsh * 2)?,
            xn: z(nsh * 2)?,
            hcd: z((lr + ns).next_multiple_of(HZ_ROWS) * 2)?,
            hcu: z(nsh * 2)?,
            mixed: z(h * 2)?,
            proj: z(proj_n * 2)?,
            act: z((nv * dv).max(nh * hd) * 2)?,
            yb: z(h * 2)?,
            gu: z(topk * 2 * im * 2)?,
            ybuf: z((topk + 1) * h * 2)?,
            route: z(32 * 4)?,
            acts: Vec::new(),
        };
        b.acts = acts.iter().map(|&(addr, size)| Act { addr, size, host: false }).collect();
        // QSA scratch (prefill: consumed by the same token's QSA ops, token by token).
        let iscore = mem.zeros(&vk, maxt / ratio * 4)?.0;
        let isel = mem.zeros(&vk, budget_g.max(1) * 4)?.0;
        let table = rope_table(&vk, &c.inv_freq(), maxt)?;

        let bf = |t: RawTensor| t.bf16();
        let f32v = |t: RawTensor| t.f32();
        let hc = |mem: &mut Mem, w: &mut HashMap<String, RawTensor>, pre: &str, inject: bool| -> Result<Hc> {
            let norm = mem.f32s(&vk, &w1p(&f32v(rm(w, &format!("{pre}.hc_norm.weight"))?)?, nsh))?;
            let mut dn = bf(rm(w, &format!("{pre}.input_mix_weight_down.weight"))?)?;
            pad4(&mut dn, nsh);
            if inject {
                dn.extend(bf(rm(w, &format!("{pre}.block_inject_weight.weight"))?)?);
            }
            let n_down = (dn.len() / nsh).next_multiple_of(HZ_ROWS) as i32;
            let down = enc.mat(mem, &vk, dn, nsh, None)?;
            let up = enc.mat(mem, &vk, bf(rm(w, &format!("{pre}.input_mix_weight_up.weight"))?)?, lr, None)?;
            Ok(Hc { norm, down, n_down, up })
        };

        let mut expert_used = 0usize;
        let mut xls: Vec<XLayer> = Vec::new();
        let (mut experts_dev, mut experts_host) = (0usize, 0usize);
        let mut ples = Vec::new();
        let mut layers = Vec::with_capacity(c.num_hidden_layers);
        for i in 0..c.num_hidden_layers {
            let l = format!("{p}.layers.{i}");
            let ple = if c.ple_layer_ids.contains(&(i + 1)) {
                let host = qwen4::load_ple(&mut w, &format!("{l}.ple"))?;
                let k_emb = host.key_proj.shape[1];
                let mut kv = host.key_proj.data().to_vec();
                kv.extend_from_slice(host.value_proj.data());
                let n_kv = kv.len() / k_emb;
                let pl = PleL {
                    kv: enc.mat(&mut mem, &vk, kv, k_emb, None)?,
                    n_kv: n_kv as i32,
                    k_emb: k_emb as i32,
                    norm_key: mem.f32s(&vk, &w1p(&host.norm_key, nsh))?,
                    norm_query: mem.f32s(&vk, &w1p(&host.norm_query, nsh))?,
                    norm_conv: mem.f32s(&vk, &w1p(&host.norm_conv, nsh))?,
                    conv_w: mem.f32s(&vk, &host.conv_w)?,
                    ring: {
                        let (a, i) = mem.zeros(&vk, nsh * 16 * 4)?;
                        state_bufs.push((i, Q4Part::Full));
                        a
                    },
                };
                ples.push((host, vk.alloc_host(k_emb * 2, false)?));
                Some(pl)
            } else {
                None
            };
            let attn_hc = hc(&mut mem, &mut w, &format!("{l}.attn_hyper_connection"), true)?;
            let mlp_hc = hc(&mut mem, &mut w, &format!("{l}.mlp_hyper_connection"), true)?;
            let w = &mut w;
            let mixer = if c.is_attn(i) {
                let a = format!("{l}.self_attn");
                let mut v = Vec::new();
                for n in ["q_proj", "k_proj", "v_proj", "indexer.index_qk_proj"] {
                    v.extend(bf(rm(w, &format!("{a}.{n}.weight"))?)?);
                }
                ensure!(v.len() == n_attn * h, "{a}: projection sizes");
                let mut st = |n: usize, host: bool, part| -> Result<u64> {
                    let (a, i) = if host { mem.zeros_host(&vk, n)? } else { mem.zeros(&vk, n)? };
                    state_bufs.push((i, part));
                    Ok(a)
                };
                let (kc, vc) = (st(kvb, kv_host, Q4Part::Kv)?, st(kvb, kv_host, Q4Part::Kv)?);
                let (icomp, itail) = (st(maxt / ratio * di * 2, kv_host, Q4Part::Index)?, st((ratio + 8) * di * 2, false, Q4Part::Tail)?);
                Mixer::Attn(Attn {
                    w_in: enc.mat(&mut mem, &vk, v, h, None)?,
                    n_in: n_attn.next_multiple_of(HZ_ROWS) as i32,
                    w_o: enc.mat(&mut mem, &vk, bf(rm(w, &format!("{a}.o_proj.weight"))?)?, nh * hd, None)?,
                    q_norm: mem.f32s(&vk, &w1p(&f32v(rm(w, &format!("{a}.q_norm.weight"))?)?, hd))?,
                    k_norm: mem.f32s(&vk, &w1p(&f32v(rm(w, &format!("{a}.k_norm.weight"))?)?, hd))?,
                    iq_norm: mem.f32s(&vk, &w1p(&f32v(rm(w, &format!("{a}.indexer.q_layernorm.weight"))?)?, di))?,
                    ik_norm: mem.f32s(&vk, &w1p(&f32v(rm(w, &format!("{a}.indexer.k_layernorm.weight"))?)?, di))?,
                    kc,
                    vc,
                    icomp,
                    itail,
                })
            } else {
                let a = format!("{l}.linear_attn");
                let mut v = Vec::new();
                for n in ["in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"] {
                    v.extend(bf(rm(w, &format!("{a}.{n}.weight"))?)?);
                }
                ensure!(v.len() == n_delta * h, "{a}: projection sizes");
                let conv_dim = 2 * nk * dk + nv * dv;
                let (ring, ri) = mem.zeros(&vk, conv_dim * 4 * 4)?;
                let (state, si_) = mem.zeros(&vk, nv * dk * dv * 4)?;
                state_bufs.extend([(ri, Q4Part::Full), (si_, Q4Part::Full)]);
                let a_log = f32v(rm(w, &format!("{a}.A_log"))?)?;
                Mixer::Delta(Delta {
                    w_in: enc.mat(&mut mem, &vk, v, h, None)?,
                    n_in: n_delta.next_multiple_of(HZ_ROWS) as i32,
                    w_out: enc.mat(&mut mem, &vk, bf(rm(w, &format!("{a}.out_proj.weight"))?)?, nv * dv, None)?,
                    conv_w: mem.f32s(&vk, &f32v(rm(w, &format!("{a}.conv1d.weight"))?)?)?,
                    neg_a: mem.f32s(&vk, &a_log.iter().map(|x| -x.exp()).collect::<Vec<_>>())?,
                    dt_bias: mem.f32s(&vk, &f32v(rm(w, &format!("{a}.dt_bias"))?)?)?,
                    norm_w: mem.f32s(&vk, &f32v(rm(w, &format!("{a}.norm.weight"))?)?)?,
                    ring,
                    state,
                })
            };
            // MoE: router + shared expert in one GEMV; the routed experts.
            let m = format!("{l}.mlp");
            let mut v = bf(rm(w, &format!("{m}.gate.weight"))?)?;
            for n in ["shared_expert.gate_proj", "shared_expert.up_proj", "shared_expert_gate"] {
                v.extend(bf(rm(w, &format!("{m}.{n}.weight"))?)?);
            }
            let w1 = enc.mat(&mut mem, &vk, v, h, None)?;
            let gu_t = bf(rm(w, &format!("{m}.experts.gate_up_proj"))?)?;
            let dn_t = bf(rm(w, &format!("{m}.experts.down_proj"))?)?;
            ensure!(gu_t.len() == ne * 2 * im * h && dn_t.len() == ne * h * im, "{m}: expert sizes");
            let sh_dn = bf(rm(w, &format!("{m}.shared_expert.down_proj.weight"))?)?;
            let u_up = (2 * nw).div_ceil(topk).clamp(1, 2 * im / HZ_ROWS);
            let u_down = (2 * nw).div_ceil(topk + 1).clamp(1, h / HZ_ROWS);
            // The layer's experts in one buffer: device memory while the budget lasts.
            let (gate_up, down, bytes, host) = if hz {
                let enc_all = |t: &[u16], n: usize, k: usize, s: usize| -> Result<Vec<amafloat_core::hgemv::HgemvLayout>> {
                    t.par_chunks(n * k).map(|e| Enc::encode(e, n, k, s)).collect()
                };
                let lg = enc_all(&gu_t, 2 * im, h, u_up)?;
                let ld = enc_all(&dn_t, h, im, u_down)?;
                let all: Vec<(&amafloat_core::hgemv::HgemvLayout, usize)> = lg.iter().map(|l| (l, 2 * im)).chain(ld.iter().map(|l| (l, h))).collect();
                // [stream | lo] of every matrix, 256-byte aligned.
                let mut buf = Vec::new();
                let mut offs = Vec::new();
                for (l, _) in &all {
                    for part in [bytemuck::cast_slice::<u32, u8>(&l.stream), &l.lo[..]] {
                        buf.resize(buf.len().next_multiple_of(256), 0);
                        offs.push(buf.len() as u64);
                        buf.extend_from_slice(part);
                    }
                }
                let host = expert_cache || expert_used + buf.len() > expert_budget;
                let (base, src) = mem.put_i(&vk, &buf, host, dl_host)?;
                let mut recs = Vec::new();
                for (j, (l, n)) in all.iter().enumerate() {
                    recs.push(Enc::rec(&mut mem, &vk, l, base + offs[2 * j], base + offs[2 * j + 1], *n)?);
                }
                let (gt, gti) = mem.put_i(&vk, bytemuck::cast_slice(&recs[..ne]), false, false)?;
                let (dt, dti) = mem.put_i(&vk, bytemuck::cast_slice(&recs[ne..]), false, false)?;
                if expert_cache {
                    // Expert e: [stream | lo] of its gate_up (matrix e) and down (ne + e) layouts.
                    let parts = (0..ne)
                        .map(|e| {
                            [e, ne + e]
                                .iter()
                                .flat_map(|&j| [(offs[2 * j] as usize, all[j].0.stream.len() * 4), (offs[2 * j + 1] as usize, all[j].0.lo.len())])
                                .collect()
                        })
                        .collect();
                    xls.push(XLayer { src, base, tabs: [gti, dti], parts, recs: (0..ne).map(|e| [recs[e], recs[ne + e]]).collect() });
                }
                (gt, dt, buf.len(), host)
            } else {
                let (gb, db): (&[u8], &[u8]) = (bytemuck::cast_slice(&gu_t), bytemuck::cast_slice(&dn_t));
                let bytes = gb.len() + db.len();
                let host = expert_cache || expert_used + bytes > expert_budget;
                let mut buf = Vec::with_capacity(bytes);
                buf.extend_from_slice(gb);
                buf.extend_from_slice(db);
                let (base, src) = mem.put_i(&vk, &buf, host, dl_host)?;
                let (sg, sd) = (gb.len() / ne, db.len() / ne);
                let gp: Vec<u64> = (0..ne).map(|e| base + (e * sg) as u64).collect();
                let dp: Vec<u64> = (0..ne).map(|e| base + (gb.len() + e * sd) as u64).collect();
                let (gt, gti) = mem.put_i(&vk, bytemuck::cast_slice(&gp), false, false)?;
                let (dt, dti) = mem.put_i(&vk, bytemuck::cast_slice(&dp), false, false)?;
                if expert_cache {
                    let parts = (0..ne).map(|e| vec![(e * sg, sg), (gb.len() + e * sd, sd)]).collect();
                    let r1 = |p: u64| [p, 0, 0, 0, 0, 0];
                    xls.push(XLayer { src, base, tabs: [gti, dti], parts, recs: (0..ne).map(|e| [r1(gp[e]), r1(dp[e])]).collect() });
                }
                (gt, dt, bytes, host)
            };
            if host {
                experts_host += bytes;
            } else {
                expert_used += bytes;
                experts_dev += bytes;
            }
            let sh_down = enc.mat(&mut mem, &vk, sh_dn, im, Some(u_down))?;
            let moe = Moe { w1, n1: n1 as i32, gate_up, down, sh_down, u_up: u_up as i32, u_down: u_down as i32 };
            layers.push(Layer { ple, attn_hc, mixer, mlp_hc, moe });
        }
        let embed_t = bf(rm(&mut w, &format!("{p}.embed_tokens.weight"))?)?;
        let (embed, embed_hz) = if hz {
            let l = Enc::encode(&embed_t, c.vocab_size, h, enc.slices(c.vocab_size))?;
            let (g, _) = vk.upload_hgemv(&l)?;
            (0, Some(g))
        } else {
            (mem.u16s(&vk, &embed_t)?, None)
        };
        drop(embed_t);
        let lm_head = enc.mat(&mut mem, &vk, bf(rm(&mut w, "lm_head.weight")?)?, h, None)?;
        let mix = hc(&mut mem, &mut w, &format!("{p}.hyper_connection_mixer"), false)?;

        // Routing counters (host-visible: read after every token) and the expert slots.
        let (cache, counts) = if expert_cache {
            let (counts, ci) = mem.zeros_host(&vk, c.num_hidden_layers * ne * 4)?;
            let ec = ExpertCache::new(&vk, &mem.keep, hz, ne, xls, expert_budget, ci)?;
            experts_dev = ec.slot_bytes * ec.nslots;
            (Some(ec), counts)
        } else {
            (None, 0)
        };
        let kvz = if kvz { Some(VkKvz::new(&vk, n_attn_layers * nkv * 2 * hd / 8)?) } else { None };
        let ebuf = vk.alloc(h * 2)?;
        let state = vk.alloc(16)?;
        let readback = vk.alloc_host(16, false)?;
        let ids = vk.alloc(maxt * 4)?;
        let logits = vk.alloc(c.vocab_size * 4)?;
        let mut m = Self {
            decode: None,
            prefill: None,
            pf: None,
            hz,
            d,
            ops: Vec::new(),
            op_table: 0,
            labels: Vec::new(),
            embed_hz,
            ebuf,
            state,
            readback,
            ids,
            logits,
            table,
            state_bufs,
            ple_ctx: [c.eos(); 2],
            ple_time: std::env::var("AMAF_VK_PROFILE").is_ok_and(|v| !v.is_empty() && v != "0").then(PleTime::default),
            eos: c.eos(),
            hpn: c.heads_per_ngram,
            host_pos: 0,
            last: None,
            experts_dev,
            experts_host,
            kvz,
            cache,
            ples,
            mem,
            src: None,
            verify_body: Vec::new(),
            spec: None,
            spec_tried: false,
            cap_ids: Vec::new(),
            cap: None,
            dflash: None,
            lanes: None,
            kv_host,
            vk,
        };
        let net = Net { d, layers, mix, embed, lm_head, iscore, isel, counts, cap: Vec::new() };
        m.build(net, b)?;
        Ok(m)
    }

    pub(super) fn build(&mut self, net: Net, b: Bufs) -> Result<()> {
        let d = &self.d;
        let (tok, pos, end) = (self.state.addr, self.state.addr + 4, self.state.addr + 8);
        let embed = if self.hz { self.ebuf.addr } else { net.embed };
        let emb: Vec<u64> = self.ples.iter().map(|(_, e)| e.addr).collect();
        let (mut ops, mut labels) = net.ops(&b, if self.hz { 0 } else { tok }, embed, pos, &emb, self.table.addr);
        if let Some(k) = &self.kvz {
            ops.iter_mut().filter(|o| matches!(o.ty, OP_QSA | OP_QSA_ATTN)).for_each(|o| o.p[7] = k.ctl.addr);
        }
        let q4 = if self.kvz.is_some() { "op_q4_kvz" } else { "op_q4" };
        ops.push(VkOp {
            ty: OP_GEMV,
            in_mode: IN_HCMIX,
            out_mode: OUT_LOGITS,
            n: d.vocab as i32,
            k: d.h as i32,
            i0: d.ns as i32,
            f1: 1.0 / d.ns as f32,
            w: net.lm_head,
            x: b.hcu,
            y: self.logits.addr,
            s: [b.xn, 0, 0, 0],
            ..Default::default()
        });
        labels.push("lm_head");
        ops.push(VkOp { ty: OP_ARGMAX, n: d.vocab as i32, x: self.logits.addr, p: [tok, pos, 0, 0, 0, 0, 0, 0], ..Default::default() });
        labels.push("argmax");
        ops.push(VkOp { ty: OP_FEED, p: [tok, pos, self.ids.addr, end, 0, 0, 0, 0], ..Default::default() });
        labels.push("feed");
        let table = self.vk.upload(&ops)?;
        self.vk.free_stage();
        let wgs = (self.vk.cores as usize * WG_PER_CORE).max(1);
        let hzm = |a: u64| self.hz && a != 0;
        let mut steps: Vec<(&'static str, [u32; 3], u32)> = Vec::new();
        for op in &ops {
            let st = match op.ty {
                OP_GEMV => {
                    let units = if hzm(op.w) { self.slices_of(op) } else { (op.n as usize).div_ceil(HZ_ROWS) };
                    (
                        if self.hz { "op_gemv_hz" } else { "op_gemv" },
                        [(op.k as u32 / 8).max(1), op.in_mode as u32, op.out_mode as u32],
                        units.div_ceil(8).clamp(1, wgs) as u32,
                    )
                }
                OP_MOE_UP | OP_MOE_DOWN => {
                    let (nm, xs) = if op.ty == OP_MOE_UP { (op.i1, op.k / 8) } else { (op.i1 + 1, (op.i1 + 1) * op.k / 8) };
                    let units = nm as usize * if self.hz { op.i4 as usize } else { op.n as usize / HZ_ROWS };
                    (if self.hz { "op_moe_hz" } else { "op_moe" }, [xs as u32, 0, 0], units.div_ceil(8).clamp(1, wgs) as u32)
                }
                OP_DELTA => ("op_delta", [1, 0, 0], (op.i0 * 4) as u32),
                OP_HCNORM | OP_PLE4 => (q4, [(2 * d.h).div_ceil(4) as u32, 0, 0], op.i1 as u32),
                OP_QSA => (q4, [(NT + d.ni * d.di).div_ceil(4) as u32, 0, 0], wgs.max(d.nkv + 1) as u32),
                OP_QSA_SEL => (q4, [1, 0, 0], 1),
                OP_QSA_ATTN => {
                    let tmax = d.budget_g * d.ratio + d.ratio;
                    (q4, [(512 + 2 * tmax.min(d.maxt)).div_ceil(4) as u32, 0, 0], op.i0 as u32)
                }
                OP_ARGMAX | OP_FEED => ("op_misc", [1, 0, 0], 1),
                t => bail!("op type {t}"),
            };
            steps.push(st);
        }
        let n = ops.len();
        let (lm, argmax, feed) = (n - 3, n - 2, n - 1);
        let mk = |sel: &mut dyn Iterator<Item = usize>| -> Vec<Step> {
            let mut v = Vec::new();
            if let Some(g) = &self.embed_hz {
                v.push(Step::Desc(self.vk.gather(g, &self.state, 1, &self.ebuf, None)));
            }
            for i in sel {
                let (kernel, spec, groups) = steps[i];
                v.push(Step::Op { kernel, spec, idx: i as i32, groups });
            }
            v.push(Step::Copy { src: &self.state, src_off: 0, dst: &self.readback, dst_off: 0, size: 16 });
            v
        };
        let dec = mk(&mut (0..lm).chain([lm, argmax]));
        let pre = mk(&mut (0..lm).chain([feed]));
        let decode = self.vk.record(table.addr, &dec)?;
        let prefill = self.vk.record(table.addr, &pre)?;
        self.verify_body =
            (0..lm).chain([lm, argmax]).map(|i| BodyOp { op: ops[i], kernel: steps[i].0, spec: steps[i].1, groups: steps[i].2, hz: false }).collect();
        self.pf = None;
        if std::env::var("AMAF_VK_PREFILL").map_or(true, |v| v != "0") {
            let body: Vec<BodyOp> = (0..lm)
                .map(|i| BodyOp { op: ops[i], kernel: steps[i].0, spec: steps[i].1, groups: steps[i].2, hz: ops[i].ty == OP_GEMV && hzm(ops[i].w) })
                .collect();
            let mut acts: Vec<Act> = b.acts.iter().map(|a| Act { addr: a.addr, size: a.size, host: false }).collect();
            acts.push(Act { addr: self.ebuf.addr, size: self.ebuf.size as usize, host: false });
            acts.extend(self.ples.iter().map(|(_, e)| Act { addr: e.addr, size: e.size as usize, host: true }));
            acts.extend(self.cap.iter().map(|c| Act { addr: c.addr, size: c.size as usize, host: false }));
            let ebuf = self.embed_hz.as_ref().map(|_| self.ebuf.addr);
            self.pf = Some(Prefill::new(body, acts, self.state.addr, ebuf, wgs as u32)?);
        }
        self.op_table = self.mem.keep.len();
        self.mem.keep.push(table);
        self.decode = Some(decode);
        self.prefill = Some(prefill);
        self.ops = ops;
        self.labels = labels;
        self.src = Some((net, b));
        Ok(())
    }
}
