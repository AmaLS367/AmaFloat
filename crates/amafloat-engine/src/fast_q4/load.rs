//! Checkpoint loading and stage construction for `Q4Fast`.
use super::*;

/// Upper bound on distinct matrices a single block can touch in `multi_gemv` for any `u >= 1`
/// when `grid >= min_grid` (contiguous partitioning of `nm * u` items across `grid` blocks).
pub(super) fn moe_max_block_mats(nm: usize, min_grid: usize) -> usize {
    let g = min_grid.max(1);
    (nm.div_ceil(g) + 1).min(nm)
}

/// Worst-case row groups processed by a single warp in `multi_gemv` under contiguous
/// partitioning of `nm * slices` slices across `nw` warps (`hz_g0(s, g, slices) = s * g / slices`).
pub(super) fn max_warp_groups(nm: usize, g: usize, slices: usize, nw: usize) -> usize {
    let total = nm * slices;
    let hz_g0 = |s: usize| s * g / slices;
    let mut worst = 0;
    for gw in 0..nw {
        let start = gw * total / nw;
        let end = (gw + 1) * total / nw;
        let mut load = 0;
        for item in start..end {
            let s = item % slices;
            load += hz_g0(s + 1) - hz_g0(s);
        }
        worst = worst.max(load);
    }
    worst
}

/// Choose Huffman slices per expert matrix (`1..=rows / HZ_ROWS`) for `nm` matrices on `nw`
/// warps without creating a straggler wave. Compares 1-wave (`nw / nm`) and 2-wave
/// (`2 * nw / nm`) floor counts by worst-case warp row-group load and prefers the smaller
/// count on ties (fewer slice headers, less stream padding, zero boundary LUT reloads).
pub(super) fn moe_slices(nm: usize, rows: usize, nw: usize) -> usize {
    let g = (rows / HZ_ROWS).max(1);
    let u1 = (nw / nm).clamp(1, g);
    let u2 = (2 * nw / nm).clamp(1, g);
    if u1 == u2 || max_warp_groups(nm, g, u1, nw) <= max_warp_groups(nm, g, u2, nw) { u1 } else { u2 }
}

impl Q4Fast {
    /// `w`: the checkpoint's tensors (`model.language_model.*`, `lm_head.weight`).
    /// `ctx`: KV cache length; `kv_host`: KV cache in mapped host memory; `kvz`: lossless
    /// compressed K / V caches (kvz.cuh); `cache`: the experts used most of late in the expert
    /// VRAM budget, the others in host memory (`ExpertCache`).
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        cfg: &Config,
        hz: bool,
        ctx: usize,
        mut w: HashMap<String, RawTensor>,
        experts: ExpertMem,
        cache: bool,
        kv_host: bool,
        kvz: bool,
    ) -> Result<Self> {
        Self::stage(cfg, hz, ctx, &mut w, experts, cache, kv_host, kvz, 0, 0..cfg.num_hidden_layers)
    }

    pub(super) fn stage(
        cfg: &Config,
        hz: bool,
        ctx: usize,
        w: &mut HashMap<String, RawTensor>,
        experts: ExpertMem,
        cache: bool,
        kv_host: bool,
        kvz: bool,
        device: usize,
        range: std::ops::Range<usize>,
    ) -> Result<Self> {
        let cctx = CudaContext::new(device)?;
        let first = range.start == 0;
        let last = range.end == cfg.num_hidden_layers;
        let nl = range.len();
        fast::check_device(&cctx)?;
        let stream = cctx.default_stream();
        let sms = cctx.attribute(cu::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)? as u32;
        let c = cfg;
        let (h, ns) = (c.hidden_size, c.hc_count);
        let nsh = ns * h;
        let (nh, nkv, hd) = (c.num_attention_heads, c.num_key_value_heads, c.head_dim);
        let (nk, nv, dk, dv) = (c.linear_num_key_heads, c.linear_num_value_heads, c.linear_key_head_dim, c.linear_value_head_dim);
        let (ne, topk, im, si) = (c.num_experts, c.num_experts_per_tok, c.moe_intermediate_size, c.shared_expert_intermediate_size);
        let (ni, di, ratio) = (c.indexer_n_heads, c.indexer_head_dim, c.indexer_compress_ratio);
        let lr = c.hc_lowrank;
        ensure!(hd == 256, "qwen4 fast: head_dim {hd} (the attention kernel needs 256)");
        ensure!(dk == 128 && dv == 128, "qwen4 fast: linear head dims must be 128");
        ensure!(di <= 256 && h <= 4096 && nv * dv <= 4096, "qwen4 fast: dims too large");
        ensure!(si == im, "qwen4 fast: shared expert size {si} != expert size {im}");
        ensure!(topk <= 16 && ne <= 1024, "qwen4 fast: at most 16 of 1024 experts");
        ensure!(c.ple_conv_kernel_size == 4, "qwen4 fast: PLE conv kernel 4 only");
        ensure!(c.linear_conv_kernel_dim == 4, "qwen4 fast: linear conv kernel 4 only");
        let embed_host = env_or("AMAF_Q4_EMBED_HOST", 0u32) != 0;
        let head_host = env_or("AMAF_Q4_HEAD_HOST", 0u32) != 0;
        let maxt = ctx.next_multiple_of(ratio);
        let (budget_g, eps) = (c.indexer_budget / ratio, c.rms_norm_eps as f32);
        let p = "model.language_model";

        // Load the megakernel and query its actual occupancy before choosing HZ slice counts.
        let name = format!("mega{}_q4{}", if hz { "_hz" } else { "" }, if kvz { "_kvz" } else { "" });
        let ptx = fast::mega_ptx(&name).with_context(|| format!("no megakernel build {name}"))?;
        let alt = std::env::var("AMAF_MEGA_PTX").ok().map(std::fs::read_to_string).transpose()?;
        let module = fast::load_ptx(&cctx, alt.as_deref().unwrap_or(ptx))?;
        let func = module.load_function("mega_step")?;
        let embed_row = module.load_function("hz_embed").ok();
        let kc = |k: usize| k / 8;
        let hz_row = 32 * 4 * ((HZ_EVERY * kc(h)).div_ceil(32) * 2 + 5) + 512;
        let tmax = budget_g * ratio + ratio;
        let ple_k_emb = range
            .clone()
            .filter(|&i| c.ple_layer_ids.contains(&(i + 1)))
            .filter_map(|i| w.get(&format!("{p}.layers.{i}.ple.key_proj.weight")).and_then(|t| t.shape.get(1).copied()))
            .max()
            .unwrap_or(0);
        // Contiguous block assignment in `moe_down_op` stages only the block's `[j0, j1]` experts.
        // Bounding by `sms` (`grid >= sms`) stays valid for `Q4Spec` even if its occupancy is lower.
        let moe_down_mats = moe_max_block_mats(topk + 1, sms as usize);
        let smem = [
            nsh * 4,                       // GEMV input (hc down)
            h * 6 + hz_row,                // seed (row decode)
            8 * h,                         // PLE
            h * 4 + 4096,                  // MoE up
            moe_down_mats * im * 4 + 4096, // MoE down
            (256 + ni * di) * 4,           // QSA index
            (512 + 2 * tmax) * 4,          // QSA attention
            (512 + 64 + 2048) * 4,         // DeltaNet (as fast.rs)
            ple_k_emb * 4,                 // PLE key_proj GEMV
        ]
        .into_iter()
        .max()
        .unwrap() as u32;
        func.set_attribute(cu::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem as i32)?;
        let per_sm = func.occupancy_max_active_blocks_per_multiprocessor(256, smem as usize, None)?;
        ensure!(per_sm > 0 && per_sm <= 8, "megakernel occupancy {per_sm} blocks per SM");
        let grid = sms * per_sm;
        let nw = grid as usize * 8;
        let enc = Enc { hz, nw, info: RefCell::new(HashMap::new()) };
        let mut mem = Mem { stream: stream.clone(), keep: Vec::new(), dev_bytes: 0, host_bytes: 0 };
        let mut state = Vec::new();
        // One K or V cache: bf16 [nkv][maxt][hd], or KVZ (1.5 hd + 8 bytes per row).
        let kvb = kv_bytes_of(c, maxt, kvz);
        let n_attn_layers = range.clone().filter(|&l| c.is_attn(l)).count();
        let kv_bytes = n_attn_layers * (2 * kvb + di * maxt * 2);

        // Expert VRAM budget.
        let expert_budget = match experts {
            ExpertMem::Vram(b) => b,
            ExpertMem::Auto { reserve } => {
                let (free, _) = cudarc::driver::result::mem_get_info()?;
                // Everything else at BF16 size (an upper bound under --hz) + caches.
                let other: usize = w
                    .iter()
                    .filter(|(n, _)| !n.contains(".experts.") && !n.contains("ngram_embedding"))
                    .filter(|(name, _)| {
                        if let Some((_, suffix)) = name.split_once(".layers.") {
                            suffix.split('.').next().and_then(|v| v.parse::<usize>().ok()).is_some_and(|i| range.contains(&i))
                        } else if name.ends_with("embed_tokens.weight") {
                            first && !embed_host
                        } else if name.as_str() == "lm_head.weight" {
                            last && !head_host
                        } else {
                            last
                        }
                    })
                    .map(|(_, t)| t.shape.iter().product::<usize>() * 2)
                    .sum();
                free.saturating_sub(reserve + other + if kv_host { 0 } else { kv_bytes })
            }
        };

        // Experts on the SSD, in this file.
        let ssd_path = std::env::var_os("AMAF_Q4_SSD").filter(|v| !v.is_empty()).map(std::path::PathBuf::from);
        let made = match &ssd_path {
            Some(path) if hz => expert_file_slices(path, (2 * im / HZ_ROWS, h / HZ_ROWS))?,
            _ => None,
        };
        let (u_up, u_down) = made.unwrap_or_else(|| {
            let (up, down) = (moe_slices(topk, 2 * im, nw), moe_slices(topk + 1, h, nw));
            (env_or("AMAF_Q4_SLICES_UP", up).clamp(1, 2 * im / HZ_ROWS), env_or("AMAF_Q4_SLICES_DOWN", down).clamp(1, h / HZ_ROWS))
        });
        let profile = std::env::var_os("AMAF_Q4_PROFILE").is_some();
        if profile || env_or("AMAF_Q4_DBG", 0u32) != 0 {
            eprintln!(
                "q4 grid: {sms} SMs x {per_sm} blocks/SM = {grid} blocks ({nw} warps), smem {smem} B, u_up {u_up} ({} items), u_down {u_down} ({} items)",
                topk * u_up,
                (topk + 1) * u_down,
            );
        }
        let guess_next = env_or("AMAF_Q4_SSD_GUESS", 1u32) != 0;
        // The experts used most of late stay in AMAF_Q4_SSD_RAM MiB of host memory.
        let mut ssd = match &ssd_path {
            Some(path) => {
                ensure!(first && last && !cache, "experts from the SSD: one GPU, without --expert-cache");
                let file = Arc::new(open_expert_file(path, w, &enc, c, (u_up, u_down))?);
                let mut x = SsdExperts::new(file, env_or("AMAF_Q4_SSD_RAM", 6144usize) << 20, topk, ne, guess_next)?;
                // AMAF_Q4_CPU: threads that compute experts too (0: the GPU computes all).
                let threads = env_or("AMAF_Q4_CPU", 0usize);
                if threads > 0 && hz {
                    x.add_cpu(threads, h)?;
                }
                Some(x)
            }
            None => None,
        };

        // Shared activations (bf16 unless noted).
        let n_delta = 2 * nk * dk + 2 * nv * dv + 2 * nv;
        let n_attn = nh * 2 * hd + 2 * nkv * hd + ni * di + di;
        let n1 = (ne + 2 * si + 1).next_multiple_of(HZ_ROWS);
        let ple_rows = nsh + h;
        let proj_n = n_delta.max(n_attn).max(n1).max(ple_rows).next_multiple_of(HZ_ROWS);
        let rd = 2 * c.inv_freq().len();
        let dims = Dims {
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
            proj_n,
            cap: 0,
        };
        let mut acts = [0u64; 11];
        for (a, n) in acts.iter_mut().zip(dims.buf_bytes()) {
            *a = mem.zeros(n, false)?.0;
        }
        let guess = if ssd.is_some() && guess_next {
            let n = dims.buf_bytes();
            let mut g = [0u64; 4];
            for (a, j) in g.iter_mut().zip([1, 2, 3, 5]) {
                *a = mem.zeros(n[j], false)?.0;
            }
            Some(g)
        } else {
            None
        };
        // (KVZ: a second write of a position would take its overflow rows again.)
        let peek = match &mut ssd {
            Some(x) if guess.is_some() && x.has_cpu() && !kvz && env_or("AMAF_Q4_SSD_PEEK", 1u32) != 0 => {
                x.peeks = true;
                Some([mem.zeros(dims.buf_bytes()[0], false)?.0, mem.zeros(16, false)?.0])
            }
            _ => None,
        };
        let iscore = mem.zeros(maxt / ratio * 4, false)?.0;
        let isel = mem.zeros(budget_g.max(1) * 4, false)?.0;
        let near = if kv_host && ssd.is_some() {
            let len = kv_bytes_of(c, tmax, kvz);
            [mem.zeros(len, false)?.0, mem.zeros(len, false)?.0]
        } else {
            [0; 2]
        };
        let inv_freq = mem.f32s(&c.inv_freq())?;
        let mut tok = stream.alloc_zeros::<u32>(1)?;
        let pos = stream.alloc_zeros::<i32>(1)?;
        let logits = stream.alloc_zeros::<f32>(c.vocab_size)?;
        let _ = &mut tok;

        let bf = |t: RawTensor| t.bf16();
        let f32v = |t: RawTensor| t.f32();
        let hc = |mem: &mut Mem, w: &mut HashMap<String, RawTensor>, pre: &str, inject: bool| -> Result<Hc> {
            let norm = mem.f32s(&w1p(&f32v(rm(w, &format!("{pre}.hc_norm.weight"))?)?, nsh))?;
            let mut d = bf(rm(w, &format!("{pre}.input_mix_weight_down.weight"))?)?;
            pad4(&mut d, nsh);
            if inject {
                d.extend(bf(rm(w, &format!("{pre}.block_inject_weight.weight"))?)?);
            }
            let n_down = (d.len() / nsh).next_multiple_of(HZ_ROWS);
            let sp = enc.split(n_down, nsh);
            let down = if sp > 0 { enc.mat_split(mem, d, nsh, sp)? } else { enc.mat(mem, d, nsh, false)? };
            let (n_down, sp) = (n_down as i32, sp as i32);
            let up = enc.mat(mem, bf(rm(w, &format!("{pre}.input_mix_weight_up.weight"))?)?, lr, false)?;
            Ok(Hc { norm, sp, down, n_down, up })
        };

        let mut expert_used = 0usize;
        let (mut experts_dev, mut experts_host) = (0usize, 0usize);
        let (mut xls, mut on_dev, mut ples) = (Vec::new(), Vec::new(), Vec::new());
        let trace = std::env::var_os("AMAF_Q4_ROUTES").map(std::fs::File::create).transpose()?.map(std::io::BufWriter::new);
        let counts = if cache || trace.is_some() { Some(stream.alloc_zeros::<u32>(nl * ne)?) } else { None };
        let counts_p = counts.as_ref().map_or(0, |s| s.device_ptr(&stream).0);
        let (copies, mut places) = (env_or("AMAF_EC_COPIES", 0u32) != 0, Places::default());
        let mut layers = Vec::with_capacity(nl);
        for i in range.clone() {
            let l = format!("{p}.layers.{i}");
            let ple = if c.ple_layer_ids.contains(&(i + 1)) {
                let host = qwen4::load_ple(w, &format!("{l}.ple"))?;
                let k_emb = host.key_proj.shape[1];
                let mut kv = host.key_proj.data().to_vec();
                kv.extend_from_slice(host.value_proj.data());
                let n_kv = kv.len() / k_emb;
                let (norm_key, norm_query, norm_conv, conv_w) =
                    (w1p(&host.norm_key, nsh), w1p(&host.norm_query, nsh), w1p(&host.norm_conv, nsh), host.conv_w.clone());
                ples.push(host);
                Some(PleL {
                    kv: enc.mat(&mut mem, kv, k_emb, false)?,
                    n_kv: n_kv as i32,
                    k_emb: k_emb as i32,
                    norm_key: mem.f32s(&norm_key)?,
                    norm_query: mem.f32s(&norm_query)?,
                    norm_conv: mem.f32s(&norm_conv)?,
                    conv_w: mem.f32s(&conv_w)?,
                    ring: {
                        let (p, i) = mem.zeros(nsh * 16 * 4, false)?;
                        state.push((i, Q4Part::Full));
                        p
                    },
                })
            } else {
                None
            };
            let attn_hc = hc(&mut mem, w, &format!("{l}.attn_hyper_connection"), true)?;
            let mlp_hc = hc(&mut mem, w, &format!("{l}.mlp_hyper_connection"), true)?;
            let w = &mut *w;
            let mut tk = |n: &str| rm(w, n);
            let mixer = if c.is_attn(i) {
                let a = format!("{l}.self_attn");
                let mut v = Vec::new();
                for n in ["q_proj", "k_proj", "v_proj", "indexer.index_qk_proj"] {
                    v.extend(bf(tk(&format!("{a}.{n}.weight"))?)?);
                }
                ensure!(v.len() == n_attn * h, "{a}: projection sizes");
                let (kc, ki) = mem.zeros(kvb, kv_host)?;
                let (vc, vi) = mem.zeros(kvb, kv_host)?;
                // (Small, and every token reads all of it.)
                let (icomp, ii) = mem.zeros(maxt / ratio * di * 2, kv_host && ssd.is_none())?;
                let (itail, ti) = mem.zeros((ratio + 8) * di * 2, false)?; // q4.cuh QSA_TS
                state.extend([(ki, Q4Part::Kv), (vi, Q4Part::Kv), (ii, Q4Part::Index), (ti, Q4Part::Tail)]);
                Mixer::Attn(Attn {
                    w_in: enc.mat(&mut mem, v, h, false)?,
                    n_in: n_attn.next_multiple_of(HZ_ROWS) as i32,
                    w_o: enc.mat(&mut mem, bf(tk(&format!("{a}.o_proj.weight"))?)?, nh * hd, false)?,
                    q_norm: mem.f32s(&w1p(&f32v(tk(&format!("{a}.q_norm.weight"))?)?, hd))?,
                    k_norm: mem.f32s(&w1p(&f32v(tk(&format!("{a}.k_norm.weight"))?)?, hd))?,
                    iq_norm: mem.f32s(&w1p(&f32v(tk(&format!("{a}.indexer.q_layernorm.weight"))?)?, di))?,
                    ik_norm: mem.f32s(&w1p(&f32v(tk(&format!("{a}.indexer.k_layernorm.weight"))?)?, di))?,
                    kc,
                    vc,
                    icomp,
                    itail,
                })
            } else {
                let a = format!("{l}.linear_attn");
                let mut v = Vec::new();
                for n in ["in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"] {
                    v.extend(bf(tk(&format!("{a}.{n}.weight"))?)?);
                }
                ensure!(v.len() == n_delta * h, "{a}: projection sizes");
                let conv_dim = 2 * nk * dk + nv * dv;
                let (ring, ri) = mem.zeros(conv_dim * 4 * 4, false)?;
                let (st, si_) = mem.zeros(nv * dk * dv * 4, false)?;
                state.extend([(ri, Q4Part::Full), (si_, Q4Part::Full)]);
                let a_log = f32v(tk(&format!("{a}.A_log"))?)?;
                Mixer::Delta(Delta {
                    w_in: enc.mat(&mut mem, v, h, false)?,
                    n_in: n_delta.next_multiple_of(HZ_ROWS) as i32,
                    w_out: enc.mat(&mut mem, bf(tk(&format!("{a}.out_proj.weight"))?)?, nv * dv, false)?,
                    conv_w: mem.f32s(&f32v(tk(&format!("{a}.conv1d.weight"))?)?)?,
                    neg_a: mem.f32s(&a_log.iter().map(|x| -x.exp()).collect::<Vec<_>>())?,
                    dt_bias: mem.f32s(&f32v(tk(&format!("{a}.dt_bias"))?)?)?,
                    norm_w: mem.f32s(&f32v(tk(&format!("{a}.norm.weight"))?)?)?,
                    ring,
                    state: st,
                })
            };
            // MoE: router + shared expert in one GEMV; the routed experts.
            let m = format!("{l}.mlp");
            let mut v = bf(tk(&format!("{m}.gate.weight"))?)?;
            for n in ["shared_expert.gate_proj", "shared_expert.up_proj", "shared_expert_gate"] {
                v.extend(bf(tk(&format!("{m}.{n}.weight"))?)?);
            }
            let n_router = ne.next_multiple_of(HZ_ROWS);
            let (w1, router) = if guess.is_some() { enc.mat_top(&mut mem, v, h, n_router)? } else { (enc.mat(&mut mem, v, h, false)?, 0) };
            let (gu_t, dn_t) = if ssd.is_some() {
                let _ = tk(&format!("{m}.experts.gate_up_proj"));
                let _ = tk(&format!("{m}.experts.down_proj"));
                Default::default()
            } else {
                (bf(tk(&format!("{m}.experts.gate_up_proj"))?)?, bf(tk(&format!("{m}.experts.down_proj"))?)?)
            };
            ensure!(ssd.is_some() || gu_t.len() == ne * 2 * im * h && dn_t.len() == ne * h * im, "{m}: expert sizes");
            let sh_dn = bf(tk(&format!("{m}.shared_expert.down_proj.weight"))?)?;
            // The experts packed one after the other (each one copy for the expert cache), and
            // their records: HMat (hz) or one pointer per matrix (BF16).
            let (pack, mut gu_rec, mut dn_rec, sh_down) = if let Some(x) = &ssd {
                // Only the records and `small`: OP_ASK fills in the addresses.
                let mut recs = vec![[0u64; 6]; 2 * ne];
                if hz {
                    let blob = x.file().small(i)?;
                    let (head, data) = blob.split_at((2 * ne * 24).next_multiple_of(256));
                    let at = mem.put(data, false)?;
                    for (r, v) in recs.iter_mut().zip(head.as_chunks::<24>().0) {
                        let v: [u64; 3] = bytemuck::pod_read_unaligned(v);
                        *r = [0, at + v[0], 0, at + v[1], v[2], 0];
                    }
                }
                let shp = enc.mat_slices(&mut mem, &sh_dn, h, im, u_down)?;
                (ExpertPack::new(std::iter::empty()), recs[..ne].to_vec(), recs[ne..].to_vec(), shp)
            } else if hz {
                let enc_all = |t: &[u16], n: usize, k: usize, s: usize| -> Result<Vec<amafloat_core::hgemv::HgemvLayout>> {
                    t.par_chunks(n * k).map(|e| Ok(Enc::encode(e, n, k, s, 0)?.0)).collect()
                };
                let lg = enc_all(&gu_t, 2 * im, h, u_up)?;
                let ld = enc_all(&dn_t, h, im, u_down)?;
                let pack = ExpertPack::new(
                    (0..ne).map(|e| vec![bytemuck::cast_slice(&lg[e].stream), &lg[e].lo[..], bytemuck::cast_slice(&ld[e].stream), &ld[e].lo[..]]),
                );
                let all: Vec<_> = lg.iter().map(|l| (l, 2 * im)).chain(ld.iter().map(|l| (l, h))).collect();
                let small: Vec<&[u8]> = all.iter().flat_map(|(l, _)| [bytemuck::cast_slice(&l.slice_off), bytemuck::cast_slice(&l.lut)]).collect();
                let sp = mem.pack(&small, false)?;
                let recs: Vec<[u64; 6]> =
                    all.iter().enumerate().map(|(j, (l, n))| [0, sp[2 * j], 0, sp[2 * j + 1], l.slices as u64 | (*n as u64) << 32, 0]).collect();
                let shp = enc.mat_slices(&mut mem, &sh_dn, h, im, u_down)?;
                (pack, recs[..ne].to_vec(), recs[ne..].to_vec(), shp)
            } else {
                let (gb, db): (&[u8], &[u8]) = (bytemuck::cast_slice(&gu_t), bytemuck::cast_slice(&dn_t));
                let (sg, sd) = (gb.len() / ne, db.len() / ne);
                let pack = ExpertPack::new((0..ne).map(|e| vec![&gb[e * sg..(e + 1) * sg], &db[e * sd..(e + 1) * sd]]));
                (pack, vec![[0u64; 6]; ne], vec![[0u64; 6]; ne], mem.u16s(&sh_dn, false)?)
            };
            let bytes = pack.buf.len();
            // Static placement: the whole layer in VRAM or in host memory. Expert cache: every
            // expert on its own (AMAF_EC_COPIES: all in host memory, the cache's slots empty).
            let host = cache || expert_used + bytes > expert_budget;
            let moves = cache && !copies;
            if moves {
                places.layer(&mut mem, &pack, expert_budget, range.end - i)?;
            }
            let base = if moves || ssd.is_some() { 0 } else { mem.put(&pack.buf, host)? };
            let src = match (host, mem.keep.last()) {
                (true, Some(Buf::Host(pin, _))) if !moves => pin.host_ptr() as usize,
                _ => 0,
            };
            for e in 0..pack.off.len() {
                pack.point(hz, e, base + pack.off[e] as u64, &mut gu_rec[e], &mut dn_rec[e]);
            }
            let rl = if hz { 6 } else { 1 };
            let flat = |r: &[[u64; 6]]| r.iter().flat_map(|x| x[..rl].to_vec()).collect::<Vec<u64>>();
            let gate_up = mem.put(bytemuck::cast_slice(&flat(&gu_rec)), false)?;
            let down = mem.put(bytemuck::cast_slice(&flat(&dn_rec)), false)?;
            if moves {
                experts_host = places.host_bytes;
            } else if host {
                experts_host += bytes;
            } else {
                expert_used += bytes;
                experts_dev += bytes;
            }
            xls.push(XLayer { src, base, pack: ExpertPack { buf: Vec::new(), ..pack }, gu_tab: gate_up, dn_tab: down, gu_rec, dn_rec });
            on_dev.push(!host && ssd.is_none());
            let moe = Moe { w1, n1: n1 as i32, router, n_router: n_router as i32, gate_up, down, sh_down, u_up: u_up as i32, u_down: u_down as i32 };
            layers.push(Layer { ple, attn_hc, mixer, mlp_hc, moe });
        }
        let ecache = if cache {
            if copies {
                places = Places::copies(&mut mem, &xls, expert_budget)?;
            }
            experts_dev = places.dev_bytes;
            Some(ExpertCache::new(&stream, hz, ne, std::mem::take(&mut xls), places, copies)?)
        } else {
            None
        };
        if let Some(x) = &ssd {
            experts_host = x.host_bytes();
            mem.host_bytes += experts_host;
        }
        let routes = counts.map(|counts| Routes { counts, prev: vec![0; nl * ne], ne, on_dev, hits: 0, reads: 0, trace });
        let embed_t = if first { Some(rm(w, &format!("{p}.embed_tokens.weight"))?) } else { None };
        let (embed, erow) = match embed_t {
            Some(t) if embed_host => (0, Some((qwen4::W::new_rows(t)?, stream.alloc_zeros::<u16>(h)?))),
            Some(t) => (enc.mat(&mut mem, bf(t)?, h, true)?, None),
            None => (0, None),
        };
        let head_at = mem.keep.len();
        let lm_head = if last { enc.mat_in(&mut mem, bf(rm(w, "lm_head.weight")?)?, h, false, head_host)? } else { 0 };
        // Its large buffers: a long prompt borrows them (`pass.rs`).
        let head_bufs = (head_at..mem.keep.len()).filter(|&i| matches!(&mem.keep[i], Buf::Dev(b) if b.len() >= 1 << 20)).collect();
        let mix = if last {
            hc(&mut mem, w, &format!("{p}.hyper_connection_mixer"), false)?
        } else {
            // The MoE injection also normalizes the streams for the next
            // layer. Keep that small norm here and send both hs and xn.
            let next = range.end;
            let norm = if c.ple_layer_ids.contains(&(next + 1)) { "ple.norm_query" } else { "attn_hyper_connection.hc_norm" };
            let name = format!("{p}.layers.{next}.{norm}.weight");
            let scale = w.get(&name).with_context(|| format!("missing {name}"))?.f32()?;
            Hc { norm: mem.f32s(&w1p(&scale, nsh))?, down: 0, up: 0, n_down: 0, sp: 0 }
        };

        // ---- op table ----
        let (tok_p, pos_p) = (tok.device_ptr(&stream).0, pos.device_ptr(&stream).0);
        let logits_p = logits.device_ptr(&stream).0;
        let (hi, nsi, inv_n) = (h as i32, ns as i32, 1.0 / ns as f32);
        let part = mem.zeros(4096 * (1 + 64 * HZ_ROWS) * 4, false)?.0;
        let net = Net {
            d: dims,
            layers,
            mix,
            embed,
            embed_host: erow.is_some(),
            inv_freq,
            ask: ssd.as_ref().map_or(0, |x| x.mailbox()),
            cpu: ssd.as_ref().is_some_and(|x| x.has_cpu()),
            guess,
            peek,
            iscore,
            isel,
            near,
            part,
            counts: counts_p,
            cap_ids: Vec::new(),
        };
        let ple_upload = PleUpload::new(&stream, &ples)?;
        let emb = ple_upload.as_ref().map_or_else(Vec::new, |u| u.addresses(u.dev.device_ptr(&stream).0));
        let mut bufs = Bufs::of(acts, tok_p, pos_p, emb);
        bufs.erow = erow.as_ref().map_or(0, |(_, e)| e.device_ptr(&stream).0);
        let (mut ops, mut labels, _) = net.ops(&bufs);
        let (xn, hcu) = (bufs.xn, bufs.hcu);

        // KVZ: a step writes one k and one v row per kv head and attention layer (raw rows of
        // hd / 8 units when they overflow).
        let kvz = if kvz {
            let step = n_attn_layers * nkv * 2 * hd / 8;
            let mut k = KvzPool::new(&stream, step, (step * 64).max(1))?;
            k.add_module(&stream, module.clone())?;
            Some(k)
        } else {
            None
        };
        let pv = mem.zeros(grid as usize * 4, false)?.0;
        let pi = mem.zeros(grid as usize * 4, false)?.0;
        let done = mem.zeros(4, false)?.0;
        ops.push(Op {
            ty: OP_GEMV,
            in_mode: IN_HCMIX,
            out_mode: OUT_LOGITS,
            n: c.vocab_size as i32,
            k: hi,
            i0: nsi,
            f1: inv_n,
            w: lm_head,
            x: hcu,
            y: logits_p,
            p: [tok_p, pos_p, 0, pv, pi, done, 0],
            s: [xn, 0, 0],
            ..Default::default()
        });
        labels.push("lm_head");
        let lm = *ops.last().unwrap();
        if !last {
            *ops.last_mut().unwrap() = Op { ty: OP_FEED, p: [tok_p, pos_p, 0, 0, 0, 0, 0], ..Default::default() };
            *labels.last_mut().unwrap() = "advance";
        }
        // SAFETY: Op is repr(C) plain data.
        let bytes = unsafe { std::slice::from_raw_parts(ops.as_ptr() as *const u8, std::mem::size_of_val(ops.as_slice())) };
        let ops_d = stream.clone_htod(bytes)?;
        let mut pre = ops[..ops.len() - 1].to_vec();
        pre.push(Op { ty: OP_FEED, p: [tok_p, pos_p, 0, 0, 0, 0, 0], ..Default::default() });
        // SAFETY: as above.
        let pre_bytes = unsafe { std::slice::from_raw_parts(pre.as_ptr() as *const u8, std::mem::size_of_val(pre.as_slice())) };
        let pre_d = stream.clone_htod(pre_bytes)?;
        // AMAF_Q4_SSD_VRAM=<MiB>: VRAM for the experts used most and those on their way.
        let vram = env_or("AMAF_Q4_SSD_VRAM", 0.0f64);
        if let Some(x) = ssd.as_mut().filter(|_| vram > 0.0) {
            experts_dev = x.add_vram(&stream, (vram * (1 << 20) as f64) as usize)?;
            mem.dev_bytes += experts_dev;
        }
        Ok(Self {
            net,
            module,
            hzinfo: enc.info.into_inner(),
            xl: xls,
            pf: None,
            pf_tried: false,
            kvz,
            stream: stream.clone(),
            func,
            nops: ops.len() as i32,
            cnts: stream.alloc_zeros(ops.len())?,
            ops: ops_d,
            pre_ops: pre_d,
            pre_nops: pre.len() as i32,
            host: [ops, pre],
            grid,
            smem,
            bar: stream.alloc_zeros(1)?,
            bar_base: 0,
            tok,
            pos,
            logits,
            state,
            ples,
            ple_upload,
            erow,
            ple_ctx: [c.eos(); 2],
            eos: c.eos(),
            hpn: c.heads_per_ngram,
            host_pos: 0,
            maxt,
            last: None,
            times: if profile { Some(stream.alloc_zeros::<u64>(labels.len() + 1)?) } else { None },
            prof: vec![(0.0, 0); labels.len()],
            labels,
            experts_dev,
            experts_host,
            routes,
            cache: ecache,
            ssd: ssd.take(),
            head_bufs,
            since: 0,
            lm,
            sms,
            acts,
            embed_row,
            dflash: None,
            cap_step: None,
            spec: None,
            spec_tried: false,
            lanes: None,
            mem,
            _ctx: cctx,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn moe_max_block_mats_bounds_every_block_span() {
        for nm in 1..=17 {
            for u in [1, 2, 7, 28, 56, 57, 64, 128, 512] {
                for min_grid in [1, 2, 4, 8, 9, 16, 32, 48] {
                    let bound = moe_max_block_mats(nm, min_grid);
                    for grid in [min_grid, min_grid * 2, min_grid * 3] {
                        let total = nm * u;
                        for b in 0..grid {
                            let start = b * total / grid;
                            let end = (b + 1) * total / grid;
                            if start < end {
                                let span = (end - 1) / u - start / u + 1;
                                assert!(span <= bound, "nm={nm} u={u} min_grid={min_grid} grid={grid} b={b}: span={span} > bound={bound}");
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn moe_slices_avoids_tail_wave_and_minimizes_critical_path() {
        // 16 SMs x 16 warps/SM = 256 warps, top-8 -> nm=9 for down, H=2048/4096.
        let nw = 256;
        let u_down_2k = moe_slices(9, 2048, nw);
        assert!(9 * u_down_2k <= 2 * nw, "no 3rd tail wave: u_down={u_down_2k}");
        assert!(
            max_warp_groups(9, 2048 / HZ_ROWS, u_down_2k, nw) < max_warp_groups(9, 2048 / HZ_ROWS, 57, nw),
            "u_down={u_down_2k} should beat old div_ceil=57"
        );
        assert_eq!(u_down_2k, 28);
        assert_eq!(moe_slices(8, 2048, nw), 32);

        // 20 SMs x 16 warps/SM = 320 warps, H=4096 (G=1024): 2-wave u=71 beats 1-wave u=35.
        assert_eq!(moe_slices(9, 4096, 320), 71);
        assert!(max_warp_groups(9, 1024, 71, 320) < max_warp_groups(9, 1024, 35, 320));

        // Tiny grid where nm > nw still clamps safely to >= 1.
        assert_eq!(moe_slices(17, 256, 8), 1);
    }
}
