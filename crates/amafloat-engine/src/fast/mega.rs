//! Persistent megakernel op-table builder, loader, profiler, and variant switcher.
use super::*;

impl FastModel {
    /// The megakernel's op table over the activation buffers `ab` (`pv`, `pi`, `done`: lm_head argmax).
    pub(super) fn mega_ops(&self, ab: &Acts, pv: u64, pi: u64, done: u64) -> (Vec<Op>, Vec<&'static str>, Vec<usize>) {
        let mut ends = Vec::new();
        let c = self.d.clone();
        let (hidden, hp) = (c.hidden as i32, c.hp as i32);
        let eps = c.eps;
        let ip = c.ip as i32;
        let s = &self.stream;
        let ptr = |p: u64| p;
        macro_rules! a {
            ($x:expr) => {
                ptr($x.device_ptr(s).0)
            };
        }
        let opt = |x: &Option<CudaSlice<f32>>| x.as_ref().map_or(0, |v| v.device_ptr(s).0);
        let (nh, nkv, hd) = (c.nh as i32, c.nkv as i32, c.hd as i32);
        let rd = c.rd as i32;
        let nvh = c.nvh as i32;
        let qkv_dim = ((2 * c.nkh + c.nvh) * 128) as u64;
        // RMS ops: i0 = true K (padding), i1 bit 0 = transformers RMSNorm rounding
        // (Llama-like), i1 >> 8 = RMSNorm groups (K2 Horizon; 0 = one group).
        let ng = if c.norm_groups > 1 { (c.norm_groups as i32) << 8 } else { 0 };
        let (rk, rw) = if c.llama { (hidden, !c.norm_once as i32 | ng) } else { (0, 0) };
        // Sandwich norms: block outputs go to tmp; the next GEMV's input stage adds their
        // norm to the residual (cur -> other, then swapped) and norms the sum.
        let sw = c.sandwich;
        // The embedding skips the first swap. Every complete layer after it
        // swaps twice, so the live sandwich residual at a cut is always h2.
        let (mut cur, mut other) = if !sw || self.shard.first() { (ab.h, ab.h2) } else { (ab.h2, ab.h) };
        let mut post2 = opt(&self.boundary_norm);
        // (in_mode, x, s) of a GEMV that norms the residual stream with post-norm `post`.
        let mut norm_in = |post: u64| {
            if sw {
                let r = (IN_SANDWICH, ab.tmp, [cur, other, post]);
                std::mem::swap(&mut cur, &mut other);
                r
            } else {
                (IN_RMS, cur, [0; 3])
            }
        };
        let (out_res, res_y) = if sw { (OUT_BF16, ab.tmp) } else { (OUT_RES, ab.h) };
        // Muse Glimmer: q / k norms round twice (i3 bit 0 clear), the embedding row is normed.
        let qk_once = c.norm_once && c.muse.is_none();
        let embed_bits = if c.muse.is_some() { 2 } else { 0 };
        let mut ops: Vec<Op> = Vec::new();
        let mut labels: Vec<&'static str> = Vec::new();
        if let Some(gs) = &self.gemma {
            // Gemma 4. Token start: e = bf16(embed[tok] * sqrt(hidden)) seeds h; per-layer
            // inputs from per_layer_model_projection(e) and the token's per-layer embedding.
            let ple = 256usize;
            let nl = gs.buf.len() / (2 * ple);
            if self.shard.first() {
                ops.push(Op {
                    ty: OP_GEMV,
                    in_mode: IN_EMBED,
                    out_mode: OUT_BF16,
                    n: (nl * ple) as i32,
                    k: hp,
                    f0: eps,
                    f1: gs.embed_scale,
                    w: gs.proj.as_ref().unwrap().ptr(s),
                    x: self.embed.as_ref().unwrap().ptr(s),
                    y: ab.raw,
                    p: [ab.tok, ab.h, 0, 0, 0, 0, 0],
                    ..Default::default()
                });
                ops.push(Op {
                    ty: OP_PLE,
                    i0: nl as i32,
                    f0: eps,
                    f1: (c.hidden as f32).powf(-0.5),
                    x: ab.raw,
                    y: ab.buf,
                    p: [gs.table.as_ref().unwrap().dev, ab.tok, a!(gs.norm), 0, 0, 0, 0],
                    ..Default::default()
                });
                labels.extend(["ple.proj (embed)", "ple"]);
            }
            // Three swaps per Gemma layer except the first embedding.
            let (mut cur, mut other) = if !self.shard.first() && self.shard.layers.start.is_multiple_of(2) { (ab.h2, ab.h) } else { (ab.h, ab.h2) };
            // Each block's output (tmp) is post-normed into the residual by the next GEMV.
            let mut sand = |post: u64| {
                let r = [cur, other, post];
                std::mem::swap(&mut cur, &mut other);
                r
            };
            let mut prev = (!self.shard.first()).then(|| (opt(&self.boundary_norm), gs.boundary_scale));
            for (li, l) in self.layers.iter().enumerate() {
                let Mixer::Std(at) = &l.mixer else { unreachable!() };
                let pl = l.ple.as_ref().unwrap();
                let (lhd, inter) = (at.hd as i32, l.inter as i32);
                let (im, x, sv, f1) = match prev {
                    None => (IN_RMS, ab.h, [0; 3], 0.0), // layer 0: h = e, unswapped
                    Some((post, sc)) => (IN_SANDWICH, ab.tmp, sand(post), sc),
                };
                ops.push(Op {
                    ty: OP_GEMV,
                    in_mode: im,
                    out_mode: OUT_BF16,
                    n: at.n_in,
                    k: hp,
                    i0: hidden,
                    f0: eps,
                    f1,
                    w: at.w_in.ptr(s),
                    x,
                    y: ab.proj,
                    p: [0, 0, a!(l.ln1), 0, 0, 0, 0],
                    s: sv,
                    ..Default::default()
                });
                let (kc, vc) = match at.donor {
                    Some(dn) if dn < self.shard.layers.start => {
                        let (k, v) = &gs.mirrors[&dn];
                        (a!(k), a!(v))
                    }
                    Some(dn) => match &self.layers[dn - self.shard.layers.start].mixer {
                        Mixer::Std(d) => (a!(d.kc), a!(d.vc)),
                        _ => unreachable!(),
                    },
                    None => (a!(at.kc), a!(at.vc)),
                };
                // i3: q/k norm rounds once | v RMSNorm | shared KV.
                let flags = 1 | 2 | if at.donor.is_some() { 4 } else { 0 };
                ops.push(Op {
                    ty: OP_ATTN_G,
                    n: at.rows as i32,
                    k: at.window as i32,
                    i0: nh,
                    i1: nkv,
                    i2: lhd,
                    i3: flags,
                    f0: eps,
                    f1: 1.0,
                    x: ab.proj,
                    y: ab.act,
                    p: [opt(&at.q_norm), opt(&at.k_norm), a!(self.ropes[at.rope]), ab.pos, kc, vc, 0],
                    sp: ATTN_PARTS as i32,
                    part: self.attn_part.as_ref().map_or(0, |b| a!(b)),
                    ..Default::default()
                });
                ops.push(Op {
                    ty: OP_GEMV,
                    in_mode: IN_PLAIN,
                    out_mode: OUT_BF16,
                    n: hidden,
                    k: nh * lhd,
                    w: at.w_out.ptr(s),
                    x: ab.act,
                    y: ab.tmp,
                    ..Default::default()
                });
                ops.push(Op {
                    ty: OP_GEMV,
                    in_mode: IN_SANDWICH,
                    out_mode: OUT_BF16,
                    n: 2 * inter,
                    k: hp,
                    i0: hidden,
                    f0: eps,
                    w: l.w_gate_up.ptr(s),
                    x: ab.tmp,
                    y: ab.proj,
                    p: [0, 0, a!(l.ln2), 0, 0, 0, 0],
                    s: sand(opt(&l.post1)),
                    ..Default::default()
                });
                ops.push(Op {
                    ty: OP_GEMV,
                    in_mode: IN_GEGLU,
                    out_mode: OUT_BF16,
                    n: hidden,
                    k: inter,
                    w: l.w_down.ptr(s),
                    x: ab.proj,
                    y: ab.tmp,
                    ..Default::default()
                });
                // Per-layer input: gate GEMV on the raw residual (no norm weight) into the
                // lower half of this layer's [gate | input] pair, then its GeGLU projection.
                let pb = ab.buf + ((self.shard.layers.start + li) * 2 * ple * 2) as u64;
                ops.push(Op {
                    ty: OP_GEMV,
                    in_mode: IN_SANDWICH,
                    out_mode: OUT_BF16,
                    n: ple as i32,
                    k: hp,
                    i0: hidden,
                    f0: eps,
                    w: pl.gate.ptr(s),
                    x: ab.tmp,
                    y: pb,
                    s: sand(opt(&l.post2)),
                    ..Default::default()
                });
                ops.push(Op {
                    ty: OP_GEMV,
                    in_mode: IN_GEGLU,
                    out_mode: OUT_BF16,
                    n: hidden,
                    k: ple as i32,
                    w: pl.proj.ptr(s),
                    x: pb,
                    y: ab.tmp,
                    ..Default::default()
                });
                labels.extend(["attn.in_proj", "attn", "attn.o_proj", "mlp.gate_up", "mlp.down", "ple.gate", "ple.proj"]);
                prev = Some((a!(pl.norm), pl.scalar));
            }
            ends.push(ops.len());
            if self.shard.head {
                let (post, sc) = if self.shard.return_head { (opt(&self.boundary_norm), gs.boundary_scale) } else { prev.unwrap() };
                ops.push(Op {
                    ty: OP_GEMV,
                    in_mode: IN_SANDWICH,
                    out_mode: OUT_LOGITS,
                    n: c.vocab as i32,
                    k: hp,
                    i0: hidden,
                    f0: eps,
                    f1: sc,
                    i4: gs.softcap as i32,
                    w: self.embed.as_ref().unwrap().ptr(s),
                    x: ab.tmp,
                    y: ab.logits,
                    p: [ab.tok, ab.pos, a!(self.final_norm), pv, pi, done, 0],
                    s: if self.shard.return_head { [ab.h, ab.h2, post] } else { sand(post) },
                    ..Default::default()
                });
                labels.push("lm_head");
            }
        } else {
            let nl = self.layers.len();
            let mut kept = 0;
            for (gi, l) in self.layers.iter().cycle().take(nl * c.loops).enumerate() {
                let (li, pass) = (gi % nl, gi / nl);
                if li == 0 && pass > 0 && self.shard.first() {
                    // Nanbeige loops: h = final_norm(h) between passes (via h2, one block writes).
                    for (x, y, copy) in [(ab.h, ab.h2, 0), (ab.h2, ab.h, 1)] {
                        ops.push(Op {
                            ty: OP_NORM,
                            k: hp,
                            i0: hidden,
                            i1: rw,
                            i2: copy,
                            f0: eps,
                            x,
                            y,
                            p: [0, 0, a!(self.final_norm), 0, 0, 0, 0],
                            ..Default::default()
                        });
                        labels.push("loop.norm");
                    }
                }
                let (w_in, _, n_in) = l.mixer.mats();
                // SenseNova-Loop: the blocks read a mix of the residual streams (in h2) and
                // write to tmp, which the next mhc op merges into the streams.
                let mhc = |r: Option<usize>, flags: i32| {
                    let m = l.mhc.as_ref().unwrap();
                    let (w, b) = r.map_or((0, 0), |r| (a!(m.routers[r].0), a!(m.routers[r].1)));
                    Op {
                        ty: OP_MHC,
                        k: hidden,
                        i2: flags,
                        i3: m.iterations,
                        x: ab.h,
                        y: ab.h2,
                        p: [w, b, 0, 0, 0, 0, 0],
                        s: [ab.tmp, 0, 0],
                        ..Default::default()
                    }
                };
                let res_y = if l.mhc.is_some() { ab.tmp } else { res_y };
                let mhc_x = ab.h2 + hidden as u64 * 4;
                if let Some(m) = &l.mhc {
                    ops.push(mhc(Some(0), m.first as i32));
                    labels.push("mhc");
                }
                let bias = if let Mixer::Std(at) = &l.mixer { opt(&at.bias) } else { 0 };
                let proj = if ab.keep != 0 && l.mixer.recurrent() {
                    kept += 1;
                    ab.keep + ((kept - 1) * self.keep_row().1) as u64
                } else {
                    ab.proj
                };
                if gi == 0 && self.inp.is_some() {
                    // Embedding input: the row seeds h, and the first layer reads h like the others.
                    ops.push(Op { ty: OP_NORM, k: hp, i2: 1, x: ab.inp, y: ab.h, ..Default::default() });
                    labels.push("input");
                }
                // in_proj: the first layer reads the embedding row (and seeds h).
                ops.push(if gi == 0 && self.shard.first() && self.inp.is_none() {
                    Op {
                        ty: OP_GEMV,
                        in_mode: IN_EMBED,
                        out_mode: OUT_BF16,
                        n: n_in,
                        k: hp,
                        i0: rk,
                        i1: rw | embed_bits,
                        f0: eps,
                        w: w_in.ptr(s),
                        x: self.embed.as_ref().unwrap().ptr(s),
                        y: proj,
                        p: [ab.tok, ab.h, a!(l.ln1), 0, 0, 0, bias],
                        ..Default::default()
                    }
                } else {
                    let (im, x, sv) = if l.mhc.is_some() { (IN_RMS, mhc_x, [0; 3]) } else { norm_in(post2) };
                    Op {
                        ty: OP_GEMV,
                        in_mode: im,
                        out_mode: OUT_BF16,
                        n: n_in,
                        k: hp,
                        i0: rk,
                        i1: rw,
                        f0: eps,
                        w: w_in.ptr(s),
                        x,
                        y: proj,
                        p: [0, 0, a!(l.ln1), 0, 0, 0, bias],
                        s: sv,
                        ..Default::default()
                    }
                });
                labels.push(match (gi, &l.mixer) {
                    (0, _) => "in_proj (embed)",
                    (_, Mixer::Delta(_)) => "delta.in_proj",
                    (_, Mixer::Conv(_)) => "conv.in_proj",
                    _ => "attn.in_proj",
                });
                // Sandwich models (Muse Glimmer): the in_proj above wrote the previous layer's
                // output (its post-normed MLP added) to s1; a draft model's captures copy it.
                if sw
                    && ab.cap != 0
                    && gi > 0
                    && let Some(j) = self.cap_ids.iter().position(|&id| id == gi - 1)
                {
                    let h = ops.last().unwrap().s[1];
                    ops.push(Op { ty: OP_NORM, k: hidden, i2: 1, x: h, y: ab.cap + (j * c.hidden * 2) as u64, ..Default::default() });
                    labels.push("capture");
                }
                match &l.mixer {
                    Mixer::Delta(d) => {
                        ops.push(Op {
                            ty: OP_DELTA,
                            i0: nvh,
                            i1: c.nkh as i32,
                            w: a!(d.state),
                            x: proj,
                            y: ab.act,
                            p: [a!(d.ring), a!(d.conv_w), a!(d.neg_a), a!(d.dt_bias), ab.pos, 0, 0],
                            ..Default::default()
                        });
                        let z = proj + qkv_dim * 2;
                        ops.push(Op {
                            ty: OP_GEMV,
                            in_mode: IN_GATED,
                            out_mode: OUT_RES,
                            n: hidden,
                            k: nvh * 128,
                            f0: eps,
                            w: d.w_out.ptr(s),
                            x: ab.act,
                            y: res_y,
                            p: [z, a!(d.norm_w), 0, 0, 0, 0, 0],
                            ..Default::default()
                        });
                        labels.extend(["delta.mix", "delta.out_proj"]);
                    }
                    Mixer::Attn(at) => {
                        ops.push(Op {
                            ty: OP_ATTN,
                            n: MAX_CONTEXT as i32,
                            i0: nh,
                            i1: nkv,
                            i2: rd,
                            f0: eps,
                            f1: 1.0 / (hd as f32).sqrt(),
                            f2: c.rope_scale,
                            x: ab.proj,
                            y: ab.act,
                            p: [a!(at.q_w1), a!(at.k_w1), a!(self.inv_freq), ab.pos, a!(at.kc), a!(at.vc), 0],
                            sp: ATTN_PARTS as i32,
                            part: self.attn_part.as_ref().map_or(0, |b| a!(b)),
                            ..Default::default()
                        });
                        ops.push(Op {
                            ty: OP_GEMV,
                            in_mode: IN_PLAIN,
                            out_mode: OUT_RES,
                            n: hidden,
                            k: nh * hd,
                            w: at.w_out.ptr(s),
                            x: ab.act,
                            y: res_y,
                            ..Default::default()
                        });
                        labels.extend(["attn", "attn.o_proj"]);
                    }
                    Mixer::Std(at) => {
                        ops.push(Op {
                            ty: OP_ATTN_STD,
                            n: at.rows as i32,
                            k: at.window as i32,
                            i0: nh,
                            i1: nkv,
                            i2: hd,
                            f0: eps,
                            f1: 1.0 / (hd as f32).sqrt(),
                            x: ab.proj,
                            y: ab.act,
                            i3: qk_once as i32 | c.rope_mode,
                            i4: at.gate,
                            p: {
                                let (kc, vc) = if pass == 0 { (&at.kc, &at.vc) } else { (&at.kv_loops[pass - 1].0, &at.kv_loops[pass - 1].1) };
                                [opt(&at.q_norm), opt(&at.k_norm), a!(self.ropes[at.rope]), ab.pos, a!(kc), a!(vc), 0]
                            },
                            sp: ATTN_PARTS as i32,
                            part: self.attn_part.as_ref().map_or(0, |b| a!(b)),
                            ..Default::default()
                        });
                        ops.push(Op {
                            ty: OP_GEMV,
                            in_mode: IN_PLAIN,
                            out_mode: out_res,
                            n: hidden,
                            k: c.qp as i32,
                            w: at.w_out.ptr(s),
                            x: ab.act,
                            y: res_y,
                            ..Default::default()
                        });
                        labels.extend(["attn", "attn.o_proj"]);
                    }
                    Mixer::Conv(cv) => {
                        ops.push(Op {
                            ty: OP_CONV,
                            i0: hidden,
                            i1: c.conv_width as i32,
                            x: proj,
                            y: ab.act,
                            p: [a!(cv.ring), a!(cv.conv_w), 0, 0, ab.pos, 0, 0],
                            ..Default::default()
                        });
                        ops.push(Op {
                            ty: OP_GEMV,
                            in_mode: IN_PLAIN,
                            out_mode: out_res,
                            n: hidden,
                            k: hp,
                            w: cv.w_out.ptr(s),
                            x: ab.act,
                            y: res_y,
                            ..Default::default()
                        });
                        labels.extend(["conv", "conv.out_proj"]);
                    }
                }
                if l.mhc.is_some() {
                    ops.push(mhc(Some(1), 0));
                    labels.push("mhc");
                }
                let (im, x, sv) = if l.mhc.is_some() { (IN_RMS, mhc_x, [0; 3]) } else { norm_in(opt(&l.post1)) };
                ops.push(Op {
                    ty: OP_GEMV,
                    in_mode: im,
                    out_mode: OUT_BF16,
                    n: 2 * ip,
                    k: hp,
                    i0: rk,
                    i1: rw,
                    f0: eps,
                    w: l.w_gate_up.ptr(s),
                    x,
                    y: ab.proj,
                    p: [0, 0, a!(l.ln2), 0, 0, 0, 0],
                    s: sv,
                    ..Default::default()
                });
                ops.push(Op {
                    ty: OP_GEMV,
                    in_mode: IN_SWIGLU,
                    out_mode: out_res,
                    n: hidden,
                    k: ip,
                    w: l.w_down.ptr(s),
                    x: ab.proj,
                    y: res_y,
                    ..Default::default()
                });
                labels.extend(["mlp.gate_up", "mlp.down"]);
                if l.mhc.as_ref().is_some_and(|m| m.last) {
                    ops.push(mhc(None, 2));
                    labels.push("mhc");
                }
                post2 = opt(&l.post2);
                if ab.cap != 0
                    && !sw
                    && let Some(j) =
                        self.cap_ids.iter().position(|&id| id == if self.shard.split() { pass * self.shard.total + self.shard.layers.start + li } else { gi })
                {
                    // The residual after this unrolled layer, for a draft model (copy, block 0).
                    ops.push(Op { ty: OP_NORM, k: hidden, i2: 1, x: ab.h, y: ab.cap + (j * c.hidden * 2) as u64, ..Default::default() });
                    labels.push("capture");
                }
                if li + 1 == nl || self.shard.runs.contains(&(gi + 1)) {
                    ends.push(ops.len());
                }
            }
            if self.shard.head {
                if self.shard.return_head {
                    post2 = opt(&self.boundary_norm);
                }
                let head = self.lm_head.as_ref().or(self.embed.as_ref()).unwrap().ptr(s);
                let (im, x, sv) = norm_in(post2);
                ops.push(Op {
                    ty: OP_GEMV,
                    in_mode: im,
                    out_mode: OUT_LOGITS,
                    n: c.vocab as i32,
                    k: hp,
                    i0: rk,
                    i1: rw,
                    f0: eps,
                    w: head,
                    x,
                    y: ab.logits,
                    p: [ab.tok, ab.pos, a!(self.final_norm), pv, pi, done, 0],
                    s: sv,
                    i4: c.muse.map_or(0, |m| m.2),
                    f3: c.muse.map_or(0.0, |m| m.1),
                    ..Default::default()
                });
                labels.push("lm_head");
                if self.mtp.is_some() {
                    // After the lm_head: tok = the chosen token, pos = this token's + 1 (the entry's slot).
                    let (o, l) = self.mtp_ops(ab, ab.h, a!(self.final_norm), ab.tok, ab.pos, true, pv, pi, done);
                    ops.extend(o);
                    labels.extend(l);
                }
            }
        }

        if let Some((pe, ..)) = c.muse {
            ops.iter_mut().filter(|o| o.ty == OP_GEMV && o.in_mode == IN_SANDWICH).for_each(|o| o.f2 = pe);
        }
        if c.kpad {
            // Zero-padded K under --hz: BF16 GEMVs keep lane = chunk % 32 (op.i2).
            ops.iter_mut().filter(|o| o.ty == OP_GEMV).for_each(|o| o.i2 = 1);
        }
        // Split-K: the same slice counts as the Huffman layouts (split_slices).
        // A tied lm_head shares the embedding matrix, which is stored without split-K.
        let embed_ptr = self.embed.as_ref().map(|e| e.ptr(s));
        for op in ops.iter_mut().filter(|o| o.ty == OP_GEMV) {
            op.sp =
                if op.out_mode == OUT_LOGITS && Some(op.w) == embed_ptr { 0 } else { split_slices(op.n as usize, op.k as usize, self.nw, self.split) as i32 };
            if op.sp > 0 {
                op.part = self.split_part.as_ref().expect("split partials").device_ptr(s).0;
            }
        }
        if self.shard.head {
            ends.push(ops.len());
        }
        (ops, labels, ends)
    }

    /// Build the op table for the persistent megakernel and switch `step` to it.
    pub fn enable_mega(&mut self, ctx_ptx: Option<&str>) -> Result<()> {
        self.mega = Some(self.build_mega(None, ctx_ptx)?.0);
        self.plan_cpu()
    }

    /// The decode megakernel of this model, or with `draft` (`--bit-split`) the one that reads
    /// only the bits in VRAM.
    pub(super) fn build_mega(&mut self, draft: Option<SplitMode>, ctx_ptx: Option<&str>) -> Result<(Mega, Arc<CudaModule>)> {
        let ctx = self._ctx.clone();
        let (hz, hz2) = (self.hz || draft.is_some(), self.hz2 || draft.is_some());
        let anyk = [self.d.hp, self.d.ip, self.d.qp].iter().any(|k| k % 256 != 0);
        ensure!(self.gemma.is_none() || self.d.sandwich, "Gemma 4 needs the sandwich builds");
        // Pascal has 48 KB per block for the staged input and the static tables together.
        let limit = self._ctx.attribute(cu::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN)? as usize;
        let pk = hz && !self.d.sandwich && (self.d.ip > PK_IP || self.d.ip * 4 + 4096 > limit);
        let c = self.d.clone();
        ensure!(c.llama || c.hd == 256, "megakernel attention assumes head_dim == 256 (= block size)");
        // HZ embedding row: x f32, the row bf16, stream words, LUT (hz_row in mega.cu).
        let embed_row = c.hp * 6 + 32 * 4 * ((4 * c.hp / 8).div_ceil(32) * 2 + 5) + draft.map_or(512, |d| d.lut_bytes());
        // attn_std_op: 512 + 64 + 2048 floats; attn_std_pair (KVZ): 768 + 64 + 2048;
        // attn_op / delta_op fit in that too.
        // attn_g_op (head_dim 512): 1088 + 8 * 512 floats; attn_g_pair (KVZ): 3 * 512 + 64 + 8 * 512.
        // The MLP input is staged as packed bf16 for Gemma (GeGLU) and in the _pk builds.
        let xs_ip = if self.gemma.is_some() || pk { c.ip / 2 } else { c.ip };
        let smem = (xs_ip.max(c.hp).max(c.qp).max(768 + 64 + 2048).max(1088 + 8 * 512).max(3 * 512 + 64 + 8 * 512) * 4).max(embed_row) as u32;
        let s = &self.stream;
        // Argmax partials per block: the grid is known once the build is chosen (below).
        let pv = s.alloc_zeros::<f32>(self.sms as usize * 8)?;
        let pi = s.alloc_zeros::<i32>(self.sms as usize * 8)?;
        let ptr = |p: u64| p;
        macro_rules! a {
            ($x:expr) => {
                ptr($x.device_ptr(s).0)
            };
        }
        if self.attn_part.is_none() {
            let hd = self
                .layers
                .iter()
                .filter_map(|l| match &l.mixer {
                    Mixer::Std(a) => Some(a.hd),
                    Mixer::Attn(_) => Some(c.hd),
                    _ => None,
                })
                .chain(self.mtp.iter().map(|_| c.hd))
                .max()
                .unwrap_or(0);
            self.attn_part = Some(s.alloc_zeros::<f32>(c.nh + c.nh * ATTN_PARTS * (hd + 2))?);
        }
        if self.split > 0 && self.split_part.is_none() {
            self.split_part = Some(s.alloc_zeros::<f32>(SPLIT_GMAX * (1 + SPLIT_CMAX * HZ_ROWS))?);
        }
        let ab = Acts::of(self);
        let done = s.alloc_zeros::<u32>(1)?;
        let (mut ops, labels, ends) = self.mega_ops(&ab, a!(pv), a!(pi), a!(done));
        if let Some(f) = self.gemma.as_ref().and_then(|g| g.ple_file.as_ref()) {
            // The row of the token being drafted is the table's first.
            ops.iter_mut().filter(|o| o.ty == OP_PLE).for_each(|o| o.p[1] = a!(f.zero));
        }
        // SAFETY: Op is repr(C) plain data.
        // Split-K: the same slice counts as the Huffman layouts (split_slices).
        // Split-K GEMVs (wide GPUs): BF16 has its own builds (with the split loop next to the
        // usual one the GEMVs spill); the Huffman builds have it.
        // The _sp builds run every GEMV through the split-order loop (whole row groups of 4,
        // K % 256 == 0).
        let gemvs = || ops.iter().filter(|o| o.ty == OP_GEMV);
        let any_split = gemvs().any(|o| o.sp > 0) && gemvs().all(|o| (o.n as usize).is_multiple_of(HZ_ROWS) && o.k % 256 == 0);
        let base = match (hz, anyk, self.d.sandwich) {
            (false, _, false) if any_split => "mega_sp",
            (false, _, true) if any_split => "mega_sw_sp",
            (true, false, false) if pk => "mega_hz_pk",
            (true, true, false) if pk => "mega_hz_anyk_pk",
            (false, _, false) => "mega",
            (true, false, false) => "mega_hz",
            (true, true, false) => "mega_hz_anyk",
            (false, _, true) => "mega_sw",
            (true, false, true) => "mega_hz_sw",
            (true, true, true) => "mega_hz_anyk_sw",
        };
        let mut name = if hz2 { base.replacen("mega_hz", "mega_hz2", 1) } else { base.to_string() };
        if self.kvz_on {
            name.push_str("_kvz");
        }
        if let Some(bits) = draft {
            name.push_str(&bits.build());
        }
        let ptx = mega_ptx(&name).ok_or_else(|| anyhow::anyhow!("no megakernel build {name}"))?;
        let m = load_ptx(&ctx, ctx_ptx.unwrap_or(ptx))?;
        if self.kvz_on {
            // Worst case per decode step: every q-head block writes its kv head's k and v
            // (raw rows of hd / 8 units).
            let mut step = 0;
            for l in &self.layers {
                match &l.mixer {
                    Mixer::Std(a) if a.donor.is_none() => step += self.d.nh * 2 * a.hd / 8,
                    Mixer::Attn(_) => step += self.d.nh * 2 * self.d.hd / 8,
                    _ => {}
                }
            }
            let step = step * self.d.loops;
            let mut kz = KvzPool::new(s, step, (step * 16).max(1))?;
            kz.add_module(s, m.clone())?;
            self.kvz = Some(kz);
        }
        let func = m.load_function("mega_step")?;
        // Above 48 KB (Gemma 4 double-wide MLP: 12288 staged floats) dynamic shared memory needs an opt-in.
        let fixed = func.get_attribute(cu::CUfunction_attribute::CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES)? as u32;
        let limit = ctx.attribute(cu::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN)? as u32;
        ensure!(
            smem + fixed <= limit,
            "{name}: need {smem} dynamic + {fixed} static shared bytes per block, device limit {limit} (K={}, hidden={})",
            c.ip,
            c.hp
        );
        func.set_attribute(cu::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem as i32)?;
        let per_sm = func.occupancy_max_active_blocks_per_multiprocessor(256, smem as usize, None)?;
        ensure!(per_sm > 0 && per_sm <= 8, "megakernel occupancy {per_sm} blocks per SM");
        if std::env::var_os("AMAF_HZ_STATS").is_some() {
            let splits = gemvs().filter(|o| o.sp > 0).count();
            eprintln!("{name}: shared bytes dynamic={smem} static={fixed} limit={limit} blocks/SM={per_sm} split_ops={splits}");
        }
        let grid = self.sms * per_sm;
        let feed = s.alloc_zeros::<u32>(self.d.ctx + 1)?;
        // The first logits op is the model's lm_head (an MTP draft head may follow).
        let head = ops.iter().position(|o| o.ty == OP_GEMV && o.out_mode == OUT_LOGITS).unwrap_or(ops.len());
        ensure!(!self.shard.head || head < ops.len(), "no lm_head op");
        let mut pre = ops[..head].to_vec();
        pre.push(Op { ty: OP_FEED, i0: (self.d.ctx + 1) as i32, p: [a!(self.tok), a!(self.pos), feed.device_ptr(s).0, 0, 0, 0, 0], ..Default::default() });
        if self.mtp.is_some() {
            // After OP_FEED: tok = the next prompt token, pos = the entry's slot.
            pre.extend(self.mtp_ops(&ab, ab.h, a!(self.final_norm), ab.tok, ab.pos, false, 0, 0, 0).0);
        }
        // A tied head on the first GPU runs separately after the residual returns.
        // End both tables with a NOP so the grid clears the previous GEMV counter
        // before switching tables. Only the head advances this shard's position.
        let mut passes = if self.shard.split() && (c.loops > 1 || !self.shard.runs.is_empty()) { pipeline::phases(s, &ops, &ends)? } else { Vec::new() };
        let nop = Op { ty: 5, ..Default::default() };
        let separate;
        let ops = if self.shard.return_head {
            if self.mtp.is_some() {
                // The caller supplies the next prompt token after the final
                // residual returns. OP_FEED only advances the entry position.
                let mut tail = pre.split_off(head);
                tail[0].i0 = 0;
                tail.push(nop);
                // SAFETY: contiguous C-layout op descriptors.
                let bytes = unsafe { std::slice::from_raw_parts(tail.as_ptr().cast::<u8>(), std::mem::size_of_val(tail.as_slice())) };
                passes.push(pipeline::Phase { ops: s.clone_htod(bytes)?, len: tail.len() as i32 });
                pre.push(nop);
            } else {
                *pre.last_mut().unwrap() = nop;
            }
            separate = ops[head..].iter().copied().chain([nop]).collect::<Vec<_>>();
            &separate[..]
        } else {
            // The grid resets the last GEMV counter on entry by table length.
            // Keep MTP prefill and decode aligned when they share counters.
            if self.mtp.is_some() {
                pre.resize(ops.len(), nop);
            }
            &ops[..]
        };
        let bytes = unsafe { std::slice::from_raw_parts(ops.as_ptr() as *const u8, std::mem::size_of_val(ops)) };
        let pre_bytes = unsafe { std::slice::from_raw_parts(pre.as_ptr() as *const u8, std::mem::size_of_val(pre.as_slice())) };
        let mega = Mega {
            passes,
            embed_row: m.load_function("hz_embed").ok(),
            build: name.clone(),
            func,
            ops: s.clone_htod(bytes)?,
            nops: ops.len() as i32,
            grid,
            smem,
            bar: s.alloc_zeros(1)?,
            bar_base: 0,
            _pv: pv,
            _pi: pi,
            _done: done,
            // + HZ_TRACE builds: 4 timestamps per op and block from index 4096.
            times: s.alloc_zeros(4096 + ops.len() * grid as usize * 4)?,
            cnts: s.alloc_zeros(ops.len().max(pre.len()))?,
            timing: false,
            labels,
            pre_ops: s.clone_htod(pre_bytes)?,
            pre_nops: pre.len() as i32,
            host: (ops.to_vec(), pre),
            feed,
            pf: (
                m.load_function("pf_stage")?,
                m.load_function("pf_finish")?,
                m.load_function(if draft.is_some() { "bs_join" } else { "pf_dequant" })?,
                if c.sandwich { None } else { m.load_function("pf_delta").ok().zip(m.load_function("pf_delta_ring").ok()) },
                m.load_function("pf_attn_kq")?,
                m.load_function("pf_attn_q")?,
                m.load_function("pf_conv").ok(),
            ),
            pf_mhc: m.load_function("pf_mhc").ok(),
        };
        Ok((mega, m))
    }

    /// One megakernel step with per-op timing: (label, calls, total ms) by time, and the step total.
    pub fn profile_mega(&mut self, token: u32) -> Result<(Vec<(&'static str, usize, f64)>, f64)> {
        self.stream.memcpy_htod(&[token], &mut self.tok)?;
        self.mega.as_mut().context("megakernel not enabled")?.timing = true;
        self.launch_mega()?;
        self.host_pos += 1;
        let m = self.mega.as_mut().unwrap();
        m.timing = false;
        let t = self.stream.clone_dtoh(&m.times)?;
        if let Ok(path) = std::env::var("AMAF_TRACE") {
            std::fs::write(path, t.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
        }
        let mut agg: Vec<(&'static str, usize, f64)> = Vec::new();
        for (i, l) in m.labels.iter().enumerate() {
            let ms = (t[i + 1] - t[i]) as f64 / 1e6;
            match agg.iter_mut().find(|a| a.0 == *l) {
                Some(a) => {
                    a.1 += 1;
                    a.2 += ms;
                }
                None => agg.push((l, 1, ms)),
            }
        }
        agg.sort_by(|a, b| b.2.total_cmp(&a.2));
        Ok((agg, (t[m.labels.len()] - t[0]) as f64 / 1e6))
    }

    /// Bytes of all GEMV weights and the embedding as stored in VRAM.
    /// Add weights that differ from the loaded ones (`changed`, `loader::changed_tensors`):
    /// only the matrices holding them are uploaded, the rest is shared with the base.
    /// `base`: the maps the model was built from. Returns the variant's number.
    pub fn add_variant(&mut self, base: &HashMap<String, RawTensor>, changed: &HashMap<String, RawTensor>) -> Result<usize> {
        ensure!(self.lfm3, "weight variants: LFM3 only for now");
        ensure!(self.offloaded().is_none(), "weight variants: not with --offload");
        ensure!(!self.kvz_on && !self.shard.split() && self.lanes.is_none(), "weight variants: one GPU, no --kvz, no --parallel");
        ensure!(self.variant.is_none(), "add variants while the base is active");
        let mut used = std::collections::HashSet::new();
        let mut mats = Vec::new();
        for (i, l) in self.layers.iter().enumerate() {
            let p = format!("model.layers.{i}");
            let a = format!("{p}.self_attn");
            let (w_in, out) = match &l.mixer {
                Mixer::Std(_) => {
                    let mut names = vec![format!("{a}.q_proj.weight"), format!("{a}.k_proj.weight"), format!("{a}.v_proj.weight")];
                    if base.contains_key(&format!("{a}.qkv_proj.weight")) {
                        names = vec![format!("{a}.qkv_proj.weight")];
                    }
                    names.push(format!("{a}.gate_proj.weight"));
                    (names, format!("{a}.o_proj.weight"))
                }
                _ => (vec![format!("{p}.conv.in_proj.weight")], format!("{p}.conv.out_proj.weight")),
            };
            let slots = [
                (Slot::In, w_in),
                (Slot::Out, vec![out]),
                (Slot::GateUp, vec![format!("{p}.feed_forward.w1.weight"), format!("{p}.feed_forward.w3.weight")]),
                (Slot::Down, vec![format!("{p}.feed_forward.w2.weight")]),
            ];
            for (slot, names) in slots {
                if !names.iter().any(|n| changed.contains_key(n)) {
                    continue;
                }
                let mut v = Vec::new();
                let mut k = 0;
                for n in &names {
                    let t = changed.get(n).or_else(|| base.get(n)).with_context(|| format!("missing tensor {n}"))?;
                    ensure!(t.shape.len() == 2 && t.dtype == "BF16", "{n}: a variant matrix must be 2-D BF16");
                    k = t.shape[1];
                    v.extend(t.bf16()?);
                    used.insert(n.clone());
                }
                mats.push((i, slot, self.mat_layout.upload(&self.stream, v, k, false)?.0));
            }
        }
        if let Some(n) = changed.keys().filter(|n| !used.contains(*n)).min() {
            anyhow::bail!("{n}: differs from the base model, and only the attention, conv and MLP matrices can");
        }
        self.variants.push(mats);
        Ok(self.variants.len() - 1)
    }

    /// Run a variant (`None`: the base weights). A change clears the KV cache and states.
    pub fn set_variant(&mut self, v: Option<usize>) -> Result<()> {
        ensure!(v.is_none_or(|v| v < self.variants.len()), "no such weight variant");
        if v == self.variant {
            return Ok(());
        }
        // (pointer before, pointer after) of every matrix swapped, to repoint the op tables.
        let mut moved = HashMap::new();
        for i in [self.variant, v].into_iter().flatten() {
            for (layer, slot, mat) in &mut self.variants[i] {
                let cur = self.layers[*layer].slot_mut(*slot)?;
                let before = cur.ptr(&self.stream);
                std::mem::swap(cur, mat);
                let after = cur.ptr(&self.stream);
                // Back to the base and on to the next variant: one move, from the first pointer.
                let first = moved.iter().find(|&(_, &to)| to == before).map_or(before, |(&from, _)| from);
                moved.insert(first, after);
            }
        }
        self.variant = v;
        if let Some(m) = self.mega.as_mut() {
            for (table, dev) in [(&mut m.host.0, &mut m.ops), (&mut m.host.1, &mut m.pre_ops)] {
                for o in table.iter_mut().filter(|o| o.ty == OP_GEMV) {
                    o.w = moved.get(&o.w).copied().unwrap_or(o.w);
                }
                // SAFETY: Op is repr(C) plain data.
                let bytes = unsafe { std::slice::from_raw_parts(table.as_ptr().cast::<u8>(), std::mem::size_of_val(table.as_slice())) };
                self.stream.memcpy_htod(bytes, dev)?;
            }
        }
        // Built from the layers' matrices when next needed.
        self.prefill = None;
        self.pf_tried = false;
        self.graph = None;
        self.spec = None;
        self.spec_pair = None;
        self.reset()
    }
}
