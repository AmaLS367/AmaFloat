//! Vulkan compute-op table builders for standard models and Gemma 4.
use super::*;

impl VkModel {
    /// The copy of unrolled layer `gi`'s output (at `x`) into the capture row, if captured.
    pub(super) fn capture_op(&self, gi: usize, x: u64, ops: &mut Vec<VkOp>, labels: &mut Vec<&'static str>) {
        let (Some(cap), Some(j)) = (&self.cap, self.cap_ids.iter().position(|&id| id == gi)) else { return };
        let h = self.d.hidden;
        ops.push(VkOp { ty: OP_NORM, k: h as i32, i2: 1, x, y: cap.addr + (j * h * 2) as u64, ..Default::default() });
        labels.push("capture");
    }

    pub(super) fn ops_list(&self) -> (Vec<VkOp>, Vec<&'static str>) {
        if self.gemma.is_some() {
            return self.ops_gemma();
        }
        let d = &self.d;
        let (hidden, hp) = (d.hidden as i32, d.hp as i32);
        let ng = if d.norm_groups > 1 { (d.norm_groups as i32) << 8 } else { 0 };
        // RMS ops: i0 = true K (padding), i1 bit 0 = transformers rounding (Llama-like).
        let (rk, rw) = if d.q35 { (0, 0) } else { (hidden, !d.norm_once as i32 | ng) };
        let (tok, pos, end) = (self.state.addr, self.state.addr + 4, self.state.addr + 8);
        let opt = |b: &Option<Buffer>| b.as_ref().map_or(0, |b| b.addr);
        let mut ops = Vec::new();
        let mut labels = Vec::new();
        let nl = self.layers.len();
        // Sandwich norms (LFM3): block outputs go to tmp; the next GEMV's input stage adds their
        // post-norm to the residual (cur -> other, then swapped) and norms the sum.
        let sw = d.sandwich;
        let (mut cur, mut other) = (self.h.addr, self.h2.addr);
        let tmp = self.tmp.addr;
        // (in_mode, x, s) of a GEMV that norms the residual stream with post-norm `post`.
        let mut norm_in = |post: u64| {
            if sw {
                let r = (IN_SANDWICH, tmp, [cur, other, post, 0]);
                std::mem::swap(&mut cur, &mut other);
                r
            } else {
                (IN_RMS, cur, [0; 4])
            }
        };
        let (out_res, res_y) = if sw { (OUT_BF16, tmp) } else { (OUT_RES, self.h.addr) };
        let mut post2 = 0u64;
        for (gi, l) in self.layers.iter().cycle().take(nl * d.loops).enumerate() {
            let (li, pass) = (gi % nl, gi / nl);
            if li == 0 && pass > 0 {
                // Nanbeige loops: h = final_norm(h) between passes (via h2).
                for (x, y, copy) in [(self.h.addr, self.h2.addr, 0), (self.h2.addr, self.h.addr, 1)] {
                    ops.push(VkOp {
                        ty: OP_NORM,
                        k: hp,
                        i0: hidden,
                        i1: rw,
                        i2: copy,
                        f0: d.eps,
                        x,
                        y,
                        p: [0, 0, self.final_norm.addr, 0, 0, 0, 0, 0],
                        ..Default::default()
                    });
                    labels.push("loop.norm");
                }
            }
            let w_in = l.mixer.mats()[0];
            // SenseNova-Loop: the blocks read a mix of the residual streams (in h2) and write to
            // tmp, which the next mhc op merges into the streams.
            let mhc = |r: Option<usize>, flags: i32| {
                let m = l.mhc.as_ref().unwrap();
                let (w, b) = r.map_or((0, 0), |r| (m.routers[r].0.addr, m.routers[r].1.addr));
                VkOp {
                    ty: OP_MHC,
                    k: hidden,
                    i2: flags,
                    i3: m.iterations,
                    x: self.h.addr,
                    y: self.h2.addr,
                    p: [w, b, 0, 0, 0, 0, 0, 0],
                    s: [tmp, 0, 0, 0],
                    ..Default::default()
                }
            };
            let res_y = if l.mhc.is_some() { tmp } else { res_y };
            let mhc_in = (IN_RMS, self.h2.addr + hidden as u64 * 4, [0; 4]);
            if let Some(m) = &l.mhc {
                ops.push(mhc(Some(0), m.first as i32));
                labels.push("mhc");
            }
            let bias = if let Mixer::Std(at) = &l.mixer { opt(&at.bias) } else { 0 };
            ops.push(if gi == 0 {
                // The first in_proj reads the embedding row (and seeds h): BF16 from the matrix
                // at row tok, Huffman from ebuf (decoded by the gather step).
                let (x, t) = match &self.embed {
                    VMat::Bf { buf, .. } => (buf.addr, tok),
                    _ => (self.ebuf.addr, 0),
                };
                VkOp {
                    ty: OP_GEMV,
                    in_mode: IN_EMBED,
                    out_mode: OUT_BF16,
                    n: w_in.n() as i32,
                    k: hp,
                    i0: rk,
                    f0: d.eps,
                    w: w_in.addr(),
                    x,
                    y: self.proj.addr,
                    p: [t, self.h.addr, l.ln1.addr, 0, 0, 0, bias, 0],
                    // Muse Glimmer: i1 bit 1, the embedding through a weightless RMSNorm.
                    i1: rw | if d.muse.is_some() { 2 } else { 0 },
                    ..Default::default()
                }
            } else {
                let (im, x, sv) = if l.mhc.is_some() { mhc_in } else { norm_in(post2) };
                VkOp {
                    ty: OP_GEMV,
                    in_mode: im,
                    out_mode: OUT_BF16,
                    n: w_in.n() as i32,
                    k: hp,
                    i0: rk,
                    i1: rw,
                    f0: d.eps,
                    w: w_in.addr(),
                    x,
                    y: self.proj.addr,
                    p: [0, 0, l.ln1.addr, 0, 0, 0, bias, 0],
                    s: sv,
                    ..Default::default()
                }
            });
            labels.push(if gi == 0 { "in_proj (embed)" } else { "mixer.in_proj" });
            // A sandwich layer's output is formed by the next one's in_proj (in its s[1]).
            if sw && gi > 0 {
                let residual = ops.last().map_or(0, |o| o.s[1]);
                self.capture_op(gi - 1, residual, &mut ops, &mut labels);
            }
            match &l.mixer {
                Mixer::Std(at) => {
                    let (kc, vc) = &at.kv[pass];
                    ops.push(VkOp {
                        ty: OP_ATTN_STD,
                        n: d.ctx as i32,
                        k: at.window as i32,
                        i0: d.nh as i32,
                        i1: d.nkv as i32,
                        i2: d.hd as i32,
                        // Muse Glimmer: the q / k norms round twice (norm, then the q scale).
                        i3: (d.norm_once && d.muse.is_none()) as i32 | d.rope_mode,
                        i4: at.gate,
                        f0: d.eps,
                        f1: 1.0 / (d.hd as f32).sqrt(),
                        x: self.proj.addr,
                        y: self.act.addr,
                        p: [opt(&at.q_norm), opt(&at.k_norm), self._ropes[at.rope].addr, pos, kc.addr, vc.addr, 0, 0],
                        ..Default::default()
                    });
                    ops.push(VkOp {
                        ty: OP_GEMV,
                        in_mode: IN_PLAIN,
                        out_mode: out_res,
                        n: hidden,
                        k: d.qp as i32,
                        w: at.w_out.addr(),
                        x: self.act.addr,
                        y: res_y,
                        ..Default::default()
                    });
                    labels.extend(["attn", "attn.o_proj"]);
                }
                Mixer::Conv(cv) => {
                    ops.push(VkOp {
                        ty: OP_CONV,
                        i0: hidden,
                        i1: cv.width as i32,
                        x: self.proj.addr,
                        y: self.act.addr,
                        p: [cv.ring.addr, cv.conv_w.addr, 0, 0, pos, 0, 0, 0],
                        ..Default::default()
                    });
                    ops.push(VkOp {
                        ty: OP_GEMV,
                        in_mode: IN_PLAIN,
                        out_mode: out_res,
                        n: hidden,
                        k: hp,
                        w: cv.w_out.addr(),
                        x: self.act.addr,
                        y: res_y,
                        ..Default::default()
                    });
                    labels.extend(["conv", "conv.out_proj"]);
                }
                Mixer::Gated(at) => {
                    ops.push(VkOp {
                        ty: OP_ATTN,
                        n: d.ctx as i32,
                        i0: d.nh as i32,
                        i1: d.nkv as i32,
                        i2: d.rd as i32,
                        f0: d.eps,
                        f1: 1.0 / (d.hd as f32).sqrt(),
                        x: self.proj.addr,
                        y: self.act.addr,
                        p: [at.q_w1.addr, at.k_w1.addr, self._ropes[0].addr, pos, at.kc.addr, at.vc.addr, 0, 0],
                        ..Default::default()
                    });
                    ops.push(VkOp {
                        ty: OP_GEMV,
                        in_mode: IN_PLAIN,
                        out_mode: OUT_RES,
                        n: hidden,
                        k: d.qp as i32,
                        w: at.w_out.addr(),
                        x: self.act.addr,
                        y: res_y,
                        ..Default::default()
                    });
                    labels.extend(["attn", "attn.o_proj"]);
                }
                Mixer::Delta(dl) => {
                    ops.push(VkOp {
                        ty: OP_DELTA,
                        i0: d.nvh as i32,
                        i1: d.nkh as i32,
                        w: dl.state.addr,
                        x: self.proj.addr,
                        y: self.act.addr,
                        p: [dl.ring.addr, dl.conv_w.addr, dl.neg_a.addr, dl.dt_bias.addr, pos, 0, 0, 0],
                        ..Default::default()
                    });
                    let qkv_dim = ((2 * d.nkh + d.nvh) * 128) as u64;
                    ops.push(VkOp {
                        ty: OP_GEMV,
                        in_mode: IN_GATED,
                        out_mode: OUT_RES,
                        n: hidden,
                        k: (d.nvh * 128) as i32,
                        f0: d.eps,
                        w: dl.w_out.addr(),
                        x: self.act.addr,
                        y: res_y,
                        p: [self.proj.addr + qkv_dim * 2, dl.norm_w.addr, 0, 0, 0, 0, 0, 0],
                        ..Default::default()
                    });
                    labels.extend(["delta.mix", "delta.out_proj"]);
                }
                Mixer::Gemma(_) => unreachable!("ops_gemma"),
            }
            if l.mhc.is_some() {
                ops.push(mhc(Some(1), 0));
                labels.push("mhc");
            }
            let (im, x, sv) = if l.mhc.is_some() { mhc_in } else { norm_in(l.post1.as_ref().map_or(0, |b| b.addr)) };
            ops.push(VkOp {
                ty: OP_GEMV,
                in_mode: im,
                out_mode: OUT_BF16,
                n: 2 * d.ip as i32,
                k: hp,
                i0: rk,
                i1: rw,
                f0: d.eps,
                w: l.w_gate_up.addr(),
                x,
                y: self.proj.addr,
                p: [0, 0, l.ln2.addr, 0, 0, 0, 0, 0],
                s: sv,
                ..Default::default()
            });
            ops.push(VkOp {
                ty: OP_GEMV,
                in_mode: IN_SWIGLU,
                out_mode: out_res,
                n: hidden,
                k: d.ip as i32,
                w: l.w_down.addr(),
                x: self.proj.addr,
                y: res_y,
                ..Default::default()
            });
            labels.extend(["mlp.gate_up", "mlp.down"]);
            if l.mhc.as_ref().is_some_and(|m| m.last) {
                ops.push(mhc(None, 2));
                labels.push("mhc");
            }
            if !sw {
                self.capture_op(gi, self.h.addr, &mut ops, &mut labels);
            }
            post2 = l.post2.as_ref().map_or(0, |b| b.addr);
        }
        let head = self.lm_head.as_ref().unwrap_or(&self.embed);
        let (im, x, sv) = norm_in(post2);
        ops.push(VkOp {
            ty: OP_GEMV,
            in_mode: im,
            out_mode: OUT_LOGITS,
            n: d.vocab as i32,
            k: hp,
            i0: rk,
            i1: rw,
            i4: d.muse.map_or(0, |m| m.2),
            f0: d.eps,
            f3: d.muse.map_or(0.0, |m| m.1),
            w: head.addr(),
            x,
            y: self.logits.addr,
            p: [0, 0, self.final_norm.addr, 0, 0, 0, 0, 0],
            s: sv,
            ..Default::default()
        });
        labels.push("lm_head");
        ops.push(VkOp { ty: OP_ARGMAX, n: d.vocab as i32, x: self.logits.addr, p: [tok, pos, 0, 0, 0, 0, 0, 0], ..Default::default() });
        labels.push("argmax");
        ops.push(VkOp { ty: OP_FEED, p: [tok, pos, self.ids.addr, end, 0, 0, 0, 0], ..Default::default() });
        labels.push("feed");
        if let Some((pe, ..)) = d.muse {
            ops.iter_mut().filter(|o| o.ty == OP_GEMV && o.in_mode == IN_SANDWICH).for_each(|o| o.f2 = pe);
        }
        if d.kpad {
            // K % 256 != 0: BF16 GEMVs keep lane = chunk % 32, like the zero-padded Huffman layout.
            ops.iter_mut().filter(|o| o.ty == OP_GEMV).for_each(|o| o.i2 = 1);
        }
        (ops, labels)
    }

    /// Gemma 4 (fast.rs mega_ops): sandwich norms (the residual ping-pongs between h and h2,
    /// each block's output in tmp is post-normed into it by the next GEMV), GeGLU, per-layer
    /// inputs, final logit softcap.
    pub(super) fn ops_gemma(&self) -> (Vec<VkOp>, Vec<&'static str>) {
        let d = &self.d;
        let gs = self.gemma.as_ref().unwrap();
        let (hidden, hp, eps) = (d.hidden as i32, d.hp as i32, d.eps);
        let (tok, pos, end) = (self.state.addr, self.state.addr + 4, self.state.addr + 8);
        let nl = self.layers.len();
        let ple = 256usize;
        let mut ops = Vec::new();
        let mut labels = Vec::new();
        let (ex, et) = match &self.embed {
            VMat::Bf { buf, .. } => (buf.addr, tok),
            _ => (self.ebuf.addr, 0),
        };
        ops.push(VkOp {
            ty: OP_GEMV,
            in_mode: IN_EMBED,
            out_mode: OUT_BF16,
            n: (nl * ple) as i32,
            k: hp,
            f0: eps,
            f1: gs.embed_scale,
            w: gs.proj.addr(),
            x: ex,
            y: gs.raw.addr,
            p: [et, self.h.addr, 0, 0, 0, 0, 0, 0],
            ..Default::default()
        });
        ops.push(VkOp {
            ty: OP_PLE,
            i0: nl as i32,
            i1: gs.split as i32,
            f0: eps,
            f1: (d.hidden as f32).powf(-0.5),
            x: gs.raw.addr,
            y: gs.buf.addr,
            p: [gs.tables[0].addr, tok, gs.norm.addr, gs.tables[1].addr, 0, 0, 0, 0],
            ..Default::default()
        });
        labels.extend(["ple.proj (embed)", "ple"]);
        let (mut cur, mut other) = (self.h.addr, self.h2.addr);
        let mut sand = |post: u64| {
            let r = [cur, other, post, 0];
            std::mem::swap(&mut cur, &mut other);
            r
        };
        let tmp = gs.tmp.addr;
        let mut prev: Option<(u64, f32)> = None;
        for (li, l) in self.layers.iter().enumerate() {
            let Mixer::Gemma(at) = &l.mixer else { unreachable!() };
            let pl = &gs.ple[li];
            let (lhd, inter) = (at.hd as i32, gs.inter[li] as i32);
            let (im, x, sv, f1) = match prev {
                None => (IN_RMS, self.h.addr, [0; 4], 0.0),
                Some((post, sc)) => (IN_SANDWICH, tmp, sand(post), sc),
            };
            ops.push(VkOp {
                ty: OP_GEMV,
                in_mode: im,
                out_mode: OUT_BF16,
                n: at.w_in.n() as i32,
                k: hp,
                i0: hidden,
                f0: eps,
                f1,
                w: at.w_in.addr(),
                x,
                y: self.proj.addr,
                p: [0, 0, l.ln1.addr, 0, 0, 0, 0, 0],
                s: sv,
                ..Default::default()
            });
            let (kc, vc) = match at.donor {
                Some(dn) => match &self.layers[dn].mixer {
                    Mixer::Gemma(g) => {
                        let (k, v) = g.kv.as_ref().unwrap();
                        (k.addr, v.addr)
                    }
                    _ => unreachable!(),
                },
                None => {
                    let (k, v) = at.kv.as_ref().unwrap();
                    (k.addr, v.addr)
                }
            };
            ops.push(VkOp {
                ty: OP_ATTN_G,
                n: d.ctx as i32,
                k: at.window as i32,
                i0: d.nh as i32,
                i1: d.nkv as i32,
                i2: lhd,
                i3: 1 | 2 | if at.donor.is_some() { 4 } else { 0 },
                f0: eps,
                f1: 1.0,
                x: self.proj.addr,
                y: self.act.addr,
                p: [at.q_norm.addr, at.k_norm.as_ref().map_or(0, |b| b.addr), self._ropes[at.rope].addr, pos, kc, vc, 0, 0],
                ..Default::default()
            });
            ops.push(VkOp {
                ty: OP_GEMV,
                in_mode: IN_PLAIN,
                out_mode: OUT_BF16,
                n: hidden,
                k: d.nh as i32 * lhd,
                w: at.w_out.addr(),
                x: self.act.addr,
                y: tmp,
                ..Default::default()
            });
            ops.push(VkOp {
                ty: OP_GEMV,
                in_mode: IN_SANDWICH,
                out_mode: OUT_BF16,
                n: 2 * inter,
                k: hp,
                i0: hidden,
                f0: eps,
                w: l.w_gate_up.addr(),
                x: tmp,
                y: self.proj.addr,
                p: [0, 0, l.ln2.addr, 0, 0, 0, 0, 0],
                s: sand(gs.post[li].0.addr),
                ..Default::default()
            });
            ops.push(VkOp {
                ty: OP_GEMV,
                in_mode: IN_GEGLU,
                out_mode: OUT_BF16,
                n: hidden,
                k: inter,
                w: l.w_down.addr(),
                x: self.proj.addr,
                y: tmp,
                ..Default::default()
            });
            // Per-layer input: gate GEMV on the new residual (no norm weight) into the lower half
            // of this layer's [gate | input] pair, then its GeGLU projection.
            let pb = gs.buf.addr + (li * 2 * ple * 2) as u64;
            ops.push(VkOp {
                ty: OP_GEMV,
                in_mode: IN_SANDWICH,
                out_mode: OUT_BF16,
                n: ple as i32,
                k: hp,
                i0: hidden,
                f0: eps,
                w: pl.gate.addr(),
                x: tmp,
                y: pb,
                s: sand(gs.post[li].1.addr),
                ..Default::default()
            });
            ops.push(VkOp {
                ty: OP_GEMV,
                in_mode: IN_GEGLU,
                out_mode: OUT_BF16,
                n: hidden,
                k: ple as i32,
                w: pl.proj.addr(),
                x: pb,
                y: tmp,
                ..Default::default()
            });
            labels.extend(["attn.in_proj", "attn", "attn.o_proj", "mlp.gate_up", "mlp.down", "ple.gate", "ple.proj"]);
            prev = Some((pl.norm.addr, pl.scalar));
        }
        let (post, sc) = prev.unwrap();
        ops.push(VkOp {
            ty: OP_GEMV,
            in_mode: IN_SANDWICH,
            out_mode: OUT_LOGITS,
            n: d.vocab as i32,
            k: hp,
            i0: hidden,
            i4: gs.softcap as i32,
            f0: eps,
            f1: sc,
            w: self.embed.addr(),
            x: tmp,
            y: self.logits.addr,
            p: [0, 0, self.final_norm.addr, 0, 0, 0, 0, 0],
            s: sand(post),
            ..Default::default()
        });
        labels.push("lm_head");
        ops.push(VkOp { ty: OP_ARGMAX, n: d.vocab as i32, x: self.logits.addr, p: [tok, pos, 0, 0, 0, 0, 0, 0], ..Default::default() });
        labels.push("argmax");
        ops.push(VkOp { ty: OP_FEED, p: [tok, pos, self.ids.addr, end, 0, 0, 0, 0], ..Default::default() });
        labels.push("feed");
        (ops, labels)
    }

}
