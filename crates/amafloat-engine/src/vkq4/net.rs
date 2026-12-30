//! Flat Vulkan compute-dispatch op-table builder for Qwen4 MoE layers.
use super::*;

/// The weights and shared state the op table points at.
pub(super) struct Net {
    pub(super) d: Dims,
    pub(super) layers: Vec<Layer>,
    pub(super) mix: Hc,
    pub(super) embed: u64,
    pub(super) lm_head: u64,
    pub(super) iscore: u64,
    pub(super) isel: u64,
    /// Routing counters u32 [layers][E] (expert cache; 0: none).
    pub(super) counts: u64,
    /// (layer, address): where that layer's mixer input is also stored, for a draft model.
    pub(super) cap: Vec<(usize, u64)>,
}

impl Net {
    /// The op table of a token up to the final mixer (fast_q4.rs Net::ops). `tok`: address of
    /// the token id for the embedding row (0: row 0 of `embed`, the decoded Huffman row).
    pub(super) fn ops(&self, b: &Bufs, tok: u64, embed: u64, pos: u64, emb: &[u64], rope: u64) -> (Vec<VkOp>, Vec<&'static str>) {
        let d = &self.d;
        let nsh = d.ns * d.h;
        let (hi, nsi, inv_n, eps) = (d.h as i32, d.ns as i32, 1.0 / d.ns as f32, d.eps);
        let (ne, si, topk) = (d.ne, d.si, d.topk);
        let mut ops: Vec<VkOp> = Vec::new();
        let first_norm = |l: &Layer| l.ple.as_ref().map_or(l.attn_hc.norm, |p| p.norm_query);
        let hc_ops = |ops: &mut Vec<VkOp>, hc: &Hc| {
            ops.push(VkOp {
                ty: OP_GEMV,
                in_mode: IN_PLAIN,
                out_mode: OUT_BF16,
                n: hc.n_down,
                k: nsh as i32,
                w: hc.down,
                x: b.xn,
                y: b.hcd,
                ..Default::default()
            });
            ops.push(VkOp {
                ty: OP_GEMV,
                in_mode: IN_HCUP,
                out_mode: OUT_BF16,
                n: nsh as i32,
                k: d.lr as i32,
                f1: inv_n,
                w: hc.up,
                x: b.hcd,
                y: b.hcu,
                ..Default::default()
            });
        };
        let hcmix = |n: i32, w: u64, y: u64, store: u64| VkOp {
            ty: OP_GEMV,
            in_mode: IN_HCMIX,
            out_mode: OUT_BF16,
            n,
            k: hi,
            i0: nsi,
            f1: inv_n,
            w,
            x: b.hcu,
            y,
            s: [b.xn, store, 0, 0],
            ..Default::default()
        };
        let inj = b.hcd + 2 * d.lr as u64;
        let capture = |i: usize| self.cap.iter().find(|c| c.0 == i).map_or(0, |c| c.1);
        ops.push(VkOp {
            ty: OP_HCNORM,
            i0: hi,
            i1: nsi,
            i2: 0,
            f0: eps,
            f1: inv_n,
            x: embed,
            y: b.xn,
            p: [tok, b.hs, first_norm(&self.layers[0]), 0, 0, 0, 0, 0],
            ..Default::default()
        });
        // QSA: B and the rotary dims in s3.
        let qs3 = d.budget_g as u64 | (d.rd as u64) << 32;
        let qsa = |ty: i32, y: u64, p: [u64; 8], s: [u64; 3], f1: f32| VkOp {
            ty,
            i0: d.nh as i32,
            i1: d.nkv as i32,
            i2: d.hd as i32,
            i3: d.ni as i32,
            i4: d.di as i32,
            n: d.maxt as i32,
            k: d.ratio as i32,
            f0: eps,
            f1,
            x: b.proj,
            y,
            p,
            s: [s[0], s[1], s[2], qs3],
            ..Default::default()
        };
        let mut labels: Vec<&'static str> = vec!["embed"];
        let mut pi = 0;
        for (i, l) in self.layers.iter().enumerate() {
            if let Some(pl) = &l.ple {
                let e = emb[pi];
                pi += 1;
                ops.push(VkOp {
                    ty: OP_GEMV,
                    in_mode: IN_PLAIN,
                    out_mode: OUT_BF16,
                    n: (pl.n_kv as usize).next_multiple_of(HZ_ROWS) as i32,
                    k: pl.k_emb,
                    w: pl.kv,
                    x: e,
                    y: b.proj,
                    ..Default::default()
                });
                ops.push(VkOp {
                    ty: OP_PLE4,
                    i0: hi,
                    i1: nsi,
                    f0: eps,
                    x: b.proj,
                    y: b.xn,
                    p: [b.xn, b.hs, pl.norm_key, pl.norm_conv, pl.conv_w, pl.ring, pos, 0],
                    s: [l.attn_hc.norm, 0, 0, 0],
                    ..Default::default()
                });
                labels.extend(["ple.proj", "ple.mix"]);
            }
            hc_ops(&mut ops, &l.attn_hc);
            labels.extend(["hc.down", "hc.up"]);
            match &l.mixer {
                Mixer::Delta(dl) => {
                    ops.push(hcmix(dl.n_in, dl.w_in, b.proj, capture(i)));
                    ops.push(VkOp {
                        ty: OP_DELTA,
                        i0: d.nv as i32,
                        i1: d.nk as i32,
                        x: b.proj,
                        y: b.act,
                        w: dl.state,
                        p: [dl.ring, dl.conv_w, dl.neg_a, dl.dt_bias, pos, 0, 0, 0],
                        ..Default::default()
                    });
                    let zp = b.proj + 2 * (2 * d.nk * d.dk + d.nv * d.dv) as u64;
                    ops.push(VkOp {
                        ty: OP_GEMV,
                        in_mode: IN_GATED,
                        out_mode: OUT_BF16,
                        n: hi,
                        k: (d.nv * d.dv) as i32,
                        i3: 1,
                        f0: eps,
                        w: dl.w_out,
                        x: b.act,
                        y: b.yb,
                        p: [zp, dl.norm_w, 0, 0, 0, 0, 0, 0],
                        ..Default::default()
                    });
                    labels.extend(["delta.in_proj", "delta", "delta.out_proj"]);
                }
                Mixer::Attn(at) => {
                    ops.push(hcmix(at.n_in, at.w_in, b.proj, capture(i)));
                    ops.push(qsa(OP_QSA, 0, [at.k_norm, rope, pos, at.kc, at.vc, at.icomp, at.itail, 0], [at.iq_norm, at.ik_norm, self.iscore], 0.0));
                    ops.push(qsa(OP_QSA_SEL, 0, [0, 0, pos, 0, 0, self.isel, 0, 0], [0, 0, self.iscore], 0.0));
                    ops.push(qsa(OP_QSA_ATTN, b.act, [at.q_norm, rope, pos, at.kc, at.vc, self.isel, 0, 0], [0; 3], 1.0 / (d.hd as f32).sqrt()));
                    ops.push(VkOp {
                        ty: OP_GEMV,
                        in_mode: IN_PLAIN,
                        out_mode: OUT_BF16,
                        n: hi,
                        k: (d.nh * d.hd) as i32,
                        w: at.w_o,
                        x: b.act,
                        y: b.yb,
                        ..Default::default()
                    });
                    labels.extend(["attn.in_proj", "qsa.index", "qsa.select", "qsa.attn", "attn.o_proj"]);
                }
            }
            ops.push(VkOp {
                ty: OP_HCNORM,
                i0: hi,
                i1: nsi,
                i2: 1,
                f0: eps,
                f1: inv_n,
                x: b.yb,
                y: b.xn,
                p: [0, b.hs, l.mlp_hc.norm, 0, 0, inj, 0, 0],
                ..Default::default()
            });
            hc_ops(&mut ops, &l.mlp_hc);
            labels.extend(["hc.inject", "hc.down", "hc.up"]);
            let m = &l.moe;
            ops.push(hcmix(m.n1, m.w1, b.proj, b.mixed));
            ops.push(VkOp {
                ty: OP_MOE_UP,
                n: 2 * d.im as i32,
                k: hi,
                i0: ne as i32,
                i1: topk as i32,
                i3: d.norm_topk as i32,
                i4: m.u_up,
                w: m.gate_up,
                x: b.mixed,
                y: b.gu,
                p: [b.proj, b.route, if self.counts != 0 { self.counts + (i * ne * 4) as u64 } else { 0 }, 0, 0, 0, 0, 0],
                ..Default::default()
            });
            ops.push(VkOp {
                ty: OP_MOE_DOWN,
                n: hi,
                k: d.im as i32,
                i1: topk as i32,
                i4: m.u_down,
                w: m.down,
                x: b.gu,
                y: b.ybuf,
                p: [b.proj + 2 * ne as u64, b.route, 0, 0, 0, 0, 0, 0],
                s: [m.sh_down, 0, 0, 0],
                ..Default::default()
            });
            let next = self.layers.get(i + 1).map_or(self.mix.norm, first_norm);
            ops.push(VkOp {
                ty: OP_HCNORM,
                i0: hi,
                i1: nsi,
                i2: 2,
                i3: topk as i32,
                f0: eps,
                f1: inv_n,
                x: b.ybuf,
                y: b.xn,
                p: [0, b.hs, next, b.route, b.proj + 2 * (ne + 2 * si) as u64, inj, 0, 0],
                ..Default::default()
            });
            labels.extend(["moe.router", "moe.up", "moe.down", "moe.inject"]);
        }
        let mix = &self.mix;
        ops.push(VkOp {
            ty: OP_GEMV,
            in_mode: IN_PLAIN,
            out_mode: OUT_BF16,
            n: mix.n_down,
            k: nsh as i32,
            w: mix.down,
            x: b.xn,
            y: b.hcd,
            ..Default::default()
        });
        ops.push(VkOp {
            ty: OP_GEMV,
            in_mode: IN_HCUP,
            out_mode: OUT_BF16,
            n: nsh as i32,
            k: d.lr as i32,
            f1: inv_n,
            w: mix.up,
            x: b.hcd,
            y: b.hcu,
            ..Default::default()
        });
        labels.extend(["mixer.down", "mixer.up"]);
        (ops, labels)
    }
}

