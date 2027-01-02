//! Flat megakernel op-table builder for Qwen4 MoE layers.
use super::*;

impl Net {
    /// The op table of one token on buffers `b`, up to and including the final mixer (no
    /// lm_head), its labels, and where the final mixer starts.
    pub(super) fn ops(&self, b: &Bufs) -> (Vec<Op>, Vec<&'static str>, usize) {
        self.ops_ask(b, self.ask, self.guess)
    }

    /// `ops` with experts from the SSD asked for through the mailbox `ask`, or (0, None) not:
    /// batched prompts, whose experts the host brings without being asked.
    pub(super) fn ops_ask(&self, b: &Bufs, ask: u64, guess: Option<[u64; 4]>) -> (Vec<Op>, Vec<&'static str>, usize) {
        let d = &self.d;
        let nsh = d.ns * d.h;
        let (hi, nsi, inv_n, eps) = (d.h as i32, d.ns as i32, 1.0 / d.ns as f32, d.eps);
        let (ne, si, topk) = (d.ne, d.si, d.topk);
        let part = self.part;
        let mut ops: Vec<Op> = Vec::new();
        // Norm weight of the first consumer of the streams of layer i (its PLE or attention HC).
        let first_norm = |l: &Layer| l.ple.as_ref().map_or(l.attn_hc.norm, |p| p.norm_query);
        // Hyper-connection block input: down + inject GEMV, then up.
        let hc_ops = |ops: &mut Vec<Op>, b: &Bufs, hc: &Hc| {
            ops.push(Op {
                ty: OP_GEMV,
                in_mode: IN_PLAIN,
                out_mode: OUT_BF16,
                n: hc.n_down,
                k: nsh as i32,
                w: hc.down,
                x: b.xn,
                y: b.hcd,
                sp: hc.sp,
                part: if hc.sp > 0 { part } else { 0 },
                ..Default::default()
            });
            ops.push(Op {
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
        let hcmix = |b: &Bufs, n: i32, w: u64, y: u64, store: u64| Op {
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
            s: [b.xn, store, 0],
            ..Default::default()
        };
        let inj = b.hcd + 2 * d.lr as u64;
        if self.embed != 0 || self.embed_host {
            ops.push(Op {
                ty: OP_HCNORM,
                i0: hi,
                i1: nsi,
                i2: 0,
                f0: eps,
                f1: inv_n,
                i3: self.embed_host as i32,
                x: if self.embed_host { b.erow } else { self.embed },
                y: b.xn,
                p: [b.tok, b.hs, first_norm(&self.layers[0]), 0, 0, 0, 0],
                ..Default::default()
            });
        }
        let qsa = |ty: i32, x: u64, y: u64, p: [u64; 7], s: [u64; 3], f1: f32| Op {
            ty,
            i0: d.nh as i32,
            i1: d.nkv as i32,
            i2: d.hd as i32,
            i3: d.ni as i32,
            i4: d.di as i32,
            n: d.maxt as i32,
            k: d.ratio as i32,
            sp_pad: d.budget_g as i32,
            sp: d.rd as i32,
            f0: eps,
            f1,
            x,
            y,
            p,
            s,
            ..Default::default()
        };
        // The mixer of layer l from its mixed streams to b.yb; `peek`: its DeltaNet state stays.
        let mixer_ops = |ops: &mut Vec<Op>, labels: &mut Vec<&'static str>, b: &Bufs, l: &Layer, peek: bool| match &l.mixer {
            Mixer::Delta(dl) => {
                ops.push(hcmix(b, dl.n_in, dl.w_in, b.proj, 0));
                ops.push(Op {
                    ty: OP_DELTA,
                    i0: d.nv as i32,
                    i1: d.nk as i32,
                    i2: peek as i32,
                    x: b.proj,
                    y: b.act,
                    w: dl.state,
                    p: [dl.ring, dl.conv_w, dl.neg_a, dl.dt_bias, b.pos, 0, 0],
                    ..Default::default()
                });
                let z = b.proj + 2 * (2 * d.nk * d.dk + d.nv * d.dv) as u64;
                ops.push(Op {
                    ty: OP_GEMV,
                    in_mode: IN_GATED,
                    out_mode: OUT_BF16,
                    n: hi,
                    k: (d.nv * d.dv) as i32,
                    f0: eps,
                    w: dl.w_out,
                    x: b.act,
                    y: b.yb,
                    p: [z, dl.norm_w, 0, 0, 0, 0, 0],
                    ..Default::default()
                });
                labels.extend(["delta.in_proj", "delta", "delta.out_proj"]);
            }
            Mixer::Attn(at) => {
                ops.push(hcmix(b, at.n_in, at.w_in, b.proj, 0));
                ops.push(qsa(
                    OP_QSA,
                    b.proj,
                    0,
                    [at.k_norm, self.inv_freq, b.pos, at.kc, at.vc, at.icomp, at.itail],
                    [at.iq_norm, at.ik_norm, self.iscore],
                    0.0,
                ));
                ops.push(qsa(OP_QSA_SEL, b.proj, 0, [0, 0, b.pos, 0, 0, self.isel, 0], [0, 0, self.iscore], 0.0));
                let mut attn =
                    qsa(OP_QSA_ATTN, b.proj, b.act, [at.q_norm, self.inv_freq, b.pos, at.kc, at.vc, self.isel, 0], [0; 3], 1.0 / (d.hd as f32).sqrt());
                // (Batched prompts, `ask` 0, have a way of their own: pass.rs.)
                let near = ask != 0 && self.near[0] != 0;
                if near {
                    let [k, v] = self.near;
                    ops.push(qsa(OP_QSA_GET, b.proj, 0, [0, 0, b.pos, at.kc, at.vc, self.isel, 0], [k, v, 0], 0.0));
                    attn = Op { n: ((d.budget_g + 1) * d.ratio) as i32, s: [1, 0, 0], ..attn };
                    (attn.p[3], attn.p[4]) = (k, v);
                }
                ops.push(attn);
                ops.push(Op {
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
                labels.extend(["attn.in_proj", "qsa.index", "qsa.select"]);
                if near {
                    labels.push("qsa.fetch");
                }
                labels.extend(["qsa.attn", "attn.o_proj"]);
            }
        };
        let ple_ops = |ops: &mut Vec<Op>, labels: &mut Vec<&'static str>, b: &Bufs, l: &Layer, pi: usize| {
            if let Some(pl) = &l.ple {
                let emb = b.emb[pi];
                ops.push(Op {
                    ty: OP_GEMV,
                    in_mode: IN_PLAIN,
                    out_mode: OUT_BF16,
                    n: (pl.n_kv as usize).next_multiple_of(HZ_ROWS) as i32,
                    k: pl.k_emb,
                    w: pl.kv,
                    x: emb,
                    y: b.proj,
                    ..Default::default()
                });
                ops.push(Op {
                    ty: OP_PLE4,
                    i0: hi,
                    i1: nsi,
                    f0: eps,
                    x: b.proj,
                    y: b.xn,
                    p: [b.xn, b.hs, pl.norm_key, pl.norm_conv, pl.conv_w, pl.ring, b.pos],
                    s: [l.attn_hc.norm, 0, 0],
                    ..Default::default()
                });
                labels.extend(["ple.proj", "ple.mix"]);
            }
        };
        let mixer_inject = |b: &Bufs, l: &Layer| Op {
            ty: OP_HCNORM,
            i0: hi,
            i1: nsi,
            i2: 1,
            f0: eps,
            f1: inv_n,
            x: b.yb,
            y: b.xn,
            p: [0, b.hs, l.mlp_hc.norm, 0, 0, b.hcd + 2 * d.lr as u64, 0],
            ..Default::default()
        };
        let mut labels: Vec<&'static str> = if self.embed != 0 || self.embed_host { vec!["embed"] } else { vec![] };
        let mut pi = 0;
        let reuse_route = ask != 0 && env_or("AMAF_Q4_SSD_REUSE_ROUTE", 1u32) != 0;
        for (i, l) in self.layers.iter().enumerate() {
            if l.ple.is_some() {
                ple_ops(&mut ops, &mut labels, b, l, pi);
                pi += 1;
            }
            hc_ops(&mut ops, b, &l.attn_hc);
            labels.extend(["hc.down", "hc.up"]);
            let mix_at = ops.len();
            mixer_ops(&mut ops, &mut labels, b, l, false);
            if let Some(j) = self.cap_ids.iter().position(|&c| c == i) {
                // The mixer's input GEMV stages the hyper-connection mix and stores it.
                ops[mix_at].s[1] = b.cap + (j * d.h * 2) as u64;
            }
            ops.push(mixer_inject(b, l));
            hc_ops(&mut ops, b, &l.mlp_hc);
            labels.extend(["hc.inject", "hc.down", "hc.up"]);
            let m = &l.moe;
            ops.push(hcmix(b, m.n1, m.w1, b.proj, b.mixed));
            // The next layer's router on the streams as they are now, without this MoE and the
            // next mixer (as moepath does): most of its experts, early enough to read them.
            let guessed = guess.zip(self.layers.get(i + 1)).map(|([xn, hcd, hcu, proj], n)| {
                let g = Bufs { xn, hcd, hcu, proj, ..b.clone() };
                ops.push(Op { ty: OP_HCNORM, i0: hi, i1: nsi, i2: 3, f0: eps, y: g.xn, p: [0, b.hs, n.mlp_hc.norm, 0, 0, 0, 0], ..Default::default() });
                hc_ops(&mut ops, &g, &n.mlp_hc);
                ops.push(hcmix(&g, n.moe.n_router, n.moe.router, g.proj, 0));
                g.proj
            });
            let peek = self.peek.filter(|_| guessed.is_some());
            if ask != 0 {
                ops.push(Op {
                    ty: OP_ASK,
                    i0: ne as i32,
                    i1: topk as i32,
                    i2: guess_width(topk) as i32,
                    i3: d.norm_topk as i32,
                    k: hi,
                    w: m.gate_up,
                    x: if self.cpu { b.mixed } else { 0 },
                    p: [b.proj, ask, m.down, guessed.unwrap_or(0), if reuse_route { b.route } else { 0 }, 0, 0],
                    s: [peek.map_or(0, |p| p[1]), 0, 0],
                    ..Default::default()
                });
            }
            ops.push(Op {
                ty: OP_MOE_UP,
                n: 2 * d.im as i32,
                k: hi,
                i0: ne as i32,
                i1: topk as i32,
                i2: reuse_route as i32,
                i3: d.norm_topk as i32,
                i4: m.u_up,
                w: m.gate_up,
                x: b.mixed,
                y: b.gu,
                p: [b.proj, b.route, if self.counts != 0 { self.counts + (i * ne * 4) as u64 } else { 0 }, if self.cpu { ask } else { 0 }, 0, 0, 0],
                ..Default::default()
            });
            ops.push(Op {
                ty: OP_MOE_DOWN,
                n: hi,
                k: d.im as i32,
                i1: topk as i32,
                i2: peek.is_some() as i32,
                i4: m.u_down,
                w: m.down,
                x: b.gu,
                y: b.ybuf,
                p: [b.proj + 2 * ne as u64, b.route, if self.cpu { ask } else { 0 }, 0, 0, 0, 0],
                s: [m.sh_down, 0, 0],
                ..Default::default()
            });
            let next = self.layers.get(i + 1).map_or(self.mix.norm, first_norm);
            let inject = Op {
                ty: OP_HCNORM,
                i0: hi,
                i1: nsi,
                i2: 2,
                i3: topk as i32,
                f0: eps,
                f1: inv_n,
                x: b.ybuf,
                y: b.xn,
                p: [0, b.hs, next, b.route, b.proj + 2 * (ne + 2 * si) as u64, inj, 0],
                ..Default::default()
            };
            let mut peek_labels: Vec<&'static str> = Vec::new();
            if let (Some([hs, late]), Some([xn, hcd, hcu, proj]), Some(n)) = (peek, guess, self.layers.get(i + 1)) {
                let host = |ty: i32| Op {
                    ty,
                    n: hi,
                    i0: ne as i32,
                    i1: topk as i32,
                    i2: topk as i32,
                    w: m.gate_up,
                    y: b.ybuf,
                    p: [late, b.route, ask, 0, 0, 0, 0],
                    ..Default::default()
                };
                // The next layer up to its router: on the guess's buffers and on those whose
                // values nobody needs any more.
                let g = Bufs { hs, xn, hcd, hcu, proj, ..b.clone() };
                let at = ops.len();
                ops.push(host(OP_PEEK));
                ops.push(Op { y: g.xn, p: [0, b.hs, next, b.route, inject.p[4], inj, g.hs], ..inject });
                if n.ple.is_some() {
                    ple_ops(&mut ops, &mut Vec::new(), &g, n, pi);
                }
                hc_ops(&mut ops, &g, &n.attn_hc);
                mixer_ops(&mut ops, &mut Vec::new(), &g, n, true);
                ops.push(mixer_inject(&g, n));
                hc_ops(&mut ops, &g, &n.mlp_hc);
                ops.push(hcmix(&g, n.moe.n_router, n.moe.router, g.proj, 0));
                let mut tell = host(OP_TELL);
                tell.p[0] = g.proj;
                ops.push(tell);
                ops[at].i4 = (ops.len() - at - 1) as i32;
                ops.push(host(OP_COLLECT));
                peek_labels = vec!["moe.peek"; ops.len() - at - 1];
                peek_labels.push("moe.collect");
            }
            ops.push(inject);
            labels.push("moe.router");
            if guessed.is_some() {
                labels.extend(["guess.norm", "guess.down", "guess.up", "guess.router"]);
            }
            if ask != 0 {
                labels.push("moe.ssd");
            }
            labels.extend(["moe.up", "moe.down"]);
            labels.extend(peek_labels);
            labels.push("moe.inject");
        }
        let body = ops.len();
        let mix = &self.mix;
        if mix.down == 0 {
            return (ops, labels, body);
        }
        ops.push(Op {
            ty: OP_GEMV,
            in_mode: IN_PLAIN,
            out_mode: OUT_BF16,
            n: mix.n_down,
            k: nsh as i32,
            w: mix.down,
            x: b.xn,
            y: b.hcd,
            sp: mix.sp,
            part: if mix.sp > 0 { part } else { 0 },
            ..Default::default()
        });
        ops.push(Op {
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
        (ops, labels, body)
    }
}
