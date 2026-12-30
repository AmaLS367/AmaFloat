//! Dory 2.0 network layout, weight store, and flat megakernel op-table builder.
use super::*;

/// A matrix as the op table takes it.
#[derive(Clone, Copy)]
pub(super) struct W {
    pub(super) ptr: u64,
    pub(super) n: i32,
    pub(super) k: i32,
    /// Split-K slices (0 = whole row groups).
    pub(super) sp: i32,
}

pub(super) enum Block {
    Gdp { w_in: W, w_out: W, conv: u64, neg_a: u64, dt: u64, norm: u64 },
    Attn { w_in: W, w_out: W },
    Mlp { up: W, down: W },
}

pub(super) struct Layer {
    pub(super) block: Block,
    pub(super) norm: Vec<f32>,
    pub(super) adapter: Option<(W, W)>,
}

/// Modulation vectors of a visit: norm weight times scale, shift, adapter gate, output gate.
#[derive(Clone, Copy)]
pub(super) struct Mods {
    pub(super) scale: u64,
    pub(super) shift: u64,
    pub(super) adapter: u64,
    pub(super) gate: u64,
}

/// One visit of a layer: its modulation (`shift` = 0: none) and cache (GDP: ring, state; attention: K, V).
pub(super) struct Visit {
    pub(super) layer: usize,
    pub(super) mods: Mods,
    pub(super) cache: [u64; 2],
}

/// Activation buffers of one token, its id and position.
#[derive(Clone, Copy)]
pub(super) struct Bufs {
    pub(super) h: u64,
    pub(super) inp: u64,
    pub(super) st: u64,
    pub(super) li: u64,
    pub(super) u: u64,
    pub(super) xn: u64,
    pub(super) ad: u64,
    pub(super) proj: u64,
    pub(super) act: u64,
    pub(super) tok: u64,
    pub(super) pos: u64,
    /// `--bit-split`: a projection row per GDP visit (`Net::keep_row`), for replaying their
    /// states (0: they use `proj`).
    pub(super) keep: u64,
}

pub(super) struct Net {
    pub(super) c: Config,
    pub(super) ctx: usize,
    pub(super) layers: Vec<Layer>,
    pub(super) visits: Vec<Visit>,
    pub(super) embed: u64,
    pub(super) head: W,
    pub(super) norm: u64,
    pub(super) update: W,
    pub(super) update_bias: u64,
    /// Per pass: entry scale (times the entry norm's weight), shift and input mix (0 for the first), exit.
    pub(super) seams: Vec<[u64; 4]>,
    pub(super) zero_freq: u64,
    pub(super) part: u64,
    pub(super) attn_part: u64,
}

impl Net {
    /// bf16 elements of the buffers h, inp, st, li, u, xn, ad, proj, act.
    pub(super) fn lens(&self) -> [usize; 9] {
        let c = &self.c;
        let h = c.hidden_size;
        let proj = c.conv_dim() + h + (c.linear_num_householder + 1) * c.linear_num_value_heads;
        let attn = (c.num_attention_heads + 2 * c.num_key_value_heads) * c.head_dim;
        [h, h, h, h, h, h, c.loop_adapter_rank, proj.max(attn), c.intermediate_size.max(h)]
    }

    /// GDP visits, and the bytes of one's projection row.
    pub(super) fn keep_row(&self) -> (usize, usize) {
        let n = self.visits.iter().filter(|v| matches!(self.layers[v.layer].block, Block::Gdp { .. })).count();
        (n, (self.lens()[7] * 2).next_multiple_of(256))
    }

    pub(super) fn gemv(&self, w: W, in_mode: i32, out_mode: i32, x: u64, y: u64) -> Op {
        Op {
            ty: OP_GEMV,
            in_mode,
            out_mode,
            n: w.n,
            k: w.k,
            f0: self.c.rms_norm_eps as f32,
            w: w.ptr,
            x,
            y,
            sp: w.sp,
            part: if w.sp > 0 { self.part } else { 0 },
            ..Default::default()
        }
    }

    /// The op table of one token up to the lm_head (excluded), with labels.
    pub(super) fn ops(&self, b: &Bufs) -> Vec<(Op, &'static str)> {
        let c = &self.c;
        let (hi, eps) = (c.hidden_size as i32, c.rms_norm_eps as f32);
        let (first, nr, loops) = (c.n_input_layers, c.n_recurrent_layers, c.n_recurrent_loops);
        let mut ops = vec![(Op { ty: OP_EMBED, k: hi, w: self.embed, y: b.h, p: [b.tok, 0, 0, 0, 0, 0, 0], ..Default::default() }, "embed")];
        let mut kept = 0;
        for (j, v) in self.visits.iter().enumerate() {
            if j >= first && j <= first + loops * nr && (j - first).is_multiple_of(nr) {
                ops.extend(self.seam((j - first) / nr, b));
            }
            let (l, m) = (&self.layers[v.layer], &v.mods);
            // The block's input GEMV: from h through the norm, or from the adapted row.
            let input = |w: W, y: u64| {
                if l.adapter.is_some() {
                    self.gemv(w, IN_PLAIN, OUT_BF16, b.xn, y)
                } else {
                    Op { p: [0, 0, m.scale, 0, 0, 0, 0], ..self.gemv(w, IN_RMS, OUT_BF16, b.h, y) }
                }
            };
            if let Some((down, up)) = l.adapter {
                ops.push((Op { p: [0, 0, m.scale, 0, 0, 0, 0], s: [0, m.shift, b.xn], ..self.gemv(down, IN_RMS, OUT_BF16, b.h, b.ad) }, "adapter down"));
                ops.push((Op { p: [0, 0, m.adapter, 0, 0, 0, 0], ..self.gemv(up, IN_PLAIN, OUT_RES, b.ad, b.xn) }, "adapter up"));
            }
            let out = |w: W, mode: i32, norm: u64| Op { p: [0, 0, norm, 0, 0, 0, m.gate], ..self.gemv(w, mode, OUT_RES, b.act, b.h) };
            match l.block {
                Block::Gdp { w_in, w_out, conv, neg_a, dt, norm } => {
                    let proj = if b.keep != 0 { b.keep + (kept * self.keep_row().1) as u64 } else { b.proj };
                    kept += 1;
                    ops.push((input(w_in, proj), "gdp in"));
                    let gdp = Op { ty: OP_GDP, w: v.cache[1], x: proj, y: b.act, p: [v.cache[0], conv, neg_a, dt, b.pos, 0, 0], ..Default::default() };
                    ops.push((gdp, "gdp"));
                    ops.push((Op { i1: (c.linear_num_key_heads as i32) << 8, ..out(w_out, IN_RMS, norm) }, "gdp out"));
                }
                Block::Attn { w_in, w_out } => {
                    ops.push((input(w_in, b.proj), "attention in"));
                    // No position embedding: zero frequencies make the rotation the identity.
                    let attn = Op {
                        ty: OP_ATTN_STD,
                        n: self.ctx as i32,
                        i0: c.num_attention_heads as i32,
                        i1: c.num_key_value_heads as i32,
                        i2: c.head_dim as i32,
                        f0: eps,
                        f1: 1.0 / (c.head_dim as f32).sqrt(),
                        x: b.proj,
                        y: b.act,
                        p: [0, 0, self.zero_freq, b.pos, v.cache[0], v.cache[1], 0],
                        sp: ATTN_PARTS as i32,
                        part: self.attn_part,
                        ..Default::default()
                    };
                    ops.push((attn, "attention"));
                    ops.push((out(w_out, IN_PLAIN, 0), "attention out"));
                }
                Block::Mlp { up, down } => {
                    ops.push((input(up, b.act), "mlp up"));
                    ops.push((out(down, IN_RELU2, 0), "mlp down"));
                }
            }
        }
        if self.visits.len() == first + loops * nr {
            ops.extend(self.seam(loops, b));
        }
        ops
    }

    /// `parts`: the argmax's values, indices and counter.
    pub(super) fn head_op(&self, b: &Bufs, logits: u64, parts: [u64; 3]) -> Op {
        Op { p: [b.tok, b.pos, self.norm, parts[0], parts[1], parts[2], 0], ..self.gemv(self.head, IN_RMS, OUT_LOGITS, b.h, logits) }
    }

    /// The seam before pass `k` (= the number of passes: after the last).
    pub(super) fn seam(&self, k: usize, b: &Bufs) -> Vec<(Op, &'static str)> {
        let mut ops = Vec::new();
        let mut op = Op {
            ty: OP_SEAM,
            i0: if k == 0 { 0 } else { 1 },
            k: self.c.hidden_size as i32,
            f0: self.c.rms_norm_eps as f32,
            x: b.h,
            y: b.h,
            p: [b.inp, b.st, b.li, b.u, 0, 0, 0],
            ..Default::default()
        };
        if k > 0 {
            ops.push((Op { p: [0, 0, 0, 0, 0, 0, self.update_bias], ..self.gemv(self.update, IN_PLAIN, OUT_BF16, b.li, b.u) }, "state update"));
            op.p[4] = self.seams[k - 1][3];
        }
        if let Some(s) = self.seams.get(k) {
            (op.p[5], op.p[6], op.s[0]) = (s[0], s[1], s[2]);
        } else {
            op.i0 = 2;
        }
        ops.push((op, "seam"));
        ops
    }
}

pub(super) fn bytes_of(ops: &[Op]) -> &[u8] {
    // SAFETY: Op is repr(C) plain data without uninitialized padding (its pads are fields).
    unsafe { std::slice::from_raw_parts(ops.as_ptr().cast(), std::mem::size_of_val(ops)) }
}

/// What the loader keeps alive and counts.
pub(super) struct Store {
    pub(super) s: Arc<CudaStream>,
    pub(super) lay: MatLayout,
    pub(super) mats: Vec<Mat>,
    pub(super) vecs: Vec<CudaSlice<f32>>,
}

impl Store {
    pub(super) fn vec(&mut self, v: &[f32]) -> Result<u64> {
        let d = self.s.clone_htod(v)?;
        let p = d.device_ptr(&self.s).0;
        self.vecs.push(d);
        Ok(p)
    }

    pub(super) fn mat(&mut self, v: Vec<u16>, k: usize, embed: bool) -> Result<W> {
        ensure!(v.len().is_multiple_of(k * HZ_ROWS) && k.is_multiple_of(256), "matrix shape: {} values, K = {k}", v.len());
        let (m, n) = self.lay.upload(&self.s, v, k, embed)?;
        let ptr = m.ptr(&self.s);
        self.mats.push(m);
        let sp = if embed { 0 } else { split_slices(n, k, self.lay.nw, self.lay.split) };
        Ok(W { ptr, n: n as i32, k: k as i32, sp: sp as i32 })
    }
}

