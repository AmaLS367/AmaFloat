//! Per-op eager CUDA decode path (without the persistent megakernel).
use super::*;

impl FastModel {
    /// Enqueue one token step on the stream (captured into the graph). With
    /// `profile`, an event is recorded after each kernel: (name, weight bytes, event).
    pub(super) fn enqueue(&mut self, profile: bool) -> Result<Vec<(&'static str, u64, CudaEvent)>> {
        ensure!(!self.d.llama, "Llama-like models run only in the megakernel");
        ensure!(self.d.rope_scale == 1.0 && self.layers.iter().all(|l| l.mhc.is_none()), "SenseNova-Loop runs only in the megakernel (BF16 weights)");
        let c = self.d.clone();
        let s = &self.stream.clone();
        let mut marks = Vec::new();
        let mut mark = |name: &'static str, bytes: u64| -> Result<()> {
            if profile {
                marks.push((name, bytes, s.record_event(Some(CUevent_flags::CU_EVENT_DEFAULT))?));
            }
            Ok(())
        };
        let gb = |n: i32, k: i32| n as u64 * k as u64 * 2;
        let hidden = c.hidden as i32;
        let eps = c.eps;
        let inter = c.inter as i32;
        let (nh, nkv, hd) = (c.nh as i32, c.nkv as i32, c.hd as i32);
        let rd = c.rd as i32;
        let maxt = MAX_CONTEXT as i32;
        let scale = 1.0f32 / (c.hd as f32).sqrt();
        let nvh = c.nvh as i32;
        let smem = |k: i32| (k as u32) * 4;

        unsafe {
            let launch_mat8 = |mat: &Mat, x: &CudaSlice<u16>, y_ptr: u64, n: i32, kk: i32, mode: i32| -> Result<()> {
                let g_dim = self.sms * 2;
                let cfg = LaunchConfig { grid_dim: (g_dim, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: smem(kk) };
                match mat.inner() {
                    Mat::U8(u) => {
                        s.launch_builder(&self.k.pgemv8)
                            .arg(&u.data)
                            .arg(&u.val_lut)
                            .arg(&u.scale)
                            .arg(x)
                            .arg(&y_ptr)
                            .arg(&n)
                            .arg(&kk)
                            .arg(&u.slices)
                            .arg(&mode)
                            .launch(cfg)?;
                    }
                    Mat::Hz8(h8) => {
                        let func = match h8.lb {
                            12 => &self.k.hgemv8_lb12,
                            10 => &self.k.hgemv8_lb10,
                            _ => &self.k.hgemv8_lb8,
                        };
                        s.launch_builder(func)
                            .arg(&h8.stream)
                            .arg(&h8.off)
                            .arg(&h8.lut)
                            .arg(&h8.val_lut)
                            .arg(&h8.scale)
                            .arg(x)
                            .arg(&y_ptr)
                            .arg(&n)
                            .arg(&kk)
                            .arg(&h8.slices)
                            .arg(&mode)
                            .launch(cfg)?;
                    }
                    _ => unreachable!(),
                }
                Ok(())
            };

            match self.embed.as_ref().unwrap().inner() {
                Mat::Shared(..) => unreachable!("inner"),
                Mat::Bf(w) => {
                    s.launch_builder(&self.k.embed).arg(w).arg(&self.tok).arg(&mut self.h).arg(&hidden).launch(LaunchConfig {
                        grid_dim: (4, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
                }
                Mat::U8(u) => {
                    s.launch_builder(&self.k.embed_u8)
                        .arg(&u.data)
                        .arg(&u.val_lut)
                        .arg(&u.scale)
                        .arg(&self.tok)
                        .arg(&mut self.h)
                        .arg(&hidden)
                        .launch(LaunchConfig { grid_dim: (1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })?;
                }
                Mat::Hz8(h8) => {
                    let vocab = c.vocab as i32;
                    let lb_i = h8.lb as i32;
                    let every_i = HZ_EVERY as i32;
                    let goff = h8.goff.as_ref().context("missing goff for embed_hz8")?;
                    s.launch_builder(&self.k.embed_hz8)
                        .arg(&h8.stream)
                        .arg(&h8.off)
                        .arg(&h8.lut)
                        .arg(&h8.val_lut)
                        .arg(&h8.scale)
                        .arg(goff)
                        .arg(&self.tok)
                        .arg(&mut self.h)
                        .arg(&vocab)
                        .arg(&hidden)
                        .arg(&h8.slices)
                        .arg(&lb_i)
                        .arg(&every_i)
                        .launch(LaunchConfig { grid_dim: (1, 1, 1), block_dim: (32, 1, 1), shared_mem_bytes: 0 })?;
                }
                Mat::Hz(_) => anyhow::bail!("compressed BF16 weights run only in the megakernel"),
                Mat::Host(_) | Mat::Cpu(_) => anyhow::bail!("offloaded layers run only in the megakernel"),
                Mat::Split(_) => anyhow::bail!("bit-split weights run only in the megakernel"),
            }
            mark("embed", 0)?;

            for l in &mut self.layers {
                match &mut l.mixer {
                    Mixer::Delta(d) => {
                        ensure!(self.d.nkh == self.d.nvh, "grouped delta heads run only in the megakernel");
                        if d.w_in.is_u8() {
                            s.launch_builder(&self.k.rms_norm_bf16)
                                .arg(&self.h)
                                .arg(&l.ln1)
                                .arg(&eps)
                                .arg(&mut self.tmp)
                                .arg(&hidden)
                                .launch(LaunchConfig { grid_dim: (1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })?;
                            let yp = self.proj.device_ptr(s).0;
                            launch_mat8(&d.w_in, &self.tmp, yp, d.n_in, hidden, 0)?;
                        } else {
                            let cfg = LaunchConfig { shared_mem_bytes: smem(hidden), ..grid(d.n_in, self.sms) };
                            s.launch_builder(&self.k.gemv_norm)
                                .arg(d.w_in.bf()?)
                                .arg(&self.h)
                                .arg(&l.ln1)
                                .arg(&eps)
                                .arg(&mut self.proj)
                                .arg(&d.n_in)
                                .arg(&hidden)
                                .launch(cfg)?;
                        }
                        mark("delta.in_proj", gb(d.n_in, hidden))?;
                        s.launch_builder(&self.k.delta_mix)
                            .arg(&self.proj)
                            .arg(&mut d.conv_state)
                            .arg(&d.conv_w)
                            .arg(&d.neg_a)
                            .arg(&d.dt_bias)
                            .arg(&d.norm_w)
                            .arg(&mut d.state)
                            .arg(&mut self.act)
                            .arg(&nvh)
                            .arg(&eps)
                            .launch(LaunchConfig { grid_dim: (nvh as u32, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 })?;
                        mark("delta.mix", 0)?;
                        let k_out = nvh * 128;
                        if d.w_out.is_u8() {
                            let yp = self.h.device_ptr(s).0;
                            launch_mat8(&d.w_out, &self.act, yp, hidden, k_out, 1)?;
                        } else {
                            let cfg = LaunchConfig { shared_mem_bytes: smem(k_out), ..grid(hidden, self.sms) };
                            s.launch_builder(&self.k.gemv_res).arg(d.w_out.bf()?).arg(&self.act).arg(&mut self.h).arg(&hidden).arg(&k_out).launch(cfg)?;
                        }
                        mark("delta.out_proj", gb(hidden, k_out))?;
                    }
                    Mixer::Std(_) | Mixer::Conv(_) => unreachable!(),
                    Mixer::Attn(a) => {
                        if a.w_in.is_u8() {
                            s.launch_builder(&self.k.rms_norm_bf16)
                                .arg(&self.h)
                                .arg(&l.ln1)
                                .arg(&eps)
                                .arg(&mut self.tmp)
                                .arg(&hidden)
                                .launch(LaunchConfig { grid_dim: (1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })?;
                            let yp = self.proj.device_ptr(s).0;
                            launch_mat8(&a.w_in, &self.tmp, yp, a.n_in, hidden, 0)?;
                        } else {
                            let cfg = LaunchConfig { shared_mem_bytes: smem(hidden), ..grid(a.n_in, self.sms) };
                            s.launch_builder(&self.k.gemv_norm)
                                .arg(a.w_in.bf()?)
                                .arg(&self.h)
                                .arg(&l.ln1)
                                .arg(&eps)
                                .arg(&mut self.proj)
                                .arg(&a.n_in)
                                .arg(&hidden)
                                .launch(cfg)?;
                        }
                        mark("attn.in_proj", gb(a.n_in, hidden))?;
                        s.launch_builder(&self.k.attn_qk)
                            .arg(&self.proj)
                            .arg(&a.q_w1)
                            .arg(&a.k_w1)
                            .arg(&self.inv_freq)
                            .arg(&self.pos)
                            .arg(&mut self.qbuf)
                            .arg(&mut a.kc)
                            .arg(&mut a.vc)
                            .arg(&nh)
                            .arg(&nkv)
                            .arg(&rd)
                            .arg(&maxt)
                            .arg(&eps)
                            .launch(LaunchConfig { grid_dim: ((nh + nkv) as u32, 1, 1), block_dim: (hd as u32, 1, 1), shared_mem_bytes: 0 })?;
                        mark("attn.qk_rope", 0)?;
                        s.launch_builder(&self.k.attn_decode)
                            .arg(&self.qbuf)
                            .arg(&self.proj)
                            .arg(&a.kc)
                            .arg(&a.vc)
                            .arg(&self.pos)
                            .arg(&mut self.act)
                            .arg(&nh)
                            .arg(&nkv)
                            .arg(&maxt)
                            .arg(&scale)
                            .launch(LaunchConfig { grid_dim: (nh as u32, 1, 1), block_dim: (hd as u32, 1, 1), shared_mem_bytes: 0 })?;
                        mark("attn.decode", 0)?;
                        let k_out = nh * hd;
                        if a.w_out.is_u8() {
                            let yp = self.h.device_ptr(s).0;
                            launch_mat8(&a.w_out, &self.act, yp, hidden, k_out, 1)?;
                        } else {
                            let cfg = LaunchConfig { shared_mem_bytes: smem(k_out), ..grid(hidden, self.sms) };
                            s.launch_builder(&self.k.gemv_res).arg(a.w_out.bf()?).arg(&self.act).arg(&mut self.h).arg(&hidden).arg(&k_out).launch(cfg)?;
                        }
                        mark("attn.o_proj", gb(hidden, k_out))?;
                    }
                }
                let n_gu = 2 * inter;
                if l.w_gate_up.is_u8() {
                    s.launch_builder(&self.k.rms_norm_bf16).arg(&self.h).arg(&l.ln2).arg(&eps).arg(&mut self.tmp).arg(&hidden).launch(LaunchConfig {
                        grid_dim: (1, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
                    let yp = self.proj.device_ptr(s).0;
                    launch_mat8(&l.w_gate_up, &self.tmp, yp, n_gu, hidden, 0)?;
                } else {
                    let cfg = LaunchConfig { shared_mem_bytes: smem(hidden), ..grid(n_gu, self.sms) };
                    s.launch_builder(&self.k.gemv_norm)
                        .arg(l.w_gate_up.bf()?)
                        .arg(&self.h)
                        .arg(&l.ln2)
                        .arg(&eps)
                        .arg(&mut self.proj)
                        .arg(&n_gu)
                        .arg(&hidden)
                        .launch(cfg)?;
                }
                mark("mlp.gate_up", gb(n_gu, hidden))?;
                if l.w_down.is_u8() {
                    s.launch_builder(&self.k.swiglu_bf16).arg(&self.proj).arg(&mut self.tmp).arg(&inter).launch(LaunchConfig {
                        grid_dim: ((inter as u32).div_ceil(256), 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
                    let yp = self.h.device_ptr(s).0;
                    launch_mat8(&l.w_down, &self.tmp, yp, hidden, inter, 1)?;
                } else {
                    let cfg = LaunchConfig { shared_mem_bytes: smem(inter), ..grid(hidden, self.sms) };
                    s.launch_builder(&self.k.gemv_swiglu_res).arg(l.w_down.bf()?).arg(&self.proj).arg(&mut self.h).arg(&hidden).arg(&inter).launch(cfg)?;
                }
                mark("mlp.down", gb(hidden, inter))?;
            }

            let vocab = c.vocab as i32;
            let head = self.lm_head.as_ref().or(self.embed.as_ref()).unwrap();
            if head.is_u8() {
                s.launch_builder(&self.k.rms_norm_bf16).arg(&self.h).arg(&self.final_norm).arg(&eps).arg(&mut self.tmp).arg(&hidden).launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
                let yp = self.logits.device_ptr(s).0;
                launch_mat8(head, &self.tmp, yp, vocab, hidden, 2)?;
            } else {
                let cfg = LaunchConfig { shared_mem_bytes: smem(hidden), ..grid(vocab, self.sms) };
                s.launch_builder(&self.k.gemv_norm_f32)
                    .arg(head.bf()?)
                    .arg(&self.h)
                    .arg(&self.final_norm)
                    .arg(&eps)
                    .arg(&mut self.logits)
                    .arg(&vocab)
                    .arg(&hidden)
                    .launch(cfg)?;
            }
            mark("lm_head", gb(vocab, hidden))?;
            s.launch_builder(&self.k.argmax_partial).arg(&self.logits).arg(&vocab).arg(&mut self.pv).arg(&mut self.pi).launch(LaunchConfig {
                grid_dim: (ARGMAX_PARTS, 1, 1),
                block_dim: (1024, 1, 1),
                shared_mem_bytes: 0,
            })?;
            let parts = ARGMAX_PARTS as i32;
            s.launch_builder(&self.k.argmax_final).arg(&self.pv).arg(&self.pi).arg(&parts).arg(&mut self.tok).arg(&mut self.pos).launch(LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (32, 1, 1),
                shared_mem_bytes: 0,
            })?;
            mark("argmax", 0)?;
        }
        drop(mark);
        Ok(marks)
    }
}
