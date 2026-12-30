//! Multi-GPU pipeline runner chaining `Q4Fast` stages.
use super::*;

/// Qwen4 carries both the residual streams and their normalized values.
/// Expert placement, PLE history, and QSA/DeltaNet state belong to each stage.
pub struct Q4Pipeline {
    stages: Vec<Q4Fast>,
    host: bool,
}

impl Q4Pipeline {
    pub(crate) fn new(
        cfg: &Config,
        hz: bool,
        ctx: usize,
        mut w: HashMap<String, RawTensor>,
        experts: ExpertMem,
        cache: bool,
        kv_host: bool,
        kvz: bool,
        devices: &[usize],
        counts: &[usize],
    ) -> Result<Self> {
        ensure!(
            std::env::var_os("AMAF_Q4_ROUTES").is_none() && std::env::var_os("AMAF_Q4_PROFILE").is_none(),
            "Qwen4 multi-GPU does not support route tracing or profiling"
        );
        let mut stages = Vec::new();
        for shard in plan(cfg.num_hidden_layers, devices, counts, false)? {
            let d = shard.device;
            let m = Q4Fast::stage(cfg, hz, ctx, &mut w, experts, cache, kv_host, kvz, d, shard.layers.clone())
                .with_context(|| format!("loading Qwen4 on CUDA {d}"))?;
            crate::runtime::status!(
                "CUDA {d} ({}): layers {:?}, {} MiB VRAM, expert weights {} MiB VRAM + {} MiB host",
                m._ctx.name()?,
                shard.layers,
                m.mem_bytes().0 >> 20,
                m.experts_dev >> 20,
                m.experts_host >> 20
            );
            stages.push(m);
        }
        Ok(Self { stages, host: std::env::var_os("AMAF_GPU_HOST_COPY").is_some() })
    }

    fn boundary(&mut self, i: usize, verify: bool) -> Result<()> {
        let [a, b] = self.stages.get_disjoint_mut([i - 1, i]).unwrap();
        let width = a.net.d.h * a.net.d.ns;
        if verify {
            let x = a.spec.as_ref().unwrap();
            let y = b.spec.as_mut().unwrap();
            for j in 0..x.t {
                for offset in [0, (2 * width).next_multiple_of(256) / 2] {
                    transfer(self.host, &x.region, j * x.ts / 2 + offset, &mut y.region, j * y.ts / 2 + offset, width)?;
                }
            }
        } else {
            // The first two allocations in Mem are hs and xn (Dims::buf_bytes).
            for slot in 0..2 {
                let (Buf::Dev(x), Buf::Dev(y)) = (&a.mem.keep[slot], &mut b.mem.keep[slot]) else { unreachable!() };
                transfer(self.host, x, 0, y, 0, width * 2)?;
            }
        }
        Ok(())
    }

    fn prompt_chunks(&mut self, ids: &[u32]) -> Result<()> {
        let t = self.stages.iter().map(|m| m.pf.as_ref().unwrap().t).min().unwrap();
        for chunk in ids.chunks(ids.len().div_ceil(ids.len().div_ceil(t))) {
            for i in 0..self.stages.len() {
                if i > 0 {
                    let [a, b] = self.stages.get_disjoint_mut([i - 1, i]).unwrap();
                    let stride = a.net.d.buf_bytes()[0].next_multiple_of(256);
                    for slot in 0..2 {
                        let src = &a.pf.as_ref().unwrap()._acts[slot];
                        let dst = &mut b.pf.as_mut().unwrap()._acts[slot];
                        transfer(self.host, src, 0, dst, 0, chunk.len() * stride)?;
                    }
                }
                let m = &mut self.stages[i];
                m._ctx.bind_to_thread()?;
                m.prefill_chunk(chunk)?;
            }
        }
        Ok(())
    }

    pub(crate) fn feed(&mut self, ids: &[u32]) -> Result<u32> {
        ensure!(!ids.is_empty() && ids.len() <= self.context() - self.stages[0].host_pos, "empty prompt or Qwen4 context limit reached");
        let (last, prompt) = ids.split_last().unwrap();
        let batched = prompt.len() >= env_or("AMAF_Q4_PF_MIN", 64usize).max(1) && std::env::var("AMAF_PREFILL").map_or(true, |v| v != "0");
        if batched && !self.stages[0].pf_tried {
            self.stages[0].pf_tried = true;
            let setup = self.stages.iter_mut().try_for_each(|m| -> Result<()> {
                m._ctx.bind_to_thread()?;
                ensure!(m._ctx.attribute(cu::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)? >= 8, "BF16 GEMM needs sm_80+");
                m.prefill_setup(None)
            });
            if let Err(e) = setup {
                crate::runtime::note!("Qwen4 multi-GPU batched prefill off ({e:#})");
                for m in &mut self.stages {
                    m._ctx.bind_to_thread()?;
                    m.pf = None;
                }
            }
        }
        let ids = if batched && self.stages[0].pf.is_some() {
            self.prompt_chunks(prompt)?;
            std::slice::from_ref(last)
        } else {
            ids
        };
        for (j, &token) in ids.iter().enumerate() {
            for i in 0..self.stages.len() {
                if i > 0 {
                    self.boundary(i, false)?;
                }
                let pre = i + 1 < self.stages.len() || j + 1 < ids.len();
                let m = &mut self.stages[i];
                m.launch(token, pre)?;
                if j + 1 == ids.len() || (m.cache.is_some() && (j + 1) % 16 == 0) {
                    m.after_step()?;
                }
            }
        }
        let m = self.stages.last().unwrap();
        Ok(m.stream.clone_dtoh(&m.tok)?[0])
    }
    pub(crate) fn spec_tokens(&mut self) -> usize {
        let mut t = 0;
        for m in &mut self.stages {
            if m._ctx.bind_to_thread().is_err() {
                return 0;
            }
            let n = m.spec_tokens();
            if n == 0 || (t != 0 && n != t) {
                return 0;
            }
            t = n;
        }
        t
    }
    pub(crate) fn verify_with(&mut self, prev: u32, drafts: &[u32], choose: Option<Choose>) -> Result<Vec<u32>> {
        let t = self.spec_tokens();
        if t < 2 || self.stages[0].host_pos + t > self.context() {
            let mut n = self.feed(&[prev])?;
            if let Some(choose) = choose {
                n = choose(&mut self.logits()?).unwrap_or(n);
            }
            return Ok(vec![n]);
        }
        let mut ids = vec![prev];
        ids.extend(drafts.iter().take(t - 1));
        ids.resize(t, *ids.last().unwrap());
        for i in 0..self.stages.len() {
            if i > 0 {
                self.boundary(i, true)?;
            }
            self.stages[i].launch_verify(&ids)?;
        }
        let last = self.stages.last().unwrap();
        let sp = last.spec.as_ref().unwrap();
        let y = last.stream.clone_dtoh(&sp.tok)?;
        let out = accept(&ids, drafts.len(), &y, choose, |i| sp.logits_of(&last.stream, i, last.logits.len()))?;
        for m in &mut self.stages {
            m.commit_verify(&ids, &out)?;
        }
        Ok(out)
    }
    pub(crate) fn reset(&mut self) -> Result<()> {
        self.stages.iter_mut().try_for_each(Q4Fast::reset)
    }
    pub(crate) fn save(&mut self) -> Result<Snapshot> {
        let mut s = self.stages[0].save()?;
        for m in &mut self.stages[1..] {
            let part = m.save()?;
            s.kv.extend(part.kv);
            s.state.extend(part.state);
        }
        Ok(s)
    }
    pub(crate) fn restore(&mut self, s: &Snapshot) -> Result<()> {
        let (r, mut kv, mut state) = (s.reader(), 0, 0);
        self.stages.iter_mut().try_for_each(|m| m.restore_parts(&r, &mut kv, &mut state))
    }
    pub(crate) fn synchronize(&self) -> Result<()> {
        self.stages.iter().try_for_each(Q4Fast::synchronize)
    }
    pub(crate) fn context(&self) -> usize {
        self.stages[0].context()
    }
    pub(crate) fn logits(&self) -> Result<Vec<f32>> {
        self.stages.last().unwrap().logits()
    }
}

#[cfg(test)]
mod pipeline_tests {
    use super::*;
    #[test]
    #[ignore = "requires CUDA and AMAF_TEST_MODEL with Qwen4 weights"]
    fn split_qwen4() -> Result<()> {
        let path = std::path::PathBuf::from(std::env::var("AMAF_TEST_MODEL")?);
        let arch = crate::Arch::from_dir(&path)?;
        let crate::Arch::Qwen4(c) = &arch else { anyhow::bail!("expected Qwen4") };
        let load = || crate::loader::load_raw(&amafloat_core::safetensors::find_files(&path)?, arch.prefix());
        let devices = if CudaContext::device_count()? >= 2 { [0, 1] } else { [0, 0] };
        let hz = std::env::var_os("AMAF_TEST_HZ").is_some();
        let kvz = std::env::var_os("AMAF_TEST_KVZ").is_some();
        let cache = std::env::var_os("AMAF_TEST_CACHE").is_some();
        let em = ExpertMem::Vram(32 << 20);
        let prompt: Vec<_> = (1..=23).collect();
        let mut reference = Vec::new();
        {
            let mut m = Q4Fast::new(c, hz, 128, load()?, em, cache, false, kvz)?;
            let mut t = m.feed(&prompt)?;
            for _ in 0..6 {
                reference.push((t, m.logits()?));
                t = m.step(None)?;
            }
        }
        let mut p = Q4Pipeline::new(c, hz, 128, load()?, em, cache, false, kvz, &devices, &[])?;
        let mut t = p.feed(&prompt)?;
        for (expected, logits) in &reference {
            assert_eq!(t, *expected);
            assert!(p.logits()?.iter().zip(logits).all(|(a, b)| a.to_bits() == b.to_bits()));
            t = p.feed(&[t])?;
        }
        // Saved, another chat, back: the split model goes on as the whole one.
        p.reset()?;
        p.feed(&prompt)?;
        let s = p.save()?;
        p.reset()?;
        p.feed(&prompt[5..])?;
        p.restore(&s)?;
        for w in reference.windows(2) {
            assert_eq!(p.feed(&[w[0].0])?, w[1].0);
            assert!(p.logits()?.iter().zip(&w[1].1).all(|(a, b)| a.to_bits() == b.to_bits()));
        }
        assert_eq!(p.spec_tokens(), 4);
        for accepted in 1..=4 {
            p.reset()?;
            let prev = p.feed(&prompt)?;
            let mut draft: Vec<_> = reference[1..4].iter().map(|x| x.0).collect();
            if accepted < 4 {
                draft[accepted - 1] ^= 1;
            }
            let out = p.verify_with(prev, &draft, None)?;
            assert_eq!(out, reference[1..=accepted].iter().map(|x| x.0).collect::<Vec<_>>());
            assert_eq!(p.feed(&[*out.last().unwrap()])?, reference[accepted + 1].0);
            assert!(p.logits()?.iter().zip(&reference[accepted + 1].1).all(|(a, b)| a.to_bits() == b.to_bits()));
        }
        Ok(())
    }
}
