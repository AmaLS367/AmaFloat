//! Contiguous layer parallelism. All weights, KV and recurrent state stay on
//! their owning device. Only BF16 residuals cross a boundary.
use super::*;
use cudarc::driver::DevicePtrMut;
use std::ops::Range;

pub(super) struct Shard {
    pub device: usize,
    pub layers: Range<usize>,
    pub head: bool,
    pub return_head: bool,
}

impl Default for Shard {
    fn default() -> Self {
        Self { device: 0, layers: 0..usize::MAX, head: true, return_head: false }
    }
}

impl Shard {
    pub fn first(&self) -> bool {
        self.layers.start == 0
    }
}

fn plan(n: usize, devices: &[usize], counts: &[usize], tied: bool) -> Result<Vec<Shard>> {
    let k = devices.len();
    ensure!(k >= 2 && k <= n, "--gpus needs 2..={n} devices");
    ensure!(
        counts.is_empty() || (counts.len() == k && !counts.contains(&0) && counts.iter().try_fold(0usize, |a, b| a.checked_add(*b)) == Some(n)),
        "--gpu-layers needs {k} positive counts totaling {n}"
    );
    let mut start = 0;
    Ok(devices
        .iter()
        .enumerate()
        .map(|(i, &device)| {
            let end = start + counts.get(i).copied().unwrap_or(n / k + usize::from(i < n % k));
            let s = Shard { device, layers: start..end, head: if tied { i == 0 } else { i + 1 == k }, return_head: tied && i == 0 };
            start = end;
            s
        })
        .collect())
}

/// Ordered CUDA stages of one model, driven by one inference thread.
pub struct Pipeline {
    stages: Vec<FastModel>,
    head: usize,
    host: bool,
    batch: Option<usize>,
}

impl Pipeline {
    pub(crate) fn new(
        arch: &Arch,
        hz: bool,
        kvz: bool,
        ctx: Option<usize>,
        w: &HashMap<String, RawTensor>,
        devices: &[usize],
        counts: &[usize],
    ) -> Result<Self> {
        let (n, tied) = match arch {
            Arch::Qwen35 { cfg, tied } => (cfg.num_hidden_layers, *tied),
            Arch::Llama(c) if c.gemma.is_none() && c.loops == 1 => (c.num_hidden_layers, c.tie_word_embeddings),
            _ => anyhow::bail!("--gpus supports Qwen3.5 and single-pass Llama-like models, LFM3 and Muse"),
        };
        let shards = plan(n, devices, counts, tied)?;
        ensure!(!w.values().any(|t| matches!(t.dtype.as_str(), "F8_E4M3" | "F8_E5M2" | "I8" | "U8")), "--gpus needs BF16 or AmaFloat weights");
        let mut stages = Vec::new();
        for shard in shards {
            let d = shard.device;
            let mut m = FastModel::new_shard(arch, hz, kvz, ctx, w, shard).with_context(|| format!("loading CUDA {d}"))?;
            m.enable_mega(None).with_context(|| format!("megakernel on CUDA {d}"))?;
            println!(
                "CUDA {d} ({}): layers {:?}, weights {:.1} MiB, KV {:.1} MiB{}{}",
                m._ctx.name()?,
                m.shard.layers,
                m.weight_bytes() as f64 / 1048576.,
                m.kv_bytes() as f64 / 1048576.,
                if m.shard.first() { ", embeddings" } else { "" },
                if m.shard.head { ", lm_head" } else { "" }
            );
            stages.push(m);
        }
        Ok(Self { stages, head: if tied { 0 } else { devices.len() - 1 }, host: std::env::var_os("AMAF_GPU_HOST_COPY").is_some(), batch: None })
    }

    fn transfer(&mut self, from: usize, to: usize, rows: Option<usize>) -> Result<()> {
        let [a, b] = self.stages.get_disjoint_mut([from, to]).unwrap();
        let n = rows.unwrap_or(1);
        let sa = &a.stream;
        let sb = &b.stream;
        // Each stream owns its buffers. Order the producer before the copy
        // and the copy before the producer can reuse the same rows.
        let ready = if self.host { None } else { Some(sa.record_event(None)?) };
        if let Some(event) = &ready {
            sb.wait(event)?;
        }
        let copy = |src: &CudaSlice<u16>, dst: &mut CudaSlice<u16>, src_stride: usize, dst_stride: usize| -> Result<()> {
            // Different SM counts can select different K padding. Copy the
            // true hidden width in that case and leave padding zero.
            let (count, width) = if src_stride == dst_stride && src_stride == a.d.hp { (1, n * src_stride) } else { (n, a.d.hidden) };
            for i in 0..count {
                let x = src.slice(i * src_stride..i * src_stride + width);
                let mut y = dst.slice_mut(i * dst_stride..i * dst_stride + width);
                if self.host {
                    let buf = sa.clone_dtoh(&x)?;
                    sa.synchronize()?;
                    sb.memcpy_htod(&buf, &mut y)?;
                    sb.synchronize()?;
                } else if sa.context() == sb.context() {
                    sb.memcpy_dtod(&x, &mut y)?;
                } else {
                    // Keep the destination context current for the peer call.
                    // SAFETY: both views cover exactly width BF16 elements. The
                    // two stream waits bracket the copy, and the owning stages
                    // retain the allocations across launches.
                    let (source, _read) = x.device_ptr(sa);
                    let (target, _write) = y.device_ptr_mut(sb);
                    sb.context().bind_to_thread()?;
                    unsafe {
                        cudarc::driver::result::memcpy_peer_async(sb.context().cu_ctx(), target, sa.context().cu_ctx(), source, width * 2, sb.cu_stream())
                    }
                    .context("CUDA residual copy failed, retry with AMAF_GPU_HOST_COPY=1")?;
                }
            }
            Ok(())
        };
        if rows.is_some() {
            let src = &a.prefill.as_ref().unwrap()._acts;
            let dst = &mut b.prefill.as_mut().unwrap()._acts;
            if a.d.sandwich {
                copy(&src[1], &mut dst[1], a.d.hp, b.d.hp)?;
                copy(&src[2], &mut dst[2], a.tmp.len(), b.tmp.len())?;
            } else {
                copy(&src[0], &mut dst[0], a.d.hp, b.d.hp)?;
            }
        } else if a.d.sandwich {
            copy(&a.h2, &mut b.h2, a.d.hp, b.d.hp)?;
            copy(&a.tmp, &mut b.tmp, a.d.hidden, b.d.hidden)?;
        } else {
            copy(&a.h, &mut b.h, a.d.hp, b.d.hp)?;
        }
        if !self.host {
            sa.wait(&sb.record_event(None)?)?;
        }
        Ok(())
    }

    fn token(&mut self, token: u32, logits: bool) -> Result<()> {
        let first = &mut self.stages[0];
        first.stream.memcpy_htod(&[token], &mut first.tok)?;
        for i in 0..self.stages.len() {
            if i > 0 {
                self.transfer(i - 1, i, None)?;
            }
            let m = &mut self.stages[i];
            if let Some(k) = &mut m.kvz {
                k.reserve(&m.stream, k.step)?;
            }
            // OP_FEED increments the local position without computing logits.
            m.launch_mega_table(!logits || i != self.head || m.shard.return_head)?;
            m.host_pos += 1;
            if m.shard.return_head && !logits {
                m.stream.memcpy_htod(&[m.host_pos as i32], &mut m.pos)?;
            }
        }
        if logits && self.head == 0 {
            self.transfer(self.stages.len() - 1, 0, None)?;
            self.stages[0].launch_mega()?;
        }
        Ok(())
    }

    fn setup_batch(&mut self) -> Result<usize> {
        let mut t = usize::MAX;
        for m in &mut self.stages {
            m._ctx.bind_to_thread()?;
            ensure!(m._ctx.attribute(cu::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)? >= 8, "BF16 GEMM needs sm_80+");
            m.prefill_setup()?;
            t = t.min(m.prefill.as_ref().context("unsupported prefill weights")?.t);
        }
        Ok(t)
    }

    pub(crate) fn feed(&mut self, ids: &[u32]) -> Result<u32> {
        let (&last, prompt) = ids.split_last().context("empty chunk")?;
        ensure!(ids.len() <= self.context() - self.stages[0].host_pos, "context limit {} reached", self.context());
        if ids.len() > 2 && self.batch.is_none() && std::env::var("AMAF_PREFILL").map_or(true, |v| v != "0") {
            self.batch = Some(self.setup_batch().unwrap_or_else(|e| {
                eprintln!("multi-GPU batched prefill off ({e:#})");
                for m in &mut self.stages {
                    m.prefill = None;
                }
                0
            }));
        }
        if let Some(t @ 1..) = self.batch {
            for (j, chunk) in prompt.chunks(t).enumerate() {
                for i in 0..self.stages.len() {
                    if i > 0 {
                        self.transfer(i - 1, i, Some(chunk.len()))?;
                    }
                    let m = &mut self.stages[i];
                    m._ctx.bind_to_thread()?;
                    m.prefill_chunk(chunk, ids[j * t + chunk.len()])?;
                }
            }
        } else {
            for &id in prompt {
                self.token(id, false)?;
            }
        }
        self.token(last, true)?;
        let m = &self.stages[self.head];
        Ok(m.stream.clone_dtoh(&m.tok)?[0])
    }

    pub(crate) fn context(&self) -> usize {
        self.stages[0].context()
    }
    pub(crate) fn logits(&self) -> Result<Vec<f32>> {
        self.stages[self.head].logits()
    }
    pub(crate) fn synchronize(&self) -> Result<()> {
        self.stages.iter().try_for_each(FastModel::synchronize)
    }
    pub(crate) fn reset(&mut self) -> Result<()> {
        self.stages.iter_mut().try_for_each(FastModel::reset)
    }
    pub(crate) fn can_snapshot(&self) -> bool {
        self.stages.iter().all(FastModel::can_snapshot)
    }
    pub(crate) fn can_rewind(&self) -> bool {
        self.stages.iter().all(FastModel::can_rewind)
    }
    pub(crate) fn rewind(&mut self, p: usize) -> Result<()> {
        ensure!(self.can_rewind(), "rewind not supported");
        self.stages.iter_mut().try_for_each(|m| m.rewind(p))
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
        ensure!(self.can_snapshot() && s.pos <= self.context(), "cannot restore snapshot");
        let (mut kv, mut state) = (0, 0);
        self.stages.iter_mut().try_for_each(|m| m.restore_parts(s, &mut kv, &mut state))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn placement() {
        let p = plan(11, &[3, 0, 2], &[], false).unwrap();
        assert_eq!(p.iter().map(|s| (s.device, s.layers.clone(), s.head)).collect::<Vec<_>>(), [(3, 0..4, false), (0, 4..8, false), (2, 8..11, true)]);
        let p = plan(11, &[1, 0], &[3, 8], true).unwrap();
        assert!(p[0].return_head && p[0].head && !p[1].head);
        assert_eq!(p[1].layers, 3..11);
        for c in [&[1, 1][..], &[0, 11], &[11], &[usize::MAX, 12]] {
            assert!(plan(11, &[0, 1], c, false).is_err());
        }
        assert!(plan(1, &[0, 1], &[], true).is_err());
        assert!(crate::runtime::validate_gpus(&[1, 1]).is_err());
    }

    // With one GPU exercise the complete split on independent streams.
    // On a dual-GPU host use the real inter-device path automatically.
    #[test]
    #[ignore = "requires CUDA and AMAF_TEST_MODEL pointing to a BF16 model"]
    fn split_logits() -> Result<()> {
        let path = std::path::PathBuf::from(std::env::var("AMAF_TEST_MODEL")?);
        let arch = Arch::from_dir(&path)?;
        let w = crate::loader::load_raw(&amafloat_core::safetensors::find_files(&path)?, arch.prefix())?;
        let (devices, counts) = match &arch {
            _ if CudaContext::device_count()? >= 2 => (vec![0, 1], vec![]),
            Arch::Qwen35 { cfg, .. } if cfg.num_hidden_layers > 3 => (vec![0, 0, 0], vec![1, cfg.num_hidden_layers - 2, 1]),
            _ => (vec![0, 0], vec![]),
        };
        let hz = std::env::var_os("AMAF_TEST_HZ").is_some();
        let kvz = std::env::var_os("AMAF_TEST_KVZ").is_some();
        let prompt: Vec<_> = (1..=37).collect();
        let bits = |xs: Vec<f32>| xs.into_iter().map(f32::to_bits).collect::<Vec<_>>();
        let mut reference = Vec::new();
        let bytes;
        {
            let mut m = FastModel::new(&arch, hz, kvz, Some(128), &w)?;
            m.enable_mega(None)?;
            bytes = m.weight_bytes();
            let mut tok = m.feed(&prompt)?;
            for _ in 0..6 {
                reference.push((tok, bits(m.logits()?)));
                tok = m.step(None)?;
            }
        }
        let mut p = Pipeline::new(&arch, hz, kvz, Some(128), &w, &devices, &counts)?;
        assert_eq!(p.stages.iter().map(FastModel::weight_bytes).sum::<usize>(), bytes);
        let check = |p: &Pipeline, i: usize, tok: u32| -> Result<()> {
            assert_eq!(tok, reference[i].0);
            let v = bits(p.logits()?);
            assert_eq!(v.len(), reference[i].1.len());
            assert_eq!(v.iter().zip(&reference[i].1).filter(|(x, y)| x != y).count(), 0, "different logits at step {i}");
            Ok(())
        };
        let mut tok = p.feed(&prompt)?;
        check(&p, 0, tok)?;
        let snapshot = if p.can_snapshot() { Some(p.save()?) } else { None };
        for i in 1..6 {
            tok = p.feed(&[tok])?;
            check(&p, i, tok)?;
        }
        if p.can_rewind() {
            p.rewind(prompt.len())?;
            let t = p.feed(&[reference[0].0])?;
            check(&p, 1, t)?;
        }
        p.reset()?;
        let t = p.feed(&prompt)?;
        check(&p, 0, t)?;
        if let Some(s) = snapshot {
            p.reset()?;
            p.restore(&s)?;
            let t = p.feed(&[t])?;
            check(&p, 1, t)?;
        }
        let too_long = vec![1; p.context()];
        assert!(p.feed(&too_long).is_err());
        Ok(())
    }
}
