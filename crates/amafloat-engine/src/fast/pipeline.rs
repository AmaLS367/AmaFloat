//! Contiguous layer parallelism. The stages exchange BF16 residuals,
//! Gemma shared rows and optional draft features, keeping weights local.
use super::*;
use cudarc::driver::DevicePtrMut;
use std::ops::Range;

pub(crate) struct Shard {
    pub device: usize,
    pub total: usize,
    pub layers: Range<usize>,
    pub head: bool,
    pub return_head: bool,
    /// SenseNova-Loop: where each run of consecutive visits ends among this
    /// shard's visits. A run is one launch, between two transfers.
    pub runs: Vec<usize>,
}

impl Default for Shard {
    fn default() -> Self {
        Self { total: 0, device: 0, layers: 0..usize::MAX, head: true, return_head: false, runs: Vec::new() }
    }
}

impl Shard {
    pub fn split(&self) -> bool {
        self.layers.end != usize::MAX
    }
    pub fn first(&self) -> bool {
        self.layers.start == 0
    }
}

pub(crate) fn plan(n: usize, devices: &[usize], counts: &[usize], tied: bool) -> Result<Vec<Shard>> {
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
            let s = Shard { total: n, device, layers: start..end, head: if tied { i == 0 } else { i + 1 == k }, return_head: tied && i == 0, runs: Vec::new() };
            start = end;
            s
        })
        .collect())
}

/// The stages in the order a token visits them, for a model whose layers run in
/// the order `visits`; fills in the runs of every shard.
fn schedule(visits: &[usize], shards: &mut [Shard]) -> Vec<usize> {
    let mut order: Vec<usize> = Vec::new();
    for i in visits {
        let s = shards.iter().position(|s| s.layers.contains(i)).unwrap();
        let runs = &mut shards[s].runs;
        if order.last() == Some(&s) {
            *runs.last_mut().unwrap() += 1;
        } else {
            runs.push(runs.last().map_or(1, |n| n + 1));
            order.push(s);
        }
    }
    order
}

/// A producer and its consumer use separate streams with automatic event
/// tracking disabled. Fence both the read and subsequent reuse of the source.
pub(crate) fn transfer<T: cudarc::driver::DeviceRepr>(host: bool, src: &CudaSlice<T>, x0: usize, dst: &mut CudaSlice<T>, y0: usize, len: usize) -> Result<()> {
    let sa = src.stream().clone();
    let sb = dst.stream().clone();
    let x = src.slice(x0..x0 + len);
    let mut y = dst.slice_mut(y0..y0 + len);
    if host {
        let buf = sa.clone_dtoh(&x)?;
        sa.synchronize()?;
        sb.memcpy_htod(&buf, &mut y)?;
        sb.synchronize()?;
    } else {
        let ready = sa.record_event(None)?;
        sb.wait(&ready)?;
        if sa.context() == sb.context() {
            sb.memcpy_dtod(&x, &mut y)?;
        } else {
            let (source, _read) = x.device_ptr(&sa);
            let (target, _write) = y.device_ptr_mut(&sb);
            sb.context().bind_to_thread()?;
            // SAFETY: equally sized views, ordered by the surrounding waits.
            unsafe {
                cudarc::driver::result::memcpy_peer_async(
                    sb.context().cu_ctx(),
                    target,
                    sa.context().cu_ctx(),
                    source,
                    len * std::mem::size_of::<T>(),
                    sb.cu_stream(),
                )
            }
            .context("CUDA transfer failed, retry with AMAF_GPU_HOST_COPY=1")?;
        }
        sa.wait(&sb.record_event(None)?)?;
    }
    Ok(())
}

pub(super) struct Phase {
    pub ops: CudaSlice<u8>,
    pub len: i32,
}

/// A layer stack may be traversed several times. Stop after each pass,
/// leaving the between-pass norm on the first GPU. A final NOP lets
/// mega_step clear the counter of the last work queue in every table.
pub(super) fn phases(s: &Arc<CudaStream>, ops: &[Op], ends: &[usize]) -> Result<Vec<Phase>> {
    let mut result = Vec::with_capacity(ends.len());
    let mut start = 0;
    for &end in ends {
        ensure!(end > start && end <= ops.len(), "invalid CUDA pass boundary");
        let mut table = ops[start..end].to_vec();
        table.push(Op { ty: 5, ..Default::default() });
        // SAFETY: Op is the plain C-layout kernel descriptor.
        let bytes = unsafe { std::slice::from_raw_parts(table.as_ptr().cast::<u8>(), std::mem::size_of_val(table.as_slice())) };
        result.push(Phase { ops: s.clone_htod(bytes)?, len: table.len() as i32 });
        start = end;
    }
    ensure!(start == ops.len(), "incomplete CUDA stage table");
    Ok(result)
}

#[derive(Clone, Copy)]
enum Mode {
    Token,
    Prompt(usize),
    Verify(usize),
}
impl Mode {
    fn rows(self) -> usize {
        match self {
            Self::Token => 1,
            Self::Prompt(n) | Self::Verify(n) => n,
        }
    }
}

fn copy_spec(host: bool, a: &FastModel, b: &mut FastModel, src: usize, dst: usize, start: usize, width: usize) -> Result<()> {
    let x = a.spec.as_ref().unwrap();
    let y = b.spec.as_mut().unwrap();
    for row in 0..x.t {
        let from = row * x.ts + x.offsets[src] + 2 * start;
        let to = row * y.ts + y.offsets[dst] + 2 * start;
        transfer(host, &x._region, from, &mut y._region, to, 2 * width)?;
    }
    Ok(())
}

impl FastModel {
    fn launch_pass(&mut self, i: usize) -> Result<()> {
        let m = self.mega.as_mut().unwrap();
        let p = &m.passes[i];
        let cfg = LaunchConfig { grid_dim: (m.grid, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: m.smem };
        // SAFETY: same ABI and owned buffers as launch_mega_table.
        unsafe {
            let null = 0u64;
            let mut b = self.stream.launch_builder(&m.func);
            b.arg(&p.ops).arg(&p.len).arg(&mut m.bar).arg(&m.bar_base).arg(&null).arg(&mut m.cnts);
            b.launch_cooperative(cfg)?;
        }
        m.bar_base += (p.len as u64 - 1) * m.grid as u64;
        Ok(())
    }
}

/// Ordered CUDA stages of one model, driven by one inference thread.
pub struct Pipeline {
    stages: Vec<FastModel>,
    /// The stages in the order a token visits them (looped models: several times).
    order: Vec<usize>,
    /// Several launches per stage and token, one per visit in `order`.
    phased: bool,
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
        capture: &[usize],
    ) -> Result<Self> {
        let (n, tied) = match arch {
            Arch::Qwen35 { cfg, tied } => (cfg.num_hidden_layers, *tied),
            Arch::Llama(c) => (c.num_hidden_layers, c.tie_word_embeddings),
            Arch::Qwen4(_) => anyhow::bail!("Qwen4 uses the MoE pipeline"),
            Arch::Dory(_) => anyhow::bail!("dory2 runs on one GPU"),
        };
        let tied = tied || w.contains_key("mtp.fc.weight");
        let mut shards = plan(n, devices, counts, tied)?;
        // KVZ overflow references are local to a GPU. Keep all shared
        // layers and their donors together when using compressed caches.
        if kvz
            && let Arch::Llama(c) = arch
            && let Some(g) = &c.gemma
            && let Some(&first) = g.kv_donor.iter().flatten().min()
        {
            if counts.is_empty() && shards.last().unwrap().layers.start > first {
                let k = devices.len() - 1;
                ensure!(first >= k, "too many GPUs for Gemma shared KV with --kvz");
                let mut split: Vec<_> = (0..k).map(|i| first / k + usize::from(i < first % k)).collect();
                split.push(n - first);
                shards = plan(n, devices, &split, tied)?;
            }
            ensure!(shards.last().unwrap().layers.start <= first, "Gemma --kvz needs layers {first}..{n} on the last GPU");
        }
        ensure!(!w.values().any(|t| matches!(t.dtype.as_str(), "F8_E4M3" | "F8_E5M2" | "I8" | "U8")), "--gpus needs BF16 or AmaFloat weights");
        let (order, phased) = match arch {
            Arch::Qwen35 { cfg, .. } if cfg.mhc.is_some() || cfg.plan.len() > n => {
                ensure!(capture.is_empty(), "SenseNova-Loop: layer captures on one GPU only");
                (schedule(&cfg.plan, &mut shards), true)
            }
            Arch::Llama(c) if c.loops > 1 => ((0..c.loops).flat_map(|_| 0..devices.len()).collect(), true),
            _ => ((0..devices.len()).collect(), false),
        };
        let mut stages = Vec::new();
        for shard in shards {
            let d = shard.device;
            let mut m = FastModel::new_shard(arch, hz, kvz, ctx, w, shard, None, None).with_context(|| format!("loading CUDA {d}"))?;
            if !capture.is_empty() {
                m.enable_capture(capture)?;
            }
            m.enable_mega(None).with_context(|| format!("megakernel on CUDA {d}"))?;
            crate::runtime::status!(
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
        Ok(Self { stages, order, phased, head: if tied { 0 } else { devices.len() - 1 }, host: std::env::var_os("AMAF_GPU_HOST_COPY").is_some(), batch: None })
    }

    fn transfer(&mut self, from: usize, to: usize, rows: Option<usize>) -> Result<()> {
        let [a, b] = self.stages.get_disjoint_mut([from, to]).unwrap();
        let n = rows.unwrap_or(1);
        let copy = |src: &CudaSlice<u16>, dst: &mut CudaSlice<u16>, src_stride: usize, dst_stride: usize| -> Result<()> {
            if src_stride == dst_stride && src_stride == a.d.hp {
                transfer(self.host, src, 0, dst, 0, n * src_stride)?;
            } else {
                for i in 0..n {
                    transfer(self.host, src, i * src_stride, dst, i * dst_stride, a.d.hidden)?;
                }
            }
            Ok(())
        };
        if a.gemma.is_some() {
            let second = a.shard.layers.end % 2 == 0;
            let dst_second = second && to != 0;
            if rows.is_some() {
                let src = &a.prefill.as_ref().unwrap()._acts;
                let dst = &mut b.prefill.as_mut().unwrap()._acts;
                copy(&src[second as usize], &mut dst[dst_second as usize], a.d.hp, b.d.hp)?;
                copy(&src[2], &mut dst[2], a.tmp.len(), b.tmp.len())?;
            } else {
                copy(if second { &a.h2 } else { &a.h }, if dst_second { &mut b.h2 } else { &mut b.h }, a.d.hp, b.d.hp)?;
                copy(&a.tmp, &mut b.tmp, a.d.hidden, b.d.hidden)?;
            }
        } else if rows.is_some() {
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
        Ok(())
    }

    /// Whether run `run` of a stage ends between two mHC layers. The next stage then
    /// needs the residual streams and the last block's output, not yet merged into them.
    fn cuts_mhc(&self, stage: usize, run: usize) -> bool {
        let m = &self.stages[stage];
        let end = m.shard.runs.get(run).copied().unwrap_or(m.layers.len());
        m.layers[end - 1].mhc.as_ref().is_some_and(|x| !x.last)
    }

    /// The launches of a token: (previous stage and its run, stage, run).
    fn launches(&self) -> Vec<(Option<(usize, usize)>, usize, usize)> {
        let mut done = vec![0; self.stages.len()];
        let mut prev = None;
        let mut out = Vec::with_capacity(self.order.len());
        for &i in &self.order {
            out.push((prev, i, done[i]));
            prev = Some((i, done[i]));
            done[i] += 1;
        }
        out
    }

    /// The table of the head stage after its last run: the lm_head.
    fn head_phase(&self) -> usize {
        self.order.iter().filter(|&&i| i == self.head).count()
    }

    fn gemma_inputs(&mut self, i: usize, mode: Mode) -> Result<()> {
        if i == 0 || self.stages[i].gemma.is_none() {
            return Ok(());
        }
        let n = mode.rows();
        let (before, after) = self.stages.split_at_mut(i);
        let b = &mut after[0];
        let root = &before[0];
        let start = b.shard.layers.start * 512;
        let len = b.layers.len() * 512;
        let stride = root.gemma.as_ref().unwrap().buf.len();
        match mode {
            Mode::Token => transfer(self.host, &root.gemma.as_ref().unwrap().buf, start, &mut b.gemma.as_mut().unwrap().buf, start, len)?,
            Mode::Prompt(_) => {
                for row in 0..n {
                    let at = row * stride + start;
                    transfer(self.host, &root.prefill.as_ref().unwrap()._acts[6], at, &mut b.prefill.as_mut().unwrap()._acts[6], at, len)?;
                }
            }
            Mode::Verify(_) => copy_spec(self.host, root, b, 6, 6, start, len)?,
        }
        Self::mirror_rows(self.host, before, b, b.host_pos, n)
    }

    fn mirror_rows(host: bool, before: &[FastModel], b: &mut FastModel, pos: usize, n: usize) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        for (&dn, (k, v)) in &mut b.gemma.as_mut().unwrap().mirrors {
            let a = before.iter().find(|m| m.shard.layers.contains(&dn)).context("missing Gemma donor")?;
            let Mixer::Std(d) = &a.layers[dn - a.shard.layers.start].mixer else { unreachable!() };
            for h in 0..a.d.nkv {
                let at = (h * a.d.ctx + pos) * d.hd;
                transfer(host, &d.kc, at, k, at, n * d.hd)?;
                transfer(host, &d.vc, at, v, at, n * d.hd)?;
            }
        }
        Ok(())
    }

    pub(crate) fn root(&mut self) -> &mut FastModel {
        &mut self.stages[0]
    }
    pub(crate) fn has_mtp(&self) -> bool {
        self.stages[0].has_mtp()
    }
    pub(crate) fn has_dflash(&self) -> bool {
        self.stages[0].dflash.is_some()
    }

    fn collect_features(&mut self, which: CapBuf, rows: usize) -> Result<()> {
        if !self.has_dflash() {
            return Ok(());
        }
        let (root, others) = self.stages.split_first_mut().unwrap();
        let h = root.d.hidden;
        let n = root.cap_ids.len();
        let dst = match which {
            CapBuf::Step => &mut root.cap_step,
            CapBuf::Prefill => &mut root.cap_pf,
        }
        .as_mut()
        .context("missing draft features")?;
        for stage in others {
            let src = match which {
                CapBuf::Step => &stage.cap_step,
                CapBuf::Prefill => &stage.cap_pf,
            }
            .as_ref()
            .context("missing draft features")?;
            for (j, &id) in root.cap_ids.iter().enumerate() {
                if stage.shard.layers.contains(&(id % stage.shard.total)) {
                    for row in 0..rows {
                        let at = (row * n + j) * h;
                        transfer(self.host, src, at, dst, at, h)?;
                    }
                }
            }
        }
        Ok(())
    }

    fn token(&mut self, token: u32, next: Option<u32>) -> Result<()> {
        let pos = self.stages[0].host_pos;
        self.run_token(token, next)?;
        self.collect_features(CapBuf::Step, 1)?;
        self.stages[0].df_append(CapBuf::Step, 1, pos)
    }

    fn run_token(&mut self, token: u32, next: Option<u32>) -> Result<()> {
        let logits = next.is_none();
        if self.phased {
            return self.loop_token(token, next);
        }
        let first = &mut self.stages[0];
        first.stream.memcpy_htod(&[token], &mut first.tok)?;
        for i in 0..self.stages.len() {
            if i > 0 {
                self.transfer(i - 1, i, None)?;
                self.gemma_inputs(i, Mode::Token)?;
            }
            let m = &mut self.stages[i];
            if let Some(k) = &mut m.kvz {
                k.reserve(&m.stream, k.step)?;
            }
            // OP_FEED increments the local position without computing logits.
            m.launch_mega_table(!logits || i != self.head || m.shard.return_head)?;
            m.host_pos += 1;
            if m.shard.return_head && !logits && !m.has_mtp() {
                m.stream.memcpy_htod(&[m.host_pos as i32], &mut m.pos)?;
            }
        }
        if (logits || self.has_mtp()) && self.head == 0 {
            self.transfer(self.stages.len() - 1, 0, None)?;
            let root = self.root();
            if let Some(t) = next {
                root.stream.memcpy_htod(&[t], &mut root.tok)?;
                root.launch_pass(0)?;
            } else {
                root.launch_mega()?;
                root.mtp_after_step();
            }
        }
        Ok(())
    }

    fn loop_token(&mut self, token: u32, next: Option<u32>) -> Result<()> {
        let logits = next.is_none();
        let last = *self.order.last().unwrap();
        let m = &mut self.stages[0];
        m.stream.memcpy_htod(&[token], &mut m.tok)?;
        for (prev, i, run) in self.launches() {
            if let Some((from, r)) = prev {
                if self.cuts_mhc(from, r) {
                    let [a, b] = self.stages.get_disjoint_mut([from, i]).unwrap();
                    transfer(self.host, &a.h2, 0, &mut b.h2, 0, a.h2.len())?;
                    transfer(self.host, &a.tmp, 0, &mut b.tmp, 0, a.d.hidden)?;
                } else {
                    self.transfer(from, i, None)?;
                }
            }
            let m = &mut self.stages[i];
            if let Some(k) = &mut m.kvz {
                k.reserve(&m.stream, k.step)?;
            }
            m.launch_pass(run)?;
        }
        let head = self.head_phase();
        if logits || self.has_mtp() {
            if self.head != last {
                self.transfer(last, self.head, None)?;
            }
            let m = &mut self.stages[self.head];
            if let Some(t) = next {
                // The MTP entry of a prompt token: its table follows the lm_head's.
                m.stream.memcpy_htod(&[t], &mut m.tok)?;
                m.launch_pass(head + 1)?;
            } else {
                m.launch_pass(head)?;
                m.mtp_after_step();
            }
        }
        for (i, m) in self.stages.iter_mut().enumerate() {
            m.host_pos += 1;
            if !logits || i != self.head {
                m.stream.memcpy_htod(&[m.host_pos as i32], &mut m.pos)?;
            }
        }
        Ok(())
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

    fn verify_transfer(&mut self, from: usize, to: usize, mhc: bool) -> Result<()> {
        let [a, b] = self.stages.get_disjoint_mut([from, to]).unwrap();
        if mhc {
            copy_spec(self.host, a, b, 1, 1, 0, a.h2.len())?;
            return copy_spec(self.host, a, b, 2, 2, 0, a.d.hidden);
        }
        let slot = if a.gemma.is_some() { usize::from(a.shard.layers.end % 2 == 0) } else { usize::from(a.d.sandwich) };
        let target = if a.gemma.is_some() && to == 0 { 0 } else { slot };
        copy_spec(self.host, a, b, slot, target, 0, a.d.hidden)?;
        if a.d.sandwich {
            copy_spec(self.host, a, b, 2, 2, 0, a.d.hidden)?;
        }
        Ok(())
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
        for m in &mut self.stages {
            m.prepare_verify(&ids)?;
        }
        for (prev, i, run) in self.launches() {
            if let Some((from, r)) = prev {
                self.verify_transfer(from, i, self.cuts_mhc(from, r))?;
            }
            self.gemma_inputs(i, Mode::Verify(t))?;
            self.stages[i].launch_verify(Some(run))?;
        }
        let last = *self.order.last().unwrap();
        if self.head != last {
            self.verify_transfer(last, self.head, false)?;
        }
        let phase = self.head_phase();
        let head = &mut self.stages[self.head];
        head.launch_verify(Some(phase))?;
        let sp = head.spec.as_ref().unwrap();
        let y = head.stream.clone_dtoh(&sp.tok)?;
        let out = accept(&ids, drafts.len(), &y, choose, |i| sp.logits_of(&head.stream, i, head.d.vocab))?;
        self.collect_features(CapBuf::Step, out.len())?;
        for m in &mut self.stages {
            m.commit_verify(&out)?;
        }
        Ok(out)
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
        if !self.has_mtp() && !self.phased && ids.len() > 2 && self.batch.is_none() && std::env::var("AMAF_PREFILL").map_or(true, |v| v != "0") {
            self.batch = Some(self.setup_batch().unwrap_or_else(|e| {
                crate::runtime::note!("multi-GPU batched prefill off ({e:#})");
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
                        self.gemma_inputs(i, Mode::Prompt(chunk.len()))?;
                    }
                    let m = &mut self.stages[i];
                    m._ctx.bind_to_thread()?;
                    m.prefill_chunk(chunk, ids[j * t + chunk.len()])?;
                }
                self.collect_features(CapBuf::Prefill, chunk.len())?;
                let pos = self.stages[0].host_pos - chunk.len();
                self.stages[0].df_append(CapBuf::Prefill, chunk.len(), pos)?;
            }
        } else {
            for (i, &id) in prompt.iter().enumerate() {
                self.token(id, Some(ids[i + 1]))?;
            }
        }
        self.token(last, None)?;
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
        let r = s.reader();
        self.stages.iter_mut().try_for_each(|m| m.restore_parts(&r, &mut kv, &mut state))?;
        for i in 1..self.stages.len() {
            let (before, after) = self.stages.split_at_mut(i);
            if after[0].gemma.is_some() {
                Self::mirror_rows(self.host, before, &mut after[0], 0, s.pos)?;
            }
        }
        Ok(())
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
        // Layers 1..4 of 5 run twice.
        let visits = [0, 1, 2, 3, 1, 2, 3, 4];
        for (counts, order, runs) in [
            (&[3, 2][..], &[0, 1, 0, 1][..], &[&[3, 5][..], &[1, 3]][..]),
            (&[1, 3, 1], &[0, 1, 2], &[&[1], &[6], &[1]]),
            (&[2, 1, 2], &[0, 1, 2, 0, 1, 2], &[&[2, 3], &[1, 2], &[1, 3]]),
        ] {
            let mut p = plan(5, &[0, 1, 2][..counts.len()], counts, true).unwrap();
            assert_eq!(schedule(&visits, &mut p), order);
            assert_eq!(p.iter().map(|s| &s.runs[..]).collect::<Vec<_>>(), runs);
        }
        assert!(crate::runtime::validate_gpus(&[1, 1]).is_err());
    }

    // With one GPU exercise the complete split on independent streams.
    // On a dual-GPU host use the real inter-device path automatically.
    #[test]
    #[ignore = "requires CUDA and AMAF_TEST_MODEL pointing to a BF16 model"]
    fn split_logits() -> Result<()> {
        let path = std::path::PathBuf::from(std::env::var("AMAF_TEST_MODEL")?);
        compare(path, None)
    }

    #[test]
    #[ignore = "CUDA synthetic model"]
    fn split_loops() -> Result<()> {
        let dir = common::qwen3_like(3, "nanbeige", &serde_json::json!({"num_loops":3}), false);
        compare(dir.path().to_owned(), None)
    }

    #[test]
    #[ignore = "CUDA synthetic model"]
    fn split_sensenova_loop() -> Result<()> {
        let dir = common::sensenova_loop_like();
        // Cuts inside the looped mHC layers, around them, and both.
        for counts in [&[3, 2][..], &[1, 3, 1], &[2, 1, 2]] {
            compare(dir.path().to_owned(), Some(counts))?;
        }
        Ok(())
    }

    #[test]
    #[ignore = "CUDA synthetic model"]
    fn split_gemma() -> Result<()> {
        let dir = common::gemma4_like();
        compare(dir.path().to_owned(), None)
    }

    /// `layers`: the split to test, by default one that suits the model.
    fn compare(path: std::path::PathBuf, layers: Option<&[usize]>) -> Result<()> {
        let arch = Arch::from_dir(&path)?;
        let files = amafloat_core::safetensors::find_files(&path)?;
        let mut w = crate::loader::load_raw(&files, arch.prefix())?;
        if std::env::var_os("AMAF_TEST_MTP").is_some() {
            w.extend(crate::loader::load_raw(&files, "mtp.")?);
        }
        let (devices, counts) = match &arch {
            _ if layers.is_some() => {
                let l = layers.unwrap();
                let many = CudaContext::device_count()? as usize >= l.len();
                ((0..l.len()).map(|i| if many { i } else { 0 }).collect(), l.to_vec())
            }
            _ if CudaContext::device_count()? >= 2 => (vec![0, 1], vec![]),
            Arch::Qwen35 { cfg, .. } if cfg.num_hidden_layers > 3 => (vec![0, 0, 0], vec![1, cfg.num_hidden_layers - 2, 1]),
            _ => (vec![0, 0], vec![]),
        };
        let hz = std::env::var_os("AMAF_TEST_HZ").is_some();
        let kvz = std::env::var_os("AMAF_TEST_KVZ").is_some();
        let prompt: Vec<_> = (1..=37).collect();
        let bits = |xs: Vec<f32>| xs.into_iter().map(f32::to_bits).collect::<Vec<_>>();
        let capture: &[usize] = if matches!(&arch,Arch::Llama(c) if c.loops>1) && !kvz { &[0, 2, 3] } else { &[] };
        let mut features = Vec::new();
        let mut mtp = Vec::new();
        let mut state = Vec::new();
        let mtp_state = |m: &FastModel| -> Result<Vec<Vec<u16>>> {
            let t = m.mtp.as_ref().unwrap();
            [&m.h, &m.tmp, &t.attn.kc, &t.attn.vc].iter().map(|x| Ok(m.stream.clone_dtoh(*x)?)).collect()
        };
        let mut reference = Vec::new();
        let bytes;
        {
            let mut m = FastModel::new(&arch, hz, kvz, Some(128), &w)?;
            if !capture.is_empty() {
                m.enable_capture(capture)?;
            }
            m.enable_mega(None)?;
            bytes = m.weight_bytes();
            // Match the token-wise prefill used for looped stacks and MTP.
            if m.d.loops > 1 || m.has_mtp() || m.layers.iter().any(|l| l.mhc.is_some()) {
                m.pf_tried = true;
            }
            let mut tok = m.feed(&prompt)?;
            if m.has_mtp() {
                state = mtp_state(&m)?;
                mtp = m.mtp_drafts(3)?;
            }
            if !capture.is_empty() {
                features = m.captures(CapBuf::Step, 1)?;
            }
            for _ in 0..6 {
                reference.push((tok, bits(m.logits()?)));
                tok = m.step(None)?;
            }
        }
        let mut p = Pipeline::new(&arch, hz, kvz, Some(128), &w, &devices, &counts, capture)?;
        if !capture.is_empty() {
            let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/dflash2/draft");
            let cfg = crate::dflash::DflashConfig::from_file(&dir.join("config.json"))?;
            let dw = crate::loader::load_raw(&[dir.join("model.safetensors")], "")?;
            let embed = w["model.embed_tokens.weight"].bf16()?;
            let (ctx, s) = p.root().cuda();
            ctx.bind_to_thread()?;
            let d = crate::dflash::Dflash::new(&ctx, &s, cfg, &dw, &embed, &embed, 256)?;
            p.root().attach_dflash(d)?;
        }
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
        if !capture.is_empty() {
            assert_eq!(p.root().captures(CapBuf::Step, 1)?, features);
            assert!(!p.root().dflash_drafts(tok)?.is_empty());
        }
        if !mtp.is_empty() {
            for (i, (x, y)) in state.iter().zip(mtp_state(p.root())?).enumerate() {
                let mismatch = x.iter().zip(&y).position(|(u, v)| u != v);
                assert_eq!(mismatch, None, "MTP buffer {i} first mismatch");
            }
            assert_eq!(p.root().mtp_drafts(3)?, mtp);
        }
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
        if w.contains_key("mtp.fc.weight") {
            assert!(p.has_mtp());
            assert!(!p.root().mtp_drafts(3)?.is_empty());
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
            if !capture.is_empty() {
                assert!(!p.root().dflash_drafts(*out.last().unwrap())?.is_empty());
            }
            let next = p.feed(&[*out.last().unwrap()])?;
            check(&p, accepted + 1, next)?;
        }
        let too_long = vec![1; p.context()];
        assert!(p.feed(&too_long).is_err());
        Ok(())
    }
}

#[cfg(test)]
#[path = "../../tests/common/mod.rs"]
mod common;
