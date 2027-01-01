//! Unified `Runner` methods abstracting CUDA, Q4, Vulkan, Candle, and Mock engines.
use super::*;

impl Runner {
    /// Run a `--variant`'s weights (`None`: the model's own). A change clears the state.
    pub fn set_variant(&mut self, v: Option<usize>) -> Result<()> {
        match self {
            #[cfg(feature = "cuda")]
            Runner::Fast(m) => m.set_variant(v),
            Runner::Mock(_) => self.reset(),
            _ => {
                anyhow::ensure!(v.is_none(), "this engine has no weight variants");
                Ok(())
            }
        }
    }

    pub fn reset(&mut self) -> Result<()> {
        match self {
            #[cfg(feature = "cuda")]
            Runner::Fast(m) => m.reset(),
            #[cfg(feature = "cuda")]
            Runner::Pipeline(m) => m.reset(),
            #[cfg(feature = "cuda")]
            Runner::Q4(m) => m.reset(),
            #[cfg(feature = "cuda")]
            Runner::Dory(m) => m.reset(),
            #[cfg(feature = "cuda")]
            Runner::Q4Pipeline(m) => m.reset(),
            Runner::Candle { model, .. } => {
                match model {
                    CandleModel::Qwen35(m, c) => *c = m.new_cache(),
                    CandleModel::Llama(m, c) => *c = m.new_cache(),
                    CandleModel::Qwen4(m, c) => *c = m.new_cache(),
                    CandleModel::Dory(m, c) => *c = m.new_cache(),
                }
                Ok(())
            }
            Runner::Mock(m) => {
                m.reset();
                Ok(())
            }
            #[cfg(feature = "gpu")]
            Runner::Vk(m) => m.reset(),
            #[cfg(feature = "gpu")]
            Runner::VkQ4(m) => m.reset(),
            #[cfg(feature = "opengl")]
            Runner::Gl(m) => {
                m.reset();
                Ok(())
            }
        }
    }

    /// Feed tokens; return the greedy next token.
    pub fn feed(&mut self, ids: &[u32]) -> Result<u32> {
        match self {
            #[cfg(feature = "cuda")]
            Runner::Fast(m) => m.feed(ids),
            #[cfg(feature = "cuda")]
            Runner::Pipeline(m) => m.feed(ids),
            #[cfg(feature = "cuda")]
            Runner::Q4(m) => m.feed(ids),
            #[cfg(feature = "cuda")]
            Runner::Dory(m) => m.feed(ids),
            #[cfg(feature = "cuda")]
            Runner::Q4Pipeline(m) => m.feed(ids),
            Runner::Mock(m) => m.feed(ids),
            #[cfg(feature = "gpu")]
            Runner::Vk(m) => m.feed(ids),
            #[cfg(feature = "gpu")]
            Runner::VkQ4(m) => m.feed(ids),
            #[cfg(feature = "opengl")]
            Runner::Gl(m) => m.feed(ids),
            Runner::Candle { model, dev, last } => {
                let x = Tensor::new(ids, dev)?.unsqueeze(0)?;
                let l = match model {
                    CandleModel::Qwen35(m, c) => m.forward(&x, c, false)?,
                    CandleModel::Llama(m, c) => m.forward(&x, c)?,
                    CandleModel::Dory(m, c) => m.forward(&x.squeeze(0)?, c, false)?,
                    CandleModel::Qwen4(m, c) => {
                        let mut l = Vec::new();
                        for &t in ids {
                            l = m.step(t, c)?;
                        }
                        let n = l.len();
                        Tensor::from_vec(l, (1, 1, n), &Device::Cpu)?
                    }
                };
                let next = l.argmax(D::Minus1)?.flatten_all()?.to_vec1::<u32>()?[0];
                *last = Some(l);
                Ok(next)
            }
        }
    }

    /// `feed` of the one token a generation goes on with, however it was chosen. `--bit-split`
    /// drafts up to `most - 1` tokens ahead from it, picked by `choose` (None: greedy). What it
    /// picks changes the speed only.
    #[cfg_attr(not(feature = "cuda"), allow(unused_variables))]
    pub fn advance(&mut self, t: u32, most: usize, choose: Option<Choose>) -> Result<u32> {
        match self {
            #[cfg(feature = "cuda")]
            Runner::Fast(m) if m.is_split() => m.split_advance(t, most, choose),
            #[cfg(feature = "cuda")]
            Runner::Dory(m) if m.is_split() => m.split_advance(t, most, choose),
            _ => self.feed(&[t]),
        }
    }

    /// Continue greedy generation without uploading the token the device already chose.
    /// Bit-split keeps its bounded lookahead; externally sampled tokens must use `advance`.
    pub fn advance_greedy(&mut self, previous: u32, most: usize) -> Result<u32> {
        match self {
            #[cfg(feature = "cuda")]
            Runner::Fast(m) if m.is_split() => m.split_advance(previous, most, None),
            #[cfg(feature = "cuda")]
            Runner::Dory(m) if m.is_split() => m.split_advance(previous, most, None),
            _ => {
                let _ = most;
                self.next(previous)
            }
        }
    }

    /// How the drafts of `--bit-split` did (None: other modes).
    #[cfg(feature = "cuda")]
    pub fn split_stats(&self) -> Option<crate::fast::SplitStats> {
        match self {
            Runner::Fast(m) => m.split_stats(),
            Runner::Dory(m) => m.split_stats(),
            _ => None,
        }
    }

    /// Sequences the engine holds (`enable_lanes`).
    fn lanes(&self) -> usize {
        match self {
            #[cfg(feature = "cuda")]
            Runner::Fast(m) => m.lanes(),
            #[cfg(feature = "cuda")]
            Runner::Q4(m) => m.lanes(),
            #[cfg(feature = "cuda")]
            Runner::Dory(m) => m.lanes(),
            #[cfg(feature = "gpu")]
            Runner::Vk(m) => m.lanes(),
            #[cfg(feature = "gpu")]
            Runner::VkQ4(m) => m.lanes(),
            _ => 1,
        }
    }

    /// Continue from the token returned by the previous call.
    pub fn next(&mut self, prev: u32) -> Result<u32> {
        // The token on the device may be another lane's.
        if self.lanes() > 1 {
            return self.feed(&[prev]);
        }
        match self {
            #[cfg(feature = "cuda")]
            Runner::Fast(m) => m.step(None),
            #[cfg(feature = "cuda")]
            Runner::Q4(m) => m.step(None),
            #[cfg(feature = "cuda")]
            Runner::Dory(m) => m.step(None),
            #[cfg(feature = "gpu")]
            Runner::Vk(m) => m.step(),
            #[cfg(feature = "gpu")]
            Runner::VkQ4(m) => m.step(),
            #[cfg(feature = "opengl")]
            Runner::Gl(m) => m.step(),
            _ => self.feed(&[prev]),
        }
    }

    /// Set up `n` lanes: sequences with their own KV cache on one model. Before the first token.
    pub fn enable_lanes(&mut self, n: usize) -> Result<()> {
        match self {
            _ if n <= 1 => Ok(()),
            #[cfg(feature = "cuda")]
            Runner::Fast(m) => m.enable_lanes(n),
            #[cfg(feature = "cuda")]
            Runner::Dory(m) => m.enable_lanes(n),
            #[cfg(feature = "cuda")]
            Runner::Q4(m) => m.enable_lanes(n),
            #[cfg(feature = "gpu")]
            Runner::Vk(m) => m.enable_lanes(n),
            #[cfg(feature = "gpu")]
            Runner::VkQ4(m) => m.enable_lanes(n),
            Runner::Mock(m) => {
                m.enable_lanes(n);
                Ok(())
            }
            _ => anyhow::bail!("needs the CUDA, Vulkan or Metal engine on one GPU"),
        }
    }

    /// Make `lane` the one every other call works on.
    pub fn select(&mut self, lane: usize) -> Result<()> {
        match self {
            #[cfg(feature = "cuda")]
            Runner::Fast(m) => m.select(lane),
            #[cfg(feature = "cuda")]
            Runner::Dory(m) => m.select(lane),
            #[cfg(feature = "cuda")]
            Runner::Q4(m) => m.select(lane),
            #[cfg(feature = "gpu")]
            Runner::Vk(m) => m.select(lane),
            #[cfg(feature = "gpu")]
            Runner::VkQ4(m) => m.select(lane),
            Runner::Mock(m) => m.select(lane),
            _ => {
                anyhow::ensure!(lane == 0, "no lane {lane}");
                Ok(())
            }
        }
    }

    /// Feed one token to each of several lanes at once: each one's greedy next token, exactly
    /// as `select` and `feed` on the lanes one by one.
    pub fn batch_step(&mut self, feeds: &[(usize, u32)]) -> Result<Vec<u32>> {
        match self {
            #[cfg(feature = "cuda")]
            Runner::Fast(m) => m.batch_step(feeds),
            #[cfg(feature = "cuda")]
            Runner::Dory(m) => m.batch_step(feeds),
            #[cfg(feature = "cuda")]
            Runner::Q4(m) => m.batch_step(feeds),
            #[cfg(feature = "gpu")]
            Runner::Vk(m) => m.batch_step(feeds),
            #[cfg(feature = "gpu")]
            Runner::VkQ4(m) => m.batch_step(feeds),
            Runner::Mock(m) => m.batch_step(feeds),
            _ => {
                let _ = feeds;
                anyhow::bail!("batched decode not supported")
            }
        }
    }

    /// Does `batch_step` have the answer to `t` on `lane` at hand, without a launch? (`--bit-split`:
    /// tokens checked ahead.)
    pub fn batch_ready(&self, lane: usize, t: u32) -> bool {
        match self {
            #[cfg(feature = "cuda")]
            Runner::Fast(m) => m.batch_ready(lane, t),
            #[cfg(feature = "cuda")]
            Runner::Dory(m) => m.batch_ready(lane, t),
            _ => {
                let _ = (lane, t);
                false
            }
        }
    }

    /// A lane's logits after a `batch_step` with it.
    pub fn batch_logits(&self, lane: usize) -> Result<Vec<f32>> {
        match self {
            #[cfg(feature = "cuda")]
            Runner::Fast(m) => m.batch_logits(lane),
            #[cfg(feature = "cuda")]
            Runner::Dory(m) => m.batch_logits(lane),
            #[cfg(feature = "cuda")]
            Runner::Q4(m) => m.batch_logits(lane),
            #[cfg(feature = "gpu")]
            Runner::Vk(m) => m.batch_logits(lane),
            #[cfg(feature = "gpu")]
            Runner::VkQ4(m) => m.batch_logits(lane),
            Runner::Mock(m) => m.batch_logits(lane),
            _ => anyhow::bail!("batched decode not supported (lane {lane})"),
        }
    }

    /// `--kvz`: bytes of rows stored raw in the overflow pool now, all lanes (None: other caches).
    pub fn kvz_overflow_bytes(&self) -> Result<Option<usize>> {
        match self {
            #[cfg(feature = "cuda")]
            Runner::Fast(m) => m.kvz_overflow_bytes(),
            #[cfg(feature = "cuda")]
            Runner::Q4(m) => m.kvz_overflow_bytes(),
            #[cfg(feature = "gpu")]
            Runner::Vk(m) => m.kvz_overflow_bytes(),
            #[cfg(feature = "gpu")]
            Runner::VkQ4(m) => m.kvz_overflow_bytes(),
            _ => Ok(None),
        }
    }

    /// Tokens one speculative `verify` checks (0: not supported by this engine / model).
    pub fn spec_tokens(&mut self) -> usize {
        match self {
            Runner::Mock(_) => 4,
            #[cfg(feature = "cuda")]
            Runner::Fast(m) => m.spec_tokens(),
            #[cfg(feature = "cuda")]
            Runner::Pipeline(m) => m.spec_tokens(),
            #[cfg(feature = "cuda")]
            Runner::Q4(m) => m.spec_tokens(),
            #[cfg(feature = "cuda")]
            Runner::Q4Pipeline(m) => m.spec_tokens(),
            #[cfg(feature = "gpu")]
            Runner::Vk(m) => m.spec_tokens(),
            #[cfg(feature = "gpu")]
            Runner::VkQ4(m) => m.spec_tokens(),
            _ => 0,
        }
    }

    /// Whether `mtp_drafts` drafts (an MTP head is loaded: `--mtp`).
    pub fn has_mtp(&self) -> bool {
        match self {
            #[cfg(feature = "cuda")]
            Runner::Fast(m) => m.has_mtp(),
            #[cfg(feature = "cuda")]
            Runner::Pipeline(m) => m.has_mtp(),
            _ => false,
        }
    }

    /// Whether `dflash_drafts` drafts (a DFlash draft model is loaded: `--dflash`).
    pub fn has_dflash(&self) -> bool {
        match self {
            #[cfg(feature = "cuda")]
            Runner::Fast(m) => m.dflash().is_some(),
            #[cfg(feature = "cuda")]
            Runner::Pipeline(m) => m.has_dflash(),
            #[cfg(feature = "cuda")]
            Runner::Q4(m) => m.dflash().is_some(),
            #[cfg(feature = "gpu")]
            Runner::Vk(m) => m.has_dflash(),
            #[cfg(feature = "gpu")]
            Runner::VkQ4(m) => m.has_dflash(),
            _ => false,
        }
    }

    /// Whether `assist_drafts` drafts (a Gemma 4 assistant is loaded: `--assistant`).
    pub fn has_assistant(&self) -> bool {
        match self {
            #[cfg(feature = "cuda")]
            Runner::Fast(m) => m.has_assistant(),
            _ => false,
        }
    }

    /// Whether `verify` of a single draft is cheaper than a full one (with the assistant).
    pub fn has_pair_verify(&self) -> bool {
        match self {
            #[cfg(feature = "cuda")]
            Runner::Fast(m) => m.has_pair_verify(),
            _ => false,
        }
    }

    /// Drafts `from .. n` after `prev` from the Gemma 4 assistant, with their probabilities (empty
    /// without one). `from` > 0 goes on after the last call's drafts.
    pub fn assist_drafts(&mut self, prev: u32, from: usize, n: usize) -> Result<Vec<(u32, f32)>> {
        match self {
            #[cfg(feature = "cuda")]
            Runner::Fast(m) => m.assist_drafts(prev, from, n),
            _ => {
                let _ = (prev, from, n);
                Ok(Vec::new())
            }
        }
    }

    /// Draft tokens after `prev` from the DFlash draft model (empty without one).
    pub fn dflash_drafts(&mut self, prev: u32) -> Result<Vec<u32>> {
        match self {
            #[cfg(feature = "cuda")]
            Runner::Fast(m) => m.dflash_drafts(prev),
            #[cfg(feature = "cuda")]
            Runner::Pipeline(m) => m.root().dflash_drafts(prev),
            #[cfg(feature = "cuda")]
            Runner::Q4(m) => m.dflash_drafts(prev),
            #[cfg(feature = "gpu")]
            Runner::Vk(m) => m.dflash_drafts(prev),
            #[cfg(feature = "gpu")]
            Runner::VkQ4(m) => m.dflash_drafts(prev),
            _ => {
                let _ = prev;
                Ok(Vec::new())
            }
        }
    }

    /// The MTP draft after `prev` (None: the greedy token) that the last step left, and its
    /// probability; none when it follows another token.
    pub fn mtp_first(&mut self, prev: Option<u32>) -> Result<Option<(u32, f32)>> {
        match self {
            #[cfg(feature = "cuda")]
            Runner::Fast(m) => m.mtp_first(prev),
            #[cfg(feature = "cuda")]
            Runner::Pipeline(m) if m.has_mtp() => m.root().mtp_first(prev),
            _ => {
                let _ = prev;
                Ok(None)
            }
        }
    }

    /// Draft tokens from the model's MTP head (empty without one).
    pub fn mtp_drafts(&mut self, n: usize) -> Result<Vec<u32>> {
        self.mtp_drafts_after(None, n)
    }

    /// `mtp_drafts` after `prev`, which need not be the greedy token (None: it is).
    pub fn mtp_drafts_after(&mut self, prev: Option<u32>, n: usize) -> Result<Vec<u32>> {
        match self {
            #[cfg(feature = "cuda")]
            Runner::Fast(m) if m.has_mtp() => m.mtp_drafts_after(prev, n),
            #[cfg(feature = "cuda")]
            Runner::Pipeline(m) if m.has_mtp() => m.root().mtp_drafts_after(prev, n),
            _ => {
                let _ = (prev, n);
                Ok(Vec::new())
            }
        }
    }

    /// Speculative step after `prev` with guessed continuations `drafts`: the greedy tokens
    /// (at least one), exactly as repeated `next` calls would produce them.
    pub fn verify(&mut self, prev: u32, drafts: &[u32]) -> Result<Vec<u32>> {
        self.verify_with(prev, drafts, None)
    }

    /// `verify` with the tokens picked by `choose` from the logits after each one fed (None:
    /// greedy): what repeated `feed` and `choose` calls would give. `choose` is called in order,
    /// once per token returned. `logits` is not updated.
    pub fn verify_with(&mut self, prev: u32, drafts: &[u32], choose: Option<Choose>) -> Result<Vec<u32>> {
        match self {
            Runner::Mock(m) => m.verify_with(prev, drafts, choose),
            #[cfg(feature = "cuda")]
            Runner::Fast(m) => m.verify_with(prev, drafts, choose),
            #[cfg(feature = "cuda")]
            Runner::Pipeline(m) => m.verify_with(prev, drafts, choose),
            #[cfg(feature = "cuda")]
            Runner::Q4(m) => m.verify_with(prev, drafts, choose),
            #[cfg(feature = "cuda")]
            Runner::Q4Pipeline(m) => m.verify_with(prev, drafts, choose),
            #[cfg(feature = "gpu")]
            Runner::Vk(m) => m.verify_with(prev, drafts, choose),
            #[cfg(feature = "gpu")]
            Runner::VkQ4(m) => m.verify_with(prev, drafts, choose),
            _ => {
                let _ = drafts;
                let mut n = self.next(prev)?;
                if let Some(choose) = choose {
                    n = choose(&mut self.logits()?).unwrap_or(n);
                }
                Ok(vec![n])
            }
        }
    }

    pub fn logits(&self) -> Result<Vec<f32>> {
        match self {
            #[cfg(feature = "cuda")]
            Runner::Fast(m) => m.logits(),
            #[cfg(feature = "cuda")]
            Runner::Pipeline(m) => m.logits(),
            #[cfg(feature = "cuda")]
            Runner::Q4(m) => m.logits(),
            #[cfg(feature = "cuda")]
            Runner::Dory(m) => m.logits(),
            #[cfg(feature = "cuda")]
            Runner::Q4Pipeline(m) => m.logits(),
            Runner::Candle { last, .. } => Ok(last.as_ref().context("no step yet")?.flatten_all()?.to_vec1::<f32>()?),
            Runner::Mock(m) => Ok(m.logits()),
            #[cfg(feature = "gpu")]
            Runner::Vk(m) => m.logits(),
            #[cfg(feature = "gpu")]
            Runner::VkQ4(m) => m.logits(),
            #[cfg(feature = "opengl")]
            Runner::Gl(m) => m.logits(),
        }
    }

    pub fn sync(&self) -> Result<()> {
        match self {
            #[cfg(feature = "cuda")]
            Runner::Fast(m) => m.synchronize(),
            #[cfg(feature = "cuda")]
            Runner::Pipeline(m) => m.synchronize(),
            #[cfg(feature = "cuda")]
            Runner::Q4(m) => m.synchronize(),
            #[cfg(feature = "cuda")]
            Runner::Dory(m) => m.synchronize(),
            #[cfg(feature = "cuda")]
            Runner::Q4Pipeline(m) => m.synchronize(),
            Runner::Candle { dev, .. } => Ok(dev.synchronize()?),
            Runner::Mock(_) => Ok(()),
            #[cfg(feature = "gpu")]
            Runner::Vk(_) | Runner::VkQ4(_) => Ok(()),
            #[cfg(feature = "opengl")]
            Runner::Gl(m) => {
                m.sync();
                Ok(())
            }
        }
    }

    /// Whether `save` / `restore` work.
    pub fn can_snapshot(&self) -> bool {
        #[cfg(feature = "cuda")]
        if let Runner::Fast(m) = self {
            return m.can_snapshot();
        }
        #[cfg(feature = "cuda")]
        if let Runner::Pipeline(m) = self {
            return m.can_snapshot();
        }
        #[cfg(feature = "cuda")]
        if let Runner::Q4(_) | Runner::Q4Pipeline(_) | Runner::Dory(_) = self {
            return true;
        }
        #[cfg(feature = "gpu")]
        if let Runner::Vk(_) | Runner::VkQ4(_) = self {
            return true;
        }
        #[cfg(feature = "opengl")]
        if let Runner::Gl(_) = self {
            return true;
        }
        matches!(self, Runner::Mock(_))
    }

    /// Whether `rewind` works.
    pub fn can_rewind(&self) -> bool {
        #[cfg(feature = "cuda")]
        if let Runner::Fast(m) = self {
            return m.can_rewind();
        }
        #[cfg(feature = "cuda")]
        if let Runner::Pipeline(m) = self {
            return m.can_rewind();
        }
        #[cfg(feature = "gpu")]
        if let Runner::Vk(m) = self {
            return m.can_rewind();
        }
        #[cfg(feature = "opengl")]
        if let Runner::Gl(_) = self {
            return true;
        }
        matches!(self, Runner::Mock(_))
    }

    /// The first position of `lane` that `rewind` can go back to (0: any), if `can_rewind`: KV
    /// rings (attention windows) drop old rows.
    #[cfg_attr(not(feature = "cuda"), allow(unused_variables))]
    pub fn rewind_floor(&self, lane: usize) -> usize {
        #[cfg(feature = "cuda")]
        if let Runner::Fast(m) = self {
            return m.rewind_floor(lane);
        }
        0
    }

    /// Tokens `rewind` can always go back (None: any number), if `can_rewind`.
    pub fn rewind_reach(&self) -> Option<usize> {
        #[cfg(feature = "cuda")]
        if let Runner::Fast(m) = self {
            return m.rewind_reach();
        }
        None
    }

    pub fn rewind(&mut self, p: usize) -> Result<()> {
        match self {
            #[cfg(feature = "cuda")]
            Runner::Fast(m) => m.rewind(p),
            #[cfg(feature = "cuda")]
            Runner::Pipeline(m) => m.rewind(p),
            Runner::Mock(m) => m.rewind(p),
            #[cfg(feature = "gpu")]
            Runner::Vk(m) => m.rewind(p),
            #[cfg(feature = "opengl")]
            Runner::Gl(m) => m.rewind(p),
            _ => anyhow::bail!("rewind not supported"),
        }
    }

    pub fn save(&mut self) -> Result<Snapshot> {
        match self {
            #[cfg(feature = "cuda")]
            Runner::Fast(m) => m.save(),
            #[cfg(feature = "cuda")]
            Runner::Pipeline(m) => m.save(),
            #[cfg(feature = "cuda")]
            Runner::Q4(m) => m.save(),
            #[cfg(feature = "cuda")]
            Runner::Q4Pipeline(m) => m.save(),
            #[cfg(feature = "cuda")]
            Runner::Dory(m) => m.save(),
            Runner::Mock(m) => Ok(Snapshot::of_tokens(m.tokens().to_vec())),
            #[cfg(feature = "gpu")]
            Runner::Vk(m) => m.save(),
            #[cfg(feature = "gpu")]
            Runner::VkQ4(m) => m.save(),
            #[cfg(feature = "opengl")]
            Runner::Gl(m) => m.save(),
            _ => anyhow::bail!("snapshots not supported"),
        }
    }

    pub fn restore(&mut self, s: &Snapshot) -> Result<()> {
        match self {
            #[cfg(feature = "cuda")]
            Runner::Fast(m) => m.restore(s),
            #[cfg(feature = "cuda")]
            Runner::Pipeline(m) => m.restore(s),
            #[cfg(feature = "cuda")]
            Runner::Q4(m) => m.restore(s),
            #[cfg(feature = "cuda")]
            Runner::Q4Pipeline(m) => m.restore(s),
            #[cfg(feature = "cuda")]
            Runner::Dory(m) => m.restore(s),
            Runner::Mock(m) => m.restore(s.tokens()),
            #[cfg(feature = "gpu")]
            Runner::Vk(m) => m.restore(s),
            #[cfg(feature = "gpu")]
            Runner::VkQ4(m) => m.restore(s),
            #[cfg(feature = "opengl")]
            Runner::Gl(m) => m.restore(s),
            _ => anyhow::bail!("snapshots not supported"),
        }
    }

    /// GPU memory of the weights, where the engine reports it.
    pub fn weight_bytes(&self) -> Option<usize> {
        match self {
            #[cfg(feature = "cuda")]
            Runner::Fast(m) => Some(m.weight_bytes()),
            #[cfg(feature = "cuda")]
            Runner::Dory(m) => Some(m.weight_bytes()),
            #[cfg(feature = "gpu")]
            Runner::Vk(m) => Some(m.weight_bytes()),
            #[cfg(feature = "opengl")]
            Runner::Gl(m) => Some(m.weight_bytes()),
            _ => None,
        }
    }

    /// Tokens to feed at once of a long prompt, between which a server can look at its other
    /// requests: more where one pass over the experts serves them all (Qwen4 from the SSD).
    pub fn prompt_chunk(&self) -> usize {
        #[cfg(feature = "cuda")]
        if let Runner::Q4(m) = self {
            return m.prompt_chunk();
        }
        512
    }

    /// Maximum number of positions (the KV cache length; unbounded for candle).
    pub fn context(&self) -> usize {
        match self {
            #[cfg(feature = "cuda")]
            Runner::Fast(m) => m.context(),
            #[cfg(feature = "cuda")]
            Runner::Pipeline(m) => m.context(),
            #[cfg(feature = "cuda")]
            Runner::Q4(m) => m.context(),
            #[cfg(feature = "cuda")]
            Runner::Dory(m) => m.context(),
            #[cfg(feature = "cuda")]
            Runner::Q4Pipeline(m) => m.context(),
            Runner::Candle { .. } => usize::MAX,
            Runner::Mock(m) => m.context(),
            #[cfg(feature = "gpu")]
            Runner::Vk(m) => m.context(),
            #[cfg(feature = "gpu")]
            Runner::VkQ4(m) => m.context(),
            #[cfg(feature = "opengl")]
            Runner::Gl(m) => m.context(),
        }
    }
}
