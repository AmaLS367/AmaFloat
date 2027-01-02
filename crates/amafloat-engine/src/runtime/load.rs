//! Engine selection, compatibility checks, draft loading, and model construction.
use super::*;

/// A DFlash draft model read from `--dflash`, before it goes to the GPU.
#[cfg(any(feature = "cuda", feature = "gpu"))]
struct Draft {
    dir: PathBuf,
    cfg: crate::dflash_config::DflashConfig,
    weights: HashMap<String, loader::RawTensor>,
}

#[cfg(any(feature = "cuda", feature = "gpu"))]
impl Draft {
    fn load(dir: &Path) -> Result<Self> {
        let cfg = crate::dflash_config::DflashConfig::from_file(&dir.join("config.json"))?;
        // .amaf files of the draft model when the directory has them, else its safetensors.
        let dir_buf = dir.to_path_buf();
        let files = expand_weights(std::slice::from_ref(&dir_buf)).or_else(|_| amafloat_core::safetensors::find_files(dir))?;
        let weights = loader::load_raw(&files, "")?;
        Ok(Self { dir: dir_buf, cfg, weights })
    }

    /// VRAM to keep free for it with a context of `ctx`: weights, KV caches, attention partials
    /// (per 256 keys), other scratch. (The embedding and the lm_head are the target's, the
    /// selector's codebooks in host memory.)
    fn bytes(&self, ctx: usize) -> usize {
        let c = &self.cfg;
        let w: usize = self.weights.iter().filter(|(n, _)| !n.contains("codebook")).map(|(_, t)| 2 * t.shape.iter().product::<usize>()).sum();
        let kv = 4 * c.layers * c.kv_heads * c.head_dim * (ctx + c.block);
        w + kv + 4 * c.heads * c.block * (c.head_dim + 2) * (ctx + c.block).div_ceil(256) + (128 << 20)
    }

    fn loaded(&self) -> String {
        format!("dflash: {} ({} layers, block {})", self.dir.display(), self.cfg.layers, self.cfg.block)
    }
}

/// Load the model described by `a`, printing what went where.
pub fn load(a: &EngineArgs) -> Result<Loaded> {
    let backend = a.backend.unwrap_or_else(Backend::default_for_build);
    let fast = a.engine == Engine::Fast;
    anyhow::ensure!(
        !fast || backend != Backend::Cuda || cfg!(feature = "cuda"),
        "this build has no CUDA (built without the `cuda` feature): --backend vulkan / metal / opengl, or --engine mock / candle on --cpu"
    );
    anyhow::ensure!(!fast || backend != Backend::Vulkan || cfg!(feature = "vulkan"), "this build has no Vulkan engine (built without the `vulkan` feature)");
    anyhow::ensure!(
        !fast || backend != Backend::Metal || cfg!(any(all(feature = "metal", target_vendor = "apple"), feature = "metal-emu")),
        "this build has no Metal engine (needs macOS and the `metal` feature, or `metal-emu`)"
    );
    anyhow::ensure!(!fast || backend != Backend::Opengl || cfg!(feature = "opengl"), "this build has no OpenGL engine (built without the `opengl` feature)");
    if fast && backend == Backend::Opengl {
        for (on, flag) in [(a.hz, "--hz"), (a.kvz, "--kvz"), (a.mtp, "--mtp"), (a.dflash.is_some(), "--dflash")] {
            anyhow::ensure!(!on, "--backend opengl: {flag} is not supported");
        }
    }
    #[cfg(feature = "gpu")]
    let api = match backend {
        Backend::Metal => amafloat_gpu::device::Api::Metal,
        _ => amafloat_gpu::device::Api::Vulkan,
    };
    anyhow::ensure!(a.dflash.is_none() || backend != Backend::Metal, "--dflash: CUDA and Vulkan only");
    if !a.gpus.is_empty() {
        anyhow::ensure!(fast && backend == Backend::Cuda && !a.no_mega && !a.cpu, "--gpus requires the fast CUDA megakernel");
        anyhow::ensure!(!(a.mtp || a.dflash.is_some()) || !a.kvz, "draft models do not support --kvz");
        validate_gpus(&a.gpus)?;
    }
    #[cfg_attr(not(feature = "cuda"), allow(unused_variables, unused_mut))]
    let mut offload = a.offload.parse()?;
    if let Some(o) = &offload {
        anyhow::ensure!(fast && backend == Backend::Cuda && !a.no_mega, "--offload needs the fast CUDA megakernel");
        anyhow::ensure!(a.gpus.is_empty() && a.variants.is_empty(), "--offload: not with --gpus or --variant");
        anyhow::ensure!(
            o.mode == crate::offload::OffloadMode::Pcie || (!a.mtp && a.dflash.is_none() && o.lanes <= 1),
            "--offload-mode cpu / cpu-hz: not with --mtp, --dflash or --parallel (use pcie)"
        );
    }
    if a.assistant.is_some() {
        anyhow::ensure!(fast && backend == Backend::Cuda && !a.no_mega, "--assistant needs the fast CUDA megakernel");
        for (on, flag) in [
            (a.kvz, "--kvz"),
            (!a.gpus.is_empty(), "--gpus"),
            (!a.variants.is_empty(), "--variant"),
            (a.mtp, "--mtp"),
            (a.dflash.is_some(), "--dflash"),
            (a.bit_split.bit_split.is_some(), "--bit-split"),
        ] {
            anyhow::ensure!(!on, "--assistant: not with {flag}");
        }
    }
    let bit_split = a.bit_split.parse()?;
    if bit_split.is_some() {
        anyhow::ensure!(fast && backend == Backend::Cuda && !a.no_mega, "--bit-split needs the fast CUDA megakernel");
        for (on, flag) in [
            (a.hz, "--hz"),
            (a.kvz, "--kvz"),
            (offload.is_some(), "--offload"),
            (!a.gpus.is_empty(), "--gpus"),
            (!a.variants.is_empty(), "--variant"),
            (a.mtp, "--mtp"),
            (a.dflash.is_some(), "--dflash"),
        ] {
            anyhow::ensure!(!on, "--bit-split: not with {flag}");
        }
    }
    let variants = parse_variants(&a.variants)?;
    if !variants.is_empty() {
        anyhow::ensure!(fast && backend == Backend::Cuda && !a.no_mega, "--variant needs the fast CUDA megakernel");
        anyhow::ensure!(!a.kvz && !a.mtp && a.dflash.is_none() && a.gpus.is_empty(), "--variant: not with --kvz, --mtp, --dflash or --gpus");
    }
    let mut arch = Arch::from_dir(&a.model)?;
    anyhow::ensure!(
        offload.is_none() || !matches!(arch, Arch::Qwen4(_)),
        "--offload: dense models only; Qwen4 offloads its experts (--expert-vram, --expert-cache)"
    );
    if let Arch::Llama(c) = &mut arch {
        // Phi-3 longrope: short or long factors for this KV cache length.
        c.set_ctx(a.ctx.unwrap_or(crate::DEFAULT_CONTEXT));
    }
    anyhow::ensure!(
        bit_split.is_none() || !matches!(&arch, Arch::Qwen4(_)),
        "--bit-split: not for Qwen4: --expert-cache reads less over PCIe there (with --expert-vram for less VRAM)"
    );
    let tok = Tokenizer::from_file(a.model.join("tokenizer.json")).map_err(anyhow::Error::msg)?;
    let weights = if a.engine == Engine::Mock {
        Vec::new()
    } else if a.weights.is_empty() {
        amafloat_core::safetensors::find_files(&a.model)?
    } else {
        expand_weights(&a.weights)?
    };
    let prefix = arch.prefix();
    let edits = match &a.overlay {
        Some(dir) if a.engine != Engine::Mock => {
            anyhow::ensure!(a.variants.is_empty(), "--overlay: not with --variant");
            let e = loader::Edits::open(dir, &weights).context("--overlay")?;
            status!("{}", e.describe(prefix));
            Some(e)
        }
        _ => None,
    };
    let edits = edits.as_ref();
    let model_type = match &arch {
        Arch::Qwen35 { .. } => "qwen3_5".to_string(),
        Arch::Llama(c) => c.model_type.clone(),
        Arch::Qwen4(_) => "qwen4_moe".to_string(),
        Arch::Dory(_) => "dory2".to_string(),
    };
    let runner = match a.engine {
        #[cfg(feature = "opengl")]
        Engine::Fast if backend == Backend::Opengl => {
            let w = loader::load_edited(&weights, prefix, edits)?;
            let m = crate::glfast::GlModel::new(&arch, a.ctx, a.device, &w)?;
            let mib = |b: usize| b as f64 / (1 << 20) as f64;
            status!("OpenGL: {}, weights {:.1} MiB, context {}, KV cache {:.1} MiB", m.device_name(), mib(m.weight_bytes()), m.context(), mib(m.kv_bytes()));
            Runner::Gl(Box::new(m))
        }
        #[cfg(feature = "gpu")]
        Engine::Fast if backend != Backend::Cuda && matches!(arch, Arch::Qwen4(_)) => {
            let Arch::Qwen4(cfg) = &arch else { unreachable!() };
            let mut w = loader::load_edited(&weights, prefix, edits)?;
            let draft = match &a.dflash {
                Some(dir) => {
                    anyhow::ensure!(!a.kvz && !a.mtp, "--dflash: without --kvz / --mtp");
                    Some(Draft::load(dir)?)
                }
                None => None,
            };
            let mut m = VkQ4::new(
                cfg,
                a.hz,
                a.kvz,
                a.kv_host,
                a.expert_cache,
                a.ctx.unwrap_or(4096),
                api,
                a.device,
                std::mem::take(&mut w),
                a.expert_vram.map(|m| m << 20),
                // Device memory the drafter and the lanes will take.
                (a.reserve << 20)
                    + draft.as_ref().map_or(0, |d| d.bytes(a.ctx.unwrap_or(4096)))
                    + VkQ4::lanes_bytes(cfg, a.ctx.unwrap_or(4096), a.kv_host, a.kvz, a.offload.lanes),
            )?;
            if let Some(d) = draft {
                m.enable_capture(&d.cfg.target_layer_ids)?;
                let loaded = d.loaded();
                m.attach_dflash(d.cfg, &d.weights)?;
                status!("{loaded}");
            }
            let (d, h) = m.mem_bytes();
            let (nops, nsteps) = m.graph_info();
            let mib = |b: usize| b as f64 / (1 << 20) as f64;
            status!(
                "{} qwen4: {}, {:.0} MiB device + {:.0} MiB host-visible memory; experts {:.0} MiB device{} + {:.0} MiB host; {nops} ops ({nsteps} dispatches per token), context {}{}{}",
                api.name(),
                m.device_name(),
                mib(d),
                mib(h),
                mib(m.experts_dev),
                if a.expert_cache { " (cache)" } else { "" },
                mib(m.experts_host),
                m.context(),
                if a.kv_host { ", KV cache in host memory" } else { "" },
                if a.kvz { ", KVZ" } else { "" }
            );
            Runner::VkQ4(Box::new(m))
        }
        #[cfg(feature = "gpu")]
        Engine::Fast if backend != Backend::Cuda => {
            let w = loader::load_edited(&weights, prefix, edits)?;
            let draft = match &a.dflash {
                Some(dir) => {
                    anyhow::ensure!(!a.kvz && !a.mtp, "--dflash: without --kvz / --mtp");
                    anyhow::ensure!(matches!(arch, Arch::Llama(_)), "--dflash on {}: Llama-like and Muse Glimmer target models only", api.name());
                    Some(Draft::load(dir)?)
                }
                None => None,
            };
            let mut m = VkModel::new(&arch, a.hz, a.kvz, a.ctx, api, a.device, &w)?;
            drop(w);
            if let Some(d) = draft {
                m.enable_capture(&d.cfg.target_layer_ids)?;
                let loaded = d.loaded();
                m.attach_dflash(d.cfg, &d.weights)?;
                status!("{loaded}");
            }
            let (nops, nsteps) = m.graph_info();
            status!(
                "{}: {}, GEMV weights {:.1} MiB{}, {nops} ops ({nsteps} dispatches per token), context {}, KV cache {:.1} MiB{}",
                api.name(),
                m.device_name(),
                m.weight_bytes() as f64 / (1 << 20) as f64,
                if a.hz { " (Huffman)" } else { "" },
                m.context(),
                m.kv_bytes() as f64 / (1 << 20) as f64,
                if a.kvz { " (KVZ)" } else { "" }
            );
            // The driver moves what does not fit into host RAM without an error.
            if let Some((used, budget)) = m.device_budget()
                && used > budget
            {
                crate::runtime::note!(
                    "warning: Vulkan allocations exceed the VRAM budget ({} of {} MiB): expect much slower decode; lower --ctx{}",
                    used >> 20,
                    budget >> 20,
                    if a.hz { "" } else { " or use --hz" }
                );
            }
            Runner::Vk(Box::new(m))
        }
        #[cfg(feature = "cuda")]
        Engine::Fast if matches!(arch, Arch::Qwen4(_)) => {
            let Arch::Qwen4(cfg) = &arch else { unreachable!() };
            let em = a.expert_vram.map_or(ExpertMem::Auto { reserve: a.reserve << 20 }, |m| ExpertMem::Vram(m << 20));
            let w = loader::load_edited(&weights, prefix, edits)?;
            anyhow::ensure!(!a.mtp, "--mtp: Qwen3.5 only");
            if !a.gpus.is_empty() {
                anyhow::ensure!(a.dflash.is_none(), "--dflash: Qwen4 on one GPU only");
                Runner::Q4Pipeline(crate::fast_q4::Q4Pipeline::new(
                    cfg,
                    a.hz,
                    a.ctx.unwrap_or(4096),
                    w,
                    em,
                    a.expert_cache,
                    a.kv_host,
                    a.kvz,
                    &a.gpus,
                    &a.gpu_layers,
                )?)
            } else {
                // Read first: the experts leave room for it.
                let draft = match &a.dflash {
                    Some(dir) => Some(Draft::load(dir)?),
                    None => None,
                };
                let lanes = Q4Fast::lanes_bytes(cfg, a.ctx.unwrap_or(4096), a.kv_host, a.kvz, a.offload.lanes);
                let extra = draft.as_ref().map_or(0, |d| d.bytes(a.ctx.unwrap_or(4096))) + lanes;
                let em = match em {
                    ExpertMem::Auto { reserve } => ExpertMem::Auto { reserve: reserve + extra },
                    ExpertMem::Vram(b) => ExpertMem::Vram(b),
                };
                let mut m = Q4Fast::new(cfg, a.hz, a.ctx.unwrap_or(4096), w, em, a.expert_cache, a.kv_host, a.kvz)?;
                if let Some(draft) = draft {
                    m.cuda().0.bind_to_thread()?;
                    let loaded = draft.loaded();
                    m.attach_dflash(draft.cfg, &draft.weights)?;
                    status!("{loaded}");
                }
                let (d, h) = m.mem_bytes();
                let mib = |b: usize| b as f64 / (1 << 20) as f64;
                status!(
                    "qwen4 megakernel: {:.0} MiB VRAM, {:.0} MiB host RAM; experts {:.0} MiB VRAM + {:.0} MiB RAM; context {}",
                    mib(d),
                    mib(h),
                    mib(m.experts_dev),
                    mib(m.experts_host),
                    m.context()
                );
                Runner::Q4(Box::new(m))
            }
        }
        #[cfg(feature = "cuda")]
        Engine::Fast if matches!(arch, Arch::Dory(_)) => {
            let Arch::Dory(cfg) = &arch else { unreachable!() };
            anyhow::ensure!(
                !a.no_mega && !a.kvz && !a.mtp && a.dflash.is_none() && a.gpus.is_empty() && variants.is_empty() && offload.is_none(),
                "dory2: not with --no-mega, --kvz, --mtp, --dflash, --gpus, --offload or --variant yet"
            );
            let m = crate::fast::dory::DoryFast::new(
                cfg,
                a.hz,
                a.ctx.unwrap_or(crate::DEFAULT_CONTEXT),
                &loader::load_edited(&weights, prefix, edits)?,
                bit_split,
            )?;
            let (grid, nops) = m.mega_info();
            let mib = |b: usize| b as f64 / (1 << 20) as f64;
            status!("GEMV weights in VRAM: {:.1} MiB", mib(m.weight_bytes()));
            status!(
                "dory2 megakernel: {grid} blocks, {nops} ops, {} loops, context {}, caches {:.1} MiB",
                cfg.n_recurrent_loops,
                m.context(),
                mib(m.cache_bytes())
            );
            if let Some(o) = bit_split {
                let (host, buf) = m.split_bytes();
                status!(
                    "bit split: {} in VRAM, {:.1} MiB in host RAM, {:.1} MiB of check buffers in VRAM, {} drafts per check",
                    o.mode,
                    mib(host),
                    mib(buf),
                    o.draft
                );
            }
            Runner::Dory(Box::new(m))
        }
        #[cfg(feature = "cuda")]
        Engine::Fast => {
            let mut w = loader::load_edited(&weights, prefix, edits)?;
            if a.mtp {
                anyhow::ensure!(matches!(arch, Arch::Qwen35 { .. }) && !a.kvz, "--mtp: Qwen3.5 without --kvz only");
                let m = loader::load_edited(&weights, "mtp.", edits)?;
                anyhow::ensure!(m.contains_key("mtp.fc.weight"), "--mtp: the weights have no mtp.* tensors");
                w.extend(m);
            }
            anyhow::ensure!(!a.mtp || !a.no_mega, "--mtp needs the megakernel");
            let dflash = match &a.dflash {
                Some(dir) => {
                    anyhow::ensure!(!a.no_mega && !a.kvz && !a.mtp, "--dflash needs the megakernel, without --kvz / --mtp");
                    let Arch::Llama(c) = &arch else { anyhow::bail!("--dflash: Llama-like, Muse Glimmer and Qwen4 target models only") };
                    let muse = c.family == llama::Family::Muse;
                    anyhow::ensure!(!muse || a.gpus.is_empty(), "--dflash: Muse Glimmer on one GPU only");
                    Some(Draft::load(dir)?)
                }
                None => None,
            };
            let capture = dflash.as_ref().map_or(&[][..], |d| d.cfg.target_layer_ids.as_slice());
            let mut runner = if !a.gpus.is_empty() {
                Runner::Pipeline(crate::fast::Pipeline::new(&arch, a.hz, a.kvz, a.ctx, &w, &a.gpus, &a.gpu_layers, capture)?)
            } else {
                if let Some(o) = &mut offload {
                    o.extra = dflash.as_ref().map_or(0, |d| d.bytes(a.ctx.unwrap_or(4096)));
                }
                let mut m = match bit_split {
                    Some(o) => FastModel::new_split(&arch, a.ctx, &w, o.mode)?,
                    None => FastModel::new_offload(&arch, a.hz, a.kvz, a.ctx, &w, offload)?,
                };
                if !capture.is_empty() {
                    m.enable_capture(capture)?;
                }
                let host = m.offloaded();
                let mib = |b: usize| b as f64 / (1 << 20) as f64;
                status!("GEMV weights in VRAM: {:.1} MiB", mib(m.weight_bytes() - host.map_or(0, |h| h.1)));
                if let (Some(o), Some((first, bytes))) = (offload, host) {
                    status!("offload ({:?}): layers {first}.. in host RAM, {:.1} MiB", o.mode, mib(bytes));
                } else if offload.is_some() {
                    status!("offload: every layer fits in VRAM");
                }
                anyhow::ensure!(!a.kvz || (!a.no_mega && !m.is_u8()), "--kvz needs the megakernel (BF16 or --hz weights)");
                if !a.no_mega && !m.is_u8() {
                    // AMAF_MEGA_PTX: load an alternative megakernel build (A/B benchmarks).
                    let alt = std::env::var("AMAF_MEGA_PTX").ok().map(std::fs::read_to_string).transpose()?;
                    m.enable_mega(alt.as_deref())?;
                    if let Some(o) = bit_split {
                        m.enable_split(o)?;
                        status!(
                            "bit split: {} in VRAM, {:.1} MiB in host RAM, {:.1} MiB of check buffers in VRAM, {} drafts per check",
                            o.mode,
                            mib(m.split_host_bytes()),
                            mib(m.split_buffer_bytes()),
                            o.draft
                        );
                    }
                    let (g, n) = m.mega_info().unwrap();
                    status!(
                        "megakernel: {g} blocks, {n} ops, context {}, KV cache {:.1} MiB{}",
                        m.context(),
                        m.kv_bytes() as f64 / (1 << 20) as f64,
                        if a.kvz { " (KVZ)" } else { "" }
                    );
                } else if a.hz && !m.is_u8() {
                    anyhow::bail!("--hz on BF16 needs the megakernel");
                } else if matches!(arch, Arch::Llama(_)) {
                    anyhow::bail!("Llama-like models run only in the megakernel (BF16 weights)");
                }
                for (name, path) in &variants {
                    let files = if path.is_dir() {
                        amafloat_core::safetensors::find_files(path).or_else(|_| expand_weights(std::slice::from_ref(path)))?
                    } else {
                        vec![path.clone()]
                    };
                    let changed = loader::changed_tensors(&files, prefix, &w).with_context(|| format!("--variant {name}"))?;
                    let before = m.weight_bytes();
                    m.add_variant(&w, &changed).with_context(|| format!("--variant {name}"))?;
                    let mib = (m.weight_bytes() - before) as f64 / (1 << 20) as f64;
                    status!("variant {name}: {} tensors differ, +{mib:.1} MiB VRAM", changed.len());
                }
                Runner::Fast(Box::new(m))
            };
            if let Some(dir) = &a.assistant {
                let Runner::Fast(m) = &mut runner else { anyhow::bail!("--assistant: Gemma 4 on one GPU only") };
                m.attach_assistant(dir).context("--assistant")?;
                status!("assistant: {}", dir.display());
            }
            if let Some(draft) = dflash {
                let m = match &mut runner {
                    Runner::Fast(m) => m.as_mut(),
                    Runner::Pipeline(p) => p.root(),
                    _ => unreachable!(),
                };
                m.cuda().0.bind_to_thread()?;
                let loaded = draft.loaded();
                // Several GPUs: an untied lm_head is on the last one, the drafter on the first.
                let head = if m.needs_head() { Some(w.get("lm_head.weight").context("--dflash: the model has no lm_head.weight")?.bf16()?) } else { None };
                m.attach_dflash(draft.cfg, &draft.weights, head.as_deref())?;
                status!("{loaded}");
            }
            runner
        }
        #[cfg(not(feature = "cuda"))]
        Engine::Fast => unreachable!("checked above"),
        Engine::Mock => {
            let eos = eos_ids(&tok, &a.model).first().copied().context("mock: no end-of-sequence token in the tokenizer")?;
            status!("mock engine: no weights, replies with <<reply>>...<</reply>> from the prompt");
            Runner::Mock(Box::new(MockModel::new(tok.clone(), eos, a.ctx.unwrap_or(4096))))
        }
        Engine::Candle => {
            let dev = if a.cpu || matches!(arch, Arch::Qwen4(_)) { Device::Cpu } else { Device::new_cuda(0)? };
            let model = match &arch {
                Arch::Qwen4(cfg) => {
                    let m = qwen4::Model::new(cfg.clone(), loader::load_edited(&weights, prefix, edits)?)?;
                    let c = m.new_cache();
                    CandleModel::Qwen4(Box::new(m), c)
                }
                Arch::Qwen35 { cfg, tied } => {
                    let m = qwen35::Model::new(cfg.clone(), *tied, loader::load_with(&weights, prefix, edits, &dev)?)?;
                    let c = m.new_cache();
                    CandleModel::Qwen35(m, c)
                }
                Arch::Llama(cfg) => {
                    let m = llama::Model::new(cfg.clone(), loader::load_with(&weights, prefix, edits, &dev)?, &dev)?;
                    let c = m.new_cache();
                    CandleModel::Llama(m, c)
                }
                Arch::Dory(cfg) => {
                    let m = dory::load(cfg.clone(), &weights, edits, &dev)?;
                    let c = m.new_cache();
                    CandleModel::Dory(Box::new(m), c)
                }
            };
            Runner::Candle { model, dev, last: None }
        }
    };
    Ok(Loaded { runner, tok, arch, model_type, weights, variants: variants.into_iter().map(|v| v.0).collect() })
}
