//! Layers whose matrices stay in host RAM (`--offload`): the last ones of the stack. KV caches,
//! states, norms, the embedding and the lm_head stay in VRAM.
//!
//! - `pcie`: page-locked and mapped, the megakernel reads them over PCIe. Same tables, same
//!   sums: bit-identical to the model in VRAM.
//! - `cpu` / `cpu-hz`: a decode step's GEMVs of those layers run on the CPU, on BF16 or Huffman
//!   weights. The op table is cut around them; each one is the prefill's pf_stage (input into
//!   mapped host memory) -> CPU -> pf_finish. Same weights, another summation order.
//!
//! Batched prefill copies each matrix to VRAM once per chunk in every mode.
use super::*;
use crate::offload::{Offload, OffloadMode};
use amafloat_core::cpu;
use amafloat_core::hgemv::{self, HgemvLayout};

/// Smaller matrices stay in VRAM: a round trip costs more than they take.
const MIN_BYTES: usize = 1 << 20;
/// VRAM left free by `auto`: prefill buffers, cuBLAS, the kernels.
const RESERVE: usize = 640 << 20;
/// Host RAM left free.
const HOST_RESERVE: usize = 1 << 30;

/// A BF16 matrix in mapped host memory, read by the kernels over PCIe.
pub(super) struct HostMat {
    pub pin: Pinned,
    pub n: usize,
    pub k: usize,
}

/// A matrix the CPU multiplies by.
pub(super) struct CpuMat {
    data: CpuData,
    pub n: usize,
    pub k: usize,
}

enum CpuData {
    Bf(Pinned),
    /// K zero-padded to a multiple of 256 (the CPU decoder's layout).
    Hz(Box<HgemvLayout>),
}

impl CpuMat {
    fn new(v: Vec<u16>, n: usize, k: usize, hz: bool) -> Result<Self> {
        let data = if hz {
            let kp = k.next_multiple_of(256);
            let v = if kp == k {
                v
            } else {
                let mut p = vec![0u16; n * kp];
                p.chunks_exact_mut(kp).zip(v.chunks_exact(k)).for_each(|(d, s)| d[..k].copy_from_slice(s));
                p
            };
            let slices = cpu::default_slices(n, HZ_ROWS, rayon::current_num_threads());
            CpuData::Hz(Box::new(hgemv::encode(&v, n, kp, HZ_ROWS, slices, HZ_LB)?))
        } else {
            CpuData::Bf(Pinned::from_bytes(bytemuck::cast_slice(&v))?)
        };
        Ok(Self { data, n, k })
    }

    /// Names the matrix in the op tables (host and device addresses never collide).
    pub fn id(&self) -> u64 {
        match &self.data {
            CpuData::Bf(p) => p.dev,
            CpuData::Hz(h) => h.stream.as_ptr() as u64,
        }
    }

    pub fn bytes(&self) -> usize {
        match &self.data {
            CpuData::Bf(_) => self.n * self.k * 2,
            CpuData::Hz(h) => h.bytes(),
        }
    }

    fn gemv(&self, x: &[u16], xs: &mut Vec<f32>, y: &mut [f32]) {
        xs.clear();
        xs.extend(x.iter().map(|&b| hgemv::bf16_to_f32(b)));
        match &self.data {
            // SAFETY: the buffer holds n * k BF16 values.
            CpuData::Bf(p) => cpu::gemv_bf16(unsafe { std::slice::from_raw_parts(p.host_ptr() as *const u16, self.n * self.k) }, self.k, xs, y),
            CpuData::Hz(h) => {
                xs.resize(h.k, 0.0);
                cpu::gemv(h, xs, y);
            }
        }
    }

    /// The matrix as BF16 `[n][k]` into `dst` (batched prefill).
    pub fn upload(&self, s: &Arc<CudaStream>, dst: &mut CudaSlice<u16>) -> Result<()> {
        let len = self.n * self.k;
        match &self.data {
            CpuData::Bf(p) => copy_pinned(s, p.host_ptr(), dst, len),
            CpuData::Hz(h) => {
                let mut v = cpu::dequant(h);
                if h.k != self.k {
                    for r in 1..self.n {
                        v.copy_within(r * h.k..r * h.k + self.k, r * self.k);
                    }
                    v.truncate(len);
                }
                s.memcpy_htod(&v, &mut dst.slice_mut(0..len))?;
                Ok(())
            }
        }
    }
}

/// `len` BF16 values from page-locked memory that outlives the stream's work.
pub(super) fn copy_pinned(s: &Arc<CudaStream>, src: *const std::ffi::c_void, dst: &mut CudaSlice<u16>, len: usize) -> Result<()> {
    ensure!(len <= dst.len(), "offload: staging buffer too small");
    let (d, _w) = dst.device_ptr_mut(s);
    s.context().bind_to_thread()?;
    // SAFETY: both ranges hold len values; the source is never written after its creation.
    unsafe { cu::cuMemcpyHtoDAsync_v2(d, src, len * 2, s.cu_stream()).result()? };
    Ok(())
}

/// Store a BF16 matrix for the CPU or for reads over PCIe (Huffman ones for PCIe: `MatLayout::upload`).
pub(super) fn host_mat(v: Vec<u16>, k: usize, mode: OffloadMode) -> Result<Mat> {
    let n = v.len() / k;
    Ok(match mode {
        OffloadMode::Pcie => Mat::Host(HostMat { pin: Pinned::from_bytes(bytemuck::cast_slice(&v))?, n, k }),
        OffloadMode::Cpu => Mat::Cpu(Arc::new(CpuMat::new(v, n, k, false)?)),
        OffloadMode::CpuHz => Mat::Cpu(Arc::new(CpuMat::new(v, n, k, true)?)),
    })
}

pub(super) fn keep_in_vram(values: usize) -> bool {
    // AMAF_OFFLOAD_MIN: tests, on models with small matrices.
    values * 2 < std::env::var("AMAF_OFFLOAD_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(MIN_BYTES)
}

/// Decides, layer by layer while the model loads, where the matrices go.
pub(super) struct Placer {
    opt: Option<Offload>,
    /// Weight bytes of each layer as stored in VRAM and in host RAM (estimates).
    vram: Vec<usize>,
    host: Vec<usize>,
    /// KV caches and states of each layer; everything loaded after the layers.
    fixed: Vec<usize>,
    tail: usize,
    pub start: Option<usize>,
}

impl Placer {
    pub fn new(opt: Option<Offload>, arch: &Arch, w: &HashMap<String, RawTensor>, hz: bool, kv: impl Fn(usize) -> usize) -> Result<Self> {
        let nl = match arch {
            Arch::Qwen35 { cfg, .. } => cfg.num_hidden_layers,
            Arch::Llama(c) => c.num_hidden_layers,
            Arch::Qwen4(_) | Arch::Dory(_) => 0,
        };
        let mut p = Self { opt, vram: vec![0; nl], host: vec![0; nl], fixed: vec![0; nl], tail: 0, start: None };
        let Some(o) = opt else { return Ok(p) };
        if let Some(n) = o.layers {
            ensure!(n <= nl, "--offload {n}: the model has {nl} layers");
        }
        // Huffman-coded BF16 with its low bytes: 67-73 % of the original on every model so far.
        let coded = |b: usize| b / 4 * 3;
        for (name, t) in w.iter().filter(|(_, t)| t.shape.len() == 2) {
            let b = 2 * t.shape.iter().product::<usize>();
            let layer = name.split_once(".layers.").filter(|_| !name.starts_with("mtp.")).and_then(|(_, r)| r.split('.').next()?.parse::<usize>().ok());
            match layer {
                Some(i) if i < nl => {
                    p.vram[i] += if hz { coded(b) } else { b };
                    let small = match o.mode {
                        OffloadMode::Pcie => hz,
                        OffloadMode::Cpu => false,
                        OffloadMode::CpuHz => true,
                    };
                    p.host[i] += if small { coded(b) } else { b };
                }
                // Read from host RAM anyway (Gemma 4).
                _ if name.contains("embed_tokens_per_layer") => {}
                _ => p.tail += if hz { coded(b) } else { b },
            }
        }
        for i in 0..nl {
            p.fixed[i] = kv(i) * o.lanes.max(1);
        }
        Ok(p)
    }

    /// Where layer `i`'s matrices go (None: VRAM). Every layer after the first offloaded one follows it.
    pub fn at(&mut self, i: usize, ctx: &Arc<CudaContext>) -> Result<Option<OffloadMode>> {
        let Some(o) = self.opt else { return Ok(None) };
        if self.start.is_none() {
            let out = match o.layers {
                Some(n) => i + n >= self.vram.len(),
                None => {
                    let rest: usize = self.fixed[i..].iter().sum();
                    // All the remaining layers fit, or this one does with their caches.
                    ctx.mem_get_info()?.0 < self.vram[i] + rest + self.tail + RESERVE + o.extra
                }
            };
            if !out {
                return Ok(None);
            }
            let need: usize = self.host[i..].iter().sum();
            if let Some(av) = available_ram() {
                ensure!(
                    need + HOST_RESERVE <= av,
                    "--offload: layers {i}..{} need {} MiB of host RAM, {} MiB are available (1 GiB stays free)",
                    self.vram.len(),
                    need >> 20,
                    av >> 20
                );
            }
            ctx.bind_to_thread()?;
            self.start = Some(i);
        }
        Ok(Some(o.mode))
    }
}

/// MemAvailable, where the OS tells it.
pub(crate) fn available_ram() -> Option<usize> {
    let s = std::fs::read_to_string("/proc/meminfo").ok()?;
    let l = s.lines().find(|l| l.starts_with("MemAvailable:"))?;
    Some(l.split_whitespace().nth(1)?.parse::<usize>().ok()? << 10)
}

/// The decode and prompt tables cut around the GEMVs of the CPU.
pub(super) struct CpuPlan {
    tables: [Vec<Step>; 2],
    /// Input (bf16) and output (f32) of the GEMV in flight.
    x: Pinned,
    y: Pinned,
    xs: Vec<f32>,
}

enum Step {
    Gpu(pipeline::Phase),
    /// The op alone, for pf_stage and pf_finish.
    Cpu {
        op: CudaSlice<u8>,
        rows: i32,
        mat: Arc<CpuMat>,
    },
}

impl CpuPlan {
    fn new(s: &Arc<CudaStream>, mats: &HashMap<u64, Arc<CpuMat>>, tables: [&[Op]; 2]) -> Result<Self> {
        let cut = |ops: &[Op]| -> Result<Vec<Step>> {
            let mut out = Vec::new();
            let mut from = 0;
            for (i, o) in ops.iter().enumerate() {
                let Some(mat) = (o.ty == OP_GEMV).then(|| mats.get(&o.w)).flatten() else { continue };
                ensure!(mat.k == o.k as usize && mat.n >= o.n as usize, "offload: op {i} does not match its matrix");
                if i > from {
                    out.extend(pipeline::phases(s, &ops[from..i], &[i - from])?.into_iter().map(Step::Gpu));
                }
                out.push(Step::Cpu { op: s.clone_htod(lanes::op_bytes(&[*o]))?, rows: mat.n as i32, mat: mat.clone() });
                from = i + 1;
            }
            if from < ops.len() {
                out.extend(pipeline::phases(s, &ops[from..], &[ops.len() - from])?.into_iter().map(Step::Gpu));
            }
            Ok(out)
        };
        let k = mats.values().map(|m| m.k).max().unwrap_or(0);
        let n = mats.values().map(|m| m.n).max().unwrap_or(0);
        Ok(Self {
            tables: [cut(tables[0])?, cut(tables[1])?],
            x: Pinned::from_bytes(&vec![0; k * 2])?,
            y: Pinned::from_bytes(&vec![0; n * 4])?,
            xs: Vec::new(),
        })
    }
}

impl FastModel {
    fn cpu_mats(&self) -> HashMap<u64, Arc<CpuMat>> {
        let all = self.layers.iter().flat_map(|l| {
            let (a, b, _) = l.mixer.mats();
            [a, b, &l.w_gate_up, &l.w_down]
        });
        all.filter_map(|m| if let Mat::Cpu(c) = m { Some((c.id(), c.clone())) } else { None }).collect()
    }

    /// Some GEMVs run on the CPU: only plain decode steps and prompts.
    pub(super) fn on_cpu(&self) -> bool {
        self.layers.iter().any(|l| matches!(l.w_down, Mat::Cpu(_)))
    }

    pub(super) fn plan_cpu(&mut self) -> Result<()> {
        let mats = self.cpu_mats();
        if mats.is_empty() {
            return Ok(());
        }
        self._ctx.bind_to_thread()?;
        let m = self.mega.as_ref().unwrap();
        m.pf.0.set_attribute(cu::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, m.smem as i32)?;
        self.cpu_plan = Some(CpuPlan::new(&self.stream, &mats, [&m.host.0, &m.host.1])?);
        Ok(())
    }

    /// `launch_mega_table` with the CPU's GEMVs in between.
    pub(super) fn run_cpu_table(&mut self, pre: bool) -> Result<()> {
        let s = self.stream.clone();
        let p = self.cpu_plan.as_mut().unwrap();
        let m = self.mega.as_mut().unwrap();
        ensure!(!m.timing, "--profile: not with layers on the CPU");
        let (xd, yd) = (p.x.dev, p.y.dev);
        for st in &p.tables[pre as usize] {
            match st {
                Step::Gpu(ph) => {
                    let cfg = LaunchConfig { grid_dim: (m.grid, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: m.smem };
                    // SAFETY: same ABI and owned buffers as launch_mega_table.
                    unsafe {
                        let null = 0u64;
                        let mut b = s.launch_builder(&m.func);
                        b.arg(&ph.ops).arg(&ph.len).arg(&mut m.bar).arg(&m.bar_base).arg(&null).arg(&mut m.cnts);
                        b.launch_cooperative(cfg)?;
                    }
                    m.bar_base += (ph.len as u64 - 1) * m.grid as u64;
                }
                Step::Cpu { op, rows, mat } => {
                    // SAFETY: pf_stage writes the op's K inputs to x.
                    unsafe {
                        let cfg = LaunchConfig { grid_dim: (1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: m.smem };
                        s.launch_builder(&m.pf.0).arg(op).arg(&xd).launch(cfg)?;
                    }
                    // Also the end of the previous pf_finish: y is free again.
                    s.synchronize()?;
                    // SAFETY: x and y hold the largest K and N; the GPU is idle.
                    let (x, y) = unsafe {
                        (std::slice::from_raw_parts(p.x.host_ptr() as *const u16, mat.k), std::slice::from_raw_parts_mut(p.y.host_ptr() as *mut f32, mat.n))
                    };
                    mat.gemv(x, &mut p.xs, y);
                    // SAFETY: pf_finish reads the op's N outputs from y.
                    unsafe {
                        let cfg = LaunchConfig { grid_dim: ((*rows as u32).div_ceil(256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
                        s.launch_builder(&m.pf.1).arg(op).arg(&yd).arg(rows).launch(cfg)?;
                    }
                }
            }
        }
        Ok(())
    }

    /// First offloaded layer, and the bytes of the matrices in host RAM.
    pub fn offloaded(&self) -> Option<(usize, usize)> {
        let host = |m: &Mat| match m {
            Mat::Host(_) | Mat::Cpu(_) => m.bytes(),
            Mat::Hz(h) if h._pin.is_some() => h.bytes,
            _ => 0,
        };
        let of = |l: &Layer| {
            let (a, b, _) = l.mixer.mats();
            host(a) + host(b) + host(&l.w_gate_up) + host(&l.w_down)
        };
        let first = self.layers.iter().position(|l| of(l) > 0)?;
        Some((first, self.layers.iter().map(of).sum()))
    }
}
