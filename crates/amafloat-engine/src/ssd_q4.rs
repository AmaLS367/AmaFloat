//! Qwen4 experts streamed from the SSD: page-locked slots in host memory hold the experts used
//! most, the others are read from an expert file while the kernel waits.
//!
//! The kernel's OP_ASK writes a layer's routing to a mailbox in mapped host memory and rings the
//! bell; `serve` brings the experts into slots, answers with their addresses and lets it go on.
//! Where an expert's bytes come from never changes the results.

use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering, fence};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail, ensure};
use cudarc::driver::{CudaEvent, CudaSlice, CudaStream, DevicePtr, sys as cu};

use crate::expert_file::{ExpertFile, Reader, Ticket};
use crate::fast::Pinned;
use crate::ssd_slots::{NONE, Slots};

/// Mailbox, in u64 words (kernels/q4.cuh `ask_op`): bell, routing (i32 [16]),
/// the next layer's expected routing (i32 [16]), answer, addresses [16][4].
const BELL: usize = 0;
const SEL: usize = 16;
const NEXT: usize = 24;
const ANSWER: usize = 32;
const ADDR: usize = 48;
/// Experts computed by the CPU (`add_cpu`): all done, the layer's input (bf16 [H]), their outputs
/// (bf16 [16][H]).
const DONE: usize = 40;
const INPUT: usize = ADDR + 64;
/// Of the layer's experts (a bit each): those on their way from the SSD when the kernel got its
/// answer, and those the CPU has computed. In between, the bell of the kernel's second guess (at
/// `NEXT`), made while it waits for the former.
const LATE: usize = 41;
const PEEK: usize = 42;
const HAVE: usize = 43;
const WORDS: usize = INPUT;
/// Answer: the experts cannot be had, stop.
const ABORT: u64 = u64::MAX;

/// Waiting for the GPU: spins shortly, then naps between looks, so that a CPU core does not run
/// hot for nothing (laptops cool the CPU and the GPU together).
struct Idle {
    since: Instant,
    nap: Duration,
    naps: bool,
}

impl Idle {
    fn new(nap: Duration) -> Self {
        Self { since: Instant::now(), nap, naps: false }
    }

    fn wait(&mut self) {
        if self.naps {
            std::thread::sleep(self.nap);
        } else {
            self.naps = !self.nap.is_zero() && self.since.elapsed() > Duration::from_micros(50);
            std::hint::spin_loop();
        }
    }
}

/// Experts copied to VRAM (AMAF_Q4_SSD_VRAM), where the kernel reads them: DMA is faster than its
/// own reads of host memory, those guessed are on their way while the layer before computes, and
/// the ones used most stay. The kernel is running meanwhile: it reads the slots past its L1
/// (kernels/mega.cu `ldw`), and a slot is refilled only once its layer has been computed.
struct Vram {
    dma: Arc<CudaStream>,
    _buf: CudaSlice<u8>,
    base: u64,
    /// Per expert its slot, per slot its expert (NONE: none).
    slot: Vec<u32>,
    who: Vec<u32>,
    pool: Slots,
    /// Per slot the last request (`seq`) that used it, and whether a copy into it is in flight.
    used: Vec<u64>,
    busy: Vec<bool>,
    /// Copies in flight (FIFO on `dma`): slot, the host slot read, the event after it.
    copies: VecDeque<(usize, usize, CudaEvent)>,
}

impl Vram {
    /// Forget the copies that have landed. Because every copy is queued on `dma`, completions
    /// arrive in FIFO order and we can stop at the first event still in flight.
    fn poll(&mut self) -> Result<()> {
        while let Some(front) = self.copies.front() {
            if !front.2.try_is_complete()? {
                break;
            }
            let (slot, _, _) = self.copies.pop_front().unwrap();
            self.busy[slot] = false;
        }
        Ok(())
    }

    fn plan(&mut self, n: usize, score: &[f64], guard: u64, keep: &[usize]) {
        self.pool.plan(n, &self.who, score, |s| self.used[s] >= guard || self.busy[s] || keep.contains(&(self.who[s] as usize)));
    }

    fn holds(&self, i: usize) -> bool {
        self.slot[i] != NONE
    }

    /// Whether host slot `s` is being read.
    fn reads(&self, s: usize) -> bool {
        self.copies.iter().any(|c| c.1 == s)
    }
}

impl Drop for Vram {
    fn drop(&mut self) {
        // Its copies read the host slots and write `_buf`.
        let _ = self.dma.synchronize();
    }
}

/// The CPU as a second place to compute experts.
#[cfg(target_arch = "x86_64")]
struct Cpu {
    experts: crate::cpu_expert::CpuExperts,
    /// u64 words of an output.
    words: usize,
    /// Copies to VRAM in flight at which an expert that is here waits for whoever is free first.
    depth: usize,
    /// Experts of this layer (and their place in it) still on their way from the SSD when the
    /// kernel got its answer.
    late: Vec<(usize, usize)>,
}

pub(crate) struct SsdExperts {
    // Both before the slots and the mailbox they use.
    vram: Option<Vram>,
    #[cfg(target_arch = "x86_64")]
    cpu: Option<Cpu>,
    /// Requests before this one have been computed: their VRAM slots can be refilled.
    guard: u64,
    /// Guessed experts still to be copied to VRAM.
    ahead: Vec<usize>,
    /// AMAF_Q4_SSD_NAP: us between looks at the GPU (0: spin).
    nap: Duration,
    /// Copies in flight at which no guessed one is added.
    ahead_max: usize,
    // Dropped first: its threads write to the slots.
    reader: Reader,
    slots: Pinned,
    slots_off: usize,
    stride: usize,
    /// Per expert its slot, per slot its expert (NONE: none).
    slot: Vec<u32>,
    who: Vec<u32>,
    pool: Slots,
    /// Per slot the last step that used it (`now`: a token, or a layer of a batched prompt). A
    /// slot is not refilled within the step that read it: the GPU may be reading it, or still
    /// hold its old bytes in a cache.
    used: Vec<u64>,
    /// The last so many slots hold something else (`park`).
    parked: usize,
    /// Per slot whether it has a read currently in flight (mirrors `flying` for O(1) checks).
    flying_slot: Vec<bool>,
    /// Per expert its uses, recent ones weighing more (`gain` grows by 1 / decay per token).
    score: Vec<f64>,
    gain: f64,
    decay: f64,
    /// The kernel guesses the next layer's experts (`NEXT`).
    guesses: bool,
    /// It guesses again while experts are late (`PEEK`).
    pub(crate) peeks: bool,
    /// How many, the likeliest first; the first `topk` go to VRAM.
    width: usize,
    guess: Vec<usize>,
    /// Experts read for the next layer on a guess.
    fetched: Vec<usize>,
    /// Reads not known to have landed: expert, ticket, whether it is a guess.
    flying: Vec<(usize, Ticket, bool)>,
    mail: Pinned,
    seq: u64,
    now: u64,
    topk: usize,
    ne: usize,
    pub(crate) stats: SsdStats,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct SsdStats {
    pub tokens: u64,
    /// Experts used, and those found in host memory.
    pub reads: u64,
    pub hits: u64,
    /// Experts whose read began only when the layer asked for them.
    pub late: u64,
    pub bytes: u64,
    /// Experts guessed a layer ahead, and those the layer then used.
    pub guesses: u64,
    pub right: u64,
    /// Experts read from the SSD on a guess, and those the next layer then used.
    pub fetched: u64,
    pub useful: u64,
    /// Layers whose experts were guessed again while the layer before waited for the SSD.
    pub peeks: u64,
    /// Time the kernel waited for the SSD.
    pub wait: Duration,
    /// Experts copied to VRAM, and the time the kernel waited for such copies.
    pub copies: u64,
    pub copy_wait: Duration,
    /// Experts computed by the CPU, and the time that took.
    pub cpu: u64,
    pub cpu_time: Duration,
}

impl SsdExperts {
    /// `ram`: bytes of slots (at least one token's experts and the reads in flight, at most all).
    pub(crate) fn new(file: Arc<ExpertFile>, ram: usize, topk: usize, ne: usize, guesses: bool) -> Result<Self> {
        // Each reads a piece of an expert at a time (`Reader::new`).
        let threads = crate::fast_q4::env_or("AMAF_Q4_SSD_THREADS", 8usize).max(1);
        Self::new_with_threads(file, ram, topk, ne, guesses, threads)
    }

    pub(crate) fn new_with_threads(file: Arc<ExpertFile>, ram: usize, topk: usize, ne: usize, guesses: bool, threads: usize) -> Result<Self> {
        ensure!(topk <= 16, "at most 16 experts per token");
        let all = file.entries().len();
        let stride = file.entries().iter().map(|e| e.read_len()).max().context("no experts")?;
        let threads = threads.max(1);
        // A few slots for guesses that cannot be cancelled any more; with more of them `want` waits.
        let least = (file.layers() * topk + if guesses { topk.max(crate::fast_q4::guess_width(topk)) + threads.min(3) } else { 0 }).min(all);
        ensure!(ram / stride >= least, "expert streaming needs at least {} MiB of host memory", (least * stride).div_ceil(1 << 20));
        let n = (ram / stride).min(all);
        let slots = Pinned::zeroed(n * stride + crate::expert_file::ALIGN)?;
        let slots_off = (slots.host_ptr() as *const u8).align_offset(crate::expert_file::ALIGN);
        ensure!(slots_off <= crate::expert_file::ALIGN, "page-locked memory cannot be page aligned");
        ensure!(
            (slots.host_ptr() as usize + slots_off).is_multiple_of(crate::expert_file::ALIGN) && (slots.dev + slots_off as u64).is_multiple_of(256),
            "page-locked memory is not aligned"
        );
        let decay: f64 = std::env::var("AMAF_Q4_SSD_DECAY")
            .ok()
            .and_then(|v| v.parse().ok())
            .or_else(|| std::env::var("AMAF_EC_DECAY").ok().and_then(|v| v.parse().ok()))
            .unwrap_or(0.98f64)
            .clamp(0.01, 1.0);
        Ok(Self {
            vram: None,
            #[cfg(target_arch = "x86_64")]
            cpu: None,
            guard: 0,
            ahead: Vec::new(),
            nap: Duration::from_micros(crate::fast_q4::env_or("AMAF_Q4_SSD_NAP", 20u64)),
            ahead_max: crate::fast_q4::env_or("AMAF_Q4_SSD_AHEAD", 1usize).max(1),
            reader: Reader::new(file, threads, crate::fast_q4::env_or("AMAF_Q4_SSD_PIECE", 256usize).max(4).next_multiple_of(4) << 10)?,
            slots,
            slots_off,
            stride,
            slot: vec![NONE; all],
            who: vec![NONE; n],
            pool: Slots::new(n),
            used: vec![0; n],
            flying_slot: vec![false; n],
            parked: 0,
            score: vec![0.0; all],
            gain: 1.0,
            decay,
            guesses,
            width: crate::fast_q4::guess_width(topk),
            guess: Vec::new(),
            fetched: Vec::new(),
            flying: Vec::new(),
            mail: Pinned::zeroed(WORDS * 8)?,
            seq: 0,
            now: 0,
            topk,
            ne,
            peeks: false,
            stats: SsdStats::default(),
        })
    }

    /// Let `threads` CPU threads compute experts too, when some are in VRAM (`add_vram`). `h`:
    /// hidden size. Before `mailbox`.
    #[cfg(target_arch = "x86_64")]
    pub(crate) fn add_cpu(&mut self, threads: usize, h: usize) -> Result<()> {
        let small = (0..self.file().layers()).map(|l| self.file().small(l)).collect::<Result<_>>()?;
        let experts = crate::cpu_expert::CpuExperts::new(threads, small, self.ne, h)?;
        self.mail = Pinned::zeroed((INPUT + 17 * h / 4) * 8)?;
        self.cpu = Some(Cpu { experts, words: h / 4, depth: crate::fast_q4::env_or("AMAF_Q4_CPU_DEPTH", 1usize).max(1), late: Vec::new() });
        Ok(())
    }

    #[cfg(not(target_arch = "x86_64"))]
    pub(crate) fn add_cpu(&mut self, _: usize, _: usize) -> Result<()> {
        bail!("AMAF_Q4_CPU: x86-64 only")
    }

    pub(crate) fn stats(&self) -> SsdStats {
        #[cfg(target_arch = "x86_64")]
        if let Some(c) = &self.cpu {
            return SsdStats { cpu_time: c.experts.time(), ..self.stats };
        }
        self.stats
    }

    pub(crate) fn has_cpu(&self) -> bool {
        #[cfg(target_arch = "x86_64")]
        return self.cpu.is_some();
        #[cfg(not(target_arch = "x86_64"))]
        false
    }

    /// Give expert `i`, the layer's `j`-th, which has landed, to the CPU if that is free.
    #[cfg(target_arch = "x86_64")]
    fn offer_cpu(&mut self, i: usize, j: usize) -> bool {
        if !self.cpu.as_ref().is_some_and(|c| c.experts.idle()) {
            return false;
        }
        self.start_cpu(i, j);
        true
    }

    #[cfg(target_arch = "x86_64")]
    fn start_cpu(&mut self, i: usize, j: usize) {
        self.stats.cpu += 1;
        let c = self.cpu.as_ref().unwrap();
        let at = self.slots.host_ptr() as usize + self.slots_off + self.slot[i] as usize * self.stride;
        let job = crate::cpu_expert::Job {
            layer: i / self.ne,
            expert: i % self.ne,
            at: self.reader.file().entries()[i].parts.map(|p| at + p as usize),
            out: self.word(INPUT + (j + 1) * c.words) as *const _ as usize,
            have: (self.word(HAVE) as *const _ as usize, j),
        };
        // SAFETY: the slot is not refilled in this step (`used`), the kernel waits for the job
        // before the next one, and `cpu` is dropped before the slots and the mailbox.
        unsafe { c.experts.start(job, self.word(DONE), self.seq) };
    }

    /// The kernel has its answer: the CPU computes the layer's late experts as they land, while
    /// those guessed for the next layer that are here go to VRAM. Returns the kernel's second
    /// guess of these, if it makes one.
    #[cfg(target_arch = "x86_64")]
    fn finish_layer(&mut self, s: &CudaStream, l: usize, next: &[usize]) -> Result<Option<Vec<usize>>> {
        let Some(c) = self.cpu.as_mut().filter(|c| !c.late.is_empty()) else { return Ok(None) };
        let mut late = std::mem::take(&mut c.late);
        let v = self.vram.as_ref().unwrap();
        self.ahead.extend(next.iter().take(self.topk).copied().filter(|&i| !v.holds(i)));
        if !self.peeks || (l + 1) * self.ne == self.slot.len() {
            while !late.is_empty() {
                self.copy_ahead();
                let p = self.wait_any(late.iter().map(|l| l.0))?;
                let (i, j) = late.swap_remove(p);
                self.start_cpu(i, j);
            }
            self.cpu.as_ref().unwrap().experts.end(self.word(DONE), self.seq);
            return Ok(None);
        }
        let mut again = None;
        let (mut idle, mut look) = (Idle::new(self.nap), Instant::now() + Duration::from_millis(2));
        let mut since = Instant::now();
        while !late.is_empty() || again.is_none() {
            if again.is_none() && self.word(PEEK).load(Ordering::Acquire) == self.seq {
                // NaN logits: no guess.
                let sel = self.routing(NEXT, l + 1, self.topk).unwrap_or_default();
                let v = self.vram.as_ref().unwrap();
                self.ahead = sel.iter().copied().filter(|&i| !v.holds(i)).collect();
                self.stats.peeks += 1;
                // Behind the reads this layer waits for: the SSD is never idle.
                self.read_guessed(&sel);
                again = Some(sel);
            }
            self.copy_ahead();
            if let Some(p) = late.iter().position(|l| self.landed(l.0)) {
                self.stats.wait += since.elapsed();
                let (i, j) = late.swap_remove(p);
                self.wait(i)?;
                self.start_cpu(i, j);
                if late.is_empty() {
                    self.cpu.as_ref().unwrap().experts.end(self.word(DONE), self.seq);
                }
                since = Instant::now();
                idle = Idle::new(self.nap);
                continue;
            }
            if Instant::now() > look {
                look = Instant::now() + Duration::from_millis(2);
                // SAFETY: a live stream.
                let r = unsafe { cu::cuStreamQuery(s.cu_stream()) };
                if r != cu::cudaError_enum::CUDA_ERROR_NOT_READY {
                    r.result().context("the kernel failed")?;
                    ensure!(late.is_empty() && self.word(PEEK).load(Ordering::Acquire) == self.seq, "the kernel ended without its guess");
                }
            }
            idle.wait();
        }
        Ok(again)
    }

    #[cfg(not(target_arch = "x86_64"))]
    fn finish_layer(&mut self, _: &CudaStream, _: usize, _: &[usize]) -> Result<Option<Vec<usize>>> {
        Ok(None)
    }

    /// Leave the experts that have not landed (`left`, of the layer's `sel`) to the CPU.
    #[cfg(target_arch = "x86_64")]
    fn leave_late(&mut self, left: &mut Vec<usize>, sel: &[usize]) -> bool {
        if self.cpu.is_none() || left.iter().any(|&i| self.landed(i)) {
            return false;
        }
        let at = |i: usize| sel.iter().position(|&x| x == i).unwrap();
        self.cpu.as_mut().unwrap().late = left.drain(..).map(|i| (i, at(i))).collect();
        true
    }

    #[cfg(not(target_arch = "x86_64"))]
    fn leave_late(&mut self, _: &mut Vec<usize>, _: &[usize]) -> bool {
        false
    }

    /// Whether expert `i`, which has a slot, is there (or its read has failed).
    #[cfg(target_arch = "x86_64")]
    fn landed(&self, i: usize) -> bool {
        !self.flying_slot[self.slot[i] as usize] || self.flying.iter().any(|f| f.0 == i && f.1.ended())
    }

    #[cfg(not(target_arch = "x86_64"))]
    fn offer_cpu(&mut self, _: usize, _: usize) -> bool {
        false
    }

    /// Whether to wait for the CPU or the bus rather than queue another copy.
    fn bus_full(&self) -> bool {
        #[cfg(target_arch = "x86_64")]
        return self.cpu.as_ref().is_some_and(|c| self.vram.as_ref().unwrap().copies.len() >= c.depth);
        #[cfg(not(target_arch = "x86_64"))]
        false
    }

    /// Keep up to `bytes` of experts in VRAM.
    pub(crate) fn add_vram(&mut self, stream: &Arc<CudaStream>, bytes: usize) -> Result<usize> {
        // The layer's experts, the next one's guessed, and as many to choose from.
        let least = (3 * self.topk).min(self.slot.len());
        let n = (bytes / self.stride).min(self.slot.len());
        ensure!(n >= least, "expert streaming needs at least {} KiB of VRAM for its experts", (least * self.stride).div_ceil(1 << 10));
        // SAFETY: a slot is read only after a copy into it.
        let buf = unsafe { stream.alloc::<u8>(n * self.stride + 256) }.context("VRAM for experts")?;
        let base = buf.device_ptr(stream).0.next_multiple_of(256);
        let dma = stream.fork()?;
        dma.synchronize()?;
        self.vram = Some(Vram {
            dma,
            _buf: buf,
            base,
            slot: vec![NONE; self.slot.len()],
            who: vec![NONE; n],
            pool: Slots::new(n),
            used: vec![0; n],
            busy: vec![false; n],
            copies: VecDeque::new(),
        });
        Ok(n * self.stride)
    }

    /// Give the experts' VRAM back (the GPU idle); how much it was.
    pub(crate) fn drop_vram(&mut self) -> usize {
        self.ahead.clear();
        self.guess.clear();
        self.vram.take().map_or(0, |v| v.who.len() * self.stride)
    }

    pub(crate) fn file(&self) -> &ExpertFile {
        self.reader.file()
    }

    /// Bytes of a slot: the largest expert, padded.
    pub(crate) fn stride(&self) -> usize {
        self.stride
    }

    pub(crate) fn mailbox(&self) -> u64 {
        self.mail.dev
    }

    pub(crate) fn host_bytes(&self) -> usize {
        self.who.len() * self.stride
    }

    fn word(&self, i: usize) -> &AtomicU64 {
        // SAFETY: aligned words of the mailbox, which lives as long as self; both sides access
        // them as whole words.
        unsafe { &*(self.mail.host_ptr() as *const AtomicU64).add(i) }
    }

    /// Answer the kernel just launched on `s`, layer by layer.
    pub(crate) fn serve(&mut self, s: &CudaStream) -> Result<()> {
        self.now += 1;
        self.pass(1);
        let layers = self.slot.len() / self.ne;
        for l in 0..layers {
            self.seq += 1;
            self.wait_bell(s)?;
            // Read before the answer: the kernel's next bell overwrites it.
            let next = if self.guesses && l + 1 < layers { self.routing(NEXT, l + 1, self.width) } else { Ok(Vec::new()) };
            if let Err(e) = self.layer(l, next.as_deref().unwrap_or(&[])) {
                // The kernel stops with a trap: without an answer it would wait forever. Wait for
                // the stream so the kernel has stopped touching `mail` and `slots` before `self`
                // can be dropped.
                self.word(ANSWER).store(ABORT, Ordering::Release);
                let _ = s.synchronize();
                return Err(e.context("streaming experts from the SSD"));
            }
            self.word(ANSWER).store(self.seq, Ordering::Release);
            let again = match self.finish_layer(s, l, next.as_deref().unwrap_or(&[])) {
                Ok(again) => again,
                Err(e) => {
                    self.word(ANSWER).store(ABORT, Ordering::Release);
                    let _ = s.synchronize();
                    return Err(e.context("streaming experts from the SSD"));
                }
            };
            // After this layer's own reads, while the GPU computes. NaN logits: no guess.
            if let Some(next) = again.or(next.ok()) {
                self.guess(next);
            }
        }
        Ok(())
    }

    /// `n` tokens go by.
    pub(crate) fn pass(&mut self, n: usize) {
        self.stats.tokens += n as u64;
        if self.gain > 1e100 {
            self.score.iter_mut().for_each(|x| *x /= self.gain);
            self.gain = 1.0;
        }
        self.gain /= self.decay.powi(n.min(64) as i32);
    }

    /// Host memory for `bytes` of something else until `unpark` (the GPU idle, no VRAM slots):
    /// the last slots, whose experts are forgotten. None: too few slots would be left.
    pub(crate) fn park(&mut self, bytes: usize) -> Option<*mut u8> {
        let k = bytes.div_ceil(self.stride);
        // Two layers: one in use, one read ahead.
        if self.vram.is_some() || self.parked > 0 || self.who.len() < k + 2 * self.ne + self.topk {
            return None;
        }
        let first = self.who.len() - k;
        self.flying.retain(|f| {
            let s = self.slot[f.0];
            if s != NONE && s as usize >= first {
                // Whether it succeeds does not matter: nobody waits for this expert.
                let _ = f.1.wait();
                self.flying_slot[s as usize] = false;
                false
            } else {
                true
            }
        });
        for s in first..self.who.len() {
            if self.who[s] != NONE {
                self.clear(self.who[s] as usize);
            }
        }
        self.pool.free.retain(|&s| s < first);
        self.parked = k;
        // SAFETY: inside the slots.
        Some(unsafe { (self.slots.host_ptr() as *mut u8).add(self.slots_off + first * self.stride) })
    }

    pub(crate) fn unpark(&mut self) {
        self.pool.free.extend((self.who.len() - self.parked..self.who.len()).rev());
        self.parked = 0;
    }

    /// Whether every expert of a layer, and of the next one, has a slot: batched prompts.
    pub(crate) fn holds_a_layer(&self) -> bool {
        self.who.len() - self.parked >= self.ne + self.topk
    }

    /// A layer of a batched prompt of `n` tokens: start reading the experts it uses (expert,
    /// tokens). Nothing on the GPU reads experts of the layers before any more. Its GPU work
    /// may read an expert once `wait_for` or `wait_any` returns it.
    pub(crate) fn start_layer(&mut self, l: usize, used: &[(usize, usize)], n: usize) -> Result<()> {
        self.now += 1;
        self.guess.clear();
        self.fetched.clear();
        // As `n` single tokens, evenly spread, would score.
        let all = if self.decay < 1.0 { (1.0 - self.decay.powi(n as i32)) / (1.0 - self.decay) } else { n as f64 };
        let sel: Vec<_> = used.iter().map(|&(e, c)| (l * self.ne + e, all * c as f64 / n as f64)).collect();
        self.want(&sel)?;
        // Most experts in use: the next layer will be the same, read it meanwhile.
        if 4 * used.len() >= 3 * self.ne && (l + 1) * self.ne < self.slot.len() {
            self.read_ahead(&((l + 1) * self.ne..(l + 2) * self.ne).collect::<Vec<_>>());
        }
        Ok(())
    }

    /// Whether expert `e` of layer `l` is already in a slot with no read in flight.
    pub(crate) fn is_ready(&self, l: usize, e: usize) -> bool {
        let s = self.slot[l * self.ne + e];
        s != NONE && !self.flying_slot[s as usize]
    }

    /// Device and host address of expert `e` of layer `l`, which has a slot.
    pub(crate) fn place(&self, l: usize, e: usize) -> (u64, *const u8) {
        let at = self.slots_off + self.slot[l * self.ne + e] as usize * self.stride;
        // SAFETY: inside the slots.
        (self.slots.dev + at as u64, unsafe { (self.slots.host_ptr() as *const u8).add(at) })
    }

    fn rung(&self) -> bool {
        self.word(BELL).load(Ordering::Acquire) == self.seq
    }

    fn wait_bell(&mut self, s: &CudaStream) -> Result<()> {
        let mut next = Instant::now() + Duration::from_millis(2);
        let mut n = 0u32;
        let mut idle = Idle::new(self.nap);
        while !self.rung() {
            n = n.wrapping_add(1);
            if (idle.naps || n.is_multiple_of(32)) && !self.ahead.is_empty() {
                self.copy_ahead();
            }
            if (idle.naps || n.is_multiple_of(256)) && Instant::now() > next {
                next = Instant::now() + Duration::from_millis(2);
                // SAFETY: a live stream.
                let r = unsafe { cu::cuStreamQuery(s.cu_stream()) };
                if r != cu::cudaError_enum::CUDA_ERROR_NOT_READY && !self.rung() {
                    r.result().context("the kernel failed")?;
                    bail!("the kernel ended without asking for its experts");
                }
            }
            if idle.naps && self.rung() {
                break;
            }
            idle.wait();
        }
        fence(Ordering::Acquire);
        Ok(())
    }

    /// The routing at word `at`, as experts of layer `l`.
    fn routing(&self, at: usize, l: usize, n: usize) -> Result<Vec<usize>> {
        let e = |j: usize| (self.word(at + j / 2).load(Ordering::Relaxed) >> (32 * (j % 2))) as u32 as usize;
        let v: Vec<_> = (0..n).map(e).collect();
        ensure!(v.iter().all(|&e| e < self.ne), "layer {l}: experts {v:?} of {}", self.ne);
        Ok(v.into_iter().map(|e| l * self.ne + e).collect())
    }

    fn layer(&mut self, l: usize, next: &[usize]) -> Result<()> {
        let sel = self.routing(SEL, l, self.topk)?;
        let first = &self.guess[..self.guess.len().min(self.topk)];
        self.stats.guesses += first.len() as u64;
        self.stats.right += first.iter().filter(|i| sel.contains(i)).count() as u64;
        self.stats.fetched += self.fetched.len() as u64;
        self.stats.useful += self.fetched.iter().filter(|i| sel.contains(i)).count() as u64;
        self.fetched.clear();
        self.guess.clear();
        self.ahead.clear();
        self.guard = self.seq;
        if self.vram.is_some() {
            return self.layer_in_vram(&sel, next);
        }
        self.want(&sel.iter().map(|&i| (i, 1.0)).collect::<Vec<_>>())?;
        for &i in &sel {
            self.wait(i)?;
        }
        for (j, &i) in sel.iter().enumerate() {
            let at = self.slots.dev + (self.slots_off + self.slot[i] as usize * self.stride) as u64;
            for (k, p) in self.reader.file().entries()[i].parts.iter().enumerate() {
                self.word(ADDR + 4 * j + k).store(at + p, Ordering::Relaxed);
            }
        }
        Ok(())
    }

    /// `layer` with the experts in VRAM.
    fn layer_in_vram(&mut self, sel: &[usize], next: &[usize]) -> Result<()> {
        #[cfg(target_arch = "x86_64")]
        if let Some(c) = &mut self.cpu {
            // SAFETY: the kernel wrote it before the bell and waits for the answer.
            unsafe { c.experts.begin((self.mail.host_ptr() as *const u64).add(INPUT) as *const u16) };
            self.word(HAVE).store(0, Ordering::Relaxed);
        }
        let v = self.vram.as_mut().unwrap();
        v.poll()?;
        let mut left = Vec::with_capacity(sel.len());
        for &i in sel {
            if v.holds(i) {
                v.used[v.slot[i] as usize] = self.seq;
                self.score[i] += self.gain;
                self.stats.reads += 1;
                self.stats.hits += 1;
            } else {
                left.push(i);
            }
        }
        self.want(&left.iter().map(|&i| (i, 1.0)).collect::<Vec<_>>())?;
        self.vram.as_mut().unwrap().plan(left.len(), &self.score, self.guard, &[]);
        let mut theirs = Vec::new();
        let mut idle = Idle::new(self.nap);
        while !left.is_empty() {
            let late = left.clone();
            if self.leave_late(&mut left, sel) {
                theirs.extend(late);
                break;
            }
            let p = self.wait_any(left.iter().copied())?;
            let i = left[p];
            if self.offer_cpu(i, sel.iter().position(|&x| x == i).unwrap()) {
                theirs.push(left.swap_remove(p));
                idle = Idle::new(self.nap);
                continue;
            }
            if self.bus_full() {
                idle.wait();
                self.vram.as_mut().unwrap().poll()?;
                continue;
            }
            idle = Idle::new(self.nap);
            left.swap_remove(p);
            while !self.copy(i)? {
                let v = self.vram.as_mut().unwrap();
                let front = v.copies.front().context("no free slot in VRAM")?;
                front.2.synchronize()?;
                v.poll()?;
                v.plan(left.len() + 1, &self.score, self.guard, &[]);
            }
            let v = self.vram.as_mut().unwrap();
            v.used[v.slot[i] as usize] = self.seq;
        }
        #[cfg(target_arch = "x86_64")]
        let late = {
            let bits = self.cpu.as_ref().map_or(0, |c| c.late.iter().map(|l| 1u64 << l.1).sum());
            self.word(LATE).store(bits, Ordering::Relaxed);
            bits != 0
        };
        #[cfg(not(target_arch = "x86_64"))]
        let late = false;
        #[cfg(target_arch = "x86_64")]
        if let Some(c) = self.cpu.as_ref().filter(|_| !late) {
            c.experts.end(self.word(DONE), self.seq);
        }
        let mine: Vec<_> = sel.iter().copied().filter(|i| !theirs.contains(i)).collect();
        // The SSD is free while the last copies land. Not earlier: guessed reads would share its
        // bandwidth with those this layer waits for (Qwen4-35B, RTX 3050: 4 % slower, not 3 % faster).
        if !late {
            self.read_guessed(next);
        }
        let v = self.vram.as_mut().unwrap();
        let t0 = Instant::now();
        let mut idle = Idle::new(self.nap);
        while mine.iter().any(|&i| v.busy[v.slot[i] as usize]) {
            v.poll()?;
            if !mine.iter().any(|&i| v.busy[v.slot[i] as usize]) {
                break;
            }
            idle.wait();
        }
        self.stats.copy_wait += t0.elapsed();
        for (j, &i) in sel.iter().enumerate() {
            if theirs.contains(&i) {
                (0..4).for_each(|k| self.word(ADDR + 4 * j + k).store(0, Ordering::Relaxed));
                continue;
            }
            let v = self.vram.as_ref().unwrap();
            let at = v.base + v.slot[i] as u64 * self.stride as u64;
            for (k, p) in self.reader.file().entries()[i].parts.iter().enumerate() {
                self.word(ADDR + 4 * j + k).store(at + p, Ordering::Relaxed);
            }
        }
        Ok(())
    }

    /// Start a copy to the next planned VRAM slot. False if all candidates were used.
    fn copy(&mut self, i: usize) -> Result<bool> {
        let v = self.vram.as_mut().unwrap();
        let Some(s) = v.pool.take() else { return Ok(false) };
        let from = self.slot[i] as usize;
        // SAFETY: both slots hold any expert and live until the copy has ended (`Vram::drop`);
        // the host one is not refilled before (`load`), and the kernel is done with the VRAM one.
        let result = unsafe {
            cu::cuMemcpyHtoDAsync_v2(
                v.base + (s * self.stride) as u64,
                (self.slots.host_ptr() as *const u8).add(self.slots_off + from * self.stride) as *const std::ffi::c_void,
                self.reader.file().entries()[i].len,
                v.dma.cu_stream(),
            )
            .result()
        };
        if let Err(e) = result {
            if v.who[s] == NONE {
                v.pool.free.push(s);
            }
            return Err(e.into());
        }
        if v.who[s] != NONE {
            v.slot[v.who[s] as usize] = NONE;
        }
        (v.who[s], v.slot[i], v.busy[s]) = (i as u32, s as u32, true);
        let ev = v.dma.record_event(None)?;
        v.copies.push_back((s, from, ev));
        self.stats.copies += 1;
        Ok(true)
    }

    /// Start copying the guessed experts that have landed. An error is left to the layer.
    fn copy_ahead(&mut self) {
        self.settle();
        let Some(v) = self.vram.as_mut() else { return self.ahead.clear() };
        if v.poll().is_err() {
            return self.ahead.clear();
        }
        let capacity = self.ahead_max.saturating_sub(v.copies.len());
        if capacity == 0 {
            return;
        }
        let ready = |i: usize| self.slot[i] != NONE && !self.flying_slot[self.slot[i] as usize];
        let n = self.ahead.iter().filter(|&&i| ready(i)).take(capacity).count();
        if n == 0 {
            self.ahead.retain(|&i| self.slot[i] != NONE);
            return;
        }
        v.plan(n, &self.score, self.guard, &self.guess);
        let mut ahead = std::mem::take(&mut self.ahead);
        ahead.retain(|&i| {
            let s = self.slot[i];
            if s == NONE {
                return false;
            }
            if self.flying_slot[s as usize] || self.vram.as_ref().unwrap().copies.len() >= self.ahead_max {
                return true;
            }
            let _ = self.copy(i);
            false
        });
        self.ahead = ahead;
    }

    /// Forget expert `i`: its slot is empty.
    fn clear(&mut self, i: usize) {
        let s = std::mem::replace(&mut self.slot[i], NONE);
        if s != NONE {
            self.who[s as usize] = NONE;
            self.pool.free.push(s as usize);
        }
    }

    /// Drop the reads that have ended from `flying`.
    fn settle(&mut self) {
        let mut i = 0;
        while i < self.flying.len() {
            // A failed required read must reach wait(), even if we settle guesses
            // while making room for the rest of this batch.
            if !self.flying[i].1.ended() || (!self.flying[i].2 && self.flying[i].1.wait().is_err()) {
                i += 1;
            } else {
                let f = self.flying.swap_remove(i);
                let s = self.slot[f.0];
                if s != NONE {
                    self.flying_slot[s as usize] = false;
                }
                if f.2 && f.1.wait().is_err() {
                    self.clear(f.0);
                }
            }
        }
    }

    fn plan_reads(&mut self, n: usize, keep: &[usize]) -> Result<()> {
        if let Some(v) = &mut self.vram {
            v.poll()?;
        }
        self.pool.plan(n, &self.who[..self.who.len() - self.parked], &self.score, |s| {
            self.used[s] == self.now || self.flying_slot[s] || keep.contains(&(self.who[s] as usize)) || self.vram.as_ref().is_some_and(|v| v.reads(s))
        });
        Ok(())
    }

    /// Give expert `i` the next planned slot and start its read.
    fn load(&mut self, i: usize, guess: bool) -> Option<()> {
        let s = self.pool.take()?;
        if self.who[s] != NONE {
            self.slot[self.who[s] as usize] = NONE;
        }
        (self.who[s], self.slot[i]) = (i as u32, s as u32);
        self.submit(i, guess);
        Some(())
    }

    /// Read expert `i` into its slot.
    fn submit(&mut self, i: usize, guess: bool) {
        self.stats.bytes += self.reader.file().entries()[i].read_len() as u64;
        // SAFETY: slots are page aligned, hold any expert and outlive the reader. The GPU reads
        // this one only after a successful wait; until the read has ended the slot is not given to
        // another expert (`flying`).
        let s = self.slot[i] as usize;
        self.flying_slot[s] = true;
        let at = self.slots_off + s * self.stride;
        let t = unsafe { self.reader.submit(i, (self.slots.host_ptr() as *mut u8).add(at), guess) };
        self.flying.push((i, t, guess));
    }

    /// The step uses these experts (and how much each counts): give each a slot and start the
    /// reads that are missing.
    fn want(&mut self, sel: &[(usize, f64)]) -> Result<()> {
        let wanted = |i: usize| sel.iter().any(|x| x.0 == i);
        // Cancel unwanted guesses before settling so any that finished just before `cancel`
        // returned false are immediately retired and their slots can be reused.
        let mut i = 0;
        while i < self.flying.len() {
            let f = &self.flying[i];
            if f.2 && !wanted(f.0) && self.reader.cancel(&f.1) {
                let f = self.flying.swap_remove(i);
                self.stats.bytes -= self.reader.file().entries()[f.0].read_len() as u64;
                let s = self.slot[f.0];
                if s != NONE {
                    self.flying_slot[s as usize] = false;
                }
                self.clear(f.0);
            } else {
                i += 1;
            }
        }
        self.settle();
        self.stats.reads += sel.len() as u64;
        let mut missing = 0;
        // Those already here first, so that none of them is evicted for another.
        for &(i, weight) in sel {
            self.score[i] += self.gain * weight;
            if self.slot[i] != NONE {
                let s = self.slot[i] as usize;
                self.used[s] = self.now;
                self.stats.hits += !self.flying_slot[s] as u64;
            } else {
                missing += 1;
            }
        }
        for f in self.flying.iter_mut().filter(|f| f.2 && wanted(f.0)) {
            self.reader.promote(&f.1);
            f.2 = false;
        }
        if missing == 0 {
            return Ok(());
        }
        self.plan_reads(missing, &[])?;
        for &(i, _) in sel {
            if self.slot[i] == NONE {
                self.stats.late += 1;
                while self.load(i, false).is_none() {
                    if let Some(c) = self.vram.as_mut().and_then(|v| v.copies.front()) {
                        c.2.synchronize()?;
                        self.plan_reads(missing, &[])?;
                        continue;
                    }
                    let Some(p) = self.flying.iter().position(|f| !wanted(f.0)) else {
                        bail!("no free slot");
                    };
                    let (e, t, _) = self.flying.swap_remove(p);
                    let s = self.slot[e];
                    let t0 = Instant::now();
                    let res = t.wait();
                    self.stats.wait += t0.elapsed();
                    if s != NONE {
                        self.flying_slot[s as usize] = false;
                    }
                    if res.is_err() {
                        self.clear(e);
                    }
                    self.settle();
                    self.plan_reads(missing, &[])?;
                }
                missing -= 1;
                self.used[self.slot[i] as usize] = self.now;
            }
        }
        Ok(())
    }

    /// Wait until expert `i`, one of those of `want`, has landed.
    fn wait(&mut self, i: usize) -> Result<()> {
        while let Some(p) = self.flying.iter().position(|f| f.0 == i) {
            let (_, t, guess) = self.flying.swap_remove(p);
            let s = self.slot[i];
            let t0 = Instant::now();
            let res = t.wait();
            self.stats.wait += t0.elapsed();
            if s != NONE {
                self.flying_slot[s as usize] = false;
            }
            match res {
                Ok(()) => {}
                // Once more, as a needed one: its error counts.
                Err(_) if guess => self.submit(i, false),
                Err(e) => {
                    self.clear(i);
                    return Err(e);
                }
            }
        }
        ensure!(self.slot[i] != NONE, "expert {i} has no slot");
        Ok(())
    }

    /// Return the position of the first completed expert, consuming its ticket (including errors).
    pub(crate) fn wait_any(&mut self, experts: impl ExactSizeIterator<Item = usize> + Clone) -> Result<usize> {
        let first = experts.clone().next().context("empty expert batch")?;
        let slot = self.slot[first];
        if slot != NONE && !self.flying_slot[slot as usize] {
            return Ok(0);
        }
        if experts.len() == 1 {
            self.wait(first)?;
            return Ok(0);
        }
        loop {
            let seq = self.reader.done_seq();
            for (p, i) in experts.clone().enumerate() {
                let s = self.slot[i];
                ensure!(s != NONE, "expert {i} has no slot");
                if !self.flying_slot[s as usize] {
                    return Ok(p);
                }
                if self.flying.iter().any(|f| f.0 == i && f.1.ended()) {
                    self.wait(i)?;
                    return Ok(p);
                }
            }
            let t0 = Instant::now();
            self.reader.wait_done(seq);
            self.stats.wait += t0.elapsed();
        }
    }

    /// Wait until expert `e` of layer `l` has landed (after `start_layer`).
    pub(crate) fn wait_for(&mut self, l: usize, e: usize) -> Result<()> {
        self.wait(l * self.ne + e).context("streaming experts from the SSD")
    }

    /// Start reading the experts the kernel expects layer `l` to use. Only their timing depends
    /// on the guess: the layer's own routing decides what is computed.
    fn guess(&mut self, sel: Vec<usize>) {
        match &self.vram {
            Some(v) => {
                self.ahead.clear();
                self.ahead.extend(sel.iter().take(self.topk).copied().filter(|&i| !v.holds(i)));
                self.read_guessed(&sel);
                self.guess = sel;
                self.copy_ahead();
            }
            None => {
                self.read_ahead(&sel);
                self.guess = sel;
            }
        }
    }

    /// Read the guessed experts that are not in VRAM.
    fn read_guessed(&mut self, sel: &[usize]) {
        let v = self.vram.as_ref().unwrap();
        let miss: Vec<_> = sel.iter().copied().filter(|&i| !v.holds(i)).collect();
        self.read_ahead(&miss);
    }

    /// Read these experts when nothing needed is left to read.
    fn read_ahead(&mut self, sel: &[usize]) {
        self.settle();
        let missing = sel.iter().filter(|&&i| self.slot[i] == NONE).count();
        if missing == 0 || self.plan_reads(missing, sel).is_err() {
            return;
        }
        for &i in sel {
            // Without a free slot the layer reads the expert itself.
            if self.slot[i] == NONE {
                if self.load(i, true).is_none() {
                    break;
                }
                self.fetched.push(i);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expert_file::Writer;
    use cudarc::driver::CudaContext;

    fn expert_bytes(i: usize) -> Vec<u8> {
        (0..5000).map(|j| ((j * 37 + i * 13 + (j >> 7)) & 0xff) as u8).collect()
    }

    #[test]
    fn want_waits_for_flying_guesses_when_slots_are_tight() {
        if !CudaContext::device_count().is_ok_and(|n| n > 0) {
            eprintln!("no CUDA device: skipped");
            return;
        }
        let ctx = CudaContext::new(0).unwrap();
        ctx.bind_to_thread().unwrap();

        let (layers, ne, topk, threads) = (3usize, 16usize, 2usize, 8usize);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("tight.experts");
        let mut w = Writer::create(&path, "k", ne).unwrap();
        for l in 0..layers {
            for e in 0..ne {
                w.expert(&expert_bytes(l * ne + e), [0; 4]).unwrap();
            }
            w.end_layer(&[]).unwrap();
        }
        w.finish().unwrap();

        let file = Arc::new(ExpertFile::open(&path, "k").unwrap());
        let stride = file.entries()[0].read_len();
        // Exactly holds_a_layer() (ne + topk = 18) with threads = 8 > topk = 2.
        let mut ssd = SsdExperts::new_with_threads(file.clone(), (ne + topk) * stride, topk, ne, true, threads).unwrap();
        assert!(ssd.holds_a_layer());

        for round in 0..25 {
            // Queue 12 experts of layer 0 (4 * 12 >= 3 * 16 triggers read_ahead of layer 1's 16
            // experts into the remaining 6 slots).
            let used0: Vec<_> = (0..12).map(|e| ((e + round) % ne, 1)).collect();
            ssd.start_layer(0, &used0, 12).unwrap();
            for &(e, _) in &used0 {
                ssd.wait_for(0, e).unwrap();
                let (_, host) = ssd.place(0, e);
                // SAFETY: slot is live and wait_for completed.
                let got = unsafe { std::slice::from_raw_parts(host, 5000) };
                assert_eq!(got, expert_bytes(e).as_slice(), "round {round} layer 0 expert {e}");
            }
            // Now request all 16 experts of layer 1 while read_ahead guesses may still be flying
            // on worker threads.
            let used1: Vec<_> = (0..ne).map(|e| (e, 1)).collect();
            ssd.start_layer(1, &used1, ne).unwrap();
            let mut pending: Vec<_> = (0..used1.len()).collect();
            while !pending.is_empty() {
                let pos = ssd.wait_any(pending.iter().map(|&j| ne + used1[j].0)).unwrap();
                let e = used1[pending.swap_remove(pos)].0;
                assert!(ssd.is_ready(1, e));
                let (_, host) = ssd.place(1, e);
                // SAFETY: slot is live and wait_any completed.
                let got = unsafe { std::slice::from_raw_parts(host, 5000) };
                assert_eq!(got, expert_bytes(ne + e).as_slice(), "round {round} layer 1 expert {e}");
            }
        }

        // Park a tail containing both occupied and empty slots. No slot may be
        // returned twice when it comes back, even after a second park/unpark.
        let mut full = SsdExperts::new_with_threads(file.clone(), layers * ne * stride, topk, ne, false, threads).unwrap();
        let all: Vec<_> = (0..layers * ne).map(|i| (i, 1.0)).collect();
        full.now += 1;
        full.want(&all[..40]).unwrap();
        for i in 0..40 {
            full.wait(i).unwrap();
        }
        for _ in 0..2 {
            full.park(10 * stride).unwrap();
            assert!(full.pool.free.is_empty());
            full.unpark();
            assert_eq!(full.pool.free.len(), 10);
        }
        full.now += 1;
        full.want(&all).unwrap();
        for i in 0..all.len() {
            full.wait(i).unwrap();
            assert_eq!(full.who[full.slot[i] as usize], i as u32);
        }

        // Also test direct want() when guesses occupy more slots than remain free for wanted
        // experts (18 slots, 10 wanted experts of layer 2 + 8 flying guesses from layer 0/1).
        let mut tight = SsdExperts::new_with_threads(file, (ne + topk) * stride, topk, ne, true, threads).unwrap();
        for round in 0..25 {
            let guesses: Vec<_> = (0..10).map(|e| (e + round) % ne).collect();
            tight.read_ahead(&guesses);
            let want: Vec<_> = (0..ne).map(|e| (2 * ne + e, 1.0)).collect();
            tight.now += 1;
            tight.want(&want).unwrap();
            for &(idx, _) in &want {
                tight.wait(idx).unwrap();
                assert!(tight.is_ready(idx / ne, idx % ne));
                let (_, host) = tight.place(idx / ne, idx % ne);
                // SAFETY: slot is live and wait completed.
                let got = unsafe { std::slice::from_raw_parts(host, 5000) };
                assert_eq!(got, expert_bytes(idx).as_slice(), "direct round {round} expert {idx}");
            }
        }
    }
}
