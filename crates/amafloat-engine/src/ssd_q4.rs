//! Qwen4 experts streamed from the SSD: page-locked slots in host memory hold the experts used
//! most, the others are read from an expert file while the kernel waits.
//!
//! The kernel's OP_ASK writes a layer's routing to a mailbox in mapped host memory and rings the
//! bell; `serve` brings the experts into slots, answers with their addresses and lets it go on.
//! Where an expert's bytes come from never changes the results.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering, fence};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail, ensure};
use cudarc::driver::{CudaEvent, CudaSlice, CudaStream, DevicePtr, sys as cu};

use crate::expert_file::{ExpertFile, Reader, Ticket};
use crate::fast::Pinned;

const NONE: u32 = u32::MAX;
/// Mailbox, in u64 words (kernels/q4.cuh `ask_op`): bell, routing (i32 [16]),
/// the next layer's expected routing (i32 [16]), answer, addresses [16][4].
const BELL: usize = 0;
const SEL: usize = 16;
const NEXT: usize = 24;
const ANSWER: usize = 32;
const ADDR: usize = 48;
const WORDS: usize = ADDR + 64;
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
    /// Per slot the last request (`seq`) that used it, and whether a copy into it is in flight.
    used: Vec<u64>,
    busy: Vec<bool>,
    /// Copies in flight: slot, the host slot read, the event after it.
    copies: Vec<(usize, usize, CudaEvent)>,
}

impl Vram {
    /// Forget the copies that have landed.
    fn poll(&mut self) -> Result<()> {
        let mut k = 0;
        while k < self.copies.len() {
            if self.copies[k].2.try_is_complete()? {
                self.busy[self.copies.swap_remove(k).0] = false;
            } else {
                k += 1;
            }
        }
        Ok(())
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

pub(crate) struct SsdExperts {
    // Before the slots it reads.
    vram: Option<Vram>,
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
    /// How many, the likeliest first; the first `topk` go to VRAM.
    width: usize,
    guess: Vec<usize>,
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
    /// Time the kernel waited for the SSD.
    pub wait: Duration,
    /// Experts copied to VRAM, and the time the kernel waited for such copies.
    pub copies: u64,
    pub copy_wait: Duration,
}

impl SsdExperts {
    /// `ram`: bytes of slots (at least one token's experts and the reads in flight, at most all).
    pub(crate) fn new(file: Arc<ExpertFile>, ram: usize, topk: usize, ne: usize, guesses: bool) -> Result<Self> {
        let threads = crate::fast_q4::env_or("AMAF_Q4_SSD_THREADS", 4usize).max(1);
        Self::new_with_threads(file, ram, topk, ne, guesses, threads)
    }

    pub(crate) fn new_with_threads(file: Arc<ExpertFile>, ram: usize, topk: usize, ne: usize, guesses: bool, threads: usize) -> Result<Self> {
        ensure!(topk <= 16, "at most 16 experts per token");
        let all = file.entries().len();
        let stride = file.entries().iter().map(|e| e.read_len()).max().context("no experts")?;
        let threads = threads.max(1);
        let least = (file.layers() * topk + if guesses { topk.max(crate::fast_q4::guess_width(topk)) + threads } else { 0 }).min(all);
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
            guard: 0,
            ahead: Vec::new(),
            nap: Duration::from_micros(crate::fast_q4::env_or("AMAF_Q4_SSD_NAP", 20u64)),
            ahead_max: crate::fast_q4::env_or("AMAF_Q4_SSD_AHEAD", 1usize).max(1),
            reader: Reader::new(file, threads)?,
            slots,
            slots_off,
            stride,
            slot: vec![NONE; all],
            who: vec![NONE; n],
            used: vec![0; n],
            flying_slot: vec![false; n],
            parked: 0,
            score: vec![0.0; all],
            gain: 1.0,
            decay,
            guesses,
            width: crate::fast_q4::guess_width(topk),
            guess: Vec::new(),
            flying: Vec::new(),
            mail: Pinned::zeroed(WORDS * 8)?,
            seq: 0,
            now: 0,
            topk,
            ne,
            stats: SsdStats::default(),
        })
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
            used: vec![0; n],
            busy: vec![false; n],
            copies: Vec::new(),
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
            if let Err(e) = self.layer(l) {
                // The kernel stops with a trap: without an answer it would wait forever. Wait for
                // the stream so the kernel has stopped touching `mail` and `slots` before `self`
                // can be dropped.
                self.word(ANSWER).store(ABORT, Ordering::Release);
                let _ = s.synchronize();
                return Err(e.context("streaming experts from the SSD"));
            }
            self.word(ANSWER).store(self.seq, Ordering::Release);
            // After this layer's own reads, while the GPU computes. NaN logits: no guess.
            if let Ok(next) = next {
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
        for f in std::mem::take(&mut self.flying) {
            let s = self.slot[f.0];
            if s != NONE && s as usize >= first {
                // Whether it succeeds does not matter: nobody waits for this expert.
                let _ = f.1.wait();
                self.flying_slot[s as usize] = false;
            } else {
                self.flying.push(f);
            }
        }
        for s in first..self.who.len() {
            if self.who[s] != NONE {
                self.clear(self.who[s] as usize);
            }
        }
        self.parked = k;
        // SAFETY: inside the slots.
        Some(unsafe { (self.slots.host_ptr() as *mut u8).add(self.slots_off + first * self.stride) })
    }

    pub(crate) fn unpark(&mut self) {
        self.parked = 0;
    }

    /// Whether every expert of a layer, and of the next one, has a slot: batched prompts.
    pub(crate) fn holds_a_layer(&self) -> bool {
        self.who.len() - self.parked >= self.ne + self.topk
    }

    /// A layer of a batched prompt of `n` tokens: start reading the experts it uses (expert,
    /// tokens). Nothing on the GPU reads experts of the layers before any more. Its GPU work
    /// may read an expert once `wait_for` returns.
    pub(crate) fn start_layer(&mut self, l: usize, used: &[(usize, usize)], n: usize) -> Result<()> {
        self.now += 1;
        self.guess.clear();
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

    fn layer(&mut self, l: usize) -> Result<()> {
        let sel = self.routing(SEL, l, self.topk)?;
        let first = &self.guess[..self.guess.len().min(self.topk)];
        self.stats.guesses += first.len() as u64;
        self.stats.right += first.iter().filter(|i| sel.contains(i)).count() as u64;
        self.guess.clear();
        self.ahead.clear();
        self.guard = self.seq;
        if self.vram.is_some() {
            return self.layer_in_vram(&sel);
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
    fn layer_in_vram(&mut self, sel: &[usize]) -> Result<()> {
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
        while !left.is_empty() {
            let p = loop {
                let seq = self.reader.done_seq();
                if let Some(p) = left.iter().position(|&i| {
                    let s = self.slot[i];
                    s != NONE && (!self.flying_slot[s as usize] || self.flying.iter().any(|f| f.0 == i && f.1.ended()))
                }) {
                    break p;
                }
                if !left.iter().any(|&i| self.flying.iter().any(|f| f.0 == i)) {
                    break 0;
                }
                let t0 = Instant::now();
                self.reader.wait_done(seq);
                self.stats.wait += t0.elapsed();
            };
            let i = left.swap_remove(p);
            self.wait(i)?;
            while !self.copy(i, &[])? {
                let v = self.vram.as_mut().unwrap();
                ensure!(!v.copies.is_empty(), "no free slot in VRAM");
                v.copies[0].2.synchronize()?;
                v.poll()?;
            }
            let v = self.vram.as_mut().unwrap();
            v.used[v.slot[i] as usize] = self.seq;
        }
        let v = self.vram.as_mut().unwrap();
        let t0 = Instant::now();
        let mut idle = Idle::new(self.nap);
        while sel.iter().any(|&i| v.busy[v.slot[i] as usize]) {
            loop {
                v.poll()?;
                if !sel.iter().any(|&i| v.busy[v.slot[i] as usize]) {
                    break;
                }
                idle.wait();
            }
        }
        self.stats.copy_wait += t0.elapsed();
        for (j, &i) in sel.iter().enumerate() {
            let v = self.vram.as_ref().unwrap();
            let at = v.base + v.slot[i] as u64 * self.stride as u64;
            for (k, p) in self.reader.file().entries()[i].parts.iter().enumerate() {
                self.word(ADDR + 4 * j + k).store(at + p, Ordering::Relaxed);
            }
        }
        Ok(())
    }

    /// Start copying expert `i`, which has landed in its host slot, to the VRAM slot of the
    /// expert used least of late. False: every slot is in use, being filled, or holds one of `keep`.
    fn copy(&mut self, i: usize, keep: &[usize]) -> Result<bool> {
        let v = self.vram.as_mut().unwrap();
        let mut best: Option<(f64, usize)> = None;
        for s in 0..v.who.len() {
            let e = v.who[s];
            let r = if e == NONE { -1.0 } else { self.score[e as usize] };
            if best.is_none_or(|b| r < b.0) && v.used[s] < self.guard && !v.busy[s] && (e == NONE || !keep.contains(&(e as usize))) {
                best = Some((r, s));
            }
        }
        let Some((_, s)) = best else { return Ok(false) };
        let from = self.slot[i] as usize;
        // SAFETY: both slots hold any expert and live until the copy has ended (`Vram::drop`);
        // the host one is not refilled before (`load`), and the kernel is done with the VRAM one.
        unsafe {
            cu::cuMemcpyHtoDAsync_v2(
                v.base + (s * self.stride) as u64,
                (self.slots.host_ptr() as *const u8).add(self.slots_off + from * self.stride) as *const std::ffi::c_void,
                self.reader.file().entries()[i].len,
                v.dma.cu_stream(),
            )
            .result()?;
        }
        if v.who[s] != NONE {
            v.slot[v.who[s] as usize] = NONE;
        }
        (v.who[s], v.slot[i], v.busy[s]) = (i as u32, s as u32, true);
        let ev = v.dma.record_event(None)?;
        v.copies.push((s, from, ev));
        self.stats.copies += 1;
        Ok(true)
    }

    /// Start copying the guessed experts that have landed. An error is left to the layer.
    fn copy_ahead(&mut self) {
        self.settle();
        if self.vram.as_mut().is_none_or(|v| v.poll().is_err()) {
            return self.ahead.clear();
        }
        let mut ahead = std::mem::take(&mut self.ahead);
        ahead.retain(|&i| {
            let s = self.slot[i];

            if s == NONE {
                return false;
            }

            if self.flying_slot[s as usize]
                || self.vram.as_ref().is_some_and(|v| v.copies.len() >= self.ahead_max)
            {
                return true;
            }

            let keep = std::mem::take(&mut self.guess);
            let _ = self.copy(i, &keep);
            self.guess = keep;

            false
        });

        self.ahead = ahead;
    }

    /// Forget expert `i`: its slot is empty.
    fn clear(&mut self, i: usize) {
        let s = std::mem::replace(&mut self.slot[i], NONE);
        if s != NONE {
            self.who[s as usize] = NONE;
        }
    }

    /// Drop the reads that have ended from `flying`.
    fn settle(&mut self) {
        let mut i = 0;
        while i < self.flying.len() {
            if !self.flying[i].1.ended() {
                i += 1;
            } else {
                let f = self.flying.swap_remove(i);
                let s = self.slot[f.0];
                if s != NONE {
                    self.flying_slot[s as usize] = false;
                }
                if f.1.wait().is_err() {
                    self.clear(f.0);
                }
            }
        }
    }

    /// Give expert `i` the slot of the expert used least of late, and start reading it. None:
    /// every slot is in use by this step, being filled, or holds one of `keep`.
    fn load(&mut self, i: usize, keep: &[usize], guess: bool) -> Option<()> {
        if let Some(v) = &mut self.vram {
            v.poll().ok()?;
        }
        let rank = |s: usize| if self.who[s] == NONE { -1.0 } else { self.score[self.who[s] as usize] };
        let busy = |s: usize| {
            let e = self.who[s] as usize;
            self.used[s] == self.now || self.flying_slot[s] || keep.contains(&e) || self.vram.as_ref().is_some_and(|v| v.reads(s))
        };
        // The best slot first, `busy` only when it matters: it is slower.
        let mut best: Option<(f64, usize)> = None;
        for s in 0..self.who.len() - self.parked {
            let r = rank(s);
            if best.is_none_or(|b| r < b.0) && !busy(s) {
                best = Some((r, s));
            }
        }
        let s = best?.1;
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
        // this one only after `wait_for`; until the read has ended the slot is not given to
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
        // Those already here first, so that none of them is evicted for another.
        for &(i, weight) in sel {
            self.score[i] += self.gain * weight;
            if self.slot[i] != NONE {
                let s = self.slot[i] as usize;
                self.used[s] = self.now;
                self.stats.hits += !self.flying_slot[s] as u64;
            }
        }
        for f in self.flying.iter_mut().filter(|f| f.2 && wanted(f.0)) {
            self.reader.promote(&f.1);
            f.2 = false;
        }
        for &(i, _) in sel {
            if self.slot[i] == NONE {
                self.stats.late += 1;
                while self.load(i, &[], false).is_none() {
                    if let Some(c) = self.vram.as_mut().and_then(|v| v.copies.first()) {
                        c.2.synchronize()?;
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
                }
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

    /// Wait until expert `e` of layer `l` has landed (after `start_layer`).
    pub(crate) fn wait_for(&mut self, l: usize, e: usize) -> Result<()> {
        self.wait(l * self.ne + e).context("streaming experts from the SSD")
    }

    /// Start reading the experts the kernel expects layer `l` to use. Only their timing depends
    /// on the guess: the layer's own routing decides what is computed.
    fn guess(&mut self, sel: Vec<usize>) {
        match &self.vram {
            Some(v) => {
                let miss: Vec<_> = sel.iter().copied().filter(|&i| !v.holds(i)).collect();
                self.ahead = sel.iter().take(self.topk).copied().filter(|&i| !v.holds(i)).collect();
                self.read_ahead(&miss);
                self.guess = sel;
                self.copy_ahead();
            }
            None => {
                self.read_ahead(&sel);
                self.guess = sel;
            }
        }
    }

    /// Read these experts when nothing needed is left to read.
    fn read_ahead(&mut self, sel: &[usize]) {
        self.settle();
        for &i in sel {
            // Without a free slot the layer reads the expert itself.
            if self.slot[i] == NONE && self.load(i, sel, true).is_none() {
                break;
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
            for &(e, _) in &used1 {
                ssd.wait_for(1, e).unwrap();
                let (_, host) = ssd.place(1, e);
                // SAFETY: slot is live and wait_for completed.
                let got = unsafe { std::slice::from_raw_parts(host, 5000) };
                assert_eq!(got, expert_bytes(ne + e).as_slice(), "round {round} layer 1 expert {e}");
            }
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
