//! The conversation cache: states of earlier chats in host RAM, the least recently used dropped
//! first. With `--cachez` a saved state can be used at once, as it is; a background thread then
//! compresses it and puts the small copy in its place.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::Ordering;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::Instant;

use amafloat_engine::snapshot::Snapshot;

use crate::worker::Metrics;

/// States waiting for compression, the one in work included; the next save waits. They are not
/// counted against the RAM limit, so this bounds how far it can be exceeded.
const MAX_WAITING: usize = 2;

/// A saved conversation state.
struct Slot {
    id: u64,
    tokens: Vec<u32>,
    /// The weights that computed it.
    variant: Option<usize>,
    snap: Arc<Snapshot>,
    used: Instant,
    /// Still to be compressed.
    waiting: bool,
}

#[derive(Default)]
struct State {
    slots: Vec<Slot>,
    next_id: u64,
    /// Jobs sent to the compressor and not finished (their slots may be gone).
    jobs: usize,
    /// No new job starts (`Cache::pause`).
    paused: bool,
}

struct Shared {
    state: Mutex<State>,
    /// A job finished, or `paused` changed.
    changed: Condvar,
    ram: usize,
    metrics: Arc<Metrics>,
}

pub struct Cache {
    shared: Arc<Shared>,
    max_slots: usize,
    /// Slots to compress (`--cachez`).
    compressor: Option<Sender<u64>>,
}

/// A state found by `Cache::find`.
pub struct Hit {
    pub id: u64,
    pub tokens: Vec<u32>,
    pub snap: Arc<Snapshot>,
}

impl Cache {
    pub fn new(max_slots: usize, ram: usize, metrics: Arc<Metrics>) -> Self {
        Cache { shared: Arc::new(Shared { state: Mutex::default(), changed: Condvar::new(), ram, metrics }), max_slots, compressor: None }
    }

    /// Compress the states saved from now on, in the background.
    pub fn compress(&mut self) -> std::io::Result<()> {
        let (tx, rx) = channel();
        let shared = self.shared.clone();
        // Threads of its own: restoring a chat and `--offload cpu` use the global pool.
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get().div_ceil(2));
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|i| format!("cachez-{i}"))
            .start_handler(|_| lower_priority())
            .build()
            .map_err(std::io::Error::other)?;
        std::thread::Builder::new().name("cachez".into()).spawn(move || shared.compressor(&rx, &pool))?;
        self.compressor = Some(tx);
        Ok(())
    }

    /// Start no compression until `pause(false)`: restoring a chat needs the CPU too, and next
    /// to a compression takes 1.7 times as long.
    pub fn pause(&self, on: bool) {
        self.shared.lock().paused = on;
        self.shared.changed.notify_all();
    }

    pub fn enabled(&self) -> bool {
        self.max_slots > 0
    }

    /// Drop the states that `tokens` extends.
    pub fn drop_prefixes(&self, tokens: &[u32], variant: Option<usize>) {
        let mut st = self.shared.lock();
        st.slots.retain(|s| s.variant != variant || !tokens.starts_with(&s.tokens));
        self.shared.count(&st);
    }

    /// Whether a saved state is less than `near` tokens short of `tokens`; keeps it fresh.
    pub fn has_near(&self, tokens: &[u32], variant: Option<usize>, near: usize) -> bool {
        let mut st = self.shared.lock();
        let s = st.slots.iter_mut().find(|s| s.variant == variant && tokens.starts_with(&s.tokens) && tokens.len() - s.tokens.len() < near);
        s.map(|s| s.used = Instant::now()).is_some()
    }

    pub fn save(&self, tokens: Vec<u32>, variant: Option<usize>, snap: Snapshot) {
        let sh = &*self.shared;
        let mut st = sh.lock();
        if st.jobs >= MAX_WAITING {
            let paused = std::mem::take(&mut st.paused);
            sh.changed.notify_all();
            st = sh.changed.wait_while(st, |st| st.jobs >= MAX_WAITING).unwrap();
            st.paused = paused;
        }
        let waiting = self.compressor.is_some();
        if !waiting && snap.bytes() > sh.ram {
            return;
        }
        while st.slots.len() >= self.max_slots {
            st.evict(|_| true);
        }
        let id = st.next_id;
        st.next_id += 1;
        st.slots.push(Slot { id, tokens, variant, snap: Arc::new(snap), used: Instant::now(), waiting });
        match &self.compressor {
            Some(tx) if tx.send(id).is_ok() => st.jobs += 1,
            _ => st.settle(id, sh.ram),
        }
        sh.count(&st);
    }

    /// The most that `score` gives the tokens and `rewind_floor` of a state of these weights.
    pub fn best(&self, variant: Option<usize>, score: impl Fn(&[u32], usize) -> usize) -> Option<usize> {
        self.shared.lock().slots.iter().filter(|s| s.variant == variant).map(|s| score(&s.tokens, s.snap.rewind_floor())).max()
    }

    /// The first state of these weights that `ok` accepts; keeps it fresh.
    pub fn find(&self, variant: Option<usize>, ok: impl Fn(&[u32], usize) -> bool) -> Option<Hit> {
        let mut st = self.shared.lock();
        let s = st.slots.iter_mut().find(|s| s.variant == variant && ok(&s.tokens, s.snap.rewind_floor()))?;
        s.used = Instant::now();
        Some(Hit { id: s.id, tokens: s.tokens.clone(), snap: s.snap.clone() })
    }

    pub fn remove(&self, id: u64) {
        let mut st = self.shared.lock();
        st.slots.retain(|s| s.id != id);
        self.shared.count(&st);
    }
}

impl State {
    /// Drop the least recently used slot of those `of` accepts; false: there is none.
    fn evict(&mut self, of: impl Fn(&Slot) -> bool) -> bool {
        let old = self.slots.iter().enumerate().filter(|(_, s)| of(s)).min_by_key(|(_, s)| s.used).map(|(i, _)| i);
        old.map(|i| self.slots.swap_remove(i)).is_some()
    }

    /// The slot has its final size: make the finished ones fit in `ram`, this one last to go.
    fn settle(&mut self, id: u64, ram: usize) {
        let Some(s) = self.slots.iter_mut().find(|s| s.id == id) else { return };
        s.waiting = false;
        if s.snap.bytes() > ram {
            self.slots.retain(|s| s.id != id);
            return;
        }
        while self.slots.iter().filter(|s| !s.waiting).map(|s| s.snap.bytes()).sum::<usize>() > ram && self.evict(|s| !s.waiting && s.id != id) {}
    }
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap()
    }

    fn compressor(&self, jobs: &Receiver<u64>, pool: &rayon::ThreadPool) {
        for id in jobs {
            // Gone already: replaced by a later state of its chat, or evicted.
            let st = self.changed.wait_while(self.lock(), |st| st.paused).unwrap();
            let snap = st.slots.iter().find(|s| s.id == id).map(|s| s.snap.clone());
            drop(st);
            // (A panic must not leave `save` waiting: the state stays as it is.)
            let small = snap.and_then(|s| catch_unwind(AssertUnwindSafe(|| pool.install(|| s.compressed()))).ok().flatten());
            let mut st = self.lock();
            if let (Some(z), Some(s)) = (small, st.slots.iter_mut().find(|s| s.id == id)) {
                s.snap = Arc::new(z);
            }
            st.settle(id, self.ram);
            st.jobs -= 1;
            self.count(&st);
            self.changed.notify_all();
        }
    }

    fn count(&self, st: &State) {
        let sum = |f: fn(&Snapshot) -> usize| st.slots.iter().map(|s| f(&s.snap) as u64).sum();
        self.metrics.slots.store(st.slots.len() as u64, Ordering::Relaxed);
        self.metrics.slot_bytes.store(sum(Snapshot::bytes), Ordering::Relaxed);
        self.metrics.slot_raw_bytes.store(sum(Snapshot::raw_bytes), Ordering::Relaxed);
    }
}

/// Let the threads that serve requests go first.
fn lower_priority() {
    // SAFETY: no pointers. On Linux "process" 0 is the calling thread (elsewhere the whole
    // process, so only here). A failure changes nothing.
    #[cfg(target_os = "linux")]
    unsafe {
        libc::setpriority(libc::PRIO_PROCESS, 0, 19);
    }
}

#[cfg(test)]
impl Cache {
    /// The tokens of the saved states, once nothing waits for compression.
    pub fn tokens(&self) -> Vec<Vec<u32>> {
        let st = self.shared.changed.wait_while(self.shared.lock(), |st| st.jobs > 0).unwrap();
        assert!(st.slots.iter().all(|s| !s.waiting));
        st.slots.iter().map(|s| s.tokens.clone()).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A state that compresses well, and its size.
    fn snap() -> (Snapshot, usize) {
        let s = Snapshot::synthetic(2048);
        let b = s.bytes();
        (s, b)
    }

    fn small() -> usize {
        snap().0.compressed().expect("compresses").bytes()
    }

    fn bytes(s: &Snapshot) -> Vec<u8> {
        let mut out = Vec::new();
        s.for_each_buffer(|b| out.extend_from_slice(b)).unwrap();
        out
    }

    fn cache(slots: usize, ram: usize) -> Cache {
        let mut c = Cache::new(slots, ram, Arc::default());
        c.compress().unwrap();
        c
    }

    #[test]
    fn compressed_in_the_background() {
        let c = cache(8, 1 << 30);
        c.save(vec![1, 2], None, snap().0);
        let hit = c.find(None, |_, _| true).expect("usable at once");
        assert_eq!(c.tokens(), [[1, 2]]);
        let later = c.find(None, |_, _| true).unwrap();
        assert_eq!((later.id, later.snap.bytes()), (hit.id, small()));
        let want = bytes(&snap().0);
        assert!(bytes(&hit.snap) == want && bytes(&later.snap) == want, "same state before and after");
        let m = &c.shared.metrics;
        assert_eq!((m.slot_bytes.load(Ordering::Relaxed), m.slot_raw_bytes.load(Ordering::Relaxed)), (small() as u64, snap().1 as u64));
    }

    #[test]
    fn ram_limit_counts_compressed_states() {
        // Room for three compressed states, not for three plain ones.
        let ram = 3 * small() + 100;
        assert!(ram < 3 * snap().1);
        let c = cache(8, ram);
        for t in 0..5 {
            c.save(vec![t], None, snap().0);
        }
        let mut t = c.tokens();
        t.sort();
        assert_eq!(t, [[2], [3], [4]], "the oldest go first");
        // One that does not fit even compressed is not kept, and evicts nothing.
        let c = cache(8, small() - 1);
        c.save(vec![7], None, snap().0);
        assert!(c.tokens().is_empty());
    }

    #[test]
    fn a_state_dropped_while_waiting_stays_dropped() {
        let c = cache(8, 1 << 30);
        for t in 1..20u32 {
            // Each turn's checkpoint replaces the last one.
            let tokens: Vec<u32> = (0..t).collect();
            c.drop_prefixes(&tokens, None);
            c.save(tokens, None, snap().0);
        }
        assert_eq!(c.tokens(), [(0..19).collect::<Vec<u32>>()]);
    }

    #[test]
    fn a_pause_holds_compression_back_but_never_a_save() {
        let c = cache(8, 1 << 30);
        c.pause(true);
        c.save(vec![0], None, snap().0);
        std::thread::sleep(std::time::Duration::from_millis(50));
        assert_eq!(c.find(None, |_, _| true).unwrap().snap.bytes(), snap().1, "not started");
        for t in 1..5 {
            c.save(vec![t], None, snap().0);
        }
        assert!(c.shared.lock().paused);
        c.pause(false);
        assert_eq!(c.tokens().len(), 5);
        assert_eq!(c.shared.metrics.slot_bytes.load(Ordering::Relaxed), 5 * small() as u64);
    }

    #[test]
    fn plain_cache_stays_within_ram() {
        let b = snap().1;
        let c = Cache::new(8, 2 * b, Arc::default());
        for t in 0..4 {
            c.save(vec![t], None, snap().0);
        }
        let mut t = c.tokens();
        t.sort();
        assert_eq!(t, [[2], [3]]);
        assert_eq!(c.find(None, |_, _| true).unwrap().snap.bytes(), b);
    }
}
