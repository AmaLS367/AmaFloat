//! Routed experts on disk, packed as the GPU reads them, and a reader that streams single
//! experts past the page cache (`O_DIRECT`) into page-locked slots.
//!
//! File: experts at 4096-byte offsets, each layer followed by its `small` blob (what stays in
//! VRAM: slice offsets, code tables); then the index (JSON) and a 32-byte trailer:
//! index offset u64 | index length u64 | index CRC-32 u32 | 0 u32 | "AMAFEXP1".
//!
//! A patch is such a file for the layers an overlay changes: of each expert only the bytes from
//! its first changed page on; the pages before are read from the file it patches.

use std::collections::VecDeque;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};

use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};

/// Offsets, lengths and addresses of direct reads are multiples of this.
pub const ALIGN: usize = 4096;
const MAGIC: &[u8; 8] = b"AMAFEXP1";
const TRAILER: usize = 32;

/// Read all of `b` at byte `at`.
fn read_at(f: &File, b: &mut [u8], at: u64) -> std::io::Result<()> {
    #[cfg(unix)]
    return std::os::unix::fs::FileExt::read_exact_at(f, b, at);
    #[cfg(windows)]
    {
        let mut n = 0;
        while n < b.len() {
            match std::os::windows::fs::FileExt::seek_read(f, &mut b[n..], at + n as u64)? {
                0 => return Err(std::io::ErrorKind::UnexpectedEof.into()),
                r => n += r,
            }
        }
        Ok(())
    }
}

/// `path` opened for reads past the page cache, where the system and its file system can.
fn open_direct(path: &Path) -> Option<File> {
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::fs::OpenOptionsExt;
        std::fs::OpenOptions::new().read(true).custom_flags(libc::O_DIRECT).open(path).ok()
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = path;
        None
    }
}

/// One expert: where it is, its bytes and the offsets of its arrays from its start.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Entry {
    pub offset: u64,
    pub len: usize,
    pub crc: u32,
    pub parts: [u64; 4],
}

impl Entry {
    /// Bytes a direct read transfers: a slot must hold them.
    pub fn read_len(&self) -> usize {
        self.len.next_multiple_of(ALIGN)
    }
}

#[derive(Serialize, Deserialize)]
struct Blob {
    offset: u64,
    len: usize,
    crc: u32,
}

#[derive(Serialize, Deserialize)]
struct Index {
    /// What the file was made from (checkpoint, layout); another one is refused.
    key: String,
    /// Experts per layer.
    experts: usize,
    entries: Vec<Entry>,
    small: Vec<Blob>,
    /// Fingerprints of the tensors the experts were taken from.
    sources: Vec<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    patch: Option<Patched>,
}

/// What a patch replaces. Its entries' `len` is that of the replaced end, `crc` that of the
/// whole expert.
#[derive(Default, Serialize, Deserialize)]
struct Patched {
    /// Layers, in the order of the entries.
    layers: Vec<usize>,
    /// Per entry: bytes taken from the other file.
    heads: Vec<usize>,
}

static NEXT_TMP: AtomicU64 = AtomicU64::new(0);

/// Writes `<path>.tmp.<pid>.<n>`, renamed to `path` by `finish`: a file at `path` is complete.
pub struct Writer {
    out: BufWriter<File>,
    at: u64,
    path: PathBuf,
    tmp: PathBuf,
    index: Index,
    done: bool,
}

impl Writer {
    pub fn create(path: &Path, key: &str, experts: usize) -> Result<Self> {
        ensure!(experts > 0, "an expert file needs experts");
        remove_stale(path);
        let (tmp, file) = loop {
            let mut tmp = path.as_os_str().to_owned();
            tmp.push(format!(".tmp.{}.{}", std::process::id(), NEXT_TMP.fetch_add(1, Ordering::Relaxed)));
            let tmp = PathBuf::from(tmp);
            match std::fs::OpenOptions::new().write(true).create_new(true).open(&tmp) {
                Ok(f) => break (tmp, f),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e).with_context(|| format!("create {}", tmp.display())),
            }
        };
        let out = BufWriter::with_capacity(8 << 20, file);
        let index = Index { key: key.into(), experts, entries: Vec::new(), small: Vec::new(), sources: Vec::new(), patch: None };
        Ok(Self { out, at: 0, path: path.into(), tmp, index, done: false })
    }

    fn put(&mut self, b: &[u8]) -> Result<u64> {
        let pad = self.at.next_multiple_of(ALIGN as u64) - self.at;
        self.out.write_all(&[0u8; ALIGN][..pad as usize])?;
        let at = self.at + pad;
        self.out.write_all(b)?;
        self.at = at + b.len() as u64;
        Ok(at)
    }

    /// The next expert: its bytes and the offsets of its arrays.
    pub fn expert(&mut self, b: &[u8], parts: [u64; 4]) -> Result<()> {
        ensure!(!b.is_empty(), "an empty expert");
        let offset = self.put(b)?;
        self.index.entries.push(Entry { offset, len: b.len(), crc: crc32fast::hash(b), parts });
        Ok(())
    }

    /// The next expert of a patch: `b` whole, of which the first `head` bytes did not change.
    pub fn patched(&mut self, b: &[u8], parts: [u64; 4], head: usize) -> Result<()> {
        ensure!(head.is_multiple_of(ALIGN) && head < b.len(), "a patch starts on a page of the expert");
        let offset = self.put(&b[head..])?;
        self.index.entries.push(Entry { offset, len: b.len() - head, crc: crc32fast::hash(b), parts });
        self.index.patch.get_or_insert_default().heads.push(head);
        Ok(())
    }

    /// `end_layer` of a patch, for layer `l` of the file it patches.
    pub fn end_patched_layer(&mut self, l: usize, small: &[u8]) -> Result<()> {
        self.index.patch.get_or_insert_default().layers.push(l);
        self.end_layer(small)
    }

    /// Record the fingerprint of the next tensor the experts are taken from.
    pub fn source(&mut self, fingerprint: u32) {
        self.index.sources.push(fingerprint);
    }

    /// All experts of the layer are written: its `small` blob.
    pub fn end_layer(&mut self, small: &[u8]) -> Result<()> {
        ensure!(self.index.entries.len() == self.index.experts * (self.index.small.len() + 1), "a layer has {} experts", self.index.experts);
        let offset = self.put(small)?;
        self.index.small.push(Blob { offset, len: small.len(), crc: crc32fast::hash(small) });
        Ok(())
    }

    pub fn finish(mut self) -> Result<()> {
        let json = serde_json::to_vec(&self.index)?;
        let at = self.put(&json)?;
        // The file ends on a block: direct reads of its last experts stay inside it.
        let end = (at as usize + json.len() + TRAILER).next_multiple_of(ALIGN) - TRAILER;
        self.out.write_all(&vec![0u8; end - at as usize - json.len()])?;
        self.out.write_all(&at.to_le_bytes())?;
        self.out.write_all(&(json.len() as u64).to_le_bytes())?;
        self.out.write_all(&crc32fast::hash(&json).to_le_bytes())?;
        self.out.write_all(&[0u8; 4])?;
        self.out.write_all(MAGIC)?;
        self.out.flush()?;
        self.out.get_ref().sync_all()?;
        std::fs::rename(&self.tmp, &self.path).with_context(|| format!("rename to {}", self.path.display()))?;
        self.done = true;
        Ok(())
    }
}

impl Drop for Writer {
    fn drop(&mut self) {
        if !self.done {
            let _ = std::fs::remove_file(&self.tmp);
        }
    }
}

/// Delete the unfinished files of writers that were killed: each can be as large as the model.
fn remove_stale(path: &Path) {
    #[cfg(target_os = "linux")]
    if let (Some(dir), Some(name)) = (path.parent(), path.file_name().and_then(|n| n.to_str())) {
        let dir = if dir.as_os_str().is_empty() { Path::new(".") } else { dir };
        let prefix = format!("{name}.tmp.");
        for f in std::fs::read_dir(dir).into_iter().flatten().flatten() {
            let file = f.file_name();
            let ids = file.to_str().and_then(|n| n.strip_prefix(&prefix)).and_then(|r| r.split_once('.'));
            if let Some((Ok(pid), Ok(_))) = ids.map(|(p, n)| (p.parse::<u32>(), n.parse::<u64>()))
                && !Path::new("/proc").join(pid.to_string()).exists()
            {
                let _ = std::fs::remove_file(f.path());
            }
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _ = path;
}

/// Whether `a` and `b` refer to the same inode (guarding against rename between opens).
fn same_file(a: &File, b: &File) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        match (a.metadata(), b.metadata()) {
            (Ok(ma), Ok(mb)) => ma.dev() == mb.dev() && ma.ino() == mb.ino(),
            _ => false,
        }
    }
    #[cfg(not(unix))]
    {
        let _ = (a, b);
        false
    }
}

/// An open expert file. Experts are numbered `layer * experts + expert`.
pub struct ExpertFile {
    file: File,
    /// Bypasses the page cache (not on every file system).
    pub direct: bool,
    /// Check each expert's CRC-32 on its first read in this run.
    verify: bool,
    index: Index,
    /// Experts whose CRC has been checked (once per run).
    checked: Vec<AtomicBool>,
    patch: Option<Box<Patch>>,
}

/// An open patch: per expert the bytes that stay and where the rest is; per layer its `small`.
struct Patch {
    file: ExpertFile,
    ends: Vec<Option<(usize, usize)>>,
    small: Vec<Option<usize>>,
}

impl ExpertFile {
    /// Open `path`, made with the same `key`, verifying each expert's CRC-32 on first read.
    pub fn open(path: &Path, key: &str) -> Result<Self> {
        Self::open_with_verify(path, key, true)
    }

    /// The key `path` was made with (which checkpoint and layout).
    pub fn key(path: &Path) -> Result<String> {
        Ok(Self::read_index(path)?.2.key)
    }

    /// The file, its size and its verified index.
    fn read_index(path: &Path) -> Result<(File, u64, Index)> {
        let name = path.display();
        let plain = File::open(path).with_context(|| format!("open {name}"))?;
        let size = plain.metadata()?.len();
        ensure!(size >= TRAILER as u64, "{name}: not an expert file");
        let mut t = [0u8; TRAILER];
        read_at(&plain, &mut t, size - TRAILER as u64)?;
        ensure!(&t[24..] == MAGIC, "{name}: not an expert file, or cut short");
        let (at, len) = (u64::from_le_bytes(t[..8].try_into()?), u64::from_le_bytes(t[8..16].try_into()?));
        ensure!(at.checked_add(len).is_some_and(|e| e <= size - TRAILER as u64), "{name}: bad index");
        let mut json = vec![0u8; len as usize];
        read_at(&plain, &mut json, at)?;
        ensure!(crc32fast::hash(&json) == u32::from_le_bytes(t[16..20].try_into()?), "{name}: damaged index");
        let index: Index = serde_json::from_slice(&json)?;
        Ok((plain, size, index))
    }

    /// Open `path`, made with the same `key`. The index and `small` blobs are always verified;
    /// `verify` controls per-expert runtime CRC-32 checks on first read.
    pub fn open_with_verify(path: &Path, key: &str, verify: bool) -> Result<Self> {
        let name = path.display();
        let (plain, size, index) = Self::read_index(path)?;
        ensure!(index.key == key, "{name}: made from another checkpoint or for another GPU layout");
        ensure!(index.experts > 0 && index.entries.len() == index.experts * index.small.len(), "{name}: bad index");
        for e in &index.entries {
            let read_len = e.len.checked_next_multiple_of(ALIGN).with_context(|| format!("{name}: bad expert length"))?;
            let end = e.offset.checked_add(read_len as u64);
            ensure!(e.len > 0 && e.offset.is_multiple_of(ALIGN as u64) && end.is_some_and(|x| x <= size), "{name}: bad expert offset");
        }
        for b in &index.small {
            let read_len = b.len.checked_next_multiple_of(ALIGN).with_context(|| format!("{name}: bad small blob length"))?;
            let end = b.offset.checked_add(read_len as u64);
            ensure!(b.offset.is_multiple_of(ALIGN as u64) && end.is_some_and(|x| x <= size), "{name}: bad small blob offset");
        }
        let (file, direct) = match open_direct(path) {
            Some(f) if same_file(&plain, &f) => (f, true),
            _ => (plain, false),
        };
        let checked = index.entries.iter().map(|_| AtomicBool::new(false)).collect();
        Ok(Self { file, direct, verify, index, checked, patch: None })
    }

    /// Read the experts of the patch's layers with their new ends from now on.
    pub fn with_patch(mut self, file: ExpertFile) -> Result<Self> {
        let p = file.index.patch.as_ref().context("not a patch of an expert file")?;
        let ne = self.index.experts;
        ensure!(file.index.experts == ne && p.heads.len() == file.index.entries.len() && p.layers.len() == file.layers(), "expert patch: bad index");
        let (mut ends, mut small) = (vec![None; self.index.entries.len()], vec![None; self.layers()]);
        for (k, &l) in p.layers.iter().enumerate() {
            ensure!(l < self.layers() && small[l].is_none(), "expert patch: bad layer {l}");
            small[l] = Some(k);
            for x in 0..ne {
                let (new, head, old) = (&file.index.entries[k * ne + x], p.heads[k * ne + x], &mut self.index.entries[l * ne + x]);
                ensure!(head.is_multiple_of(ALIGN) && head <= old.read_len(), "expert patch: bad entry");
                ends[l * ne + x] = Some((head, k * ne + x));
                *old = Entry { offset: old.offset, len: head + new.len, crc: new.crc, parts: new.parts };
            }
        }
        self.patch = Some(Box::new(Patch { file, ends, small }));
        Ok(self)
    }

    pub fn entries(&self) -> &[Entry] {
        &self.index.entries
    }

    /// As given to `Writer::source`.
    pub fn sources(&self) -> &[u32] {
        &self.index.sources
    }

    pub fn layers(&self) -> usize {
        self.index.small.len()
    }

    /// Layer `l`'s `small` blob.
    pub fn small(&self, l: usize) -> Result<Vec<u8>> {
        if let Some(p) = &self.patch
            && let Some(k) = p.small[l]
        {
            return p.file.small(k);
        }
        let b = &self.index.small[l];
        let len = b.len.next_multiple_of(ALIGN);
        let mut v = vec![0u8; len + ALIGN];
        let o = v.as_ptr().align_offset(ALIGN);
        read_at(&self.file, &mut v[o..o + len], b.offset)?;
        let out = v[o..o + b.len].to_vec();
        ensure!(crc32fast::hash(&out) == b.crc, "expert file: layer {l} is damaged");
        Ok(out)
    }

    /// Expert `i`, checked.
    pub fn expert(&self, i: usize) -> Result<Vec<u8>> {
        let e = &self.index.entries[i];
        let mut v = vec![0u8; e.read_len() + ALIGN];
        let o = v.as_ptr().align_offset(ALIGN);
        self.read(i, &mut v[o..o + e.read_len()])?;
        ensure!(crc32fast::hash(&v[o..o + e.len]) == e.crc, "expert file: expert {i} is damaged");
        v.copy_within(o..o + e.len, 0);
        v.truncate(e.len);
        Ok(v)
    }

    /// Expert `i` into `dst`: aligned to `ALIGN`, `read_len` bytes.
    fn read(&self, i: usize, dst: &mut [u8]) -> Result<()> {
        self.read_piece(i, 0, dst)?;
        self.check(i, dst)
    }

    /// The bytes of expert `i` from `at` on into `dst`: all of it aligned to `ALIGN`. Not checked.
    fn read_piece(&self, i: usize, at: usize, dst: &mut [u8]) -> Result<()> {
        let e = &self.index.entries[i];
        match self.patch.as_ref().and_then(|p| Some((&p.file, p.ends[i]?))) {
            Some((patch, (head, k))) => {
                let (a, b) = dst.split_at_mut(head.saturating_sub(at).min(dst.len()));
                let r = if a.is_empty() { Ok(()) } else { read_at(&self.file, a, e.offset + at as u64) };
                let from = patch.index.entries[k].offset + at.saturating_sub(head) as u64;
                r.and_then(|()| if b.is_empty() { Ok(()) } else { read_at(&patch.file, b, from) })
            }
            None => read_at(&self.file, dst, e.offset + at as u64),
        }
        .with_context(|| format!("read expert {i}"))
    }

    /// Compare the bytes of expert `i` with its checksum, the first time it is read.
    fn check(&self, i: usize, dst: &[u8]) -> Result<()> {
        let e = &self.index.entries[i];
        if self.verify && !self.checked[i].load(Ordering::Relaxed) {
            ensure!(crc32fast::hash(&dst[..e.len]) == e.crc, "expert file: expert {i} is damaged");
            self.checked[i].store(true, Ordering::Relaxed);
        }
        Ok(())
    }
}

#[derive(Default)]
enum State {
    #[default]
    Pending,
    Done,
    Failed(String),
}

/// A read in flight.
#[derive(Clone, Default)]
pub struct Ticket(Arc<(Mutex<State>, Condvar)>);

impl Ticket {
    fn set(&self, r: Result<()>) {
        *self.0.0.lock().unwrap() = match r {
            Ok(()) => State::Done,
            Err(e) => State::Failed(format!("{e:#}")),
        };
        self.0.1.notify_all();
    }

    /// Wait until the bytes are there.
    pub fn wait(&self) -> Result<()> {
        let s = self.0.1.wait_while(self.0.0.lock().unwrap(), |s| matches!(s, State::Pending)).unwrap();
        match &*s {
            State::Failed(e) => bail!("{e}"),
            _ => Ok(()),
        }
    }

    /// The read has ended, well or not.
    pub fn ended(&self) -> bool {
        !matches!(*self.0.0.lock().unwrap(), State::Pending)
    }
}

struct Job {
    i: usize,
    dst: usize,
    ticket: Ticket,
    /// Bytes handed to threads so far.
    given: usize,
    left: Arc<Left>,
}

/// What is left of a read that several threads share.
struct Left {
    pieces: AtomicUsize,
    /// The first error.
    error: Mutex<Option<anyhow::Error>>,
}

/// A part of an expert for one thread.
struct Piece {
    i: usize,
    dst: usize,
    at: usize,
    len: usize,
    ticket: Ticket,
    left: Arc<Left>,
}

#[derive(Default)]
struct Queue {
    /// Experts a layer waits for, and guesses: read only when nothing waits.
    need: VecDeque<Job>,
    guess: VecDeque<Job>,
    stop: bool,
}

impl Queue {
    /// The next piece: the experts in order, so that the first one is whole first.
    fn next(&mut self, file: &ExpertFile, piece: usize) -> Option<Piece> {
        let q = if self.need.is_empty() { &mut self.guess } else { &mut self.need };
        let j = q.front_mut()?;
        let (at, all) = (j.given, file.entries()[j.i].read_len());
        let len = piece.min(all - at);
        j.given += len;
        let p = Piece { i: j.i, dst: j.dst, at, len, ticket: j.ticket.clone(), left: j.left.clone() };
        if at + len == all {
            q.pop_front();
        }
        Some(p)
    }
}

/// Threads that read experts, the needed ones first.
pub struct Reader {
    file: Arc<ExpertFile>,
    shared: Arc<(Mutex<Queue>, Condvar)>,
    done: Arc<(Mutex<u64>, Condvar)>,
    threads: Vec<std::thread::JoinHandle<()>>,
    piece: usize,
}

impl Reader {
    /// `piece`: bytes of one read (a multiple of `ALIGN`). A layer misses one or two experts at a
    /// time; an SSD is faster when it gets those as many small reads at once.
    pub fn new(file: Arc<ExpertFile>, threads: usize, piece: usize) -> Result<Self> {
        ensure!(piece > 0 && piece.is_multiple_of(ALIGN), "reads of {piece} bytes are not aligned");
        let shared = Arc::new((Mutex::new(Queue::default()), Condvar::new()));
        let done = Arc::new((Mutex::new(0), Condvar::new()));
        let mut me = Self { file, shared, done, threads: Vec::new(), piece };
        for n in 0..threads.max(1) {
            let (file, shared, done) = (me.file.clone(), me.shared.clone(), me.done.clone());
            me.threads.push(std::thread::Builder::new().name(format!("expert-io-{n}")).spawn(move || work(&file, &shared, &done, piece))?);
        }
        Ok(me)
    }

    pub fn file(&self) -> &ExpertFile {
        &self.file
    }

    /// Monotonic count of completed reads (for `wait_done`).
    pub fn done_seq(&self) -> u64 {
        *self.done.0.lock().unwrap()
    }

    /// Wait until at least one read completes after `seq`, returning the new count.
    pub fn wait_done(&self, seq: u64) -> u64 {
        let g = self.done.1.wait_while(self.done.0.lock().unwrap(), |s| *s == seq).unwrap();
        *g
    }

    /// Start reading expert `i` to `dst`.
    ///
    /// # Safety
    /// `dst` is aligned to `ALIGN` and points to `read_len` writable bytes that nothing else
    /// touches, and that stay allocated, until the ticket has ended or the reader is dropped.
    pub unsafe fn submit(&self, i: usize, dst: *mut u8, guess: bool) -> Ticket {
        assert!((dst as usize).is_multiple_of(ALIGN) && i < self.file.entries().len());
        let ticket = Ticket::default();
        let pieces = self.file.entries()[i].read_len().div_ceil(self.piece);
        let left = Arc::new(Left { pieces: AtomicUsize::new(pieces), error: Mutex::new(None) });
        let job = Job { i, dst: dst as usize, ticket: ticket.clone(), given: 0, left };
        let mut q = self.shared.0.lock().unwrap();
        if guess {
            q.guess.push_back(job)
        } else {
            q.need.push_back(job)
        };
        drop(q);
        if pieces > 1 {
            self.shared.1.notify_all();
        } else {
            self.shared.1.notify_one();
        }
        ticket
    }

    /// Drop a guess that no thread has started (true: nothing will be written).
    pub fn cancel(&self, t: &Ticket) -> bool {
        let mut q = self.shared.0.lock().unwrap();
        let p = q.guess.iter().position(|j| j.given == 0 && Arc::ptr_eq(&j.ticket.0, &t.0));
        p.and_then(|p| q.guess.remove(p)).is_some_and(|j| {
            j.ticket.set(Err(anyhow::anyhow!("cancelled")));
            true
        })
    }

    /// A guess turned out to be needed: read (the rest of) it before the other guesses.
    pub fn promote(&self, t: &Ticket) {
        let mut q = self.shared.0.lock().unwrap();
        if let Some(p) = q.guess.iter().position(|j| Arc::ptr_eq(&j.ticket.0, &t.0)) {
            let j = q.guess.remove(p).unwrap();
            q.need.push_back(j);
        }
    }
}

impl Drop for Reader {
    fn drop(&mut self) {
        self.shared.0.lock().unwrap().stop = true;
        self.shared.1.notify_all();
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
        let mut q = self.shared.0.lock().unwrap();
        let q = &mut *q;
        for j in q.need.drain(..).chain(q.guess.drain(..)) {
            j.ticket.set(Err(anyhow::anyhow!("the expert reader has stopped")));
        }
        let mut d = self.done.0.lock().unwrap();
        *d = d.wrapping_add(1);
        self.done.1.notify_all();
    }
}

fn work(file: &ExpertFile, shared: &(Mutex<Queue>, Condvar), done: &(Mutex<u64>, Condvar), piece: usize) {
    loop {
        let p = {
            let mut q = shared.0.lock().unwrap();
            loop {
                if q.stop {
                    return;
                }
                if let Some(p) = q.next(file, piece) {
                    break p;
                }
                q = shared.1.wait(q).unwrap();
            }
        };
        // SAFETY: `submit`'s contract; the pieces of an expert do not overlap.
        let dst = unsafe { std::slice::from_raw_parts_mut((p.dst + p.at) as *mut u8, p.len) };
        if let Err(e) = file.read_piece(p.i, p.at, dst) {
            p.left.error.lock().unwrap().get_or_insert(e);
        }
        if p.left.pieces.fetch_sub(1, Ordering::AcqRel) > 1 {
            continue;
        }
        let r = match p.left.error.lock().unwrap().take() {
            Some(e) => Err(e),
            // SAFETY: the same; this was the last piece, so nothing writes any more.
            None => file.check(p.i, unsafe { std::slice::from_raw_parts(p.dst as *const u8, file.entries()[p.i].read_len()) }),
        };
        p.ticket.set(r);
        let mut d = done.0.lock().unwrap();
        *d = d.wrapping_add(1);
        done.1.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bytes(i: usize) -> Vec<u8> {
        (0..3000 + i * 977).map(|j| (j * 31 + i * 7 + (j >> 8)) as u8).collect()
    }

    fn make(path: &Path) {
        let mut w = Writer::create(path, "key", 5).unwrap();
        for l in 0..3 {
            (0..5).for_each(|e| w.expert(&bytes(l * 5 + e), [0, e as u64, 2, 3]).unwrap());
            w.end_layer(&[l as u8; 5000]).unwrap();
        }
        w.finish().unwrap();
    }

    struct Buf(Vec<u8>, usize);

    impl Buf {
        fn new(len: usize) -> Self {
            let v = vec![0u8; len + ALIGN];
            let o = v.as_ptr().align_offset(ALIGN);
            Self(v, o)
        }
        fn ptr(&mut self) -> *mut u8 {
            self.0[self.1..].as_mut_ptr()
        }
    }

    #[test]
    fn experts_come_back_whole() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("x.experts");
        make(&p);
        let f = Arc::new(ExpertFile::open(&p, "key").unwrap());
        assert_eq!((f.layers(), f.entries().len(), f.entries()[7].parts), (3, 15, [0, 2, 2, 3]));
        assert_eq!(f.small(2).unwrap(), vec![2u8; 5000]);
        let r = Reader::new(f.clone(), 4, ALIGN).unwrap();
        for round in 0..20 {
            let mut bufs: Vec<_> = f.entries().iter().map(|e| Buf::new(e.read_len())).collect();
            // SAFETY: the buffers are aligned, large enough and outlive the waits below.
            let t: Vec<_> = bufs.iter_mut().enumerate().map(|(i, b)| unsafe { r.submit(i, b.ptr(), (i + round) % 2 == 0) }).collect();
            r.promote(&t[round % 15]);
            t.iter().for_each(|t| t.wait().unwrap());
            for (i, b) in bufs.iter().enumerate() {
                let want = bytes(i);
                assert!(b.0[b.1..b.1 + want.len()] == want, "expert {i}");
            }
        }
    }

    #[test]
    fn a_guess_read_in_part_is_not_cancelled() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("x.experts");
        make(&p);
        let f = ExpertFile::open(&p, "key").unwrap();
        let job = |i: usize| Job {
            i,
            dst: 0,
            ticket: Ticket::default(),
            given: 0,
            left: Arc::new(Left { pieces: AtomicUsize::new(f.entries()[i].read_len().div_ceil(ALIGN)), error: Mutex::new(None) }),
        };
        let mut q = Queue::default();
        q.guess.push_back(job(14));
        let first = q.next(&f, ALIGN).unwrap();
        assert_eq!((first.i, first.at, first.len), (14, 0, ALIGN));
        // What a layer needs goes between the pieces of a guess.
        q.need.push_back(job(3));
        let order: Vec<_> = std::iter::from_fn(|| q.next(&f, ALIGN)).map(|p| (p.i, p.at)).collect();
        let pages = |i: usize, from: usize| (from..f.entries()[i].read_len() / ALIGN).map(move |k| (i, k * ALIGN));
        assert!(pages(14, 0).count() > 2);
        assert_eq!(order, pages(3, 0).chain(pages(14, 1)).collect::<Vec<_>>());
        // With a piece given away, its slot may be written: `cancel` must leave it.
        q.guess.push_back(job(14));
        q.next(&f, ALIGN).unwrap();
        let t = q.guess[0].ticket.clone();
        let file = Arc::new(ExpertFile::open(&p, "key").unwrap());
        let r = Reader { file, shared: Arc::new((Mutex::new(q), Condvar::new())), done: Default::default(), threads: Vec::new(), piece: ALIGN };
        assert!(!r.cancel(&t) && !t.ended());
        r.promote(&t);
        assert_eq!(r.shared.0.lock().unwrap().need.len(), 1);
    }

    #[test]
    fn a_patch_replaces_the_ends_of_its_layers() {
        let dir = tempfile::tempdir().unwrap();
        let (p, q) = (dir.path().join("x.experts"), dir.path().join("x.patch"));
        let long = |i: usize, new: bool| -> Vec<u8> {
            let n = 9000 + i * 977 + if new { i * 1500 } else { 0 };
            (0..n).map(|j| (j * 31 + i * 7 + if new && j >= 8200 { 5 } else { 0 }) as u8).collect()
        };
        let mut w = Writer::create(&p, "key", 4).unwrap();
        for l in 0..3 {
            (0..4).for_each(|e| w.expert(&long(l * 4 + e, false), [0; 4]).unwrap());
            w.end_layer(&[l as u8; 5000]).unwrap();
        }
        w.finish().unwrap();
        // Layers 2 (from the third page on) and 0 (whole).
        let mut w = Writer::create(&q, "patch", 4).unwrap();
        for (l, head) in [(2, 2 * ALIGN), (0, 0)] {
            (0..4).for_each(|e| w.patched(&long(l * 4 + e, true), [1; 4], head).unwrap());
            w.end_patched_layer(l, &[9 + l as u8; 100]).unwrap();
        }
        w.finish().unwrap();
        assert!(ExpertFile::open(&p, "key").unwrap().with_patch(ExpertFile::open(&p, "key").unwrap()).is_err());
        let f = Arc::new(ExpertFile::open(&p, "key").unwrap().with_patch(ExpertFile::open(&q, "patch").unwrap()).unwrap());
        assert_eq!([0, 1, 2].map(|l| f.small(l).unwrap()[0]), [9, 1, 11]);
        for (i, piece) in (0..12).flat_map(|i| [ALIGN, 3 * ALIGN, 1 << 20].map(|p| (i, p))) {
            let r = Reader::new(f.clone(), 3, piece).unwrap();
            let want = long(i, !(4..8).contains(&i));
            assert_eq!(f.entries()[i].len, want.len());
            assert!(f.expert(i).unwrap() == want);
            let mut b = Buf::new(f.entries()[i].read_len());
            // SAFETY: aligned, large enough, outlives the wait.
            unsafe { r.submit(i, b.ptr(), false) }.wait().unwrap();
            assert!(b.0[b.1..b.1 + want.len()] == want, "expert {i}");
        }
    }

    #[test]
    fn bad_files_are_refused() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("x.experts");
        // Dropped before `finish`: nothing is left behind.
        drop(Writer::create(&p, "key", 5).unwrap());
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);
        make(&p);
        assert!(ExpertFile::open(&p, "other").is_err());
        let good = std::fs::read(&p).unwrap();
        std::fs::write(&p, &good[..good.len() - 1]).unwrap();
        assert!(ExpertFile::open(&p, "key").is_err());
        // One bit of expert 6 flipped: its read fails, the others do not.
        std::fs::write(&p, &good).unwrap();
        let at = ExpertFile::open(&p, "key").unwrap().entries()[6].offset as usize;
        let mut bad = good;
        bad[at + 100] ^= 4;
        std::fs::write(&p, &bad).unwrap();
        let f = Arc::new(ExpertFile::open(&p, "key").unwrap());
        let r = Reader::new(f.clone(), 2, ALIGN).unwrap();
        for i in 5..8 {
            let mut b = Buf::new(f.entries()[i].read_len());
            // SAFETY: as above.
            let t = unsafe { r.submit(i, b.ptr(), false) };
            assert_eq!(t.wait().is_ok(), i != 6);
        }
        // With verify = false, per-expert runtime CRC is skipped (index/small stay checked).
        let unv = Arc::new(ExpertFile::open_with_verify(&p, "key", false).unwrap());
        let ru = Reader::new(unv.clone(), 1, ALIGN).unwrap();
        let mut b = Buf::new(unv.entries()[6].read_len());
        // SAFETY: as above.
        let t = unsafe { ru.submit(6, b.ptr(), false) };
        assert!(t.wait().is_ok());
    }

    #[test]
    fn wait_done_advances_on_completion() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("x.experts");
        make(&p);
        let f = Arc::new(ExpertFile::open(&p, "key").unwrap());
        let r = Reader::new(f.clone(), 4, ALIGN).unwrap();
        let mut bufs: Vec<_> = f.entries().iter().map(|e| Buf::new(e.read_len())).collect();
        let mut seq = r.done_seq();
        assert_eq!(seq, 0);
        // SAFETY: buffers are aligned, large enough, and outlive the waits below.
        let mut pending: Vec<_> = bufs.iter_mut().enumerate().map(|(i, b)| (i, unsafe { r.submit(i, b.ptr(), false) })).collect();
        while !pending.is_empty() {
            let cur = r.done_seq();
            if let Some(pos) = pending.iter().position(|(_, t)| t.ended()) {
                let (_, t) = pending.swap_remove(pos);
                t.wait().unwrap();
            } else {
                seq = r.wait_done(cur);
            }
        }
        while seq < 15 {
            seq = r.wait_done(seq);
        }
        assert_eq!(r.done_seq(), 15);
        for (i, b) in bufs.iter().enumerate() {
            let want = bytes(i);
            assert!(b.0[b.1..b.1 + want.len()] == want, "expert {i}");
        }
    }

    #[test]
    fn concurrent_writers_do_not_clobber() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("x.experts");
        let n_threads = 6;
        let rounds = 8;
        std::thread::scope(|s| {
            for id in 0..n_threads {
                let p = &p;
                s.spawn(move || {
                    for r in 0..rounds {
                        let mut w = Writer::create(p, "key", 5).unwrap();
                        for l in 0..3 {
                            for e in 0..5 {
                                w.expert(&bytes(l * 5 + e), [0, e as u64, 2, 3]).unwrap();
                            }
                            w.end_layer(&[l as u8; 5000]).unwrap();
                        }
                        if (id + r) % 3 == 0 {
                            drop(w);
                        } else {
                            w.finish().unwrap();
                        }
                    }
                });
            }
        });
        let f = Arc::new(ExpertFile::open(&p, "key").unwrap());
        assert_eq!((f.layers(), f.entries().len()), (3, 15));
        assert_eq!(f.small(2).unwrap(), vec![2u8; 5000]);
        let r = Reader::new(f.clone(), 4, ALIGN).unwrap();
        for i in 0..15 {
            let mut b = Buf::new(f.entries()[i].read_len());
            // SAFETY: aligned, large enough, outlives wait.
            let t = unsafe { r.submit(i, b.ptr(), false) };
            t.wait().unwrap();
            let want = bytes(i);
            assert!(b.0[b.1..b.1 + want.len()] == want, "expert {i}");
        }
        let entries: Vec<_> = std::fs::read_dir(dir.path()).unwrap().map(|e| e.unwrap().file_name()).collect();
        assert_eq!(entries.len(), 1, "leftover temp files: {entries:?}");
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn unfinished_files_of_dead_writers_go() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("x.experts");
        // No process has this id: above the kernel's largest pid_max (2^22).
        let dead = dir.path().join("x.experts.tmp.4294967295.0");
        let keep = ["x.experts.tmp.1.0", "x.experts.tmp.note", "y.experts.tmp.4294967295.0"].map(|n| dir.path().join(n));
        std::fs::write(&dead, "x").unwrap();
        keep.iter().for_each(|k| std::fs::write(k, "x").unwrap());
        make(&p);
        assert!(!dead.exists() && p.exists() && keep.iter().all(|k| k.exists()));
    }

    #[test]
    fn bad_small_offsets_are_refused() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("x.experts");
        make(&p);
        let good = std::fs::read(&p).unwrap();
        let size = good.len();
        let t = &good[size - TRAILER..];
        let at = u64::from_le_bytes(t[..8].try_into().unwrap()) as usize;
        let len = u64::from_le_bytes(t[8..16].try_into().unwrap()) as usize;
        let orig_index: Index = serde_json::from_slice(&good[at..at + len]).unwrap();

        let rewrite = |idx: &Index, out: &Path| {
            let json = serde_json::to_vec(idx).unwrap();
            let mut buf = good[..at].to_vec();
            buf.extend_from_slice(&json);
            let end = (at + json.len() + TRAILER).next_multiple_of(ALIGN) - TRAILER;
            buf.resize(end, 0);
            buf.extend_from_slice(&(at as u64).to_le_bytes());
            buf.extend_from_slice(&(json.len() as u64).to_le_bytes());
            buf.extend_from_slice(&crc32fast::hash(&json).to_le_bytes());
            buf.extend_from_slice(&[0u8; 4]);
            buf.extend_from_slice(MAGIC);
            std::fs::write(out, buf).unwrap();
        };

        // Unaligned small blob offset.
        let mut idx: Index = serde_json::from_slice(&serde_json::to_vec(&orig_index).unwrap()).unwrap();
        idx.small[0].offset += 1;
        let bad = dir.path().join("unaligned.experts");
        rewrite(&idx, &bad);
        assert!(ExpertFile::open(&bad, "key").is_err());

        // Out-of-bounds small blob offset/length.
        let mut idx: Index = serde_json::from_slice(&serde_json::to_vec(&orig_index).unwrap()).unwrap();
        idx.small[0].offset = size as u64;
        let bad = dir.path().join("oob.experts");
        rewrite(&idx, &bad);
        assert!(ExpertFile::open(&bad, "key").is_err());

        // Concurrent rename while opening must never fail CRC due to fd/index mismatch.
        let p_alt = dir.path().join("alt.experts");
        let mut w = Writer::create(&p_alt, "key", 5).unwrap();
        for l in 0..3 {
            for e in 0..5 {
                w.expert(&bytes(100 + l * 5 + e), [0, e as u64, 2, 3]).unwrap();
            }
            w.end_layer(&[(l + 10) as u8; 5000]).unwrap();
        }
        w.finish().unwrap();
        let src_a = std::fs::read(&p).unwrap();
        let src_b = std::fs::read(&p_alt).unwrap();
        let stop = AtomicBool::new(false);
        std::thread::scope(|s| {
            let (p, stop, src_a, src_b) = (&p, &stop, &src_a, &src_b);
            let writer = s.spawn(move || {
                for r in 0..80 {
                    let tmp = p.with_extension(format!("swap.{r}"));
                    std::fs::write(&tmp, if r % 2 == 0 { src_a } else { src_b }).unwrap();
                    std::fs::rename(&tmp, p).unwrap();
                }
                stop.store(true, Ordering::Release);
            });
            while !stop.load(Ordering::Acquire) {
                let f = ExpertFile::open(p, "key").unwrap();
                let mut b = Buf::new(f.entries()[0].read_len());
                f.read(0, &mut b.0[b.1..b.1 + f.entries()[0].read_len()]).unwrap();
                let s0 = f.small(0).unwrap();
                let is_a = s0[0] == 0;
                assert_eq!(s0, vec![if is_a { 0u8 } else { 10u8 }; 5000]);
            }
            writer.join().unwrap();
        });
    }

    /// AMAF_BENCH_DIR=<dir on the SSD>: cold reads of 4.4 MiB experts, GB/s per thread count.
    #[test]
    #[ignore = "writes 2.2 GiB to AMAF_BENCH_DIR"]
    fn bench_reads() {
        let dir = tempfile::tempdir_in(std::env::var("AMAF_BENCH_DIR").unwrap()).unwrap();
        let p = dir.path().join("bench.experts");
        let (n, len) = (512usize, (44 << 20) / 10);
        let mut x = 1u64;
        let data: Vec<u8> = std::iter::repeat_with(|| {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (x >> 33) as u8
        })
        .take(len + n)
        .collect();
        let mut w = Writer::create(&p, "b", n).unwrap();
        (0..n).for_each(|e| w.expert(&data[e..e + len], [0; 4]).unwrap());
        w.end_layer(&[]).unwrap();
        w.finish().unwrap();
        for threads in [1, 2, 4, 8, 16] {
            let f = Arc::new(ExpertFile::open(&p, "b").unwrap());
            assert!(f.direct, "no O_DIRECT here");
            let r = Reader::new(f.clone(), threads, 256 << 10).unwrap();
            let mut slots: Vec<_> = (0..8).map(|_| Buf::new(f.entries()[0].read_len())).collect();
            let t0 = std::time::Instant::now();
            for g in 0..n / 8 {
                // Eight experts of a layer, scattered over the file.
                // SAFETY: as above.
                let t: Vec<_> = slots.iter_mut().enumerate().map(|(j, b)| unsafe { r.submit((g + j * 64) * 197 % n, b.ptr(), false) }).collect();
                t.iter().for_each(|t| t.wait().unwrap());
            }
            let s = t0.elapsed().as_secs_f64();
            println!("{threads} threads: {:.2} GB/s, {:.2} ms per 8 experts", (n * len) as f64 / s / 1e9, s * 8e3 / n as f64);
        }
    }
}
