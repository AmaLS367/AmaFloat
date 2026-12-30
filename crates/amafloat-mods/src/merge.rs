//! Writing a modified copy of an `.amaf` model.

use std::path::{Path, PathBuf};
use std::time::Instant;

use amafloat_core::codec::DEFAULT_BLOCK_SIZE;
use amafloat_core::container::{self, AmafFile, Payload, TensorEntry};
use anyhow::{Context, Result, ensure};
use serde_json::json;

use crate::exec::{Executor, free_ram};
use crate::model::{Model, Shard};
use crate::ops::Op;
use crate::plan::Plan;

#[derive(Clone, Copy, Debug)]
pub struct MergeOptions {
    /// Copy shards that do not change instead of hard-linking them.
    pub copy: bool,
    /// Read the result back: decode every changed tensor, compare the others' coded bytes.
    pub verify: bool,
}

impl Default for MergeOptions {
    fn default() -> Self {
        Self { copy: false, verify: true }
    }
}

#[derive(Clone, Debug, Default)]
pub struct MergeReport {
    pub changed: usize,
    pub kept: usize,
    pub changed_src_bytes: u64,
    pub changed_out_bytes: u64,
    /// Shards written, linked and copied whole.
    pub written: usize,
    pub linked: usize,
    pub copied: usize,
    /// New bytes on the disk.
    pub disk_bytes: u64,
    pub seconds: f64,
    /// Of which decoding, editing and verifying (the rest: coding and writing).
    pub decode_s: f64,
    pub edit_s: f64,
    pub verify_s: f64,
    pub notes: Vec<String>,
}

/// What a merge needs on the disk.
#[derive(Clone, Copy, Debug, Default)]
pub struct Space {
    /// Estimate of the new bytes, a little high.
    pub need: u64,
    pub free: u64,
}

/// Kept free besides the output.
const DISK_RESERVE: u64 = 256 << 20;

fn is_weights(p: &Path) -> bool {
    p.extension().and_then(|e| e.to_str()).is_some_and(|e| ["amaf", "safetensors", "gguf", "bin", "pt", "pth", "ckpt", "experts", "part"].contains(&e))
}

/// The closest directory above `p` that exists.
fn existing(p: &Path) -> PathBuf {
    let p = std::path::absolute(p).unwrap_or_else(|_| p.into());
    p.ancestors().find(|a| a.is_dir()).map_or_else(|| ".".into(), Path::to_path_buf)
}

fn same_disk(a: &Path, b: &Path) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        matches!((a.metadata(), b.metadata()), (Ok(x), Ok(y)) if x.dev() == y.dev())
    }
    #[cfg(not(unix))]
    {
        let _ = (a, b);
        false
    }
}

fn changes(s: &Shard, plan: &Plan) -> bool {
    s.file.manifest.tensors.iter().any(|t| plan.edits.contains_key(&t.name))
}

/// Size of the shard once rewritten. Edited weights code about as well as the old ones; a
/// replaced tensor may not compress at all.
fn estimate(s: &Shard, plan: &Plan) -> u64 {
    let more = |t: &TensorEntry| {
        let e = plan.edits.get(&t.name)?;
        let new = e.steps.iter().flat_map(|s| &s.ops).any(|o| matches!(o, Op::Replace { .. } | Op::Custom(_)));
        // Grid and wide codings only fit weights that happen to have that structure.
        let plain = matches!(t.payload, Payload::Bf16HiHuff { .. } | Payload::Raw { .. });
        Some(if new || !plain { t.src_len().saturating_sub(t.stored_bytes()) } else { t.stored_bytes() / 50 })
    };
    s.file.file_len() + s.file.manifest.tensors.iter().filter_map(more).sum::<u64>()
}

/// Disk space a merge to `out` takes, and what there is.
pub fn space(model: &Model, plan: &Plan, out: &Path, opts: &MergeOptions) -> Result<Space> {
    let at = existing(out);
    let link = !opts.copy && same_disk(&model.path, &at);
    let need = model
        .shards
        .iter()
        .map(|s| {
            if changes(s, plan) {
                estimate(s, plan)
            } else if link {
                0
            } else {
                s.file.file_len()
            }
        })
        .sum();
    Ok(Space { need, free: fs2::available_space(&at).with_context(|| at.display().to_string())? })
}

fn enough(sp: Space, out: &Path) -> Result<()> {
    let gb = |b: u64| b as f64 / 1e9;
    ensure!(
        sp.need + DISK_RESERVE <= sp.free,
        "not enough space at {}: the merged model needs about {:.2} GB (and {:.2} GB kept free), {:.2} GB are free; an overlay takes only the size of the modifications",
        existing(out).display(),
        gb(sp.need),
        gb(DISK_RESERVE),
        gb(sp.free)
    );
    Ok(())
}

/// Removes an unfinished output.
struct Partial(Option<PathBuf>);

impl Drop for Partial {
    fn drop(&mut self) {
        if let Some(p) = &self.0 {
            let _ = if p.is_dir() { std::fs::remove_dir_all(p) } else { std::fs::remove_file(p) };
        }
    }
}

fn copy_rest(from: &Path, to: &Path, skipped: &mut Vec<String>) -> Result<()> {
    for e in std::fs::read_dir(from)? {
        let p = e?.path();
        let name = p.file_name().context("file name")?.to_owned();
        let dst = to.join(&name);
        if name.to_string_lossy().starts_with(".cache") || name == ".git" {
            continue;
        }
        if p.is_dir() {
            std::fs::create_dir_all(&dst)?;
            copy_rest(&p, &dst, skipped)?;
        } else if is_weights(&p) {
            if p.extension().is_none_or(|e| e != "amaf") || dst.parent() != Some(to) || !dst.exists() {
                skipped.push(p.display().to_string());
            }
        } else {
            std::fs::copy(&p, &dst).with_context(|| format!("copy {}", p.display()))?;
        }
    }
    Ok(())
}

/// Write `model` with the plan's edits to `out`: a directory, or a file if the model is one.
/// It appears under its name only when complete. The model itself is never written to.
/// `progress` gets a line per shard.
pub fn merge(model: &Model, plan: &Plan, out: &Path, exec: &Executor, opts: &MergeOptions, mut progress: impl FnMut(&str)) -> Result<MergeReport> {
    let started = Instant::now();
    ensure!(!plan.edits.is_empty(), "nothing to change");
    ensure!(!out.exists(), "{} exists", out.display());
    let dir = model.path.is_dir();
    enough(space(model, plan, out, opts)?, out)?;
    let largest = plan.edits.keys().filter_map(|n| model.entry(n)).max_by_key(|(_, t)| t.src_len());
    if let (Some((_, t)), Some(free)) = (largest, free_ram()) {
        // Its bytes, and those of the coder.
        let need = t.src_len() / 10 * 23;
        ensure!(need < free, "{} needs about {} MiB of RAM to be coded, {} MiB are free", t.name, need >> 20, free >> 20);
    }

    let mut r = MergeReport::default();
    if let Some(parent) = out.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    let mut tmp = out.as_os_str().to_owned();
    tmp.push(".part");
    let tmp = PathBuf::from(tmp);
    ensure!(!tmp.exists(), "{} exists: another merge is running, or one was killed (then delete it)", tmp.display());
    if dir {
        std::fs::create_dir(&tmp).with_context(|| format!("create {}", tmp.display()))?;
    }
    let mut partial = Partial(Some(tmp.clone()));

    let place = |s: &Shard| -> Result<PathBuf> { Ok(if dir { tmp.join(s.path.file_name().context("file name")?) } else { tmp.clone() }) };
    let (changed, same): (Vec<&Shard>, Vec<&Shard>) = model.shards.iter().partition(|s| changes(s, plan));
    let count = changed.len();
    for (i, s) in changed.into_iter().enumerate() {
        let t0 = Instant::now();
        enough(Space { need: estimate(s, plan), free: fs2::available_space(existing(out))? }, out)?;
        let dst = place(s)?;
        let (mut decode, mut edit) = (0.0, 0.0);
        let w = container::rewrite(&s.file, &dst, DEFAULT_BLOCK_SIZE, |t| {
            let Some(e) = plan.edits.get(&t.name) else { return Ok(None) };
            let t1 = Instant::now();
            let mut data = vec![0u8; t.src_len() as usize];
            if e.verbatim(&t.dtype).is_none() {
                s.file.decode_tensor(t, &mut data)?;
            }
            let t2 = Instant::now();
            exec.apply(e, &t.dtype, &mut data)?;
            decode += (t2 - t1).as_secs_f64();
            edit += t2.elapsed().as_secs_f64();
            Ok(Some(data))
        })
        .with_context(|| s.path.display().to_string())?;
        std::fs::File::open(&dst)?.sync_all()?;
        let t3 = Instant::now();
        if opts.verify {
            verify(s, &dst, plan).with_context(|| format!("verify {}", dst.display()))?;
        }
        r.verify_s += t3.elapsed().as_secs_f64();
        r.decode_s += decode;
        r.edit_s += edit;
        r.changed += w.changed;
        r.kept += s.file.manifest.tensors.len() - w.changed;
        r.changed_src_bytes += w.changed_src_bytes;
        r.changed_out_bytes += w.changed_out_bytes;
        r.disk_bytes += w.out_bytes;
        r.written += 1;
        let name = s.path.file_name().unwrap_or_default().to_string_lossy();
        progress(&format!(
            "[{}/{count}] {name}: {} of {} tensors changed, {:.1} s",
            i + 1,
            w.changed,
            s.file.manifest.tensors.len(),
            t0.elapsed().as_secs_f64()
        ));
    }
    for s in same {
        let dst = place(s)?;
        r.kept += s.file.manifest.tensors.len();
        if !opts.copy && std::fs::hard_link(&s.path, &dst).is_ok() {
            r.linked += 1;
        } else {
            std::fs::copy(&s.path, &dst).with_context(|| format!("copy {}", s.path.display()))?;
            r.copied += 1;
            r.disk_bytes += s.file.file_len();
        }
    }
    if dir {
        let mut skipped = Vec::new();
        copy_rest(&model.path, &tmp, &mut skipped)?;
        if !skipped.is_empty() {
            r.notes.push(format!("other weights were left out: {}", skipped.join(", ")));
        }
        let mods: Vec<_> = plan
            .mods
            .iter()
            .map(|m| json!({"kind": m.kind, "file": m.path.file_name().map(|n| n.to_string_lossy()), "scale": m.scale, "tensors": m.tensors}))
            .collect();
        let doc = json!({"format": "amafloat-merge", "version": 1, "mods": mods, "changed": plan.edits.keys().collect::<Vec<_>>()});
        std::fs::write(tmp.join("amafloat_mods.json"), serde_json::to_vec_pretty(&doc)?)?;
    }
    std::fs::rename(&tmp, out).with_context(|| format!("rename to {}", out.display()))?;
    partial.0 = None;
    r.seconds = started.elapsed().as_secs_f64();
    Ok(r)
}

/// Changed tensors decode to what was computed (their CRC-32 was taken before coding); the
/// others are the same coded bytes.
fn verify(s: &Shard, dst: &Path, plan: &Plan) -> Result<()> {
    let new = AmafFile::open(dst)?;
    let (a, b) = (&s.file.manifest, &new.manifest);
    ensure!(a.source_header == b.source_header && a.tensors.len() == b.tensors.len(), "the header differs");
    for (t, u) in a.tensors.iter().zip(&b.tensors) {
        if plan.edits.contains_key(&t.name) {
            let mut buf = vec![0u8; u.src_len() as usize];
            new.decode_tensor(u, &mut buf)?;
        } else {
            ensure!(s.file.same_stored(t, &new, u)?, "{} differs", t.name);
        }
    }
    Ok(())
}
