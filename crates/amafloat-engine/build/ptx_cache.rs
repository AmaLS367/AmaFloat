//! Optional cache of compiled kernels: `AMAF_PTX_CACHE=<dir>` (unset: every build runs nvcc).
//!
//! An entry is keyed by all that decides the PTX: the preprocessed source (kernels, their
//! includes and the toolkit's headers), the nvcc arguments and the nvcc version. So profiles,
//! target directories and worktrees share entries, and an edit recompiles only the builds
//! whose code it reaches. Anything wrong with an entry or the directory means a normal compile.
//! `AMAF_PTX_CACHE_MB` (1536) bounds the size; the least recently used entries go first.
use std::{
    collections::hash_map::DefaultHasher,
    env, fs,
    hash::{Hash, Hasher},
    path::{Path, PathBuf},
    process::Command,
    time::SystemTime,
};

/// Last line of a complete entry, cut off when it is read.
const END: &str = "\n// amaf-ptx-cache: complete\n";

pub struct PtxCache {
    dir: PathBuf,
    nvcc: PathBuf,
    /// `nvcc --version` and the environment nvcc reads flags from.
    toolkit: String,
}

impl PtxCache {
    pub fn from_env(nvcc: &Path) -> Option<Self> {
        let dir = PathBuf::from(env::var_os("AMAF_PTX_CACHE").filter(|d| !d.is_empty())?);
        // Relative to the package otherwise, the working directory of build scripts.
        if !dir.is_absolute() || fs::create_dir_all(&dir).is_err() {
            println!("cargo:warning=AMAF_PTX_CACHE={}: not a usable absolute path, compiling without the cache", dir.display());
            return None;
        }
        let version = Command::new(nvcc).arg("--version").output().ok().filter(|o| o.status.success())?;
        let flags = ["NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS"].map(|v| env::var(v).unwrap_or_default());
        Some(Self { dir, nvcc: nvcc.into(), toolkit: format!("{}{flags:?}", String::from_utf8_lossy(&version.stdout)) })
    }

    /// Where the PTX of `src` compiled with `args` is or belongs; `None` if it does not preprocess
    /// (the real compile then reports the error).
    pub fn entry(&self, args: &[String], src: &str) -> Option<PathBuf> {
        let code = Command::new(&self.nvcc).arg("-E").args(args.iter().filter(|a| *a != "-ptx")).arg(src).output().ok()?;
        if !code.status.success() || code.stdout.is_empty() {
            return None;
        }
        let half = |seed: u8| {
            let mut h = DefaultHasher::new();
            (seed, &self.toolkit, args, src, &code.stdout).hash(&mut h);
            h.finish()
        };
        Some(self.dir.join(format!("{:016x}{:016x}.ptx", half(1), half(2))))
    }

    /// Copy a complete entry to `out`.
    pub fn load(&self, entry: &Path, out: &Path) -> bool {
        let Ok(text) = fs::read_to_string(entry) else { return false };
        let Some(ptx) = text.strip_suffix(END) else { return false };
        if let Ok(f) = fs::File::options().append(true).open(entry) {
            let _ = f.set_modified(SystemTime::now());
        }
        fs::write(out, ptx).is_ok()
    }

    /// Add `out`, as nvcc wrote it. Renamed into place: other builds never see half an entry.
    pub fn store(&self, entry: &Path, out: &Path) {
        let Ok(ptx) = fs::read_to_string(out) else { return };
        let tmp = entry.with_extension(format!("{}.tmp", std::process::id()));
        if fs::write(&tmp, ptx + END).and_then(|()| fs::rename(&tmp, entry)).is_err() {
            let _ = fs::remove_file(&tmp);
        }
    }

    /// Delete the least recently used entries beyond the size limit, never those used since `start`.
    pub fn prune(&self, start: SystemTime) {
        let limit = env::var("AMAF_PTX_CACHE_MB").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(1536) << 20;
        let Ok(dir) = fs::read_dir(&self.dir) else { return };
        let mut entries: Vec<(SystemTime, u64, PathBuf)> = dir
            .flatten()
            .filter(|e| {
                let name = e.file_name().to_string_lossy().into_owned();
                name.strip_suffix(".ptx").is_some_and(|k| k.len() == 32 && k.bytes().all(|b| b.is_ascii_hexdigit()))
            })
            .filter_map(|e| e.metadata().ok().and_then(|m| Some((m.modified().ok()?, m.len(), e.path()))))
            .collect();
        entries.sort();
        let mut size: u64 = entries.iter().map(|e| e.1).sum();
        for (used, len, path) in entries {
            if size <= limit || used >= start {
                break;
            }
            if fs::remove_file(path).is_ok() {
                size -= len;
            }
        }
    }
}
