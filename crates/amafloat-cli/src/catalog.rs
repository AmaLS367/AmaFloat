//! Cache Hugging Face snapshots and convert original weights one shard at a time.
use anyhow::{Context, Result, ensure};
use sha2::{Digest, Sha256};
use std::{
    env, fs,
    io::Read,
    path::{Path, PathBuf},
};

pub struct Model {
    pub repo: String,
    pub revision: String,
    pub weights_mib: u64,
    pub files: Vec<Artifact>,
}

pub struct Artifact {
    pub name: String,
    pub size: u64,
    pub sha256: Option<String>,
}

pub fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

pub fn root() -> Result<PathBuf> {
    if let Some(path) = env::var_os("AMAFLOAT_MODELS") {
        return Ok(path.into());
    }
    Ok(env::home_dir().context("Set AMAFLOAT_MODELS to a writable directory")?.join(".amafloat/models"))
}

impl Model {
    pub fn dir(&self, root: &Path) -> PathBuf {
        root.join(hex(&Sha256::digest(self.repo.as_bytes()))).join(&self.revision)
    }

    pub fn cached(&self, dir: &Path) -> bool {
        self.files.iter().all(|f| f.ready(dir))
    }

    pub fn pull(&self, root: &Path, validate: impl Fn(&Path) -> Result<()>) -> Result<PathBuf> {
        let dir = self.dir(root);
        if self.cached(&dir) {
            return Ok(dir);
        }
        fs::create_dir_all(&dir)?;
        let lock = fs::File::create(dir.join(".lock"))?;
        fs2::FileExt::try_lock_exclusive(&lock).context("Another download is using this model. Try again after it finishes.")?;
        let total = self.files.iter().fold(0u64, |n, f| n.saturating_add(f.size));
        eprintln!("{} · {:.2} GB{}", self.repo, total as f64 / 1e9, if self.files.iter().any(Artifact::convert) { " · compressing locally" } else { "" });
        for file in &self.files {
            if file.name == "config.json" {
                if !file.ready(&dir) {
                    self.fetch(file, &dir)?;
                }
                validate(&dir)?;
                continue;
            }
            if file.ready(&dir) {
                continue;
            }
            self.fetch(file, &dir)?;
        }
        Ok(dir)
    }
    fn fetch(&self, file: &Artifact, dir: &Path) -> Result<()> {
        let url = format!("https://huggingface.co/{}/resolve/{}/{}", self.repo, self.revision, file.name);
        let part = dir.join(format!("{}.part", file.name));
        file.download(&url, &part)?;
        let dst = file.destination(dir);
        if file.convert() {
            if crate::progress::enabled() {
                let _spin = crate::progress::Spinner::start("Compressing, lossless");
                super::write_atomic(&dst, |tmp| super::container::compress(&super::SafeTensorsFile::open(&part)?, tmp, super::DEFAULT_BLOCK_SIZE))?;
            } else {
                eprintln!("Compressing {} locally…", file.name);
                super::compress(&part, &dst, None, super::DEFAULT_BLOCK_SIZE)?;
            }
            fs::remove_file(part)?;
        } else {
            fs::rename(part, dst)?;
        }
        Ok(())
    }
}

impl Artifact {
    fn convert(&self) -> bool {
        self.name.ends_with(".safetensors")
    }
    fn destination(&self, dir: &Path) -> PathBuf {
        let path = dir.join(&self.name);
        if self.convert() { path.with_extension("amaf") } else { path }
    }
    fn ready(&self, dir: &Path) -> bool {
        fs::metadata(self.destination(dir)).is_ok_and(|m| m.is_file() && if self.convert() { m.len() > 0 } else { m.len() == self.size })
    }

    fn verify(&self, path: &Path) -> Result<()> {
        ensure!(path.metadata()?.len() == self.size, "Unexpected size for {}", self.name);
        if let Some(expected) = &self.sha256 {
            let mut hash = Sha256::new();
            let mut file = fs::File::open(path)?;
            let mut buf = vec![0; 1 << 20];
            loop {
                let n = file.read(&mut buf)?;
                if n == 0 {
                    break;
                }
                hash.update(&buf[..n]);
            }
            ensure!(hex(&hash.finalize()) == *expected, "SHA-256 mismatch for {}", self.name);
        }
        Ok(())
    }

    fn download(&self, url: &str, part: &Path) -> Result<()> {
        if self.size > 1_000_000 {
            eprintln!("{} ({:.1} MB)", self.name, self.size as f64 / 1e6);
        }
        if !part.metadata().is_ok_and(|m| m.len() == self.size) {
            crate::hub::curl(url, part, (self.size > 1_000_000).then_some(self.size))?;
        }
        let verified = {
            let _spin = (self.size > 1_000_000).then(|| crate::progress::Spinner::start("Verifying"));
            self.verify(part)
        };
        if let Err(e) = verified {
            fs::remove_file(part)?;
            return Err(e);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resume_verify_convert_and_reuse() -> Result<()> {
        let root = tempfile::tempdir()?;
        let mut m = Model { repo: "example/test".into(), revision: "abc".into(), weights_mib: 0, files: vec![] };
        let header = br#"{"weight":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]}}"#;
        let bytes = [&(header.len() as u64).to_le_bytes()[..], header, &[0, 1, 2, 3]].concat();
        m.files = vec![Artifact { name: "model.safetensors".into(), size: bytes.len() as u64, sha256: Some(hex(&Sha256::digest(&bytes))) }];
        let dir = m.dir(root.path());
        fs::create_dir_all(&dir)?;
        let part = dir.join("model.safetensors.part");
        fs::write(&part, vec![0; bytes.len()])?;
        assert!(m.pull(root.path(), |_| Ok(())).is_err());
        assert!(!part.exists());
        fs::write(&part, bytes)?;
        assert!(!m.cached(&dir));
        m.pull(root.path(), |_| Ok(()))?;
        assert!(!part.exists());
        assert!(m.cached(&dir));
        assert_eq!(dir, m.pull(root.path(), |_| Ok(()))?);
        crate::check(&dir)
    }
}
