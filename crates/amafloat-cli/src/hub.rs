//! Discover model files from the Hub, pin each download to one immutable revision.
use super::catalog::{Artifact, Model, root};
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    env, fs,
    io::Write,
    path::Path,
    process::{Command, Stdio},
};

pub fn shortcuts() -> BTreeMap<String, String> {
    serde_json::from_str(include_str!("shortcuts.json")).expect("bundled shortcuts")
}

fn valid(s: &str) -> bool {
    !s.is_empty() && !s.starts_with('.') && s.bytes().all(|c| c.is_ascii_alphanumeric() || b"._-".contains(&c))
}

fn repository(input: &str) -> Result<String> {
    let id = input.strip_prefix("https://huggingface.co/").or_else(|| input.strip_prefix("hf://")).unwrap_or(input).trim_end_matches('/');
    let repo = shortcuts().remove(&id.to_ascii_lowercase()).unwrap_or_else(|| id.into());
    ensure!(
        repo.split_once('/').is_some_and(|(a, b)| valid(a) && valid(b)),
        "Use a Hugging Face ID (owner/model), a model directory or a shortcut from 'amafloat models'."
    );
    Ok(repo)
}

// Keep credentials out of process arguments and never forward them across origins.
/// `progress`: a large file of this size, resumed if partly there, with a progress bar.
pub fn curl(url: &str, output: &Path, progress: Option<u64>) -> Result<()> {
    let bar = progress.filter(|_| crate::progress::enabled());
    let mut cmd = Command::new("curl");
    cmd.args(["-q", "--fail", "--location", "--proto", "=https", "--retry", "3", "--connect-timeout", "20", "--speed-time", "60", "--speed-limit", "1024"]);
    if progress.is_some() {
        cmd.args(["--continue-at", "-"]);
    }
    if progress.is_none() || bar.is_some() {
        cmd.args(["--silent", "--show-error"]);
    } else {
        cmd.arg("--progress-bar");
    }
    let token = env::var("HF_TOKEN").ok().filter(|v| !v.is_empty());
    if let Some(t) = &token {
        ensure!(t.bytes().all(|c| c.is_ascii_alphanumeric() || b"_-".contains(&c)), "Invalid HF_TOKEN");
        cmd.args(["--header", "@-"]).stdin(Stdio::piped());
    }
    let mut child = cmd.arg("--output").arg(output).arg(url).spawn().context("Install curl to download models")?;
    if let Some(t) = token {
        writeln!(child.stdin.take().unwrap(), "Authorization: Bearer {t}")?;
    }
    if let Some(size) = bar {
        let mut bar = crate::progress::Bar::new(size, output);
        while child.try_wait()?.is_none() {
            bar.draw();
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
    }
    ensure!(child.wait()?.success(), "Download failed for {url}. For private or gated models set HF_TOKEN and check access. Retry to resume.");
    Ok(())
}

#[derive(Deserialize)]
struct Snapshot {
    id: String,
    sha: String,
    siblings: Vec<Entry>,
}

#[derive(Deserialize)]
struct Entry {
    rfilename: String,
    size: u64,
    lfs: Option<Lfs>,
}
#[derive(Deserialize)]
struct Lfs {
    sha256: String,
}

fn parse(bytes: &[u8]) -> Result<Model> {
    let snapshot: Snapshot = serde_json::from_slice(bytes).context("Invalid model metadata from Hugging Face")?;
    let repo = repository(&snapshot.id)?;
    ensure!(snapshot.sha.len() == 40 && snapshot.sha.bytes().all(|b| b.is_ascii_hexdigit()), "Invalid Hub revision");
    let entries: Vec<_> = snapshot.siblings.into_iter().filter(|e| valid(&e.rfilename)).collect();
    let has = |name: &str| entries.iter().any(|e| e.rfilename == name);
    ensure!(has("config.json") && has("tokenizer.json"), "{repo} requires config.json and tokenizer.json at the repository root");
    let suffix = if entries.iter().any(|e| e.rfilename.ends_with(".amaf")) { ".amaf" } else { ".safetensors" };
    let standard = format!("model{suffix}");
    let single = has(&standard);
    let mut files = Vec::new();
    let sharded = entries.iter().any(|e| e.rfilename.starts_with("model-") && e.rfilename.ends_with(suffix));
    let mut weight_bytes = 0u64;
    for e in entries {
        let name = e.rfilename;
        if name.ends_with(suffix) {
            if (single && name != standard) || (!single && sharded && !name.starts_with("model-")) || name.starts_with("adapter_model") {
                continue;
            }
            weight_bytes = weight_bytes.checked_add(e.size).context("Invalid total weight size")?;
        } else if !matches!(name.as_str(), "config.json" | "tokenizer.json" | "tokenizer_config.json" | "generation_config.json" | "chat_template.jinja") {
            continue;
        }
        files.push(Artifact { name, size: e.size, sha256: e.lfs.map(|l| l.sha256) });
    }
    ensure!(weight_bytes > 0, "{repo} needs full .amaf or BF16 .safetensors weights");
    files.sort_by_key(|f| match f.name.as_str() {
        "config.json" => 0,
        name if name.ends_with(suffix) => 2,
        _ => 1,
    });
    let estimated = if suffix == ".amaf" { weight_bytes } else { weight_bytes / 3 * 2 };
    Ok(Model { repo, revision: snapshot.sha, weights_mib: estimated >> 20, files })
}

pub fn lookup(input: &str) -> Result<Model> {
    let repo = repository(input)?;
    let dir = root()?.join(crate::catalog::hex(&Sha256::digest(repo.as_bytes())));
    fs::create_dir_all(&dir)?;
    let snapshot = dir.join("snapshot.json");
    if snapshot.is_file() {
        return parse(&fs::read(snapshot)?);
    }
    let lock = fs::File::create(dir.join(".metadata.lock"))?;
    fs2::FileExt::try_lock_exclusive(&lock).context("Model lookup already in progress")?;
    let part = dir.join("snapshot.part");
    curl(&format!("https://huggingface.co/api/models/{repo}?blobs=true"), &part, None)?;
    let model = parse(&fs::read(&part)?)?;
    fs::rename(part, snapshot)?;
    Ok(model)
}

pub fn list(installed: bool) -> Result<()> {
    if !installed {
        println!("Use any compatible Hugging Face owner/model, local directory or shortcut:");
        for (key, id) in shortcuts() {
            println!("{key:<20} {id}");
        }
        return Ok(());
    }
    let root = root()?;
    println!("Installed models in {}", root.display());
    if root.is_dir() {
        for entry in fs::read_dir(&root)? {
            let path = entry?.path().join("snapshot.json");
            if let Ok(bytes) = fs::read(path)
                && let Ok(m) = parse(&bytes)
                && m.cached(&m.dir(&root))
            {
                println!("{}", m.repo);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn snapshot(files: &[&str]) -> Result<Model> {
        let siblings = files.iter().map(|name| serde_json::json!({"rfilename":name,"size":1024})).collect::<Vec<_>>();
        parse(&serde_json::to_vec(&serde_json::json!({"id":"someone/New-Model.1","sha":"a".repeat(40),"siblings":siblings}))?)
    }

    #[test]
    fn accepts_unknown_repos_and_rejects_traversal() {
        for input in ["someone/My-Model", "hf://someone/My-Model", "https://huggingface.co/someone/My-Model/"] {
            assert_eq!(repository(input).unwrap(), "someone/My-Model");
        }
        for input in ["../foo", "a/..", "x/y?foo", "x/y/z", "https://example.com/x/y", "a/b\\foo", "a/b%2Fc"] {
            assert!(repository(input).is_err());
        }
    }

    #[test]
    fn prefers_compressed_shards_and_only_fetches_model_data() {
        let m = snapshot(&["tokenizer.json", "model.safetensors", "config.json", "w1.amaf", "w2.amaf", "readme.md", "../x.amaf", "other/a.amaf"]).unwrap();
        assert_eq!(m.files.iter().map(|f| f.name.as_str()).collect::<Vec<_>>(), ["config.json", "tokenizer.json", "w1.amaf", "w2.amaf"]);
        let m = snapshot(&["config.json", "tokenizer.json", "model-01.safetensors", "model-02.safetensors", "adapter_model.safetensors"]).unwrap();
        assert_eq!(m.files.len(), 4);
        assert!(snapshot(&["config.json", "tokenizer.json", "model.gguf"]).is_err());
        assert!(snapshot(&["config.json", "model.amaf"]).is_err());
    }
}
