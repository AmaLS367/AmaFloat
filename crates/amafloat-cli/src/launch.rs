use crate::catalog;
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::{env, io::IsTerminal, path::PathBuf, process::Command};

#[derive(clap::Args)]
pub struct Options {
    /// Hugging Face owner/model, local directory, weights file or shortcut.
    #[arg(default_value = "qwen3:0.6b")]
    model: String,
    /// Override automatic backend selection.
    #[arg(long, value_parser = ["cuda", "vulkan", "metal"])]
    backend: Option<String>,
    /// Override automatic context length.
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..))]
    ctx: Option<u32>,
    /// Ordered CUDA devices for layer parallelism, e.g. 0,1.
    #[arg(long)]
    gpus: Option<String>,
    /// Layer counts in device order, e.g. 10,18.
    #[arg(long, requires = "gpus")]
    gpu_layers: Option<String>,
    /// Keep the last N layers in host RAM; without a number, as many as do not fit in VRAM (CUDA builds).
    #[arg(long, value_name = "N", num_args = 0..=1, default_missing_value = "auto", value_parser = layers)]
    offload: Option<String>,
    /// Who computes with the offloaded layers: the GPU over PCIe, or the CPU on BF16 or compressed weights.
    #[arg(long, value_parser = ["pcie", "cpu", "cpu-hz"], requires = "offload")]
    offload_mode: Option<String>,
    /// Keep an approximation of every weight in VRAM and the bits that make it exact in host RAM: grid,
    /// grid-small (less VRAM, slower), or the top 3 or 4 mantissa bits. Less than half the VRAM, same
    /// greedy output (CUDA builds, attention-only models). Put the model before this option.
    #[arg(long, value_name = "MODE", num_args = 0..=1, default_missing_value = "3", value_parser = ["grid", "grid-small", "3", "4"], conflicts_with_all = ["offload", "gpus"])]
    bit_split: Option<String>,
    /// Apply an overlay (`amafloat mod overlay`): LoRA and other modifications, without changing the model.
    #[arg(long, value_name = "DIR")]
    overlay: Option<PathBuf>,
}

fn layers(v: &str) -> Result<String, String> {
    if v == "auto" || v.parse::<usize>().is_ok() { Ok(v.to_owned()) } else { Err("a number of layers or auto (put the model before --offload)".into()) }
}

pub enum Mode {
    Chat,
    Serve,
    Benchmark,
}

fn binary(name: &str) -> Result<PathBuf> {
    let path = env::current_exe()?.with_file_name(format!("amafloat-{name}{}", env::consts::EXE_SUFFIX));
    ensure!(path.is_file(), "Missing {}. Install the complete AmaFloat bundle or build amafloat-engine.", path.display());
    Ok(path)
}

#[derive(Deserialize)]
struct Device {
    backend: String,
    name: String,
    free_mib: Option<u64>,
}

fn probe(backend: Option<&str>, gpus: Option<&str>) -> Result<Device> {
    let mut cmd = Command::new(binary("run")?);
    cmd.args(["--model", ".", "--probe"]);
    if let Some(b) = backend {
        cmd.args(["--backend", b]);
    }
    if let Some(ids) = gpus {
        cmd.args(["--gpus", ids]);
    }
    let out = cmd.output().context("Cannot start amafloat-run. Check your GPU driver and runtime libraries.")?;
    ensure!(out.status.success(), "GPU check failed. Check your graphics driver and installed backend.\n{}", String::from_utf8_lossy(&out.stderr));
    let device: Device = serde_json::from_slice(&out.stdout).context("Install matching versions of amafloat and amafloat-run")?;
    Ok(device)
}

impl Device {
    fn describe(&self) -> String {
        format!("{} ({}){}", self.name, self.backend, self.free_mib.map(|m| format!(" · {m} MiB available")).unwrap_or_default())
    }
}

pub fn doctor() -> Result<()> {
    println!("Model cache: {}", catalog::root()?.display());
    for program in ["run", "serve"] {
        println!("{}", binary(program)?.display());
    }
    ensure!(Command::new("curl").args(["-q", "--version"]).output().is_ok_and(|o| o.status.success()), "Install curl for model downloads");
    eprintln!("{}", probe(None, None)?.describe());
    Ok(())
}

fn context(free: Option<u64>, weights: u64) -> u32 {
    match free.map(|n| n.saturating_sub(weights)) {
        Some(0..=511) => 1024,
        Some(512..=1023) => 2048,
        _ => 4096,
    }
}

pub fn start(options: Options, mode: Mode) -> Result<()> {
    let mut cmd = Command::new(binary(if matches!(mode, Mode::Serve) { "serve" } else { "run" })?);
    let path = PathBuf::from(&options.model);
    let single = path.is_file();
    let local = path.exists();
    if single {
        ensure!(
            matches!(path.extension().and_then(|s| s.to_str()), Some("amaf" | "safetensors")),
            "Expected .amaf or .safetensors weights alongside config.json and tokenizer.json"
        );
    }
    let model = if local { None } else { Some(crate::hub::lookup(&options.model)?) };
    let device = probe(options.backend.as_deref(), options.gpus.as_deref())?;
    // The chat shows the GPU in its header.
    let tui = matches!(mode, Mode::Chat) && std::io::stdin().is_terminal() && std::io::stdout().is_terminal();
    if !tui {
        eprintln!("{}", device.describe());
    }
    if let Some(ids) = options.gpus {
        cmd.args(["--gpus", &ids]);
    }
    if let Some(counts) = options.gpu_layers {
        cmd.args(["--gpu-layers", &counts]);
    };
    let offload = options.offload.is_some();
    if let Some(n) = options.offload {
        cmd.args(["--offload", &n]);
    }
    if let Some(m) = options.offload_mode {
        cmd.args(["--offload-mode", &m]);
    }
    if let Some(d) = options.overlay {
        cmd.arg("--overlay").arg(d);
    }
    let bit_split = options.bit_split;
    let estimate = model.as_ref().map_or(0, |m| m.weights_mib);
    let ctx = options.ctx.unwrap_or_else(|| context(device.free_mib, estimate));
    let dir = if let Some(m) = model {
        if let Some(free) = device.free_mib
            && free < estimate
            && !offload
            && bit_split.is_none()
        {
            eprintln!(
                "Estimated compressed weights: {estimate} MiB, available: {free} MiB. The model may not fit; CUDA builds can keep layers in host RAM (--offload)."
            );
        }
        if matches!(mode, Mode::Serve) {
            cmd.arg("--alias").arg(&options.model);
        }
        m.pull(&catalog::root()?, validate)?
    } else if single {
        let parent = path.canonicalize()?.parent().context("Weights need a model directory")?.to_path_buf();
        cmd.arg("--weights").arg(&path);
        parent
    } else {
        path
    };
    cmd.arg("--model").arg(&dir).args(["--backend", &device.backend, "--ctx", &ctx.to_string()]);
    match bit_split {
        Some(m) => cmd.args(["--bit-split", &m]),
        None => cmd.arg("--hz"),
    };
    if !single && std::fs::read_dir(&dir)?.flatten().any(|e| e.path().extension().is_some_and(|s| s == "amaf")) {
        cmd.arg("--weights").arg(&dir);
    }
    match mode {
        Mode::Chat => {
            cmd.args(["--interactive", "--gpu-name", &format!("{} ({})", device.name, device.backend)]);
            if !local {
                cmd.args(["--title", &options.model]);
            }
        }
        Mode::Benchmark => {
            cmd.args(["--ignore-eos", "--max-tokens", "128"]);
        }
        Mode::Serve => {}
    }
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        Err(cmd.exec().into())
    }
    #[cfg(not(unix))]
    {
        ensure!(cmd.status()?.success(), "AmaFloat engine stopped with an error");
        Ok(())
    }
}

#[test]
fn context_scales_with_headroom() {
    assert_eq!(context(Some(3000), 3100), 1024);
    assert_eq!(context(Some(3800), 3100), 2048);
    assert_eq!(context(Some(8000), 3100), 4096);
    assert_eq!(context(None, 3100), 4096);
}

pub fn validate(dir: &std::path::Path) -> Result<()> {
    ensure!(Command::new(binary("run")?).arg("--model").arg(dir).arg("--check-model").status()?.success(), "Unsupported model. Weight download skipped.");
    Ok(())
}
