//! `amafloat mod`: LoRA and other modifications of `.amaf` models.

use std::path::{Path, PathBuf};
use std::time::Instant;

use amafloat_mods::{Device, Executor, Limits, MergeOptions, ModSpec, Model, Overlay, Plan, Registry, disk_space, merge};
use anyhow::{Result, ensure};
use clap::{Args, Subcommand, ValueEnum};

use crate::gb;

#[derive(Args)]
pub struct Mods {
    /// A modification: [KIND:]PATH[@SCALE], in the order they apply. LoRA / rsLoRA / DoRA, IA3 and Heretic
    /// files are recognized; whole tensors need their kind: delta:PATH (added) or replace:PATH.
    #[arg(short = 'm', long = "mod", value_name = "[KIND:]PATH[@SCALE]")]
    mods: Vec<String>,
}

impl Mods {
    fn specs(&self, registry: &Registry) -> Result<Vec<ModSpec>> {
        self.mods.iter().map(|m| ModSpec::parse(m, registry)).collect()
    }
}

#[derive(Clone, Copy, ValueEnum)]
pub enum On {
    /// The GPU if there is one with room, else the CPU.
    Auto,
    Cuda,
    Cpu,
}

#[derive(Subcommand)]
pub enum Cmd {
    /// Check modifications against a model and show what they would change. Writes nothing.
    Info {
        /// An .amaf file or a directory of them.
        model: PathBuf,
        #[command(flatten)]
        mods: Mods,
        /// One row per tensor.
        #[arg(long)]
        tensors: bool,
    },
    /// Write a new .amaf model with the modifications applied.
    Merge {
        /// An .amaf file or a directory of them; it is only read.
        model: PathBuf,
        /// The new model: a directory, or a file if the model is one.
        output: PathBuf,
        #[command(flatten)]
        mods: Mods,
        /// Apply this overlay's modifications, before those of -m.
        #[arg(long, value_name = "DIR")]
        overlay: Option<PathBuf>,
        #[arg(long, value_enum, default_value = "auto")]
        device: On,
        /// Most VRAM to use, MiB (default: half of what is free).
        #[arg(long, value_name = "MIB")]
        vram: Option<usize>,
        /// Most RAM for blocks edited on the CPU, MiB (default: a quarter of what is free).
        #[arg(long, value_name = "MIB")]
        ram: Option<usize>,
        /// Copy files without changes instead of hard-linking them.
        #[arg(long)]
        copy: bool,
        /// Do not read the result back.
        #[arg(long)]
        no_verify: bool,
    },
    /// Keep modifications beside a model; `run`, `serve` and `benchmark` apply them with --overlay DIR.
    Overlay {
        /// An .amaf file or a directory of them; it is only read.
        model: PathBuf,
        /// The overlay: a new directory.
        dir: PathBuf,
        #[command(flatten)]
        mods: Mods,
        /// Refer to the modification files where they are instead of copying them.
        #[arg(long)]
        link: bool,
    },
    /// Switch a modification of an overlay on or off, or change its scale.
    Set {
        dir: PathBuf,
        /// Its name in `amafloat mod list`.
        name: String,
        #[arg(long, allow_negative_numbers = true)]
        scale: Option<f32>,
        #[arg(long, conflicts_with = "off")]
        on: bool,
        #[arg(long)]
        off: bool,
    },
    /// The modifications of an overlay.
    List { dir: PathBuf },
}

fn print(plan: &Plan) {
    for m in &plan.mods {
        println!("{:<8} {} @ {}: {} tensors", m.kind, m.path.display(), m.scale, m.tensors);
        m.notes.iter().for_each(|n| println!("         {n}"));
    }
}

fn list(o: &Overlay) {
    for m in &o.mods {
        println!("{:<4} {:<8} {} @ {}", if m.enabled { "on" } else { "off" }, m.kind, m.name, m.scale);
    }
    println!("{:.1} MB", o.bytes() as f64 / 1e6);
}

pub fn run(cmd: Cmd) -> Result<()> {
    let registry = Registry::default();
    match cmd {
        Cmd::Info { model, mods, tensors } => {
            let model = Model::open(&model)?;
            let mods = mods.specs(&registry)?;
            ensure!(!mods.is_empty(), "no modifications (-m)");
            let plan = Plan::new(&model.space, &mods, &registry)?;
            print(&plan);
            let (mut raw, mut coded) = (0, 0);
            for (name, e) in &plan.edits {
                let Some((_, t)) = model.entry(name) else { continue };
                raw += t.src_len();
                coded += t.stored_bytes();
                if tensors {
                    let ops: Vec<_> = e.steps.iter().flat_map(|s| s.ops.iter().map(|o| o.name())).collect();
                    let ops = if ops.len() > 8 { format!("{} operations", ops.len()) } else { ops.join(" ") };
                    println!("  {name}  {} {:?}  {ops}", t.dtype, t.shape);
                }
            }
            let at = model.path.canonicalize()?;
            let need = disk_space(&model, &plan, at.parent().unwrap_or(&at), &MergeOptions::default())?;
            println!("{} of {} tensors change: {} ({} compressed)", plan.edits.len(), model.space.len(), gb(raw), gb(coded));
            println!("merge on the model's disk: about {}, {} free", gb(need.need), gb(need.free));
            Ok(())
        }
        Cmd::Merge { model, output, mods, overlay, device, vram, ram, copy, no_verify } => {
            let model = Model::open(&model)?;
            let mut specs = Vec::new();
            if let Some(d) = &overlay {
                let o = Overlay::open(d)?;
                o.check_base(&model.space, |n| model.read(n), &registry)?;
                specs = o.specs();
            }
            specs.extend(mods.specs(&registry)?);
            ensure!(!specs.is_empty(), "no modifications (-m or --overlay)");
            let plan = Plan::new(&model.space, &specs, &registry)?;
            print(&plan);
            let device = match device {
                On::Auto => Device::Auto,
                On::Cuda => Device::Cuda,
                On::Cpu => Device::Cpu,
            };
            let exec = Executor::new(device, Limits { ram: ram.map(|m| m << 20), vram: vram.map(|m| m << 20) })?;
            println!("editing on {}", exec.gpu_name().unwrap_or_else(|| "the CPU".into()));
            let r = merge(&model, &plan, &output, &exec, &MergeOptions { copy, verify: !no_verify }, |l| println!("{l}"))?;
            let s = exec.stats();
            println!("{} tensors changed: {} -> {} compressed; {} kept as they were", r.changed, gb(r.changed_src_bytes), gb(r.changed_out_bytes), r.kept);
            println!("{} files written, {} linked, {} copied; {} on the disk", r.written, r.linked, r.copied, gb(r.disk_bytes));
            println!(
                "{:.1} s: decoding {:.1}, editing {:.1} ({:.1} GB/s; {} on the GPU, {} on the CPU), verifying {:.1}, coding and writing {:.1}",
                r.seconds,
                r.decode_s,
                r.edit_s,
                r.changed_src_bytes as f64 / 1e9 / r.edit_s.max(1e-9),
                gb(s.cuda_bytes),
                gb(s.cpu_bytes),
                r.verify_s,
                r.seconds - r.decode_s - r.edit_s - r.verify_s
            );
            println!("block memory at most: {} MiB of VRAM, {} MiB of RAM", s.peak_vram >> 20, s.peak_ram >> 20);
            if !no_verify {
                println!("verified: changed tensors decode to what was computed, the others are the same bytes");
            }
            r.notes.iter().for_each(|n| println!("{n}"));
            println!("{}", output.display());
            Ok(())
        }
        Cmd::Overlay { model, dir, mods, link } => {
            let t = Instant::now();
            let model = Model::open(&model)?;
            let specs = mods.specs(&registry)?;
            let o = Overlay::create(&dir, &model.space, |n| model.read(n), &specs, &registry, link)?;
            print(&Plan::new(&model.space, &o.specs(), &registry)?);
            println!("{}: {:.1} MB, {:.1} s", dir.display(), o.bytes() as f64 / 1e6, t.elapsed().as_secs_f64());
            Ok(())
        }
        Cmd::Set { dir, name, scale, on, off } => {
            ensure!(scale.is_some() || on || off, "nothing to set (--scale, --on, --off)");
            set(&dir, &name, scale, if on || off { Some(on) } else { None })
        }
        Cmd::List { dir } => {
            list(&Overlay::open(&dir)?);
            Ok(())
        }
    }
}

fn set(dir: &Path, name: &str, scale: Option<f32>, on: Option<bool>) -> Result<()> {
    let mut o = Overlay::open(dir)?;
    o.set(name, scale, on)?;
    o.save()?;
    list(&o);
    Ok(())
}
