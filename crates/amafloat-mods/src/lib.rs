//! Modifications of model weights applied to compressed `.amaf` models, tensor by tensor,
//! without unpacking the model.
//!
//! * [`Plan`] reads LoRA, rsLoRA, DoRA, IA3, Heretic, delta and replacement files and fits them
//!   to a model, in the order and at the strengths given;
//! * [`merge`] writes a new `.amaf` model: changed tensors are decoded, edited in f32 on the GPU
//!   or the CPU and coded again, everything else is copied in coded form;
//! * [`Overlay`] keeps them beside the model, to be applied when it is loaded.
//!
//! ```no_run
//! use amafloat_mods::{Device, Executor, Limits, MergeOptions, ModSpec, Model, Plan, Registry, merge};
//! # fn main() -> anyhow::Result<()> {
//! let model = Model::open("qwen3-0.6b-amaf".as_ref())?;
//! let mods = [ModSpec::new("style-lora").scale(0.8), ModSpec::new("fix.safetensors").kind("delta")];
//! let plan = Plan::new(&model.space, &mods, &Registry::default())?;
//! let exec = Executor::new(Device::Auto, Limits::default())?;
//! merge(&model, &plan, "qwen3-0.6b-styled".as_ref(), &exec, &MergeOptions::default(), |line| println!("{line}"))?;
//! # Ok(())
//! # }
//! ```
//!
//! A new kind of modification is a [`formats::Format`] that describes itself in the operations
//! of [`ops`]; the container and the executors do not change.

#[cfg(feature = "cuda")]
mod cuda;
pub mod dtype;
mod exec;
pub mod formats;
mod merge;
mod model;
pub mod ops;
mod overlay;
mod plan;
pub mod source;
mod space;

pub use exec::{Device, ExecStats, Executor, Limits, free_ram};
pub use merge::{MergeOptions, MergeReport, Space as DiskSpace, merge, space as disk_space};
pub use model::{Model, Shard};
pub use overlay::{Overlay, OverlayMod};
pub use plan::{ModSpec, ModSummary, Plan, Registry};
pub use space::{Found, Info, Space};
