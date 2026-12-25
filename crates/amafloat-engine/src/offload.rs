//! `--offload`: layers of a dense model kept in host RAM (CUDA megakernel, `fast/offload.rs`).
use anyhow::{Context, Result};

/// Who computes with the layers in host RAM.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, clap::ValueEnum)]
pub enum OffloadMode {
    /// The GPU, reading the weights over PCIe: bit-identical to the model in VRAM.
    #[default]
    Pcie,
    /// The CPU, on BF16 weights: most host RAM, needs fast memory.
    Cpu,
    /// The CPU, on Huffman-coded weights: about 30 % less host RAM than `cpu`, slower.
    CpuHz,
}

#[derive(clap::Args, Clone, Debug, Default)]
pub struct OffloadArgs {
    /// Keep the last N layers of a dense model in host RAM; without a number, as many as do
    /// not fit in VRAM (CUDA megakernel).
    #[arg(long, value_name = "N", num_args = 0..=1, default_missing_value = "auto")]
    pub offload: Option<String>,
    /// Who computes with the offloaded layers.
    #[arg(long, value_enum, default_value_t, requires = "offload")]
    pub offload_mode: OffloadMode,
    /// Sequences the server keeps caches for (`--parallel`).
    #[arg(skip)]
    pub lanes: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct Offload {
    pub mode: OffloadMode,
    /// None: as many as needed.
    pub layers: Option<usize>,
    pub lanes: usize,
    /// VRAM to leave free for a draft model.
    pub extra: usize,
}

impl OffloadArgs {
    pub fn parse(&self) -> Result<Option<Offload>> {
        let Some(v) = &self.offload else { return Ok(None) };
        let layers = match v.as_str() {
            "auto" => None,
            n => Some(n.parse().with_context(|| format!("--offload {n}: expected a number of layers or auto"))?),
        };
        Ok(Some(Offload { mode: self.offload_mode, layers, lanes: self.lanes, extra: 0 }))
    }
}

#[test]
fn parses_layer_counts() {
    let p = |v: Option<&str>| OffloadArgs { offload: v.map(str::to_owned), ..Default::default() }.parse();
    assert!(p(None).unwrap().is_none());
    assert_eq!(p(Some("auto")).unwrap().unwrap().layers, None);
    assert_eq!(p(Some("7")).unwrap().unwrap().layers, Some(7));
    assert!(p(Some("x")).is_err());
}
