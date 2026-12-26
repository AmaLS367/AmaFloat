//! `--bit-split`: part of every weight of a dense model in host RAM (CUDA megakernel,
//! `fast/bitsplit.rs`).
use amafloat_core::bitsplit::{MAX_K, MIN_K};
use anyhow::{Result, ensure};

/// Tokens a check runs at once per pass over the weights (`fast::SPEC_T`).
const PASS: usize = 4;
/// Most passes per check.
const MAX_PASSES: usize = 8;
/// Most tokens per check.
pub const MAX_CHECK: usize = PASS * MAX_PASSES;

/// What the draft model in VRAM is made of. Host RAM holds the rest of every weight.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SplitMode {
    /// The sign, the exponent and this many top mantissa bits.
    Bits(u32),
    /// A uniform grid: `step` times a row's RMS (rounded to a power of two) between levels.
    Grid { step: f32 },
}

impl SplitMode {
    pub const GRID: Self = Self::Grid { step: 0.12 };
    pub const GRID_SMALL: Self = Self::Grid { step: 0.18 };
}

#[cfg(feature = "cuda")]
impl SplitMode {
    /// Suffix of the draft's kernel build.
    pub(crate) fn build(self) -> String {
        match self {
            Self::Bits(k) => format!("_bs{k}"),
            Self::Grid { .. } => "_bg".into(),
        }
    }

    /// Shared memory for the Huffman table of an embedding row.
    pub(crate) fn lut_bytes(self) -> usize {
        match self {
            Self::Bits(_) => 512,
            Self::Grid { .. } => 2 << amafloat_core::gridsplit::LB,
        }
    }

    /// Host bits per weight, for the check before loading. A grid's follow from the weights:
    /// a little above what models take.
    pub(crate) fn host_bits(self) -> f64 {
        match self {
            Self::Bits(k) => (7 - k) as f64,
            Self::Grid { step } => 9.0 + step.max(0.01).log2() as f64,
        }
    }
}

impl std::fmt::Display for SplitMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Bits(k) => write!(f, "{k} mantissa bits"),
            Self::Grid { step } => write!(f, "a grid of {step} x row RMS"),
        }
    }
}

impl std::str::FromStr for SplitMode {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "grid" => Ok(Self::GRID),
            "grid-small" => Ok(Self::GRID_SMALL),
            _ => match s.parse() {
                Ok(k) if (MIN_K..=MAX_K).contains(&k) => Ok(Self::Bits(k)),
                _ => Err(format!("--bit-split {s}: expected grid, grid-small, or {MIN_K} to {MAX_K} mantissa bits (put the model before --bit-split)")),
            },
        }
    }
}

#[derive(clap::Args, Clone, Debug, Default)]
pub struct BitSplitArgs {
    /// Keep an approximation of every weight in VRAM and the bits that make it exact in host RAM:
    /// grid, grid-small (less VRAM, slower), or the top 3 or 4 mantissa bits. The approximate model
    /// drafts, the exact one checks every token: same greedy output, less than half the VRAM (CUDA
    /// megakernel, attention-only models).
    #[arg(long, value_name = "MODE", num_args = 0..=1, default_missing_value = "3")]
    pub bit_split: Option<SplitMode>,
    /// Tokens drafted per check: 3, 7, 11, ... 31 (a check runs 4 tokens per pass over the weights).
    #[arg(long, value_name = "N", requires = "bit_split")]
    pub split_draft: Option<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BitSplit {
    pub mode: SplitMode,
    /// Tokens drafted per check.
    pub draft: usize,
}

/// Default of `--split-draft`.
pub const DRAFT: usize = 11;

impl BitSplitArgs {
    pub fn parse(&self) -> Result<Option<BitSplit>> {
        let Some(mut mode) = self.bit_split else { return Ok(None) };
        // AMAF_SPLIT_STEP: another grid step, for measurements.
        if let (SplitMode::Grid { step }, Ok(v)) = (&mut mode, std::env::var("AMAF_SPLIT_STEP")) {
            *step = v.parse()?;
        }
        let draft = self.split_draft.unwrap_or(DRAFT);
        ensure!(
            (draft + 1).is_multiple_of(PASS) && (1..=MAX_PASSES).contains(&((draft + 1) / PASS)),
            "--split-draft {draft}: expected 3, 7, 11, ... {}",
            PASS * MAX_PASSES - 1
        );
        Ok(Some(BitSplit { mode, draft }))
    }
}

#[test]
fn parses_modes_and_draft_length() {
    let p = |m: Option<&str>, split_draft| BitSplitArgs { bit_split: m.map(|m| m.parse().unwrap()), split_draft }.parse();
    assert_eq!(p(None, None).unwrap(), None);
    assert_eq!(p(Some("3"), None).unwrap(), Some(BitSplit { mode: SplitMode::Bits(3), draft: DRAFT }));
    assert_eq!(p(Some("4"), Some(7)).unwrap(), Some(BitSplit { mode: SplitMode::Bits(4), draft: 7 }));
    assert_eq!(p(Some("grid"), None).unwrap().unwrap().mode, SplitMode::GRID);
    assert_eq!(p(Some("grid-small"), Some(3)).unwrap(), Some(BitSplit { mode: SplitMode::GRID_SMALL, draft: 3 }));
    for d in [0, 4, 35] {
        assert!(p(Some("3"), Some(d)).is_err(), "{d}");
    }
    for m in ["2", "5", "7", "", "Grid", "./model"] {
        assert!(m.parse::<SplitMode>().unwrap_err().contains("3 to 4"), "{m}");
    }
}
