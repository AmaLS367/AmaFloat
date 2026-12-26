//! `--bit-split`: the low mantissa bits of a dense model in host RAM (CUDA megakernel,
//! `fast/bitsplit.rs`).
use amafloat_core::bitsplit::{MAX_K, MIN_K};
use anyhow::{Result, ensure};

/// Tokens a check runs at once per pass over the weights (`fast::SPEC_T`).
const PASS: usize = 4;
/// Most passes per check.
const MAX_PASSES: usize = 8;
/// Most tokens per check.
pub const MAX_CHECK: usize = PASS * MAX_PASSES;

#[derive(clap::Args, Clone, Debug, Default)]
pub struct BitSplitArgs {
    /// Keep the sign, the exponent and the top K mantissa bits (3 or 4) of every weight in VRAM and
    /// the other bits in host RAM. The truncated model drafts, the exact one checks every token:
    /// same greedy output, about half the VRAM (CUDA megakernel, attention-only models).
    #[arg(long, value_name = "K", num_args = 0..=1, default_missing_value = "3")]
    pub bit_split: Option<u32>,
    /// Tokens drafted per check: 3, 7, 11, ... 31 (a check runs 4 tokens per pass over the weights).
    #[arg(long, value_name = "N", requires = "bit_split")]
    pub split_draft: Option<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BitSplit {
    /// Mantissa bits in VRAM.
    pub bits: u32,
    /// Tokens drafted per check.
    pub draft: usize,
}

/// Default of `--split-draft`.
pub const DRAFT: usize = 11;

impl BitSplitArgs {
    pub fn parse(&self) -> Result<Option<BitSplit>> {
        let Some(bits) = self.bit_split else { return Ok(None) };
        ensure!((MIN_K..=MAX_K).contains(&bits), "--bit-split {bits}: expected {MIN_K} to {MAX_K} mantissa bits (put the model before --bit-split)");
        let draft = self.split_draft.unwrap_or(DRAFT);
        ensure!(
            (draft + 1).is_multiple_of(PASS) && (1..=MAX_PASSES).contains(&((draft + 1) / PASS)),
            "--split-draft {draft}: expected 3, 7, 11, ... {}",
            PASS * MAX_PASSES - 1
        );
        Ok(Some(BitSplit { bits, draft }))
    }
}

#[test]
fn parses_bits_and_draft_length() {
    let p = |bit_split, split_draft| BitSplitArgs { bit_split, split_draft }.parse();
    assert_eq!(p(None, None).unwrap(), None);
    assert_eq!(p(Some(3), None).unwrap(), Some(BitSplit { bits: 3, draft: DRAFT }));
    assert_eq!(p(Some(4), Some(7)).unwrap(), Some(BitSplit { bits: 4, draft: 7 }));
    for (b, d) in [(2, None), (7, None), (3, Some(0)), (3, Some(4)), (3, Some(35))] {
        assert!(p(Some(b), d).is_err(), "{b} {d:?}");
    }
}
