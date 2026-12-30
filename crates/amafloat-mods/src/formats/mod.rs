//! Modification formats. Each reads its file and says which tensors change and how, in the
//! operations of [`crate::ops`]; a new format is a new [`Format`] in the list given to
//! [`crate::Registry`], nothing else changes.

use anyhow::{Result, bail};

use crate::ops::Step;
use crate::source::Source;
use crate::space::Space;

mod delta;
mod heretic;
mod ia3;
mod lora;
mod peft;

pub use delta::{Delta, Replace};
pub use heretic::Heretic;
pub use ia3::Ia3;
pub use lora::Lora;

/// The edits of one modification.
#[derive(Default)]
pub struct Edits {
    pub steps: Vec<(String, Step)>,
    /// Things the user should know, e.g. a scale the file does not state.
    pub notes: Vec<String>,
}

impl Edits {
    pub(crate) fn push(&mut self, tensor: String, step: Step) {
        self.steps.push((tensor, step));
    }
}

pub trait Format: Sync {
    /// As in `--mod <name>:<path>`.
    fn name(&self) -> &'static str;

    /// Whether the file says it is of this format.
    fn detect(&self, src: &Source) -> bool;

    /// The edits at strength `scale`: 1 is the modification as published, 0 changes nothing.
    /// Anything in the file that is not understood or does not fit the model is an error.
    fn edits(&self, src: &Source, model: &Space, scale: f32) -> Result<Edits>;
}

/// "a, b, c and 4 more".
pub(crate) fn listed(names: &[String]) -> String {
    let mut s = names.iter().take(5).cloned().collect::<Vec<_>>().join(", ");
    if names.len() > 5 {
        s += &format!(" and {} more", names.len() - 5);
    }
    s
}

pub(crate) fn none_left(what: &str, names: &[String]) -> Result<()> {
    if !names.is_empty() {
        bail!("{} {what}: {}", names.len(), listed(names));
    }
    Ok(())
}
