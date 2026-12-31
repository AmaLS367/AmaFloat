//! A decoder of the speech model on the CUDA megakernel or on the per-op engine (Vulkan).

use std::collections::HashMap;

use anyhow::Result;

use crate::Arch;
#[cfg(feature = "cuda")]
use crate::fast::FastModel;
use crate::loader::RawTensor;
#[cfg(feature = "gpu")]
use crate::vkfast::VkModel;

/// The GPU both decoders and the codec run on.
#[derive(Clone)]
pub enum Gpu {
    #[cfg(feature = "cuda")]
    Cuda,
    #[cfg(feature = "gpu")]
    Vk(std::rc::Rc<amafloat_gpu::device::Gpu>),
}

pub enum Dec {
    #[cfg(feature = "cuda")]
    Cuda(Box<FastModel>),
    #[cfg(feature = "gpu")]
    Vk(Box<VkModel>),
}

macro_rules! on {
    ($s:expr, $m:ident => $e:expr) => {
        match $s {
            #[cfg(feature = "cuda")]
            Dec::Cuda($m) => $e,
            #[cfg(feature = "gpu")]
            Dec::Vk($m) => $e,
        }
    };
}

impl Dec {
    pub fn new(gpu: &Gpu, c: &crate::llama::Config, hz: bool, ctx: usize, w: &HashMap<String, RawTensor>) -> Result<Self> {
        let arch = Arch::Llama(c.clone());
        Ok(match gpu {
            #[cfg(feature = "cuda")]
            Gpu::Cuda => {
                let mut m = FastModel::new(&arch, hz, false, Some(ctx), w)?;
                m.enable_mega(None)?;
                Dec::Cuda(Box::new(m))
            }
            #[cfg(feature = "gpu")]
            Gpu::Vk(g) => Dec::Vk(Box::new(VkModel::on(g.clone(), &arch, hz, false, Some(ctx), w)?)),
        })
    }
    pub fn feed_rows(&mut self, rows: &[u16]) -> Result<u32> {
        on!(self, m => m.feed_rows(rows))
    }
    pub fn reset(&mut self) -> Result<()> {
        on!(self, m => m.reset())
    }
    pub fn logits(&self) -> Result<Vec<f32>> {
        on!(self, m => m.logits())
    }
    pub fn hidden(&self) -> Result<Vec<u16>> {
        on!(self, m => m.hidden())
    }
    pub fn add_heads(&mut self, heads: Vec<Vec<u16>>) -> Result<()> {
        on!(self, m => m.add_heads(heads))
    }
    pub fn set_head(&mut self, i: usize) -> Result<()> {
        on!(self, m => m.set_head(i))
    }
    pub fn context(&self) -> usize {
        on!(self, m => m.context())
    }
    pub fn weight_bytes(&self) -> usize {
        on!(self, m => m.weight_bytes())
    }
}
