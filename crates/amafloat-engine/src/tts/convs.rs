//! The upsampling convolutions of the audio decoder on Vulkan (amafloat-gpu shaders/codec.comp):
//! nearly all of its work. F32, the same steps as `codec::Candle`.

use std::rc::Rc;

use amafloat_gpu::device::{Api, Buffer, Gpu, Step};
use anyhow::{Context, Result, ensure};

use super::codec::Weights;
use crate::vkfast::VkOp;

/// A convolution: causal of a dilation, or causal transposed of a stride.
struct Conv {
    w: Buffer,
    b: Buffer,
    /// vec4s of output and input channels.
    co: usize,
    ci: usize,
    taps: usize,
    dilation: usize,
    stride: usize,
}

struct Snake {
    a: Buffer,
    inv_b: Buffer,
}

struct Block {
    act: Snake,
    up: Conv,
    res: Vec<(Snake, Conv, Snake, Conv)>,
}

pub struct Convs {
    gpu: Rc<Gpu>,
    first: Conv,
    blocks: Vec<Block>,
    act: Snake,
    last: Conv,
    /// Input frames' channels, samples per input step.
    dim: usize,
    hop: usize,
}

fn values<'a>(w: &'a Weights, name: &str) -> Result<(Vec<f32>, &'a [usize])> {
    let t = w.get(name).with_context(|| format!("speech tokenizer: missing tensor {name}"))?;
    Ok((t.f32()?, &t.shape))
}

/// Whether `gpu` can run them.
pub fn supported(gpu: &Gpu) -> bool {
    gpu.api == Api::Vulkan && gpu.ops
}

impl Conv {
    /// `stride` 0: an ordinary convolution, weights [out, in, taps]; else a transposed one, [in, out, taps].
    fn new(gpu: &Gpu, w: &Weights, name: &str, dilation: usize, stride: usize) -> Result<Self> {
        let (v, shape) = values(w, &format!("decoder.{name}.conv.weight"))?;
        let &[d0, d1, k] = shape else { anyhow::bail!("{name}: weight {shape:?}") };
        let up = stride > 0;
        let (out, inp) = if up { (d1, d0) } else { (d0, d1) };
        ensure!(!up || k.is_multiple_of(stride), "{name}: kernel {k}, stride {stride}");
        let (co, ci) = (out.div_ceil(4), inp.div_ceil(4));
        let mut m = vec![0f32; k * co * ci * 16];
        for (i, row) in v.chunks_exact(k).enumerate() {
            let (o, c) = if up { (i % d1, i / d1) } else { (i / d1, i % d1) };
            let at = (o / 4 * ci + c / 4) * 16 + c % 4 * 4 + o % 4;
            for (t, &x) in row.iter().enumerate() {
                // (Ordinary ones: the last tap first, that of the newest input.)
                m[if up { t } else { k - 1 - t } * co * ci * 16 + at] = x;
            }
        }
        let mut b = values(w, &format!("decoder.{name}.conv.bias"))?.0;
        ensure!(b.len() == out, "{name}: bias");
        b.resize(co * 4, 0.0);
        let stride = stride.max(1);
        Ok(Self { w: gpu.upload(&m)?, b: gpu.upload(&b)?, co, ci, taps: k / stride, dilation, stride })
    }

    /// `y` = the convolution of `len` steps at `x` (+ `res`).
    fn run(&self, g: &mut Pass, x: u64, y: u64, res: u64, len: usize) {
        let op = VkOp {
            n: self.co as i32,
            k: self.ci as i32,
            i0: len as i32,
            i1: self.taps as i32,
            i2: self.dilation as i32,
            i3: self.stride as i32,
            w: self.w.addr,
            x,
            y,
            p: [self.b.addr, res, 0, 0, 0, 0, 0, 0],
            ..Default::default()
        };
        g.push("op_tts_conv", op, [self.co.div_ceil(8), (len.div_ceil(4) * self.stride).div_ceil(8)]);
    }
}

impl Snake {
    fn new(gpu: &Gpu, w: &Weights, name: &str) -> Result<Self> {
        let e = |s: &str, f: fn(f32) -> f32| -> Result<Buffer> {
            let mut v: Vec<f32> = values(w, &format!("decoder.{name}.{s}"))?.0.into_iter().map(f).collect();
            v.resize(v.len().next_multiple_of(4), 0.0);
            gpu.upload(&v)
        };
        Ok(Self { a: e("alpha", f32::exp)?, inv_b: e("beta", |b| 1.0 / (b.exp() + 1e-9))? })
    }

    fn run(&self, g: &mut Pass, x: u64, y: u64, len: usize) {
        let ch = self.a.size as usize / 16;
        let op = VkOp { k: ch as i32, i0: len as i32, w: self.a.addr, x, y, p: [self.inv_b.addr, 0, 0, 0, 0, 0, 0, 0], ..Default::default() };
        g.push("op_tts_snake", op, [(len * ch).div_ceil(256), 1]);
    }
}

/// The ops of one submission.
#[derive(Default)]
struct Pass {
    ops: Vec<VkOp>,
    steps: Vec<(&'static str, [u32; 2])>,
}

impl Pass {
    fn push(&mut self, kernel: &'static str, op: VkOp, groups: [usize; 2]) {
        self.ops.push(op);
        self.steps.push((kernel, groups.map(|g| g as u32)));
    }

    fn submit(&mut self, gpu: &Gpu) -> Result<()> {
        let table = gpu.upload(&self.ops)?;
        let steps: Vec<Step> =
            self.steps.iter().enumerate().map(|(i, &(kernel, groups))| Step::OpGrid { kernel, spec: [0; 3], idx: i as i32, groups }).collect();
        gpu.submit(&[(&gpu.record(table.addr, &steps)?, 1)])?;
        *self = Self::default();
        Ok(())
    }
}

impl Convs {
    /// `rates`: the blocks' upsampling factors.
    pub(super) fn new(gpu: Rc<Gpu>, w: &Weights, rates: &[usize]) -> Result<Self> {
        let g = &*gpu;
        let blocks = rates
            .iter()
            .enumerate()
            .map(|(i, &r)| {
                let n = format!("decoder.{}.block", i + 1);
                let res = [1, 3, 9]
                    .iter()
                    .enumerate()
                    .map(|(j, &d)| {
                        let n = format!("{n}.{}", j + 2);
                        Ok((
                            Snake::new(g, w, &format!("{n}.act1"))?,
                            Conv::new(g, w, &format!("{n}.conv1"), d, 0)?,
                            Snake::new(g, w, &format!("{n}.act2"))?,
                            Conv::new(g, w, &format!("{n}.conv2"), 1, 0)?,
                        ))
                    })
                    .collect::<Result<Vec<_>>>()?;
                Ok(Block { act: Snake::new(g, w, &format!("{n}.0"))?, up: Conv::new(g, w, &format!("{n}.1"), 1, r)?, res })
            })
            .collect::<Result<Vec<_>>>()?;
        let end = rates.len() + 1;
        let first = Conv::new(g, w, "decoder.0", 1, 0)?;
        let (act, last) = (Snake::new(g, w, &format!("decoder.{end}"))?, Conv::new(g, w, &format!("decoder.{}", end + 1), 1, 0)?);
        g.free_stage();
        Ok(Self { dim: first.ci * 4, hop: rates.iter().product(), first, blocks, act, last, gpu })
    }

    /// `x`: [steps][channels] -> samples.
    pub(super) fn run(&self, x: &[f32]) -> Result<Vec<f32>> {
        let mut len = x.len() / self.dim;
        // The largest activation: any block's output, or the input.
        let (mut size, mut l) = (x.len().max(len * self.first.co * 4), len);
        for b in &self.blocks {
            l *= b.up.stride;
            size = size.max(l * b.up.co * 4);
        }
        let buf = || self.gpu.alloc(size * 4);
        let (mut h, mut y, t) = (buf()?, buf()?, buf()?);
        self.gpu.write_at(&y, 0, x)?;
        let mut p = Pass::default();
        self.first.run(&mut p, y.addr, h.addr, 0, len);
        // One submission per block: drivers kill long ones.
        for b in &self.blocks {
            b.act.run(&mut p, h.addr, t.addr, len);
            b.up.run(&mut p, t.addr, y.addr, 0, len);
            len *= b.up.stride;
            std::mem::swap(&mut h, &mut y);
            for (a1, c1, a2, c2) in &b.res {
                a1.run(&mut p, h.addr, t.addr, len);
                c1.run(&mut p, t.addr, y.addr, 0, len);
                a2.run(&mut p, y.addr, t.addr, len);
                c2.run(&mut p, t.addr, y.addr, h.addr, len);
                std::mem::swap(&mut h, &mut y);
            }
            p.submit(&self.gpu)?;
        }
        self.act.run(&mut p, h.addr, t.addr, len);
        self.last.run(&mut p, t.addr, y.addr, 0, len);
        p.submit(&self.gpu)?;
        debug_assert_eq!(len, x.len() / self.dim * self.hop);
        let out: Vec<f32> = self.gpu.read(&y, len * 4)?;
        Ok(out.as_chunks::<4>().0.iter().map(|v| v[0].clamp(-1.0, 1.0)).collect())
    }
}
