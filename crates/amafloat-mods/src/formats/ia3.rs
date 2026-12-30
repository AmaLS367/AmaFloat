//! IA3 (PEFT): learned factors per input or output of a layer.

use std::sync::Arc;

use anyhow::{Context, Result, ensure};

use super::peft::{Config, bare, full_tensors, target};
use super::{Edits, Format};
use crate::ops::{Axis, Op, Step, View};
use crate::source::Source;
use crate::space::Space;

pub struct Ia3;

fn module(key: &str) -> Option<&str> {
    key.strip_suffix(".ia3_l").or_else(|| key.strip_suffix(".ia3_l.default"))
}

impl Format for Ia3 {
    fn name(&self) -> &'static str {
        "ia3"
    }

    fn detect(&self, src: &Source) -> bool {
        src.file.names().any(|n| module(n).is_some())
    }

    fn edits(&self, src: &Source, model: &Space, scale: f32) -> Result<Edits> {
        let config = Config::read(src, "IA3", &["feedforward_modules", "init_ia3_weights"])?;
        let mut out = Edits::default();
        if let Some(c) = &config {
            c.note(&mut out);
        }
        let turned = config.as_ref().is_some_and(|c| c.flag("fan_in_fan_out"));
        let (mut full, mut missing) = (Vec::new(), Vec::new());
        for key in src.file.names() {
            let Some(m) = module(key) else {
                full.push(key.to_owned());
                continue;
            };
            let name = bare(m);
            let Some(f) = model.weight(&name)? else {
                missing.push(m.to_owned());
                continue;
            };
            let shape = src.file.shape(key).unwrap_or_default();
            // Factors at strength s: 1 + s * (l - 1).
            let mut by = src.file.f32(key)?;
            if scale != 1.0 {
                by.iter_mut().for_each(|x| *x = 1.0 + scale * (*x - 1.0));
            }
            let n = by.len();
            // [out, 1] scales what the layer gives, [1, in] what it takes (feed-forward layers);
            // a convolution has [1, channels, 1, ..] both ways and the config tells.
            let weight = &f.info.shape;
            let conv = shape.len() > 2;
            let outputs = if conv {
                let c = config.as_ref().context("an IA3 convolution needs its adapter_config.json")?;
                let ff = &c.0["feedforward_modules"];
                let of = |p: &str| name == p || name.ends_with(&format!(".{p}"));
                !(ff.as_str().is_some_and(of) || ff.as_array().into_iter().flatten().filter_map(|v| v.as_str()).any(of))
            } else {
                ensure!(shape.len() == 2 && (shape[0] == 1 || shape[1] == 1), "{key}: shape {shape:?}");
                shape[1] == 1
            };
            let by = Arc::new(by);
            let v = View::matrix(weight);
            let ctx = || format!("{key}: {n} factors do not fit {} of shape {weight:?}", f.tensor);
            let step = if conv && !outputs {
                // [out, in, kernel..]: one factor per input channel, repeated over the kernel.
                let k: usize = weight[2..].iter().product::<u64>() as usize;
                ensure!(n as u64 == weight[1], ctx());
                let by = Arc::new(by.iter().flat_map(|&x| std::iter::repeat_n(x, k)).collect::<Vec<_>>());
                Step::whole(v, vec![Op::Scale { axis: Axis::Cols, by }])
            } else {
                let axis = if outputs != turned { Axis::Rows } else { Axis::Cols };
                let (rows, cols) = f.expert.as_ref().map_or((v.rows, v.cols), |(_, r)| (r.len(), weight[2] as usize));
                ensure!(n == if axis == Axis::Rows { rows } else { cols }, ctx());
                target(&f, vec![Op::Scale { axis, by: by.clone() }])
            };
            out.push(f.tensor.clone(), step);
            // An output factor also scales the layer's bias.
            if outputs
                && f.expert.is_none()
                && let Some(b) = f.tensor.strip_suffix(".weight").map(|m| format!("{m}.bias"))
                && let Some(info) = model.get(&b)
            {
                ensure!(info.shape.iter().product::<u64>() as usize == n, "{b}: shape {:?} for {n} factors", info.shape);
                out.push(b, Step::whole(View::matrix(&info.shape), vec![Op::Scale { axis: Axis::Rows, by }]));
            }
        }
        super::none_left("modules are not in the model", &missing)?;
        full_tensors(src, model, full, scale, &mut out)?;
        Ok(out)
    }
}
