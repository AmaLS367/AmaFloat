//! The Gemma 4 assistant (`--assistant`) on CUDA with synthetic models: the greedy tokens of plain
//! decoding, whatever it drafts. Skipped (passes) without a CUDA device.
#![cfg(feature = "cuda")]

mod common;
use common::*;

use std::path::Path;

use amafloat_engine::runtime::{self, Backend, Engine, EngineArgs, Runner};
use amafloat_engine::spec::SpecDecoder;

fn args(model: &Path, hz: bool, assistant: Option<&Path>) -> EngineArgs {
    EngineArgs {
        model: model.to_path_buf(),
        weights: Vec::new(),
        engine: Engine::Fast,
        backend: Some(Backend::Cuda),
        device: None,
        gpus: vec![],
        gpu_layers: vec![],
        variants: vec![],
        no_mega: false,
        hz,
        kvz: false,
        ctx: Some(256),
        cpu: true,
        expert_vram: None,
        expert_cache: false,
        reserve: 0,
        kv_host: false,
        bit_split: Default::default(),
        mtp: false,
        dflash: None,
        assistant: assistant.map(Path::to_path_buf),
        overlay: None,
        offload: Default::default(),
    }
}

#[test]
fn same_tokens() {
    if cudarc::driver::CudaContext::new(0).is_err() {
        return;
    }
    // 512 embedding rows are too few for the split-K of --hz.
    // SAFETY: the only test of this process, before any engine thread.
    unsafe { std::env::set_var("AMAF_HZ_SPLIT", "0") };
    let (model, draft) = (gemma4_like(), assistant_like());
    let prompt: Vec<u32> = (0..40).map(|i| (i * 37 + 11) % 500).collect();
    for hz in [false, true] {
        let load = |d: Option<&Path>| -> Runner { runtime::load(&args(model.path(), hz, d)).unwrap().runner };
        let mut r = load(None);
        let mut want = vec![r.feed(&prompt).unwrap()];
        while want.len() < 80 {
            want.push(r.feed(&[*want.last().unwrap()]).unwrap());
        }
        drop(r);

        let mut r = load(Some(draft.path()));
        assert!(r.has_assistant());
        assert_eq!(r.feed(&prompt).unwrap(), want[0]);
        assert_eq!(r.spec_tokens(), 4);
        assert!(r.has_pair_verify(), "no 2-token verify (hz {hz})");
        // One at a time or all at once: the same drafts.
        let all = r.assist_drafts(want[0], 0, 3).unwrap();
        assert!(all.len() == 3 && all.iter().all(|&(t, p)| (t as usize) < VOCAB && p > 0.0 && p <= 1.0), "{all:?}");
        let mut one = r.assist_drafts(want[0], 0, 1).unwrap();
        one.extend(r.assist_drafts(want[0], 1, 3).unwrap());
        assert_eq!(one, all);
        // Verifies of one, two and three drafts, right and wrong, then drafts again after each.
        let mut got = vec![want[0]];
        for (i, n) in [1, 3, 2, 1, 3, 1].into_iter().enumerate() {
            let at = got.len();
            let mut d = want[at..at + n].to_vec();
            if i % 2 == 1 {
                *d.last_mut().unwrap() ^= 1;
            }
            let out = r.verify(got[at - 1], &d).unwrap();
            assert_eq!(out.len(), if i % 2 == 1 { n } else { n + 1 }, "hz {hz}, verify {i}");
            got.extend(&out);
            assert_eq!(got[..], want[..got.len()], "hz {hz}, verify {i}");
            assert_eq!(r.assist_drafts(*got.last().unwrap(), 0, 3).unwrap().len(), 3);
        }
        // The decoder's own choice of drafts.
        r.reset().unwrap();
        assert!(r.assist_drafts(want[0], 0, 3).unwrap().is_empty(), "drafts from a forgotten context");
        let mut got = vec![r.feed(&prompt).unwrap()];
        let mut sd = SpecDecoder::new(r.spec_tokens(), &prompt);
        sd.assist = true;
        sd.push(got[0]);
        while got.len() < 80 {
            let last = *got.last().unwrap();
            got.extend(sd.next(&mut r, last).unwrap());
        }
        assert_eq!(got[..80], want[..], "hz {hz}");
    }
}
