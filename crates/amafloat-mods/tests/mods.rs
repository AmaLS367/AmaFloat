//! Modifications on small models: against plain arithmetic, on both executors, merged and as
//! overlays, and everything that must be refused. (PEFT itself: scripts/verify_mods.py.)

use std::path::{Path, PathBuf};
use std::sync::Arc;

use amafloat_core::container;
use amafloat_core::safetensors::SafeTensorsFile;
use amafloat_mods::formats::{Edits, Format};
use amafloat_mods::ops::{Axis, CustomOp, Factors, Norm, Op, Step, TensorEdit, View};
use amafloat_mods::source::Source;
use amafloat_mods::{Device, Executor, Limits, MergeOptions, ModSpec, Model, Overlay, Plan, Registry, Space, dtype, merge};
use serde_json::json;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f32 {
        let mut u = || {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            ((self.0 >> 11) as f64 + 1.0) / (1u64 << 53) as f64
        };
        ((-2.0 * u().ln()).sqrt() * (std::f64::consts::TAU * u()).cos()) as f32
    }
    fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.next() * scale).collect()
    }
}

type T = (String, &'static str, Vec<u64>, Vec<u8>);

fn t(name: &str, dt: &'static str, shape: &[u64], v: &[f32]) -> T {
    let b = match dt {
        "BF16" => v.iter().flat_map(|&x| dtype::bf16_bits(x).to_le_bytes()).collect(),
        "F16" => v.iter().flat_map(|&x| half::f16::from_f32(x).to_le_bytes()).collect(),
        "F32" => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
        _ => v.iter().map(|&x| x as i8 as u8).collect(),
    };
    (name.into(), dt, shape.to_vec(), b)
}

fn save(path: &Path, tensors: &[T], meta: serde_json::Value) {
    let mut h = serde_json::Map::new();
    if !meta.is_null() {
        h.insert("__metadata__".into(), meta);
    }
    let mut at = 0;
    for (n, d, s, b) in tensors {
        h.insert(n.clone(), json!({"dtype": d, "shape": s, "data_offsets": [at, at + b.len()]}));
        at += b.len();
    }
    let h = serde_json::to_vec(&h).unwrap();
    let mut out = (h.len() as u64).to_le_bytes().to_vec();
    out.extend(h);
    tensors.iter().for_each(|t| out.extend(&t.3));
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, out).unwrap();
}

const E: usize = 5;
const D: usize = 24;
const H: usize = 16;

/// Two shards: a text model with stacked experts, a vision tensor, tied and quantized ones.
fn model(dir: &Path) -> Vec<T> {
    let mut r = Rng(77);
    let mut one = Vec::new();
    for l in 0..4 {
        let p = format!("model.language_model.layers.{l}");
        one.push(t(&format!("{p}.self_attn.o_proj.weight"), "BF16", &[D as u64, 32], &r.vec(D * 32, 0.02)));
        one.push(t(&format!("{p}.self_attn.o_proj.bias"), "BF16", &[D as u64], &r.vec(D, 0.02)));
        one.push(t(&format!("{p}.mlp.experts.down_proj"), "BF16", &[E as u64, D as u64, H as u64], &r.vec(E * D * H, 0.02)));
        one.push(t(&format!("{p}.mlp.experts.gate_up_proj"), "BF16", &[E as u64, 2 * H as u64, D as u64], &r.vec(E * 2 * H * D, 0.02)));
        one.push(t(&format!("{p}.mlp.shared_expert.down_proj.weight"), "BF16", &[D as u64, H as u64], &r.vec(D * H, 0.02)));
    }
    let tied = r.vec(64 * D, 0.02);
    let two = vec![
        t("model.language_model.embed_tokens.weight", "BF16", &[64, D as u64], &tied),
        t("lm_head.weight", "BF16", &[64, D as u64], &tied),
        t("model.visual.blocks.0.proj.weight", "F16", &[8, 4, 3, 3], &r.vec(288, 0.1)),
        t("quant.weight", "I8", &[16, 16], &r.vec(256, 40.0)),
    ];
    std::fs::create_dir_all(dir.join("m")).unwrap();
    for (i, s) in [&one, &two].into_iter().enumerate() {
        let st = dir.join(format!("{i}.safetensors"));
        save(&st, s, json!({"format": "pt"}));
        container::compress(&SafeTensorsFile::open(&st).unwrap(), &dir.join(format!("m/model-{i}.amaf")), 4096).unwrap();
    }
    std::fs::write(dir.join("m/config.json"), "{}").unwrap();
    one.into_iter().chain(two).collect()
}

struct Case {
    _tmp: tempfile::TempDir,
    dir: PathBuf,
    all: Vec<T>,
    model: Model,
}

fn setup() -> Case {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let all = model(&dir);
    let model = Model::open(&dir.join("m")).unwrap();
    Case { _tmp: tmp, dir, all, model }
}

fn f(dt: &str, b: &[u8]) -> Vec<f32> {
    dtype::to_f32(dt, b).unwrap()
}

impl Case {
    fn get(&self, name: &str) -> Vec<f32> {
        let t = self.all.iter().find(|t| t.0 == name).unwrap();
        f(t.1, &t.3)
    }

    fn plan(&self, mods: &[ModSpec]) -> anyhow::Result<Plan> {
        Plan::new(&self.model.space, mods, &Registry::default())
    }

    fn err(&self, mods: &[ModSpec]) -> String {
        match self.plan(mods) {
            Ok(_) => panic!("accepted: {mods:?}"),
            Err(e) => format!("{e:#}"),
        }
    }

    /// Merge on the CPU; check that only planned tensors changed; the merged model.
    fn merge(&self, name: &str, mods: &[ModSpec]) -> Model {
        let plan = self.plan(mods).unwrap();
        let exec = Executor::new(Device::Cpu, Limits::default()).unwrap();
        merge(&self.model, &plan, &self.dir.join(name), &exec, &MergeOptions::default(), |_| {}).unwrap();
        let m = Model::open(&self.dir.join(name)).unwrap();
        for (n, _, _, b) in &self.all {
            assert_eq!(m.read(n).unwrap() == *b, !plan.edits.contains_key(n), "{n}");
        }
        m
    }
}

/// `a [m, k]` by `b [k, n]`, exactly enough.
fn mul(a: &[f32], b: &[f32], k: usize) -> Vec<f64> {
    let n = b.len() / k;
    a.chunks(k).flat_map(|r| (0..n).map(move |j| (0..k).map(|x| r[x] as f64 * b[x * n + j] as f64).sum())).collect()
}

/// Equal to `want` up to rounding of its last BF16 digit.
fn close(got: &[u8], want: &[f64], what: &str) {
    let got = f("BF16", got);
    assert_eq!(got.len(), want.len());
    let scale = want.iter().fold(0f64, |a, x| a.max(x.abs()));
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        assert!((g as f64 - w).abs() <= w.abs() / 250.0 + scale * 1e-6, "{what}[{i}]: {g}, not {w}");
    }
}

fn lora(c: &Case, name: &str, module: &str, a: (&[u64], &[f32]), b: (&[u64], &[f32]), config: serde_json::Value) -> PathBuf {
    let d = c.dir.join(name);
    let p = format!("base_model.model.{module}");
    save(
        &d.join("adapter_model.safetensors"),
        &[t(&format!("{p}.lora_A.weight"), "F32", a.0, a.1), t(&format!("{p}.lora_B.weight"), "F32", b.0, b.1)],
        json!(null),
    );
    std::fs::write(d.join("adapter_config.json"), config.to_string()).unwrap();
    d
}

const Q: &str = "model.language_model.layers.1.self_attn.o_proj.weight";

fn plain_lora(c: &Case, name: &str, seed: u64) -> (PathBuf, Vec<f64>) {
    let mut r = Rng(seed);
    let (a, b) = (r.vec(3 * 32, 0.1), r.vec(D * 3, 0.1));
    let config = json!({"peft_type": "LORA", "r": 3, "lora_alpha": 6});
    // Named as in the text-only model.
    let d = lora(c, name, "model.layers.1.self_attn.o_proj", (&[3, 32], &a), (&[D as u64, 3], &b), config);
    (d, mul(&b, &a, 3).into_iter().map(|x| 2.0 * x).collect())
}

#[test]
fn modifications_compose_in_order_with_their_scales() {
    let c = setup();
    let (l1, d1) = plain_lora(&c, "l1", 5);
    let mut r = Rng(9);
    let (delta, by) = (r.vec(D * 32, 0.01), r.vec(D, 0.3));
    save(&c.dir.join("d.safetensors"), &[t(Q, "BF16", &[D as u64, 32], &delta)], json!(null));
    let delta: Vec<f32> = delta.iter().map(|&x| f("BF16", &dtype::bf16_bits(x).to_le_bytes())[0]).collect();
    let by: Vec<f32> = by.iter().map(|x| 1.0 + x).collect();
    let ia3 = c.dir.join("ia3/adapter_model.safetensors");
    save(&ia3, &[t("base_model.model.model.layers.1.self_attn.o_proj.ia3_l", "F32", &[D as u64, 1], &by)], json!(null));

    let mods = [ModSpec::new(&l1).scale(0.5), ModSpec::new(&ia3).scale(2.0), ModSpec::new(c.dir.join("d.safetensors")).kind("delta").scale(-1.5)];
    let w = c.get(Q);
    let line = |i: usize| 1.0 + 2.0 * (by[i / 32] as f64 - 1.0);
    let want: Vec<f64> = (0..w.len()).map(|i| (w[i] as f64 + 0.5 * d1[i]) * line(i) - 1.5 * delta[i] as f64).collect();
    close(&c.merge("fwd", &mods).read(Q).unwrap(), &want, "in order");
    // IA3 also scales the bias.
    assert_eq!(c.plan(&mods).unwrap().edits.len(), 2);

    let mut back = mods.to_vec();
    back.reverse();
    let want: Vec<f64> = (0..w.len()).map(|i| (w[i] as f64 - 1.5 * delta[i] as f64) * line(i) + 0.5 * d1[i]).collect();
    close(&c.merge("back", &back).read(Q).unwrap(), &want, "reversed");

    // Scale 0 changes nothing.
    assert!(c.plan(&[ModSpec::new(&l1).scale(0.0)]).unwrap().edits.is_empty());
}

#[test]
fn single_experts_of_a_stack() {
    let c = setup();
    let mut r = Rng(3);
    let p = "base_model.model.model.layers.2.mlp.experts.3";
    let (a, b, u, v) = (r.vec(2 * H, 0.1), r.vec(D * 2, 0.1), r.vec(2 * D, 0.1), r.vec(H * 2, 0.1));
    let d = c.dir.join("x");
    save(
        &d.join("adapter_model.safetensors"),
        &[
            t(&format!("{p}.down_proj.lora_A.weight"), "F32", &[2, H as u64], &a),
            t(&format!("{p}.down_proj.lora_B.weight"), "F32", &[D as u64, 2], &b),
            t(&format!("{p}.up_proj.lora_A.weight"), "F32", &[2, D as u64], &u),
            t(&format!("{p}.up_proj.lora_B.weight"), "F32", &[H as u64, 2], &v),
        ],
        json!(null),
    );
    std::fs::write(d.join("adapter_config.json"), json!({"peft_type": "LORA", "r": 2, "lora_alpha": 2}).to_string()).unwrap();
    let m = c.merge("out", &[ModSpec::new(&d)]);
    for (name, at, delta) in [("down_proj", 3 * D * H, mul(&b, &a, 2)), ("gate_up_proj", 3 * 2 * H * D + H * D, mul(&v, &u, 2))] {
        let name = format!("model.language_model.layers.2.mlp.experts.{name}");
        let mut want: Vec<f64> = c.get(&name).iter().map(|&x| x as f64).collect();
        delta.iter().enumerate().for_each(|(i, d)| want[at + i] += d);
        let got = m.read(&name).unwrap();
        close(&got, &want, &name);
        // The other experts are the same bits.
        let old = &c.all.iter().find(|t| t.0 == name).unwrap().3;
        let part = at * 2..(at + delta.len()) * 2;
        assert!(got[..part.start] == old[..part.start] && got[part.end..] == old[part.end..]);
    }
}

fn heretic(c: &Case, name: &str, edit: impl Fn(&mut serde_json::Value, &mut Vec<T>)) -> PathBuf {
    let mut r = Rng(21);
    let mut ts = Vec::new();
    for l in 1..4 {
        ts.push(t(&format!("layer_{l}.basis"), "F32", &[D as u64, 2], &r.vec(D * 2, 0.2)));
        ts.push(t(&format!("layer_{l}.routed_alpha"), "F32", &[E as u64], &[0.0, 0.5, 1.0, 1.5, 2.0]));
    }
    let mut p = json!({"start_layer": 1, "end_layer": 4, "basis_rank": 2, "alpha_attn": 1.6, "alpha_shared": 0.0, "norm_mode": "col", "layer_taper": 0.18});
    edit(&mut p, &mut ts);
    let path = c.dir.join(name);
    save(&path, &ts, json!({"params_json": p.to_string(), "source": "a/b"}));
    path
}

#[test]
fn heretic_removes_a_subspace_and_keeps_the_norms() {
    let c = setup();
    let path = heretic(&c, "h.safetensors", |_, _| {});
    let plan = c.plan(&[ModSpec::new(&path)]).unwrap();
    assert_eq!((plan.mods[0].kind, plan.edits.len()), ("heretic", 6));
    let m = c.merge("out", &[ModSpec::new(&path)]);
    let basis = Source::open(&path).unwrap().file.f32("layer_2.basis").unwrap();
    let name = "model.language_model.layers.2.mlp.experts.down_proj";
    let (w, got) = (c.get(name), m.read(name).unwrap());
    let mut want = Vec::new();
    for (e, a) in [0.0, 0.5, 1.0, 1.5, 2.0].into_iter().enumerate() {
        let w: Vec<f64> = w[e * D * H..(e + 1) * D * H].iter().map(|&x| x as f64).collect();
        let mut new = w.clone();
        for j in 0..H {
            let c: Vec<f64> = (0..2).map(|k| (0..D).map(|i| basis[i * 2 + k] as f64 * w[i * H + j]).sum()).collect();
            (0..D).for_each(|i| new[i * H + j] -= a * (0..2).map(|k| basis[i * 2 + k] as f64 * c[k]).sum::<f64>());
            let norm = |v: &[f64]| (0..D).map(|i| v[i * H + j].powi(2)).sum::<f64>().sqrt();
            let s = norm(&w) / norm(&new);
            (0..D).for_each(|i| new[i * H + j] *= s);
        }
        want.extend(new);
    }
    close(&got, &want, name);
    assert!(c.err(&[ModSpec::new(heretic(&c, "a.safetensors", |p, _| p["norm_mode"] = json!("cube")))]).contains("norm_mode"));
    assert!(c.err(&[ModSpec::new(heretic(&c, "b.safetensors", |p, _| p["end_layer"] = json!(9)))]).contains("layer_4.basis"));
    assert!(c.err(&[ModSpec::new(heretic(&c, "d.safetensors", |_, t| t.push(self::t("odd", "F32", &[1], &[1.0]))))]).contains("odd"));
    assert!(c.err(&[ModSpec::new(heretic(&c, "e.safetensors", |_, t| t[1] = self::t("layer_1.routed_alpha", "F32", &[4], &[1.0; 4])))]).contains("experts"));
}

#[test]
fn whole_tensors_are_replaced_bit_for_bit() {
    let c = setup();
    let mut r = Rng(4);
    // An odd NaN too: a replacement is bytes, not numbers. Any dtype, if it is the same.
    let mut new = t(Q, "BF16", &[D as u64, 32], &r.vec(D * 32, 1.0));
    new.3[..2].copy_from_slice(&0xffc1u16.to_le_bytes());
    let q = t("quant.weight", "I8", &[16, 16], &r.vec(256, 40.0));
    save(&c.dir.join("r.safetensors"), &[new.clone(), q.clone()], json!(null));
    let st = c.dir.join("r.safetensors");
    let am = c.dir.join("r.amaf");
    container::compress(&SafeTensorsFile::open(&st).unwrap(), &am, 4096).unwrap();
    for (i, p) in [st.clone(), am].into_iter().enumerate() {
        let m = c.merge(&format!("o{i}"), &[ModSpec::new(p).kind("replace")]);
        assert!(m.read(Q).unwrap() == new.3 && m.read("quant.weight").unwrap() == q.3);
    }
    // Quantized weights have no halfway.
    assert!(c.err(&[ModSpec::new(&st).kind("replace").scale(0.5)]).contains("I8"));
    // Never guessed from the file.
    assert!(c.err(&[ModSpec::new(&st)]).contains("delta:"));
}

#[test]
fn what_does_not_fit_is_refused() {
    let c = setup();
    let (a, b) = (vec![0.1; 3 * 32], vec![0.1; D * 3]);
    let ok = json!({"peft_type": "LORA", "r": 3, "lora_alpha": 6});
    let (sa, sb): (&[u64], &[u64]) = (&[3, 32], &[D as u64, 3]);
    let go = |name: &str, module: &str, a: (&[u64], &[f32]), b: (&[u64], &[f32]), config: serde_json::Value| {
        c.err(&[ModSpec::new(lora(&c, name, module, a, b, config))])
    };
    let m = "model.layers.1.self_attn.o_proj";
    assert!(go("1", "model.layers.9.self_attn.o_proj", (sa, &a), (sb, &b), ok.clone()).contains("layers.9"));
    assert!(go("2", m, (&[3, 30], &a[..90]), (sb, &b), ok.clone()).contains("24x30"));
    assert!(go("3", m, (sa, &a), (sb, &b), json!({"peft_type": "LORA", "r": 4, "lora_alpha": 6})).contains("rank 3"));
    assert!(go("4", m, (sa, &a), (sb, &b), json!({"peft_type": "LORA", "r": 3, "lora_alpha": 6, "init_lora_weights": "pissa"})).contains("pissa"));
    assert!(go("5", m, (sa, &a), (sb, &b), json!({"peft_type": "LORA", "r": 3, "lora_alpha": 6, "layer_replication": [[0, 1]]})).contains("layer_replication"));
    assert!(go("6", m, (sa, &a), (sb, &b), json!({"peft_type": "LOHA", "r": 3})).contains("LOHA"));
    assert!(go("7", m, (sa, &a), (sb, &b), json!({"peft_type": "LORA", "r": 3, "lora_alpha": 6, "use_dora": true})).contains("magnitudes"));
    assert!(go("8", "model.layers.1.mlp.experts.7.down_proj", (&[3, H as u64], &a[..3 * H]), (sb, &b), ok.clone()).contains("5 experts"));
    let mut bad = a.clone();
    bad[7] = f32::NAN;
    assert!(go("9", m, (sa, &bad), (sb, &b), ok.clone()).contains("not finite"));
    // Weights that would overflow, found only when they are computed.
    let d = lora(&c, "10", m, (sa, &vec![1e20; 96]), (sb, &vec![1e20; D * 3]), ok.clone());
    let plan = c.plan(&[ModSpec::new(d)]).unwrap();
    let exec = Executor::new(Device::Cpu, Limits::default()).unwrap();
    let out = c.dir.join("never");
    let e = merge(&c.model, &plan, &out, &exec, &MergeOptions::default(), |_| {}).unwrap_err();
    assert!(format!("{e:#}").contains("infinite"), "{e:#}");
    assert!(!out.exists() && !c.dir.join("never.part").exists());
    // Keys nobody knows, next to good ones.
    let (l, _) = plain_lora(&c, "l", 1);
    let mut f = std::fs::read(l.join("adapter_model.safetensors")).unwrap();
    let at = f.windows(13).position(|w| w == b"lora_B.weight").unwrap();
    f[at..at + 13].copy_from_slice(b"hada_B.weight");
    std::fs::write(l.join("adapter_model.safetensors"), f).unwrap();
    c.err(&[ModSpec::new(l)]);
}

#[test]
fn overlays_give_the_merged_weights() {
    let c = setup();
    let (l, _) = plain_lora(&c, "l", 5);
    let h = heretic(&c, "h.safetensors", |_, _| {});
    let mods = [ModSpec::new(&h).scale(0.7), ModSpec::new(&l)];
    let merged = c.merge("out", &mods);
    let r = Registry::default();
    let dir = c.dir.join("ov");
    Overlay::create(&dir, &c.model.space, |n| c.model.read(n), &mods, &r, false).unwrap();
    // It has its own copies.
    std::fs::remove_file(&h).unwrap();
    std::fs::remove_dir_all(&l).unwrap();
    let mut o = Overlay::open(&dir).unwrap();
    o.check_base(&c.model.space, |n| c.model.read(n), &r).unwrap();
    let exec = Executor::new(Device::Cpu, Limits::default()).unwrap();
    let plan = Plan::new(&c.model.space, &o.specs(), &r).unwrap();
    for (n, e) in &plan.edits {
        let mut b = c.model.read(n).unwrap();
        let (_, t) = c.model.entry(n).unwrap();
        exec.apply(e, &t.dtype, &mut b).unwrap();
        assert!(b == merged.read(n).unwrap(), "{n}");
    }
    // Switching and scaling.
    let key = o.key();
    o.set("h", None, Some(false)).unwrap();
    o.save().unwrap();
    let mut o = Overlay::open(&dir).unwrap();
    assert!(o.key() != key && o.specs().len() == 1);
    o.set("h", Some(0.7), Some(true)).unwrap();
    assert_eq!(o.key(), key);
    assert!(o.set("nothing", None, None).is_err());
    // Another model of the same shape; a damaged file.
    let e = o.check_base(&c.model.space, |n| merged.read(n), &r).unwrap_err();
    assert!(e.to_string().contains("another model"), "{e}");
    let file = dir.join("mods/0/h.safetensors");
    let mut b = std::fs::read(&file).unwrap();
    *b.last_mut().unwrap() ^= 1;
    std::fs::write(&file, b).unwrap();
    assert!(Overlay::open(&dir).is_err());
}

#[test]
fn specs_are_read_as_written() {
    let r = Registry::default();
    let p = |s: &str| ModSpec::parse(s, &r);
    assert_eq!(p("a/b.safetensors").unwrap(), ModSpec::new("a/b.safetensors"));
    assert_eq!(p("delta:x@-0.5").unwrap(), ModSpec::new("x").kind("delta").scale(-0.5));
    assert_eq!(p("dir@v2/x").unwrap(), ModSpec::new("dir@v2/x"));
    assert!(p("detla:x").is_err() && p("x@inf").is_err() && p("lora:").is_err());
}

/// Every operation, in views that split by rows, by columns and not at all.
fn edits(r: &mut Rng, m: usize, rows: usize, cols: usize, dense: &[Arc<amafloat_mods::source::Dense>; 2]) -> Vec<TensorEdit> {
    let v = View { mats: m, rows, cols };
    let a = |v: Vec<f32>| Arc::new(v);
    let low =
        |r: &mut Rng, n: usize| Op::LowRank { f: Factors { n, rank: 5, left: a(r.vec(n * rows * 5, 0.1)), right: a(r.vec(n * 5 * cols, 0.1)) }, scale: 0.37 };
    let project = |r: &mut Rng| Op::Project { basis: a(r.vec(rows * 3, 0.1)), rank: 3, alpha: a(r.vec(m, 1.0)) };
    let mut out: Vec<Vec<Step>> = Vec::new();
    for axis in [Axis::Rows, Axis::Cols] {
        let n = if axis == Axis::Rows { rows } else { cols };
        let given = Op::Renorm { axis, target: Norm::Given(a(r.vec(n, 1.0))), eps: 1e-8 };
        out.push(vec![Step::whole(v, vec![Op::Save, low(r, m), given, Op::Blend { weight: 0.8 }])]);
        let keep = Op::Renorm { axis, target: Norm::Saved, eps: 1e-8 };
        out.push(vec![Step::whole(v, vec![Op::SaveNorm { axis, eps: 1e-8 }, project(r), keep, Op::Scale { axis, by: a(r.vec(n, 1.0)) }])]);
    }
    let full = vec![Op::Save, Op::Replace { t: dense[0].clone() }, Op::Blend { weight: 0.3 }, Op::Add { t: dense[1].clone(), scale: -0.7 }];
    out.push(vec![Step::whole(v, full), Step::whole(v, vec![low(r, 1)])]);
    // Part of one matrix, then everything; and a second view of the same values.
    let half = rows / 2;
    let f = Factors { n: 1, rank: 2, left: a(r.vec(half * 2, 0.1)), right: a(r.vec(2 * cols, 0.1)) };
    let part = Step { view: v, mats: m - 1..m, rows: rows - half..rows, ops: vec![Op::LowRank { f, scale: 1.0 }] };
    out.push(vec![part.clone(), Step::whole(v, vec![low(r, m)])]);
    let flat = View { mats: 1, rows: m * rows, cols };
    out.push(vec![part, Step::whole(flat, vec![Op::Scale { axis: Axis::Rows, by: a(r.vec(m * rows, 1.0)) }])]);
    out.into_iter().map(|steps| TensorEdit { steps }).collect()
}

/// The same bits however the work is cut, and on the GPU.
#[test]
fn blocks_and_devices_agree_to_the_bit() {
    let (m, rows, cols) = (3, 700, 611);
    let n = m * rows * cols;
    let mut r = Rng(1);
    let tmp = tempfile::tempdir().unwrap();
    let shape = [m as u64, rows as u64, cols as u64];
    let p = tmp.path().join("d.safetensors");
    save(&p, &[t("a", "BF16", &shape, &r.vec(n, 0.02)), t("b", "F32", &shape, &r.vec(n, 0.01))], json!(null));
    let src = Source::open(&p).unwrap();
    let dense = ["a", "b"].map(|k| amafloat_mods::source::Dense::new(&src.file, k).unwrap());
    let w = r.vec(n, 0.02);
    let small = Limits { ram: Some(3 << 20), vram: Some(9 << 20) };
    let cpu = [Limits::default(), small].map(|l| Executor::new(Device::Cpu, l).unwrap());
    let gpu: Vec<Executor> = [Limits::default(), small].into_iter().filter_map(|l| Executor::new(Device::Cuda, l).ok()).collect();
    if gpu.is_empty() {
        assert!(std::env::var_os("AMAF_REQUIRE_CUDA").is_none(), "no CUDA device");
        println!("no CUDA: the CPU executor only");
    }
    for (k, e) in edits(&mut r, m, rows, cols, &dense).iter().enumerate() {
        for dt in ["BF16", "F16", "F32"] {
            let src = t("", dt, &[], &w).3;
            let run = |x: &Executor| {
                let mut b = src.clone();
                x.apply(e, dt, &mut b).unwrap();
                b
            };
            let want = run(&cpu[0]);
            assert!(want != src);
            assert!(run(&cpu[1]) == want, "edit {k} {dt}: CPU blocks");
            for (i, g) in gpu.iter().enumerate() {
                // The small budget cannot hold every edit in one piece.
                let mut b = src.clone();
                match g.apply(e, dt, &mut b) {
                    Ok(()) => assert!(b == want, "edit {k} {dt}: CUDA {i}"),
                    Err(e) => assert!(i == 1 && e.to_string().contains("VRAM"), "{e:#}"),
                }
            }
        }
    }
}

/// A format of a user's own, with an operation of its own: nothing else has to know.
#[test]
fn formats_can_be_added() {
    #[derive(Debug)]
    struct Negate;
    impl CustomOp for Negate {
        fn apply(&self, _: usize, _: usize, _: usize, w: &mut [f32]) -> anyhow::Result<()> {
            w.iter_mut().for_each(|x| *x = -*x);
            Ok(())
        }
    }
    struct Flip;
    impl Format for Flip {
        fn name(&self) -> &'static str {
            "flip"
        }
        fn detect(&self, s: &Source) -> bool {
            s.file.names().any(|n| n == "flip")
        }
        fn edits(&self, _: &Source, model: &Space, _: f32) -> anyhow::Result<Edits> {
            let i = model.get(Q).unwrap();
            Ok(Edits { steps: vec![(Q.into(), Step::whole(View::matrix(&i.shape), vec![Op::Custom(Arc::new(Negate))]))], notes: vec![] })
        }
    }
    let c = setup();
    let p = c.dir.join("f.safetensors");
    save(&p, &[t("flip", "F32", &[1], &[1.0])], json!(null));
    let plan = Plan::new(&c.model.space, &[ModSpec::new(&p)], &Registry::default().with(Flip)).unwrap();
    let mut b = c.model.read(Q).unwrap();
    Executor::new(Device::Auto, Limits::default()).unwrap().apply(&plan.edits[Q], "BF16", &mut b).unwrap();
    assert!(f("BF16", &b).iter().zip(c.get(Q)).all(|(a, b)| *a == -b));
}
