//! `amafloat scan`: print what the pattern scanner finds.

use std::path::{Path, PathBuf};

use anyhow::{Result, ensure};

fn kb(bytes: u64) -> String {
    format!("{:.1} KB", bytes as f64 / 1e3)
}

/// Patterns with no codec yet: estimates, never added to the VRAM total.
fn print_potential(r: &amafloat_scan::ScanReport) {
    let potential = r.findings.iter().filter(|f| f.status == "potential");
    let count = potential.clone().count();
    if count == 0 {
        return;
    }
    println!("  potential (no codec, not VRAM; --json has all {count}), pooled across tensors:");
    for f in potential.filter(|f| f.scope == "model_wide").take(10) {
        println!("    {}  {}  {:.4}% of model", f.title, kb(f.savings.net_bytes), f.savings.pct_of_model);
    }
    for (detector, what) in [
        ("row_formula", "rows predicted from other rows"),
        ("head_pair", "rows predicted from the paired attention head"),
        ("prev_layer", "tensors predicted from the previous layer"),
        ("neuron_link", "MLP neurons predicted from their own vectors"),
    ] {
        let found: Vec<u64> = r.findings.iter().filter(|f| f.detector == detector).map(|f| f.savings.net_bytes).collect();
        if !found.is_empty() {
            println!("    {what} (×{} tensors)  {}", found.len(), kb(found.iter().sum()));
        }
    }
    print_places(r);
    let best = r.summary["topIndependentEstimateBytes"].as_u64().unwrap_or(0);
    println!("  non-overlapping potential: {} ({:.4}% of model)", kb(best), r.summary["topIndependentEstimatePct"].as_f64().unwrap_or(0.0));
}

/// Where in the model rows repeat each other, the richest places first, and what was not looked at.
fn print_places(r: &amafloat_scan::ScanReport) {
    let mut places: Vec<_> = r.findings.iter().filter(|f| f.metrics["place"].is_object()).collect();
    places.sort_by_key(|f| std::cmp::Reverse(f.metrics["place"]["bytes"].as_u64()));
    if !places.is_empty() {
        println!("  places that repeat themselves ({} tensors, the richest first):", places.len());
    }
    for f in places.iter().take(12) {
        let p = &f.metrics["place"];
        let n = |key: &str| p[key].as_f64().unwrap_or(0.0);
        println!(
            "    {}  {} {} within {}..{}, {:.0}% of them weak  -{:.2} bits per weight  {}",
            f.tensor_name,
            n("count"),
            f.metrics["axis"].as_str().unwrap_or("rows"),
            n("first"),
            n("last"),
            100.0 * n("weakShare"),
            n("bitsPerWeight"),
            kb(n("bytes") as u64)
        );
    }
    let quiet: u64 = r.findings.iter().filter_map(|f| f.metrics["quietGroups"].as_u64()).sum();
    if quiet > 0 {
        println!("    {quiet} groups of rows had no close pairs (in matrices over 4096 rows only such pairs are followed; --gpu follows all)");
    }
    let skipped = r.summary["notSearched"].as_array().map_or(&[][..], Vec::as_slice);
    let mut reasons = std::collections::BTreeMap::<&str, (usize, u64)>::new();
    for s in skipped {
        let e = reasons.entry(s["reason"].as_str().unwrap_or("")).or_default();
        e.0 += 1;
        e.1 += s["bytes"].as_u64().unwrap_or(0);
    }
    for (why, (count, bytes)) in reasons {
        println!("    not searched: {count} tensors, {} ({why})", kb(bytes));
    }
}

pub fn run(paths: &[PathBuf], json: Option<&Path>, gpu: bool, codecs_only: bool) -> Result<()> {
    ensure!(!gpu || cfg!(feature = "cuda"), "--gpu needs a build with `--features cuda`");
    let mut reports = Vec::new();
    let mut failed = 0;
    #[cfg(feature = "cuda")]
    let device = if gpu { Some(measure::Device::new()?) } else { None };
    #[cfg(feature = "cuda")]
    let search = device.as_ref().map(|d| d as &dyn amafloat_scan::Search);
    #[cfg(not(feature = "cuda"))]
    let search = None;
    for path in paths {
        let scanned = if codecs_only { amafloat_scan::scan_codecs(path) } else { amafloat_scan::scan_with(path, search) };
        match scanned {
            #[cfg_attr(not(feature = "cuda"), allow(unused_mut))]
            Ok(mut r) => {
                println!("{} ({}, {} scanned, {} other tensors skipped)", r.model_name, r.format_label, kb(r.bytes_read), r.tensors_skipped);
                for f in r.findings.iter().filter(|f| f.status != "potential" && f.status != "disk") {
                    println!(
                        "  {}  {} tensors  {} -> {} in VRAM  -{:.4}% of model  [{}]",
                        f.location,
                        f.member_count,
                        kb(f.savings.baseline_bytes),
                        kb(f.vram_bytes),
                        f.savings.pct_of_model,
                        f.status
                    );
                }
                let coded: Vec<u64> = r.findings.iter().filter(|f| f.status != "potential" && f.status != "disk").map(|f| f.savings.net_bytes).collect();
                let net: u64 = coded.iter().sum();
                println!("  total: {} findings, {} saved ({:.4}% of model)", coded.len(), kb(net), net as f64 * 100.0 / r.total_model_bytes.max(1) as f64);
                for f in r.findings.iter().filter(|f| f.status == "disk") {
                    println!("  disk only, not VRAM: {}  {}", f.title, kb(f.savings.net_bytes));
                }
                print_potential(&r);
                #[cfg(feature = "cuda")]
                if let Some(d) = &device
                    && let Err(e) = measure::run(&d.0, path, &mut r)
                {
                    failed += 1;
                    println!("FAIL {} on the GPU: {e:#}", path.display());
                }
                reports.push(r);
            }
            Err(e) => {
                failed += 1;
                println!("FAIL {}: {e:#}", path.display());
            }
        }
    }
    if let Some(out) = json {
        let body = match (paths.len(), reports.first()) {
            (1, Some(r)) => Some(serde_json::to_vec(r)?),
            (1, None) => None,
            _ => Some(serde_json::to_vec(&reports)?),
        };
        if let Some(body) = body {
            crate::write_atomic(out, |tmp| Ok(std::fs::write(tmp, body)?))?;
        }
    }
    ensure!(failed == 0, "{failed} of {} models failed", paths.len());
    Ok(())
}

#[cfg(feature = "cuda")]
mod measure {
    use std::path::Path;

    use amafloat_cuda::gguf::{Gpu, Measured};
    use amafloat_scan::model::Model;
    use amafloat_scan::report::Finding;
    use amafloat_scan::{Fit, Samples, ScanReport, Search};
    use anyhow::{Context, Result};
    use serde_json::json;

    /// Native bytes of a finding used for the VRAM sample (the whole model may not fit).
    const SAMPLE: u64 = 1 << 30;
    /// The driver counts free memory in coarse steps: smaller savings cannot be seen in it.
    const VISIBLE: u64 = 16 << 20;

    /// Searches formulas on the GPU: wider matrices than the CPU gets through.
    pub struct Device(pub Gpu);

    impl Device {
        pub fn new() -> Result<Device> {
            Ok(Device(Gpu::new()?))
        }
    }

    impl Search for Device {
        fn max_rows(&self) -> usize {
            8192
        }

        fn formulas(&self, s: &Samples) -> Result<Vec<Option<Fit>>> {
            let fits = self.0.formulas(s.data, s.rows, s.len, s.fit, s.choose, s.base)?;
            Ok(fits.into_iter().map(|f| f.map(|(terms, with, without)| Fit { terms, with, without })).collect())
        }
    }

    /// Decode every finding on the GPU and mark `measured` those whose VRAM saving the
    /// driver confirms to 90%.
    pub fn run(gpu: &Gpu, path: &Path, r: &mut ScanReport) -> Result<()> {
        let model = Model::open(path)?;
        let mut pass = 0.0;
        println!("  GPU (every tensor decoded and compared byte for byte):");
        for f in r.findings.iter_mut().filter(|f| f.status != "potential" && f.status != "disk") {
            if f.detector == "lo_given_hi" {
                pass += low_bytes(gpu, &model, f)?;
                continue;
            }
            let data = f
                .members
                .iter()
                .map(|name| model.tensors.iter().position(|t| &t.name == name).map(|i| model.data(i)).context("tensor vanished"))
                .collect::<Result<Vec<_>>>()?;
            let m = match f.detector.as_str() {
                "shared_dict" => gpu.measure_dict(&data)?,
                _ => {
                    let kind =
                        amafloat_scan::kind_of(&model.tensors[model.tensors.iter().position(|t| t.name == f.tensor_name).context("tensor vanished")?].dtype)
                            .context("no codec for this type")?;
                    if f.detector == "block_rans" {
                        let signed = f.encoding == "I8";
                        gpu.measure_rans(kind, &data, SAMPLE, signed)?
                    } else {
                        gpu.measure_blocks(kind, &data, SAMPLE)?
                    }
                }
            };
            pass += m.seconds;
            let verdict = verdict(f, &m);
            println!("    {}  {:.2} GB/s, {:.1} ms per pass  {verdict}", f.location, m.gb_per_s(), m.seconds * 1e3);
        }
        println!("  decoding everything once takes {pass:.3} s on this GPU");
        Ok(())
    }

    /// Judge the VRAM sample of a finding, note it in the report and describe it.
    fn verdict(f: &mut Finding, m: &Measured) -> String {
        let computed = m.sample.native_bytes.saturating_sub(m.sample.coded_bytes);
        let measured = m.sample.native_vram.saturating_sub(m.sample.coded_vram);
        let visible = computed >= VISIBLE;
        if visible && measured * 10 >= computed * 9 {
            f.status = "measured".into();
        }
        f.metrics["gpu"] = json!({ "decodedBytes": m.decoded_bytes, "seconds": m.seconds, "sampleNativeBytes": m.sample.native_bytes,
            "sampleComputedSaving": computed, "sampleMeasuredSaving": measured, "windowBytes": m.window_bytes });
        let vram = if visible {
            format!(
                "VRAM saved on a {:.0} MB sample: {:.1} MB computed, {:.1} MB measured",
                m.sample.native_bytes as f64 / 1e6,
                computed as f64 / 1e6,
                measured as f64 / 1e6
            )
        } else {
            "saving too small for the driver's VRAM counter".to_string()
        };
        format!("[{}] {vram}", f.status)
    }

    fn low_bytes(gpu: &Gpu, model: &Model, f: &mut Finding) -> Result<f64> {
        let file = model.amaf().context("not an .amaf model")?;
        let members: std::collections::HashSet<&str> = f.members.iter().map(String::as_str).collect();
        let entries: Vec<_> = file.manifest.tensors.iter().filter(|t| members.contains(t.name.as_str())).collect();
        let m = gpu.measure_low_bytes(file, &entries, SAMPLE)?;
        let verdict = verdict(f, &m.coded);
        let raw = m.coded.decoded_bytes as f64 / 1e9 / m.raw_seconds.max(1e-9);
        println!(
            "    {}  {:.2} GB/s ({raw:.2} with raw low bytes), {:.1} ms per pass ({:.1})  {verdict}",
            f.location,
            m.coded.gb_per_s(),
            m.coded.seconds * 1e3,
            m.raw_seconds * 1e3
        );
        Ok(m.coded.seconds)
    }
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use amafloat_scan::{ScanReport, scan, scan_with};

    use super::measure::Device;

    /// The GPU search picks the formulas the CPU picks. Needs an NVIDIA GPU.
    #[test]
    #[ignore]
    fn gpu_formulas_match_the_cpu() {
        let (rows, cols) = (700usize, 3000usize);
        let mut x = 1u64;
        let mut noise = || {
            (0..12)
                .map(|_| {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    (x >> 40) as f32 / (1u64 << 24) as f32
                })
                .sum::<f32>()
                - 6.0
        };
        let mut v: Vec<f32> = (0..rows * cols).map(|_| noise()).collect();
        // Every 50th row is a noisy sum of the next one to six rows.
        for r in (0..rows - 6).step_by(50) {
            for c in 0..cols {
                v[r * cols + c] = 0.3 * noise() + (1..=1 + r / 50 % 6).map(|k| v[(r + k) * cols + c] / k as f32).sum::<f32>();
            }
        }
        let header = format!(r#"{{"w":{{"dtype":"F32","shape":[{rows},{cols}],"data_offsets":[0,{}]}}}}"#, v.len() * 4);
        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend(header.as_bytes());
        file.extend(v.iter().flat_map(|v| v.to_le_bytes()));
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.safetensors");
        std::fs::write(&path, file).unwrap();

        let device = Device::new().unwrap();
        let found = |r: ScanReport| {
            let f = r.findings.into_iter().find(|f| f.detector == "row_formula").unwrap();
            let picked: Vec<_> = f.metrics["best"].as_array().unwrap().iter().map(|b| (b["index"].clone(), b["from"].clone())).collect();
            (picked, f.metrics["predicted"].clone(), f.savings.net_bytes)
        };
        let (cpu, gpu) = (found(scan(&path).unwrap()), found(scan_with(&path, Some(&device)).unwrap()));
        assert_eq!(cpu, gpu);
        assert_eq!(cpu.1, 14);
    }
}
