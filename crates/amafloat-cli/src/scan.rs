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
    let best = r.summary["topIndependentEstimateBytes"].as_u64().unwrap_or(0);
    println!("  non-overlapping potential: {} ({:.4}% of model)", kb(best), r.summary["topIndependentEstimatePct"].as_f64().unwrap_or(0.0));
}

pub fn run(paths: &[PathBuf], json: Option<&Path>, gpu: bool) -> Result<()> {
    ensure!(!gpu || cfg!(feature = "cuda"), "--gpu needs a build with `--features cuda`");
    let mut reports = Vec::new();
    let mut failed = 0;
    for path in paths {
        match amafloat_scan::scan(path) {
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
                if gpu {
                    #[cfg(feature = "cuda")]
                    if let Err(e) = measure::run(path, &mut r) {
                        failed += 1;
                        println!("FAIL {} on the GPU: {e:#}", path.display());
                    }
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

    use _amafloat::gguf::{Gpu, Measured};
    use amafloat_scan::ScanReport;
    use amafloat_scan::model::Model;
    use amafloat_scan::report::Finding;
    use anyhow::{Context, Result};
    use serde_json::json;

    /// Native bytes of a finding used for the VRAM sample (the whole model may not fit).
    const SAMPLE: u64 = 1 << 30;
    /// The driver counts free memory in coarse steps: smaller savings cannot be seen in it.
    const VISIBLE: u64 = 16 << 20;

    /// Decode every finding on the GPU and mark `measured` those whose VRAM saving the
    /// driver confirms to 90%.
    pub fn run(path: &Path, r: &mut ScanReport) -> Result<()> {
        let model = Model::open(path)?;
        let gpu = Gpu::new()?;
        let mut pass = 0.0;
        println!("  GPU (every tensor decoded and compared byte for byte):");
        for f in r.findings.iter_mut().filter(|f| f.status != "potential" && f.status != "disk") {
            if f.detector == "lo_given_hi" {
                pass += low_bytes(&gpu, &model, f)?;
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
                    gpu.measure_blocks(kind, &data, SAMPLE)?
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
