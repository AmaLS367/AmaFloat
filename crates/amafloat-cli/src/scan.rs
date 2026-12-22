//! `amafloat scan`: print what the pattern scanner finds.

use std::path::{Path, PathBuf};

use anyhow::{Result, ensure};

fn kb(bytes: u64) -> String {
    format!("{:.1} KB", bytes as f64 / 1e3)
}

pub fn run(paths: &[PathBuf], json: Option<&Path>) -> Result<()> {
    let mut reports = Vec::new();
    let mut failed = 0;
    for path in paths {
        match amafloat_scan::scan(path) {
            Ok(r) => {
                println!("{} ({}, {} of F32 scanned, {} other tensors skipped)", r.model_name, r.format_label, kb(r.bytes_read), r.tensors_skipped);
                for f in &r.findings {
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
                let net: u64 = r.findings.iter().map(|f| f.savings.net_bytes).sum();
                println!("  total: {} findings, {} saved ({:.4}% of model)", r.findings.len(), kb(net), net as f64 * 100.0 / r.total_model_bytes.max(1) as f64);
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
