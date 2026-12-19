//! Size of every BF16 tensor of a .safetensors file under `bf16_hi_huff` and under the
//! grid codec (`rowint`), with a decode check, without writing an .amaf.
//!
//! `cargo run --release -p amafloat-core --example rowint_scan -- model.safetensors`

use std::collections::BTreeMap;

use amafloat_core::codec::{self, DEFAULT_BLOCK_SIZE};
use amafloat_core::container;
use amafloat_core::rowint;
use amafloat_core::safetensors::SafeTensorsFile;
use amafloat_core::varbit;
use anyhow::{Result, ensure};

fn main() -> Result<()> {
    let path = std::env::args().nth(1).expect("usage: rowint_scan <file.safetensors>");
    let st = SafeTensorsFile::open(path.as_ref())?;
    let (mut src, mut huff, mut best) = (0u64, 0u64, 0u64);
    let mut by: BTreeMap<String, (usize, u64, u64, u64)> = BTreeMap::new();
    for t in &st.tensors {
        let data = st.data(t);
        if t.dtype != "BF16" || data.is_empty() {
            continue;
        }
        let h = codec::encode_bf16(data, DEFAULT_BLOCK_SIZE)?.encoded_bytes().min(data.len() as u64);
        let mut chosen = h;
        let mut pick = None;
        for (rows, cols) in container::matrix_shapes(&t.shape) {
            if let Some(e) = rowint::encode(data, rows, cols, DEFAULT_BLOCK_SIZE)?
                && e.encoded_bytes() < chosen
            {
                let mut syms = vec![0u8; rows * cols];
                varbit::decode_packed(&e.codes.view(), &mut syms)?;
                let mut back = vec![0u8; data.len()];
                let sh = rowint::Shape { layout: e.layout, codebook: e.codebook, rows, cols, unit_len: e.unit_len as usize, tile_h: e.tile_h as usize };
                rowint::decode(sh, &syms, e.code_min, e.offsets.as_deref(), e.neg_zero, &e.scales, &e.exc_idx, &e.exc_val, &mut back)?;
                ensure!(back == data, "{}: grid decode differs", t.name);
                chosen = e.encoded_bytes();
                pick = Some(e);
            }
        }
        if let Some(e) = pick {
            if std::env::var_os("ROWINT_VERBOSE").is_some() {
                eprintln!("GRID {}", t.name);
            }
            let part = t.name.split('.').nth(1).unwrap_or("?");
            let key = format!(
                "{part:16} {:?}/{:?}/{}x{} exc {:.3}%",
                e.layout,
                e.codebook,
                e.tile_h,
                e.unit_len,
                100.0 * e.exc_idx.len() as f64 / (e.rows * e.cols) as f64
            );
            let d = by.entry(key).or_default();
            d.0 += 1;
            d.1 += data.len() as u64;
            d.2 += h;
            d.3 += chosen;
        }
        src += data.len() as u64;
        huff += h;
        best += chosen;
    }
    for (k, (n, s, h, b)) in &by {
        println!(
            "{k:44} n={n:4}  {:8.1} MB raw  hi_huff {:7.1} MB ({:.2} b/w)  grid {:7.1} MB ({:.2} b/w)",
            *s as f64 / 1e6,
            *h as f64 / 1e6,
            16.0 * *h as f64 / *s as f64,
            *b as f64 / 1e6,
            16.0 * *b as f64 / *s as f64
        );
    }
    println!(
        "BF16 total: raw {:.3} GB  hi_huff {:.3} GB  with grid {:.3} GB  (saves {:.1} MB)",
        src as f64 / 1e9,
        huff as f64 / 1e9,
        best as f64 / 1e9,
        (huff - best) as f64 / 1e6
    );
    Ok(())
}
