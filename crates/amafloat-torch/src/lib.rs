//! Huffman-coded BF16 tensors for PyTorch: encode on the CPU, decode a whole tensor (or
//! several in one launch) into a BF16 buffer on the GPU, on the caller's CUDA stream.
//!
//! Layout: the tensor's `n` values, zero-padded to `N` rows of [`K`] (`N % 4 == 0`), as an
//! [`amafloat_core::hgemv`] layout with 4 rows per group, code length limit 8 and
//! `ceil(G / gps)` slices (`G = N / 4` row groups). See `kernels/flat.cu`.

pub mod formula;
pub mod gguf;
pub mod queue;

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::Mutex;

use amafloat_core::hgemv;
use anyhow::{Result, bail, ensure};
use cudarc::driver::sys;

/// Row length of the flat layout.
pub const K: usize = 256;
/// Rows per group (streams per lane).
pub const HR: usize = 4;
/// Threads per block of `flat_decode_<nt>`: 64, 128 or 256.
pub const BLOCK_SIZES: [usize; 3] = [64, 128, 256];
/// Default row groups per slice: smaller = more threads (small tensors decode faster),
/// larger = less zero padding between streams.
pub const GPS: usize = 64;

/// One encoded tensor. `blob` = `lut` (256 u16) | `off` (S + 1 u32) | `stream` | `lo`, each
/// part 256-byte aligned; the offsets are bytes into `blob`.
pub struct Encoded {
    pub n: usize,
    pub rows: usize,
    pub slices: usize,
    pub blob: Vec<u8>,
    pub off_lut: usize,
    pub off_off: usize,
    pub off_stream: usize,
    pub off_lo: usize,
}

impl Encoded {
    pub fn groups(&self) -> usize {
        self.rows / HR
    }
    /// BF16 values the decoder writes (padded size).
    pub fn padded(&self) -> usize {
        self.rows * K
    }
    /// Thread blocks of `flat_decode_<nt>` for this tensor.
    pub fn blocks(&self, nt: usize) -> usize {
        (self.slices * 32 * HR).div_ceil(nt)
    }
}

fn align(v: &mut Vec<u8>) -> usize {
    v.resize(v.len().next_multiple_of(256), 0);
    v.len()
}

/// Encode BF16 bits `w`; `gps` row groups per slice (0 = [`GPS`]).
pub fn encode(w: &[u16], gps: usize) -> Result<Encoded> {
    ensure!(!w.is_empty(), "empty tensor");
    let gps = if gps == 0 { GPS } else { gps };
    let rows = w.len().div_ceil(K).next_multiple_of(HR);
    let groups = rows / HR;
    let slices = groups.div_ceil(gps);
    let padded;
    let src = if rows * K == w.len() {
        w
    } else {
        let mut p = vec![0u16; rows * K];
        p[..w.len()].copy_from_slice(w);
        padded = p;
        &padded[..]
    };
    let h = hgemv::encode(src, rows, K, HR, slices, 8)?;
    ensure!(h.lb == 8 && h.lut.len() == 256 && !h.split, "unexpected layout");
    let mut blob = Vec::with_capacity(h.stream.len() * 4 + h.lo.len() + 4096);
    let off_lut = blob.len();
    blob.extend_from_slice(bytemuck::cast_slice(&h.lut));
    let off_off = align(&mut blob);
    blob.extend_from_slice(bytemuck::cast_slice(&h.slice_off));
    let off_stream = align(&mut blob);
    blob.extend_from_slice(bytemuck::cast_slice(&h.stream));
    let off_lo = align(&mut blob);
    blob.extend_from_slice(&h.lo);
    align(&mut blob);
    Ok(Encoded { n: w.len(), rows, slices, blob, off_lut, off_off, off_stream, off_lo })
}

/// CPU decode of an [`Encoded`] blob back to `n` BF16 values (for tests).
pub fn decode_cpu(blob: &[u8], n: usize, rows: usize, slices: usize, off: [usize; 4]) -> Result<Vec<u16>> {
    let [off_lut, off_off, off_stream, off_lo] = off;
    let lut: Vec<u16> = bytemuck::pod_collect_to_vec(&blob[off_lut..off_lut + 512]);
    let slice_off: Vec<u32> = bytemuck::pod_collect_to_vec(&blob[off_off..off_off + (slices + 1) * 4]);
    let words = (off_lo - off_stream) / 4;
    let stream: Vec<u32> = bytemuck::pod_collect_to_vec(&blob[off_stream..off_stream + words * 4]);
    let lo = blob[off_lo..off_lo + rows * K].to_vec();
    let mut lengths = [0u8; 256];
    for e in &lut {
        lengths[(e >> 8) as usize] = (e & 0xff) as u8;
    }
    let h = hgemv::HgemvLayout { n: rows, k: K, rows: HR, slices, split: false, lb: 8, lengths, lut, slice_off, stream, lo };
    let mut out = hgemv::decode(&h);
    out.truncate(n);
    Ok(out)
}

const PTX: &str = concat!(include_str!(concat!(env!("OUT_DIR"), "/flat.ptx")), "\0");

/// Kernels per (CUDA context, name): the caller's current context, e.g. PyTorch's.
static FUNCS: Mutex<Option<HashMap<(usize, String), usize>>> = Mutex::new(None);

fn check(r: sys::CUresult, what: &str) -> Result<()> {
    if r != sys::CUresult::CUDA_SUCCESS {
        bail!("{what}: {r:?}");
    }
    Ok(())
}

fn function(nt: usize, bytes: bool) -> Result<sys::CUfunction> {
    ensure!(BLOCK_SIZES.contains(&nt), "block size must be 64, 128 or 256");
    kernel(&format!("{}_decode_{nt}", if bytes { "byte" } else { "flat" }))
}

fn kernel(name: &str) -> Result<sys::CUfunction> {
    unsafe {
        let mut ctx: sys::CUcontext = std::ptr::null_mut();
        check(sys::cuCtxGetCurrent(&mut ctx), "cuCtxGetCurrent")?;
        ensure!(!ctx.is_null(), "no current CUDA context (initialize CUDA in PyTorch first)");
        let mut g = FUNCS.lock().unwrap();
        let map = g.get_or_insert_with(HashMap::new);
        if let Some(&f) = map.get(&(ctx as usize, name.to_string())) {
            return Ok(f as sys::CUfunction);
        }
        // One module per context holds every kernel.
        let mut m: sys::CUmodule = std::ptr::null_mut();
        check(sys::cuModuleLoadData(&mut m, PTX.as_ptr() as *const c_void), "cuModuleLoadData")?;
        let mut f: sys::CUfunction = std::ptr::null_mut();
        let cname = std::ffi::CString::new(name).unwrap();
        check(sys::cuModuleGetFunction(&mut f, m, cname.as_ptr()), "cuModuleGetFunction")?;
        map.insert((ctx as usize, name.to_string()), f as usize);
        Ok(f)
    }
}

/// A BF16 tensor found to be a grid ([`amafloat_core::rowint`]), laid out for `grid_decode`:
/// row-major symbols packed `bits` per weight, a scale (and code offset) per unit, the
/// float codebook's values if any, and the exceptions (row-major index, BF16 bits).
pub struct Grid {
    pub rows: usize,
    pub cols: usize,
    pub th: usize,
    pub tw: usize,
    pub per_row: usize,
    pub bits: usize,
    pub code_min: i32,
    pub neg_zero: i32,
    pub sym: Vec<u8>,
    pub scale: Vec<f32>,
    pub offset: Option<Vec<i16>>,
    pub table: Option<Vec<f32>>,
    pub exc_idx: Vec<u32>,
    pub exc_val: Vec<u16>,
    /// Name of the fit, e.g. `group_int/32` or `tile_e2m1/32x1`.
    pub kind: String,
}

impl Grid {
    /// VRAM bytes of all parts.
    pub fn bytes(&self) -> usize {
        self.sym.len()
            + self.scale.len() * 4
            + self.offset.as_ref().map_or(0, |o| o.len() * 2)
            + self.table.as_ref().map_or(0, |_| 1024)
            + self.exc_idx.len() * 12
    }
}

/// Fit BF16 bits `w` (shape `shape`, row-major) as a grid; `None` if it is not one.
pub fn grid_encode(w: &[u16], shape: &[u64]) -> Result<Option<Grid>> {
    use amafloat_core::{container, rowint, varbit};
    let data: &[u8] = bytemuck::cast_slice(w);
    let mut best: Option<Grid> = None;
    for (rows, cols) in container::matrix_shapes(shape) {
        let Some((e, _)) = rowint::encode_by(data, rows, cols, amafloat_core::codec::DEFAULT_BLOCK_SIZE, rowint::Metric::Packed)? else { continue };
        let mut syms = vec![0u8; rows * cols];
        varbit::decode_packed(&e.codes.view(), &mut syms)?;
        let sh = rowint::Shape { layout: e.layout, codebook: e.codebook, rows, cols, unit_len: e.unit_len as usize, tile_h: e.tile_h as usize };
        // Check the fit decodes back exactly before trusting it.
        let mut back = vec![0u8; data.len()];
        rowint::decode(sh, &syms, e.code_min, e.offsets.as_deref(), e.neg_zero, &e.scales, &e.exc_idx, &e.exc_val, &mut back)?;
        if back != data {
            continue;
        }
        let rm = sh.row_major(&syms)?;
        let top = rm.iter().copied().max().unwrap_or(0);
        let bits = if top < 4 {
            2
        } else if top < 16 {
            4
        } else {
            8
        };
        let per_byte = 8 / bits;
        let mut sym = vec![0u8; rm.len().div_ceil(per_byte)];
        for (i, &s) in rm.iter().enumerate() {
            sym[i / per_byte] |= s << ((i % per_byte) * bits);
        }
        let (th, tw, per_row) = sh.geometry();
        let cb = e.codebook;
        let g = Grid {
            rows,
            cols,
            th,
            tw,
            per_row,
            bits,
            code_min: e.code_min,
            neg_zero: e.neg_zero.map_or(-1, i32::from),
            sym,
            scale: e.scales,
            offset: e.offsets,
            table: (!cb.is_int()).then(|| (0..=255u8).map(|s| cb.value(s)).collect()),
            exc_idx: e.exc_idx,
            exc_val: e.exc_val,
            kind: format!("{:?}_{:?}/{}x{}", e.layout, cb, th, tw).to_lowercase(),
        };
        if best.as_ref().is_none_or(|b| g.bytes() < b.bytes()) {
            best = Some(g);
        }
    }
    Ok(best)
}

/// Launch `grid_decode` for one tensor on `stream`; device addresses of its parts (`offset`,
/// `table` 0 = none) and of `out` (`fmt` 0 = BF16, 1 = FP16, 2 = F32). Asynchronous.
#[allow(clippy::too_many_arguments)]
pub fn grid_launch(
    sym: u64,
    scale: u64,
    offset: u64,
    table: u64,
    out: u64,
    n: usize,
    geom: (usize, usize, usize, usize),
    code_min: i32,
    neg_zero: i32,
    bits: usize,
    fmt: usize,
    stream: u64,
) -> Result<()> {
    if n == 0 {
        return Ok(());
    }
    ensure!(matches!(bits, 2 | 4 | 8) && fmt <= 2, "grid_launch: bad bits or format");
    let (cols, th, tw, per_row) = geom;
    // struct GridDesc in flat.cu: 5 pointers, n, then 8 ints.
    let mut d = [0u8; 5 * 8 + 8 + 8 * 4];
    for (i, p) in [sym, scale, offset, table, out].iter().enumerate() {
        d[i * 8..i * 8 + 8].copy_from_slice(&p.to_le_bytes());
    }
    d[40..48].copy_from_slice(&(n as i64).to_le_bytes());
    for (i, v) in [cols as i32, th as i32, tw as i32, per_row as i32, code_min, neg_zero, bits as i32, fmt as i32].iter().enumerate() {
        d[48 + i * 4..52 + i * 4].copy_from_slice(&v.to_le_bytes());
    }
    let f = kernel("grid_decode")?;
    let per = if cols.is_multiple_of(8) { 8 } else { 1 };
    let blocks = n.div_ceil(per * 256);
    let mut params = [d.as_mut_ptr() as *mut c_void];
    // The struct is passed by value: its bytes are the one kernel parameter.
    unsafe {
        check(
            sys::cuLaunchKernel(f, blocks as u32, 1, 1, 256, 1, 1, 0, stream as sys::CUstream, params.as_mut_ptr(), std::ptr::null_mut()),
            "cuLaunchKernel grid_decode",
        )
    }
}

/// Size of one descriptor (`struct Desc` in flat.cu).
pub const DESC_BYTES: usize = 56;

/// Descriptor of one tensor: device addresses of its blob parts, the output, its first block,
/// and the output format (0 = the 16-bit symbols as they are, 1 = FP16 from BF16, 2 = F32 from
/// BF16, 3 = F32 from FP16; see `kernels/flat.cu`).
#[allow(clippy::too_many_arguments)]
pub fn desc(base: u64, e_off: [usize; 4], out: u64, slices: usize, groups: usize, block0: usize, fmt: usize) -> [u8; DESC_BYTES] {
    let [off_lut, off_off, off_stream, off_lo] = e_off;
    let mut d = [0u8; DESC_BYTES];
    let ptrs = [base + off_stream as u64, base + off_off as u64, base + off_lo as u64, base + off_lut as u64, out];
    for (i, p) in ptrs.iter().enumerate() {
        d[i * 8..i * 8 + 8].copy_from_slice(&p.to_le_bytes());
    }
    for (i, v) in [slices as i32, groups as i32, block0 as i32, fmt as i32].iter().enumerate() {
        d[40 + i * 4..44 + i * 4].copy_from_slice(&v.to_le_bytes());
    }
    d
}

/// Launch `flat_decode_<nt>` over `nd` device descriptors at `descs` covering `blocks`
/// blocks of `nt` threads, on `stream` (a `CUstream`, 0 = legacy default stream), with a grid
/// of at most `grid` blocks (0 = `blocks`) that loops over the rest. `bytes`: 8-bit tensors
/// ([`queue`]), decoded by `byte_decode_<nt>`. Asynchronous.
pub fn launch(descs: u64, nd: usize, blocks: usize, nt: usize, grid: usize, stream: u64, bytes: bool) -> Result<()> {
    if nd == 0 || blocks == 0 {
        return Ok(());
    }
    let f = function(nt, bytes)?;
    let mut p_descs = descs;
    let mut p_nd = nd as i32;
    let mut p_blocks = blocks as i32;
    let grid = if grid == 0 { blocks } else { grid.min(blocks) };
    let mut params = [&mut p_descs as *mut u64 as *mut c_void, &mut p_nd as *mut i32 as *mut c_void, &mut p_blocks as *mut i32 as *mut c_void];
    unsafe {
        check(
            sys::cuLaunchKernel(f, grid as u32, 1, 1, nt as u32, 1, 1, 0, stream as sys::CUstream, params.as_mut_ptr(), std::ptr::null_mut()),
            "cuLaunchKernel decode",
        )
    }
}

#[cfg(feature = "python")]
mod py {
    use std::path::PathBuf;

    use amafloat_core::container;
    use pyo3::exceptions::PyRuntimeError;
    use pyo3::prelude::*;
    use pyo3::types::PyBytes;

    fn err(e: anyhow::Error) -> PyErr {
        PyRuntimeError::new_err(format!("{e:#}"))
    }

    /// encode(ptr, n, gps=0) -> (blob: bytes, rows, slices, (off_lut, off_off, off_stream, off_lo))
    /// `ptr`: address of `n` contiguous BF16 values in host memory.
    #[pyfunction]
    #[pyo3(signature = (ptr, n, gps=0))]
    fn encode(py: Python<'_>, ptr: usize, n: usize, gps: usize) -> PyResult<(Py<PyBytes>, usize, usize, (usize, usize, usize, usize))> {
        let w: &[u16] = unsafe { std::slice::from_raw_parts(ptr as *const u16, n) };
        let e = py.detach(|| super::encode(w, gps)).map_err(err)?;
        let blob = PyBytes::new(py, &e.blob).unbind();
        Ok((blob, e.rows, e.slices, (e.off_lut, e.off_off, e.off_stream, e.off_lo)))
    }

    /// decode_cpu(blob, n, rows, slices, offsets) -> bytes (n BF16 values)
    #[pyfunction]
    fn decode_cpu(py: Python<'_>, blob: &[u8], n: usize, rows: usize, slices: usize, offsets: (usize, usize, usize, usize)) -> PyResult<Py<PyBytes>> {
        let o = [offsets.0, offsets.1, offsets.2, offsets.3];
        let v = super::decode_cpu(blob, n, rows, slices, o).map_err(err)?;
        Ok(PyBytes::new(py, bytemuck::cast_slice(&v)).unbind())
    }

    /// desc(base, offsets, out, slices, groups, block0, fmt=0) -> bytes (one descriptor)
    #[pyfunction]
    #[pyo3(signature = (base, offsets, out, slices, groups, block0, fmt=0))]
    #[allow(clippy::too_many_arguments)]
    fn desc(
        py: Python<'_>,
        base: u64,
        offsets: (usize, usize, usize, usize),
        out: u64,
        slices: usize,
        groups: usize,
        block0: usize,
        fmt: usize,
    ) -> Py<PyBytes> {
        let d = super::desc(base, [offsets.0, offsets.1, offsets.2, offsets.3], out, slices, groups, block0, fmt);
        PyBytes::new(py, &d).unbind()
    }

    /// launch(descs, nd, blocks, nt, grid, stream, bytes=False): decode `nd` tensors (device
    /// descriptors) on `stream` with at most `grid` blocks (0 = one per virtual block).
    /// `bytes`: the tensors come from `encode_bytes`.
    #[pyfunction]
    #[pyo3(signature = (descs, nd, blocks, nt, grid, stream, bytes=false))]
    fn launch(descs: u64, nd: usize, blocks: usize, nt: usize, grid: usize, stream: u64, bytes: bool) -> PyResult<()> {
        super::launch(descs, nd, blocks, nt, grid, stream, bytes).map_err(err)
    }

    /// encode_bytes(ptr, n, runs=0) -> (blob: bytes, runs, warps, (off_lut, off_off, off_stream))
    /// `ptr`: address of `n` contiguous 8-bit values in host memory; `runs` per warp.
    #[pyfunction]
    #[pyo3(signature = (ptr, n, runs=0))]
    fn encode_bytes(py: Python<'_>, ptr: usize, n: usize, runs: usize) -> PyResult<(Py<PyBytes>, usize, usize, (usize, usize, usize))> {
        let w: &[u8] = unsafe { std::slice::from_raw_parts(ptr as *const u8, n) };
        let e = py.detach(|| super::queue::encode(w, runs)).map_err(err)?;
        let blob = PyBytes::new(py, &e.blob).unbind();
        Ok((blob, e.runs, e.warps, (e.off_lut, e.off_off, e.off_stream)))
    }

    /// decode_bytes_cpu(blob, n, runs, warps, offsets) -> bytes
    #[pyfunction]
    fn decode_bytes_cpu(py: Python<'_>, blob: &[u8], n: usize, runs: usize, warps: usize, offsets: (usize, usize, usize)) -> PyResult<Py<PyBytes>> {
        let v = super::queue::decode_cpu(blob, n, runs, warps, [offsets.0, offsets.1, offsets.2]).map_err(err)?;
        Ok(PyBytes::new(py, &v).unbind())
    }

    /// grid_encode(ptr, shape) -> None | dict: a BF16 tensor (`ptr`: host address of its
    /// contiguous values) fitted as codebook codes times shared scales; see `Grid`.
    #[pyfunction]
    fn grid_encode<'py>(py: Python<'py>, ptr: usize, shape: Vec<u64>) -> PyResult<Option<Bound<'py, pyo3::types::PyDict>>> {
        let n: u64 = shape.iter().product();
        let w: &[u16] = unsafe { std::slice::from_raw_parts(ptr as *const u16, n as usize) };
        let Some(g) = py.detach(|| super::grid_encode(w, &shape)).map_err(err)? else { return Ok(None) };
        let d = pyo3::types::PyDict::new(py);
        let b = |v: &[u8]| PyBytes::new(py, v);
        d.set_item("geom", (g.cols, g.th, g.tw, g.per_row))?;
        d.set_item("bits", g.bits)?;
        d.set_item("code_min", g.code_min)?;
        d.set_item("neg_zero", g.neg_zero)?;
        d.set_item("kind", &g.kind)?;
        d.set_item("sym", b(&g.sym))?;
        d.set_item("scale", b(bytemuck::cast_slice(&g.scale)))?;
        d.set_item("offset", g.offset.as_ref().map(|o| b(bytemuck::cast_slice(o))))?;
        d.set_item("table", g.table.as_ref().map(|t| b(bytemuck::cast_slice(t))))?;
        d.set_item("exc_idx", b(bytemuck::cast_slice(&g.exc_idx)))?;
        d.set_item("exc_val", b(bytemuck::cast_slice(&g.exc_val)))?;
        Ok(Some(d))
    }

    /// grid_launch(sym, scale, offset, table, out, n, geom, code_min, neg_zero, bits, fmt, stream)
    #[pyfunction]
    #[allow(clippy::too_many_arguments)]
    fn grid_launch(
        sym: u64,
        scale: u64,
        offset: u64,
        table: u64,
        out: u64,
        n: usize,
        geom: (usize, usize, usize, usize),
        code_min: i32,
        neg_zero: i32,
        bits: usize,
        fmt: usize,
        stream: u64,
    ) -> PyResult<()> {
        super::grid_launch(sym, scale, offset, table, out, n, geom, code_min, neg_zero, bits, fmt, stream).map_err(err)
    }

    /// An `.amaf` container (`amafloat compress`), decoded tensor by tensor on the CPU.
    #[pyclass(frozen)]
    struct AmafFile(container::AmafFile);

    #[pymethods]
    impl AmafFile {
        #[new]
        fn new(path: PathBuf) -> PyResult<Self> {
            container::AmafFile::open(&path).map(Self).map_err(err)
        }

        /// The source safetensors header (JSON).
        fn header(&self) -> &str {
            &self.0.manifest.source_header
        }

        /// Tensor names, in the order `decode` indexes them.
        fn names(&self) -> Vec<String> {
            self.0.manifest.tensors.iter().map(|t| t.name.clone()).collect()
        }

        /// decode(index, ptr, len): write one tensor's original bytes to host memory at
        /// `ptr` (checks its CRC-32).
        fn decode(&self, py: Python<'_>, index: usize, ptr: usize, len: usize) -> PyResult<()> {
            let t = self.0.manifest.tensors.get(index).ok_or_else(|| err(anyhow::anyhow!("no tensor {index}")))?;
            let out: &mut [u8] = if len == 0 { &mut [] } else { unsafe { std::slice::from_raw_parts_mut(ptr as *mut u8, len) } };
            py.detach(|| self.0.decode_tensor(t, out)).map_err(err)
        }
    }

    #[pymodule]
    fn _amafloat(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add_class::<AmafFile>()?;
        m.add_function(wrap_pyfunction!(grid_encode, m)?)?;
        m.add_function(wrap_pyfunction!(grid_launch, m)?)?;
        m.add_function(wrap_pyfunction!(encode, m)?)?;
        m.add_function(wrap_pyfunction!(decode_cpu, m)?)?;
        m.add_function(wrap_pyfunction!(desc, m)?)?;
        m.add_function(wrap_pyfunction!(launch, m)?)?;
        m.add_function(wrap_pyfunction!(encode_bytes, m)?)?;
        m.add_function(wrap_pyfunction!(decode_bytes_cpu, m)?)?;
        m.add("K", super::K)?;
        m.add("HR", super::HR)?;
        m.add("GPS", super::GPS)?;
        m.add("DESC_BYTES", super::DESC_BYTES)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_cpu() {
        let mut s = 0x1234_5678u32;
        for n in [1usize, 255, 256, 1000, 4096, 70_001] {
            let w: Vec<u16> = (0..n)
                .map(|_| {
                    s ^= s << 13;
                    s ^= s >> 17;
                    s ^= s << 5;
                    // BF16-like: exponent around 120, random mantissa and sign.
                    ((((s >> 24) & 0x80) | (0x3c + (s % 3))) as u16) << 8 | (s & 0xff) as u16
                })
                .collect();
            let e = encode(&w, 4).unwrap();
            let d = decode_cpu(&e.blob, e.n, e.rows, e.slices, [e.off_lut, e.off_off, e.off_stream, e.off_lo]).unwrap();
            assert_eq!(d, w, "n = {n}");
        }
    }
}
