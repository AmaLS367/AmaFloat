//! Sparse rectangle predictors on native codes (AmaBits `patches.ts`).

use super::quant::Spec;

const SLOTS: usize = 4096;

/// Net bits of a record with `e` exceptions out of `n`: index = number of exceptions.
fn rank_costs(n: usize, bits: usize) -> Vec<i32> {
    let mut log = 0f64;
    (0..=n)
        .map(|e| {
            let cost = ((n - e) * bits) as f64 - (log + 1e-9).ceil() - ((n + 1) as f64).log2().ceil();
            log += ((n - e) as f64 / (e + 1) as f64).log2();
            cost as i32
        })
        .collect()
}

#[derive(Clone, Copy, Default)]
pub(crate) struct Stream {
    pub count: u64,
    pub bits: i64,
    peak: i64,
    pub row: usize,
    pub col: usize,
    pub value: i64,
    pub matches: usize,
}

impl Stream {
    fn add(&mut self, gain: i64, row: usize, col: usize, value: i64, matches: usize) {
        if gain <= 0 {
            return;
        }
        self.count += 1;
        self.bits += gain;
        if gain > self.peak {
            (self.peak, self.row, self.col, self.value, self.matches) = (gain, row, col, value, matches);
        }
    }
}

pub(crate) const KINDS: [&str; 4] = ["rectangle", "vertical", "diagonal", "repeat"];
const RECTANGLE: usize = 0;
const VERTICAL: usize = 1;
const DIAGONAL: usize = 2;
const REPEAT: usize = 3;

pub(crate) struct Grid {
    pub width: usize,
    pub height: usize,
    pub cols: usize,
    address: i64,
    bits: usize,
    costs: [Vec<i32>; 4],
    pub streams: [Stream; 4],
    pub tiles: u64,
}

impl Grid {
    fn new(width: usize, row_width: usize, rows: usize, bits: usize) -> Grid {
        let height = width / 4;
        let cols = row_width / width;
        let address = ((cols * (rows / height)).max(1) as f64).log2().ceil() as i64;
        let costs = [width * height, width * (height - 1), (width - 1) * (height - 1), (width - 2) * (height - 1)].map(|n| rank_costs(n, bits));
        Grid { width, height, cols, address, bits, costs, streams: Default::default(), tiles: 0 }
    }

    /// `data` holds the last 8 rows, row `r` at `r % 8`.
    fn scan(&mut self, data: &[u8], stride: usize, row: usize, dictionary: &mut [u8], origins: &mut [u64]) {
        let (w, h) = (self.width, self.height);
        let n = w * h;
        for col in (0..stride).step_by(w) {
            self.tiles += 1;
            let mut hist = [0u16; 256];
            let mut hash = 2_166_136_261u32;
            let (mut mode, mut peak) = (0u8, 0usize);
            let (mut same, mut left, mut right, mut left2, mut right2) = (0, 0, 0, 0, 0);
            for y in 0..h {
                let start = (row % 8 + y) * stride + col;
                for x in 0..w {
                    let i = start + x;
                    let v = data[i];
                    hist[usize::from(v)] += 1;
                    if usize::from(hist[usize::from(v)]) > peak {
                        peak = usize::from(hist[usize::from(v)]);
                        mode = v;
                    }
                    if w == 16 {
                        hash = (hash ^ u32::from(v)).wrapping_mul(16_777_619);
                    }
                    if y == 0 {
                        continue;
                    }
                    let prev = i - stride;
                    same += usize::from(data[prev] == v);
                    left += usize::from(x > 0 && data[prev - 1] == v);
                    right += usize::from(x + 1 < w && data[prev + 1] == v);
                    left2 += usize::from(x >= 2 && data[prev - 2] == v);
                    right2 += usize::from(x + 2 < w && data[prev + 2] == v);
                }
            }
            let flat = i64::from(self.costs[0][n - peak]) - self.bits as i64;
            let vertical = i64::from(self.costs[1][w * (h - 1) - same]);
            let one = i64::from(self.costs[2][(w - 1) * (h - 1) - left.max(right)]);
            let two = i64::from(self.costs[3][(w - 2) * (h - 1) - left2.max(right2)]);
            self.streams[RECTANGLE].add(flat - self.address, row, col, i64::from(mode), peak);
            // A uniform patch also matches every direction: only label a shift that beats it.
            if vertical > flat {
                self.streams[VERTICAL].add(vertical - self.address, row, col, 0, same);
            }
            if one.max(two) - 2 > flat.max(vertical) {
                let shift = if one >= two {
                    if left >= right { 1 } else { -1 }
                } else if left2 >= right2 {
                    2
                } else {
                    -2
                };
                let matches = if one >= two { left.max(right) } else { left2.max(right2) };
                self.streams[DIAGONAL].add(one.max(two) - 2 - self.address, row, col, shift, matches);
            }
            if w != 16 {
                continue;
            }
            // Direct-mapped cache: compare every code before accepting a hash hit.
            let slot = (hash ^ (hash >> 16)) as usize & (SLOTS - 1);
            let origin = origins[slot];
            let mut equal = origin > 0;
            for y in 0..h {
                let start = (row % 8 + y) * stride + col;
                let dest = slot * n + y * w;
                equal &= dictionary[dest..dest + w] == data[start..start + w];
                dictionary[dest..dest + w].copy_from_slice(&data[start..start + w]);
            }
            if equal {
                self.streams[REPEAT].add((n * self.bits) as i64 - 2 * self.address, row, col, origin as i64 - 1, n);
            }
            origins[slot] = (row / h * self.cols + col / w + 1) as u64;
        }
    }
}

pub(crate) struct Patches {
    data: Vec<u8>,
    dictionary: Vec<u8>,
    origins: Vec<u64>,
    width: usize,
    previous: usize,
    contiguous: usize,
    pub grids: [Grid; 2],
}

impl Patches {
    pub fn create(spec: &Spec, width: usize, rows: usize) -> Option<Patches> {
        // Base-3 packing needs its own cost model.
        if spec.ternary || width > 65536 || !width.is_multiple_of(spec.block_size) || rows < 4 {
            return None;
        }
        Some(Patches {
            data: vec![0; width * 8],
            dictionary: vec![0; SLOTS * 64],
            origins: vec![0; SLOTS],
            width,
            previous: usize::MAX - 1,
            contiguous: 0,
            grids: [16, 32].map(|w| Grid::new(w, width, rows, spec.code_bits)),
        })
    }

    /// One whole weight row of blocks.
    pub fn observe(&mut self, spec: &Spec, blocks: &[u8], row: usize) {
        let mut codes = [0i16; 256];
        let out = &mut self.data[(row % 8) * self.width..(row % 8 + 1) * self.width];
        for (out, block) in out.chunks_exact_mut(spec.block_size).zip(blocks.chunks_exact(spec.block_bytes)) {
            spec.native(block, &mut codes);
            for (o, &c) in out.iter_mut().zip(&codes) {
                *o = (c - spec.code_min) as u8;
            }
        }
        self.contiguous = if row == self.previous.wrapping_add(1) { self.contiguous + 1 } else { 1 };
        self.previous = row;
        for grid in &mut self.grids {
            if self.contiguous >= grid.height && (row + 1).is_multiple_of(grid.height) {
                grid.scan(&self.data, self.width, row + 1 - grid.height, &mut self.dictionary, &mut self.origins);
            }
        }
    }
}
