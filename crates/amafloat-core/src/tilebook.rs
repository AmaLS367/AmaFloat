//! Tile-codebook Huffman codec for weights that are already quantized (AWQ / GPTQ int4,
//! INT8, FP8).
//!
//! A quantizer scales every group of weights (e.g. 128 inputs of one output) by its own
//! factor, so the distribution of the codes changes from group to group while one Huffman
//! table per tensor has to fit them all. Here the tensor is a matrix of bytes cut into
//! tiles shaped like those groups, and every tile picks one of up to [`MAX_BOOKS`] tables.
//!
//! A tile is `tile_rows` rows of one lane `lane_bits` wide:
//!
//! ```text
//! AWQ int4   [in, out / 8] u32   a group is 128 rows of one nibble    128 x 4
//! GPTQ int4  [in / 8, out] u32   a group is 16 rows of one word        16 x 32
//! FP8        [out, in] u8        part of a row                          1 x 1024
//! ```
//!
//! The shape is not read from metadata: the encoder tries [`SHAPES`] on a sample. Tiles
//! are coded as bytes; with 4-bit lanes two vertically adjacent nibbles make a byte, so a
//! symbol never mixes two groups. Blocks are whole bands (rows of tiles) and start on a
//! `u32` word, so they decode in parallel.

use anyhow::{Context, Result, ensure};
use rayon::prelude::*;

use crate::bits::{BitReader, BitWriter};
use crate::huffman::{Codebook, MAX_LEN, code_lengths};

/// Most tables per tensor (16 and 32 gain nothing on real models).
pub const MAX_BOOKS: usize = 8;

/// Tile shapes tried by [`encode`]: `(tile_rows, lane_bits)`.
pub const SHAPES: [(u32, u32); 10] = [(128, 4), (64, 4), (32, 4), (32, 32), (16, 32), (8, 32), (4, 32), (1, 1024), (1, 512), (1, 256)];

/// Tensors below this size cannot pay for their tables.
const MIN_BYTES: usize = 1 << 14;
/// Bytes sampled to compare tile shapes and to train the tables.
const SAMPLE_BYTES: usize = 1 << 20;
const TRAIN_ROUNDS: usize = 5;
/// Fixed point of the training costs: 1/256 bit.
const COST_ONE: f64 = 256.0;

/// A byte matrix and how it is cut into tiles.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tiling {
    pub rows: usize,
    pub row_bytes: usize,
    pub tile_rows: usize,
    /// 4, or a multiple of 8.
    pub lane_bits: usize,
}

impl Tiling {
    pub fn validate(&self) -> Result<()> {
        ensure!(self.rows > 0 && self.row_bytes > 0, "tile_book: empty matrix");
        ensure!(self.rows.checked_mul(self.row_bytes).is_some_and(|n| n <= isize::MAX as usize / 8), "tile_book: matrix too large");
        ensure!(self.tile_rows > 0, "tile_book: tile_rows is 0");
        if self.lane_bits == 4 {
            ensure!(self.tile_rows.is_multiple_of(2) && self.rows.is_multiple_of(2), "tile_book: 4-bit lanes need even row counts");
        } else {
            ensure!(self.lane_bits > 0 && self.lane_bits.is_multiple_of(8), "tile_book: bad lane width {}", self.lane_bits);
        }
        Ok(())
    }

    /// Tiles in one band.
    pub fn lanes(&self) -> usize {
        (self.row_bytes * 8).div_ceil(self.lane_bits)
    }

    pub fn bands(&self) -> usize {
        self.rows.div_ceil(self.tile_rows)
    }

    pub fn tiles(&self) -> usize {
        self.lanes() * self.bands()
    }

    /// Bytes of a full band.
    fn band_bytes(&self) -> usize {
        self.tile_rows.min(self.rows) * self.row_bytes
    }

    fn bands_per_block(&self, block_size: u32) -> usize {
        (block_size as usize / self.band_bytes()).max(1)
    }

    pub fn blocks(&self, block_size: u32) -> usize {
        self.bands().div_ceil(self.bands_per_block(block_size))
    }

    /// The bytes of tile `lane` of a band (`band` may be the shorter last one).
    #[inline]
    fn read(&self, band: &[u8], lane: usize, mut f: impl FnMut(u8)) {
        if self.lane_bits == 4 {
            let (col, shift) = (lane / 2, 4 * (lane % 2));
            for pair in band.chunks_exact(2 * self.row_bytes) {
                f((pair[col] >> shift) & 15 | ((pair[self.row_bytes + col] >> shift) & 15) << 4);
            }
        } else {
            let w = self.lane_bits / 8;
            let cols = lane * w..((lane + 1) * w).min(self.row_bytes);
            for row in band.chunks_exact(self.row_bytes) {
                row[cols.clone()].iter().for_each(|&b| f(b));
            }
        }
    }

    /// Inverse of [`Self::read`]; `band` starts zeroed.
    #[inline]
    fn write(&self, band: &mut [u8], lane: usize, mut f: impl FnMut() -> Result<u8>) -> Result<()> {
        if self.lane_bits == 4 {
            let (col, shift) = (lane / 2, 4 * (lane % 2));
            for pair in band.chunks_exact_mut(2 * self.row_bytes) {
                let b = f()?;
                pair[col] |= (b & 15) << shift;
                pair[self.row_bytes + col] |= (b >> 4) << shift;
            }
        } else {
            let w = self.lane_bits / 8;
            let cols = lane * w..((lane + 1) * w).min(self.row_bytes);
            for row in band.chunks_exact_mut(self.row_bytes) {
                for b in &mut row[cols.clone()] {
                    *b = f()?;
                }
            }
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct EncodedTileBook {
    pub tiling: Tiling,
    pub block_size: u32,
    /// Code lengths, 256 per table.
    pub lengths: Vec<u8>,
    /// Table of every tile, band by band.
    pub ids: Vec<u8>,
    /// `blocks + 1` word offsets into `stream`.
    pub offsets: Vec<u32>,
    pub stream: Vec<u32>,
}

impl EncodedTileBook {
    /// Size with the table ids stored as they are.
    pub fn encoded_bytes(&self) -> u64 {
        (self.lengths.len() + self.ids.len() + self.offsets.len() * 4 + self.stream.len() * 4) as u64
    }
}

type Hist = [u64; 256];
/// Cost of every byte under every table, laid out for summing all tables at once.
type Costs = Vec<[u32; MAX_BOOKS]>;

/// Ideal code lengths of smoothed histograms; unused tables are never picked.
fn costs(hists: &[Hist]) -> Costs {
    let mut c = vec![[u32::MAX >> 12; MAX_BOOKS]; 256];
    for (k, h) in hists.iter().enumerate() {
        let n = h.iter().sum::<u64>() as f64;
        if n > 0.0 {
            for (s, row) in c.iter_mut().enumerate() {
                row[k] = (((n + 256.0 * 0.05) / (h[s] as f64 + 0.05)).log2() * COST_ONE) as u32;
            }
        }
    }
    c
}

fn cheapest(t: &Tiling, band: &[u8], lane: usize, c: &Costs) -> (u8, u64) {
    let mut sum = [0u64; MAX_BOOKS];
    t.read(band, lane, |b| {
        for (s, x) in sum.iter_mut().zip(&c[b as usize]) {
            *s += u64::from(*x);
        }
    });
    let (k, best) = sum.iter().enumerate().min_by_key(|(_, s)| **s).unwrap();
    (k as u8, *best)
}

/// Tables fitted to a sample of bands (k-means where the distance is the coded size),
/// and the sample's coded size in bits per byte, table ids included.
fn train(t: &Tiling, data: &[u8]) -> (Costs, f64) {
    let bands: Vec<&[u8]> = data.chunks(t.band_bytes()).collect();
    let lanes = t.lanes();
    // Whole lanes from bands spread over the tensor.
    let nb = bands.len().min(64.max(SAMPLE_BYTES / t.band_bytes()));
    let tile_bytes = (t.band_bytes() / lanes).max(1);
    let per_band = (SAMPLE_BYTES / (nb * tile_bytes)).clamp(1, lanes);
    let sample: Vec<(&[u8], usize)> =
        (0..nb).flat_map(|i| (0..per_band).map(move |j| (i, j))).map(|(i, j)| (bands[i * bands.len() / nb], j * lanes / per_band)).collect();

    let hist = |ids: &[u8]| -> Vec<Hist> {
        let mut h = vec![[0u64; 256]; MAX_BOOKS];
        for (&(band, lane), &k) in sample.iter().zip(ids) {
            t.read(band, lane, |b| h[k as usize][b as usize] += 1);
        }
        h
    };
    let bytes = |h: &[Hist]| h.iter().flatten().sum::<u64>() as f64;

    // Start from tiles sorted by how badly the common table fits them.
    let common = hist(&vec![0; sample.len()]);
    let c = costs(&common[..1]);
    let mut order: Vec<(u64, usize)> = sample.iter().enumerate().map(|(i, &(b, l))| (cheapest(t, b, l, &c).1, i)).collect();
    order.sort_unstable();
    let mut ids = vec![0u8; sample.len()];
    for (rank, &(_, i)) in order.iter().enumerate() {
        ids[i] = (rank * MAX_BOOKS / sample.len()) as u8;
    }
    let mut total = 0;
    let mut c = costs(&hist(&ids));
    for _ in 0..TRAIN_ROUNDS {
        total = 0;
        for (id, &(band, lane)) in ids.iter_mut().zip(&sample) {
            let (k, bits) = cheapest(t, band, lane, &c);
            *id = k;
            total += bits;
        }
        c = costs(&hist(&ids));
    }
    let id_bits = sample.len() as f64 * (MAX_BOOKS as f64).log2();
    (c, (total as f64 / COST_ONE + id_bits) / bytes(&common))
}

/// Table of every tile under `c`, and the histogram of every table.
fn assign(t: &Tiling, data: &[u8], c: &Costs) -> (Vec<u8>, Vec<Hist>) {
    let mut ids = vec![0u8; t.tiles()];
    let hists = ids
        .par_chunks_mut(t.lanes())
        .zip(data.par_chunks(t.band_bytes()))
        .fold(
            || vec![[0u64; 256]; MAX_BOOKS],
            |mut h, (ids, band)| {
                for (lane, id) in ids.iter_mut().enumerate() {
                    *id = cheapest(t, band, lane, c).0;
                    t.read(band, lane, |b| h[*id as usize][b as usize] += 1);
                }
                h
            },
        )
        .reduce(
            || vec![[0u64; 256]; MAX_BOOKS],
            |mut a, b| {
                a.iter_mut().flatten().zip(b.iter().flatten()).for_each(|(x, y)| *x += y);
                a
            },
        );
    (ids, hists)
}

/// Code `data` with one given tiling.
pub fn encode_with(data: &[u8], t: Tiling, block_size: u32) -> Result<EncodedTileBook> {
    t.validate()?;
    ensure!(data.len() == t.rows * t.row_bytes, "tile_book: size mismatch");
    ensure!(block_size > 0, "block_size must be > 0");
    let (c, _) = train(&t, data);
    // One more round over all tiles: the sample only started the tables.
    let (_, hists) = assign(&t, data, &c);
    let (mut ids, hists) = assign(&t, data, &costs(&hists));

    // Drop tables no tile uses.
    let mut lengths = Vec::new();
    let mut books = Vec::new();
    let mut renumber = [0u8; MAX_BOOKS];
    for (k, h) in hists.iter().enumerate().filter(|(_, h)| h.iter().any(|&f| f > 0)) {
        renumber[k] = books.len() as u8;
        let l = code_lengths(h, MAX_LEN);
        lengths.extend_from_slice(&l);
        books.push(Codebook::from_lengths(&l)?);
    }
    ids.par_iter_mut().for_each(|id| *id = renumber[*id as usize]);

    let per_block = t.bands_per_block(block_size);
    let blocks: Vec<Vec<u32>> = data
        .par_chunks(per_block * t.band_bytes())
        .zip(ids.par_chunks(per_block * t.lanes()))
        .map(|(data, ids)| {
            let mut w = BitWriter::with_capacity(data.len() / 4);
            for (band, ids) in data.chunks(t.band_bytes()).zip(ids.chunks(t.lanes())) {
                for (lane, &id) in ids.iter().enumerate() {
                    let cb = &books[id as usize];
                    t.read(band, lane, |b| w.put(u32::from(cb.codes[b as usize]), u32::from(cb.lengths[b as usize])));
                }
            }
            w.finish()
        })
        .collect();
    let mut offsets = Vec::with_capacity(blocks.len() + 1);
    let mut words = 0u64;
    offsets.push(0);
    for b in &blocks {
        words += b.len() as u64;
        offsets.push(u32::try_from(words).context("tile_book stream exceeds 16 GiB")?);
    }
    Ok(EncodedTileBook { tiling: t, block_size, lengths, ids, offsets, stream: blocks.concat() })
}

/// Code a `rows x row_bytes` matrix with the tile shape that fits a sample best;
/// `None` if the matrix is too small or no shape applies.
pub fn encode(data: &[u8], rows: usize, row_bytes: usize, block_size: u32) -> Result<Option<EncodedTileBook>> {
    if data.len() < MIN_BYTES {
        return Ok(None);
    }
    let best = SHAPES
        .par_iter()
        .map(|&(tile_rows, lane_bits)| Tiling { rows, row_bytes, tile_rows: tile_rows as usize, lane_bits: lane_bits as usize })
        .filter(|t| t.validate().is_ok() && t.tile_rows <= rows && t.lane_bits <= row_bytes * 8)
        .map(|t| (t, train(&t, data).1))
        .min_by(|a, b| a.1.total_cmp(&b.1));
    best.map(|(t, _)| encode_with(data, t, block_size)).transpose()
}

/// Borrowed view for decoding from a memory-mapped file.
#[derive(Clone, Copy, Debug)]
pub struct TileBookView<'a> {
    pub tiling: Tiling,
    pub block_size: u32,
    pub lengths: &'a [u8],
    pub ids: &'a [u8],
    pub offsets: &'a [u32],
    pub stream: &'a [u32],
}

impl EncodedTileBook {
    pub fn view(&self) -> TileBookView<'_> {
        TileBookView { tiling: self.tiling, block_size: self.block_size, lengths: &self.lengths, ids: &self.ids, offsets: &self.offsets, stream: &self.stream }
    }
}

pub fn decode(v: &TileBookView<'_>, out: &mut [u8]) -> Result<()> {
    let t = v.tiling;
    t.validate()?;
    ensure!(v.block_size > 0, "block_size is 0");
    ensure!(out.len() == t.rows * t.row_bytes, "tile_book: output size mismatch");
    ensure!(v.ids.len() == t.tiles(), "tile_book: tile table size mismatch");
    ensure!(v.offsets.len() == t.blocks(v.block_size) + 1, "tile_book: offset table size mismatch");
    let (lengths, rest) = v.lengths.as_chunks::<256>();
    ensure!(rest.is_empty() && (1..=MAX_BOOKS).contains(&lengths.len()), "tile_book: bad code tables");
    let books: Vec<Codebook> = lengths.iter().map(Codebook::from_lengths).collect::<Result<_>>()?;
    ensure!(v.ids.iter().all(|&i| (i as usize) < books.len()), "tile_book: table id out of range");

    let per_block = t.bands_per_block(v.block_size);
    out.par_chunks_mut(per_block * t.band_bytes()).zip(v.ids.par_chunks(per_block * t.lanes())).enumerate().try_for_each(|(b, (out, ids))| {
        let words = v.stream.get(v.offsets[b] as usize..v.offsets[b + 1] as usize).context("tile_book: corrupt offset table")?;
        let mut r = BitReader::new(words);
        // Tiles with 4-bit lanes are written nibble by nibble.
        if t.lane_bits == 4 {
            out.fill(0);
        }
        for (band, ids) in out.chunks_mut(t.band_bytes()).zip(ids.chunks(t.lanes())) {
            for (lane, &id) in ids.iter().enumerate() {
                let lut = &books[id as usize].lut;
                t.write(band, lane, || {
                    let e = lut[r.peek(MAX_LEN) as usize];
                    let len = u32::from(e >> 8);
                    ensure!(len > 0, "tile_book: invalid Huffman code");
                    r.consume(len);
                    Ok(e as u8)
                })?;
            }
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        /// Bell-shaped integer around `mid` with spread `s`, clamped to `0..=max`.
        fn code(&mut self, mid: i64, s: i64, max: i64) -> u8 {
            let r = (0..4).map(|_| (self.next() % (2 * s as u64 + 1)) as i64 - s).sum::<i64>() / 2;
            (mid + r).clamp(0, max) as u8
        }
    }

    fn roundtrip(data: &[u8], t: Tiling, bs: u32) {
        let e = encode_with(data, t, bs).unwrap();
        let mut back = vec![0xAAu8; data.len()];
        decode(&e.view(), &mut back).unwrap();
        assert!(back == data, "{t:?} block {bs}");
    }

    #[test]
    fn every_shape_and_ragged_size_roundtrips() {
        let mut r = Rng(7);
        for &(tile_rows, lane_bits) in &SHAPES {
            for (rows, row_bytes) in [(2, 1), (130, 7), (256, 64), (34, 300)] {
                let data: Vec<u8> = (0..rows * row_bytes).map(|_| r.code(7, 3, 15) | r.code(7, 3, 15) << 4).collect();
                let t = Tiling { rows, row_bytes, tile_rows: tile_rows as usize, lane_bits: lane_bits as usize };
                for bs in [1, 4096, 1 << 20] {
                    roundtrip(&data, t, bs);
                }
            }
        }
        // Odd rows, with byte lanes.
        roundtrip(&[1, 2, 3, 4, 5, 6, 7, 8, 9], Tiling { rows: 3, row_bytes: 3, tile_rows: 2, lane_bits: 16 }, 4096);
        roundtrip(&[5; 64], Tiling { rows: 8, row_bytes: 8, tile_rows: 4, lane_bits: 32 }, 4096);
    }

    /// AWQ-like nibbles: every 128 x 1 group has its own centre and spread.
    #[test]
    fn finds_the_groups_and_beats_one_table() {
        let (rows, cols) = (512usize, 512usize);
        let mut r = Rng(99);
        let groups: Vec<(i64, i64)> = (0..rows / 128 * cols).map(|_| (4 + (r.next() % 8) as i64, 1 + (r.next() % 3) as i64)).collect();
        let mut data = vec![0u8; rows * cols / 2];
        for i in 0..rows {
            for j in 0..cols {
                let (mid, s) = groups[i / 128 * cols + j];
                data[i * cols / 2 + j / 2] |= r.code(mid, s, 15) << (4 * (j % 2));
            }
        }
        let e = encode(&data, rows, cols / 2, 4096).unwrap().unwrap();
        assert_eq!((e.tiling.tile_rows, e.tiling.lane_bits), (128, 4));
        let one = crate::varbit::encode_bytes(&data, 8, 4096).unwrap().encoded_bytes();
        assert!(e.encoded_bytes() * 10 < one * 9, "{} vs {one}", e.encoded_bytes());
        let mut back = vec![0u8; data.len()];
        decode(&e.view(), &mut back).unwrap();
        assert!(back == data);
    }

    #[test]
    fn damaged_input_is_an_error() {
        let data: Vec<u8> = (0..4096u32).map(|i| (i * i % 11) as u8).collect();
        let t = Tiling { rows: 64, row_bytes: 64, tile_rows: 16, lane_bits: 32 };
        let e = encode_with(&data, t, 1024).unwrap();
        let mut out = vec![0u8; data.len()];
        let mut bad = e.clone();
        bad.ids[3] = MAX_BOOKS as u8;
        assert!(decode(&bad.view(), &mut out).is_err());
        let mut bad = e.clone();
        bad.offsets[1] = u32::MAX;
        assert!(decode(&bad.view(), &mut out).is_err());
        let mut bad = e.clone();
        bad.lengths.truncate(100);
        assert!(decode(&bad.view(), &mut out).is_err());
        let mut bad = e;
        bad.tiling.lane_bits = 0;
        assert!(decode(&bad.view(), &mut out).is_err());
    }
}
