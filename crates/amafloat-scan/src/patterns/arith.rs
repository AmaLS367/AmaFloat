//! A sample of matrix rows and the residual coding cost of a prediction for it (AmaBits `arithmeticCodec.ts`).

use super::dtype::Arith;
use super::stats::{RANS_LOSS, entropy};

pub(crate) const ALPHABET: usize = 45;
const STRIPES: usize = 3;

/// Which of `total` candidate rows to keep: `max` rows as stripes at the head, middle and tail.
pub(crate) fn row_picker(total: usize, max: usize) -> impl Fn(usize) -> bool {
    let len = max / STRIPES;
    let step = total.saturating_sub(len) as f64 / (STRIPES - 1) as f64;
    let starts: [usize; STRIPES] = std::array::from_fn(|k| (k as f64 * step + 0.5).floor() as usize);
    move |i| {
        i < total
            && (total <= max
                || match max {
                    0 => false,
                    1 => i == total / 2,
                    2 => i == 0 || i == total - 1,
                    _ => starts.iter().any(|&s| i >= s && i < s + len),
                })
    }
}

/// A run of sample rows that are also consecutive tensor rows.
#[derive(Clone, Copy)]
pub(crate) struct Block {
    pub sample: usize,
    pub full: usize,
    pub rows: usize,
}

pub(crate) struct Matrix<'a> {
    pub tensor: &'a str,
    pub format: Arith,
    pub encoding: &'static str,
    pub full_height: usize,
    pub full_width: usize,
    pub stored_bytes: u64,
    pub width: usize,
    pub blocks: Vec<Block>,
    pub rows: Vec<usize>,
    pub values: Vec<f32>,
    pub bits: Vec<u32>,
    pub row_stored: Vec<f64>,
}

impl Matrix<'_> {
    pub fn sample_rows(&self) -> usize {
        self.rows.len()
    }

    /// Records that the next sample row holds tensor row `full`.
    pub fn add_row(&mut self, full: usize, stored: f64) {
        let sample = self.rows.len();
        match self.blocks.last_mut() {
            Some(b) if b.full + b.rows == full && b.sample + b.rows == sample => b.rows += 1,
            _ => self.blocks.push(Block { sample, full, rows: 1 }),
        }
        self.rows.push(full);
        self.row_stored.push(stored);
    }

    /// The first of the longest blocks.
    pub fn longest(&self) -> Option<Block> {
        self.blocks.iter().copied().reduce(|best, b| if b.rows > best.rows { b } else { best })
    }
}

/// Count the residual of one weight in `hist` and return the raw tail bits it needs.
pub(crate) fn residual(format: Arith, original: u32, predicted: u32, hist: &mut [u32; ALPHABET]) -> u64 {
    observe(i64::from(format.ordered(original)), i64::from(format.ordered(predicted)), hist)
}

pub(crate) fn observe(original: i64, predicted: i64, hist: &mut [u32; ALPHABET]) -> u64 {
    let diff = original - predicted;
    let z = if diff >= 0 { diff as u64 * 2 } else { (-diff) as u64 * 2 - 1 };
    if z < 16 {
        hist[z as usize] += 1;
        return 0;
    }
    let b = u64::from(z.ilog2());
    hist[(12 + b as usize).min(ALPHABET - 1)] += 1;
    b
}

/// `(payload bits, distinct symbols)`.
pub(crate) fn payload(hist: &[u32; ALPHABET], count: usize, extra: u64) -> (f64, usize) {
    if count == 0 {
        return (0.0, 0);
    }
    let unique = hist.iter().filter(|&&n| n > 0).count();
    (count as f64 * (entropy(hist, count as u64) + RANS_LOSS) + extra as f64, unique)
}

/// Payload bits when every weight is predicted to be zero.
pub(crate) fn zero_bits(format: Arith, bits: &[u32]) -> f64 {
    let mut hist = [0; ALPHABET];
    let zero = i64::from(format.zero_ordered());
    let extra = bits.iter().map(|&b| observe(i64::from(format.ordered(b)), zero, &mut hist)).sum();
    payload(&hist, bits.len(), extra).0
}

#[cfg(test)]
mod tests {
    use super::row_picker;

    #[test]
    fn very_wide_tensors_still_supply_rows_with_tiny_budgets() {
        let selected = |budget| (0..1000).filter(|&r| row_picker(1000, budget)(r)).collect::<Vec<_>>();
        assert!(selected(0).is_empty());
        assert_eq!(selected(1), [500]);
        assert_eq!(selected(2), [0, 999]);
    }

    #[test]
    fn row_samples_stay_within_the_tensor_and_budget() {
        for total in 0..40 {
            for budget in 0..40 {
                let pick = row_picker(total, budget);
                let selected: Vec<_> = (0..=total).filter(|&r| pick(r)).collect();
                assert!(selected.len() <= total.min(budget));
                assert!(selected.iter().all(|&r| r < total));
                assert_eq!(selected.is_empty(), total == 0 || budget == 0);
            }
        }
    }
}
