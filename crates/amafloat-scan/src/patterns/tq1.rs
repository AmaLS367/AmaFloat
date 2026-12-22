//! TQ1_0 blocks with a fixed number of zero trits (AmaBits `tq1.ts`).

/// Zeros of a canonical byte of 5 trits (index) or of 4 trits (index + 256); negative if not canonical.
fn zero_table() -> [i16; 512] {
    let mut t = [-512i16; 512];
    for q in 0..243u32 {
        let (mut v, mut count) = (q, 0);
        while v > 0 {
            count += i16::from(v % 3 == 1);
            v /= 3;
        }
        let packed = (q * 256).div_ceil(243) as usize;
        t[packed] = count;
        if q % 3 == 0 {
            t[256 + packed] = count;
        }
    }
    t
}

pub(crate) struct Zeros([i16; 512]);

impl Zeros {
    pub fn new() -> Zeros {
        Zeros(zero_table())
    }

    pub fn of(&self, block: &[u8]) -> i32 {
        let body: i32 = block[..48].iter().map(|&x| i32::from(self.0[usize::from(x)])).sum();
        body + block[48..52].iter().map(|&x| i32::from(self.0[256 + usize::from(x)])).sum::<i32>()
    }
}

pub(crate) struct Layout {
    pub states: f64,
    pub pair_bits: usize,
    pub code_bytes: usize,
}

/// Little-endian limbs; only what the state count needs.
fn mul(a: &[u64], b: &[u64]) -> Vec<u64> {
    let mut out = vec![0u64; a.len() + b.len()];
    for (i, &x) in a.iter().enumerate() {
        let mut carry = 0u128;
        for (j, &y) in b.iter().enumerate() {
            let t = u128::from(x) * u128::from(y) + u128::from(out[i + j]) + carry;
            out[i + j] = t as u64;
            carry = t >> 64;
        }
        out[i + b.len()] = carry as u64;
    }
    while out.len() > 1 && out.last() == Some(&0) {
        out.pop();
    }
    out
}

fn divide(a: &mut [u64], d: u64) {
    let mut rest = 0u128;
    for limb in a.iter_mut().rev() {
        let t = rest << 64 | u128::from(*limb);
        *limb = (t / u128::from(d)) as u64;
        rest = t % u128::from(d);
    }
}

/// Bits needed to index `n` states.
fn width(n: &[u64]) -> usize {
    let mut m = n.to_vec();
    for limb in &mut m {
        let (x, borrow) = limb.overflowing_sub(1);
        *limb = x;
        if !borrow {
            break;
        }
    }
    m.iter().rposition(|&x| x != 0).map_or(0, |i| i * 64 + 64 - m[i].leading_zeros() as usize)
}

pub(crate) fn layout(zeros: usize, blocks: usize) -> Layout {
    let mut states = vec![1u64];
    for i in 1..=zeros {
        states = mul(&states, &[(257 - i) as u64]);
        divide(&mut states, i as u64);
    }
    for _ in 0..256 - zeros {
        states = mul(&states, &[2]);
    }
    let pair_bits = width(&mul(&states, &states));
    let code_bytes = (blocks / 2 * pair_bits + blocks % 2 * width(&states)).div_ceil(8);
    let approx = states.iter().rev().fold(0.0, |acc, &x| acc * 18_446_744_073_709_551_616.0 + x as f64);
    Layout { states: approx, pair_bits, code_bytes }
}
