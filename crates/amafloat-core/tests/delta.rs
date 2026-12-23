use amafloat_core::delta::{TensorDelta, decode_row, layout, predict};
use amafloat_core::hgemv::bf16_to_f32;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    /// A finite BF16 of weight-like magnitude.
    fn weight(&mut self) -> u16 {
        let r = self.next();
        ((r & 0x8000) | (0x3b00 + (r >> 16) % 0x300)) as u16
    }
}

fn weights(n: usize, seed: u64) -> Vec<u16> {
    let mut r = Rng(seed);
    (0..n).map(|_| r.weight()).collect()
}

/// base plus a rank-1 edit computed the way the codec predicts it.
fn edited(base: &[u16], n: usize, k: usize) -> Vec<u16> {
    let u: Vec<f32> = (0..n).map(|i| (i as f32 * 0.37).sin() * 0.02).collect();
    let v: Vec<f32> = (0..k).map(|j| (j as f32 * 0.11).cos() * 0.3).collect();
    (0..n * k).map(|i| predict(base[i], u[i / k], v[i % k])).collect()
}

#[test]
fn restores_every_bit_pattern() {
    let (n, k) = (4, 256);
    let mut base = weights(n * k, 1);
    let mut target = edited(&base, n, k);
    let odd = [0x8000u16, 0x0000, 0x7fc0, 0x7fc1, 0x7f80, 0xff80, 0x0001, 0x8001, 0x7f7f, 0xff7f];
    for (i, &w) in odd.iter().enumerate() {
        target[i * 97 + 3] = w;
        base[i * 89 + 5] = w;
    }
    let d = TensorDelta::encode(&base, &target, n, k).unwrap();
    let mut out = vec![0u16; n * k];
    d.apply(&base, &mut out).unwrap();
    assert_eq!(out, target);
}

#[test]
fn layout_decodes_like_apply() {
    for (n, k) in [(8, 7680), (4, 256), (4, 8192)] {
        let base = weights(n * k, 2);
        let mut target = edited(&base, n, k);
        let mut r = Rng(3);
        for i in 0..n * k / 20 {
            let at = (r.next() as usize) % (n * k);
            // Small steps and, now and then, a value far from the prediction.
            target[at] = if i % 50 == 0 { r.weight() ^ 0x8000 } else { target[at].wrapping_add(1) };
        }
        let d = TensorDelta::encode(&base, &target, n, k).unwrap();
        let l = layout(&d, &base).unwrap();
        for row in 0..n {
            let mut out = vec![0u16; k];
            decode_row(&l, &base, k, row, &mut out);
            assert_eq!(out, target[row * k..(row + 1) * k], "{n}x{k} row {row}");
        }
    }
}

#[test]
fn rank1_edit_leaves_a_sparse_residual() {
    let (n, k) = (512, 512);
    let base = weights(n * k, 4);
    let target = edited(&base, n, k);
    assert!(target.iter().zip(&base).filter(|(a, b)| a != b).count() > n * k / 2);
    assert!(bf16_to_f32(target[0]).is_finite());
    let d = TensorDelta::encode(&base, &target, n, k).unwrap();
    assert!(d.idx.len() + d.exc.len() < n * k / 10, "{} residuals", d.idx.len());
}

#[test]
fn rejects_shapes() {
    let base = weights(4 * 100, 5);
    let d = TensorDelta::encode(&base, &base, 4, 100).unwrap();
    assert!(layout(&d, &base).is_err());
    assert!(TensorDelta::encode(&base, &base[1..], 4, 100).is_err());
}
