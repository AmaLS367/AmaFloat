//! Token sampling: temperature, top-k, top-p, min-p and repetition / presence /
//! frequency penalties.

use std::collections::HashMap;

#[derive(Clone, Debug)]
pub struct SamplingParams {
    /// 0 = greedy.
    pub temperature: f32,
    /// 0 = off.
    pub top_k: usize,
    /// 1 = off.
    pub top_p: f32,
    /// 0 = off.
    pub min_p: f32,
    /// Multiplicative, over the prompt and the output (Hugging Face); 1 = off.
    pub repetition_penalty: f32,
    /// Additive, over the output (OpenAI); 0 = off.
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub seed: u64,
}

impl Default for SamplingParams {
    fn default() -> Self {
        SamplingParams { temperature: 1.0, top_k: 0, top_p: 1.0, min_p: 0.0, repetition_penalty: 1.0, presence_penalty: 0.0, frequency_penalty: 0.0, seed: 0 }
    }
}

/// Chooses a token from the logits (scratch from then on); None: none that is worth going on from.
pub type Choose<'a> = &'a mut dyn FnMut(&mut [f32]) -> Option<u32>;

#[derive(Clone)]
pub struct Sampler {
    p: SamplingParams,
    rng: u64,
    /// Output token counts.
    counts: HashMap<u32, u32>,
    /// Prompt and output tokens (repetition penalty).
    seen: std::collections::HashSet<u32>,
}

impl Sampler {
    pub fn new(p: SamplingParams, prompt: &[u32]) -> Self {
        let seen = if p.repetition_penalty != 1.0 { prompt.iter().copied().collect() } else { Default::default() };
        Sampler { rng: p.seed, p, counts: HashMap::new(), seen }
    }

    /// Plain argmax over unchanged logits: the engine's own greedy token can be used.
    pub fn is_greedy(&self) -> bool {
        self.p.temperature <= 0.0 && self.p.repetition_penalty == 1.0 && self.p.presence_penalty == 0.0 && self.p.frequency_penalty == 0.0
    }

    /// Record a generated token.
    pub fn accept(&mut self, t: u32) {
        *self.counts.entry(t).or_default() += 1;
        if self.p.repetition_penalty != 1.0 {
            self.seen.insert(t);
        }
    }

    pub fn sample(&mut self, logits: &mut [f32]) -> u32 {
        let p = &self.p;
        if p.repetition_penalty != 1.0 {
            for &t in &self.seen {
                if let Some(l) = logits.get_mut(t as usize) {
                    *l = if *l > 0.0 { *l / p.repetition_penalty } else { *l * p.repetition_penalty };
                }
            }
        }
        if p.presence_penalty != 0.0 || p.frequency_penalty != 0.0 {
            for (&t, &n) in &self.counts {
                if let Some(l) = logits.get_mut(t as usize) {
                    *l -= p.presence_penalty + p.frequency_penalty * n as f32;
                }
            }
        }
        let (best, max) = logits.iter().enumerate().fold((0, f32::NEG_INFINITY), |b, (i, &x)| if x > b.1 { (i, x) } else { b });
        if p.temperature <= 0.0 || p.top_k == 1 {
            return best as u32;
        }
        // Candidates within a factor 1e-9 of the best token's probability: the rest carry
        // less than vocab * 1e-9 of the mass, and skipping them avoids sorting the vocab.
        let floor = max - p.temperature * 20.7;
        let mut c: Vec<(u32, f32)> = logits.iter().enumerate().filter(|(_, x)| **x >= floor).map(|(i, &x)| (i as u32, x)).collect();
        if p.top_k > 0 && p.top_k < c.len() {
            // Give ties a total order both at the cutoff and in the seeded draw.
            let rank = |a: &(u32, f32), b: &(u32, f32)| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0));
            c.select_nth_unstable_by(p.top_k, rank);
            c.truncate(p.top_k);
            c.sort_unstable_by(rank);
        } else {
            c.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        }
        let mut sum = 0.0f64;
        let mut probs: Vec<f64> = c.iter().map(|&(_, x)| ((x - max) as f64 / p.temperature as f64).exp()).collect();
        for q in &probs {
            sum += q;
        }
        for q in &mut probs {
            *q /= sum;
        }
        let mut keep = probs.len();
        if p.min_p > 0.0 {
            let lim = probs[0] * p.min_p as f64;
            keep = probs.iter().take_while(|&&q| q >= lim).count().max(1);
        }
        if p.top_p < 1.0 {
            let mut acc = 0.0;
            for (i, q) in probs[..keep].iter().enumerate() {
                acc += q;
                if acc >= p.top_p as f64 {
                    keep = i + 1;
                    break;
                }
            }
        }
        let total: f64 = probs[..keep].iter().sum();
        let mut r = self.uniform() * total;
        for i in 0..keep {
            r -= probs[i];
            if r <= 0.0 {
                return c[i].0;
            }
        }
        c[keep - 1].0
    }

    /// SplitMix64, as a float in [0, 1).
    fn uniform(&mut self) -> f64 {
        self.rng = self.rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.rng;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (z >> 11) as f64 / (1u64 << 53) as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_and_top_k_one() {
        let mut s = Sampler::new(SamplingParams { temperature: 0.0, ..Default::default() }, &[]);
        assert_eq!(s.sample(&mut [0.1, 3.0, 2.0]), 1);
        let mut s = Sampler::new(SamplingParams { top_k: 1, ..Default::default() }, &[]);
        assert_eq!(s.sample(&mut [0.1, 3.0, 2.0]), 1);
    }

    #[test]
    fn top_k_matches_sorted_prefix_with_ties() {
        let mut logits: Vec<_> = (0..1000).map(|i| ((i * 71) % 83) as f32 / 10.0).collect();
        let mut ids: Vec<_> = (0..logits.len()).collect();
        ids.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
        for k in [2, 12, 40, 999] {
            let mut prefix: Vec<_> = ids[..k].iter().map(|&i| logits[i]).collect();
            let p = SamplingParams { seed: 123, top_p: 0.92, min_p: 0.01, ..Default::default() };
            let mut actual = Sampler::new(SamplingParams { top_k: k, ..p.clone() }, &[]);
            let mut reference = Sampler::new(p, &[]);
            for _ in 0..32 {
                assert_eq!(actual.sample(&mut logits) as usize, ids[reference.sample(&mut prefix) as usize]);
            }
        }
    }

    #[test]
    fn distribution() {
        // Two tokens with probabilities 0.75 / 0.25 at T = 1.
        let l = [3f32.ln(), 0.0, -100.0];
        let mut s = Sampler::new(SamplingParams { seed: 7, ..Default::default() }, &[]);
        let n = 20000;
        let hits = (0..n).filter(|_| s.sample(&mut l.clone()) == 0).count();
        let f = hits as f64 / n as f64;
        assert!((f - 0.75).abs() < 0.02, "{f}");
        // top_p 0.7 keeps only the first.
        let mut s = Sampler::new(SamplingParams { top_p: 0.7, seed: 1, ..Default::default() }, &[]);
        assert!((0..1000).all(|_| s.sample(&mut l.clone()) == 0));
    }

    #[test]
    fn penalties() {
        let mut s = Sampler::new(SamplingParams { temperature: 0.0, repetition_penalty: 2.0, ..Default::default() }, &[0]);
        assert!(!s.is_greedy());
        assert_eq!(s.sample(&mut [3.0, 2.0]), 1);
        let mut s = Sampler::new(SamplingParams { temperature: 0.0, presence_penalty: 2.0, ..Default::default() }, &[]);
        s.accept(0);
        assert_eq!(s.sample(&mut [3.0, 2.0]), 1);
    }
}
