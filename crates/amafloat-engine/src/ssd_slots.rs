//! Reusable batch selection for the SSD host and device caches.

pub(super) const NONE: u32 = u32::MAX;

pub(super) struct Slots {
    /// Empty, unparked slots. The last `available` passed the current busy check.
    pub free: Vec<usize>,
    available: usize,
    /// Worst first, so pop() gives the same lowest score and slot as a linear search.
    victims: Vec<(f64, usize)>,
}

impl Slots {
    pub fn new(n: usize) -> Self {
        Self { free: (0..n).rev().collect(), available: 0, victims: Vec::new() }
    }

    /// Prepare up to n distinct slots. Unconsumed slots stay in the cache or on the free list.
    pub fn plan(&mut self, n: usize, who: &[u32], score: &[f64], busy: impl Fn(usize) -> bool) {
        self.victims.clear();
        self.available = 0;
        if n == 0 {
            return;
        }
        for j in (0..self.free.len()).rev() {
            if !busy(self.free[j]) {
                self.available += 1;
                let end = self.free.len() - self.available;
                self.free.swap(j, end);
                if self.available == n {
                    return;
                }
            }
        }
        let need = n - self.available;
        // Slots arrive in ascending order, so a tie cannot improve the cutoff.
        let mut cutoff = f64::INFINITY;
        for (s, &e) in who.iter().enumerate() {
            if e == NONE {
                continue;
            }
            let rank = (score[e as usize], s);
            if rank.0 >= cutoff || busy(s) {
                continue;
            }
            // Usually just a handful of misses. Check busy only for competitive slots.
            let at = self.victims.partition_point(|&v| v > rank);
            self.victims.insert(at, rank);
            if self.victims.len() > need {
                self.victims.remove(0);
            }
            if self.victims.len() == need {
                cutoff = self.victims[0].0;
            }
        }
    }

    pub fn take(&mut self) -> Option<usize> {
        if self.available > 0 {
            self.available -= 1;
            self.free.pop()
        } else {
            self.victims.pop().map(|v| v.1)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn free_first_and_unconsumed_slots_survive_replanning() {
        let mut pool = Slots::new(5);
        pool.plan(2, &[NONE; 5], &[], |s| {
            assert!(s <= 2);
            s == 1
        });
        assert_eq!(pool.take(), Some(0));
        pool.plan(4, &[0, NONE, NONE, NONE, NONE], &[1.0], |s| s == 1);
        let mut chosen: Vec<_> = (0..3).map(|_| pool.take().unwrap()).collect();
        chosen.sort_unstable();
        assert_eq!(chosen, [2, 3, 4]);
        assert_eq!(pool.take(), Some(0));
        assert_eq!(pool.take(), None);
        assert_eq!(pool.free, [1]);
    }

    #[test]
    fn batch_matches_repeated_minimum_with_ties_and_protected_slots() {
        let who: Vec<_> = (0..128).rev().collect();
        let score: Vec<_> = (0..128).map(|i| ((i * 79) % 13) as f64).collect();
        let busy = |s: usize| s.is_multiple_of(7) || s == 10;
        let mut expected: Vec<_> = (0..who.len()).filter(|&s| !busy(s)).collect();
        expected.sort_by_key(|&s| score[who[s] as usize] as usize);
        let mut pool = Slots::new(0);
        for n in [0, 1, 6, 16, 64, 128] {
            pool.plan(n, &who, &score, busy);
            assert_eq!(std::iter::from_fn(|| pool.take()).collect::<Vec<_>>(), expected[..n.min(expected.len())]);
        }
    }
}
