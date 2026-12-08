//! MSB-first bit streams packed into `u32` words.
//!
//! Word granularity keeps the layout friendly to GPU decoders: a block's stream
//! starts on a word boundary and can be fetched with aligned 32-bit loads.

#[derive(Default)]
pub struct BitWriter {
    words: Vec<u32>,
    acc: u64,
    n: u32,
}

impl BitWriter {
    pub fn with_capacity(words: usize) -> Self {
        Self { words: Vec::with_capacity(words), acc: 0, n: 0 }
    }

    /// Append the low `len` bits of `code`, most significant first. `len <= 32`.
    #[inline]
    pub fn put(&mut self, code: u32, len: u32) {
        debug_assert!(len <= 32 && (len == 32 || code >> len == 0));
        self.acc = (self.acc << len) | code as u64;
        self.n += len;
        if self.n >= 32 {
            self.n -= 32;
            self.words.push((self.acc >> self.n) as u32);
            self.acc &= (1u64 << self.n) - 1;
        }
    }

    /// Bits written so far.
    pub fn bits(&self) -> usize {
        self.words.len() * 32 + self.n as usize
    }

    /// Flush, zero-padding the last word.
    pub fn finish(mut self) -> Vec<u32> {
        if self.n > 0 {
            self.words.push((self.acc << (32 - self.n)) as u32);
        }
        self.words
    }
}

pub struct BitReader<'a> {
    words: &'a [u32],
    idx: usize,
    /// Left-aligned bit buffer; holds `cnt` valid bits.
    buf: u64,
    cnt: u32,
}

impl<'a> BitReader<'a> {
    pub fn new(words: &'a [u32]) -> Self {
        let mut r = Self { words, idx: 0, buf: 0, cnt: 0 };
        r.refill();
        r
    }

    /// Reading past the end yields zero bits.
    #[inline]
    fn refill(&mut self) {
        while self.cnt <= 32 {
            let w = self.words.get(self.idx).copied().unwrap_or(0);
            self.idx += 1;
            self.buf |= (w as u64) << (32 - self.cnt);
            self.cnt += 32;
        }
    }

    /// Next `k` bits (1..=32) without consuming them.
    #[inline]
    pub fn peek(&self, k: u32) -> u32 {
        (self.buf >> (64 - k)) as u32
    }

    #[inline]
    pub fn consume(&mut self, k: u32) {
        self.buf <<= k;
        self.cnt -= k;
        if self.cnt <= 32 {
            self.refill();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_mixed_lengths() {
        let items: Vec<(u32, u32)> = (0..10_000u32)
            .map(|i| {
                let len = 1 + (i * 7 + 3) % 32;
                let code = i.wrapping_mul(2_654_435_761) & (u32::MAX >> (32 - len));
                (code, len)
            })
            .collect();
        let mut w = BitWriter::default();
        for &(c, l) in &items {
            w.put(c, l);
        }
        let words = w.finish();
        let mut r = BitReader::new(&words);
        for &(c, l) in &items {
            assert_eq!(r.peek(l), c);
            r.consume(l);
        }
    }
}
