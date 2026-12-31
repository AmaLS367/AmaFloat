// Huffman bit streams (R per lane), shared by amafloat.comp and ops.comp.
// The includer defines STREAM_AT(i) (word i of the stream buffer) and has the
// shared u32 LUT `lut` (or a LUT(i) macro), LB, GS, R and NEXT. init_streams_at(base): base = word
// offset of this lane's column of stream 0 (slice offset + lane).
#ifndef LUT
#define LUT(i) lut[i]
#endif
#ifdef U64
// A stream: 64-bit left-aligned buffer with cnt valid bits.
uint64_t buf[R];
#else
uint hi[R], lw_[R];
#endif
uint nw0[R];
#if NEXT > 1
uint nw1[R];
#endif
int cnt[R], wi[R];
uint sbase;

void init_streams_at(uint base) {
    sbase = base;
    [[unroll]] for (int r = 0; r < R; r++) {
        uint p = sbase + uint(r) * 32u;
#ifdef U64
        buf[r] = packUint2x32(uvec2(STREAM_AT(p + 32u * R), STREAM_AT(p)));
#else
        hi[r] = STREAM_AT(p);
        lw_[r] = STREAM_AT(p + 32u * R);
#endif
        nw0[r] = STREAM_AT(p + 64u * R);
#if NEXT > 1
        nw1[r] = STREAM_AT(p + 96u * R);
#endif
        cnt[r] = 64;
        wi[r] = NEXT + 2;
    }
}

void refill() {
    [[unroll]] for (int r = 0; r < R; r++) {
        if (cnt[r] < GS * LB) {
#ifdef U64
            buf[r] |= uint64_t(nw0[r]) << uint(32 - cnt[r]);
#else
            hi[r] |= nw0[r] >> uint(cnt[r]);
            lw_[r] |= cnt[r] == 0 ? 0u : nw0[r] << uint(32 - cnt[r]);
#endif
            cnt[r] += 32;
            uint nx = STREAM_AT(sbase + uint(wi[r]) * (32u * R) + uint(r) * 32u);
#if NEXT > 1
            nw0[r] = nw1[r];
            nw1[r] = nx;
#else
            nw0[r] = nx;
#endif
            wi[r]++;
        }
    }
}

// Next LUT entry of stream r (len in bits 0..7).
uint next_code(int r) {
#ifdef U64
    uint en = LUT(uint(buf[r] >> (64 - LB)));
    buf[r] <<= (en & 31u);
#else
    uint en = LUT(hi[r] >> (32 - LB));
    uint s = en & 31u;
    hi[r] = (hi[r] << s) | (lw_[r] >> (32u - s));
    lw_[r] <<= s;
#endif
    return en;
}
