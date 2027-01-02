// Qwen4 MoE ops of the megakernel (-DQ4 builds), included by mega.cu.
//
// The residual is `ns` bf16 streams of H (hyper-connections). Every block's input is mixed
// from the normed streams (IN_HCMIX staging) and its output is injected back into every
// stream with a per-stream weight (OP_HCNORM, which also norms the streams for the next
// mix). MoE: OP_MOE_UP routes (softmax, top-k) and runs the selected experts' gate/up
// GEMVs, OP_MOE_DOWN their down GEMVs plus the shared expert's; OP_HCNORM sums them.
// Attention layers are QSA: OP_QSA writes K/V and scores compressed key groups with the
// indexer, OP_QSA_SEL picks the top groups, OP_QSA_ATTN attends over them (+ the tail).
// Rounding follows transformers' modeling_qwen4_moe.py (eager attention).

// Zero-centred RMSNorm (weights 1 + w, f32) of a head of n <= NT values (thread t < n holds
// x, others 0) then rotate-half RoPE on the first rd dims at pos; bf16 rounding as
// transformers. Returns the value of thread t (0 for t >= n).
__device__ float q4_norm_rope(float x, const float* w1, float eps, int n, int rd, const float* inv_freq, int pos, float* buf,
                              float* red) {
    const int t = threadIdx.x;
    const float inv = rsqrtf(block_sum(x * x, red) / (float)n + eps);
    float v = t < n ? bfr(x * inv * w1[t]) : 0.0f;
    buf[t] = v;
    __syncthreads();
    if (t < rd) {
        const int half = rd / 2, f = t % half;
        const float ang = (float)pos * inv_freq[f];
        const float c = bfr(cosf(ang)), s = bfr(sinf(ang));
        const float other = t < half ? -buf[t + half] : buf[t - half];
        v = bfr(bfr(v * c) + bfr(other * s));
    }
    __syncthreads();
    return v;
}

// ---------------------------------------------------------------------------
// Inject a block output into the streams and norm them (one block per stream).
// i0 = H, i1 = ns; p1 = streams hs [ns][H] (in/out), p2 = norm weight 1 + w [ns * H];
// y = normed streams out; f0 = eps; f1 = 1 / ns.
// i2 = mode: 0 = seed every stream with the embedding row of token *p0 (x = table / HMat;
// i3 = 1: x is that row itself, bf16 [H]);
// 3 = hs as they are;
// 1 = hs += bf16(x * inj); 2 = the MoE output: x = [k + 1][H] expert outputs (the last the
// shared expert's), p3 = route (int sel[16], f32 weight[16], ascending experts), i3 = k,
// p4 = shared-expert gate logit (bf16), p6 = where the streams go instead of hs (0: hs). inj = bf16(2 sigmoid(bf16(r * f1))), r = p5[s].
// ---------------------------------------------------------------------------
__device__ void hcnorm_op(const Op& op, float* sm, float* red) {
    const int H = op.i0, ns = op.i1, mode = op.i2, t = threadIdx.x;
    bf16* hs = (bf16*)op.p[1];
    bf16* to = op.p[6] ? (bf16*)op.p[6] : hs;
    const float* w1 = (const float*)op.p[2];
    for (int s = blockIdx.x; s < ns; s += gridDim.x) {
        float inj = 0.0f;
        if (mode == 1 || mode == 2) inj = bfr(2.0f * bfr(sigm(bfr(ldf((const bf16*)op.p[5] + s) * op.f1))));
        float* hb = sm;  // H
        const bf16* erow = nullptr;
        if (mode == 0) {
            if (op.i3) {
                erow = (const bf16*)op.x;
            } else {
                const unsigned tok = __ldcg((const unsigned*)op.p[0]);
#ifdef HZ
                bf16* ebuf = (bf16*)(sm + H);
                hz_row((const HMat*)op.x, H, tok, ebuf);
                __syncthreads();
                erow = ebuf;
#else
                erow = (const bf16*)op.x + (size_t)tok * H;
#endif
            }
        }
        float ss = 0.0f;
        for (int i = t; i < H; i += NT) {
            float h;
            if (mode == 0) {
                h = bf2f(erow[i]);
            } else if (mode == 3) {
                h = ldf(hs + (size_t)s * H + i);
            } else {
                float y;
                if (mode == 1) {
                    y = ldf((const bf16*)op.x + i);
                } else {
                    const bf16* yb = (const bf16*)op.x;
                    const float* rw = (const float*)op.p[3] + 16;
                    float acc = 0.0f;
                    for (int j = 0; j < op.i3; j++) acc = bfr(acc + bfr(ldf(yb + (size_t)j * H + i) * __ldcg(rw + j)));
                    const float sg = bfr(sigm(ldf((const bf16*)op.p[4])));
                    y = bfr(acc + bfr(sg * ldf(yb + (size_t)op.i3 * H + i)));
                }
                h = bfr(ldf(hs + (size_t)s * H + i) + bfr(y * inj));
            }
            hb[i] = h;
            ss += h * h;
            to[(size_t)s * H + i] = f2bf(h);
        }
        const float inv = rsqrtf(block_sum(ss, red) / (float)H + op.f0);
        for (int i = t; i < H; i += NT) ((bf16*)op.y)[(size_t)s * H + i] = f2bf(hb[i] * inv * w1[s * H + i]);
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// PLE (one block per stream): x = [key (ns x H) | value (H)] projections of the token's
// n-gram embedding; p0 = query-normed streams; p1 = hs (in/out); p2 / p3 = norm_key /
// norm_conv weights 1 + w; p4 = conv weight f32 [ns H][4]; p5 = conv ring f32 [ns H][16]
// (the normed gated values of the last 16 tokens, slot = pos % 16: more than the 10 the taps
// span, so a speculative verify's rejected tokens never overwrite one still read); p6 = pos; s0 = the next
// hyper-connection's norm weight, y = its normed streams; i0 = H, i1 = ns; f0 = eps.
// gate_s = signed sqrt(bf16(sum(norm(key_s) * q_s)) / sqrt(H)); g = sigmoid(gate_s) * value;
// hs_s += g + silu(conv(norm(g), dilation 3)); then y = norm(hs).
// ---------------------------------------------------------------------------
__device__ void ple4_op(const Op& op, float* sm, float* red) {
    const int H = op.i0, ns = op.i1, t = threadIdx.x;
    const bf16* kv = (const bf16*)op.x;
    const bf16* xq = (const bf16*)op.p[0];
    bf16* hs = (bf16*)op.p[1];
    const float *nk = (const float*)op.p[2], *nc = (const float*)op.p[3], *cw = (const float*)op.p[4];
    float* ring = (float*)op.p[5];
    const int pos = __ldcg((const int*)op.p[6]);
    float* gv = sm;      // H
    float* hb = sm + H;  // H
    for (int s = blockIdx.x; s < ns; s += gridDim.x) {
        const size_t o = (size_t)s * H;
        float ss = 0.0f;
        for (int i = t; i < H; i += NT) { const float k = ldf(kv + o + i); ss += k * k; }
        float inv = rsqrtf(block_sum(ss, red) / (float)H + op.f0);
        float dot = 0.0f;
        for (int i = t; i < H; i += NT) dot += bfr(bfr(ldf(kv + o + i) * inv * nk[o + i]) * ldf(xq + o + i));
        float g = bfr(bfr(block_sum(dot, red)) / sqrtf((float)H));
        const float r = bfr(sqrtf(bfr(fmaxf(fabsf(g), bfr(1e-6f)))));
        g = g > 0.0f ? r : g < 0.0f ? -r : 0.0f;
        const float sg = bfr(sigm(g));
        ss = 0.0f;
        for (int i = t; i < H; i += NT) {
            const float v = bfr(sg * ldf(kv + (size_t)ns * H + i));
            gv[i] = v;
            ss += v * v;
        }
        inv = rsqrtf(block_sum(ss, red) / (float)H + op.f0);
        ss = 0.0f;
        for (int i = t; i < H; i += NT) {
            const size_t ch = o + i;
            const float n = bfr(gv[i] * inv * nc[ch]);
            float* rg = ring + ch * 16;
            // taps t-9, t-6, t-3, t (slots of positions < 0 are still zero)
            float acc = cw[ch * 4] * __ldcg(rg + ((pos - 9) & 15));
            acc += cw[ch * 4 + 1] * __ldcg(rg + ((pos - 6) & 15));
            acc += cw[ch * 4 + 2] * __ldcg(rg + ((pos - 3) & 15));
            acc += cw[ch * 4 + 3] * n;
            rg[pos & 15] = n;
            const float out = bfr(gv[i] + bfr(silu(bfr(acc))));
            const float h = bfr(ldf(hs + ch) + out);
            hs[ch] = f2bf(h);
            hb[i] = h;
            ss += h * h;
        }
        inv = rsqrtf(block_sum(ss, red) / (float)H + op.f0);
        const float* w1 = (const float*)op.s[0];
        for (int i = t; i < H; i += NT) ((bf16*)op.y)[o + i] = f2bf(hb[i] * inv * w1[o + i]);
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// MoE GEMVs over runtime-selected matrices. A matrix is BF16 rows (base + e * stride) or,
// in the HZ builds, an HMat of an array. Work items = (matrix, row group | slice).
// ---------------------------------------------------------------------------
// Rows g * HR .. + HR of a BF16 matrix: chunk c of a row on lane c % 32, summed in the
// order of gemv_hz (K % 256 == 0).
template <class F>
__device__ __forceinline__ void bf_group(const bf16* W, int K, int g, const float* xs, F store) {
    const int lane = threadIdx.x & 31, kc = K >> 3;
    const uint4* wp = reinterpret_cast<const uint4*>(W + (size_t)g * HR * K);
    float acc[HR];
#pragma unroll
    for (int r = 0; r < HR; r++) acc[r] = 0.0f;
    for (int c = lane; c < kc; c += 32) {
        uint4 w[HR];
#pragma unroll
        for (int r = 0; r < HR; r++) w[r] = ldw<true>(wp + (size_t)r * kc + c);
        float4 xv[2];
        load_x8<false>(xs, c, xv[0], xv[1]);
        const float* xp = reinterpret_cast<const float*>(xv);
#pragma unroll
        for (int r = 0; r < HR; r++) acc[r] += dot8(w[r], xp);
    }
#pragma unroll
    for (int r = 0; r < HR; r++) store(g * HR + r, warp_sum(acc[r]));
}

#ifdef HZ
// Rows of slice s of a Huffman-coded matrix (K % 256 == 0, whole row groups); lut = this
// warp's shared copy of the matrix's LUT.
template <class F>
__device__ __forceinline__ void hz_slice(const HMat* mp, int K, int s, const float* xs, const unsigned short* lut, F store) {
    const int lane = threadIdx.x & 31, nu = K >> 8;
    const unsigned* stream = (const unsigned*)__ldcg((const unsigned long long*)&mp->stream);
    const unsigned* off = (const unsigned*)__ldg((const unsigned long long*)&mp->off);
    const unsigned char* lo = (const unsigned char*)__ldcg((const unsigned long long*)&mp->lo);
    const int G = __ldg(&mp->N) / HR, S = __ldg(&mp->S);
    const int g0 = hz_g0(s, G, S), total = (hz_g0(s + 1, G, S) - g0) * nu;
    const unsigned* sb = stream + __ldg(off + s) + lane;
    HzStream st[HR];
#pragma unroll
    for (int r = 0; r < HR; r++) hz_init<true>(st[r], sb + r * 32);
    int u = 0, pu = 0;
    const unsigned char* pb = lo + (size_t)g0 * HR * K + lane * 8;
    uint2 lb[HR];
#pragma unroll
    for (int r = 0; r < HR; r++) lb[r] = ldw<true>(reinterpret_cast<const uint2*>(pb + (unsigned)r * K));
    if (++pu == nu) { pu = 0; pb += (size_t)HR * K; }
    float acc[HR];
#pragma unroll
    for (int r = 0; r < HR; r++) acc[r] = 0.0f;
    int row = g0 * HR;
    for (int it = 0; it < total; it++) {
        uint2 cl[HR];
#pragma unroll
        for (int r = 0; r < HR; r++) {
            cl[r] = lb[r];
            if (it + 1 < total) lb[r] = ldw<true>(reinterpret_cast<const uint2*>(pb + ((unsigned)r * K + (unsigned)pu * 256u)));
        }
        if (++pu == nu) { pu = 0; pb += (size_t)HR * K; }
        float4 xa, xb;
        load_x8<false>(xs, lane + 32 * u, xa, xb);
        unsigned lw[HR];
        float f[HR];
#pragma unroll
        for (int r = 0; r < HR; r++) lw[r] = cl[r].x;
        hz_half<true, true>(st, sb, lut, lw, xa, f);
#pragma unroll
        for (int r = 0; r < HR; r++) lw[r] = cl[r].y;
        hz_half<false, true>(st, sb, lut, lw, xb, f);
#pragma unroll
        for (int r = 0; r < HR; r++) acc[r] += f[r];
        if (++u == nu) {
            u = 0;
#pragma unroll
            for (int r = 0; r < HR; r++) {
                store(row + r, warp_sum(acc[r]));
                acc[r] = 0.0f;
            }
            row += HR;
        }
    }
}
#endif

__device__ __forceinline__ int multi_gemv_units(const Op& op, int N) {
#ifdef HZ
    return op.i4;
#else
    return N / HR;
#endif
}

// Contiguous partition of `total` items across `count` workers: first item of worker `idx`.
// Since floor((b * WPB * total) / (grid * WPB)) == floor((b * total) / grid), a block's WPB
// warps always cover the exact contiguous range [item_at(b, total, grid), item_at(b + 1, ...)).
__device__ __forceinline__ int item_at(int idx, int total, int count) {
    return (int)(((long long)idx * total) / count);
}

// All rows of nm matrices: matrix j = mat(j) (bf16* or HMat*), its input xs + (j - j_base) *
// xstride, its N rows into y + j * N (bf16). units = row groups (BF16) or slices (HZ, the same
// for every matrix of the op: i4). Contiguous per-warp assignment keeps consecutive slices of
// the same matrix on one warp (reusing its LUT) and limits each block to a small [j0, j1] span.
// lutw: per-warp LUT copies (HZ). ix: only the nm matrices ix[j] (and their rows of y), with
// inputs in the order of ix.
template <class M>
__device__ void multi_gemv(const Op& op, int nm, int N, int K, const float* xs, int xstride, int j_base, M mat, unsigned short* lutw,
                           const int* ix = nullptr) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = gridDim.x * WPB;
    const int gw = blockIdx.x * WPB + w;
    bf16* y = (bf16*)op.y;
    const int U = multi_gemv_units(op, N);
    const int total = nm * U;
    const int start = item_at(gw, total, nw);
    const int end = item_at(gw + 1, total, nw);
#ifdef HZ
    unsigned short* lut = lutw + w * 256;
    const void* cur = nullptr;
#endif
    for (int item = start; item < end; item++) {
        const int q = item / U, j = ix ? ix[q] : q, unit = item % U;
        bf16* yj = y + (size_t)j * N;
        auto store = [&](int row, float a) { if (lane == 0) yj[row] = f2bf(a); };
#ifdef HZ
        const HMat* mp = (const HMat*)mat(j);
        if (mp != cur) {
            __syncwarp();
            const unsigned* src = (const unsigned*)__ldg((const unsigned long long*)&mp->lut);
#pragma unroll
            for (int q = 0; q < 4; q++) ((unsigned*)lut)[lane + 32 * q] = __ldg(src + lane + 32 * q);
            __syncwarp();
            cur = mp;
        }
        hz_slice(mp, K, unit, xs + (size_t)(q - j_base) * xstride, lut, store);
#else
        bf_group((const bf16*)mat(j), K, unit, xs + (size_t)(q - j_base) * xstride, store);
#endif
    }
}

// Softmax over E router logits (bf16), top k (ties: lower index), weights renormalised
// (i3) and rounded to bf16; sel / wt in ascending expert order (RANK: likeliest first). Warp 0 computes, the
// block gets it after __syncthreads.
template <bool RANK = false>
__device__ void q4_route(const bf16* lg, int E, int k, bool norm, int* sel, float* wt, float* pr) {
    if (threadIdx.x < 32) {
        const int lane = threadIdx.x;
        float m = -INFINITY;
        for (int e = lane; e < E; e += 32) { pr[e] = ldf(lg + e); m = fmaxf(m, pr[e]); }
        m = warp_max(m);
        float sum = 0.0f;
        for (int e = lane; e < E; e += 32) { pr[e] = expf(pr[e] - m); sum += pr[e]; }
        sum = warp_sum(sum);
        for (int e = lane; e < E; e += 32) pr[e] /= sum;
        __syncwarp();
        __shared__ float tv[16];
        __shared__ int ti[16];
        for (int q = 0; q < k; q++) {
            float bv = -1.0f;
            int bi = 0x7fffffff;
            for (int e = lane; e < E; e += 32)
                if (pr[e] > bv) { bv = pr[e]; bi = e; }  // lanes scan ascending: first max kept
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) { tv[q] = bv; ti[q] = bi; if (bi < E) pr[bi] = -2.0f; }
            __syncwarp();
        }
        if (lane == 0) {
            float ts = 0.0f;
            for (int q = 0; q < k; q++) ts += tv[q];
            for (int q = 0; q < k; q++) tv[q] = bfr(norm ? tv[q] / ts : tv[q]);
            for (int a = 1; a < k && !RANK; a++)  // insertion sort by expert id
                for (int b = a; b > 0 && ti[b - 1] > ti[b]; b--) {
                    const int i = ti[b]; ti[b] = ti[b - 1]; ti[b - 1] = i;
                    const float v = tv[b]; tv[b] = tv[b - 1]; tv[b - 1] = v;
                }
            for (int q = 0; q < k; q++) { sel[q] = ti[q]; wt[q] = tv[q]; }
        }
    }
    __syncthreads();
}

#if defined(HZ) && !defined(SPEC)
// The experts sel[j], j < k, that the GPU computes (`ask_op`: the host has no address for the
// others), as j in ix; how many. Shared sel, ix, n; the block gets them after __syncthreads.
__device__ __forceinline__ void moe_mine(const HMat* w, const int* sel, int k, int* ix, int* n) {
    if (threadIdx.x == 0) {
        int c = 0;
        for (int j = 0; j < k; j++)
            if (__ldcg((const unsigned long long*)&(w + sel[j])->stream)) ix[c++] = j;
        *n = c;
    }
}
#endif

// MoE up: route from p0 (router logits, i0 = E), i1 = k experts, i3 = renormalise; block 0
// stores the route to p1 (int sel[16], f32 weight[16]) and, if p2, counts each selected
// expert in p2 (u32 [E], read by the host's expert cache). The k experts' gate_up GEMVs
// (N = 2 I rows, K = H) on x (bf16 H) into y [k][2I]. W = bf16* [E] (one matrix per
// expert) or HMat [E].
__device__ void moe_up_op(const Op& op, float* sm, float* red) {
    __shared__ int sel[16];
    __shared__ float wt[16];
    __shared__ float pr[1024];
    const int E = op.i0, k = op.i1, N = op.N, K = op.K, t = threadIdx.x;
    if (op.i2) {
        // OP_ASK published the current route before the grid barrier. The weights
        // stay in p1 for injection. The x staging barrier below also covers sel.
        if (t < k) sel[t] = __ldcg((const int*)op.p[1] + t);
    } else {
        q4_route((const bf16*)op.p[0], E, k, op.i3, sel, wt, pr);
        if (blockIdx.x == 0 && t < k) {
            ((int*)op.p[1])[t] = sel[t];
            ((float*)op.p[1])[16 + t] = wt[t];
        }
    }
    if (blockIdx.x == 0 && t < k && op.p[2]) ((unsigned*)op.p[2])[sel[t]] += 1u;
    float* xs = sm;
    for (int i = t; i < K; i += NT) xs[i] = ldf((const bf16*)op.x + i);
    __syncthreads();
#ifdef HZ
#ifndef SPEC
    if (op.p[3]) {  // the host computes some
        __shared__ int ix[16], n;
        moe_mine((const HMat*)op.W, sel, k, ix, &n);
        __syncthreads();
        multi_gemv(op, n, N, K, xs, 0, 0, [&](int j) { return (const void*)((const HMat*)op.W + sel[j]); }, (unsigned short*)(sm + K), ix);
        return;
    }
#endif
    multi_gemv(op, k, N, K, xs, 0, 0, [&](int j) { return (const void*)((const HMat*)op.W + sel[j]); }, (unsigned short*)(sm + K));
#else
    multi_gemv(op, k, N, K, xs, 0, 0, [&](int j) { return (const void*)__ldcg((const unsigned long long*)op.W + sel[j]); }, nullptr);
#endif
}

#ifndef SPEC
// Experts streamed from the SSD (src/ssd_q4.rs): block 0 routes as moe_up_op will, writes the
// k = i1 experts to the mailbox p1 (mapped host memory, u64 words: [0] bell, [16] int sel[16],
// [24] int next[16]: the i2 likeliest experts, in that order, by p3, the next layer's logits as far as
// they can be told (0: none),
// [32] answer, [48] addresses [16][4]), rings the bell and waits for the host's answer; then
// it points the experts' records (W: gate_up, p2: down) at where the host put them. moe_up_op,
// moe_down_op and hz_slice read those updated pointers, and the experts (their slots may be
// refilled between layers), with __ldcg: no stale read-only cache entry within the launch.
// With x (the layer's input, bf16 [K]; to mailbox word ASK_X) the host may compute experts itself
// (src/cpu_expert.rs): their addresses are 0, moe_up_op (p3) and moe_down_op (p2) skip them, and
// moe_down_op waits for word ASK_DONE and takes their outputs, bf16 [16][H], from behind x.
// With s0 (u64 [2] in VRAM) it leaves there which of the sel the host still waits for (word
// ASK_LATE, a bit each), for peek_op.
#define ASK_DONE 40
#define ASK_X 112
#define ASK_LATE 41
#define ASK_PEEK 42
#define ASK_HAVE 43
__device__ void ask_op(const Op& op, float* sm) {
    if (blockIdx.x != 0) return;
    int* sel = (int*)sm;
    const int k = op.i1, t = threadIdx.x;
    volatile unsigned long long* m = (volatile unsigned long long*)op.p[1];
    if (op.x)  // whole words of 4 values
        for (int i = t; i < op.K / 4; i += NT) m[ASK_X + i] = __ldcg((const unsigned long long*)op.x + i);
    for (int r = 0; r < 2; r++) {
        const bf16* lg = (const bf16*)(r ? op.p[3] : op.p[0]);
        if (!lg) break;
        int* sr = sel + 16 * r;
        const int n = r ? op.i2 : k;
        if (r) q4_route<true>(lg, op.i0, n, false, sr, sm + 32, sm + 48);
        else q4_route(lg, op.i0, k, op.i3, sr, sm + 32, sm + 48);
        // Save the route before the prediction reuses the shared weights.
        if (!r && op.p[4] && t < k) {
            ((int*)op.p[4])[t] = sr[t];
            ((float*)op.p[4])[16 + t] = sm[32 + t];
        }
        if (t < n) ((volatile int*)(m + 16 + 8 * r))[t] = sr[t];
        __syncthreads();
    }
    __threadfence_system();
    __syncthreads();
    if (t == 0) {
        const unsigned long long seq = m[0] + 1ULL, t0 = gtime();
#ifdef BARRIER_FENCE
        m[0] = seq;
        __threadfence_system();
        unsigned long long a;
        do {
            a = m[32];
            if (a == ~0ULL || gtime() - t0 > 60000000000ULL) __trap();  // failed, or the host is gone
        } while (a != seq);
        __threadfence_system();
#else
        asm volatile("st.release.sys.global.u64 [%0], %1;" ::"l"(m), "l"(seq) : "memory");
        unsigned long long a;
        while (true) {
            asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(a) : "l"(m + 32) : "memory");
            if (a == seq) break;
            if (a == ~0ULL || gtime() - t0 > 60000000000ULL) __trap();  // failed, or the host is gone
            __nanosleep(ASK_NAP);
        }
#endif
        if (op.s[0]) {
            ((unsigned long long*)op.s[0])[0] = m[ASK_LATE];
            ((unsigned long long*)op.s[0])[1] = 0ULL;
        }
    }
    __syncthreads();
    if (t < 4 * k) {
#ifdef BARRIER_FENCE
        const unsigned long long at = m[48 + t];
#else
        unsigned long long at;
        asm volatile("ld.relaxed.sys.global.u64 %0, [%1];" : "=l"(at) : "l"(m + 48 + t) : "memory");
#endif
        const int e = sel[t >> 2], q = t & 3;
#ifdef HZ  // stream and lo of gate_up, then of down
        HMat* r = (HMat*)(q < 2 ? (unsigned long long)op.W : (unsigned long long)op.p[2]) + e;
        if (q & 1) r->lo = (const unsigned char*)at;
        else r->stream = (const unsigned*)at;
#else
        if (q < 2) ((unsigned long long*)(q ? (unsigned long long)op.p[2] : (unsigned long long)op.W))[e] = at;
#endif
    }
}
#endif

#if defined(HZ) && !defined(SPEC)
// Thread 0: wait for the host: word `w` of its mailbox equals v, or (bits) has all bits of v.
__device__ void host_wait(volatile unsigned long long* m, int w, unsigned long long v, bool bits) {
    const unsigned long long t0 = gtime();
    while (true) {
        unsigned long long a;
#ifdef BARRIER_FENCE
        a = m[w];
#else
        asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(a) : "l"(m + w) : "memory");
#endif
        if (bits ? (a & v) == v : a == v) break;
        if (m[32] == ~0ULL || gtime() - t0 > 60000000000ULL) __trap();  // failed, or the host is gone
    }
    __threadfence_system();
}

// Take output j (bf16 [N]) of the host from its mailbox.
__device__ __forceinline__ void host_row(const Op& op, volatile unsigned long long* m, int j) {
    const int N = op.N;
    for (int i = threadIdx.x; i < N / 4; i += NT) ((unsigned long long*)op.y)[(size_t)j * (N / 4) + i] = m[ASK_X + (j + 1) * (N / 4) + i];
}

// Block 0: the outputs of the experts that the host computes (`ask_op`), all but the n in ix.
__device__ void moe_from_host(const Op& op, const int* ix, int n) {
    volatile unsigned long long* m = (volatile unsigned long long*)op.p[2];
    if (n == op.i1) return;
    if (threadIdx.x == 0) host_wait(m, ASK_DONE, m[0], false);
    __syncthreads();
    for (int j = 0, c = 0; j < op.i1; j++) {
        if (c < n && ix[c] == j) { c++; continue; }
        host_row(op, m, j);
    }
}

// A better guess of the next layer's experts while the host waits for some of this layer's:
// OP_PEEK, then the next layer up to its router on copies, without those experts' outputs, then
// OP_TELL; then OP_COLLECT brings the outputs and the layer goes on. Nothing computed here
// reaches the logits: DeltaNet states are left alone, caches and rings are written at the
// current position, which the next layer itself overwrites before it reads them.
//
// OP_PEEK: p0 = the record of ask_op's s0, p1 = route, p2 = mailbox, W = experts' gate_up,
// y = expert outputs [k][H], i1 = k, N = H. If the host waits for none, returns i4: the ops to
// leave out. Else block 0 takes the outputs that the host has or is computing, zeroes the others.
__device__ int peek_op(const Op& op, float* sm) {
    unsigned long long* rec = (unsigned long long*)op.p[0];
    const unsigned long long late = __ldcg(rec);
    if (!late) return op.i4;
    if (blockIdx.x != 0) return 0;
    int *sel = (int*)sm, *ix = sel + 16, *n = ix + 16;
    const int k = op.i1, t = threadIdx.x;
    volatile unsigned long long* m = (volatile unsigned long long*)op.p[2];
    if (t < k) sel[t] = __ldcg((const int*)op.p[1] + t);
    __syncthreads();
    moe_mine((const HMat*)op.W, sel, k, ix, n);
    __syncthreads();
    unsigned long long host = (1ULL << k) - 1;
    for (int c = 0; c < *n; c++) host &= ~(1ULL << ix[c]);
    const unsigned long long have = host & ~late;
    if (t == 0) {
        if (have) host_wait(m, ASK_HAVE, have, true);
        rec[1] = have;
    }
    __syncthreads();
    for (int j = 0; j < k; j++) {
        if (have >> j & 1) host_row(op, m, j);
        else if (late >> j & 1)
            for (int i = t; i < op.N / 4; i += NT) ((unsigned long long*)op.y)[(size_t)j * (op.N / 4) + i] = 0ULL;
    }
    return 0;
}

// OP_TELL: the i2 likeliest experts by the logits p0 [i0] to the mailbox p2, where ask_op put its
// guess, and ring (ASK_PEEK).
__device__ void tell_op(const Op& op, float* sm) {
    if (blockIdx.x != 0) return;
    int* sel = (int*)sm;
    const int t = threadIdx.x;
    volatile unsigned long long* m = (volatile unsigned long long*)op.p[2];
    q4_route<true>((const bf16*)op.p[0], op.i0, op.i2, false, sel, sm + 32, sm + 48);
    if (t < op.i2) ((volatile int*)(m + 24))[t] = sel[t];
    __threadfence_system();
    __syncthreads();
    if (t == 0) {
        m[ASK_PEEK] = m[0];
        __threadfence_system();
    }
}

// OP_COLLECT: operands as OP_PEEK; block 0 takes the host's outputs that OP_PEEK has not.
__device__ void collect_op(const Op& op, float* sm) {
    if (blockIdx.x != 0) return;
    int *sel = (int*)sm, *ix = sel + 16, *n = ix + 16;
    const int k = op.i1, t = threadIdx.x;
    if (t < k) sel[t] = __ldcg((const int*)op.p[1] + t);
    __syncthreads();
    moe_mine((const HMat*)op.W, sel, k, ix, n);
    __syncthreads();
    if (t == 0) {
        int c = *n;
        const unsigned long long have = __ldcg((const unsigned long long*)op.p[0] + 1);
        for (int j = 0; j < k; j++)
            if (have >> j & 1) ix[c++] = j;
        // ascending, as moe_from_host walks them
        for (int a = 1; a < c; a++)
            for (int b = a; b > 0 && ix[b] < ix[b - 1]; b--) { const int v = ix[b]; ix[b] = ix[b - 1]; ix[b - 1] = v; }
        *n = c;
    }
    __syncthreads();
    moe_from_host(op, ix, *n);
}
#endif

// MoE down: x = [k][2I] gate/up outputs, p0 = shared expert's gate/up [2I] (bf16), p1 =
// route; inputs act = bf16(bf16(silu(g)) * u); the k experts' down GEMVs (N = H rows, K = I)
// then the shared expert's (s0: bf16 matrix or HMat*) into y [k + 1][H]. W as in moe_up_op.
__device__ void moe_down_op(const Op& op, float* sm, float* red) {
    __shared__ int sel[16];
    const int k = op.i1, N = op.N, K = op.K, t = threadIdx.x;
    if (t < k) sel[t] = __ldcg((const int*)op.p[1] + t);
    int nm = k + 1;
    const int* ix = nullptr;
#if defined(HZ) && !defined(SPEC)
    const bool host = op.p[2] != 0;  // it computes some
    __shared__ int mine[17], n;
    if (host) {
        __syncthreads();
        moe_mine((const HMat*)op.W, sel, k, mine, &n);
        __syncthreads();
        if (t == 0) mine[n] = k;  // the shared expert
        __syncthreads();
        nm = n + 1;
        ix = mine;
    }
#endif
    const int U = multi_gemv_units(op, N), total = nm * U;
    const int b_start = item_at(blockIdx.x, total, gridDim.x);
    const int b_end = item_at(blockIdx.x + 1, total, gridDim.x);
    if (b_start < b_end) {
        const int j0 = b_start / U, j1 = (b_end - 1) / U, mj = j1 - j0 + 1;
        float* xs = sm;
        for (int i = t; i < mj * K; i += NT) {
            const int q = j0 + i / K, c = i % K, j = ix ? ix[q] : q;
            const bf16* gu = j < k ? (const bf16*)op.x + (size_t)j * 2 * K : (const bf16*)op.p[0];
            xs[i] = bfr(bfr(silu(ldf(gu + c))) * ldf(gu + K + c));
        }
        __syncthreads();
#ifdef HZ
        multi_gemv(op, nm, N, K, xs, K, j0, [&](int j) { return j < k ? (const void*)((const HMat*)op.W + sel[j]) : (const void*)op.s[0]; },
                   (unsigned short*)(sm + (size_t)mj * K), ix);
#else
        multi_gemv(op, nm, N, K, xs, K, j0, [&](int j) { return j < k ? (const void*)__ldcg((const unsigned long long*)op.W + sel[j]) : (const void*)op.s[0]; },
                   nullptr);
#endif
    }
#if defined(HZ) && !defined(SPEC)
    if (host && !op.i2 && blockIdx.x == 0) {  // i2: collect_op does it
        __syncthreads();
        moe_from_host(op, mine, n);
    }
#endif
}

// ---------------------------------------------------------------------------
// QSA. proj = [q | gate per head (nh x 2 hd) | k (nkv x hd) | v (nkv x hd) | iq (ni x di) | ik (di)].
// Caches: kc / vc bf16 [nkv][maxt][hd]; icomp bf16 [maxt / R][di] compressed indexer keys;
// itail bf16 [QSA_TS(R)][di] raw indexer keys of the last positions (slot = pos % QSA_TS(R):
// more than the open group, so a speculative verify's rejected tokens never overwrite one
// of its keys); iscore f32 [maxt / R]; isel int
// [B] selected groups (ascending). R = compress ratio, B = budget / R groups; only
// complete groups are candidates; with at most B of them all are taken.
// ---------------------------------------------------------------------------
#define QSA_TS(R) ((R) + 8)
struct QsaArgs {
    int nh, nkv, hd, ni, di, R, B, maxt, rd;
};
__device__ __forceinline__ QsaArgs qsa_args(const Op& op) {
    // i0 = nh, i1 = nkv, i2 = hd, i3 = ni, i4 = di, N = maxt, K = R, sp_pad = B, sp = rd
    return QsaArgs{op.i0, op.i1, op.i2, op.i3, op.i4, op.K, op.sp_pad, op.N, op.sp};
}

// The indexer queries (normed, roped) of the current token into iqs [ni][di].
__device__ void qsa_iq(const Op& op, const QsaArgs& a, int pos, float* iqs, float* buf, float* red) {
    const bf16* iq = (const bf16*)op.x + (size_t)a.nh * 2 * a.hd + 2 * a.nkv * a.hd;
    for (int h = 0; h < a.ni; h++) {
        const float x = threadIdx.x < a.di ? ldf(iq + h * a.di + threadIdx.x) : 0.0f;
        const float v = q4_norm_rope(x, (const float*)op.s[0], op.f0, a.di, a.rd, (const float*)op.p[1], pos, buf, red);
        if (threadIdx.x < a.di) iqs[h * a.di + threadIdx.x] = v;
    }
    __syncthreads();
}

// Score of group g: sum over heads of relu(iq_h . key_g) / sqrt(di); one warp.
__device__ __forceinline__ float qsa_score(const QsaArgs& a, const bf16* key, const float* iqs) {
    const int lane = threadIdx.x & 31;
    float tot = 0.0f;
    for (int h = 0; h < a.ni; h++) {
        float d = 0.0f;
        for (int c = lane; c < a.di; c += 32) d += iqs[h * a.di + c] * ldf(key + c);
        tot += fmaxf(warp_sum(d), 0.0f);
    }
    return tot / sqrtf((float)a.di);
}

// p0 = k_norm 1 + w, p1 = inv_freq (rd / 2), p2 = pos, p3 = kc, p4 = vc, p5 = icomp,
// p6 = itail, s0 / s1 = indexer q / k norm 1 + w, s2 = iscore; f0 = eps.
__device__ void qsa_op(const Op& op, float* sm, float* red) {
    const QsaArgs a = qsa_args(op);
    const int t = threadIdx.x, pos = __ldcg((const int*)op.p[2]);
    const bf16* proj = (const bf16*)op.x;
    const bf16* kp = proj + (size_t)a.nh * 2 * a.hd;
    float* buf = sm;
    float* iqs = sm + NT;
    const int nc = (pos + 1) / a.R;
    const bool done_group = (pos + 1) % a.R == 0;
    const bool score = nc > a.B;
    bf16* icomp = (bf16*)op.p[5];
    float* iscore = (float*)op.s[2];
    for (int b = blockIdx.x; b <= a.nkv; b += gridDim.x) {
        if (b < a.nkv) {
            // k norm + rope, v: into the caches at pos
            const float kx = t < a.hd ? ldf(kp + b * a.hd + t) : 0.0f;
            const float kr = q4_norm_rope(kx, (const float*)op.p[0], op.f0, a.hd, a.rd, (const float*)op.p[1], pos, buf, red);
            if (KVZ_ON) {
                const size_t row = (size_t)b * a.maxt + pos;
                const bf16 vx = t < a.hd ? kp[(size_t)a.nkv * a.hd + b * a.hd + t] : (bf16)0;
                kvz_store(kvz_at(op.p[3], a.nkv, a.maxt, a.hd), row, f2bf(kr));
                kvz_store(kvz_at(op.p[4], a.nkv, a.maxt, a.hd), row, vx);
            } else if (t < a.hd) {
                const size_t o = ((size_t)b * a.maxt + pos) * a.hd + t;
                ((bf16*)op.p[3])[o] = f2bf(kr);
                ((bf16*)op.p[4])[o] = kp[(size_t)a.nkv * a.hd + b * a.hd + t];
            }
            continue;
        }
        // indexer: push the raw key; on a complete group compress it (mean, norm, rope at
        // the group's first position) and score it.
        const bf16* ik = kp + 2 * (size_t)a.nkv * a.hd + (size_t)a.ni * a.di;
        bf16* tail = (bf16*)op.p[6];
        if (t < a.di) tail[(pos % QSA_TS(a.R)) * a.di + t] = ik[t];
        __syncthreads();
        if (!done_group) continue;
        float m = 0.0f;
        if (t < a.di)
            for (int j = 0; j < a.R; j++) m += ldf(tail + ((nc - 1) * a.R + j) % QSA_TS(a.R) * a.di + t);
        m = t < a.di ? bfr(m / (float)a.R) : 0.0f;
        const int g = nc - 1;
        const float kv = q4_norm_rope(m, (const float*)op.s[1], op.f0, a.di, a.rd, (const float*)op.p[1], g * a.R, buf, red);
        if (t < a.di) icomp[(size_t)g * a.di + t] = f2bf(kv);
        __syncthreads();
        if (score) {
            qsa_iq(op, a, pos, iqs, buf, red);
            if (t < 32) {
                const float sc = qsa_score(a, icomp + (size_t)g * a.di, iqs);
                if (t == 0) iscore[g] = sc;
            }
        }
    }
    if (!score) return;
    // Scores of the groups complete before this token: every block, one warp per group.
    const int nold = done_group ? nc - 1 : nc;
    __syncthreads();
    qsa_iq(op, a, pos, iqs, buf, red);
    const int w = t >> 5, nw = gridDim.x * WPB;
    for (int g = blockIdx.x * WPB + w; g < nold; g += nw) {
        const float sc = qsa_score(a, icomp + (size_t)g * a.di, iqs);
        if ((t & 31) == 0) iscore[g] = sc;
    }
}

// Top B of the nc group scores (ties: lower index), as an ascending list into p5; block 0.
// Radix select on order-preserving keys, then an ordered compaction.
__device__ __forceinline__ unsigned qsa_key(float f) {
    const unsigned u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : u | 0x80000000u;
}

__device__ void qsa_select(const QsaArgs& a, int nc, const float* sc, int* sel, float* sm) {
    const int t = threadIdx.x;
    unsigned* hist = (unsigned*)sm;  // 256
    __shared__ unsigned s_prefix, s_need;
    unsigned prefix = 0, need = a.B;  // keys > prefix-range already counted: need more from the range
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[t] = 0;
        __syncthreads();
        const unsigned mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
        for (int g = t; g < nc; g += NT) {
            const unsigned k = qsa_key(__ldcg(sc + g));
            if ((k & mask) == (prefix & mask)) atomicAdd(hist + ((k >> shift) & 255), 1u);
        }
        __syncthreads();
        if (t == 0) {
            unsigned cum = 0;
            int d = 255;
            for (; d > 0; d--) {
                if (cum + hist[d] >= need) break;
                cum += hist[d];
            }
            s_prefix = prefix | ((unsigned)d << shift);
            s_need = need - cum;
        }
        __syncthreads();
        prefix = s_prefix;
        need = s_need;
        __syncthreads();
    }
    // prefix = threshold key T; take keys > T and the first `need` keys == T, in index order.
    const unsigned T = prefix;
    unsigned* wsum = (unsigned*)sm + 256;  // per-warp counts
    __shared__ unsigned s_base, s_eq;
    if (t == 0) { s_base = 0; s_eq = 0; }
    __syncthreads();
    const int lane = t & 31, w = t >> 5;
    for (int g0 = 0; g0 < nc; g0 += NT) {
        const int g = g0 + t;
        const unsigned k = g < nc ? qsa_key(__ldcg(sc + g)) : 0u;
        const bool gt = g < nc && k > T, eq = g < nc && k == T;
        // rank of this eq among the eqs of the chunk, in index order
        const unsigned eb = __ballot_sync(0xffffffffu, eq);
        if (lane == 0) wsum[w] = __popc(eb);
        __syncthreads();
        unsigned eq_before = s_eq;
        for (int q = 0; q < w; q++) eq_before += wsum[q];
        eq_before += __popc(eb & ((1u << lane) - 1));
        const bool take = gt || (eq && eq_before < need);
        __syncthreads();
        const unsigned tb = __ballot_sync(0xffffffffu, take);
        if (lane == 0) wsum[8 + w] = __popc(tb);
        if (lane == 0) wsum[16 + w] = __popc(eb);
        __syncthreads();
        unsigned base = s_base;
        for (int q = 0; q < w; q++) base += wsum[8 + q];
        if (take) sel[base + __popc(tb & ((1u << lane) - 1))] = g;
        __syncthreads();
        if (t == 0) {
            for (int q = 0; q < WPB; q++) { s_base += wsum[8 + q]; s_eq += wsum[16 + q]; }
        }
        __syncthreads();
    }
}

__device__ void qsa_sel_op(const Op& op, float* sm, float* red) {
    const QsaArgs a = qsa_args(op);
    const int nc = (__ldcg((const int*)op.p[2]) + 1) / a.R;
    if (blockIdx.x == 0 && nc > a.B) qsa_select(a, nc, (const float*)op.s[2], (int*)op.p[5], sm);
}

// Caches in host memory (p3, p4): the rows the token attends to, as they are, into caches of
// (B + 1) R rows in VRAM (s0, s1), in the order of qsa_attn_op's scores: read over PCIe once for
// all q heads. One warp per row; hd = 256.
__device__ void qsa_get_op(const Op& op) {
    const QsaArgs a = qsa_args(op);
    const int lane = threadIdx.x & 31, pos = __ldcg((const int*)op.p[2]), nc = (pos + 1) / a.R, S = a.B * a.R;
    const bool all = nc <= a.B;
    const int T = all ? pos + 1 : S + (pos + 1 - nc * a.R);
    const int* isel = (const int*)op.p[5];
    for (int i = blockIdx.x * WPB + (threadIdx.x >> 5); i < 2 * a.nkv * T; i += gridDim.x * WPB) {
        const int j = i % T, kh = i / T % a.nkv, c = i / T / a.nkv;
        const int tok = all ? j : j < S ? __ldcg(isel + j / a.R) * a.R + j % a.R : nc * a.R + (j - S);
        const size_t from = (size_t)kh * a.maxt + tok, to = (size_t)kh * (S + a.R) + j;
        if (KVZ_ON) {
            const Kvz x = kvz_at(op.p[3 + c], a.nkv, a.maxt, a.hd), y = kvz_at(op.s[c], a.nkv, S + a.R, a.hd);
            // 256 bytes of signs and mantissas, 128 of exponent codes, the header.
            const bool sm = lane < 16;
            if (lane < 24)
                ((uint4*)(sm ? y.sm + to * a.hd : y.nib + to * (a.hd / 2)))[lane & 15] =
                    __ldcg((const uint4*)(sm ? x.sm + from * a.hd : x.nib + from * (a.hd / 2)) + (lane & 15));
            else if (lane == 24)
                y.meta[to] = __ldcg(x.meta + from);
        } else {
            ((uint4*)((bf16*)op.s[c] + to * a.hd))[lane] = __ldcg((const uint4*)((const bf16*)op.p[3 + c] + from * a.hd) + lane);
        }
    }
}

// Attention of q head h over the selected tokens (one block per head): x = proj, y = out
// [nh][hd]; p0 = q_norm 1 + w, p1 = inv_freq, p2 = pos, p3 = kc, p4 = vc, p5 = isel;
// f0 = eps, f1 = scale; s0 != 0: the caches hold just these tokens (qsa_get_op).
// Scores bf16(bf16(q.k) * scale), f32 softmax rounded to bf16,
// output bf16(bf16(sum p v) * bf16(sigmoid(gate))).
__device__ void qsa_attn_op(const Op& op, float* sm, float* red) {
    const QsaArgs a = qsa_args(op);
    const int t = threadIdx.x, lane = t & 31, w = t >> 5, pos = __ldcg((const int*)op.p[2]);
    const int nc = (pos + 1) / a.R;
    const bool all = nc <= a.B;
    const int T = all ? pos + 1 : a.B * a.R + (pos + 1 - nc * a.R);
    const bf16* proj = (const bf16*)op.x;
    float* qs = sm;
    float* buf = sm + 256;
    float* sc = sm + 512;
    int* tk = (int*)(sc + T);
    const int* isel = (const int*)op.p[5];
    for (int j = t; j < T; j += NT) {
        int tok = j;
        if (!all && !op.s[0]) tok = j < a.B * a.R ? __ldcg(isel + j / a.R) * a.R + j % a.R : nc * a.R + (j - a.B * a.R);
        tk[j] = tok;
    }
    for (int h = blockIdx.x; h < a.nh; h += gridDim.x) {
        const int kh = h / (a.nh / a.nkv);
        const float qx = ldf(proj + (size_t)h * 2 * a.hd + t);
        const float gate = ldf(proj + (size_t)h * 2 * a.hd + a.hd + t);
        qs[t] = q4_norm_rope(qx, (const float*)op.p[0], op.f0, a.hd, a.rd, (const float*)op.p[1], pos, buf, red);
        __syncthreads();
        const bf16* K = (const bf16*)op.p[3] + (size_t)kh * a.maxt * a.hd;
        const bf16* V = (const bf16*)op.p[4] + (size_t)kh * a.maxt * a.hd;
        float qf[8];
#pragma unroll
        for (int e = 0; e < 8; e++) qf[e] = qs[lane * 8 + e];
        float mx = -INFINITY;
        const Kvz kz = kvz_at(op.p[3], a.nkv, a.maxt, a.hd), vz = kvz_at(op.p[4], a.nkv, a.maxt, a.hd);
        for (int j = w; j < T; j += WPB) {
            const uint4 kk = KVZ_ON ? kvz_load8(kz, (size_t)kh * a.maxt + tk[j], lane * 8)
                                    : __ldcg(reinterpret_cast<const uint4*>(K + (size_t)tk[j] * a.hd) + lane);
            const float s = bfr(bfr(warp_sum(dot8(kk, qf))) * op.f1);
            if (lane == 0) sc[j] = s;
            mx = fmaxf(mx, s);
        }
        mx = block_max(mx, red);
        float sum = 0.0f;
        for (int j = t; j < T; j += NT) sum += expf(sc[j] - mx);
        sum = block_sum(sum, red);
        for (int j = t; j < T; j += NT) sc[j] = bfr(expf(sc[j] - mx) / sum);
        __syncthreads();
        float o = 0.0f;
        if (KVZ_ON) {
            for (int j = 0; j < T; j++) o += sc[j] * __uint_as_float(kvz_load1(vz, (size_t)kh * a.maxt + tk[j], t) << 16);
        } else {
            for (int j = 0; j < T; j++) o += sc[j] * ldf(V + (size_t)tk[j] * a.hd + t);
        }
        ((bf16*)op.y)[(size_t)h * a.hd + t] = f2bf(bfr(bfr(o) * bfr(sigm(gate))));
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// Batched prefill (fast_q4.rs): ops[t] = token t's copy of an op. pf_q4_par runs an op of
// every token at once (OP_HCNORM, grid = streams x tokens). MoE of a prompt chunk:
// pf_q4_route routes every token (as moe_up_op); pf_q4_group makes the slots, the (token,
// rank) pairs grouped by expert with tokens ascending (slot = token * 16 + rank), cnt[e] =
// slots of expert e; then pf_q4_gather (expert inputs X[slot][H]), cuBLAS gate_up GEMMs per
// expert, pf_q4_act (the down inputs, routed slots then the shared expert's T tokens), down
// GEMMs, pf_q4_scatter into the tokens' ybuf.
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(NT) pf_q4_par(const Op* ops) {
    extern __shared__ float sm[];
    __shared__ float red[32];
    hcnorm_op(ops[blockIdx.y], sm, red);
}

// ops = the tokens' MOE_UP ops; block t = token t.
extern "C" __global__ void __launch_bounds__(NT) pf_q4_route(const Op* ops) {
    __shared__ int sel[16];
    __shared__ float wt[16];
    __shared__ float pr[1024];
    const Op& op = ops[blockIdx.x];
    const int t = threadIdx.x;
    q4_route((const bf16*)op.p[0], op.i0, op.i1, op.i3, sel, wt, pr);
    if (t < op.i1) {
        ((int*)op.p[1])[t] = sel[t];
        ((float*)op.p[1])[16 + t] = wt[t];
        if (op.p[2]) atomicAdd((unsigned*)op.p[2] + sel[t], 1u);
    }
}

// One block of 1024 threads; T tokens (ops = their MOE_UP ops, routed).
extern "C" __global__ void __launch_bounds__(1024) pf_q4_group(const Op* ops, int T, unsigned* cnt, int* slot) {
    __shared__ unsigned c[1024];
    const int E = ops[0].i0, k = ops[0].i1, t = threadIdx.x;
    for (int e = t; e < E; e += blockDim.x) c[e] = 0;
    __syncthreads();
    for (int i = t; i < T * k; i += blockDim.x) atomicAdd(c + __ldcg((const int*)ops[i / k].p[1] + i % k), 1u);
    __syncthreads();
    for (int e = t; e < E; e += blockDim.x) cnt[e] = c[e];
    __syncthreads();
    if (t == 0) {
        unsigned s = 0;
        for (int e = 0; e < E; e++) {
            const unsigned v = c[e];
            c[e] = s;
            s += v;
        }
    }
    __syncthreads();
    if (t < 32) {
        // A token's experts are distinct: its lanes bump different counters.
        for (int tt = 0; tt < T; tt++) {
            if (t < k) {
                const int e = __ldcg((const int*)ops[tt].p[1] + t);
                slot[c[e]++] = tt * 16 + t;
            }
            __syncwarp();
        }
    }
}

// X[s] = the MoE input (x, bf16 K) of slot s's token; ops = MOE_UP ops, block = slot.
extern "C" __global__ void pf_q4_gather(const Op* ops, const int* slot, bf16* X) {
    const int s = blockIdx.x;
    const Op& op = ops[slot[s] >> 4];
    const int kc = op.K >> 3;
    const uint4* src = (const uint4*)op.x;
    uint4* dst = (uint4*)(X + (size_t)s * op.K);
    for (int c = threadIdx.x; c < kc; c += blockDim.x) dst[c] = __ldcg(src + c);
}

// Down inputs A[s][I] = bf16(bf16(silu(g)) * u), as moe_down_op stages them: routed slots
// s < Tk from the gate_up GEMM (Y f32 [Tk][2I], outputs rounded to bf16 as the GEMV stores
// them), shared slots Tk + t from token t's p0. ops = MOE_DOWN ops (K = I).
extern "C" __global__ void pf_q4_act(const Op* ops, int Tk, const float* Y, bf16* A) {
    const int s = blockIdx.x, I = ops[0].K;
    bf16* a = A + (size_t)s * I;
    if (s < Tk) {
        const float* y = Y + (size_t)s * 2 * I;
        for (int i = threadIdx.x; i < I; i += blockDim.x) a[i] = f2bf(bfr(bfr(silu(bfr(y[i]))) * bfr(y[I + i])));
    } else {
        const bf16* gu = (const bf16*)ops[s - Tk].p[0];
        for (int i = threadIdx.x; i < I; i += blockDim.x) a[i] = f2bf(bfr(bfr(silu(ldf(gu + i))) * ldf(gu + I + i)));
    }
}

// Down outputs (Y f32 [slots][H]) into row `rank` of their token's ybuf (shared: row k).
extern "C" __global__ void pf_q4_scatter(const Op* ops, const int* slot, int Tk, const float* Y) {
    const int s = blockIdx.x, H = ops[0].N;
    int t, j;
    if (s < Tk) {
        t = slot[s] >> 4;
        j = slot[s] & 15;
    } else {
        t = s - Tk;
        j = ops[0].i1;
    }
    bf16* y = (bf16*)ops[t].y + (size_t)j * H;
    const float* src = Y + (size_t)s * H;
    for (int i = threadIdx.x; i < H; i += blockDim.x) y[i] = f2bf(src[i]);
}

// Prefill QSA, all tokens at once: ops[tt * st] = token tt's OP_QSA (+2: its OP_QSA_ATTN).
// pf_qsa_kv (grid kv heads x tokens): k and v into the caches, as qsa_op. pf_qsa_comp (block =
// group g0 + blockIdx.x completed by these tokens): its compressed indexer key, from the tokens'
// raw keys and the tail (earlier positions). pf_qsa_tail: the tail gets the raw keys of the last
// min(T, R) tokens (all a later group can read). Tokens with more than B complete groups:
// pf_qsa_score (grid blocks x tokens) scores their groups, pf_qsa_sel (block = token) selects.
// pf_qsa_attn: qsa_attn_op, the same bits.
extern "C" __global__ void __launch_bounds__(NT) pf_qsa_kv(const Op* ops, int st) {
    extern __shared__ float sm[];
    __shared__ float red[32];
    const Op& op = ops[(size_t)blockIdx.y * st];
    const QsaArgs a = qsa_args(op);
    const int t = threadIdx.x, b = blockIdx.x, pos = __ldcg((const int*)op.p[2]);
    const bf16* kp = (const bf16*)op.x + (size_t)a.nh * 2 * a.hd;
    const float kx = t < a.hd ? ldf(kp + b * a.hd + t) : 0.0f;
    const float kr = q4_norm_rope(kx, (const float*)op.p[0], op.f0, a.hd, a.rd, (const float*)op.p[1], pos, sm, red);
    if (KVZ_ON) {
        const size_t row = (size_t)b * a.maxt + pos;
        const bf16 vx = t < a.hd ? kp[(size_t)a.nkv * a.hd + b * a.hd + t] : (bf16)0;
        kvz_store(kvz_at(op.p[3], a.nkv, a.maxt, a.hd), row, f2bf(kr));
        kvz_store(kvz_at(op.p[4], a.nkv, a.maxt, a.hd), row, vx);
    } else if (t < a.hd) {
        const size_t o = ((size_t)b * a.maxt + pos) * a.hd + t;
        ((bf16*)op.p[3])[o] = f2bf(kr);
        ((bf16*)op.p[4])[o] = kp[(size_t)a.nkv * a.hd + b * a.hd + t];
    }
}

__device__ __forceinline__ const bf16* qsa_ikey(const Op& op, const QsaArgs& a) {
    return (const bf16*)op.x + (size_t)a.nh * 2 * a.hd + 2 * (size_t)a.nkv * a.hd + (size_t)a.ni * a.di;
}

extern "C" __global__ void __launch_bounds__(NT) pf_qsa_comp(const Op* ops, int st, int g0) {
    extern __shared__ float sm[];
    __shared__ float red[32];
    const Op& op0 = ops[0];
    const QsaArgs a = qsa_args(op0);
    const int t = threadIdx.x, g = g0 + blockIdx.x, pos0 = __ldcg((const int*)op0.p[2]);
    const bf16* tail = (const bf16*)op0.p[6];
    float m = 0.0f;
    if (t < a.di)
        for (int j = 0; j < a.R; j++) {
            const int q = g * a.R + j;
            m += q >= pos0 ? ldf(qsa_ikey(ops[(size_t)(q - pos0) * st], a) + t) : ldf(tail + q % QSA_TS(a.R) * a.di + t);
        }
    m = t < a.di ? bfr(m / (float)a.R) : 0.0f;
    const float kv = q4_norm_rope(m, (const float*)op0.s[1], op0.f0, a.di, a.rd, (const float*)op0.p[1], g * a.R, sm, red);
    if (t < a.di) ((bf16*)op0.p[5])[(size_t)g * a.di + t] = f2bf(kv);
}

extern "C" __global__ void pf_qsa_tail(const Op* ops, int st, int T) {
    const Op& op0 = ops[0];
    const QsaArgs a = qsa_args(op0);
    const int t = threadIdx.x;
    if (t >= a.di) return;
    bf16* tail = (bf16*)op0.p[6];
    for (int tt = max(0, T - a.R); tt < T; tt++) {
        const Op& op = ops[(size_t)tt * st];
        tail[(__ldcg((const int*)op.p[2]) % QSA_TS(a.R)) * a.di + t] = qsa_ikey(op, a)[t];
    }
}

// Token y's group scores into scores + y * stride, one warp per group.
extern "C" __global__ void __launch_bounds__(NT) pf_qsa_score(const Op* ops, int st, float* scores, long long stride) {
    extern __shared__ float sm[];
    __shared__ float red[32];
    const Op& op = ops[(size_t)blockIdx.y * st];
    const QsaArgs a = qsa_args(op);
    const int t = threadIdx.x, pos = __ldcg((const int*)op.p[2]), nc = (pos + 1) / a.R;
    float* iqs = sm + NT;
    qsa_iq(op, a, pos, iqs, sm, red);
    for (int g = blockIdx.x * WPB + (t >> 5); g < nc; g += gridDim.x * WPB) {
        const float sc = qsa_score(a, (const bf16*)op.p[5] + (size_t)g * a.di, iqs);
        if ((t & 31) == 0) scores[blockIdx.y * stride + g] = sc;
    }
}

// Their top B into sel + y * B.
extern "C" __global__ void __launch_bounds__(NT) pf_qsa_sel(const Op* ops, int st, const float* scores, long long stride, int* sel) {
    extern __shared__ float sm[];
    const Op& op = ops[(size_t)blockIdx.x * st];
    const QsaArgs a = qsa_args(op);
    qsa_select(a, (__ldcg((const int*)op.p[2]) + 1) / a.R, scores + blockIdx.x * stride, sel + (size_t)blockIdx.x * a.B, sm);
}

// Sum of d[q] over the warp for 8 queries, in the order of warp_sum: each halving of the lanes
// halves the queries a lane carries. Returns the sum of query qsa_lane_q(lane).
__device__ __forceinline__ int qsa_lane_q(int lane) { return ((lane >> 2) & 1) * 4 + ((lane >> 3) & 1) * 2 + ((lane >> 4) & 1); }
__device__ __forceinline__ float qsa_sum8(const float* d, int lane) {
    float e[4], f[2];
#pragma unroll
    for (int i = 0; i < 4; i++)
        e[i] = (lane & 16 ? d[2 * i + 1] : d[2 * i]) + __shfl_xor_sync(0xffffffffu, lane & 16 ? d[2 * i] : d[2 * i + 1], 16);
#pragma unroll
    for (int i = 0; i < 2; i++) f[i] = (lane & 8 ? e[2 * i + 1] : e[2 * i]) + __shfl_xor_sync(0xffffffffu, lane & 8 ? e[2 * i] : e[2 * i + 1], 8);
    float v = (lane & 4 ? f[1] : f[0]) + __shfl_xor_sync(0xffffffffu, lane & 4 ? f[0] : f[1], 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

// qsa_attn_op of token blockIdx.y for up to 8 q heads that share a kv head: its rows are read
// once for all of them (blockIdx.x = kv head * tiles + tile of 8 heads). sel [tokens][B]: the
// groups of tokens that select. Shared memory: [T][8] bf16 scores, then the B groups
// (fast_q4/prefill.rs `qsa_smem`).
extern "C" __global__ void __launch_bounds__(NT, 2) pf_qsa_attn(const Op* ops, int st, const int* sel) {
    extern __shared__ uint4 smq[];
    __shared__ float red[32];
    const Op& op = ops[(size_t)blockIdx.y * st + 2];
    const QsaArgs a = qsa_args(op);
    const int t = threadIdx.x, lane = t & 31, w = t >> 5, pos = __ldcg((const int*)op.p[2]);
    const int G = a.nh / a.nkv, tiles = (G + 7) / 8, kh = blockIdx.x / tiles, q0 = blockIdx.x % tiles * 8, nq = min(8, G - q0);
    const int nc = (pos + 1) / a.R, S = a.B * a.R;
    const bool all = nc <= a.B;
    const int T = all ? pos + 1 : S + (pos + 1 - nc * a.R);
    const bf16* proj = (const bf16*)op.x + (size_t)(kh * G + q0) * 2 * a.hd;
    float qf[8][8];
    {
        float* qs = (float*)smq;
        for (int q = 0; q < nq; q++) {
            const float v = q4_norm_rope(ldf(proj + (size_t)q * 2 * a.hd + t), (const float*)op.p[0], op.f0, a.hd, a.rd,
                                         (const float*)op.p[1], pos, qs + 8 * NT, red);
            qs[q * NT + t] = v;
        }
        __syncthreads();
#pragma unroll
        for (int q = 0; q < 8; q++)
#pragma unroll
            for (int e = 0; e < 8; e++) qf[q][e] = q < nq ? qs[q * NT + lane * 8 + e] : 0.0f;
        __syncthreads();
    }
    bf16* P = (bf16*)smq;
    int* grp = (int*)(smq + S + a.R);
    if (!all)
        for (int g = t; g < a.B; g += NT) grp[g] = __ldcg(sel + (size_t)blockIdx.y * a.B + g) * a.R;
    __syncthreads();
    const auto row = [&](int j) { return all ? j : j < S ? grp[j / a.R] + j % a.R : nc * a.R + (j - S); };
    const size_t base = (size_t)kh * a.maxt;
    const bf16* K = (const bf16*)op.p[3] + base * a.hd;
    const bf16* V = (const bf16*)op.p[4] + base * a.hd;
    const Kvz kz = kvz_at(op.p[3], a.nkv, a.maxt, a.hd), vz = kvz_at(op.p[4], a.nkv, a.maxt, a.hd);
    const int lq = qsa_lane_q(lane);
    float m1 = -INFINITY;
    for (int j0 = w; j0 < T; j0 += 4 * WPB) {
        uint4 kk[4];
#pragma unroll
        for (int u = 0; u < 4; u++) {
            const int r = row(min(j0 + u * WPB, T - 1));
            kk[u] = KVZ_ON ? kvz_load8(kz, base + r, lane * 8) : __ldcg(reinterpret_cast<const uint4*>(K + (size_t)r * a.hd) + lane);
        }
#pragma unroll
        for (int u = 0; u < 4; u++) {
            const int j = j0 + u * WPB;
            if (j >= T) break;
            float d[8];
#pragma unroll
            for (int q = 0; q < 8; q++) d[q] = dot8(kk[u], qf[q]);
            const float s = bfr(bfr(qsa_sum8(d, lane)) * op.f1);
            if ((lane & 3) == 0) P[j * 8 + lq] = f2bf(s);
            m1 = fmaxf(m1, s);
        }
    }
    __syncthreads();
    for (int q = 0; q < nq; q++) {
        const float mx = block_max(lq == q ? m1 : -INFINITY, red);
        float sum = 0.0f;
        for (int j = t; j < T; j += NT) sum += expf(bf2f(P[j * 8 + q]) - mx);
        sum = block_sum(sum, red);
        for (int j = t; j < T; j += NT) P[j * 8 + q] = f2bf(expf(bf2f(P[j * 8 + q]) - mx) / sum);
    }
    __syncthreads();
    float o[8] = {};
    for (int j0 = 0; j0 < T; j0 += 8) {
        float v[8];
#pragma unroll
        for (int u = 0; u < 8; u++) {
            const int r = row(min(j0 + u, T - 1));
            v[u] = KVZ_ON ? __uint_as_float(kvz_load1(vz, base + r, t) << 16) : ldf(V + (size_t)r * a.hd + t);
        }
#pragma unroll
        for (int u = 0; u < 8; u++) {
            if (j0 + u >= T) break;
            const uint4 p = smq[j0 + u];
            const unsigned pw[4] = {p.x, p.y, p.z, p.w};
#pragma unroll
            for (int q = 0; q < 4; q++) {
                o[2 * q] += __uint_as_float(pw[q] << 16) * v[u];
                o[2 * q + 1] += __uint_as_float(pw[q] & 0xffff0000u) * v[u];
            }
        }
    }
    bf16* y = (bf16*)op.y + (size_t)(kh * G + q0) * a.hd;
#pragma unroll
    for (int q = 0; q < 8; q++)
        if (q < nq) y[(size_t)q * a.hd + t] = f2bf(bfr(bfr(o[q]) * bfr(sigm(ldf(proj + (size_t)q * 2 * a.hd + a.hd + t)))));
}
