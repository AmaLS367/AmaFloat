// Batched prefill attention on tensor cores (mma.sync m16n8k16 bf16, f32 accumulate; sm_80+).
// Built as its own PTX (fattn) for sm_80 or newer; older GPUs keep pf_flash (mega.cu).
//
// Same contract as pf_flash: pf_attn_kq has cached every token's k / v and stored its scaled
// q in qbuf [T][nh][HD]. A block of FA_W warps takes FA_ROWS query rows (token, q head) of kv
// head blockIdx.x (tile blockIdx.y of the T * rep rows, token-major), 16 per warp, and walks
// the keys in tiles of KT staged in shared memory (cp.async): S = Q K^T and O += P V on tensor
// cores, online softmax in f32 on the accumulators (FlashAttention-2). Q and P enter the mma
// as bf16, so results differ from pf_flash by rounding (perplexity within noise).
// KIND: 0 = attn_std_op (optional output gate), 1 = attn_op (Qwen3.5, gated).

#include "op.cuh"
#include "kvz.cuh"

#define FA_W 4
#define FA_NT (32 * FA_W)
#define FA_ROWS (16 * FA_W)

__device__ __forceinline__ unsigned sptr(const void* p) { return (unsigned)__cvta_generic_to_shared(p); }

__device__ __forceinline__ void ldsm4(unsigned (&r)[4], unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}

__device__ __forceinline__ void ldsm4t(unsigned (&r)[4], unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}

__device__ __forceinline__ void mma(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Two f32 -> bf16 pair (round to nearest even), lo in the low half.
__device__ __forceinline__ unsigned pack2(float lo, float hi) {
    unsigned r;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
}

// 16 bytes global -> shared; zero-filled when !ok (src must still be a valid address).
__device__ __forceinline__ void cp16(unsigned dst, const void* src, bool ok) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(ok ? 16 : 0));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;"); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N)); }

// Dynamic shared memory: Q (FA_ROWS rows), K and V (KT rows each), rows of HD + 8 bf16 (the
// 16-byte skew keeps ldmatrix conflict-free). fast.rs fa_smem() mirrors this.
template <int KIND, int HD, int KT>
__device__ void fa(const Op* ops, const float* qbuf, int T, bf16* sm) {
    constexpr int ST = HD + 8, NS = KT / 8, NO = HD / 8;
    constexpr float L2E = 1.4426950408889634f;
    const Op& op0 = ops[0];
    const int nh = op0.i0, nkv = op0.i1, rep = nh / nkv, maxt = op0.N, t = threadIdx.x, lane = t & 31, w = t >> 5;
    const int kh = blockIdx.x, q0 = blockIdx.y * FA_ROWS, nq = min(FA_ROWS, T * rep - q0);
    bf16* qs = sm;
    bf16* ks = qs + FA_ROWS * ST;
    bf16* vs = ks + KT * ST;
    __shared__ int jlo[FA_ROWS], jhi[FA_ROWS];
    for (int i = t; i < FA_ROWS * HD / 4; i += FA_NT) {
        const int r = i / (HD / 4), c = i % (HD / 4);
        float4 q = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (r < nq) {
            const int tt = (q0 + r) / rep, h = kh * rep + (q0 + r) % rep;
            q = __ldcg(reinterpret_cast<const float4*>(qbuf + ((size_t)tt * nh + h) * HD) + c);
        }
        *reinterpret_cast<uint2*>(qs + r * ST + 4 * c) = make_uint2(pack2(q.x, q.y), pack2(q.z, q.w));
    }
    if (t < FA_ROWS) {
        int lo = 0, hi = 0;  // rows past nq: no keys
        if (t < nq) {
            const Op& op = ops[(q0 + t) / rep];
            const int pos = __ldcg((const int*)op.p[3]);
            hi = pos + 1;
            lo = (KIND == 0 && op.K > 0) ? max(0, pos + 1 - op.K) : 0;
        }
        jlo[t] = lo;
        jhi[t] = hi;
    }
    __syncthreads();
    // Rows are token-major: lo and hi never decrease with the row.
    const int jmin = jlo[0], jmax = jhi[nq - 1], rb = ring_base(jmin, maxt);
    const int r0 = w * 16 + (lane >> 2);
    const int lo[2] = {jlo[r0], jlo[r0 + 8]}, hi[2] = {jhi[r0], jhi[r0 + 8]};
    const bool wany = w * 16 < nq;
    const int wlo = jlo[w * 16], whi = jhi[min(w * 16 + 15, nq - 1)];
    const bf16* Kc = (const bf16*)op0.p[4] + (size_t)kh * maxt * HD;
    const bf16* Vc = (const bf16*)op0.p[5] + (size_t)kh * maxt * HD;
    float o[NO][4], m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f};
#pragma unroll
    for (int n = 0; n < NO; n++) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f;
    const unsigned qa = sptr(qs + (w * 16 + (lane & 15)) * ST + (lane >> 4) * 8);
    const unsigned ka = sptr(ks + ((lane & 7) + ((lane >> 4) << 3)) * ST + ((lane >> 3) & 1) * 8);
    const unsigned va = sptr(vs + ((lane & 7) + ((lane >> 3) & 1) * 8) * ST + (lane >> 4) * 8);
    for (int j0 = jmin; j0 < jmax; j0 += KT) {
        __syncthreads();  // the previous tile is consumed
        if (g_kvz) {  // decode both tiles now (the cp.async groups below are empty)
            const Kvz kz = kvz_at(op0.p[4], nkv, maxt, HD), vz = kvz_at(op0.p[5], nkv, maxt, HD);
            for (int i = t; i < KT * HD / 8; i += FA_NT) {
                const int r = i / (HD / 8), c = i % (HD / 8), j = j0 + r;
                uint4 kv = make_uint4(0, 0, 0, 0), vv = kv;
                if (j < jmax) {
                    const int jr = ring_row(j, rb, maxt);
                    kv = kvz_load8(kz, (size_t)kh * maxt + jr, 8 * c);
                    vv = kvz_load8(vz, (size_t)kh * maxt + jr, 8 * c);
                }
                *reinterpret_cast<uint4*>(ks + r * ST + 8 * c) = kv;
                *reinterpret_cast<uint4*>(vs + r * ST + 8 * c) = vv;
            }
            cp_commit();
            cp_commit();
        } else {
            for (int i = t; i < KT * HD / 8; i += FA_NT) {
                const int r = i / (HD / 8), c = i % (HD / 8), j = j0 + r;
                const bool ok = j < jmax;
                cp16(sptr(ks + r * ST + 8 * c), Kc + (size_t)ring_row(ok ? j : j0, rb, maxt) * HD + 8 * c, ok);
            }
            cp_commit();
            for (int i = t; i < KT * HD / 8; i += FA_NT) {
                const int r = i / (HD / 8), c = i % (HD / 8), j = j0 + r;
                const bool ok = j < jmax;
                cp16(sptr(vs + r * ST + 8 * c), Vc + (size_t)ring_row(ok ? j : j0, rb, maxt) * HD + 8 * c, ok);
            }
            cp_commit();
        }
        cp_wait<1>();
        __syncthreads();
        const bool act = wany && j0 < whi && j0 + KT > wlo;
        float s[NS][4];
        if (act) {
#pragma unroll
            for (int n = 0; n < NS; n++) s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.0f;
#pragma unroll
            for (int kk = 0; kk < HD / 16; kk++) {
                unsigned a[4];
                ldsm4(a, qa + kk * 32);
#pragma unroll
                for (int n2 = 0; n2 < NS / 2; n2++) {
                    unsigned b[4];
                    ldsm4(b, ka + (n2 * 16 * ST + kk * 16) * 2);
                    mma(s[2 * n2], a, b[0], b[1]);
                    mma(s[2 * n2 + 1], a, b[2], b[3]);
                }
            }
            // Mask and online softmax; this thread holds rows r0, r0 + 8 (hr), keys
            // j0 + 8n + 2 (lane & 3) + e; a row's 4 threads are lanes 4g .. 4g + 3.
#pragma unroll
            for (int hr = 0; hr < 2; hr++) {
                float mx = m[hr];
#pragma unroll
                for (int n = 0; n < NS; n++)
#pragma unroll
                    for (int e = 0; e < 2; e++) {
                        const int j = j0 + 8 * n + 2 * (lane & 3) + e;
                        float& x = s[n][2 * hr + e];
                        x = (j >= lo[hr] && j < hi[hr]) ? x * L2E : -INFINITY;
                        mx = fmaxf(mx, x);
                    }
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
                // A tile can hold no key of a row (window, causal): then mx may stay -inf.
                const float corr = mx == -INFINITY ? 1.0f : exp2f(m[hr] - mx);
                float sum = 0.0f;
#pragma unroll
                for (int n = 0; n < NS; n++)
#pragma unroll
                    for (int e = 0; e < 2; e++) {
                        float& x = s[n][2 * hr + e];
                        x = x == -INFINITY ? 0.0f : exp2f(x - mx);
                        sum += x;
                    }
                l[hr] = l[hr] * corr + sum;  // this thread's part; summed over the row at the end
                m[hr] = mx;
#pragma unroll
                for (int n = 0; n < NO; n++) {
                    o[n][2 * hr] *= corr;
                    o[n][2 * hr + 1] *= corr;
                }
            }
        }
        cp_wait<0>();
        __syncthreads();
        if (act) {
#pragma unroll
            for (int kk = 0; kk < KT / 16; kk++) {
                const unsigned a[4] = {pack2(s[2 * kk][0], s[2 * kk][1]), pack2(s[2 * kk][2], s[2 * kk][3]),
                                       pack2(s[2 * kk + 1][0], s[2 * kk + 1][1]), pack2(s[2 * kk + 1][2], s[2 * kk + 1][3])};
#pragma unroll
                for (int n2 = 0; n2 < NO / 2; n2++) {
                    unsigned b[4];
                    ldsm4t(b, va + (kk * 16 * ST + n2 * 16) * 2);
                    mma(o[2 * n2], a, b[0], b[1]);
                    mma(o[2 * n2 + 1], a, b[2], b[3]);
                }
            }
        }
    }
#pragma unroll
    for (int hr = 0; hr < 2; hr++) {
        float sum = l[hr];
        sum += __shfl_xor_sync(0xffffffffu, sum, 1);
        sum += __shfl_xor_sync(0xffffffffu, sum, 2);
        const int r = r0 + 8 * hr;
        if (r >= nq) continue;
        const int tt = (q0 + r) / rep, h = kh * rep + (q0 + r) % rep;
        const Op& op = ops[tt];
        const bf16* proj = (const bf16*)op.x;
        bf16* y = (bf16*)op.y + h * HD;
        const float inv = 1.0f / sum;
        const float g = (KIND == 0 && op.i4 == 1) ? bfr(sigm(ldf(proj + (nh + 2 * nkv) * HD + h))) : 1.0f;
#pragma unroll
        for (int n = 0; n < NO; n++) {
            const int d = 8 * n + 2 * (lane & 3);
            float v[2] = {o[n][2 * hr] * inv, o[n][2 * hr + 1] * inv};
#pragma unroll
            for (int e = 0; e < 2; e++) {
                if (KIND == 1) v[e] = bfr(v[e]) * bfr(sigm(ldf(proj + h * 2 * HD + HD + d + e)));
                else if (op.i4 == 2) v[e] = bfr(v[e]) * bfr(sigm(ldf(proj + (nh + 2 * nkv) * HD + h * HD + d + e)));  // per channel
                else if (op.i4) v[e] = bfr(v[e]) * g;
            }
            *reinterpret_cast<unsigned*>(y + d) = (unsigned)f2bf(v[0]) | (unsigned)f2bf(v[1]) << 16;
        }
    }
}

// Grid (nkv, ceil(T * rep / FA_ROWS)), FA_NT threads, fa_smem(HD, KT) bytes of dynamic
// shared memory. One kernel per variant: each gets its own register budget.
#define FA_KERNEL(NAME, KIND, HD, KT)                                                                  \
    extern "C" __global__ void __launch_bounds__(FA_NT) NAME(const Op* ops, const float* qbuf, int T) { \
        extern __shared__ __align__(16) bf16 fsm[];                                                    \
        fa<KIND, HD, KT>(ops, qbuf, T, fsm);                                                           \
    }
FA_KERNEL(fa_std_64, 0, 64, 64)
FA_KERNEL(fa_std_64s, 0, 64, 32)
FA_KERNEL(fa_std_96, 0, 96, 64)
FA_KERNEL(fa_std_96s, 0, 96, 32)
FA_KERNEL(fa_std_128, 0, 128, 64)
FA_KERNEL(fa_std_128s, 0, 128, 32)
FA_KERNEL(fa_std_256, 0, 256, 32)
FA_KERNEL(fa_gated_256, 1, 256, 32)

// pf_attn_kq for OP_ATTN_STD with BF16 caches, without shared memory or barriers: a warp holds
// whole heads, each lane the dims lane + 32 i, so RoPE's pairs (rd / 2 apart, a multiple of 32)
// stay in one thread and cos / sin serve all of the warp's heads. Same additions in the same
// order as norm_rope (mega.cu): bit-identical.
#define KQ_HEADS 4
template <int HD>
__device__ __forceinline__ void kq_norm_rope(const bf16* src, const float* wt, const Op& op, int rd, const float* c, const float* s, float* r) {
    constexpr int M = HD / 32;
    const int lane = threadIdx.x & 31, half = rd / 64;
    float n[M];
#pragma unroll
    for (int i = 0; i < M; i++) n[i] = ldf(src + lane + 32 * i);
    if (wt) {
        // block_sum: the warps' sums, then the sum over them.
        float v[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int i = 0; i < M; i++) v[i] = warp_sum(n[i] * n[i]);
        const float sum = warp_sum(lane < M ? v[lane] : 0.0f);
        const float inv = rsqrtf(sum / (float)op.i2 + op.f0);
#pragma unroll
        for (int i = 0; i < M; i++) {
            const float w = wt[lane + 32 * i];
            n[i] = (op.i3 & 1) ? bfr(n[i] * inv * w) : bfr(bfr(n[i] * inv) * w);
        }
    }
#pragma unroll
    for (int i = 0; i < M; i++) {
        if (i >= 2 * half) { r[i] = n[i]; continue; }
        const float other = i < half ? -n[i + half] : n[i - half];
        r[i] = bfr(bfr(n[i] * c[i % half]) + bfr(other * s[i % half]));
    }
}

template <int HD>
__device__ __forceinline__ void kq(const Op* ops, float* qbuf, int T) {
    constexpr int M = HD / 32;
    const int lane = threadIdx.x & 31, nh = ops[0].i0, nkv = ops[0].i1, maxt = ops[0].N, H = nh + nkv;
    const int per = (H + KQ_HEADS - 1) / KQ_HEADS, id = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);
    const int tt = id / per, h0 = id % per * KQ_HEADS;
    if (tt >= T) return;
    const Op& op = ops[tt];
    const bf16* proj = (const bf16*)op.x;
    const int pos = __ldcg((const int*)op.p[3]), mode = op.i3, rd = (mode >> 16) ? (mode >> 16) : HD;
    const float* freq = (const float*)op.p[2];
    const float ms = (mode >> 16) ? freq[HD / 2] : 1.0f;
    float c[M / 2], s[M / 2], r[M];
#pragma unroll
    for (int i = 0; i < M / 2; i++) {
        if (i >= rd / 64) { c[i] = 1.0f; s[i] = 0.0f; continue; }
        const float ang = (float)pos * freq[lane + 32 * i];
        c[i] = bfr(cosf(ang) * ms);
        s[i] = bfr(sinf(ang) * ms);
    }
    for (int h = h0; h < min(h0 + KQ_HEADS, H); h++) {
        const bool q = h < nh;
        kq_norm_rope<HD>(proj + h * HD, (const float*)op.p[q ? 0 : 1], op, rd, c, s, r);
        if (q) {
            float* out = qbuf + ((size_t)tt * nh + h) * HD + lane;
#pragma unroll
            for (int i = 0; i < M; i++) out[32 * i] = r[i] * op.f1;
        } else {
            const size_t o = ((size_t)(h - nh) * maxt + pos % maxt) * HD + lane;
            const bf16* v = proj + (h + nkv) * HD + lane;
            bf16 *kc = (bf16*)op.p[4] + o, *vc = (bf16*)op.p[5] + o;
#pragma unroll
            for (int i = 0; i < M; i++) {
                kc[32 * i] = f2bf(r[i]);
                vc[32 * i] = __ldcg(v + 32 * i);
            }
        }
    }
}
// Grid ceil(T * ceil((nh + nkv) / KQ_HEADS) / 8), 256 threads.
#define KQ_KERNEL(HD) \
    extern "C" __global__ void __launch_bounds__(256) kq_std_##HD(const Op* ops, float* qbuf, int T) { kq<HD>(ops, qbuf, T); }
KQ_KERNEL(64)
KQ_KERNEL(128)
KQ_KERNEL(256)
