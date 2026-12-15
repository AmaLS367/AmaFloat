# Context-dependent coding study for BF16 weights. Outputs JSONL rows.
import sys, os, glob, json, math, re, numpy as np, numba as nb
from numba import njit

TABLE_BITS = 256 * 8   # one codebook as stored now: 256 u8 code lengths
SAMPLE = 2_000_000     # weights per tensor used for the block/cluster grid
BLOCKS = [32, 64, 128, 256, 512, 1024, 4096]
KS = [1, 2, 4, 8, 16, 32, 64]

@njit
def package_merge(freq, L):
    # optimal length-limited code lengths (freq>0 symbols only)
    n = freq.shape[0]
    idx = np.argsort(freq); syms = idx[freq[idx] > 0]; m = syms.shape[0]
    lens = np.zeros(n, np.int64)
    if m == 0: return lens
    if m == 1: lens[syms[0]] = 1; return lens
    w0 = freq[syms].astype(np.float64)
    # items: weight + membership counts (m)
    cur_w = w0.copy(); cur_c = np.eye(m, dtype=np.int32)
    for _ in range(L - 1):
        k = cur_w.shape[0] // 2
        pw = cur_w[0:2*k:2] + cur_w[1:2*k:2]
        pc = cur_c[0:2*k:2] + cur_c[1:2*k:2]
        # merge with leaves
        nw = np.empty(m + k); ncnt = np.empty((m + k, m), np.int32)
        i = 0; j = 0; t = 0
        while i < m or j < k:
            if j >= k or (i < m and w0[i] <= pw[j]):
                nw[t] = w0[i]; ncnt[t] = 0; ncnt[t, i] = 1; i += 1
            else:
                nw[t] = pw[j]; ncnt[t] = pc[j]; j += 1
            t += 1
        cur_w = nw; cur_c = ncnt
    tot = cur_c[:2*m-2].sum(axis=0)
    for i in range(m): lens[syms[i]] = tot[i]
    return lens

def huff_lens(freq, L):
    if L is None:  # unlimited: package-merge with L=n-1 is overkill; use 24
        L = 24
    return package_merge(np.asarray(freq, np.int64), L)

def H(c):
    c = np.asarray(c, np.float64); s = c.sum()
    if s == 0: return 0.0
    p = c[c > 0] / s; return float(-(p * np.log2(p)).sum())

def Hcond(a, b, nb_, na=256):
    j = np.bincount(b.astype(np.int64) * na + a, minlength=nb_ * na).reshape(nb_, na).astype(np.float64)
    tot = j.sum(); s = j.sum(1, keepdims=True)
    with np.errstate(divide='ignore', invalid='ignore'):
        lp = np.where(j > 0, np.log2(j / s), 0.0)
    return float(-(j * lp).sum() / tot)

def hist_rows(sym, nb_rows, na=256):
    # sym: (n_blocks, B) -> (n_blocks, na) counts
    nbk = sym.shape[0]
    return np.bincount((np.arange(nbk)[:, None] * na + sym).ravel(), minlength=nbk * na).reshape(nbk, na)

def agg(a, Hb, K):
    # sum rows of Hb per cluster id (exact for counts < 2^24 per cell via float64 BLAS)
    O = np.zeros((K, Hb.shape[0])); O[a, np.arange(Hb.shape[0])] = 1.0
    return np.rint(O @ Hb.astype(np.float64)).astype(np.int64)

def lloyd(Hb, K, iters=10, alpha=0.02):
    # Hb (n, 256) block histograms; returns assignment, per-cluster counts
    n = Hb.shape[0]
    if K == 1: return np.zeros(n, np.int64)
    K = min(K, n)
    m = (Hb * np.arange(Hb.shape[1])).sum(1) / np.maximum(Hb.sum(1), 1)
    order = np.argsort(m, kind='stable'); a = np.empty(n, np.int64); a[order] = np.arange(n) * K // n
    Hf = Hb.astype(np.float32)
    for _ in range(iters):
        C = agg(a, Hb, K).astype(np.float64)
        Lk = -np.log2((C + alpha) / (C.sum(1, keepdims=True) + alpha * Hb.shape[1]))
        na_ = np.argmin(Hf @ Lk.T.astype(np.float32), 1)
        if (na_ == a).all(): break
        a = na_
    return a

def coded_bits(Hb, a, K, L, escape=False, train=None):
    # actual Huffman: codebooks built from (train or Hb) assignment, then reassign blocks by actual cost
    src_H, src_a = (Hb, a) if train is None else train
    C = agg(src_a, src_H, K)
    if escape: C = C + 1
    lens = np.stack([huff_lens(C[k], L) for k in range(K)]).astype(np.float64)
    big = 64.0
    lens = np.where(lens == 0, big, lens)  # uncodeable -> forbid
    cost = Hb.astype(np.float64) @ lens.T
    best = cost.argmin(1); bits = cost[np.arange(len(best)), best].sum()
    if train is None:  # rebuild once on the actual-cost assignment (in-sample refinement)
        C2 = agg(best, Hb, K)
        lens2 = np.stack([huff_lens(C2[k], L) for k in range(K)]).astype(np.float64)
        lens2 = np.where(lens2 == 0, big, lens2)
        cost2 = Hb.astype(np.float64) @ lens2.T; b2 = cost2.argmin(1); bits2 = cost2[np.arange(len(b2)), b2].sum()
        if bits2 < bits: bits, best = bits2, b2
    return bits, best

def ideal_bits(Hb, a, K):
    C = agg(a, Hb, K)
    return sum(H(C[k]) * C[k].sum() for k in range(K))

def ttype(k):
    k = k.lower()
    for pat, t in [('embed_tokens_per_layer', 'ple'), ('per_layer', 'ple_proj'), ('embed', 'embed'), ('lm_head', 'lm_head'),
                   ('experts', 'expert'), ('shared_expert', 'shared_expert'), ('router', 'router'), ('gate.weight', 'router'),
                   ('q_proj', 'q'), ('k_proj', 'k'), ('v_proj', 'v'), ('o_proj', 'o'), ('out_proj', 'o'),
                   ('in_proj_qkv', 'lin_qkv'), ('in_proj_z', 'lin_z'), ('in_proj', 'in_proj'), ('qkv', 'qkv'),
                   ('gate_up', 'gate_up'), ('gate_proj', 'gate'), ('up_proj', 'up'), ('down_proj', 'down'),
                   ('w1', 'gate'), ('w3', 'up'), ('w2', 'down'), ('conv', 'conv')]:
        if pat in k: return t
    return 'other'

def analyze(fn, model, full_numel, out):
    u = np.load(fn); R, C = u.shape; name = os.path.basename(fn)[:-4]; t = ttype(name)
    # sample contiguous rows for the grid
    rows = max(1, min(R, SAMPLE // C)); r0 = (R - rows) // 2; us = u[r0:r0 + rows]
    N = us.size
    hi = (us >> 8).astype(np.int64); ex = ((us >> 7) & 0xff).astype(np.int64)
    sg = (us >> 15).astype(np.int64); mt = (us & 0x7f).astype(np.int64)
    base = dict(model=model, tensor=name, type=t, R=R, C=C, numel=full_numel, n=N)
    def emit(**kw): out.write(json.dumps({**base, **kw}) + '\n')
    tb = lambda K: K * TABLE_BITS / full_numel  # table bits per weight
    # --- A: alphabets, per-tensor table
    hh = np.bincount(hi.ravel(), minlength=256); he = np.bincount(ex.ravel(), minlength=256)
    hj = np.bincount((sg * 256 + ex).ravel(), minlength=512)
    u16 = np.bincount(us.ravel().astype(np.int64), minlength=65536)
    ent = dict(H_hi=H(hh), H_exp=H(he), H_sign=H(np.bincount(sg.ravel(), minlength=2)),
               H_sign_given_exp=Hcond(sg.ravel(), ex.ravel(), 256, 2),
               H_mant=H(np.bincount(mt.ravel(), minlength=128)),
               H_mant_given_exp=Hcond(mt.ravel(), ex.ravel(), 256, 128),
               H_mtop2_given_exp=Hcond((mt >> 5).ravel(), ex.ravel(), 256, 4),
               H_lo_given_hi=Hcond((us & 0xff).ravel().astype(np.int64), hi.ravel(), 256),
               H_u16=H(u16))
    emit(kind='entropy', **ent)
    for L in (8, 10, 12, None):
        lh = huff_lens(hh, L); le = huff_lens(he, L)
        emit(kind='alphabet', alpha='hi', L=L or 0, bpw=(hh * lh).sum() / N + 8 + tb(1), ent=ent['H_hi'] + 8)
        emit(kind='alphabet', alpha='exp8', L=L or 0, bpw=(he * le).sum() / N + 8 + tb(1), ent=ent['H_exp'] + 8)
    lj = package_merge(hj.astype(np.int64), 12)
    emit(kind='alphabet', alpha='sign_exp9', L=12, bpw=(hj * lj).sum() / N + 7 + 2 * tb(1), ent=H(hj) + 7)
    # --- B: contexts, for both symbol choices
    rows_tr = (np.arange(rows) // 16) % 2 == 0
    for sname, S in (('hi', hi), ('exp8', ex)):
        flat = S.ravel()
        h0 = H(np.bincount(flat, minlength=256))
        prev = np.concatenate([np.zeros((rows, 1), np.int64), S[:, :-1]], 1).ravel()
        prev2 = np.concatenate([np.zeros((rows, 2), np.int64), S[:, :-2]], 1).ravel()
        emit(kind='ctx_prev', sym=sname, H0=h0, H_prev=Hcond(flat, prev, 256),
             H_prev2=Hcond(flat, prev * 256 + prev2, 65536),
             H_prev_q4=Hcond(flat, np.clip(prev - (np.median(flat) - 2), 0, 3).astype(np.int64), 4))
        # causal local-scale context: max symbol of the previous 8-chunk in the row (decodable lane-locally)
        if C % 8 == 0:
            ch = S.reshape(rows, C // 8, 8).max(2)
            pc = np.concatenate([np.zeros((rows, 1), np.int64), ch[:, :-1]], 1)
            ctx = np.repeat(pc, 8, 1).ravel(); emit(kind='ctx_scale_causal', sym=sname, H=Hcond(flat, ctx, 256))
        # row / column clustering (per-row LUT = constant per GPU stream; per-col LUT switches per symbol)
        for axis, nm in ((0, 'row'), (1, 'col')):
            M = S if axis == 0 else S.T
            Hb = hist_rows(M, M.shape[0])
            for K in KS[1:]:
                a = lloyd(Hb, K)
                for L in (8, 12):
                    bits, _ = coded_bits(Hb, a, K, L)
                    nunits = R if axis == 0 else C
                    emit(kind='cluster', sym=sname, unit=nm, K=K, L=L, ideal=ideal_bits(Hb, a, K) / N + 8,
                         bpw=bits / N + 8 + tb(K) + nunits * math.ceil(math.log2(K)) / full_numel)
        # block clustering grid (blocks = B consecutive weights, row-major)
        for B in BLOCKS:
            nbk = N // B
            if nbk < 16: continue
            blk = flat[:nbk * B].reshape(nbk, B)
            Hb = hist_rows(blk, nbk)
            # train/test split by block parity of 16-row groups -> use alternating chunks of 64 blocks
            tr = (np.arange(nbk) // 64) % 2 == 0
            for K in KS:
                if K > nbk // 4: continue
                a = lloyd(Hb, K)
                idb = math.ceil(math.log2(K)) if K > 1 else 0
                ide = ideal_bits(Hb, a, K) / N + 8
                cnt_ids = np.bincount(a, minlength=K)
                idH = H(cnt_ids)
                for L in (8, 12):
                    bits, best = coded_bits(Hb, a, K, L)
                    bpw = bits / N + 8 + tb(K) + idb / B
                    # held-out: codebooks from train blocks (+1 escape), applied to test blocks
                    atr = lloyd(Hb[tr], K)
                    hb, _ = coded_bits(Hb[~tr], None, K, L, escape=True, train=(Hb[tr], atr))
                    ntest = (~tr).sum() * B
                    emit(kind='block', sym=sname, B=B, K=K, L=L, ideal=ide, bpw=bpw, bpw_idH=bits / N + 8 + tb(K) + idH / B,
                         heldout=hb / ntest + 8 + tb(K) + idb / B)
        # scale-derived (deterministic) contexts at B=256: block max / mean quantised into K classes, ID = class
        B = 256; nbk = N // B
        blk = flat[:nbk * B].reshape(nbk, B); Hb = hist_rows(blk, nbk)
        for feat in ('max', 'mean'):
            f = blk.max(1) if feat == 'max' else blk.mean(1)
            for K in (4, 8, 16):
                qs = np.quantile(f, np.linspace(0, 1, K + 1)[1:-1]); a = np.searchsorted(qs, f, side='right')
                bits = 0.0
                Cc = agg(a, Hb, K)
                for k in range(K):
                    if Cc[k].sum() == 0: continue
                    l = huff_lens(Cc[k], 12); bits += (Cc[k] * l).sum()
                emit(kind='scale_ctx', sym=sname, feat=feat, B=B, K=K, ideal=ideal_bits(Hb, a, K) / N + 8,
                     bpw=bits / N + 8 + tb(K) + math.ceil(math.log2(K)) / B)
        # hierarchical: block cluster (B=256,K=8) x prev-symbol bucket(4) -> 32 contexts
        a8 = lloyd(Hb, 8); ab = np.repeat(a8, B)
        pq = np.clip(prev[:nbk * B] - (np.median(flat) - 2), 0, 3).astype(np.int64)
        emit(kind='hier', sym=sname, H_block8=ideal_bits(Hb, a8, 8) / N, H_block8_prev4=Hcond(flat[:nbk * B], ab * 4 + pq, 32),
             H_block8_scale=Hcond(flat[:nbk * B], ab * 256 + np.repeat(pc.ravel(), 8)[:nbk * B] if C % 8 == 0 else ab, 8 * 256))
        # combined row x col clusters (4x4)
        ar = lloyd(hist_rows(S, rows), 4); ac = lloyd(hist_rows(S.T, C), 4)
        cc = (ar[:, None] * 4 + ac[None, :]).ravel()
        emit(kind='rowxcol', sym=sname, H=Hcond(flat, cc, 16), H0=h0)

if __name__ == '__main__':
    model_dir = sys.argv[1]; model = os.path.basename(model_dir.rstrip('/'))
    meta = json.load(open(f'{model_dir}/../meta_{model}.json')) if os.path.exists(f'{model_dir}/../meta_{model}.json') else {}
    with open(sys.argv[2], 'a') as out:
        for fn in sorted(glob.glob(f'{model_dir}/*.npy')):
            nm = os.path.basename(fn)[:-4]
            shp = meta.get(nm)
            numel = int(np.prod(shp)) if shp else int(np.load(fn, mmap_mode='r').size)
            analyze(fn, model, numel, out); out.flush(); print(nm, flush=True)
