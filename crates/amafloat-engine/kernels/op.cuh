// The op table entry shared by the megakernel (mega.cu) and the prefill attention (fattn.cu);
// mirrors fast.rs Op.
#pragma once
#include "common.cuh"

struct Op {
    int type, in_mode, out_mode, N, K, i0, i1, i2;
    float f0, f1;
    const bf16* W;
    const void* x;
    void* y;
    const void* p[7];
    int i3, i4;
    const void* s[3];  // IN_SANDWICH: residual in, residual out, post-norm weight
    // GEMV split-K: sp slices over the column blocks v = g * nu + u (K % 256 == 0, row groups
    // of HR rows, nu = K / 256); 0 = off. part: SPLIT_GMAX counters, then partial sums.
    int sp, sp_pad;
    float* part;
    // Speculative verify builds (-DSPEC): byte stride between the tokens' activation regions.
    long long ts;
    // f2: IN_SANDWICH post-norm eps (0: f0, the pre-norm's), OP_ATTN factor on cos / sin; f3: OUT_LOGITS multiplier before
    // the softcap (Muse Glimmer output_multiplier; 0: none).
    float f2, f3;
    // Verify builds: a GEMV whose SPEC_T staged inputs exceed shared memory keeps tokens
    // xg_t.. in global memory, per block: xg + (block * (SPEC_T - xg_t) + t - xg_t) * K * 2 bytes.
    const void* xg;
    int xg_t, xg_pad;
};
