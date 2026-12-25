# Fixed 3-bit exponents for BF16 GEMV ("fx") · 2026-12-25 · not adopted

**Decision:** stays a research result, not ported to the codec or the engine. `--hz` must give the same logits as
BF16 bit for bit, and fx does not: it adds the exceptions after the dense part of a row, so the f32 sums round
differently. It would be the faster layout on T4 only; on the RTX 3050 HZ2 wins in both time and size.
What would reopen it: exceptions patched into the weights before the dot product, in the BF16 order, at a cost
that keeps T4 below BF16's time. That variant was not built or measured.

11 bits per weight (sign, 3-bit exponent offset, 7-bit mantissa) plus a per-row list of exceptions
(1.3–2.4 % of the weights, 24 bits each). No LUT, no bit streams: a weight is `PRMT + LOP3 + FFMA`.
The layout is described at the top of `fixed_bench.cu`; `size_fixed.cpp` compares code widths.

GEMV time over raw BF16 (lower is better) and saving over raw BF16:

| GPU, matrices | HZ2 time | HZ2 saving | fx time | fx saving |
|---|---:|---:|---:|---:|
| T4, Qwen3-4B layer 9 without `down_proj` | ×1.09 | 31.4 % | **×0.87** | 28.6 % |
| T4, Qwen3-0.6B layer 9 (`o_proj` fits in L2) | ×1.09 | 30.4 % | ×0.90 | 28.5 % |
| RTX 3050, Qwen3-0.6B layer 9 | ×0.78 | 30.9 % | ×0.82 | 28.5 % |
| RTX 3050, Qwen3-0.6B layers 0, 18, 27 | ×0.72 | 31.0 % | ×0.77 | 28.6 % |
| RTX 3050, Qwen3.5-0.8B layers 0, 3, 11, 23 | ×0.76 | 31.0 % | ×0.86 | 28.4 % |

T4: every variant alone for 4 s, so the clock sits at its own 70 W limit. RTX 3050: interleaved rounds.

* Without the exception pass the RTX 3050 runs at ×0.72 (faster than HZ2): the exceptions cost ~10 %.
* Leaving the exception's (sign, mantissa) byte in the dense plane (`VAL8=0`) saves 0.9 points of size,
  but its scattered loads cost ×1.11 on T4 (Qwen3-4B) and ×0.90 on the RTX 3050.
* 4-bit codes (on the high byte or on the exponent) end at 25.0 %.
* Weights are restored exactly. The exceptions are summed after the dense part, so the f32 sums differ from
  the BF16 GEMV's; after rounding to BF16, 2 of 28160 Qwen3-4B outputs differed. The kernel is checked against a CPU
  run of the same arithmetic.

Limits of the prototype: K > 4096 (`down_proj` of Qwen3-4B, K = 9728; the list has 12 bits for the column), K % 256 != 0,
the embedding row lookup, end-to-end tok/s in the megakernel.

## Reproduce

```bash
python ../shared-queue/extract.py MODEL.safetensors OUT model. 9     # matrices, fused as in the megakernel
nvcc -O3 -std=c++17 -arch=sm_86 -DMINB=2 -DXR=2 -I../../crates/amafloat-engine/kernels -I../shared-queue \
     -Xcompiler -fopenmp -Xcompiler -march=native -Xcompiler -ffp-contract=off -o fixed_bench fixed_bench.cu
./fixed_bench OUT/*.bin              # SUSTAIN=4 on T4
```

T4: `-arch=sm_75`, built in the `amafloat-colab-build` image; `fetch_qwen3_4b.py` downloads only the layer 9 matrices
(into `m4/`). `-DABL=1` times the kernel without the exception pass.
