## What and why

<!-- What changed, and why. Link the issue: Closes #123 -->

## How it was tested

<!-- Commands and their output. For decoders, kernels or the .amaf layout: the
     roundtrip (`amafloat verify`), kernel vs CPU reference, logits / perplexity. -->

## Benchmarks

<!-- Performance changes only: baseline vs change, same machine, back to back.
     GPU, VRAM, power cap, driver and CUDA versions. -->

## Checklist

- [ ] Weights stay bit-exact (lossless)
- [ ] `scripts/check.sh` passes (fmt, clippy, tests, amafloat-serve SDK tests)
- [ ] Docs updated: README tables, roadmap, `docs/` pages, CHANGELOG
