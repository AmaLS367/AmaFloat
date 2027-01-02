<p align="center">
  <img src="docs/readme/amafloat-avatar.webp" width="120" height="120" alt="AmaFloat project emblem">
</p>

<h1 align="center">Contributing to AmaFloat</h1>

<p align="center"><strong>Every weight bit-exact, every claim measured.</strong></p>

<p align="center">
  <a href="#ground-rules">Ground Rules</a> ·
  <a href="#setup">Setup</a> ·
  <a href="#workflow">Workflow</a> ·
  <a href="#correctness">Correctness</a> ·
  <a href="#performance">Performance</a> ·
  <a href="#pull-requests">Pull Requests</a>
</p>

Thanks for your interest in AmaFloat! Bug reports, benchmarks on new hardware, kernel ideas, new model architectures and documentation fixes are all welcome (for benchmarks, `python3 scripts/benchmark.py` does everything: see [docs/community-benchmarks.md](docs/community-benchmarks.md)). This guide explains how to get a change merged with as little back-and-forth as possible.

By participating you agree to follow the [Code of Conduct](CODE_OF_CONDUCT.md). Security issues go through [SECURITY.md](SECURITY.md), **not** public issues.

---

<a id="ground-rules"></a>

## 🧭 Ground Rules

AmaFloat makes two promises, and every change must keep both:

| Promise | What it means for your change |
| :--- | :--- |
| 🎯 **Lossless** | Decoded weights are **bit-identical** to the BF16 source. No change may introduce approximation, rounding or calibration. |
| 📏 **Measured** | Any performance claim in a PR, README or docs comes from a reproducible run with the hardware and command stated. |

Also:

- `amafloat-core` stays **pure Rust** with no CUDA / candle dependencies.
- The `.amaf` container format is versioned. Changing the on-disk layout needs a version bump and a reader for the old version, or a clear justification in the PR.
- Prefer small, focused PRs. A kernel rewrite and a README refresh belong in separate PRs.

---

<a id="setup"></a>

## 🛠️ Setup

| Requirement | Notes |
| :--- | :--- |
| **Rust** (2024 edition, stable; 1.94+ for the engine, 1.88+ for core / cli / gpu) | `rustup update stable` |
| **CUDA toolkit** | Needed for `amafloat-engine` (the `cuda` feature is on by default). `nvcc` and toolkit libraries are auto-detected from `CUDA_ROOT`, `CUDA_PATH`, `CUDA_HOME`, `PATH`, or standard paths; `CUDA_COMPUTE_CAP` (candle's kernels) lives in [`.cargo/config.toml`](.cargo/config.toml) — adjust locally if needed, do not commit machine-specific values. The engine's kernels are portable PTX (oldest arch the toolkit supports, override with `AMAF_PTX_ARCH`). On Windows with CUDA 13+, build from a VS x64 Native Tools prompt (`vcvars64.bat`) with `NVCC_APPEND_FLAGS="-Xcompiler /Zc:preprocessor"`, and add `<CUDA>\bin\x64` to `PATH` when running `.exe` binaries outside `cargo run`. |
| **Vulkan SDK / driver** | `glslc` to build `amafloat-gpu`; a Vulkan driver only for its GPU tests and `gpu-bench`. |
| **[uv](https://docs.astral.sh/uv/)** | Runs `scripts/test_serve.py` (the server against the official OpenAI / Anthropic / Ollama SDKs). |
| **Test models** | Put Hugging Face BF16 checkpoints in `models/` (git-ignored), e.g. `models/qwen3.5-0.8B`, `models/qwen3-0.6b`. |

```bash
git clone https://github.com/AmaLS367/AmaFloat.git
cd AmaFloat
cargo build --release
```

No GPU? Almost everything can still be built and tested: the codec, the container, the CPU
decoder, the kernels' CPU replica, and the whole server on the mock engine
(`amafloat-serve` builds without CUDA):

```bash
cargo test -p amafloat-core -p amafloat-cli -p amafloat-gpu --release
cargo test -p amafloat-engine --no-default-features
```

---

<a id="workflow"></a>

## 🔁 Workflow

1. **Open an issue first** for anything bigger than a bug fix (new kernel, format change, new architecture) so the design can be agreed on before you invest time.
2. **Fork** and create a branch from `master`: `feat/…`, `fix/…`, `perf/…`, `docs/…`.
3. **Commit** using [Conventional Commits](https://www.conventionalcommits.org/):

   ```text
   feat(engine): add OP_ATTN_STD sliding window
   fix(core): handle empty tensors in container writer
   perf(gpu): unroll Huffman decode loop in Vulkan GEMV
   docs: add RTX 4060 benchmark results
   ```

4. Before pushing, run what CI runs ([`ci.yml`](.github/workflows/ci.yml)):

   ```bash
   cargo fmt --all
   scripts/check.sh            # rustfmt, clippy -D warnings, tests, amafloat-serve SDK tests; no GPU
   scripts/check.sh --cuda     # also clippy of the CUDA builds (needs nvcc)
   scripts/check.sh --changed  # only what your changes since origin/master can break
   scripts/gpu_tests.sh        # with an NVIDIA GPU: the engine's CUDA tests for your changes
   ```

   Run the CUDA tests (`tests/*_cuda.rs`) with `gpu_tests.sh`, not with a plain `cargo test`: that starts one
   test per CPU core, and they slow each other down on the one GPU (319 s instead of 37 s for most of `lanes_cuda`).
   `--all` runs every suite, slow tests too: before a release.

   `check.sh` keeps compiled CUDA kernels in `~/.cache/amaf-ptx`, so nvcc runs only for the kernel builds
   an edit reaches. Set `AMAF_PTX_CACHE=<absolute path>` to get the same from a plain `cargo build`.

   Build the crates one by one (`-p`), not with `--workspace`: the engine links cudarc dynamically
   and `amafloat-torch` loads it at run time, and cargo cannot build both features in one invocation.
5. Add a line to [CHANGELOG.md](CHANGELOG.md) under **Unreleased** for anything users will notice.

---

<a id="correctness"></a>

## 🎯 Correctness Checklist

Lossless is the whole point, so correctness is checked at three levels:

| Level | How to check |
| :--- | :--- |
| **Codec** | `cargo run --release --bin amafloat -- verify model.safetensors model.amaf` must report a bit-identical roundtrip. |
| **Kernels** | GPU GEMV / dequant / gather output must match the CPU reference (`amafloat_core::cpu`, `amafloat-gpu` `reference.rs`) bit for bit. |
| **End-to-end** | `amafloat-run --hz` logits must be identical to the BF16 path, and perplexity must match the candle reference (`--engine candle --ppl`). |

If you touch a decoder, a kernel, or the `.amaf` layout, include the output of the relevant checks in the PR description.

---

<a id="performance"></a>

## 🚀 Performance Changes

Performance PRs are very welcome, but the numbers must be trustworthy:

- **A/B on the same machine, same build flags, same model**, back to back. Report the baseline and the change, not just the new number.
- **State the hardware**: GPU model, VRAM, power cap (laptop GPUs are often power-bound), driver and CUDA versions.
- **Warm up** and report the median of several runs (`gemv-bench`, `gpu-bench`, or `amafloat-run` tok/s).
- **Explain the bottleneck**: memory bandwidth vs ALU / power. A speedup that only appears on one GPU class is fine, but say so.
- A change that is faster but not bit-exact will not be merged.

---

<a id="pull-requests"></a>

## 📬 Pull Requests

Your PR description should cover:

- [ ] **What** changed and **why** (link the issue).
- [ ] **How it was tested**: commands and their output (roundtrip, kernel match, logits / PPL).
- [ ] **Benchmarks** for any performance-related change, with hardware stated.
- [ ] **Docs** updated: README tables, roadmap checkboxes, `docs/` pages.
- [ ] `scripts/check.sh` passes (CI runs the same).
- [ ] [CHANGELOG.md](CHANGELOG.md) updated for user-visible changes.

Reviews focus on correctness first, then performance, then style. Expect questions about edge cases (odd `K`, padding, empty tensors, non-BF16 dtypes).

### 🐛 Reporting Bugs

Please include:

- AmaFloat commit hash, OS, Rust version, GPU / driver / CUDA versions.
- The model (Hugging Face ID) and the exact command.
- Full error output or, for wrong results, which correctness check fails.

### 💡 Good First Contributions

- Benchmarks on GPUs other than the RTX 3050 (especially Apple Silicon for the Metal kernels).
- New model architectures in the megakernel (see the [Roadmap](README.md#roadmap)).
- Tests for edge cases in `amafloat-core`, and engine tests that run without a GPU (mock engine, `mock::byte_tokenizer`).
- Documentation and typo fixes.

---

## 📄 License

By contributing, you agree that your contributions are licensed under the [Apache License 2.0](LICENSE), the same license as the project.
