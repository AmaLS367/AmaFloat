#!/usr/bin/env bash
# What CI runs (.github/workflows/ci.yml), locally. No GPU needed; nvcc only with --cuda.
#   scripts/check.sh           fmt, clippy, tests, amafloat-serve against the official SDKs
#   scripts/check.sh --cuda    also clippy of the CUDA builds (engine, torch)
#   scripts/check.sh --vulkan  require a usable Vulkan 1.2 GPU (AMAF_REQUIRE_VULKAN=1)
#   scripts/check.sh --fast    fmt and clippy only
# CARGO_TARGET_DIR is honored (e.g. a tmpfs, to keep target/ for your release builds).
set -euo pipefail
cd "$(dirname "$0")/.."
cuda=0 fast=0 vulkan=0
for a in "$@"; do
  case $a in
    --cuda) cuda=1 ;;
    --fast) fast=1 ;;
    --vulkan) vulkan=1 ;;
    *) echo "unknown option $a" >&2; exit 2 ;;
  esac
done
step() { printf '\n\033[1;34m== %s\033[0m\n' "$*"; }

step rustfmt
cargo fmt --all --check

step clippy
cargo clippy -p amafloat-core -p amafloat-cli -p amafloat-gpu --all-targets -- -D warnings
cargo clippy -p amafloat-engine --no-default-features --all-targets -- -D warnings
cargo clippy -p amafloat-engine --no-default-features --features vulkan --all-targets -- -D warnings
if ((cuda)); then
  # Separate invocations: the engine links cudarc dynamically, the torch extension loads it.
  cargo clippy -p amafloat-engine --all-targets -- -D warnings
  cargo clippy -p amafloat-torch --all-targets -- -D warnings
fi
((fast)) && exit 0

step tests
cargo test -p amafloat-core -p amafloat-cli -p amafloat-gpu --release
cargo test -p amafloat-engine --no-default-features
cargo test -p amafloat-engine --no-default-features --features vulkan --release   # synthetic models on a Vulkan device, if any

if ((vulkan)); then
  step "Vulkan hardware validation gate (AMAF_REQUIRE_VULKAN=1)"
  AMAF_REQUIRE_VULKAN=1 cargo test -p amafloat-gpu --test vulkan --release -- --nocapture
  AMAF_REQUIRE_VULKAN=1 cargo test -p amafloat-engine --no-default-features --features vulkan --test vulkan_synthetic --release -- --nocapture
  AMAF_REQUIRE_VULKAN=1 AMAF_VK_PREFILL=0 cargo test -p amafloat-engine --no-default-features --features vulkan --test vulkan_synthetic --release -- --nocapture
fi

step "amafloat-serve (mock engine) against the OpenAI / Anthropic / Ollama SDKs"
model=models/qwen3-0.6b
if [[ -f $model/tokenizer.json ]] && command -v uv >/dev/null; then
  cargo build -p amafloat-engine --no-default-features --bin amafloat-serve
  AMAFLOAT_SERVE_BIN="${CARGO_TARGET_DIR:-target}/debug/amafloat-serve" uv run scripts/test_serve.py --model "$model"
else
  echo "skipped: needs uv and $model/{config,tokenizer}.json"
fi
