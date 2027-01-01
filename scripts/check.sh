#!/usr/bin/env bash
# What CI runs (.github/workflows/ci.yml), locally. No GPU needed; nvcc only with --cuda.
#   scripts/check.sh           fmt, clippy, tests, amafloat-serve against the official SDKs
#   scripts/check.sh --cuda    also clippy of the CUDA builds (engine, torch)
#   scripts/check.sh --vulkan  require a usable Vulkan 1.2 GPU (AMAF_REQUIRE_VULKAN=1)
#   scripts/check.sh --metal   the Metal engine: macOS target build and the synthetic suite in
#                              the CPU emulator (needs glslc, spirv-cross, python3; slow)
#   scripts/check.sh --fast    fmt and clippy only
# CARGO_TARGET_DIR is honored (e.g. a tmpfs, to keep target/ for your release builds).
set -euo pipefail
cd "$(dirname "$0")/.."
cuda=0 fast=0 vulkan=0 metal=0
for a in "$@"; do
  case $a in
    --cuda) cuda=1 ;;
    --fast) fast=1 ;;
    --vulkan) vulkan=1 ;;
    --metal) metal=1 ;;
    *) echo "unknown option $a" >&2; exit 2 ;;
  esac
done
step() { printf '\n\033[1;34m== %s\033[0m\n' "$*"; }

step rustfmt
cargo fmt --all --check

step clippy
cargo clippy -p amafloat-core -p amafloat-mods -p amafloat-scan -p amafloat-cli -p amafloat-gpu --all-targets -- -D warnings
cargo clippy -p amafloat-engine --no-default-features --all-targets -- -D warnings
cargo clippy -p amafloat-engine --no-default-features --features vulkan --all-targets -- -D warnings
cargo clippy -p amafloat-engine --no-default-features --features opengl --all-targets -- -D warnings
cargo clippy -p amafloat-engine --no-default-features --features vulkan,opengl --all-targets -- -D warnings
if ((cuda)); then
  # Separate invocations: the engine links cudarc dynamically, the torch extension loads it.
  cargo clippy -p amafloat-engine --all-targets -- -D warnings
  cargo clippy -p amafloat-torch --all-targets -- -D warnings
  cargo clippy -p amafloat-cli --features cuda --all-targets -- -D warnings
fi
((fast)) && exit 0

step tests
cargo test -p amafloat-core -p amafloat-mods -p amafloat-scan -p amafloat-cli -p amafloat-gpu --release
python3 -m unittest discover -s comfyui/tests -q
cargo test -p amafloat-engine --no-default-features
cargo test -p amafloat-engine --no-default-features --features vulkan --release   # synthetic models on a Vulkan device, if any
cargo test -p amafloat-engine --no-default-features --features opengl --release --test opengl_synthetic   # the same on an OpenGL 4.3 device

if ((vulkan)); then
  step "Vulkan hardware validation gate (AMAF_REQUIRE_VULKAN=1)"
  AMAF_REQUIRE_VULKAN=1 cargo test -p amafloat-gpu --test vulkan --release -- --nocapture
  AMAF_REQUIRE_VULKAN=1 cargo test -p amafloat-engine --no-default-features --features vulkan --test vulkan_synthetic --test lanes_vulkan --release -- --nocapture
  AMAF_REQUIRE_VULKAN=1 AMAF_VK_PREFILL=0 cargo test -p amafloat-engine --no-default-features --features vulkan --test vulkan_synthetic --test lanes_vulkan --release -- --nocapture
fi

if ((metal)); then
  step "Metal engine: aarch64-apple-darwin build, synthetic models in the CPU emulator"
  cargo clippy -p amafloat-engine --no-default-features --features metal-emu --all-targets -- -D warnings
  if rustup target list --installed 2>/dev/null | grep -q aarch64-apple-darwin; then
    cargo check -p amafloat-engine --target aarch64-apple-darwin --no-default-features --features metal --bins
  else
    echo "skipped the macOS build: rustup target add aarch64-apple-darwin"
  fi
  AMAF_TEST_BACKEND=metal AMAF_REQUIRE_VULKAN=1 cargo test -p amafloat-engine --no-default-features --features metal-emu --test vulkan_synthetic --test lanes_vulkan --release
fi

step "amafloat-serve (mock engine) against the OpenAI / Anthropic / Ollama SDKs"
model=models/qwen3-0.6b
if [[ -f $model/tokenizer.json ]] && command -v uv >/dev/null; then
  cargo build -p amafloat-engine --no-default-features --bin amafloat-serve
  AMAFLOAT_SERVE_BIN="${CARGO_TARGET_DIR:-target}/debug/amafloat-serve" uv run scripts/test_serve.py --model "$model"
else
  echo "skipped: needs uv and $model/{config,tokenizer}.json"
fi
