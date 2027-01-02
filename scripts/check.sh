#!/usr/bin/env bash
# What CI runs (.github/workflows/ci.yml), locally. No GPU needed; nvcc only with --cuda.
#   scripts/check.sh           fmt, clippy, tests, amafloat-serve against the official SDKs
#   scripts/check.sh --cuda    also clippy of the CUDA builds (engine, torch)
#   scripts/check.sh --vulkan  require a usable Vulkan 1.2 GPU (AMAF_REQUIRE_VULKAN=1)
#   scripts/check.sh --metal   the Metal engine: macOS target build and the synthetic suite in
#                              the CPU emulator (needs glslc, spirv-cross, python3; slow)
#   scripts/check.sh --fast    fmt and clippy only
#   scripts/check.sh --changed[=<ref>]  only what the changes since <ref> (origin/master) can break,
#                              uncommitted ones included; the CUDA builds too if nvcc is there
# CARGO_TARGET_DIR is honored (e.g. a tmpfs, to keep target/ for your release builds).
# Compiled CUDA kernels are kept in AMAF_PTX_CACHE (~/.cache/amaf-ptx; empty: no cache).
set -euo pipefail
cd "$(dirname "$0")/.."
cuda=0 fast=0 vulkan=0 metal=0 changed=
for a in "$@"; do
  case $a in
    --cuda) cuda=1 ;;
    --fast) fast=1 ;;
    --vulkan) vulkan=1 ;;
    --metal) metal=1 ;;
    --changed) changed=origin/master ;;
    --changed=?*) changed=${a#*=} ;;
    *) echo "unknown option $a" >&2; exit 2 ;;
  esac
done
step() { printf '\n\033[1;34m== %s\033[0m\n' "$*"; }

export AMAF_PTX_CACHE="${AMAF_PTX_CACHE-${XDG_CACHE_HOME:-$HOME/.cache}/amaf-ptx}"

# What to check: crates whose code or dependencies changed (`has <crate>`), and the rest by name.
declare -A want=()
add() { local x; for x in "$@"; do want[$x]=1; done; }
has() { [[ -n ${want[$1]:-} ]]; }
everything() { add core mods scan cli gpu engine comfyui serve; }
if [[ -z $changed ]]; then
  everything
else
  base=$(git merge-base HEAD "$changed")
  files=$({ git diff --name-only --no-renames "$base"; git ls-files --others --exclude-standard; } | sort -u)
  other=()
  while IFS= read -r f; do
    # Each crate with the crates that depend on it.
    case $f in
      "") ;;
      crates/*.md) ;;
      # CUDA sources: no other build reads them.
      crates/amafloat-engine/kernels/*.cu | crates/amafloat-engine/kernels/*.cuh) add engine-cuda ;;
      crates/amafloat-core/*) add core mods scan cli gpu engine serve engine-cuda cli-cuda torch ;;
      crates/amafloat-mods/*) add mods cli engine serve engine-cuda cli-cuda torch ;;
      crates/amafloat-scan/*) add scan cli cli-cuda ;;
      crates/amafloat-gpu/*) add gpu engine serve ;;
      crates/amafloat-cuda/*) add cli-cuda torch ;;
      crates/amafloat-cli/*) add cli cli-cuda ;;
      crates/amafloat-engine/*) add engine serve engine-cuda ;;
      crates/amafloat-torch/*) add torch ;;
      Cargo.toml | Cargo.lock | rustfmt.toml | .cargo/* | crates/* | scripts/check.sh) everything; add engine-cuda cli-cuda torch ;;
      comfyui/*) add comfyui ;;
      docs/* | scripts/render_benchmarks.py) add docs ;;
      scripts/test_serve.py) add serve ;;
      *.md) ;;
      *) other+=("$f") ;;
    esac
  done <<< "$files"
  echo "changed since $changed: $(grep -c . <<< "$files" || true) files -> ${!want[*]}"
  if ((${#other[@]})); then printf 'no check here covers %s\n' "${other[@]}"; fi
  if has engine-cuda || has cli-cuda || has torch; then
    if command -v nvcc >/dev/null || [[ -x ${CUDA_ROOT:-${CUDA_PATH:-${CUDA_HOME:-/opt/cuda}}}/bin/nvcc ]]; then
      cuda=1
    else
      echo "skipped the CUDA builds: no nvcc (CI runs them)"
    fi
  fi
fi
if ((cuda)) && [[ -z $changed ]]; then add engine-cuda cli-cuda torch; fi
cpu=()
for c in core mods scan cli gpu; do
  if has $c; then cpu+=(-p "amafloat-$c"); fi
done

step rustfmt
cargo fmt --all --check

if has docs; then
  step "benchmark charts and tables"
  python3 scripts/render_benchmarks.py --check
fi

step clippy
if ((${#cpu[@]})); then cargo clippy "${cpu[@]}" --all-targets -- -D warnings; fi
if has engine; then
  cargo clippy -p amafloat-engine --no-default-features --all-targets -- -D warnings
  cargo clippy -p amafloat-engine --no-default-features --features vulkan --all-targets -- -D warnings
  cargo clippy -p amafloat-engine --no-default-features --features opengl --all-targets -- -D warnings
  cargo clippy -p amafloat-engine --no-default-features --features vulkan,opengl --all-targets -- -D warnings
fi
if ((cuda)); then
  # Separate invocations: the engine links cudarc dynamically, the torch extension loads it.
  if has engine-cuda; then cargo clippy -p amafloat-engine --all-targets -- -D warnings; fi
  if has torch; then cargo clippy -p amafloat-torch --all-targets -- -D warnings; fi
  if has cli-cuda; then cargo clippy -p amafloat-cli --features cuda --all-targets -- -D warnings; fi
fi
((fast)) && exit 0

step tests
if ((${#cpu[@]})); then cargo test "${cpu[@]}" --profile fasttest; fi
if has comfyui; then python3 -m unittest discover -s comfyui/tests -q; fi
if has engine; then
  cargo test -p amafloat-engine --no-default-features
  cargo test -p amafloat-engine --no-default-features --features vulkan --profile fasttest   # synthetic models on a Vulkan device, if any
  cargo test -p amafloat-engine --no-default-features --features opengl --profile fasttest --test opengl_synthetic   # the same on an OpenGL 4.3 device
fi

if ((vulkan)); then
  step "Vulkan hardware validation gate (AMAF_REQUIRE_VULKAN=1)"
  AMAF_REQUIRE_VULKAN=1 cargo test -p amafloat-gpu --test vulkan --profile fasttest -- --nocapture
  AMAF_REQUIRE_VULKAN=1 cargo test -p amafloat-engine --no-default-features --features vulkan --test vulkan_synthetic --test lanes_vulkan --profile fasttest -- --nocapture
  AMAF_REQUIRE_VULKAN=1 AMAF_VK_PREFILL=0 cargo test -p amafloat-engine --no-default-features --features vulkan --test vulkan_synthetic --test lanes_vulkan --profile fasttest -- --nocapture
fi

if ((metal)); then
  step "Metal engine: aarch64-apple-darwin build, synthetic models in the CPU emulator"
  cargo clippy -p amafloat-engine --no-default-features --features metal-emu --all-targets -- -D warnings
  if rustup target list --installed 2>/dev/null | grep -q aarch64-apple-darwin; then
    cargo check -p amafloat-engine --target aarch64-apple-darwin --no-default-features --features metal --bins
  else
    echo "skipped the macOS build: rustup target add aarch64-apple-darwin"
  fi
  AMAF_TEST_BACKEND=metal AMAF_REQUIRE_VULKAN=1 cargo test -p amafloat-engine --no-default-features --features metal-emu --test vulkan_synthetic --test lanes_vulkan --profile fasttest
fi

has serve || exit 0
step "amafloat-serve (mock engine) against the OpenAI / Anthropic / Ollama SDKs"
model=models/qwen3-0.6b
if [[ -f $model/tokenizer.json ]] && command -v uv >/dev/null; then
  cargo build -p amafloat-engine --no-default-features --bin amafloat-serve
  AMAFLOAT_SERVE_BIN="${CARGO_TARGET_DIR:-target}/debug/amafloat-serve" uv run scripts/test_serve.py --model "$model"
else
  echo "skipped: needs uv and $model/{config,tokenizer}.json"
fi
