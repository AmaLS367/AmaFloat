#!/usr/bin/env bash
# Always call via ./run.sh bash build.sh. Only work/ is populated.
set -euo pipefail
cd "$(dirname "$0")"
root="$PWD"
repo="$(realpath ../..)"
export CARGO_HOME="$root/work/cargo" CARGO_TARGET_DIR="$root/work/target"
export CARGO_NET_OFFLINE=true CARGO_BUILD_JOBS=4 CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16
export CARGO_PROFILE_RELEASE_DEBUG=0 CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_OPT_LEVEL=2
export AMAF_PTX_ARCH=86 CUDA_COMPUTE_CAP=86 CUDARC_CUDA_VERSION=13040
export NVCC_PREPEND_FLAGS=--allow-unsupported-compiler
mkdir -p work/src "$CARGO_HOME"
if [ ! -d "$CARGO_HOME/registry" ]; then
    cp --reflink=auto -r "${LOCAL_CARGO_HOME:-$HOME/.cargo}/registry" "$CARGO_HOME/"
fi
if [ ! -e work/src/Cargo.lock ]; then
    cp -r "$repo/Cargo.toml" "$repo/Cargo.lock" "$repo/crates" work/src/
fi
cd work/src
# Build only kernels exercised by the batch-1 experiment, to bound nvcc concurrency.
python - <<'PY'
from pathlib import Path
p=Path('crates/amafloat-engine/build.rs')
t=Path('../../../../crates/amafloat-engine/build.rs').read_text()
assert t.count('let table: String')==1
t=t.replace('let table: String', 'let builds: Vec<_> = builds.into_iter().filter(|b| matches!(b.0.as_str(), "mega_hz2" | "mega" | "decode" | "hgemv" | "fattn")).collect();\n    let table: String')
if p.read_text()!=t:p.write_text(t)
PY
cargo build --offline --locked --release -p amafloat-engine --bin amafloat-run
cp "$CARGO_TARGET_DIR/release/amafloat-run" "$root/work/${1:-stock}"
