#!/usr/bin/env bash
# Build the CUDA binaries for Colab (T4, CUDA 13.0) in Docker and upload them to Google Drive.
#
#   scripts/build_colab.sh [--drive]
#
# Output: target/colab/amafloat-<commit>.tar.gz (amafloat, amafloat-run, amafloat-serve).
# Send it to a session: colab upload -s SESSION target/colab/amafloat-<commit>.tar.gz /content/amafloat.tar.gz
# (~35 s for 52 MB), then scripts/colab_setup.sh bin /content/amafloat.tar.gz.
# --drive also copies it to gdrive:AmaFloat/bin/ (rclone); mounting Drive on Colab needs a
# browser consent for every new VM, so the direct upload is the default.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
img=amafloat-colab-build
docker build -q -t "$img" "$root/scripts/colab" > /dev/null
mkdir -p "$root/target/colab" "$HOME/.cache/amafloat-colab-cargo"
docker run --rm --user "$(id -u):$(id -g)" \
    -v "$root:/src" -v "$HOME/.cache/amafloat-colab-cargo:/cargo-cache" -w /src \
    -e CARGO_HOME=/cargo-cache -e RUSTUP_HOME=/opt/rustup -e PATH=/opt/cargo/bin:/usr/local/cuda/bin:/usr/bin:/bin \
    -e CUDA_ROOT=/usr/local/cuda -e AMAF_PTX_ARCH=75 -e CUDA_COMPUTE_CAP=75 ${CARGO_BUILD_JOBS:+-e CARGO_BUILD_JOBS=$CARGO_BUILD_JOBS} \
    "$img" bash -c 'set -e
        # Per crate: one cargo call would unify cudarc dynamic-linking (engine) with dynamic-loading (cli).
        cargo build --release --target-dir target/colab -p amafloat-engine --bin amafloat-run --bin amafloat-serve
        cargo build --release --target-dir target/colab -p amafloat-cli --bin amafloat'
rev=$(git -C "$root" rev-parse --short HEAD)
git -C "$root" diff --quiet HEAD || rev="$rev-dirty"
pkg="$root/target/colab/amafloat-$rev.tar.gz"
tar -C "$root/target/colab/release" -czf "$pkg" amafloat amafloat-run amafloat-serve
echo "built $pkg ($(du -h "$pkg" | cut -f1))"
[ "${1:-}" = --drive ] || exit 0
rclone copyto -q "$pkg" "gdrive:AmaFloat/bin/amafloat-$rev.tar.gz"
rclone copyto -q "gdrive:AmaFloat/bin/amafloat-$rev.tar.gz" "gdrive:AmaFloat/bin/latest.tar.gz"  # server-side copy
echo "uploaded gdrive:AmaFloat/bin/amafloat-$rev.tar.gz (+ latest.tar.gz)"
