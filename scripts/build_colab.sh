#!/usr/bin/env bash
# Build the CUDA binaries for Colab (T4, CUDA 13.0) in Docker and upload them to Google Drive.
#
#   scripts/build_colab.sh [--no-upload]
#
# Output: target/colab/release/{amafloat,amafloat-run,amafloat-serve}, packed to
# gdrive:AmaFloat/bin/amafloat-<commit>.tar.gz and gdrive:AmaFloat/bin/latest.tar.gz.
# On Colab: scripts/colab_setup.sh takes them from the mounted Drive.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
img=amafloat-colab-build
docker build -q -t "$img" "$root/scripts/colab" > /dev/null
mkdir -p "$root/target/colab" "$HOME/.cache/amafloat-colab-cargo"
docker run --rm --user "$(id -u):$(id -g)" \
    -v "$root:/src" -v "$HOME/.cache/amafloat-colab-cargo:/cargo-cache" -w /src \
    -e CARGO_HOME=/cargo-cache -e RUSTUP_HOME=/opt/rustup -e PATH=/opt/cargo/bin:/usr/local/cuda/bin:/usr/bin:/bin \
    -e CUDA_ROOT=/usr/local/cuda -e AMAF_PTX_ARCH=75 -e CUDA_COMPUTE_CAP=75 \
    "$img" cargo build --release --target-dir target/colab \
        --bin amafloat --bin amafloat-run --bin amafloat-serve
rev=$(git -C "$root" rev-parse --short HEAD)
git -C "$root" diff --quiet HEAD || rev="$rev-dirty"
pkg="$root/target/colab/amafloat-$rev.tar.gz"
tar -C "$root/target/colab/release" -czf "$pkg" amafloat amafloat-run amafloat-serve
echo "built $pkg ($(du -h "$pkg" | cut -f1))"
[ "${1:-}" = --no-upload ] && exit 0
rclone copyto -q "$pkg" "gdrive:AmaFloat/bin/amafloat-$rev.tar.gz"
rclone copyto -q "gdrive:AmaFloat/bin/amafloat-$rev.tar.gz" "gdrive:AmaFloat/bin/latest.tar.gz"  # server-side copy
echo "uploaded gdrive:AmaFloat/bin/amafloat-$rev.tar.gz (+ latest.tar.gz)"
