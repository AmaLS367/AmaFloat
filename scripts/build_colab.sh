#!/usr/bin/env bash
# Build the CUDA binaries for Colab (T4, CUDA 13.0) in Docker and upload them to Google Drive.
#
#   scripts/build_colab.sh [--pascal] [--drive]
#
# --pascal: for GTX 10xx / P100 (sm_60 kernels, CUDA 12.6; CUDA 13 dropped them), as
# target/colab-pascal/amafloat-<commit>-pascal.tar.gz. The machine needs the CUDA 12 libraries.
#
# Output: target/colab/amafloat-<commit>.tar.gz (amafloat, amafloat-run, amafloat-serve, amafloat-tts).
# Send it to a session: colab upload -s SESSION target/colab/amafloat-<commit>.tar.gz /content/amafloat.tar.gz
# (~35 s for 52 MB), then scripts/colab_setup.sh bin /content/amafloat.tar.gz.
# --drive also copies it to gdrive:AmaFloat/bin/ (rclone); mounting Drive on Colab needs a
# browser consent for every new VM, so the direct upload is the default.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
pascal=0 drive=0
for a in "$@"; do
  case $a in
    --pascal) pascal=1 ;;
    --drive) drive=1 ;;
    *) echo "unknown option $a" >&2; exit 2 ;;
  esac
done
if ((pascal)); then
  # candle's kernels need sm_70: they build, but `--engine candle` does not run on Pascal.
  img=amafloat-pascal-build cuda=12.6.3 arch=60 cap=70 cudarc=12060 out=target/colab-pascal suffix=-pascal
else
  img=amafloat-colab-build cuda=13.0.2 arch=75 cap=75 cudarc=13040 out=target/colab suffix=
fi
docker build -q --build-arg CUDA=$cuda -t "$img" "$root/scripts/colab" > /dev/null
ptx=${AMAF_PTX_CACHE:-${XDG_CACHE_HOME:-$HOME/.cache}/amaf-ptx}  # compiled kernels, shared with scripts/check.sh
mkdir -p "$root/$out" "$HOME/.cache/amafloat-colab-cargo" "$ptx"
docker run --rm --user "$(id -u):$(id -g)" \
    -v "$root:/src" -v "$HOME/.cache/amafloat-colab-cargo:/cargo-cache" -v "$ptx:/ptx-cache" -e AMAF_PTX_CACHE=/ptx-cache -w /src \
    -e CARGO_HOME=/cargo-cache -e RUSTUP_HOME=/opt/rustup -e PATH=/opt/cargo/bin:/usr/local/cuda/bin:/usr/bin:/bin \
    -e CUDA_ROOT=/usr/local/cuda -e AMAF_PTX_ARCH=$arch -e CUDA_COMPUTE_CAP=$cap -e CUDARC_CUDA_VERSION=$cudarc -e OUT=$out ${CARGO_BUILD_JOBS:+-e CARGO_BUILD_JOBS=$CARGO_BUILD_JOBS} \
    "$img" bash -c 'set -e
        # Per crate: one cargo call would unify cudarc dynamic-linking (engine) with dynamic-loading (cli).
        cargo build --release --target-dir $OUT -p amafloat-engine --bin amafloat-run --bin amafloat-serve --bin amafloat-tts
        cargo build --release --target-dir $OUT -p amafloat-cli --bin amafloat'
rev=$(git -C "$root" rev-parse --short HEAD)
git -C "$root" diff --quiet HEAD || rev="$rev-dirty"
rev=$rev$suffix
pkg="$root/$out/amafloat-$rev.tar.gz"
# Without debug info: half the download.
bins=(amafloat amafloat-run amafloat-serve amafloat-tts)
mkdir -p "$root/$out/pkg"
for b in "${bins[@]}"; do strip -o "$root/$out/pkg/$b" "$root/$out/release/$b"; done
tar -C "$root/$out/pkg" -czf "$pkg" "${bins[@]}"
echo "built $pkg ($(du -h "$pkg" | cut -f1))"
((drive)) || exit 0
rclone copyto -q "$pkg" "gdrive:AmaFloat/bin/amafloat-$rev.tar.gz"
((pascal)) || rclone copyto -q "gdrive:AmaFloat/bin/amafloat-$rev.tar.gz" "gdrive:AmaFloat/bin/latest.tar.gz"  # server-side copy
echo "uploaded gdrive:AmaFloat/bin/amafloat-$rev.tar.gz"
