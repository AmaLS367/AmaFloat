#!/usr/bin/env bash
# On a Colab runtime with Google Drive mounted (`colab drivemount -s SESSION`, at /content/drive):
# install the prebuilt binaries and fetch models through Drive.
#
#   colab_setup.sh bin [REV]              unpack AmaFloat/bin/amafloat-REV.tar.gz (default latest)
#                                         to /content/amafloat/bin
#   colab_setup.sh model NAME HF_REPO     copy AmaFloat/models/NAME to /content/models/NAME; the first
#                                         time, download HF_REPO into Drive first (once per model)
#
# Binaries come from scripts/build_colab.sh (built locally in Docker, CUDA 13.0, sm_75 PTX).
set -euo pipefail
drive=${AMAF_DRIVE:-/content/drive/MyDrive/AmaFloat}
[ -d /content/drive/MyDrive ] || { echo "Drive is not mounted: colab drivemount -s SESSION" >&2; exit 1; }
case "${1:-}" in
bin)
    pkg="$drive/bin/${2:+amafloat-$2.tar.gz}"; [ -n "${2:-}" ] || pkg="$drive/bin/latest.tar.gz"
    mkdir -p /content/amafloat/bin
    tar -C /content/amafloat/bin -xzf "$pkg"
    /content/amafloat/bin/amafloat-run --help > /dev/null
    echo "binaries in /content/amafloat/bin (from $(basename "$pkg"))"
    ;;
model)
    [ $# -eq 3 ] || { sed -n '5,9p' "$0"; exit 2; }
    src="$drive/models/$2"
    if [ ! -f "$src/.complete" ]; then
        command -v hf > /dev/null || pip install -q -U huggingface_hub
        hf download "$3" --local-dir "$src"
        rm -rf "$src/.cache"
        touch "$src/.complete"
    fi
    mkdir -p /content/models
    rsync -a --info=progress2 "$src/" "/content/models/$2/"
    echo "model in /content/models/$2"
    ;;
*) sed -n '5,9p' "$0"; exit 2 ;;
esac
