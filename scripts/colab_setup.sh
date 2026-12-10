#!/usr/bin/env bash
# On a Colab runtime: install the prebuilt binaries and fetch models.
#
#   colab_setup.sh bin TARBALL            unpack a tarball from scripts/build_colab.sh (sent with
#                                         colab upload) to /content/amafloat/bin
#   colab_setup.sh bin drive [REV]        the same from Drive: AmaFloat/bin/amafloat-REV.tar.gz
#                                         (default latest.tar.gz); needs `colab drivemount -s SESSION`
#   colab_setup.sh model NAME HF_REPO     download HF_REPO to /content/models/NAME (HF is fast from Colab)
#   colab_setup.sh model NAME drive       copy AmaFloat/models/NAME from Drive (models not on HF;
#                                         needs the Drive mount)
#
# Binaries come from scripts/build_colab.sh (built locally in Docker, CUDA 13.0, sm_75 PTX).
set -euo pipefail
drive=${AMAF_DRIVE:-/content/drive/MyDrive/AmaFloat}
need_drive() { [ -d /content/drive/MyDrive ] || { echo "Drive is not mounted: colab drivemount -s SESSION" >&2; exit 1; }; }
case "${1:-}" in
bin)
    [ $# -ge 2 ] || { sed -n '3,11p' "$0"; exit 2; }
    if [ "$2" = drive ]; then
        need_drive
        pkg="$drive/bin/${3:+amafloat-$3.tar.gz}"; [ -n "${3:-}" ] || pkg="$drive/bin/latest.tar.gz"
    else
        pkg=$2
    fi
    mkdir -p /content/amafloat/bin
    tar -C /content/amafloat/bin -xzf "$pkg"
    /content/amafloat/bin/amafloat-run --help > /dev/null
    echo "binaries in /content/amafloat/bin (from $(basename "$pkg"))"
    ;;
model)
    [ $# -eq 3 ] || { sed -n '3,11p' "$0"; exit 2; }
    dst=/content/models/$2
    mkdir -p /content/models
    if [ "$3" = drive ]; then
        need_drive
        rsync -a "$drive/models/$2/" "$dst/"
    else
        command -v hf > /dev/null || pip install -q -U huggingface_hub
        HF_XET_HIGH_PERFORMANCE=1 hf download "$3" --local-dir "$dst" > /dev/null
        rm -rf "$dst/.cache"
    fi
    echo "model in $dst ($(du -sh "$dst" | cut -f1))"
    ;;
*) sed -n '3,11p' "$0"; exit 2 ;;
esac
