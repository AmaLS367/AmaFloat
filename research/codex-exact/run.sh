#!/usr/bin/env bash
# Run from any directory. The command itself runs in research/codex-exact.
set -euo pipefail
cd -- "$(dirname -- "$0")"
mkdir -p logs work/{tmp,cache,cuda}
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
export DBUS_SESSION_BUS_ADDRESS="${DBUS_SESSION_BUS_ADDRESS:-unix:path=$XDG_RUNTIME_DIR/bus}"
export PATH="$(realpath ../../.venv/bin):/opt/cuda/bin:$PATH"
exec systemd-run --user --collect -p MemoryMax=8G -p MemorySwapMax=1G -p Nice=10 \
    --wait --pipe --working-directory="$PWD" --setenv=PATH="$PATH" \
    --setenv=TMPDIR="$PWD/work/tmp" --setenv=XDG_CACHE_HOME="$PWD/work/cache" \
    --setenv=CUDA_CACHE_PATH="$PWD/work/cuda" --setenv=CUDA_HOME=/opt/cuda \
    --setenv=PYTHONDONTWRITEBYTECODE=1 --setenv=PYTHONUNBUFFERED=1 \
    --setenv=OPENBLAS_NUM_THREADS=4 --setenv=OMP_NUM_THREADS=5 --setenv=RAYON_NUM_THREADS=6 \
    -- /usr/bin/env "$@"
