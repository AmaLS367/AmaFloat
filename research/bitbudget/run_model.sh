#!/usr/bin/env bash
# pack -> masked independent decode -> SHA-256 compare, for one safetensors file
set -euo pipefail
SRC=$1; TAG=$2; PY=/home/ama/Coding_projects/wip/AmaFloat/.venv/bin/python
cd "$(dirname "$0")"
sha256sum "$SRC" | cut -d' ' -f1 > logs/$TAG.orig.sha
AMAF_MODEL=$SRC $PY -u pack.py out/$TAG.bbcm > logs/$TAG.pack.json
bwrap --dev-bind / / --tmpfs "$(dirname "$SRC")" $PY -u unpack.py out/$TAG.bbcm > logs/$TAG.unpack.json
echo "orig $(cat logs/$TAG.orig.sha)" >> logs/$TAG.unpack.json
