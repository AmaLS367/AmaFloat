#!/usr/bin/env bash
# Phase 21b driver: ref hashes -> v1 (.amaf, optional temp path) -> AM21b encode -> standalone decode (source dirs masked).
set -euo pipefail
SRC=$1; TAG=$2; V1=${3:-}
ROOT=/home/ama/Coding_projects/wip/AmaFloat
RES=$ROOT/research/interlayer-bf16/results/phase21
SC=$ROOT/research/interlayer-bf16/scripts
PY=$ROOT/.venv/bin/python
AMAF=$ROOT/target/colab/release/amafloat
cd "$ROOT/research/interlayer-bf16"
t() { local s=$(date +%s%N); "$@"; echo "ELAPSED $(( ($(date +%s%N) - s) / 1000000 )) ms : $*"; }
echo "=== $TAG  $(date)"; df -h /home /dev/shm | tail -2
t $PY $SC/21_ref_hashes.py "$SRC/model.safetensors" "$RES/$TAG.ref_sha256.json"
if [ -n "$V1" ]; then
  [ -e "$V1" ] || t $AMAF compress "$SRC/model.safetensors" "$V1"
  $AMAF info "$V1"; t $AMAF check "$V1"
  $PY -c "import os,json;json.dump({'v1_path':'$V1','v1_bytes':os.path.getsize('$V1')},open('$RES/$TAG.v1_size.json','w'))"
  $PY $SC/21_v1_breakdown.py --dump-manifest "$V1" "$RES/v1/$TAG.v1_manifest.json"
  case "$V1" in /dev/shm/p21v1/*) rm -f "$V1"; echo "removed temp $V1";; esac
fi
echo "--- AM21b encode"
t $PY $SC/21b_encode_generic.py --model-dir "$SRC" --out-dir "$RES" --tag "$TAG"
df -h /home | tail -1
echo "--- AM21 standalone decode (sources masked)"
t bwrap --dev-bind / / --tmpfs "$ROOT/models" --tmpfs "$RES/src" --tmpfs /dev/shm/p21src $PY $SC/21_decode_verify.py \
  --archive "$RES/$TAG.am21.bin" --ref-sha "$RES/$TAG.ref_sha256.json" --out-json "$RES/$TAG.am21.verified.json"
echo "=== done $TAG $(date)"
