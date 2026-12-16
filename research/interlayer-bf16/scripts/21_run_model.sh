#!/usr/bin/env bash
# Phase 21 driver for one model: ref hashes -> AmaFloat v1 (.amaf) -> AM21 encode -> AM21 standalone decode (bwrap, models masked).
set -euo pipefail
MODEL=$1
ROOT=/home/ama/Coding_projects/wip/AmaFloat
RES=$ROOT/research/interlayer-bf16/results/phase21
SC=$ROOT/research/interlayer-bf16/scripts
PY=$ROOT/.venv/bin/python
AMAF=$ROOT/target/colab/release/amafloat
SRC=$ROOT/models/$MODEL
mkdir -p "$RES/v1"
cd "$ROOT/research/interlayer-bf16"
t() { local s=$(date +%s%N); "$@"; echo "ELAPSED $(( ($(date +%s%N) - s) / 1000000 )) ms : $*"; }

echo "=== $MODEL  $(date)"; df -h /home | tail -1
t $PY $SC/21_ref_hashes.py "$SRC/model.safetensors" "$RES/$MODEL.ref_sha256.json"

echo "--- AmaFloat v1"
[ -e "$RES/v1/$MODEL.amaf" ] || t $AMAF compress "$SRC/model.safetensors" "$RES/v1/$MODEL.amaf"
$AMAF info "$RES/v1/$MODEL.amaf"
t $AMAF check "$RES/v1/$MODEL.amaf"
t $AMAF verify "$SRC/model.safetensors" "$RES/v1/$MODEL.amaf"
df -h /home | tail -1

echo "--- AM21 encode"
t $PY $SC/21_encode_archive.py --model-dir "$SRC" --out-dir "$RES"
df -h /home | tail -1

echo "--- AM21 standalone decode (models dir masked)"
t bwrap --dev-bind / / --tmpfs "$ROOT/models" $PY $SC/21_decode_verify.py \
  --archive "$RES/$MODEL.am21.bin" --ref-sha "$RES/$MODEL.ref_sha256.json" --out-json "$RES/$MODEL.am21.verified.json"
echo "=== done $MODEL $(date)"
