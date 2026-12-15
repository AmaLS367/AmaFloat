#!/bin/bash
# Reproduce the context-dependent coding study (CPU part) and aggregate it.
#   AMAF_CTX_DIR (default ~/.cache/amaf-ctx): data + results; ~3 GB of sampled tensors.
#   JOBS (default 4): parallel models, 2 BLAS threads each.
# Steps: fetch (HTTP range requests, only the sampled layers) -> shapes -> grid -> held-out -> SQL.
set -euo pipefail
T=$(cd "$(dirname "$0")" && pwd)
D=${AMAF_CTX_DIR:-$HOME/.cache/amaf-ctx}; mkdir -p "$D/data"; export AMAF_CTX_DIR=$D
PY="uv run -q --with numpy --with numba python -I"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMBA_NUM_THREADS=2
REPOS="Qwen/Qwen3.5-0.8B Qwen/Qwen3-0.6B LiquidAI/LFM3-1.7B HuggingFaceTB/SmolLM2-360M-Instruct google/gemma-4-E2B-it Nanbeige/Nanbeige4.3-3B Qwen/Qwen3-8B"
for r in $REPOS; do $PY "$T/fetch.py" "$r"; $PY "$T/meta.py" "$r"; done
$PY "$T/fetch.py" Qwen/Qwen4-35B-A3B 4; $PY "$T/meta.py" Qwen/Qwen4-35B-A3B
# Not used by the engine: vision tower, tiny hyper-connection mixers.
rm -f "$D"/data/*/model.visual.* "$D"/data/*/*hyper_connection*
cd "$D"
ls -d data/*/ | xargs -n1 basename | xargs -P "${JOBS:-4}" -I{} sh -c "nice $PY $T/ctx2.py data/{} res_{}.jsonl > log_{}.txt 2>&1"
ls -d data/*/ | xargs -n1 basename | xargs -P "${JOBS:-4}" -I{} sh -c "nice $PY $T/heldout.py data/{} ho_{}.jsonl > holog_{}.txt 2>&1"
for q in agg agg2 agg3; do duckdb -c ".read $T/$q.sql"; done
