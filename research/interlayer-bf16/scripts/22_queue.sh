#!/usr/bin/env bash
# Phase 22 ablation queue: 4 families, quartile layers + embed.
set -u
ROOT=/home/ama/Coding_projects/wip/AmaFloat
PY=$ROOT/.venv/bin/python
SC=$ROOT/research/interlayer-bf16/scripts/22_gpu_ablation.py
EV=v1,v1L12,static,scale,anc_2_k2,anc_4_k4,chain_k4
run() { systemd-run --user --scope -q -p MemoryMax=11G nice $PY $SC --model "$1" --tag "$2" --embed-variants $EV; }
run $ROOT/models/qwen3-0.6b-base/model.safetensors qwen3-0.6b-base
run $ROOT/models/qwen2.5-0.5b/model.safetensors qwen2.5-0.5b
run $ROOT/models/qwen3.5-0.8B/model.safetensors-00001-of-00001.safetensors qwen3.5-0.8b
run $ROOT/research/interlayer-bf16/results/phase21/src/lfm3-1.7b/model.safetensors lfm3-1.7b
echo QUEUE_DONE
