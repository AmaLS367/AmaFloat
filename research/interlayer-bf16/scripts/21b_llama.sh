#!/usr/bin/env bash
R=/home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/results/phase21
SC=/home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts
PY=/home/ama/Coding_projects/wip/AmaFloat/.venv/bin/python
cd /home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16
for try in 1 2 3; do
  HF_HUB_DISABLE_XET=1 timeout 3600 $PY -c "
from huggingface_hub import snapshot_download
snapshot_download('unsloth/Llama-3.2-1B', local_dir='/dev/shm/p21src/llama-3.2-1b', allow_patterns=['config.json','model.safetensors'])
" >> $R/llama-3.2-1b.download.log 2>&1 && break
done
[ -s /dev/shm/p21src/llama-3.2-1b/model.safetensors ] || { echo FAIL llama-download2 >> $R/run_all.status; exit 1; }
systemd-run --user --scope -q -p MemoryMax=8G nice -n 10 $SC/21b_run_model.sh /dev/shm/p21src/llama-3.2-1b llama-3.2-1b /dev/shm/p21v1/llama-3.2-1b.amaf > $R/llama-3.2-1b.log 2>&1 \
  && echo OK llama >> $R/run_all.status || echo FAIL llama >> $R/run_all.status
$PY $SC/21c_norms_variant.py /dev/shm/p21src/llama-3.2-1b/model.safetensors $R/llama-3.2-1b.am21.enc_stats.json $R/llama-3.2-1b.norms_variant.json >> $R/llama-3.2-1b.log 2>&1
$PY $SC/21_v1_breakdown.py $R/v1/llama-3.2-1b.v1_manifest.json $R/llama-3.2-1b.am21.enc_stats.json $R/llama-3.2-1b.v1_vs_am21.json >> $R/llama-3.2-1b.log 2>&1
echo QUEUE_DONE >> $R/run_all.status
