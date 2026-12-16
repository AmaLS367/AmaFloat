#!/usr/bin/env bash
R=/home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/results/phase21
SC=/home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts
PY=/home/ama/Coding_projects/wip/AmaFloat/.venv/bin/python
cd /home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16
until grep -qE "(OK|FAIL) lfm3" $R/run_all.status; do sleep 30; done
systemd-run --user --scope -q -p MemoryMax=8G nice -n 10 $SC/21b_run_model.sh /dev/shm/p21src/gemma-3-1b-it gemma-3-1b-it /dev/shm/p21v1/gemma-3-1b-it.amaf > $R/gemma-3-1b-it.log 2>&1 \
  && echo OK gemma >> $R/run_all.status || echo FAIL gemma >> $R/run_all.status
rm -rf /dev/shm/p21src/gemma-3-1b-it   # temp download (source of the verified archive), frees RAM for the next model
$PY -c "
from huggingface_hub import snapshot_download
snapshot_download('unsloth/Llama-3.2-1B', local_dir='/dev/shm/p21src/llama-3.2-1b', allow_patterns=['config.json','model.safetensors'])
" > $R/llama-3.2-1b.download.log 2>&1 || { echo FAIL llama-download >> $R/run_all.status; exit 1; }
systemd-run --user --scope -q -p MemoryMax=8G nice -n 10 $SC/21b_run_model.sh /dev/shm/p21src/llama-3.2-1b llama-3.2-1b /dev/shm/p21v1/llama-3.2-1b.amaf > $R/llama-3.2-1b.log 2>&1 \
  && echo OK llama >> $R/run_all.status || echo FAIL llama >> $R/run_all.status
echo QUEUE_DONE >> $R/run_all.status
