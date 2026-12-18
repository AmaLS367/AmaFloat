#!/usr/bin/env bash
# One fresh process per measurement. No trace, auxiliary dump or co-resident model.
set -euo pipefail
cd "$(dirname "$0")"
export CX_POOL=1 AMAF_HZ_STATS=1
nvidia-smi --query-gpu=name,driver_version,compute_cap,memory.total,power.limit --format=csv
for pair in "$@";do
    name=${pair%:*};style=${pair#*:}
    echo "=== $name $style ==="
    unset AMAF_MEGA_PTX CX_PTX
    if [[ $style = stock* ]]; then
        if [[ $style != stock ]];then export AMAF_MEGA_PTX="work/kernel$style.ptx";fi
    else
        export CX_PTX="work/kernel$style.ptx"
    fi
    work/bench --model work/config --weights "work/$name.amaf" --hz --ignore-eos --max-tokens 128
done
