#!/usr/bin/env bash
# ./run.sh bash gpu_test.sh hinge 1 [64]    or    ... hinge 1 bench [12] [256]
set -eu -o pipefail
cd "$(dirname "$0")"
mode="$1"; style="$2"; variant="${3:-64}"
arc="${CX_KIND:-gpu}-$mode.amaf"
if [ "$variant" = bench ]; then
    export CX_PTX="work/kernel$style.ptx" CX_OTHER="work/$arc" CX_PAIRS="${4:-12}" CX_WARM="${CX_WARM:-160}"
    export CX_CHECK="${CX_CHECK:-0}" AMAF_HZ_STATS=1
    work/bench --model work/config --weights work/stock.amaf --hz --ignore-eos \
        --max-tokens "${5:-256}" --prompt 'Write a short program in Rust that finds the largest prime factor of a number.'
    exit
fi
# No source weights, base archive, prior outputs, project or network mounted.
# The scratch directory starts empty and is removed after comparison.
st="work/check-cuda-$mode-$style"
mkdir -p "$st"
test -z "$(ls -A "$st")"
bwrap --die-with-parent --unshare-all --ro-bind /usr /usr --symlink usr/bin /bin \
    --symlink usr/lib /lib64 --symlink usr/lib /lib --dev-bind /dev /dev --proc /proc \
    --ro-bind /sys /sys --ro-bind /opt/cuda /opt/cuda --tmpfs /tmp \
    --ro-bind "$PWD/work/bench" /app/bench --ro-bind "$PWD/work/config" /app/config \
    --ro-bind "$PWD/work/$arc" /app/only.amaf --ro-bind "$PWD/work/test$style.ptx" /app/audit.ptx \
    --bind "$PWD/$st" /out --chdir /app --clearenv --setenv PATH /usr/bin \
    --setenv HOME /tmp --setenv LD_LIBRARY_PATH /opt/cuda/lib64:/usr/lib \
    --setenv RAYON_NUM_THREADS 6 --setenv AMAF_HZ_STATS 1 \
    --setenv CX_DENSE /out/dense.bin --setenv CX_DUMP /out/embedding.bin --setenv CX_PTX /app/audit.ptx \
    /bin/bash -eu -c '
        test ! -e /home
        echo "isolated app: $(ls -1 | xargs), /home absent"
        echo "config: $(ls -1 config | xargs)"
        ./bench --model config --weights only.amaf --hz --ignore-eos --max-tokens "$0" --dump-trace /out/gpu.trace
    ' "$variant"
python gpu_check.py "$st"
sha256sum work/stock.trace "$st/gpu.trace"
cmp work/stock.trace "$st/gpu.trace"
echo "cmp stock.trace gpu.trace = 0, $variant x (token + 248320 logits)"
rm "$st/gpu.trace" "$st/embedding.bin" "$st/dense.bin"
rmdir "$st"
