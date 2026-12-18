#!/usr/bin/env bash
# All large artifacts are scratch. The wrapper removes intermediate safetensors.
set -euo pipefail
cd "$(dirname "$0")"
cli="${AMAF_CLI:-../../target/release/amafloat}"
original=../../models/qwen3.5-0.8B/model.safetensors-00001-of-00001.safetensors
for id in "$@"; do
    kind=${id%-*}; mode=${id#*-}
    printf '\n=== %s ===\n' "$id"
    workdir="work/check-$id"
    mkdir -p "$workdir"
    arc="work/$id.amaf"
    python pack.py "$kind" "$mode" "$workdir/input.safetensors"
    "$cli" compress -f "$workdir/input.safetensors" "$arc"
    rm "$workdir/input.safetensors"
    stat -c '%n archive bytes=%s' "$arc"
    sha256sum "$arc"
    mounts=()
    if [[ "$kind" = grid || "$kind" = omit ]]; then
        mounts+=(--ro-bind "$PWD/lattice.py" /app/lattice.py)
    fi
    if [[ "$kind" = pilot* || "$kind" = swap* || "$kind" = grid || "$kind" = omit ]]; then
        mounts+=(--ro-bind "$PWD/dictionary.py" /app/dictionary.py --ro-bind "$PWD/work/mask.so" /app/mask.so)
    fi
    case "$kind" in
        wide|wide16|rows|columns|powers|scalar|scaler|scalerc|tuned) mounts+=(--ro-bind "$PWD/channel_inverse.py" /app/channel_inverse.py);;
    esac
    # Fresh mount & network namespace. /home and the repo are not mounted.
    bwrap --die-with-parent --unshare-all --ro-bind /usr /usr --symlink usr/bin /bin \
        --symlink usr/lib /lib64 --symlink usr/lib /lib --dev /dev --proc /proc --tmpfs /tmp \
        --ro-bind "$cli" /app/amafloat --ro-bind "$arc" /app/only.amaf \
        --ro-bind "$PWD/restore.py" /app/restore.py --ro-bind "$PWD/anchor.py" /app/anchor.py \
        "${mounts[@]}" --bind "$PWD/$workdir" /out --chdir /app \
        --clearenv --setenv PATH /usr/bin --setenv RAYON_NUM_THREADS 5 --setenv OPENBLAS_NUM_THREADS 1 \
        /bin/bash -eu -c '
        test ! -e /home
        test -z "$(ls -A /out)"
        echo "isolated app: $(ls -1 | xargs), /home absent"
        ./amafloat decompress only.amaf /out/encoded.safetensors
        python -B restore.py /out/encoded.safetensors /out/out.safetensors
        rm /out/encoded.safetensors
    '
    cmp "$original" "$workdir/out.safetensors" && echo 'cmp all bytes = 0' || exit 1
    sha256sum "$workdir/out.safetensors"
    python - "$workdir/out.safetensors" <<'PY'
import csv,sys
from model import *
m=Model(sys.argv[1]); c=list(csv.DictReader(open('logs/census.csv')))
assert list(m.names)==[t['tensor'] for t in c]
for t in c:
    assert hashlib.sha256(m[t['tensor']]).hexdigest()==t['sha256']
print('tensor SHA256 passes',len(c))
PY
    rm "$workdir/out.safetensors"; rmdir "$workdir"
done
