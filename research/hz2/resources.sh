#!/usr/bin/env bash
# Run at the repo root. Retain PTX for gemv-bench hg2 and verbose assembler logs.
set -euo pipefail
out=${1:-target/hz2-resources}
mkdir -p "$out"
compile() {
    local kernel=$1 name=$2 entry=$3
    shift 3
    nvcc -ptx -O3 -lineinfo -std=c++17 -arch=sm_86 "$@" "crates/amafloat-engine/kernels/$kernel.cu" -o "$out/$name.ptx"
    ptxas -arch=sm_86 -v --entry "$entry" "$out/$name.ptx" -o "$out/$name.cubin" 2>"$out/$name.log"
    echo "$name"
    grep -E 'spill stores|Used .*registers' "$out/$name.log"
}
for hz in hz hz2; do
    flags=(-DHZ)
    if [[ $hz = hz2 ]]; then flags+=(-DHZ2); fi
    compile mega "$hz" mega_step "${flags[@]}"
    compile mega "${hz}_anyk" mega_step "${flags[@]}" -DHZ_ANYK
    compile mega "${hz}_pk" mega_step "${flags[@]}" -DSWIGLU_PK
done
compile mega hz2_local mega_step -DHZ -DHZ2 -DHZ2_LOCAL_LUT
compile mega hz2_anyk_local mega_step -DHZ -DHZ2 -DHZ2_LOCAL_LUT -DHZ_ANYK
for alpha in hi e8; do
    flags=()
    if [[ $alpha = e8 ]]; then flags+=(-DH2E8); fi
    for lb in 8 9 10; do
        for mode in base rotate; do
            mkdir -p "$out/$mode"
            extra=()
            if [[ $mode = rotate ]]; then extra+=(-DH2_ROTATE); fi
            compile hgemv "$mode/${alpha}_$lb" hgemv2 -DH2LB="$lb" "${flags[@]}" "${extra[@]}"
        done
    done
done
