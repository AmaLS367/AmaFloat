#!/bin/bash
# Real GEMV benchmark of block-context Huffman (hgemv_cb) vs hgemv vs BF16 on the sampled
# mid-layer tensors (needs reproduce.sh's data and a CUDA GPU).
#   hi  : high-byte codes, default MINB=3
#   e8  : full-exponent codes, MINB=2 (spills at 80 registers)
#   hi_m2: hi with MINB=2, e8's like-for-like baseline
set -euo pipefail
R=$(cd "$(dirname "$0")/../../.." && pwd)
D=${AMAF_CTX_DIR:-$HOME/.cache/amaf-ctx}
W=${WORK:-$D/gpu-build}; mkdir -p "$W"
K=$R/crates/amafloat-engine/kernels
CARGO_TARGET_DIR=$W/target nice -n 19 cargo build --release -j2 --manifest-path "$R/Cargo.toml" -p amafloat-engine --bin gemv-bench
build() { # dir extra-flags; one PTX per (block, books): cb{log2(B/8)}_{books rounded to 2^n}.ptx
  mkdir -p "$W/$1"
  for c in 3 5 7; do for b in 2 4 16 64; do
    nvcc -ptx -O3 -std=c++17 -arch=sm_86 $2 -DCBS=$c -DNCB=$b "$K/hgemv.cu" -o "$W/$1/cb${c}_${b}.ptx" 2>/dev/null &
  done; done; wait
}
build ptx ""; build ptx_e8 "-DE8 -DMINB=2"; build ptx_m2 "-DMINB=2"
cd "$D/data"
run() { # ptx-dir alpha cfg out
  for m in */; do
    m=${m%/}
    L=$(ls "$m" | grep -oP 'layers\.\K[0-9]+' | sort -n | uniq | sed -n 2p)
    echo "### $m"
    HGC_PTX_DIR=$W/$1 HGC_ALPHA=$2 HGC_CFG=$3 "$W/target/release/gemv-bench" hgc \
      $(ls "$m"/*.npy | grep -E "layers\.$L\.|embed_tokens\.weight|lm_head" | grep -v per_layer) 2>&1
  done > "$D/$4"
}
C="64:1,64:4,64:16,256:1,256:4,256:16,1024:1,1024:4,1024:16"
run ptx hi "$C" gpu_hi.txt
run ptx_e8 e8 "$C" gpu_e8.txt
run ptx_m2 hi "$C" gpu_hi_m2.txt
