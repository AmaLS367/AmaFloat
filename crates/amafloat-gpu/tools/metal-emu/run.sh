#!/bin/sh
# Check the Metal kernels on any machine: rewrite amafloat.metal as C++, run it on
# the CPU (one thread per GPU thread) and compare with the reference outputs.
# usage: tools/metal-emu/run.sh [MODEL_DIR]   (from crates/amafloat-gpu)
set -e
here=$(cd "$(dirname "$0")" && pwd)
out=${TMPDIR:-/tmp}/amafloat-metal-emu
mkdir -p "$out"
python3 "$here/msl2cpp.py" "$here/../../shaders/amafloat.metal" "$out/amafloat_metal.cpp"
cp "$here/metal_emu.h" "$out/"
${CXX:-c++} -std=c++20 -O2 -ffp-contract=off -pthread -Wall -Wno-unused-variable -I"$out" "$here/harness.cpp" -o "$out/harness"
cargo run -q --release -p amafloat-gpu --example metal_emu_cases -- "$out/cases.bin" "$@"
"$out/harness" "$out/cases.bin"
