#!/usr/bin/env bash
# The engine's CUDA tests that a change can break, one binary at a time.
#   scripts/gpu_tests.sh            what the changes since origin/master touch, uncommitted ones included;
#                                   for code that all models share, a quick set: each engine mode once
#   scripts/gpu_tests.sh --since=<ref>  the same for the changes since <ref>
#   scripts/gpu_tests.sh --all      every suite, slow tests too (several minutes): before a release
#   scripts/gpu_tests.sh --list     only print what would run
#   scripts/gpu_tests.sh kvz lanes  all of these suites (tests/<name>_cuda.rs)
# Tests share one GPU, and the megakernel spins on it: cargo's default of a test per CPU core made
# lanes_cuda take 319 s instead of 37 s. So two at a time (AMAF_GPU_TEST_THREADS).
# Each suite has AMAF_GPU_TEST_LIMIT seconds (60; --all: 600), and one that needs more fails.
set -euo pipefail
cd "$(dirname "$0")/.."
export AMAF_PTX_CACHE="${AMAF_PTX_CACHE-${XDG_CACHE_HOME:-$HOME/.cache}/amaf-ptx}"
all=0 list=0 since=origin/master names=()
for a in "$@"; do
  case $a in
    --all) all=1 ;;
    --list) list=1 ;;
    --since=?*) since=${a#*=} ;;
    -*) echo "unknown option $a" >&2; exit 2 ;;
    *) names+=("$a") ;;
  esac
done

# Suite -> test filters ("" = all of its tests).
declare -A run=()
add() { local x; for x in "$@"; do run[$x]=""; done; }
tests=crates/amafloat-engine/tests
every() { local f; for f in "$tests"/*_cuda.rs; do f=${f##*/}; add "${f%_cuda.rs}"; done; }
some() {
  [[ -v run[$1] && -z ${run[$1]} ]] && return
  local x; for x in $2; do [[ " ${run[$1]:-} " == *" $x "* ]] || run[$1]="${run[$1]:+${run[$1]} }$x"; done
}
# Qwen4's own code: of the lanes only its test.
qwen4() { add ssd_experts expert_cache head_host embed_host; some lanes qwen4_lanes; }
# Code that all models share. Left out: dflash, offload, ring, overlay (run for their own files), and
# bit-split but for two models (Dory takes 40 s there).
quick() {
  add assistant cachez dflash_targets expert_cache kvz ssd_experts variant
  some lanes "lanes_ dory_lanes qwen4_lanes"
  some bitsplit "same_tokens_qwen3 same_tokens_lfm3"
}
slow=0
if ((all)); then
  every; slow=1
elif ((${#names[@]})); then
  add "${names[@]}"; slow=1
else
  base=$(git merge-base HEAD "$since")
  files=$({ git diff --name-only --no-renames "$base"; git ls-files --others --exclude-standard; } | sort -u)
  while IFS= read -r f; do
    case $f in
      "$tests"/*_cuda.rs) f=${f##*/}; add "${f%_cuda.rs}" ;;
      "$tests"/common/*) quick ;;
      "$tests"/*) ;;
      */kernels/q4.cuh | */src/fast_q4* | */src/ssd* | */src/qwen4*) qwen4 ;;
      */kernels/dory* | */src/fast/dory*) add dory; some lanes dory; some bitsplit dory; slow=1 ;;
      */src/dflash* | */src/fast/draft*) add dflash dflash_targets ;;
      *bitsplit*) some bitsplit "same_tokens at_most runs_to refuses" ;;
      */src/assist*) add assistant ;;
      *offload*) add offload ;;
      *overlay* | crates/amafloat-mods/*) add overlay ;;
      */kernels/kvz.cuh | */src/kvz.rs | */src/fast/kv.rs) add kvz cachez ring; some lanes lanes_ ;;
      */src/vk* | */src/bin/* | */kernels/*.comp | *.md) ;;
      crates/amafloat-engine/* | crates/amafloat-core/*) quick ;;
    esac
  done <<<"$files"
fi
((${#run[@]})) || { echo "no CUDA tests for these changes"; exit 0; }
mapfile -t suites < <(printf '%s\n' "${!run[@]}" | sort)
for s in "${suites[@]}"; do
  [[ -f $tests/${s}_cuda.rs ]] || { echo "no suite $s" >&2; exit 2; }
done
if ((list)); then
  for s in "${suites[@]}"; do echo "$s ${run[$s]}"; done
  exit 0
fi

# Build first, all at once: nothing compiles while the GPU is measured.
log=$(mktemp); trap 'rm -f "$log"' EXIT
args=(); for s in "${suites[@]}"; do args+=(--test "${s}_cuda"); done
cargo test --profile fasttest -p amafloat-engine --features cuda "${args[@]}" --no-run 2>&1 | tee "$log" | { grep -E '^(warning|error)|Finished' || true; }

limit=${AMAF_GPU_TEST_LIMIT:-$( ((all)) && echo 600 || echo 60)} bad=0 t0=$SECONDS
for s in "${suites[@]}"; do
  bin=$(sed -n "s#.*Executable tests/${s}_cuda.rs (\(.*\))\$#\1#p" "$log" | tail -1)
  [[ -n $bin ]] || { echo "FAILED $s: no binary"; bad=1; continue; }
  skip=(); ((slow)) || skip=(--skip bit_split_dory --skip same_tokens_dory)
  out=$(mktemp) t=$SECONDS r=0
  (root=$PWD; cd crates/amafloat-engine; [[ $bin == /* ]] || bin=$root/$bin
    read -ra filters <<<"${run[$s]}"; timeout "$limit" "$bin" "${filters[@]}" "${skip[@]}" --test-threads="${AMAF_GPU_TEST_THREADS:-2}") >"$out" 2>&1 || r=$?
  n=$(sed -n 's/^test result: .* \([0-9]*\) passed.*/\1/p' "$out" | tail -1)
  # (A filter that matches nothing is not a pass.)
  if ((r == 0 && ${n:-0} > 0)); then
    echo "ok     $s ($n tests, $((SECONDS - t)) s)"
  else
    bad=1
    if ((r == 124)); then echo "FAILED $s: over $limit s"; else echo "FAILED $s (exit $r, ${n:-0} passed)"; fi
    tail -40 "$out"
  fi
  rm -f "$out"
done
echo "GPU tests: $((SECONDS - t0)) s"
exit "$bad"
