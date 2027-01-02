#!/usr/bin/env bash
# Assemble PTX files with ptxas, to catch instructions the target lacks (nvcc -ptx accepts them).
#   scripts/ptxas_check.sh <arch, e.g. sm_60> <list of .ptx files, one per line>
# With AMAF_PTXAS_CACHE=<dir>, a PTX that passed before (same content, arch and ptxas) is skipped.
set -euo pipefail
export arch=$1 cache=${AMAF_PTXAS_CACHE:-}
list=$2
version=$(ptxas --version)
export version
if [[ -n $cache ]]; then
  mkdir -p "$cache"
  touch "$cache/.start"
fi
check() {
  local ok=
  if [[ -n $cache ]]; then
    ok=$cache/$({ printf '%s\n' "$version" "$arch"; cat "$1"; } | sha256sum | cut -c1-64).ok
    if [[ -e $ok ]]; then touch "$ok"; echo skipped; return; fi
  fi
  ptxas -arch="$arch" "$1" -o /dev/null || { echo "ptxas failed on $1" >&2; return 1; }
  [[ -z $ok ]] || touch "$ok"
  echo assembled
}
export -f check
results=$(mktemp)
trap 'rm -f "$results"' EXIT
status=0
xargs -a "$list" -d '\n' -P "$(nproc)" -I{} bash -c 'check "$1"' _ {} > "$results" || status=$?
sort "$results" | uniq -c
# Keep only the marks of this run's files.
if [[ -n $cache && $status == 0 ]]; then
  find "$cache" -name '*.ok' ! -newer "$cache/.start" -delete
fi
exit "$status"
