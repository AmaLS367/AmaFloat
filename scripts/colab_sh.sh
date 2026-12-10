#!/usr/bin/env bash
# Run a shell command line on a Colab session through `colab exec` (for runtimes where
# `colab ssh` is refused) and print its stdout and stderr.
#
#   colab_sh.sh SESSION 'COMMAND LINE'
#
# Runs in /content; waits up to COLAB_SH_TIMEOUT seconds (default 1800) for the output. Only for command lines you wrote: the line goes to bash as is.
set -eu
[ $# -eq 2 ] || { sed -n '2,7p' "$0"; exit 2; }
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
printf '%s\n' "$2" > "$tmp/cmd.sh"
cat > "$tmp/run.py" << 'PY'
import subprocess, sys
r = subprocess.run(["bash", "/content/.colab_sh_cmd.sh"], capture_output=True, text=True, cwd="/content")
print(r.stdout + r.stderr, end="", flush=True)
PY
colab upload -s "$1" "$tmp/cmd.sh" /content/.colab_sh_cmd.sh < /dev/null > /dev/null 2>&1
colab exec --timeout "${COLAB_SH_TIMEOUT:-1800}" -s "$1" -f "$tmp/run.py" < /dev/null 2>&1 | grep -v '^\[colab\]'
