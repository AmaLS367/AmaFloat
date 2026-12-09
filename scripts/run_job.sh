#!/usr/bin/env bash
# Run a long job (build, benchmark) detached, with a status file a watcher can trust.
#
#   run_job.sh start DIR SCRIPT [ARGS...]   detach SCRIPT; DIR gets status, heartbeat, log
#   run_job.sh status DIR                   one line: STATE|heartbeat age, s|last log line
#
# SCRIPT runs under `bash -e`: the first failing command fails the job (add `|| true` where a
# failure is expected). STATE: RUNNING[: step] | DONE | FAILED: exit N.
# `echo "RUNNING: build" > "$JOB_STATUS"` inside SCRIPT names the current step.
# Pair with scripts/watch_job.sh on the local side.
set -u
cmd=${1:-}; dir=${2:-}
[ -n "$cmd" ] && [ -n "$dir" ] || { sed -n '2,10p' "$0"; exit 2; }
case $cmd in
start)
    shift 2
    [ $# -ge 1 ] || { echo "run_job.sh: no script" >&2; exit 2; }
    mkdir -p "$dir"
    dir=$(cd "$dir" && pwd)
    echo "RUNNING" > "$dir/status"
    date +%s > "$dir/heartbeat"
    : > "$dir/log"
    setsid nohup "$0" _run "$dir" "$@" > /dev/null 2>&1 < /dev/null &
    echo "started: $dir"
    ;;
_run)
    shift 2
    ( while sleep 20; do date +%s > "$dir/heartbeat"; done ) &
    hb=$!
    JOB_STATUS="$dir/status" bash -e "$@" >> "$dir/log" 2>&1
    code=$?
    kill "$hb" 2> /dev/null
    date +%s > "$dir/heartbeat"
    if [ $code -eq 0 ]; then echo DONE > "$dir/status"; else echo "FAILED: exit $code" > "$dir/status"; fi
    ;;
status)
    if [ ! -f "$dir/status" ]; then echo "MISSING|-|"; exit 0; fi
    state=$(head -1 "$dir/status")
    age=$(( $(date +%s) - $(cat "$dir/heartbeat" 2> /dev/null || echo 0) ))
    last=$(grep -v '^\s*$' "$dir/log" 2> /dev/null | tail -1 | cut -c1-200)
    echo "$state|$age|$last"
    ;;
*) sed -n '2,10p' "$0"; exit 2 ;;
esac
