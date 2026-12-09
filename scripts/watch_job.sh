#!/usr/bin/env bash
# Watch a job started with scripts/run_job.sh until it ends, failing loudly.
#
#   watch_job.sh [-i SECONDS] [-s STALE] -- PROBE...
#
# PROBE prints `run_job.sh status DIR` of the job, e.g.
#   watch_job.sh -- ssh host /work/run_job.sh status /work/job
#   watch_job.sh -- scripts/colab_sh.sh SESSION '/content/run_job.sh status /content/job'
#   watch_job.sh -- scripts/run_job.sh status out/job          (local job)
# Prints a line whenever the state changes. Exit: 0 DONE, 1 FAILED, 2 heartbeat older than
# STALE s (default 180: the job or the machine died), 3 status missing or the probe failing
# 3 times in a row. -i: seconds between probes (default 30).
set -u
interval=30; stale=180
while [ $# -gt 0 ]; do
    case $1 in
        -i) interval=$2; shift 2 ;;
        -s) stale=$2; shift 2 ;;
        --) shift; break ;;
        *) sed -n '2,13p' "$0"; exit 2 ;;
    esac
done
[ $# -ge 1 ] || { sed -n '2,13p' "$0"; exit 2; }
prev=""; fails=0
while true; do
    out=$("$@" 2>&1 | grep -E '^(RUNNING|DONE|FAILED|MISSING)' | tail -1)
    if [ -z "$out" ]; then
        fails=$((fails + 1))
        echo "$(date +%T) probe failed ($fails/3)"
        [ $fails -ge 3 ] && { echo "WATCH: probe keeps failing"; exit 3; }
        sleep "$interval"; continue
    fi
    fails=0
    state=${out%%|*}; rest=${out#*|}; age=${rest%%|*}; last=${rest#*|}
    if [ "$state" != "$prev" ]; then echo "$(date +%T) $state | $last"; prev=$state; fi
    case $state in
        DONE) exit 0 ;;
        FAILED*) echo "WATCH: job failed, last log line: $last"; exit 1 ;;
        MISSING) echo "WATCH: no status file (job never started?)"; exit 3 ;;
    esac
    if [ "$age" -gt "$stale" ] 2> /dev/null; then echo "WATCH: no heartbeat for ${age}s, last log line: $last"; exit 2; fi
    sleep "$interval"
done
