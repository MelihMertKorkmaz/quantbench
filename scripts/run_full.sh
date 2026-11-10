#!/usr/bin/env bash
# Full accuracy runs: every enabled config of the three sizes, unattended, resumable.
#
#   scripts/run_full.sh [7b 3b 14b]        # sizes in this order (default: 7b 3b 14b, the main study first)
#
# Holds a systemd inhibitor so idle sleep and closing the lid do not suspend the laptop. Each size is one
# `harness.bench run`: a config that fails is reported and the next one runs; finished configs are skipped, so
# running the script again after a crash or Ctrl+C continues where it stopped. Log: logs/eval/full-<stamp>.log.
set -u
cd "$(dirname "$0")/.."
if [ $# -eq 0 ]; then sizes=(7b 3b 14b); else sizes=("$@"); fi
mkdir -p logs/eval
log="logs/eval/full-$(date +%Y%m%d-%H%M%S).log"
echo "log: $log"
exec systemd-inhibit --what=sleep:idle:handle-lid-switch --who=quantbench --why="full benchmark runs" \
  bash -c '
    log=$1; shift
    status=0
    for s in "$@"; do
      echo "=== $s  $(date -Is)  profile $(powerprofilesctl get)" | tee -a "$log"
      .venv/bin/python -m harness.bench run "configs/eval/qwc$s.yaml" 2>&1 | tee -a "$log"
      [ "${PIPESTATUS[0]}" -eq 0 ] || status=1
    done
    echo "=== done $(date -Is), exit $status" | tee -a "$log"
    exit $status
  ' _ "$log" "${sizes[@]}"
