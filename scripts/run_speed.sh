#!/usr/bin/env bash
# Speed runs (harness.speed): every config twice, the second pass in reverse order so no config always runs on a
# hot GPU; sleep and the lid switch blocked; output on screen and in logs/speed/. Finished configs are skipped.
#   scripts/run_speed.sh [harness.speed options, e.g. --allow-balanced --results DIR --only NAME ...]
set -o pipefail
cd "$(dirname "$0")/.."
if [[ ${1:-} != --inhibited ]]; then
    mkdir -p logs/speed
    LOG=logs/speed/speed-$(date +%Y%m%d-%H%M%S).log
    echo "log: $LOG"
    systemd-inhibit --what=idle:sleep:handle-lid-switch --who=quantbench --why="speed runs" \
        "$0" --inhibited "$@" 2>&1 | tee "$LOG"
    exit "${PIPESTATUS[0]}"
fi
shift
CONFIGS=(configs/eval/qwc3b.yaml configs/eval/qwc7b.yaml configs/eval/qwc14b.yaml)
for c in "${CONFIGS[@]}"; do
    .venv/bin/python -u -m harness.speed "$c" --pass 1 "$@" || exit 1
done
for ((i = ${#CONFIGS[@]} - 1; i >= 0; i--)); do
    .venv/bin/python -u -m harness.speed "${CONFIGS[i]}" --pass 2 --reverse "$@" || exit 1
done
