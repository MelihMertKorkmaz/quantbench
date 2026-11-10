#!/usr/bin/env bash
# Prompt ablation (configs/eval/prompt_ablation.yaml) with sleep and the lid switch blocked; output on screen and in a log.
set -o pipefail
cd "$(dirname "$0")/.."
LOG=logs/eval/prompt-ablation-$(date +%Y%m%d-%H%M%S).log
echo "log: $LOG"
systemd-inhibit --what=idle:sleep:handle-lid-switch --who=quantbench --why="prompt ablation run" \
  .venv/bin/python -u -m harness.bench run configs/eval/prompt_ablation.yaml 2>&1 | tee "$LOG"
