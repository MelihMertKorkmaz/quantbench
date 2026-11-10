#!/usr/bin/env bash
# Cross-check of our GGUF speed numbers with llama.cpp's own llama-bench.
# Same workload as harness.speed: prefill of 512 tokens (pp512) and 128 generated tokens after a 512-token context
# (tg128 at depth 512), 5 repetitions, all layers on the GPU, flash attention auto. Every GGUF config of the speed
# runs, one model at a time, after the GPU cools to 50 C (at most 180 s), like harness.speed.
# Usage (repo root, browser closed, powermode fixed 4500 3500 4000): scripts/llama_bench.sh
# Output: results/llama_bench/<artifact>.jsonl (llama-bench JSONL), log in logs/speed/.
set -euo pipefail
cd "$(dirname "$0")/.."
B=tools/llama.cpp/build/bin/llama-bench
OUT=results/llama_bench; mkdir -p "$OUT" logs/speed
LOG=logs/speed/llama-bench-$(date +%Y%m%d-%H%M%S).log
exec > >(tee "$LOG") 2>&1
echo "llama.cpp $(git -C tools/llama.cpp rev-parse --short HEAD), $(~/.local/bin/powermode status 2>/dev/null | tr -s ' ' | paste -sd ';')"
nvidia-smi --query-gpu=name,driver_version,power.limit,memory.used --format=csv,noheader
cool() {
  local t0=$SECONDS
  while (( $(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits) > 50 && SECONDS - t0 < 180 )); do sleep 5; done
}
# artifact and model file of every llama.cpp config, from the speed results themselves
.venv/bin/python -c "
import csv, json
for r in csv.DictReader(open('results/speed_summary.csv')):
    if r['backend'] == 'llamacpp':
        print(r['artifact'], json.load(open(f'results/speed/pass1/{r[\"artifact\"]}.json'))['config']['model_path'])" |
while read -r a m; do
  [[ -s $OUT/$a.jsonl ]] && { echo "skip $a (done)"; continue; }
  cool
  echo "=== $a  GPU $(nvidia-smi --query-gpu=temperature.gpu,power.limit --format=csv,noheader)"
  { "$B" -m "$m" -p 512 -n 0 -r 5 -ngl 99 -fa auto -o jsonl < /dev/null
    "$B" -m "$m" -p 0 -n 128 -d 512 -r 5 -ngl 99 -fa auto -o jsonl < /dev/null; } > "$OUT/$a.jsonl.tmp"
  mv "$OUT/$a.jsonl.tmp" "$OUT/$a.jsonl"
  .venv/bin/python -c "
import json, sys
for l in open('$OUT/$a.jsonl'):
    r = json.loads(l); print(f\"  {'pp' if r['n_prompt'] else 'tg'} {r['avg_ts']:8.1f} +- {r['stddev_ts']:.1f} tok/s\")"
done
echo "ALL DONE"
