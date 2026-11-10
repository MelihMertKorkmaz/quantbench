#!/usr/bin/env bash
# A/B test of the CPU power mode for the speed runs: the same 3 configs, two passes each (forward, then reverse),
# under `powermode bench` and under `powermode fixed P E U`. Results in results/speed_ab/<mode>/, apart from the
# main speed results. powermode asks for the sudo password in this terminal.
#   scripts/speed_ab.sh [P_MHZ E_MHZ UNCORE_MHZ]      (default 4500 3500 4000)
set -eo pipefail
cd "$(dirname "$0")/.."
P=${1:-4500}; E=${2:-3500}; U=${3:-4000}
ONLY=(qwc3b-gguf-Q4_K_M-nocal qwc3b-exl2-4.0bpw-code_v1 qwc7b-gguf-Q8_0-nocal)
OUT=results/speed_ab
mkdir -p logs/speed
LOG=logs/speed/ab-$(date +%Y%m%d-%H%M%S).log
echo "A/B log: $LOG"
{
    echo "=== A: powermode bench"
    powermode bench
    nvidia-smi --query-gpu=power.limit --format=csv
    scripts/run_speed.sh --results "$OUT/bench" --only "${ONLY[@]}"
    echo "=== B: powermode fixed $P $E $U"
    powermode fixed "$P" "$E" "$U"
    nvidia-smi --query-gpu=power.limit --format=csv
    scripts/run_speed.sh --results "$OUT/fixed-$P-$E-$U" --only "${ONLY[@]}"
    echo "=== done; power mode left as:"
    powermode status
} 2>&1 | tee "$LOG"
