#!/usr/bin/env bash
# EXL2 sanity for all models of a size: greedy palindrome prompt + PPL (llama-perplexity procedure).
#   scripts/sanity/check_exl2.sh <size> [chunks=50]
set -euo pipefail
cd "$(dirname "$0")/../.."
SIZE=$1; N=${2:-50}
for d in models/exl2/$SIZE/qwc$SIZE-exl2-*; do
  [ -d "$d" ] || continue
  echo "=== $d"
  .venv-exl2/bin/python scripts/sanity/gen_exl2.py "$d" 2>&1 | grep -v "^ -- "
  for t in code_heldout wiki_test; do
    .venv-exl2/bin/python scripts/sanity/ppl_exl2.py "$d" data/eval_text/$t.txt "$N" 2>&1 | grep "^PPL"
  done
done
