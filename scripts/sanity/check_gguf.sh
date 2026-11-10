#!/usr/bin/env bash
# Sanity check of every GGUF quant of one model size: one greedy generation + KL divergence to BF16
# on each eval text that has reference logits in work/gguf/<size>/kld/.
# Usage (repo root): scripts/sanity/check_gguf.sh 7b [chunks]     -> prints a summary, details in logs/
set -euo pipefail
SIZE=$1; CHUNKS=${2:-50}
cd "$(dirname "$0")/../.."
B=tools/llama.cpp/build/bin; G=models/gguf/$SIZE; K=work/gguf/$SIZE/kld
P=$'<|im_start|>user\nWrite a Python function is_palindrome(s) that ignores case and non-alphanumeric characters. Only output code.<|im_end|>\n<|im_start|>assistant\n'
for f in "$G"/qwc${SIZE}-gguf-*.gguf; do
  m=$(basename "$f" .gguf); m=${m#qwc${SIZE}-gguf-}
  echo "=== $m"
  "$B"/llama-completion -m "$f" -p "$P" -n 160 --temp 0 -no-cnv -c 1024 -ngl 99 --no-warmup 2>/dev/null \
    | sed -n '/assistant/,$p' | tail -n +2 | head -14
  for base in "$K"/*.kld; do
    text=$(basename "$base" .kld); text=${text#qwc${SIZE}-BF16-}
    out=$("$B"/llama-perplexity -m "$f" --kl-divergence-base "$base" --kl-divergence -c 512 --chunks "$CHUNKS" -ngl 99 2>&1)
    echo "KLD $m $text | $(echo "$out" | grep -E '^Mean PPL\(base\)' | head -1 | tr -s ' ') | $(echo "$out" | grep -E '^Mean PPL\(Q\)' | head -1 | tr -s ' ') | $(echo "$out" | grep -E '^Mean +KLD' | tr -s ' ') | $(echo "$out" | grep -E '^Same top p' | tr -s ' ')"
  done
done
echo "ALL DONE"
