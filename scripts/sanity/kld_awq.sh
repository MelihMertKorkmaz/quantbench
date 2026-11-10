#!/usr/bin/env bash
# KL divergence to BF16 of every AWQ model of one size, with the same tool, tokens and chunks as the GGUF quants:
# AWQ checkpoint -> plain BF16 checkpoint of the AWQ weights (awq_dequant.py) -> BF16 GGUF -> llama-perplexity.
# Temporary files go to the NTFS store and are deleted after each model.
# Usage (repo root): scripts/sanity/kld_awq.sh 7b [chunks]     -> KLD lines like check_gguf.sh
set -euo pipefail
SIZE=$1; CHUNKS=${2:-50}
cd "$(dirname "$0")/../.."
B=tools/llama.cpp/build/bin; K=work/gguf/$SIZE/kld; T=/mnt/winssd/quantbench/_kld_tmp
mountpoint -q /mnt/winssd || { echo "model store not mounted"; exit 1; }
mkdir -p "$T"
for d in models/awq/$SIZE/qwc${SIZE}-awq-*; do
  m=$(basename "$d"); m=${m#qwc${SIZE}-}
  echo "=== $m"
  rm -rf "$T/hf" "$T/model.gguf"
  .venv-awq/bin/python scripts/sanity/awq_dequant.py "$d" "$T/hf"
  .venv/bin/python tools/llama.cpp/convert_hf_to_gguf.py "$T/hf" --outtype bf16 --outfile "$T/model.gguf" >/dev/null 2>&1
  rm -rf "$T/hf"
  for base in "$K"/*.kld; do
    text=$(basename "$base" .kld); text=${text#qwc${SIZE}-BF16-}
    out=$("$B"/llama-perplexity -m "$T/model.gguf" --kl-divergence-base "$base" --kl-divergence -c 512 --chunks "$CHUNKS" -ngl auto 2>&1)
    echo "KLD $m $text | $(echo "$out" | grep -E '^Mean PPL\(base\)' | head -1 | tr -s ' ') | $(echo "$out" | grep -E '^Mean PPL\(Q\)' | head -1 | tr -s ' ') | $(echo "$out" | grep -E '^Mean +KLD' | tr -s ' ') | $(echo "$out" | grep -E '^Same top p' | tr -s ' ')"
  done
  rm -f "$T/model.gguf"
done
echo "ALL DONE"
