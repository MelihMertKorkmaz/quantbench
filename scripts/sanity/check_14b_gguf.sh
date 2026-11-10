#!/usr/bin/env bash
# Sanity check of the 14B GGUF quants: one greedy generation + KLD to BF16 on held-out code.
cd /home/mekayevski/Desktop/projects/quantization
B=tools/llama.cpp/build/bin; G=models/gguf/14b; K=work/gguf/14b/kld/qwc14b-BF16-code_heldout-c512.kld
P=$'<|im_start|>user\nWrite a Python function is_palindrome(s) that ignores case and non-alphanumeric characters. Only output code.<|im_end|>\n<|im_start|>assistant\n'
for m in Q4_K_M-nocal Q4_K_M-im-code_v1 Q3_K_M-nocal Q3_K_M-im-code_v1 Q2_K-nocal Q2_K-im-code_v1; do
  f=$G/qwc14b-gguf-$m.gguf
  echo "=== $m"
  $B/llama-completion -m $f -p "$P" -n 120 --temp 0 -no-cnv -c 1024 -ngl 99 --no-warmup 2>/dev/null | sed -n '/assistant/,$p' | tail -n +2 | head -12
  out=$($B/llama-perplexity -m $f --kl-divergence-base $K --kl-divergence -c 512 --chunks 50 -ngl 99 2>&1)
  echo "KLD $m | $(echo "$out" | grep -E '^Mean PPL\(Q\)' | head -1 | tr -s ' ') | $(echo "$out" | grep -E '^Mean +KLD' | tr -s ' ') | $(echo "$out" | grep -E '^Same top p' | tr -s ' ')"
done
echo "ALL DONE"
