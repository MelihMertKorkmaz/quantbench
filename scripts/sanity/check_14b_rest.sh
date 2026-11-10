#!/usr/bin/env bash
cd /home/mekayevski/Desktop/projects/quantization
S=scripts/sanity
B=tools/llama.cpp/build/bin; G=models/gguf/14b; K=work/gguf/14b/kld/qwc14b-BF16-wiki_test-c512.kld
for m in Q4_K_M-nocal Q4_K_M-im-code_v1 Q3_K_M-nocal Q3_K_M-im-code_v1 Q2_K-nocal Q2_K-im-code_v1; do
  out=$($B/llama-perplexity -m $G/qwc14b-gguf-$m.gguf --kl-divergence-base $K --kl-divergence -c 512 --chunks 50 -ngl 99 2>&1)
  echo "WIKI KLD $m | $(echo "$out" | grep -E '^Mean PPL\(base\)' | head -1 | tr -s ' ') | $(echo "$out" | grep -E '^Mean PPL\(Q\)' | head -1 | tr -s ' ') | $(echo "$out" | grep -E '^Mean +KLD' | tr -s ' ') | $(echo "$out" | grep -E '^Same top p' | tr -s ' ')"
done
for b in 4.0 3.0; do echo "=== EXL2 $b"; .venv-exl2/bin/python $S/gen_exl2.py models/exl2/14b/qwc14b-exl2-${b}bpw-code_v1 2>&1 | grep -v -i warn | tail -12; done
echo "=== AWQ"; .venv-awq/bin/python $S/gen_awq.py models/awq/14b/qwc14b-awq-w4g128-code_v1 work/awq-gen-offload 2>&1 | grep -v -iE "warn|it/s\]|^\s*$" | tail -12
rm -rf work/awq-gen-offload
echo "ALL DONE"
