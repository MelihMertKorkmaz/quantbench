"""Perplexity of an EXL2 model, computed like llama-perplexity, so it compares with the GGUF numbers.

  .venv-exl2/bin/python scripts/sanity/ppl_exl2.py <exl2_dir> <text> [chunks=50]

Same procedure as llama-perplexity -c 512: tokenize the whole text (no BOS), cut into 512-token
chunks, score only the second half of each chunk (tokens 256..511), first `chunks` chunks.
"""
import math
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import quantize.exl2_patch  # noqa: F401  causal mask fix for the SDPA path (no flash-attn here)
from exllamav2 import ExLlamaV2, ExLlamaV2Cache, ExLlamaV2Config
from tokenizers import Tokenizer

CTX = 512
d, text = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 50
cfg = ExLlamaV2Config(d)
cfg.max_seq_len = CTX
model = ExLlamaV2(cfg)
cache = ExLlamaV2Cache(model, max_seq_len=CTX, lazy=True)
model.load_autosplit(cache)
ids = Tokenizer.from_file(os.path.join(d, "tokenizer.json")).encode(open(text).read()).ids
nll, cnt = 0.0, 0
for c in range(n):
    x = torch.tensor([ids[c * CTX:(c + 1) * CTX]])
    cache.current_seq_len = 0
    logits = model.forward(x, cache, last_id_only=False).float()[0].cpu()
    lp = torch.log_softmax(logits[CTX // 2 - 1:CTX - 1], -1)
    tgt = x[0, CTX // 2:]
    nll -= lp.gather(1, tgt[:, None]).sum().item()
    cnt += len(tgt)
print(f"PPL {os.path.basename(d.rstrip('/'))} {os.path.basename(text)} {math.exp(nll / cnt):.4f} ({n} chunks, {cnt} tokens)")
