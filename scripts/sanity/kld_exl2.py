"""KL divergence to BF16 of EXL2 models, computed exactly like llama-perplexity --kl-divergence.

  .venv-exl2/bin/python scripts/sanity/kld_exl2.py <base.kld> <exl2_dir> [<exl2_dir> ...]

Reads the BF16 reference written by llama-perplexity --kl-divergence-base (header "_logits_", n_ctx, n_vocab,
n_chunk, the evaluation tokens, then per chunk n_ctx-1-n_ctx/2 rows of [scale, min_log_prob, uint16 log-probs]).
Feeds the same tokens, scores the same positions (second half of each chunk) and prints a line in the same format
as scripts/sanity/check_gguf.sh, so the numbers sit in one table with the GGUF quants.
"""
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import quantize.exl2_patch  # noqa: F401  causal mask fix for the SDPA path (no flash-attn here)
from exllamav2 import ExLlamaV2, ExLlamaV2Cache, ExLlamaV2Config


def read_base(path):
    with open(path, "rb") as f:
        assert f.read(8) == b"_logits_", path
        n_ctx, n_vocab, n_chunk = np.frombuffer(f.read(12), np.uint32)
    n_ctx, n_vocab, n_chunk = int(n_ctx), int(n_vocab), int(n_chunk)
    tokens = np.memmap(path, np.int32, "r", 20, (n_chunk, n_ctx))
    nv = 2 * ((n_vocab + 1) // 2) + 4
    first = n_ctx // 2
    rows = n_ctx - 1 - first
    lp = np.memmap(path, np.uint16, "r", 20 + 4 * n_chunk * n_ctx, (n_chunk, rows, nv))
    return n_ctx, n_vocab, tokens, lp, first


def run(model_dir, base):
    n_ctx, n_vocab, tokens, lp, first = base
    cfg = ExLlamaV2Config(model_dir)
    cfg.max_seq_len = n_ctx
    model = ExLlamaV2(cfg)
    cache = ExLlamaV2Cache(model, max_seq_len=n_ctx, lazy=True)
    model.load_autosplit(cache)
    s = dict(nll=0.0, nll2=0.0, nll_base=0.0, kld=0.0, kld2=0.0, same=0, n=0)
    for c in range(tokens.shape[0]):
        x = torch.from_numpy(np.array(tokens[c], dtype=np.int64))[None]
        cache.current_seq_len = 0
        logits = model.forward(x, cache, last_id_only=False)[0, first:n_ctx - 1, :n_vocab].float().cuda()
        lq = torch.log_softmax(logits, -1)
        raw = torch.from_numpy(np.array(lp[c])).cuda()
        d = raw[:, :4].contiguous().view(torch.float32)          # [rows, 2]: scale, min_log_prob
        lb = d[:, :1] * raw[:, 4:4 + n_vocab].to(torch.int32).float() + d[:, 1:2]
        tgt = x[0, first + 1:].cuda()
        nll = -lq.gather(1, tgt[:, None])[:, 0]
        nll_base = -lb.gather(1, tgt[:, None])[:, 0]
        kld = torch.where(lb > -16, lb.exp() * (lb - lq), torch.zeros_like(lb)).sum(-1)
        s["nll"] += nll.sum().item(); s["nll2"] += (nll ** 2).sum().item()
        s["nll_base"] += nll_base.sum().item()
        s["kld"] += kld.sum().item(); s["kld2"] += (kld.double() ** 2).sum().item()
        s["same"] += (logits.argmax(-1) == lb.argmax(-1)).sum().item()
        s["n"] += len(tgt)
    model.unload()
    n = s["n"]
    kld_m = s["kld"] / n
    kld_u = math.sqrt(max(s["kld2"] / n - kld_m ** 2, 0) / (n - 1))
    p = s["same"] / n
    return (f"Mean PPL(base) : {math.exp(s['nll_base'] / n):.6f} | Mean PPL(Q) : {math.exp(s['nll'] / n):.6f} | "
            f"Mean KLD: {kld_m:.6f} ± {kld_u:.6f} | Same top p: {100 * p:.3f} ± {100 * math.sqrt(p * (1 - p) / (n - 1)):.3f} %")


base_path = sys.argv[1]
base = read_base(base_path)
text = os.path.basename(base_path)[:-4].split("-BF16-")[1]
for d in sys.argv[2:]:
    print(f"KLD {os.path.basename(d.rstrip('/'))} {text} | {run(d, base)}", flush=True)
