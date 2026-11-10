"""Layer-level check of an AWQ checkpoint on CPU (the 14B model cannot run in transformers here).

  .venv-awq/bin/python scripts/sanity/check_awq_layers.py [size] [calib]     # default: 14b code_v1

For the first, middle and last layer: same real input (original model, held-out code tokens) through
  (a) the original BF16 layer, (b) the AWQ layer (decompressed int4), (c) plain RTN int4 g128 asym.
Prints relative output error ||y - y_ref|| / ||y_ref||. AWQ should be small and below RTN.
"""
import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer
from transformers.models.qwen2.modeling_qwen2 import Qwen2DecoderLayer, Qwen2RotaryEmbedding
from compressed_tensors.compressors.pack_quantized.base import PackedQuantizationCompressor
from compressed_tensors.quantization import QuantizationArgs, QuantizationScheme

ROOT = Path("/home/mekayevski/Desktop/projects/quantization")
SIZE = sys.argv[1] if len(sys.argv) > 1 else "14b"
CALIB = sys.argv[2] if len(sys.argv) > 2 else "code_v1"
HF = ROOT / f"models/hf/Qwen2.5-Coder-{SIZE.upper()}-Instruct"
AWQ = ROOT / f"models/awq/{SIZE}/qwc{SIZE}-awq-w4g128-{CALIB}"
N_TOK = 256
torch.set_grad_enabled(False)

cfg = AutoConfig.from_pretrained(HF)
cfg._attn_implementation = "sdpa"
TARGETS = (0, cfg.num_hidden_layers // 2, cfg.num_hidden_layers - 1)
wmap = json.load(open(HF / "model.safetensors.index.json"))["weight_map"]


def hf_tensor(name):
    with safe_open(HF / wmap[name], "pt") as f:
        return f.get_tensor(name)


def hf_layer(i):
    pre = f"model.layers.{i}."
    return {k[len(pre):]: hf_tensor(k).float() for k in wmap if k.startswith(pre)}


awq_file = next(AWQ.glob("*.safetensors"))
qargs = json.load(open(AWQ / "config.json"))["quantization_config"]["config_groups"]["group_0"]["weights"]
scheme = QuantizationScheme(targets=["Linear"], weights=QuantizationArgs(**qargs))


def awq_layer(i):
    pre = f"model.layers.{i}."
    with safe_open(awq_file, "pt") as f:
        raw = {k[len(pre):]: f.get_tensor(k) for k in f.keys() if k.startswith(pre)}
    out, mods = {}, {k.rsplit(".", 1)[0] for k in raw if k.endswith("weight_packed")}
    for m in mods:
        sd = {k[len(m) + 1:]: v for k, v in raw.items() if k.startswith(m + ".") and k[len(m) + 1:].startswith("weight_")}
        out[m + ".weight"] = PackedQuantizationCompressor.decompress(sd, scheme)["weight"].float()
    for k, v in raw.items():
        if not any(k.startswith(m + ".weight_") for m in mods):
            out[k] = v.float()
    return out


def rtn4(w, g=128):
    r, c = w.shape
    x = w.reshape(r, c // g, g)
    lo, hi = x.amin(-1, keepdim=True), x.amax(-1, keepdim=True)
    s = (hi - lo).clamp(min=1e-8) / 15
    z = torch.round(-lo / s)
    q = torch.clamp(torch.round(x / s) + z, 0, 15)
    return ((q - z) * s).reshape(r, c)


def make_layer(i, sd):
    layer = Qwen2DecoderLayer(cfg, i).float()
    missing, unexpected = layer.load_state_dict(sd, strict=False)
    assert not missing and not unexpected, (missing, unexpected)
    return layer.eval()


tok = AutoTokenizer.from_pretrained(HF)
text = (ROOT / "data/eval_text/code_heldout.txt").read_text()
ids = tok(text, return_tensors="pt").input_ids[:, :N_TOK]
h = torch.nn.functional.embedding(ids, hf_tensor("model.embed_tokens.weight").float())
pos = torch.arange(N_TOK).unsqueeze(0)
rope = Qwen2RotaryEmbedding(cfg)(h, pos)


def run(layer, x):
    out = layer(x, attention_mask=None, position_ids=pos, position_embeddings=rope)
    return out[0] if isinstance(out, tuple) else out


def rel(a, b):
    return ((a - b).norm() / b.norm()).item()


print(f"{'layer':>5} {'AWQ rel err':>12} {'RTN rel err':>12} {'AWQ / RTN':>10}")
for i in range(max(TARGETS) + 1):
    sd = hf_layer(i)
    ref_layer = make_layer(i, sd)
    y_ref = run(ref_layer, h)
    if i in TARGETS:
        y_awq = run(make_layer(i, awq_layer(i)), h)
        rtn_sd = {k: (rtn4(v) if k.endswith("proj.weight") else v) for k, v in sd.items()}
        y_rtn = run(make_layer(i, rtn_sd), h)
        # Compare the change each layer adds (residual stream dominates the raw output).
        ea, er = rel(y_awq - h, y_ref - h), rel(y_rtn - h, y_ref - h)
        print(f"{i:>5} {ea:>12.4f} {er:>12.4f} {ea / er:>10.2f}", flush=True)
    h = y_ref
    del ref_layer, sd
