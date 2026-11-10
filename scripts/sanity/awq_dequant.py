"""Dequantize an AWQ (compressed-tensors pack-quantized) checkpoint to a plain BF16 checkpoint.

  .venv-awq/bin/python scripts/sanity/awq_dequant.py <awq_dir> <out_dir>

The output holds exactly the AWQ weights (int4 values times scales, AWQ-folded norms), so llama.cpp can read it
after convert_hf_to_gguf.py --outtype bf16, and llama-perplexity can measure its KLD against the same BF16 logits
as every GGUF quant. Streams one tensor group at a time, so 14B fits in RAM.
"""
import json
import shutil
import sys
from pathlib import Path

import torch
from compressed_tensors.compressors.pack_quantized.base import PackedQuantizationCompressor
from compressed_tensors.quantization import QuantizationScheme
from safetensors import safe_open
from safetensors.torch import save_file

SHARD_BYTES = 4 << 30

src, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
cfg = json.loads((src / "config.json").read_text())
qcfg = cfg.pop("quantization_config")
assert qcfg["format"] == "pack-quantized" and len(qcfg["config_groups"]) == 1, qcfg
scheme = QuantizationScheme(**qcfg["config_groups"]["group_0"])

files = sorted(src.glob("*.safetensors"))
handles = [safe_open(f, "pt") for f in files]
where = {k: h for h in handles for k in h.keys()}
prefixes = sorted(k[: -len(".weight_packed")] for k in where if k.endswith(".weight_packed"))
quant_keys = {f"{p}.{s}" for p in prefixes for s in ("weight_packed", "weight_scale", "weight_zero_point", "weight_shape")}

shard, size, n, index = {}, 0, 0, {}


def flush():
    global shard, size, n
    if shard:
        name = f"model-{n:05d}.safetensors"
        save_file(shard, out / name, metadata={"format": "pt"})
        index.update({k: name for k in shard})
        shard, size, n = {}, 0, n + 1


def add(name, t):
    global size
    shard[name] = t.contiguous()
    size += t.numel() * t.element_size()
    if size >= SHARD_BYTES:
        flush()


for p in prefixes:
    sd = {s: where[f"{p}.{s}"].get_tensor(f"{p}.{s}") for s in ("weight_packed", "weight_scale", "weight_zero_point",
                                                                  "weight_shape") if f"{p}.{s}" in where}
    w = PackedQuantizationCompressor.decompress(sd, scheme)["weight"]
    add(f"{p}.weight", w.to(torch.bfloat16))
for k in sorted(where):
    if k not in quant_keys:
        add(k, where[k].get_tensor(k))
flush()

(out / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": index}, indent=1))
(out / "config.json").write_text(json.dumps(cfg, indent=2))
for f in src.iterdir():
    if f.suffix != ".safetensors" and f.name not in ("config.json", "model.safetensors.index.json", "recipe.yaml"):
        shutil.copy(f, out / f.name)
print(f"dequantized {len(prefixes)} linear layers, {len(index)} tensors -> {out}")
