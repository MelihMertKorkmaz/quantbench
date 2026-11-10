"""AWQ 4-bit with llm-compressor 0.14 (AutoAWQ is archived). Runs in .venv-awq.

  .venv-awq/bin/python -m quantize.awq --size 7b --calib code_v1
  .venv-awq/bin/python -m quantize.awq --size 7b --calib code_v1 --cache-on-cpu
  .venv-awq/bin/python -m quantize.awq --size 14b --calib code_v1 --cpu-mem-gib 14   # disk offload above 14 GiB
Add --dry-run to print the configuration only.

Output is a compressed-tensors checkpoint (pack-quantized), loadable by transformers and vLLM.
It is not the old AutoAWQ "awq" format; label the runtime in the report.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys

from quantize.common import (CALIB_DIR, HF_DIRS, MODELS_DIR, ROOT, WORK_DIR, append_manifest, artifact_record,
                             check_storage, model_name, n_params_from_hf)

SCHEME = "W4A16_ASYM"     # compressed_tensors preset: int4, group 128, asymmetric (zero point), static
LEVEL = "w4g128"
SAMPLES, SEQLEN = 256, 512  # first 256 blocks of calib_awq.jsonl = first 131,072 tokens of the stream


def out_dir(size: str, calib: str):
    return MODELS_DIR / "awq" / size / model_name(size, "awq", LEVEL, calib)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--size", required=True, choices=sorted(HF_DIRS))
    ap.add_argument("--calib", required=True)
    ap.add_argument("--samples", type=int, default=SAMPLES)
    ap.add_argument("--seqlen", type=int, default=SEQLEN)
    ap.add_argument("--cpu-mem-gib", type=int,
                    help="cap CPU RAM for the weights, offload the rest to disk (implies --cache-on-cpu)")
    ap.add_argument("--cache-on-cpu", action="store_true",
                    help="keep AWQ's cached activations in RAM instead of VRAM (same result, slower)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    a.cache_on_cpu = a.cache_on_cpu or bool(a.cpu_mem_gib)

    out = out_dir(a.size, a.calib)
    offload = WORK_DIR / f"awq-offload-qwc{a.size}"
    data = CALIB_DIR / a.calib / "calib_awq.jsonl"
    plan = {"model": str(HF_DIRS[a.size]), "out": str(out), "scheme": SCHEME, "ignore": ["lm_head"],
            "awq": {"duo_scaling": True, "n_grid": 20, "cache_on_cpu": a.cache_on_cpu}, "data": str(data), "samples": a.samples,
            "seqlen": a.seqlen, "shuffle": False, "cpu_mem_gib": a.cpu_mem_gib,
            "offload_dir": str(offload) if a.cpu_mem_gib else None}
    print("AWQ job: " + json.dumps(plan, indent=2))
    if a.dry_run:
        return
    check_storage()
    if (out / "config.json").exists() and not a.force:
        print(f"skip (exists): {out.relative_to(ROOT)}")
        return

    import torch  # heavy imports only for a real run
    from datasets import load_dataset
    from llmcompressor import oneshot
    from llmcompressor.modifiers.quantization import QuantizationModifier
    from llmcompressor.modifiers.transform.awq import AWQModifier
    from transformers import AutoModelForCausalLM, AutoTokenizer

    load_kwargs = {"dtype": "auto"}
    if a.cpu_mem_gib:
        # Accelerate places what does not fit in RAM on disk; llm-compressor converts this to its own offloading.
        load_kwargs.update(device_map="auto", max_memory={"cpu": f"{a.cpu_mem_gib}GiB"}, offload_folder=str(offload))
    model = AutoModelForCausalLM.from_pretrained(HF_DIRS[a.size], **load_kwargs)
    tok = AutoTokenizer.from_pretrained(HF_DIRS[a.size])
    ds = load_dataset("json", data_files=str(data), split="train").select(range(a.samples))

    # Cached layer inputs (down_proj: 256 x 512 x intermediate BF16 = 3.6 GB for 14B, 5.0 GB for 7B) do not fit
    # next to the layer on a 12 GB GPU; offloading them changes where tensors live, not the result.
    awq_kwargs = {"offload_device": torch.device("cpu")} if a.cache_on_cpu else {}
    recipe = [AWQModifier(duo_scaling=True, **awq_kwargs),
              QuantizationModifier(targets=["Linear"], scheme=SCHEME, ignore=["lm_head"])]
    oneshot(model=model, tokenizer=tok, dataset=ds, recipe=recipe, text_column="text",
            max_seq_length=a.seqlen, num_calibration_samples=a.samples, shuffle_calibration_samples=False)

    model.save_pretrained(out, save_compressed=True)
    tok.save_pretrained(out)
    peak = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else None
    append_manifest(artifact_record(out.name, out, n_params_from_hf(HF_DIRS[a.size]), [sys.executable, *sys.argv],
                                    "llmcompressor", format="awq", size=a.size, level=LEVEL, calib=a.calib,
                                    scheme=SCHEME, samples=a.samples, seqlen=a.seqlen, cache_on_cpu=a.cache_on_cpu,
                                    peak_cuda_gib=round(peak, 2) if peak else None))
    shutil.rmtree(offload, ignore_errors=True)


if __name__ == "__main__":
    main()
