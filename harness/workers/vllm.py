"""vLLM backend (AWQ models: compressed-tensors W4A16 with int4 kernels). Runs in .venv-vllm.

  .venv-vllm/bin/python -m harness.workers.vllm <job.json>

generation_config="vllm": ignore the model's generation_config.json (temperature 0.7, repetition_penalty 1.1),
which recent vLLM applies by default and Qwen's 2024 run did not. Sampling is set explicitly: greedy,
penalty 1.0. One request at a time (no batching) and no prefix caching, like the other backends.
KV cache sized for one sequence of ctx tokens (kv_cache_memory_bytes), not a share of the GPU, so peak VRAM
compares with llama.cpp and ExLlamaV2. options: kv_cache_bytes, enforce_eager (default False: CUDA graphs on), ctx.
TTFT and decode TPS come from vLLM's request metrics when present; the speed benchmark measures them the
same way for every backend anyway (harness/speed.py).
"""
from __future__ import annotations

import json
import os
import sys

from harness.runners.base import Runner, serve


def kv_bytes(model_path: str, ctx: int, margin: float = 1.1) -> int:
    """KV cache for one sequence of ctx tokens: 2 * layers * kv_heads * head_dim * ctx * 2 bytes (+10%)."""
    with open(os.path.join(model_path, "config.json")) as f:
        c = json.load(f)
    head_dim = c.get("head_dim") or c["hidden_size"] // c["num_attention_heads"]
    return int(2 * c["num_hidden_layers"] * c["num_key_value_heads"] * head_dim * ctx * 2 * margin)


class VllmRunner(Runner):
    name = "vllm"

    def load(self, model_path: str, options: dict) -> dict:
        import torch
        import vllm
        from vllm import LLM, SamplingParams

        self.SamplingParams = SamplingParams
        self.ignore_eos = bool(options.get("ignore_eos"))
        ctx = int(options.get("ctx", 4096))
        kv = int(options.get("kv_cache_bytes", kv_bytes(model_path, ctx)))
        self.llm = LLM(model=model_path, max_model_len=ctx, seed=0, max_num_seqs=1, kv_cache_memory_bytes=kv,
                       enforce_eager=bool(options.get("enforce_eager", False)), generation_config="vllm",
                       enable_prefix_caching=False,
                       disable_log_stats=False)
        qcfg = self.llm.llm_engine.model_config.quantization
        return {"vllm": vllm.__version__, "torch": torch.__version__, "ctx": ctx, "quantization": qcfg,
                "kv_cache_bytes": kv,
                "enforce_eager": bool(options.get("enforce_eager", False))}

    def generate(self, prompt_ids: list[int], max_new_tokens: int, stops: list[str], eos_ids: list[int]) -> dict:
        sp = self.SamplingParams(temperature=0.0, top_p=1.0, top_k=-1, repetition_penalty=1.0,
                                 presence_penalty=0.0, frequency_penalty=0.0, max_tokens=max_new_tokens,
                                 stop=list(stops) or None, stop_token_ids=list(eos_ids) or None,
                                 ignore_eos=self.ignore_eos, skip_special_tokens=False, seed=0)
        out = self.llm.generate([{"prompt_token_ids": prompt_ids}], sp, use_tqdm=False)[0]
        comp = out.outputs[0]
        if comp.finish_reason == "length":
            hint = "length"
        elif isinstance(comp.stop_reason, str):
            hint = "stop"
        else:
            hint = "eos"
        ids = list(comp.token_ids)
        ttft = tps = None
        m = getattr(out, "metrics", None)
        if m is not None:
            first = getattr(m, "first_token_latency", None)
            ttft = round(first * 1000, 3) if first else None
            t1, t2 = getattr(m, "first_token_ts", None), getattr(m, "last_token_ts", None)
            if t1 and t2 and t2 > t1 and len(ids) > 1:
                tps = round((len(ids) - 1) / (t2 - t1), 3)
        return {"token_ids": ids, "text": comp.text, "stop_hint": hint, "n_tokens": len(ids),
                "ttft_ms": ttft, "decode_tps": tps}

    def unload(self) -> None:
        if hasattr(self, "llm"):
            del self.llm


if __name__ == "__main__":
    serve(VllmRunner(), sys.argv[1])
