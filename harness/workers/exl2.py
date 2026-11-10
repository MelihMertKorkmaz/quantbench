"""ExLlamaV2 backend (EXL2 models). Runs in .venv-exl2.

  .venv-exl2/bin/python -m harness.workers.exl2 <job.json>

quantize.exl2_patch is imported first: without it ExLlamaV2 0.3.2 runs prefill with no causal mask in this venv
(no flash-attn), and every number is wrong (docs/learn/quantization_calibration.md section 11.5).
Greedy: Settings.greedy() with repetition penalty 1.0 set explicitly (the plain Settings() default is 1.025).
Non-paged generator (paged=False), as paged attention needs flash-attn; the page table is reset before every
request so no prompt prefix is reused. TTFT = time_prefill, decode TPS from time_generate (generator timings).
"""
from __future__ import annotations

import sys

import quantize.exl2_patch  # noqa: F401  must come before any ExLlamaV2 model is built
from harness.runners.base import Runner, serve

STOP_HINT = {"stop_token": "eos", "stop_string": "stop", "max_new_tokens": "length"}


class Exl2Runner(Runner):
    name = "exl2"

    def load(self, model_path: str, options: dict) -> dict:
        import torch
        from exllamav2 import ExLlamaV2, ExLlamaV2Cache, ExLlamaV2Config, ExLlamaV2Tokenizer, __version__
        from exllamav2.generator import ExLlamaV2DynamicGenerator, ExLlamaV2Sampler

        self.torch, self.Sampler = torch, ExLlamaV2Sampler
        ctx = int(options.get("ctx", 4096))
        cfg = ExLlamaV2Config(model_path)
        cfg.max_seq_len = ctx
        self.model = ExLlamaV2(cfg)
        self.cache = ExLlamaV2Cache(self.model, max_seq_len=ctx, lazy=True)
        self.model.load_autosplit(self.cache)
        self.tokenizer = ExLlamaV2Tokenizer(cfg)
        self.generator = ExLlamaV2DynamicGenerator(model=self.model, cache=self.cache, tokenizer=self.tokenizer,
                                                   paged=False, max_batch_size=1)
        self.settings = ExLlamaV2Sampler.Settings.greedy(token_repetition_penalty=1.0)
        return {"exllamav2": __version__, "torch": torch.__version__, "ctx": ctx, "paged": False,
                "sdpa_mask_fix": quantize.exl2_patch.PATCHED}

    def generate(self, prompt_ids: list[int], max_new_tokens: int, stops: list[str], eos_ids: list[int]) -> dict:
        from exllamav2.generator import ExLlamaV2DynamicJob

        # No prompt reuse between requests (the unpaged generator would reuse the matching prefix of the last
        # prompt), so TTFT always includes the full prefill, as with llama.cpp cache_prompt=false.
        self.generator.reset_page_table()
        job = ExLlamaV2DynamicJob(input_ids=self.torch.tensor([prompt_ids], dtype=self.torch.long),
                                  max_new_tokens=max_new_tokens, gen_settings=self.settings,
                                  stop_conditions=list(eos_ids) + list(stops), decode_special_tokens=True)
        self.generator.enqueue(job)
        ids, final = [], {}
        while self.generator.num_remaining_jobs():
            for r in self.generator.iterate():
                if "token_ids" in r:
                    ids.extend(r["token_ids"][0].tolist())
                if r.get("eos"):
                    final = r
                    if "held" in r and "token_ids" in r["held"]:
                        ids.extend(r["held"]["token_ids"][0].tolist())
                    if r.get("eos_reason") == "stop_token" and r.get("stop_token") is not None:
                        ids.append(int(r["stop_token"]))
        n_new = int(final.get("new_tokens", len(ids)))
        t_gen = final.get("time_generate") or 0.0
        return {"token_ids": ids, "stop_hint": STOP_HINT.get(final.get("eos_reason")), "n_tokens": n_new,
                "text": final.get("full_completion"),
                "ttft_ms": round(final["time_prefill"] * 1000, 3) if "time_prefill" in final else None,
                "decode_tps": round((n_new - 1) / t_gen, 3) if t_gen > 0 and n_new > 1 else None}

    def unload(self) -> None:
        for attr in ("generator", "cache", "model"):
            if hasattr(self, attr):
                if attr == "model":
                    self.model.unload()
                delattr(self, attr)


if __name__ == "__main__":
    serve(Exl2Runner(), sys.argv[1])
