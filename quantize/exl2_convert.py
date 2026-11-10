"""Run ExLlamaV2's convert_exl2 with our fixes. Runs in .venv-exl2, from the repo root.

  .venv-exl2/bin/python -m quantize.exl2_convert <convert_exl2 arguments> [--qb-head-rtn]

1. Always: quantize.exl2_patch fixes the causal mask of the SDPA attention path. Without it the
   converter's forward passes (measurement, GPTQ calibration inputs, calibration perplexity) see
   bidirectional attention, because .venv-exl2 has no flash-attn (see that module).
2. --qb-head-rtn: quantize the LM head by round-to-nearest (RTN).
   convert_exl2 quantizes the head with GPTQ unless it has more than 1e9 parameters, in which case it
   already uses RTN ("every part of the buffalo", exllamav2/conversion/quantize.py). Qwen2.5-Coder-14B's head
   (152064 x 5120 = 778M) is just under that limit, and GPTQ on it needs ~12 GiB VRAM (FP32 weights, FP32
   quant buffer and error copy, plus the FP16 head), more than the 11.57 GiB of our GPU. RTN needs ~6 GiB.
   Only the head changes; all decoder layers keep GPTQ and the measured bit allocation. The head keeps the
   -hb setting (6 bpw: 15% 8-bit, 85% 6-bit groups).
"""
from __future__ import annotations

import runpy
import sys

import quantize.exl2_patch  # noqa: F401  (patches exllamav2.attn on import)
import exllamav2.conversion.quantize as q

HEAD_RTN_FLAG = "--qb-head-rtn"
_quant_lm_head = q.quant_lm_head


def quant_lm_head_rtn(job, module, hidden_states, quantizers, attn_params, rtn=False):
    print(" -- quantize.exl2_convert: LM head with RTN (GPTQ on this head does not fit in VRAM)")
    return _quant_lm_head(job, module, hidden_states, quantizers, attn_params, rtn=True)


if __name__ == "__main__":
    args = sys.argv[1:]
    if HEAD_RTN_FLAG in args:
        args.remove(HEAD_RTN_FLAG)
        # quant() looks the name up in its module globals at call time, so replacing the attribute is enough.
        q.quant_lm_head = quant_lm_head_rtn
    print(" -- quantize.exl2_convert: SDPA causal mask fix active" + (", LM head by RTN" if q.quant_lm_head is quant_lm_head_rtn else ""))
    sys.argv = ["convert_exl2", *args]
    runpy.run_module("exllamav2.conversion.convert_exl2", run_name="__main__", alter_sys=True)
