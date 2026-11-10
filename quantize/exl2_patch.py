"""Fix the causal mask of ExLlamaV2's SDPA attention path. Runs in .venv-exl2.

  import quantize.exl2_patch  # before building any ExLlamaV2 model (convert, generate, evaluate)

Bug (exllamav2 0.3.2 and master as of 2026-10-27, exllamav2/attn.py, _attn_torch):
    if self.layer_idx in attn_params.block_diag_layers or causal:
        attn_mask_lr = attn_params.get_block_diag_mask(q_states.device)
causal defaults to True, so every prefill takes this branch. Without packed sequences
get_block_diag_mask() returns None and SDPA runs with no mask: every prompt token attends
to later tokens. The path is only used without flash-attn and xformers (our .venv-exl2).
Decoding one token at a time is not affected, prefill and the converter's forward passes are.
Fix: the block-diagonal mask only for block-diagonal layers; causal prefill then reaches
causal_lower_right(q_len, k_len), the branch the code already has.
"""
from __future__ import annotations

import inspect
import textwrap

import exllamav2.attn as attn

BUGGY = "if self.layer_idx in attn_params.block_diag_layers or causal:"
FIXED = "if self.layer_idx in attn_params.block_diag_layers:"


def apply() -> bool:
    """Patch ExLlamaV2Attention._attn_torch once; True if the buggy line was found and replaced."""
    cls = attn.ExLlamaV2Attention
    if getattr(cls._attn_torch, "_qb_patched", False):
        return True
    src = textwrap.dedent(inspect.getsource(cls._attn_torch))
    if src.count(BUGGY) != 1:
        return False  # code changed upstream: check it by hand before trusting EXL2 numbers
    namespace = {}
    exec(compile(src.replace(BUGGY, FIXED), attn.__file__, "exec"), vars(attn), namespace)
    fn = namespace["_attn_torch"]
    fn._qb_patched = True
    cls._attn_torch = fn
    return True


PATCHED = apply()
if not PATCHED:
    raise RuntimeError("quantize.exl2_patch: buggy SDPA mask line not found in exllamav2/attn.py; re-check the fix")
