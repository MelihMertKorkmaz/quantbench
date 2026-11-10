"""From generated token ids to the code that gets scored. Pure functions, no execution.

Same rules for every backend (docs/refs/qwen_eval_protocol.md):
1. decode the generated ids (EOS ids dropped),
2. cut at the earliest stop string (backends may stop early on their own; cutting again is idempotent),
3. Qwen post-processing: tabs to 4 spaces, keep the text before the first ``` (free answers of the prompt
   ablation: the last python block instead, see last_code_block).
Sanitizing (evalplus tree-sitter) happens in the sandbox image, because the host venv has no tree-sitter.
"""
from __future__ import annotations

import hashlib
import re


def truncate_at_stops(text: str, stops: tuple[str, ...] | list[str]) -> tuple[str, bool]:
    """Cut at the earliest occurrence of any stop string. Returns (text, cut)."""
    cut = min((i for i in (text.find(s) for s in stops) if i >= 0), default=-1)
    return (text[:cut], True) if cut >= 0 else (text, False)


def finish_reason(cut_by_stop: bool, token_ids: list[int], eos_ids: tuple[int, ...] | list[int],
                  max_new_tokens: int) -> str:
    """stop: a stop string ended it; eos: the model ended it; length: it hit max_new_tokens (truncation)."""
    if cut_by_stop:
        return "stop"
    if token_ids and token_ids[-1] in eos_ids:
        return "eos"
    if len(token_ids) >= max_new_tokens:
        return "length"
    return "eos"  # the backend stopped by itself without reporting the EOS id


def strip_eos(token_ids: list[int], eos_ids: tuple[int, ...] | list[int]) -> list[int]:
    ids = list(token_ids)
    while ids and ids[-1] in eos_ids:
        ids.pop()
    return ids


def qwen_code(completion: str) -> str:
    """Qwen's generate.py: replace tabs, keep the part before the first code fence."""
    text = completion.replace("\t", "    ")
    return text.split("```")[0] if "```" in text else text


FENCE = re.compile(r"```[ \t]*([\w+.-]*)[^\n]*\n(.*?)(?:\n?```|\Z)", re.S)   # an unclosed last block counts too
PY_LANGS = ("", "python", "py", "python3")


def last_code_block(completion: str, entry_point: str | None = None) -> str:
    """Free answers (prompt ablation: free_zero, cot): prose and code blocks mixed. Take the last python block that
    defines the entry point, else the last python block, else Qwen's rule (an answer without an opening fence)."""
    text = completion.replace("\t", "    ")
    blocks = [code for lang, code in FENCE.findall(text) if lang.lower() in PY_LANGS]
    if not blocks:
        return qwen_code(text)
    if entry_point:
        for code in reversed(blocks):
            if re.search(rf"^\s*(async\s+)?def\s+{re.escape(entry_point)}\s*\(", code, re.M):
                return code
    return blocks[-1]


def prompt_sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()
