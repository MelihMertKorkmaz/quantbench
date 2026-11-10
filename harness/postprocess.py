"""From generated token ids to the code that gets scored. Pure functions, no execution.

Same rules for every backend (docs/refs/qwen_eval_protocol.md):
1. decode the generated ids (EOS ids dropped),
2. cut at the earliest stop string (backends may stop early on their own; cutting again is idempotent),
3. Qwen post-processing: tabs to 4 spaces, keep the text before the first ``` (free answers of the prompt
   ablation: the last python block instead, see last_code_block; JSON answers of the GBNF ablation: the "code"
   field, see json_answer).
Sanitizing (evalplus tree-sitter) happens in the sandbox image, because the host venv has no tree-sitter.
"""
from __future__ import annotations

import hashlib
import json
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


JSON_KEYS = ("code", "explanation")
JSON_FENCE = re.compile(r"```[ \t]*json[^\n]*\n(.*?)(?:\n?```|\Z)", re.S | re.I)


def _valid(obj) -> bool:
    """The answer schema: an object with exactly the keys code and explanation, both strings."""
    return isinstance(obj, dict) and set(obj) == set(JSON_KEYS) and all(isinstance(obj[k], str) for k in JSON_KEYS)


def _load(text: str):
    try:
        return json.loads(text)
    except ValueError:
        return None


def json_answer(completion: str) -> tuple[dict | None, str]:
    """GBNF ablation: find the JSON answer. Returns (object, how), how in
    strict    the whole completion is one valid object (what a program reading the output expects),
    fenced    a valid object inside a ```json block, with text around it,
    embedded  a valid object between the first { and the last }, with text around it,
    none      no valid object (wrong keys, wrong types, broken JSON or no JSON)."""
    text = completion.strip()
    obj = _load(text)
    if _valid(obj):
        return obj, "strict"
    for block in JSON_FENCE.findall(text):
        obj = _load(block.strip())
        if _valid(obj):
            return obj, "fenced"
    if "{" in text and "}" in text:
        obj = _load(text[text.index("{"):text.rindex("}") + 1])
        if _valid(obj):
            return obj, "embedded"
    return None, "none"


def double_escaped(code: str) -> bool:
    """A JSON answer whose code was escaped twice: the decoded string holds a literal backslash-n and no line break,
    so the code is one line and cannot run. Valid JSON, wrong content (counted, not repaired)."""
    return "\\n" in code and "\n" not in code


def json_code(completion: str, entry_point: str | None = None) -> str:
    """The code of a JSON answer ("" when there is no valid object, so a format failure scores as no code). A model
    that put a ```python block inside the string gets the block's code."""
    obj, _ = json_answer(completion)
    if obj is None:
        return ""
    code = obj["code"]
    return last_code_block(code, entry_point) if "```" in code else code.replace("\t", "    ")


def prompt_sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()
