"""Failure taxonomy: one label per sample, judged against the plus tests.

Order of the checks (the first that applies wins):
  passed        base and plus tests pass
  blocked       the guard denied it, so it never ran
  empty         no code, or the entry-point function is missing
  syntax        the code does not parse
  repetition    a repetition loop (same lines over and over, or a highly compressible tail)
  truncation    the model hit max_new_tokens without a loop
  timeout       EvalPlus reports a timeout
  runtime       an exception on a base input (EvalPlus: sandbox probe; BigCodeBench: the unittest error)
  wrong_output  it runs and returns wrong values on base inputs
  plus_only     base tests pass, only the extra EvalPlus+ tests fail (edge cases, performance)
"""
from __future__ import annotations

import ast
import zlib
from collections import Counter

from harness.guard.ast_filter import parse

REPEAT_MIN_COUNT = 5        # a line repeated at least this often ...
REPEAT_MIN_SHARE = 0.5      # ... covering at least this share of the non-empty lines
ZLIB_RATIO = 0.08           # or a tail that compresses below this ratio
ZLIB_MIN_CHARS = 800


def is_repetition(text: str) -> bool:
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    if lines:
        repeated = sum(c for c in Counter(lines).values() if c >= REPEAT_MIN_COUNT)
        if repeated / len(lines) >= REPEAT_MIN_SHARE:
            return True
    tail = text[len(text) // 2:].encode()
    return len(tail) >= ZLIB_MIN_CHARS // 2 and len(zlib.compress(tail, 9)) / len(tail) < ZLIB_RATIO


def defines(code: str, entry_point: str) -> bool:
    try:
        tree = parse(code)
    except (SyntaxError, ValueError):
        return f"def {entry_point}" in code
    return any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == entry_point for n in ast.walk(tree))


def parses(code: str) -> bool:
    try:
        parse(code)
        return True
    except (SyntaxError, ValueError):
        return False


def classify(*, code: str, completion: str, entry_point: str, finish_reason: str, guard_allow: bool,
             base_status: str, plus_status: str, probe: str | None = None) -> str:
    """probe: None (not probed), 'ok' (ran without exception) or an exception name from the sandbox probe."""
    if base_status == "pass" and plus_status == "pass":
        return "passed"
    if not guard_allow:
        return "blocked"
    if not code.strip() or not defines(code, entry_point):
        return "empty"
    if not parses(code):
        return "syntax"
    if finish_reason == "length":
        return "repetition" if is_repetition(completion) else "truncation"
    if base_status == "timeout" or (base_status == "pass" and plus_status == "timeout"):
        return "timeout"
    if base_status == "pass":
        return "plus_only"
    if probe not in (None, "ok", "AssertionError"):   # an assertion error is a wrong value, not a crash
        return "runtime"
    return "wrong_output"
