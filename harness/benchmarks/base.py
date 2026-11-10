"""Benchmark interface: everything that differs between benchmark families sits behind it; bench.py stays generic.

A family serves one or more scoring sets (datasets). Several scoring sets can share one generation group when they
use the same prompts (bcb_hard is a subset of bcb_full), so a task is generated once and scored in both.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from harness import postprocess
from harness.guard import opa


class Benchmark(ABC):
    family: str = "base"
    datasets: tuple[str, ...] = ()
    versions: tuple[str, ...] = ("primary",)
    scorings: tuple[str, ...] = ("sanitized", "raw")   # what score() returns besides sanitized_code
    max_new_tokens: int = 2048
    stops: tuple[str, ...] = ()
    grammar: str | None = None                          # GBNF text for constrained decoding (llama.cpp only)

    def gen_group(self, dataset: str) -> str:
        """Name of the raw generation file shared by scoring sets with identical prompts."""
        return dataset

    @abstractmethod
    def selection(self, dataset: str, limit: int | None = None,
                  task_ids: list[str] | None = None) -> dict[str, list[dict]]:
        """{data version: task records}. Records have at least task_id and entry_point."""

    @abstractmethod
    def render(self, record: dict) -> str:
        """Full prompt text, including the start of the assistant turn."""

    def code(self, completion: str, entry_point: str | None = None) -> str:
        """The part of the completion that is scored (Qwen's rule: text before the first code fence, tabs as spaces)."""
        return postprocess.qwen_code(completion)

    def with_protocol(self, name: str) -> "Benchmark":
        """This family with another prompt protocol (prompt ablation). Only EvalPlus has variants."""
        raise ValueError(f"{self.family} has no prompt variants; {name!r} applies to EvalPlus only")

    def guard(self, records: list[dict], codes: dict[str, str], benchmark_ids: set[str]) -> dict[str, dict]:
        """AST filter + OPA decision per task (the profile may depend on the family and the task)."""
        return opa.guard(codes, benchmark_ids, context={r["task_id"]: self.guard_context(r) for r in records})

    def guard_context(self, record: dict) -> dict:
        return {"benchmark": self.family}

    @abstractmethod
    def all_task_ids(self) -> set[str]:
        """Every task id of every data version (the OPA policy's benchmark set)."""

    @abstractmethod
    def score(self, run_dir: Path, dataset: str, records: list[dict], solutions: dict[str, str | None]) -> dict:
        """Sandboxed scoring. Returns {"raw": {tid: st}, "sanitized": {tid: st}, "sanitized_code": {tid: code}},
        st = {"base": pass|fail|timeout, "plus": ..., "detail": str}. Benchmarks without plus tests repeat base."""

    def probe(self, run_dir: Path, dataset: str, records: list[dict], codes: dict[str, str]) -> dict[str, str]:
        """Exception type per failing sample when the scorer does not report it ({} = not available)."""
        return {}
