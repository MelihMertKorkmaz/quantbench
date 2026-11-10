"""EvalPlus: HumanEval+ and MBPP+ with Qwen's protocol (docs/refs/qwen_eval_protocol.md).

Two data versions: primary (v0.1.9 / v0.1.0, EvalPlus 0.2.1 defaults) and secondary (v0.1.10 / v0.2.0). The selection
is made on primary; secondary keeps the same task ids. Identical prompts share one generation.
The prompt protocol is qwen_eval unless a prompt-ablation config asks for another one (harness/prompts.py).
"""
from __future__ import annotations

from pathlib import Path

from harness import postprocess, prompts, tasks
from harness.benchmarks.base import Benchmark
from harness.sandbox import evalplus as sandbox
from harness.sandbox import probe as sandbox_probe


class EvalPlus(Benchmark):
    family = "evalplus"
    datasets = tasks.DATASETS
    versions = ("primary", "secondary")

    def __init__(self, protocol: str = prompts.DEFAULT) -> None:
        self.protocol = prompts.get(protocol)
        self.max_new_tokens = self.protocol.max_new_tokens
        self.stops = self.protocol.stops
        self.grammar = self.protocol.grammar_text()

    def with_protocol(self, name):
        return _with_protocol(name)

    def selection(self, dataset, limit=None, task_ids=None):
        prim = tasks.select(dataset, "primary", limit, task_ids)
        sec_ids = {t["task_id"] for t in tasks.load(dataset, "secondary")}
        keep = [t["task_id"] for t in prim if t["task_id"] in sec_ids]
        return {"primary": prim, "secondary": tasks.select(dataset, "secondary", task_ids=keep)}

    def render(self, record):
        dataset = "humaneval" if record["task_id"].startswith("HumanEval/") else "mbpp"
        return self.protocol.render(record["prompt"], dataset)

    def code(self, completion, entry_point=None):
        if self.protocol.code_rule == "last_block":
            return postprocess.last_code_block(completion, entry_point)
        if self.protocol.code_rule == "json":
            return postprocess.json_code(completion, entry_point)
        return postprocess.qwen_code(completion)

    def all_task_ids(self):
        return {t["task_id"] for ds in tasks.DATASETS for v in self.versions for t in tasks.load(ds, v)}

    def score(self, run_dir: Path, dataset, records, solutions):
        return sandbox.score(run_dir, dataset, records, solutions)

    def probe(self, run_dir, dataset, records, codes):
        return sandbox_probe.probe(run_dir, dataset, records, codes)


_variants: dict[str, EvalPlus] = {}


def _with_protocol(name: str) -> EvalPlus:
    if name not in _variants:
        _variants[name] = EvalPlus(name)
    return _variants[name]
