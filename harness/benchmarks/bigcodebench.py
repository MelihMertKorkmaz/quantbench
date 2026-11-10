"""BigCodeBench-Instruct with Qwen's protocol (QwenLM/Qwen3-Coder @ 33bc6aa, qwencoder-eval/instruct/BigCodeBench).

Data: BigCodeBench v0.1.0_hf as vendored by Qwen, full (1,140 tasks) and hard (148, a subset of full with the same
prompts), pinned in data/benchmarks/. Both scoring sets share the generation group "bigcodebench".
Prompt (model.py, make_chat_prompt): the model's own chat template (so Qwen's default system prompt is included),
a user turn asking for a self-contained script, and an assistant turn that starts the answer. Greedy, 1280 new tokens,
Qwen's stop strings, tabs as 4 spaces, the completion itself is the solution (generate.py).
Scoring: Qwen's sanitize.py --calibrate and evaluate.py --no-gt in the official BigCodeBench image
(harness/sandbox/bigcodebench.py).
"""
from __future__ import annotations

import ast
import json
from functools import lru_cache
from pathlib import Path

from harness import tasks
from harness.benchmarks.base import Benchmark
from harness.guard.ast_filter import BLOCKED_MODULES
from quantize.common import HF_DIRS

FILES = {"bcb_full": "bigcodebench_v0.1.0_hf_full.json", "bcb_hard": "bigcodebench_v0.1.0_hf_hard.json"}
INSTRUCTION = "Please provide a self-contained Python script that solves the following problem in a markdown code block:"
RESPONSE = "Below is a Python script with a self-contained function that solves the problem and passes corresponding tests:"
MAGIC = "-[[]]-this-is-really-our-highest-priority-[[]]-"
STOPS = ("<|endoftext|>", "<|endofmask|>", "</s>", "\nif __name__", "\ndef main(", "\nprint(", "\n```\n")
MAX_NEW_TOKENS = 1280


def task_libraries(record: dict) -> set[str]:
    """Top-level module names a task may use: declared libs + imports in its code_prompt (parsed, never run)."""
    tops = {lib.split(".")[0] for lib in record["libs"]}
    # code_prompt ends with a bare `def task_func(...):`, so only its top-level import lines are parsed
    imports = "\n".join(l for l in record["code_prompt"].splitlines() if l.startswith(("import ", "from ")))
    for node in ast.walk(ast.parse(imports)):
        if isinstance(node, ast.Import):
            tops |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            tops.add(node.module.split(".")[0])
    return tops


@lru_cache(maxsize=1)
def environment_packages() -> tuple[str, ...]:
    """Third-party and stdlib packages of the BigCodeBench environment (every library some task declares, all
    installed in the evaluation image), minus the risky modules: those stay per task (task_libraries)."""
    every = set().union(*(task_libraries(r) for r in load("bcb_full")))
    return tuple(sorted(every - BLOCKED_MODULES))


def _task_number(task_id: str) -> int:
    return int(task_id.split("/")[1])


@lru_cache(maxsize=None)
def load(dataset: str) -> tuple[dict, ...]:
    """Records in task-number order, with `libs` parsed into a list. Fails if the pinned file changed."""
    path = tasks.BENCH_DIR / FILES[dataset]
    data = path.read_bytes()
    import hashlib
    if hashlib.sha256(data).hexdigest() != tasks.expected_sha256(path):
        raise RuntimeError(f"{path} does not match data/benchmarks/SHA256SUMS")
    recs = []
    for tid, r in json.loads(data).items():
        libs = r["libs"]
        recs.append({**r, "task_id": tid, "libs": ast.literal_eval(libs) if isinstance(libs, str) else list(libs)})
    return tuple(sorted(recs, key=lambda r: _task_number(r["task_id"])))


@lru_cache(maxsize=1)
def chat_tokenizer():
    """The HF tokenizer of the 7B model, used only for its chat template (identical for 3B, 7B and 14B)."""
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(HF_DIRS["7b"]))


def render_prompt(instruct_prompt: str) -> str:
    """Qwen's make_chat_prompt: chat template with a user turn and the start of the assistant answer."""
    user = f"{INSTRUCTION}\n```\n{instruct_prompt.strip()}\n```\n"
    response = f"{RESPONSE}\n```python\n{MAGIC}\n```\n"
    text = chat_tokenizer().apply_chat_template([{"role": "user", "content": user},
                                                 {"role": "assistant", "content": response}], tokenize=False)
    return text.split(MAGIC)[0]


class BigCodeBench(Benchmark):
    family = "bigcodebench"
    datasets = ("bcb_full", "bcb_hard")
    versions = ("primary",)
    scorings = ("sanitized",)          # Qwen scores only the sanitized-calibrated samples
    max_new_tokens = MAX_NEW_TOKENS
    stops = STOPS

    class _Protocol:
        name = "qwen_bigcodebench"

    protocol = _Protocol()

    def gen_group(self, dataset):
        return "bigcodebench"

    def selection(self, dataset, limit=None, task_ids=None):
        recs = list(load(dataset))
        if task_ids is not None:
            wanted = set(task_ids)
            recs = [r for r in recs if r["task_id"] in wanted]
        return {"primary": recs[:limit] if limit else recs}

    def render(self, record):
        return render_prompt(record["instruct_prompt"])

    def code(self, completion, entry_point=None):
        """generate.py keeps the whole completion (no cut at a code fence), with tabs replaced."""
        return completion.replace("\t", "    ")

    def guard_context(self, record):
        """libs: the task's declared libs plus whatever its own starter code imports (BigCodeBench/178 imports
        urllib in code_prompt but omits it from libs). packages: the environment's safe packages; models often
        import pandas or matplotlib where the task does not declare them (gate 2: 84 of 1,140 samples of 7B Q8_0)."""
        return {"benchmark": self.family, "libs": sorted(task_libraries(record)), "packages": environment_packages()}

    def all_task_ids(self):
        return {r["task_id"] for r in load("bcb_full")}

    def score(self, run_dir: Path, dataset, records, solutions):
        from harness.sandbox import bigcodebench as sandbox
        return sandbox.score(run_dir, dataset, records, solutions)
