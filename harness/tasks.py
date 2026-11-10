"""Benchmark tasks from the pinned EvalPlus files in data/benchmarks/ (SHA256SUMS next to them).

primary   = the versions EvalPlus 0.2.1 uses by default, which is what Qwen's published numbers use:
            HumanEval+ v0.1.9 (164 tasks), MBPP+ v0.1.0 (399 tasks). We generate on these.
secondary = the newer versions in the ganler/evalplus image: HumanEval+ v0.1.10, MBPP+ v0.2.0 (378 tasks, a
            subset with broken tasks removed). Scoring only: the generations of the primary run are rescored.
"""
from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path

from quantize.common import HF_DIRS, ROOT

BENCH_DIR = ROOT / "data" / "benchmarks"
FILES = {
    ("humaneval", "primary"): "HumanEvalPlus-v0.1.9.jsonl",
    ("humaneval", "secondary"): "HumanEvalPlus-v0.1.10.jsonl",
    ("mbpp", "primary"): "MbppPlus-v0.1.0.jsonl",
    ("mbpp", "secondary"): "MbppPlus-v0.2.0.jsonl",
}
DATASETS = ("humaneval", "mbpp")
# Same tokenizer.json for 3B, 7B and 14B (byte-identical, checked at download).
TOKENIZER = HF_DIRS["7b"] / "tokenizer.json"
EOS_IDS = (151645, 151643)  # <|im_end|>, <|endoftext|> (generation_config.json eos_token_id)


def dataset_path(dataset: str, version: str = "primary") -> Path:
    if (dataset, version) not in FILES:
        raise ValueError(f"unknown dataset/version {dataset}/{version}")
    return BENCH_DIR / FILES[(dataset, version)]


def expected_sha256(path: Path) -> str:
    for line in (path.parent / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split()
        if name == path.name:
            return digest
    raise KeyError(f"{path.name} not in SHA256SUMS")


@lru_cache(maxsize=None)
def load(dataset: str, version: str = "primary") -> tuple[dict, ...]:
    """All records of one pinned file, in file order. Fails if the file changed."""
    path = dataset_path(dataset, version)
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected_sha256(path):
        raise RuntimeError(f"{path} does not match data/benchmarks/SHA256SUMS")
    return tuple(json.loads(line) for line in data.decode().splitlines() if line.strip())


def select(dataset: str, version: str = "primary", limit: int | None = None,
           task_ids: list[str] | None = None) -> list[dict]:
    """Tasks to run: all, the first `limit` (the --quick mode), or an explicit list."""
    tasks = list(load(dataset, version))
    if task_ids is not None:
        wanted = set(task_ids)
        tasks = [t for t in tasks if t["task_id"] in wanted]
        missing = wanted - {t["task_id"] for t in tasks}
        if missing:
            raise ValueError(f"unknown task ids: {sorted(missing)[:5]}")
    return tasks[:limit] if limit else tasks


@lru_cache(maxsize=1)
def tokenizer():
    from tokenizers import Tokenizer
    return Tokenizer.from_file(str(TOKENIZER))


def encode(text: str) -> list[int]:
    """Special tokens written in the text (<|im_start|> ...) become their single ids."""
    return tokenizer().encode(text, add_special_tokens=False).ids


def decode(ids: list[int]) -> str:
    return tokenizer().decode(ids, skip_special_tokens=False)
