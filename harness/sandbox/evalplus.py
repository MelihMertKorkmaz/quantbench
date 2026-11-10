"""Score samples with EvalPlus inside a locked-down Docker container. Generated code never runs on the host.

One container per (run, dataset, data version): evalplus.sanitize (tree-sitter, same lineage as Qwen's vendored
EvalPlus), then evalplus.evaluate on the raw and on the sanitized samples. The dataset file of the run (full set or
a --quick subset) is copied into the run directory and forced with HUMANEVAL_OVERRIDE_PATH / MBPP_OVERRIDE_PATH,
because evaluate requires every task of the dataset to be present.

Container limits: no network, read-only root, non-root user, no capabilities, no new privileges, memory, CPU and
process limits. Writable: the run directory, the ground-truth cache, and a tmpfs /tmp.
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

from quantize.common import ROOT

BENCH_DIR = ROOT / "data" / "benchmarks"

# Built from harness/sandbox/Dockerfile: ganler/evalplus@sha256:26b118098bef + the find_zero fix (patch_evalplus.py).
IMAGE = "quantbench/evalplus:0.4.0.dev2-qb2"
IMAGE_ID = "sha256:57f666ab7ddebb9bc253108c5ee88d7146e547ec59634ff8a2d251f346e28718"
GT_CACHE = ROOT / "work" / "evalplus_cache"   # expected outputs of the canonical solutions, per dataset hash
OVERRIDE_ENV = {"humaneval": "HUMANEVAL_OVERRIDE_PATH", "mbpp": "MBPP_OVERRIDE_PATH"}
# sanitize loads both datasets for the entry points; the one not under test comes from the pinned files.
OTHER_FILE = {"humaneval": "MbppPlus-v0.2.0.jsonl", "mbpp": "HumanEvalPlus-v0.1.10.jsonl"}
BLOCKED_STUB = "# blocked by the guard (harness/guard): not executed\n"


def check_image() -> None:
    """Refuse to score with an image other than the one we built and checked."""
    proc = subprocess.run(["docker", "image", "inspect", IMAGE, "--format", "{{.Id}}"], capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"{IMAGE} missing: docker build -t {IMAGE} harness/sandbox")
    if proc.stdout.strip() != IMAGE_ID:
        raise RuntimeError(f"{IMAGE} is {proc.stdout.strip()}, expected {IMAGE_ID}")


# Each test is capped at 4 GiB by EvalPlus itself (EVALPLUS_MAX_MEMORY_BYTES; 0.2.1 hard-codes the same), as in
# Qwen's runs. Consequence: Mbpp/255's plus input (1.66M tuples of length 77) fails even for the canonical solution.
def docker_cmd(run_dir: Path, dataset: str, parallel: int, memory: str = "12g", cpus: int = 16) -> list[str]:
    other = "mbpp" if dataset == "humaneval" else "humaneval"
    script = ("set -e; cd /work; rm -f raw_eval_results.json raw-sanitized_eval_results.json raw-sanitized.jsonl; "
              "evalplus.sanitize --samples raw.jsonl > sanitize.log 2>&1; "
              f"evalplus.evaluate {dataset} --samples raw.jsonl --parallel {parallel} > eval_raw.log 2>&1; "
              f"evalplus.evaluate {dataset} --samples raw-sanitized.jsonl --parallel {parallel} > eval_sanitized.log 2>&1")
    return ["docker", "run", "--rm", "--network", "none", "--read-only",
            "--tmpfs", "/tmp:rw,size=2g", "--memory", memory, "--memory-swap", memory, "--cpus", str(cpus),
            "--pids-limit", "2048", "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
            "--user", f"{os.getuid()}:{os.getgid()}",
            "-e", "HOME=/tmp", "-e", "XDG_CACHE_HOME=/cache", "-e", f"{OVERRIDE_ENV[dataset]}=/work/dataset.jsonl",
            "-e", f"{OVERRIDE_ENV[other]}=/data/{OTHER_FILE[dataset]}",
            "-v", f"{run_dir.resolve()}:/work", "-v", f"{GT_CACHE}:/cache", "-v", f"{BENCH_DIR}:/data:ro",
            "--entrypoint", "sh", IMAGE, "-c", script]


def write_inputs(run_dir: Path, dataset_records: list[dict], solutions: dict[str, str | None]) -> None:
    """dataset.jsonl (the tasks to score) and raw.jsonl ({task_id, solution}); None means blocked."""
    run_dir.mkdir(parents=True, exist_ok=True)
    ids = [r["task_id"] for r in dataset_records]
    if set(ids) != set(solutions):
        raise ValueError(f"solutions do not match the dataset: {sorted(set(ids) ^ set(solutions))[:5]}")
    with open(run_dir / "dataset.jsonl", "w") as f:
        for r in dataset_records:
            f.write(json.dumps(r) + "\n")
    with open(run_dir / "raw.jsonl", "w") as f:
        for tid in ids:
            sol = solutions[tid]
            f.write(json.dumps({"task_id": tid, "solution": BLOCKED_STUB if sol is None else sol}) + "\n")


def parse_results(path: Path) -> dict[str, dict]:
    """{task_id: {"base": status, "plus": status, "base_fail_tests": [...], "plus_fail_tests": [...]}}"""
    data = json.loads(path.read_text())
    out = {}
    for tid, results in data["eval"].items():
        r = results[0]  # greedy: one sample per task
        out[tid] = {"base": r["base_status"], "plus": r["plus_status"],
                    "base_fail_tests": r.get("base_fail_tests", []), "plus_fail_tests": r.get("plus_fail_tests", [])}
    return out


# 8 workers, and never while a model generates: EvalPlus time limits scale with the reference runtime, so CPU contention
# turns slow but correct solutions into timeouts. With 16 workers Mbpp/392 (3B BF16, naive recursion, n = 1e6) flipped
# between pass and fail; with 8 it passed in 4 of 4 runs at the same total time (2026-10-28).
DEFAULT_PARALLEL = 8


def score(run_dir: Path, dataset: str, dataset_records: list[dict], solutions: dict[str, str | None],
          parallel: int = DEFAULT_PARALLEL, timeout_s: int = 3600) -> dict[str, dict]:
    """Returns {"raw": {...}, "sanitized": {...}, "sanitized_code": {task_id: code}}."""
    check_image()
    write_inputs(run_dir, dataset_records, solutions)
    GT_CACHE.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(docker_cmd(run_dir, dataset, parallel), capture_output=True, text=True, timeout=timeout_s)
    if proc.returncode != 0:
        logs = " | ".join((run_dir / n).read_text()[-400:] for n in ("sanitize.log", "eval_raw.log",
                                                                       "eval_sanitized.log") if (run_dir / n).exists())
        raise RuntimeError(f"sandbox scoring failed ({proc.returncode}): {proc.stderr[-400:]} {logs}")
    sanitized = {json.loads(l)["task_id"]: json.loads(l)["solution"]
                 for l in (run_dir / "raw-sanitized.jsonl").read_text().splitlines() if l.strip()}
    return {"raw": parse_results(run_dir / "raw_eval_results.json"),
            "sanitized": parse_results(run_dir / "raw-sanitized_eval_results.json"),
            "sanitized_code": sanitized}
