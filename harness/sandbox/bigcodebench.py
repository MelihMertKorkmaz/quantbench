"""Score BigCodeBench samples with Qwen's own scorer inside the official BigCodeBench image (pinned by digest).

Flow in one container: Qwen's sanitize.py --calibrate writes samples-sanitized-calibrated.jsonl, then Qwen's
evaluate.py --no-gt (unchanged, started through bcb_evaluate.py so its watchdog thread does not delay the exit) scores it (calibration happens there: code_prompt + "    pass" is prepended to each solution, so
the starter imports are present). The scorer comes from third_party/qwen_bigcodebench (scripts/fetch_third_party.py),
mounted read-only. The task file of this run (all tasks, or a --quick subset) is bind-mounted over Qwen's data file,
because evaluate.py requires every task of the subset to be present.
Same limits as the EvalPlus sandbox: no network, read-only root, non-root, no capabilities, tmpfs /tmp.
NLTK corpora the tasks would download are mounted read-only (third_party/nltk_data, pinned by SHA256).
Tasks that need the network fail here for every config alike (see the canonical gate).
"""
from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

from harness.benchmarks import bigcodebench as bcb
from harness.sandbox.evalplus import BLOCKED_STUB
from quantize.common import ROOT

IMAGE = "bigcodebench/bigcodebench-evaluate@sha256:94d961450ac2dd2e60301738353cb3b5a304451f7ffc51a79c8ef80b114135fb"
SCORER = ROOT / "third_party" / "qwen_bigcodebench"
NLTK_DATA = ROOT / "third_party" / "nltk_data"      # 5 pinned packages, read-only at a path NLTK 3.8 searches
WRAPPER = Path(__file__).with_name("bcb_evaluate.py")   # runs Qwen's evaluate.py with a daemon watchdog thread
SUBSET = {"bcb_full": "full", "bcb_hard": "hard"}
DEFAULT_PARALLEL = 8
EXC_RE = re.compile(r"^([A-Za-z_][\w.]*(?:Error|Exception|Exit|Interrupt|Warning))\b", re.M)


def check_scorer() -> None:
    if not (SCORER / "evaluate.py").exists() or not (NLTK_DATA / "corpora" / "stopwords").is_dir():
        raise RuntimeError("Qwen's BigCodeBench scorer or the NLTK data is missing: "
                           "run .venv/bin/python scripts/fetch_third_party.py")


def docker_cmd(run_dir: Path, dataset: str, parallel: int = DEFAULT_PARALLEL, memory: str = "16g",
               cpus: int = 16) -> list[str]:
    subset = SUBSET[dataset]
    script = ("set -e; cd /qb; rm -f /work/samples-sanitized-calibrated*; "
              "python3 sanitize.py --samples /work/samples.jsonl --calibrate > /work/sanitize.log 2>&1; "
              f"python3 /opt/qb/bcb_evaluate.py --split instruct --subset {subset} --no-gt --parallel {parallel} "
              "--samples /work/samples-sanitized-calibrated.jsonl > /work/evaluate.log 2>&1")
    return ["docker", "run", "--rm", "--network", "none", "--read-only",
            "--tmpfs", "/tmp:rw,exec,size=4g", "--memory", memory, "--memory-swap", memory, "--cpus", str(cpus),
            "--pids-limit", "4096", "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
            "--user", f"{os.getuid()}:{os.getgid()}", "-e", "HOME=/tmp", "-e", "MPLCONFIGDIR=/tmp/mpl",
            "-e", "PYTHONDONTWRITEBYTECODE=1",
            "-v", f"{SCORER}:/qb:ro", "-v", f"{WRAPPER}:/opt/qb/bcb_evaluate.py:ro", "-v", f"{run_dir.resolve()}:/work", "-v", f"{NLTK_DATA}:/usr/share/nltk_data:ro",
            "-v", f"{(run_dir / 'tasks.json').resolve()}:/qb/data/bigcodebench_{subset}.json:ro",
            "--workdir", "/qb", "--entrypoint", "sh", IMAGE, "-c", script]


def write_inputs(run_dir: Path, dataset: str, records: list[dict], solutions: dict[str, str | None]) -> None:
    """tasks.json (the original v0.1.0_hf records of this run) and samples.jsonl; None = blocked by the guard."""
    run_dir.mkdir(parents=True, exist_ok=True)
    ids = [r["task_id"] for r in records]
    if set(ids) != set(solutions):
        raise ValueError(f"solutions do not match the tasks: {sorted(set(ids) ^ set(solutions))[:5]}")
    raw = json.loads((bcb.tasks.BENCH_DIR / bcb.FILES[dataset]).read_text())
    (run_dir / "tasks.json").write_text(json.dumps({t: raw[t] for t in ids}))
    with open(run_dir / "samples.jsonl", "w") as f:
        for t in ids:
            f.write(json.dumps({"task_id": t, "solution": BLOCKED_STUB if solutions[t] is None else solutions[t]}) + "\n")


def exception_name(details) -> str:
    """First exception type in the unittest tracebacks; AssertionError means a wrong value.
    Key "ALL": the test file itself did not run (an error while loading the answer, or a resource limit); the
    scorer keeps only str(e) there, often without the type (NameError: "name 'np' is not defined"; MemoryError:
    ""), so it is reported as ModuleError: a crash, not a wrong value."""
    text = "\n".join(str(v) for v in (details.values() if isinstance(details, dict) else details or []))
    m = EXC_RE.findall(text)
    if m:
        return m[-1].split(".")[-1]
    return "ModuleError" if isinstance(details, dict) and "ALL" in details else ""


def results_path(run_dir: Path, dataset: str) -> Path:
    """The scorer's own result file (per test case tracebacks) of one run."""
    extra = "" if SUBSET[dataset] == "full" else f"{SUBSET[dataset]}_"
    return run_dir / f"samples-sanitized-calibrated_{extra}eval_results.json"


def parse_results(path: Path) -> tuple[dict, dict]:
    data = json.loads(path.read_text())
    status, code = {}, {}
    for tid, results in data["eval"].items():
        r = results[0]
        st = r["status"]
        status[tid] = {"base": st, "plus": st, "detail": "" if st == "pass" else exception_name(r.get("details"))}
        code[tid] = r.get("solution", "")
    return status, code


def score(run_dir: Path, dataset: str, records: list[dict], solutions: dict[str, str | None],
          parallel: int = DEFAULT_PARALLEL, timeout_s: int = 7200) -> dict:
    check_scorer()
    write_inputs(run_dir, dataset, records, solutions)
    proc = subprocess.run(docker_cmd(run_dir, dataset, parallel), capture_output=True, text=True, timeout=timeout_s)
    if proc.returncode != 0:
        logs = " | ".join((run_dir / n).read_text()[-600:] for n in ("sanitize.log", "evaluate.log")
                          if (run_dir / n).exists())
        raise RuntimeError(f"BigCodeBench scoring failed ({proc.returncode}): {proc.stderr[-400:]} {logs}")
    status, code = parse_results(results_path(run_dir, dataset))
    return {"sanitized": status, "sanitized_code": code}
