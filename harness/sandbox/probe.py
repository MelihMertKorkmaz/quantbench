"""Host side of the probe: sends failing solutions into the sandbox container and reads the exception types back.

Same container limits as the scoring run (harness/sandbox/evalplus.py). probe_runner.py is mounted read-only.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

from harness.sandbox import evalplus as sandbox

RUNNER_DIR = Path(__file__).resolve().parent


def probe(run_dir: Path, dataset: str, records: list[dict], solutions: dict[str, str],
          timeout_s: int = 1800) -> dict[str, str]:
    """{task_id: "ok" | exception type name} for the given solutions (an empty dict needs no container)."""
    if not solutions:
        return {}
    recs = {r["task_id"]: r for r in records}
    with open(run_dir / "probe_in.jsonl", "w") as f:
        for tid, code in solutions.items():
            f.write(json.dumps({"task_id": tid, "code": code, "entry_point": recs[tid]["entry_point"],
                                "inputs": recs[tid]["base_input"]}) + "\n")
    cmd = sandbox.docker_cmd(run_dir, dataset, parallel=1)
    i = cmd.index("--entrypoint")
    cmd[i:i] = ["-v", f"{RUNNER_DIR}:/qb:ro"]
    cmd[-1] = "python /qb/probe_runner.py /work/probe_in.jsonl /work/probe_out.jsonl"
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
    if proc.returncode != 0:
        raise RuntimeError(f"probe failed ({proc.returncode}): {proc.stderr[-400:]}")
    out = {}
    for line in (run_dir / "probe_out.jsonl").read_text().splitlines():
        d = json.loads(line)
        out[d["task_id"]] = d["probe"]
    return out
