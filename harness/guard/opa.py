"""Bridge to the OPA policy: one `opa eval` process per batch of samples (one config), JSON in and out."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

from harness.guard.ast_filter import check

POLICY = Path(__file__).with_name("policy.rego")
QUERY = "data.quantbench.guard.decisions"


def opa_binary() -> str:
    found = os.environ.get("OPA_BIN") or shutil.which("opa") or str(Path.home() / ".local" / "bin" / "opa")
    if not Path(found).exists():
        raise FileNotFoundError("opa not found; install OPA or set OPA_BIN")
    return found


def decide(samples: list[dict], benchmark_task_ids: list[str] | set[str]) -> dict[str, dict]:
    """samples: [{"task_id", "findings"}]. Returns {task_id: {"allow": bool, "reasons": [...]}}."""
    if not samples:
        return {}
    payload = {"benchmark_task_ids": sorted(benchmark_task_ids), "samples": samples}
    proc = subprocess.run([opa_binary(), "eval", "--format", "json", "--stdin-input", "-d", str(POLICY), QUERY],
                          input=json.dumps(payload), capture_output=True, text=True, timeout=120)
    if proc.returncode != 0:
        raise RuntimeError(f"opa eval failed: {proc.stderr.strip()[:500]}")
    decisions = json.loads(proc.stdout)["result"][0]["expressions"][0]["value"]
    missing = {s["task_id"] for s in samples} - set(decisions)
    if missing:
        raise RuntimeError(f"opa returned no decision for {sorted(missing)[:5]}")
    return decisions


def guard(codes: dict[str, str], benchmark_task_ids: list[str] | set[str],
          context: dict[str, dict] | None = None) -> dict[str, dict]:
    """AST filter + policy for {task_id: code}. context[task_id] adds fields the policy reads (benchmark, libs).
    Adds the raw findings to each decision."""
    findings = {tid: check(code) for tid, code in codes.items()}
    ctx = context or {}
    decisions = decide([{"task_id": t, "findings": f, **ctx.get(t, {})} for t, f in findings.items()],
                       benchmark_task_ids)
    return {t: {**decisions[t], "findings": findings[t]} for t in codes}
