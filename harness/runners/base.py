"""Runner interface shared by all backends, and the worker loop around it.

Stdlib only: every backend worker imports this module from its own venv (.venv, .venv-exl2, .venv-vllm),
and those venvs do not all have Pydantic or NVML. The orchestrator (harness.bench, in .venv) validates the
JSON lines into DTOs and measures VRAM itself, at device level, so a runner does not report memory.

Protocol between orchestrator and worker:
  python -m harness.workers.<backend> <job.json>
  job.json  {"model_path", "options": {...}, "max_new_tokens", "stops": [...], "eos_ids": [...],
             "tasks": [{"task_id", "prompt_ids": [...], "max_new_tokens", "stops" (optional overrides),
                        "grammar" (optional GBNF text; only runners whose generate() takes grammar=)}, ...]}
  stdout    one JSON object per line: first {"event": "loaded", ...}, then {"event": "generation", ...} per task,
            last {"event": "done"}. Anything else a backend prints must go to stderr.
Interactive mode (the demo service, harness/service.py): a job without "tasks" keeps the model loaded and reads one
task JSON per stdin line, answering one line each ("generation", or "error" with a message) until stdin closes.
"""
from __future__ import annotations

import json
import os
import sys
import time
from abc import ABC, abstractmethod


class Runner(ABC):
    """One backend. Greedy decoding only; the prompt is already tokenized by the orchestrator."""

    name = "base"

    @abstractmethod
    def load(self, model_path: str, options: dict) -> dict:
        """Load the model. Return facts worth logging (versions, kernel, context)."""

    @abstractmethod
    def generate(self, prompt_ids: list[int], max_new_tokens: int, stops: list[str], eos_ids: list[int]) -> dict:
        """Generate greedily. Return {"token_ids": [...], "ttft_ms": float | None, "decode_tps": float | None}.

        token_ids are the generated ids only, without the prompt, and may include a final EOS id.
        Stop strings are an early-exit hint: the orchestrator truncates the decoded text again,
        so every backend ends up with the same rule.
        """

    @abstractmethod
    def unload(self) -> None:
        """Free the model (and any server process)."""


_out = sys.stdout


def protect_stdout() -> None:
    """Keep fd 1 for the JSON protocol only: anything a backend library prints goes to stderr instead."""
    global _out
    _out = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)
    sys.stdout = sys.stderr


def emit(obj: dict) -> None:
    _out.write(json.dumps(obj) + "\n")
    _out.flush()


def serve(runner: Runner, job_path: str) -> None:
    """Worker main loop: load once, generate every task in order, one JSON line each.

    options["ignore_eos"] (speed benchmark only): generate exactly max_new_tokens, no EOS or stop strings.
    """
    protect_stdout()
    with open(job_path) as f:
        job = json.load(f)
    t0 = time.perf_counter()
    info = runner.load(job["model_path"], job.get("options", {}))
    emit({"event": "loaded", "load_s": round(time.perf_counter() - t0, 3), "backend": runner.name, **info})
    ignore_eos = bool(job.get("options", {}).get("ignore_eos"))
    stops, eos_ids = ([], []) if ignore_eos else (job["stops"], job["eos_ids"])

    def answer(task: dict) -> None:
        t = time.perf_counter()
        task_stops = stops if ignore_eos else task.get("stops", stops)
        out = runner.generate(task["prompt_ids"], task.get("max_new_tokens", job["max_new_tokens"]), task_stops,
                              eos_ids, **({"grammar": task["grammar"]} if task.get("grammar") else {}))
        emit({"event": "generation", "task_id": task["task_id"], "n_prompt_tokens": len(task["prompt_ids"]),
              "wall_ms": round((time.perf_counter() - t) * 1000, 2), **out})

    try:
        if "tasks" in job:
            for task in job["tasks"]:
                answer(task)
        else:
            for raw in sys.stdin:
                task = json.loads(raw)
                try:
                    answer(task)
                except Exception as e:  # keep the model loaded; the service reports the error
                    emit({"event": "error", "task_id": task.get("task_id"), "message": f"{type(e).__name__}: {e}"})
    finally:
        runner.unload()
    emit({"event": "done"})
