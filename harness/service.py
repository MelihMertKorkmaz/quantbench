"""Application layer of the demo: one loaded model, live generation, one-task evaluation, stored results.

api/main.py is a thin async wrapper around this module; the dashboard only talks to the API.
Everything here reuses the benchmark path, so a live answer is produced and judged exactly like a benchmark one:
  benchmark task -> the benchmark's own prompt (same token ids as the stored run) -> worker -> to_generation()
                 -> score_tasks(): guard (AST + OPA) -> Docker sandbox -> probe -> taxonomy
  free prompt    -> Qwen chat template -> worker -> AST findings only; never executed (no tests, and the policy
                    admits benchmark tasks only)
The model runs in its backend's own worker, in interactive mode (harness/runners/base.py), under the GPU lock, so a
demo and a benchmark run can never share the GPU.
"""
from __future__ import annotations

import json
import os
import queue
import re
import subprocess
import threading
import time
import uuid
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path

from harness import bench, benchmarks, dto, gpu, postprocess, report, speed, tasks
from harness.benchmarks import bigcodebench as bcb
from harness.guard import ast_filter
from quantize.common import ROOT

CONFIG_FILES = ("qwc3b.yaml", "qwc7b.yaml", "qwc14b.yaml")
DEMO_DIR = "demo"                      # under the results root: worker logs, jobs, one-task sandbox runs
PROMPT_MAX_CHARS = 8000                # free prompts (OWASP LLM10: unbounded consumption)
FREE_MAX_NEW_TOKENS = 1024
FREE_STOPS = ("<|endoftext|>", "<|im_end|>")
LOAD_TIMEOUT_S = 900                   # vLLM compiles on first load (~3 min); EXL2 and GGUF take seconds
GEN_TIMEOUT_S = 600
POLL_S = 0.1                           # GPU sampling while a model is loaded: catches spikes of a few seconds
CODE_BLOCK = re.compile(r"```(?:python|py)?\n(.*?)```", re.S)        # closed fenced blocks


RESULTS = bench.RESULTS               # read at call time (tests point it elsewhere)


def _root(root: Path | None) -> Path:
    return RESULTS if root is None else root


class ServiceError(RuntimeError):
    """A request the service cannot serve in its current state (mapped to HTTP 409 by the API)."""


# --------------------------------------------------------------------------------------------- catalog

@lru_cache(maxsize=1)
def configs() -> tuple[dto.RunConfig, ...]:
    """Every evaluation config, disabled ones included (the demo may load 7B BF16 on purpose)."""
    out = []
    for name in CONFIG_FILES:
        out.extend(bench.load_configs(ROOT / "configs" / "eval" / name, include_disabled=True))
    return tuple(out)


def config(artifact: str) -> dto.RunConfig:
    for c in configs():
        if c.artifact == artifact:
            return c
    raise KeyError(f"unknown artifact: {artifact}")


def catalog(root: Path | None = None) -> list[dict]:
    root = _root(root)
    rows = []
    for c in configs():
        rows.append({"artifact": c.artifact, "size": c.size, "format": c.fmt, "level": c.level, "backend": c.backend,
                     "measured_bpw": c.measured_bpw, "suite": c.suite, "accuracy_only": c.accuracy_only,
                     "available": Path(c.model_path).exists(), "has_results": bench.metrics_file(c, root).exists()})
    size_key = {"3b": 0, "7b": 1, "14b": 2}
    return sorted(rows, key=lambda r: (size_key.get(r["size"], 9), r["format"], -(r["measured_bpw"] or 0)))


# ----------------------------------------------------------------------------------------------- tasks

def record(dataset: str, task_id: str) -> dict:
    try:
        recs = benchmarks.get(dataset).selection(dataset, task_ids=[task_id])["primary"]
    except ValueError:                                             # EvalPlus: unknown task ids
        recs = []
    if not recs:
        raise KeyError(f"unknown task: {dataset} {task_id}")
    return recs[0]


def task_list(dataset: str) -> list[dict]:
    b = benchmarks.get(dataset)
    return [{"task_id": r["task_id"], "entry_point": r["entry_point"]} for r in b.selection(dataset)["primary"]]


def task_detail(dataset: str, task_id: str) -> dict:
    r = record(dataset, task_id)
    prompt = r.get("instruct_prompt") or r["prompt"]
    return {"dataset": dataset, "task_id": task_id, "entry_point": r["entry_point"], "prompt": prompt,
            "libs": list(r.get("libs", []))}


def task_item(dataset: str, task_id: str) -> dict:
    """The generation item of bench.plan() for one task: same text, hash, stops and token limit as the benchmark."""
    b = benchmarks.get(dataset)
    text = b.render(record(dataset, task_id))
    return {"dataset": b.gen_group(dataset), "task_id": task_id, "prompt_sha256": postprocess.prompt_sha256(text),
            "text": text, "stops": list(b.stops), "max_new_tokens": b.max_new_tokens}


def free_item(prompt: str, max_new_tokens: int = FREE_MAX_NEW_TOKENS) -> dict:
    if not prompt.strip():
        raise ValueError("empty prompt")
    if len(prompt) > PROMPT_MAX_CHARS:
        raise ValueError(f"prompt longer than {PROMPT_MAX_CHARS} characters")
    text = bcb.chat_tokenizer().apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                                    add_generation_prompt=True)
    return {"dataset": "free", "task_id": "free", "prompt_sha256": postprocess.prompt_sha256(text), "text": text,
            "stops": list(FREE_STOPS), "max_new_tokens": min(max_new_tokens, FREE_MAX_NEW_TOKENS)}


def free_code(answer: str) -> str:
    """The Python code of a free answer: its closed fenced blocks; else the rest of an unclosed ```python block (the
    answer hit the token limit); else the text before the first fence (Qwen's rule)."""
    blocks = CODE_BLOCK.findall(answer)
    if blocks:
        return "\n\n".join(b.strip("\n") for b in blocks)
    if "```python\n" in answer:
        return answer.split("```python\n", 1)[1]
    text = postprocess.qwen_code(answer)
    try:
        ast_filter.parse(text)
    except (SyntaxError, ValueError):
        return ""                                                  # prose (a refusal, an explanation): no code
    return text


# ------------------------------------------------------------------------------------------ model session

class ModelSession:
    """At most one loaded model: a backend worker in interactive mode. Thread-safe (the API calls it from threads)."""

    def __init__(self, root: Path | None = None) -> None:
        self.root = _root(root)
        self.cfg: dto.RunConfig | None = None
        self.proc: subprocess.Popen | None = None
        self.poller: gpu.Poller | None = None
        self.info: dict = {}
        self._stack: ExitStack | None = None
        self._lines: queue.Queue = queue.Queue()
        self._log: Path | None = None
        self._mutex = threading.Lock()
        self._n = 0

    # -- lifecycle
    def load(self, artifact: str) -> dict:
        cfg = config(artifact)
        if not Path(cfg.model_path).exists():
            raise ServiceError(f"model files missing for {artifact}: {cfg.model_path}")
        with self._mutex:
            if self.cfg is not None and self.cfg.artifact == artifact and self._alive():
                return self._status()
            self._unload()
            stack = ExitStack()
            try:
                stack.enter_context(gpu.gpu_lock(f"demo {artifact}"))
            except gpu.GpuBusy as e:
                stack.close()
                raise ServiceError(str(e)) from None
            try:
                self._start(cfg, stack)
            except BaseException:
                stack.close()
                self._reset()
                raise
            return self._status()

    def _start(self, cfg: dto.RunConfig, stack: ExitStack) -> None:
        run_dir = self.root / DEMO_DIR / "workers"
        run_dir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        job = {"model_path": cfg.model_path,
               "options": {"ctx": cfg.protocol.ctx, **cfg.options,
                           "server_log": str(run_dir / f"{cfg.artifact}-server-{stamp}.log")},
               "max_new_tokens": cfg.protocol.max_new_tokens, "stops": list(cfg.protocol.stops),
               "eos_ids": list(cfg.protocol.eos_ids)}            # no "tasks": interactive mode
        job_path = run_dir / f"{cfg.artifact}-job-{stamp}.json"
        job_path.write_text(json.dumps(job))
        self._log = run_dir / f"{cfg.artifact}-worker-{stamp}.log"
        self.poller = stack.enter_context(gpu.Poller(interval=POLL_S))
        cmd = [str(bench.VENV_PY[cfg.backend]), "-m", bench.WORKER_MODULE[cfg.backend], str(job_path)]
        self.proc = subprocess.Popen(cmd, cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT)},
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=stack.enter_context(open(self._log, "w")), text=True, bufsize=1)
        stack.callback(self._stop_worker)
        self._lines = queue.Queue()
        threading.Thread(target=self._read, args=(self.proc, self._lines), daemon=True).start()
        t0 = time.monotonic()
        line = self._wait(lambda l: l.get("event") == "loaded", LOAD_TIMEOUT_S)
        self.poller.mark("loaded")
        self.cfg, self._stack = cfg, stack
        self.info = {**line, "loaded_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                     "load_wall_s": round(time.monotonic() - t0, 1)}

    @staticmethod
    def _read(proc: subprocess.Popen, lines: queue.Queue) -> None:
        for raw in proc.stdout:
            try:
                lines.put(json.loads(raw))
            except ValueError:
                lines.put({"event": "bad_line", "raw": raw[:200]})
        lines.put(None)                                            # the worker closed stdout: it exited

    def _wait(self, match, timeout: float) -> dict:
        deadline = time.monotonic() + timeout
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                raise ServiceError(f"worker did not answer within {timeout:.0f} s")
            try:
                line = self._lines.get(timeout=left)
            except queue.Empty:
                continue
            if line is None:
                raise ServiceError(f"worker exited: {self._log_tail()}")
            if match(line):
                return line

    def _log_tail(self, n: int = 600) -> str:
        try:
            return self._log.read_text()[-n:] if self._log else ""
        except OSError:
            return ""

    def _alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def _stop_worker(self) -> None:
        p = self.proc
        if p is None:
            return
        try:
            if p.poll() is None:
                p.stdin.close()                                    # EOF: the worker unloads and exits
                p.wait(timeout=60)
        except (subprocess.TimeoutExpired, OSError, ValueError):
            p.kill()
            p.wait()

    def _reset(self) -> None:
        self.cfg, self.proc, self.poller, self.info, self._stack = None, None, None, {}, None

    def _unload(self) -> None:
        if self._stack is not None:
            self._stack.close()                                    # worker, poller, then the GPU lock
        self._reset()

    def unload(self) -> dict:
        with self._mutex:
            self._unload()
            return self._status()

    # -- generation
    def generate(self, item: dict) -> dict:
        """One generation for a task_item() or free_item(); returns the Generation and the VRAM peak during it."""
        with self._mutex:
            if self.cfg is None:
                raise ServiceError("no model loaded")
            if not self._alive():
                tail = self._log_tail()
                self._unload()
                raise ServiceError(f"the worker stopped; load the model again. {tail}")
            self._n += 1
            key = f"live-{self._n}"
            e0 = gpu.energy_mj(self.poller.h)
            t0 = time.monotonic()
            self.proc.stdin.write(json.dumps({"task_id": key, "prompt_ids": tasks.encode(item["text"]),
                                              "stops": item["stops"], "max_new_tokens": item["max_new_tokens"]})
                                  + "\n")
            self.proc.stdin.flush()
            line = self._wait(lambda l: l.get("task_id") == key, GEN_TIMEOUT_S)
            if line["event"] == "error":
                raise ServiceError(f"generation failed: {line['message']}")
            t1, e1 = time.monotonic(), gpu.energy_mj(self.poller.h)
            g = bench.to_generation(line, item, self.cfg.protocol)
            return {"artifact": self.cfg.artifact, "generation": g.model_dump(mode="json"),
                    "vram_peak_mib": self.poller.peak_mib(t0), "gpu": self._gpu_window(t0, t1, e0, e1, g.n_tokens)}

    def _gpu_window(self, t0: float, t1: float, e0: int | None, e1: int | None, n_tokens: int) -> dict:
        """GPU during one request: energy from the GPU's own counter (exact), power and memory from the poller."""
        energy = None if e0 is None or e1 is None else round((e1 - e0) / 1000, 1)
        return {**self.poller.window(t0, t1), "seconds": round(t1 - t0, 2), "energy_j": energy,
                "j_per_token": round(energy / n_tokens, 3) if energy is not None and n_tokens else None,
                "trace": self.poller.trace(t0, t1)}

    # -- state
    def _status(self) -> dict:
        snap = gpu.snapshot()
        out = {"artifact": None, "gpu_lock": gpu.lock_holder(), "vram_used_mib": snap["mem_used_mib"],
               "vram_total_mib": snap["mem_total_mib"], "temp_c": snap["temp_c"], "power_w": round(snap["power_w"]),
               "power_profile": snap.get("power_profile")}
        if self.cfg is not None:
            out.update(artifact=self.cfg.artifact, backend=self.cfg.backend, size=self.cfg.size,
                       format=self.cfg.fmt, level=self.cfg.level, measured_bpw=self.cfg.measured_bpw,
                       alive=self._alive(), load_s=self.info.get("load_s"), load_wall_s=self.info.get("load_wall_s"),
                       loaded_at=self.info.get("loaded_at"),
                       vram_model_mib=round(snap["mem_used_mib"] - self.poller.baseline_mib),
                       vram_peak_mib=self.poller.peak_mib())
        return out

    def status(self) -> dict:
        with self._mutex:
            return self._status()


def live_task(session: ModelSession, dataset: str, task_id: str, root: Path | None = None) -> dict:
    """Generate a benchmark task live; add the code and whether it equals the stored benchmark answer."""
    out = session.generate(task_item(dataset, task_id))
    completion = out["generation"]["completion"]
    prev = stored(out["artifact"], dataset, task_id, root)["generation"]
    return {**out, "code": benchmarks.get(dataset).code(completion),
            "matches_stored": None if prev is None else prev["completion"] == completion}


def live_free(session: ModelSession, prompt: str, max_new_tokens: int = FREE_MAX_NEW_TOKENS) -> dict:
    out = session.generate(free_item(prompt, max_new_tokens))
    return {**out, **check_free(out["generation"]["completion"])}


# --------------------------------------------------------------------------------------------- evaluation

_eval_mutex = threading.Lock()         # one sandbox run at a time (scoring is CPU heavy, see sandbox/evalplus.py)
_eval_guard = threading.Lock()
_eval_inflight: dict[str, threading.Lock] = {}
_eval_done: dict[str, dict] = {}       # identical requests (a double click) reuse the result instead of queueing
EVAL_CACHE = 64


def evaluate(dataset: str, task_id: str, completion: str, finish_reason: str = "stop",
             root: Path | None = None) -> dict:
    """Judge one answer like a benchmark run: guard, sandbox (primary data version), probe, taxonomy.
    A request identical to one running or done waits for it and returns its result ("cached": true)."""
    root = _root(root)
    key = postprocess.prompt_sha256("\0".join((str(root), dataset, task_id, finish_reason, completion)))
    with _eval_guard:
        lock = _eval_inflight.setdefault(key, threading.Lock())
    with lock:
        if key in _eval_done:
            return {**_eval_done[key], "cached": True}
        result = _evaluate(dataset, task_id, completion, finish_reason, root)
        with _eval_guard:
            _eval_done[key] = result
            while len(_eval_done) > EVAL_CACHE:
                old = next(iter(_eval_done))
                del _eval_done[old]
                _eval_inflight.pop(old, None)
    return result


def _evaluate(dataset: str, task_id: str, completion: str, finish_reason: str, root: Path) -> dict:
    b = benchmarks.get(dataset)
    rec = record(dataset, task_id)
    g = dto.Generation(task_id=task_id, dataset=b.gen_group(dataset), prompt_sha256="live", n_prompt_tokens=0,
                       n_tokens=0, completion=completion, finish_reason=finish_reason, wall_ms=0)
    stamp = f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"       # unique even within one second
    run_dir = root / DEMO_DIR / "eval" / f"{stamp}-{dataset}-{task_id.replace('/', '_')}"
    t0 = time.monotonic()
    with _eval_mutex:
        out = bench.score_tasks(b, dataset, "primary", [rec], {task_id: g}, run_dir, bench.benchmark_ids())
    row = out["rows"]["sanitized"][0]
    d = out["decisions"][task_id]
    return {"dataset": dataset, "task_id": task_id, "allow": d["allow"], "reasons": list(d["reasons"]),
            "findings": d["findings"], "code": out["codes"][task_id],
            "executed_code": out["sanitized_code"].get(task_id, "") if d["allow"] else "",
            "base_passed": row.base_passed, "plus_passed": row.plus_passed, "error_type": row.error_type,
            "detail": row.detail, "seconds": round(time.monotonic() - t0, 1), "run_dir": str(run_dir),
            "cached": False}


def check_free(answer: str) -> dict:
    """Static findings for a free answer; it is never executed."""
    code = free_code(answer)
    if not code.strip():
        return {"code": "", "findings": [], "would_block": False, "executed": False}
    findings = ast_filter.check(code)
    blocking = [f for f in findings if f["kind"] in ("blocked_import", "blocked_call", "blocked_attribute",
                                                     "non_stdlib_import", "risky_call", "syntax_error")]
    return {"code": code, "findings": findings, "would_block": bool(blocking), "executed": False}


# ------------------------------------------------------------------------------------------ stored results

_gen_cache: dict[tuple[str, float], dict] = {}


def _generations(cfg: dto.RunConfig, group: str, root: Path) -> dict:
    path = bench.raw_file(cfg, group, root)
    if not path.exists():
        return {}
    key = (str(path), path.stat().st_mtime)
    if key not in _gen_cache:
        _gen_cache.clear()
        _gen_cache[key] = bench.load_generations(cfg, group, root)
    return _gen_cache[key]


def _task_rows(cfg: dto.RunConfig, dataset: str, root: Path, version: str = "primary",
               scoring: str = "sanitized") -> list[dict]:
    path = bench.eval_dir(cfg, dataset, version, root) / f"task_results-{scoring}.jsonl"
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()] if path.exists() else []


def stored(artifact: str, dataset: str, task_id: str, root: Path | None = None) -> dict:
    """The benchmark run's answer and verdict for one task (None fields if that config was not run yet)."""
    root = _root(root)
    cfg, b = config(artifact), benchmarks.get(dataset)
    item = task_item(dataset, task_id)
    g = _generations(cfg, b.gen_group(dataset), root).get((task_id, item["prompt_sha256"]))
    row = next((r for r in _task_rows(cfg, dataset, root) if r["task_id"] == task_id), None)
    return {"artifact": artifact, "size": cfg.size, "format": cfg.fmt, "level": cfg.level,
            "measured_bpw": cfg.measured_bpw, "generation": g.model_dump(mode="json") if g else None,
            "code": b.code(g.completion) if g else None, "result": row}


def failures(artifact: str, dataset: str, error_type: str | None = None, root: Path | None = None) -> list[dict]:
    rows = [r for r in _task_rows(config(artifact), dataset, _root(root)) if r["error_type"] != "passed"]
    return [r for r in rows if error_type is None or r["error_type"] == error_type]


def summary(version: str = "primary", scoring: str = "sanitized", root: Path | None = None) -> list[dict]:
    return [r for r in report.summary_rows(report.load_metrics(_root(root)), version, scoring)
            if r["prompt"] == report.prompts.DEFAULT]     # the dashboard shows the zero-shot main runs


def comparisons(version: str = "primary", scoring: str = "sanitized", root: Path | None = None) -> list[dict]:
    return report.comparisons(_root(root), summary(version, scoring, root), version, scoring)


def speed_results(root: Path | None = None) -> list[dict]:
    """One row per artifact: the mean over its speed passes (results/speed/pass*/)."""
    out = []
    for runs in speed.load_results(_root(root)).values():
        c = runs[0].config
        out.append({"artifact": c.artifact, "size": c.size, "format": c.fmt, "level": c.level,
                    "measured_bpw": c.measured_bpw, "n_passes": len(runs),
                    "ttft_ms": sum(sum(r.ttft_ms) / len(r.ttft_ms) for r in runs) / len(runs),
                    "decode_tps": sum(sum(r.decode_tps) / len(r.decode_tps) for r in runs) / len(runs),
                    "vram_peak_mib": max(r.vram_peak_mib for r in runs),
                    "power_profile": runs[0].gpu.get("before", {}).get("power_profile")})
    return out
