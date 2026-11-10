"""Benchmark orchestrator. Runs in .venv; backends run as worker processes in their own venvs.

  .venv/bin/python -m harness.bench run   configs/eval/qwc3b.yaml [--only NAME ...] [--datasets humaneval mbpp]
                                          [--limit N] [--no-score] [--score-only]
  .venv/bin/python -m harness.bench list  configs/eval/qwc3b.yaml

Per config: plan tasks (keyed by prompt hash, so MBPP+ v0.2.0's 18 rewritten prompts get their own generation),
generate with the backend worker while NVML polls the GPU, append every generation to results/raw at once
(so an interrupted run resumes), then score each dataset version twice (sanitized, raw): guard (AST + OPA),
sandbox (EvalPlus in Docker), taxonomy. Nothing generated is executed on the host.
A config that fails is reported and the run goes on with the next one (exit code 1 at the end); a config whose
results are complete and newer than its generations is not scored again.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
import traceback
from pathlib import Path

import yaml

from harness import benchmarks, dto, gpu, metrics, postprocess, prompts, taxonomy, tasks
from harness.sandbox import evalplus as sandbox
from quantize.common import MANIFEST, ROOT, now_iso

RESULTS = ROOT / "results"
VENV_PY = {"llamacpp": ROOT / ".venv" / "bin" / "python", "exl2": ROOT / ".venv-exl2" / "bin" / "python",
           "vllm": ROOT / ".venv-vllm" / "bin" / "python"}
BACKEND_OF = {"gguf": "llamacpp", "exl2": "exl2", "awq": "vllm"}
WORKER_MODULE = {b: f"harness.workers.{b}" for b in VENV_PY}  # tests swap in a fake worker
SCORINGS = ("sanitized", "raw")
# Scoring sets per suite (configs/eval/*.yaml, key `suite`). bcb_hard is scored from the bcb_full generations.
SUITES = {"standard": ["humaneval", "mbpp"], "core": ["humaneval", "mbpp", "bcb_full", "bcb_hard"]}


# ----------------------------------------------------------------------------------------------- configs

def manifest(path: Path = MANIFEST) -> dict[str, dict]:
    """Last record per artifact name (reconverted models appear twice)."""
    recs: dict[str, dict] = {}
    for line in path.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            recs[r["name"]] = r
    return recs


def protocol(name: str) -> dto.Protocol:
    p = prompts.get(name)
    return dto.Protocol(name=p.name, ctx=p.ctx, max_new_tokens=p.max_new_tokens, stops=p.stops,
                        eos_ids=tasks.EOS_IDS)


def run_name(artifact: str, protocol_name: str) -> str:
    """Results key of a config: the model's artifact name, plus @<protocol> for a prompt-ablation variant, so its
    raw, eval and metrics files never mix with the zero-shot main runs of the same model."""
    return artifact if protocol_name == prompts.DEFAULT else f"{artifact}@{protocol_name}"


def load_configs(path: Path, man: dict[str, dict] | None = None, include_disabled: bool = False) -> list[dto.RunConfig]:
    """configs/eval/*.yaml: protocol + list of models (artifact names from the manifest, or explicit paths).
    A model entry may set its own `protocol` (prompt ablation); its run is then named <artifact>@<protocol>.
    Entries with `enabled: false` are skipped unless include_disabled (bench run --only names them)."""
    spec = yaml.safe_load(Path(path).read_text())
    man = manifest() if man is None else man
    out = []
    for m in spec["models"]:
        if m.get("enabled", True) is False and not include_disabled:
            continue
        proto = protocol(m.get("protocol", spec.get("protocol", prompts.DEFAULT)))
        rec = man.get(m["artifact"], {})
        if not rec and "path" not in m:
            raise KeyError(f"{m['artifact']} is not in {MANIFEST.name} and has no explicit path")
        fmt = m.get("fmt", rec.get("format"))
        model_path = ROOT / m.get("path", rec.get("path", ""))
        bpw = m.get("measured_bpw", rec.get("measured_bpw"))
        n_params = m.get("n_params") or rec.get("n_params")
        if bpw is None and n_params and model_path.is_file():
            bpw = round(metrics.measured_bpw(model_path.stat().st_size, n_params), 4)
        out.append(dto.RunConfig(
            artifact=run_name(m["artifact"], proto.name), model_path=str(model_path), backend=m.get("backend", BACKEND_OF[fmt]),
            size=m.get("size", rec.get("size", spec.get("size"))), fmt=fmt, level=m.get("level", rec.get("level")),
            measured_bpw=bpw, options=m.get("options", {}), accuracy_only=m.get("accuracy_only", False),
            suite=m.get("suite", spec.get("suite", "standard")), protocol=proto))
    return out


# ----------------------------------------------------------------------------------------------- paths

def raw_file(cfg: dto.RunConfig, ds: str, root: Path = RESULTS) -> Path:
    return root / "raw" / cfg.artifact / f"{ds}.jsonl"


def eval_dir(cfg: dto.RunConfig, ds: str, version: str, root: Path = RESULTS) -> Path:
    return root / "eval" / cfg.artifact / f"{ds}-{version}"


def metrics_file(cfg: dto.RunConfig, root: Path = RESULTS) -> Path:
    return root / "metrics" / f"{cfg.artifact}.json"


# ----------------------------------------------------------------------------------------------- tasks

def selection(ds: str, limit: int | None = None, task_ids: list[str] | None = None) -> dict[str, list[dict]]:
    """Task records per data version (see the benchmark family)."""
    return benchmarks.get(ds).selection(ds, limit, task_ids)


def is_scored(cfg: dto.RunConfig, datasets: list[str], root: Path = RESULTS) -> bool:
    """Every full data version and scoring of these sets has metrics and per-task results newer than the
    generations. A restarted run then skips finished configs instead of scoring them again (minutes each, and tasks
    with random answers would flip). --score-only still forces scoring."""
    path = metrics_file(cfg, root)
    if not path.exists():
        return False
    have = {(m["dataset"], m["data_version"], m["scoring"]): m["n_tasks"] for m in json.loads(path.read_text())}
    for ds in datasets:
        b = benchmarks.get(ds)
        raw = raw_file(cfg, b.gen_group(ds), root)
        if not raw.exists():
            return False
        for version, recs in selection(ds).items():
            for scoring in b.scorings:
                res = eval_dir(cfg, ds, version, root) / f"task_results-{scoring}.jsonl"
                if have.get((ds, version, scoring)) != len(recs) or not res.exists() \
                        or res.stat().st_mtime < raw.stat().st_mtime:
                    return False
    return True


def datasets_for(cfg: dto.RunConfig, requested: list[str] | None) -> list[str]:
    """The scoring sets to run: the requested ones that the config's suite includes (all of the suite if None)."""
    suite = SUITES[cfg.suite]
    return [d for d in (requested or suite) if d in suite]


def plan(cfg: dto.RunConfig, datasets: list[str], limit: int | None, task_ids: list[str] | None) -> list[dict]:
    """Unique (generation group, task_id, prompt) items to generate, in order, with their own stops and limit."""
    items, seen = [], set()
    for ds in datasets:
        b = benchmarks.get(ds, cfg.protocol.name)
        group = b.gen_group(ds)
        for version, recs in selection(ds, limit, task_ids).items():
            for r in recs:
                text = b.render(r)
                key = (group, r["task_id"], postprocess.prompt_sha256(text))
                if key not in seen:
                    seen.add(key)
                    items.append({"dataset": group, "task_id": r["task_id"], "prompt_sha256": key[2], "text": text,
                                  "stops": list(b.stops), "max_new_tokens": b.max_new_tokens,
                                  **({"grammar": b.grammar} if b.grammar else {})})
    return items


def load_generations(cfg: dto.RunConfig, group: str, root: Path = RESULTS) -> dict[tuple[str, str], dto.Generation]:
    path = raw_file(cfg, group, root)
    if not path.exists():
        return {}
    gens = [dto.Generation.model_validate_json(l) for l in path.read_text().splitlines() if l.strip()]
    return {(g.task_id, g.prompt_sha256): g for g in gens}


# ----------------------------------------------------------------------------------------------- generation

def to_generation(line: dict, item: dict, proto: dto.Protocol) -> dto.Generation:
    """Same decoding and stop rule for every backend (harness/postprocess.py). The item's own stops and token
    limit (its benchmark's protocol) win over the config's protocol."""
    ids = line["token_ids"]
    stops = tuple(item.get("stops", proto.stops))
    max_new = int(item.get("max_new_tokens", proto.max_new_tokens))
    text = tasks.decode(postprocess.strip_eos(ids, proto.eos_ids))
    completion, cut = postprocess.truncate_at_stops(text, stops)
    hint = line.get("stop_hint")
    if cut or hint == "stop":
        finish = "stop"
    elif hint in ("eos", "length"):
        finish = hint
    else:
        finish = postprocess.finish_reason(False, ids, proto.eos_ids, max_new)
    n_tokens = int(line.get("n_tokens", len(ids)))
    if n_tokens >= max_new and finish != "stop":
        finish = "length"
    return dto.Generation(task_id=item["task_id"], dataset=item["dataset"], prompt_sha256=item["prompt_sha256"],
                          n_prompt_tokens=line["n_prompt_tokens"], n_tokens=n_tokens, completion=completion,
                          finish_reason=finish, ttft_ms=line.get("ttft_ms"), decode_tps=line.get("decode_tps"),
                          wall_ms=line["wall_ms"])


def generate(cfg: dto.RunConfig, items: list[dict], root: Path = RESULTS, log=sys.stderr) -> dict | None:
    """Run the backend worker on the items that have no generation yet. Returns run info, or None if nothing to do."""
    done = {ds: load_generations(cfg, ds, root) for ds in {i["dataset"] for i in items}}
    todo = [i for i in items if (i["task_id"], i["prompt_sha256"]) not in done[i["dataset"]]]
    if not todo:
        return None
    run_dir = root / "raw" / cfg.artifact
    run_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    job = {"model_path": cfg.model_path,
           "options": {"ctx": cfg.protocol.ctx, **cfg.options, "server_log": str(run_dir / f"server-{stamp}.log")},
           "max_new_tokens": cfg.protocol.max_new_tokens, "stops": list(cfg.protocol.stops),
           "eos_ids": list(cfg.protocol.eos_ids),
           "tasks": [{"task_id": f"{i['dataset']}|{i['task_id']}|{i['prompt_sha256']}",
                      "prompt_ids": tasks.encode(i["text"]),
                      **({"stops": i["stops"]} if "stops" in i else {}),
                      **({"max_new_tokens": i["max_new_tokens"]} if "max_new_tokens" in i else {}),
                      **({"grammar": i["grammar"]} if "grammar" in i else {})} for i in todo]}
    job_path = run_dir / f"job-{stamp}.json"
    job_path.write_text(json.dumps(job))
    by_key = {f"{i['dataset']}|{i['task_id']}|{i['prompt_sha256']}": i for i in todo}
    info = {"started": now_iso(), "gpu_before": gpu.snapshot(), "n_todo": len(todo), "job": job_path.name}
    cmd = [str(VENV_PY[cfg.backend]), "-m", WORKER_MODULE[cfg.backend], str(job_path)]
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    t0, n = time.monotonic(), 0
    with gpu.gpu_lock(f"bench {cfg.artifact}"), gpu.Poller() as poller:
        proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=open(
            run_dir / f"worker-{stamp}.log", "w"), text=True)
        files = {ds: open(raw_file(cfg, ds, root), "a") for ds in done}
        try:
            for raw in proc.stdout:
                line = json.loads(raw)
                if line["event"] == "loaded":
                    poller.mark("loaded")
                    info["loaded"] = line
                elif line["event"] == "generation":
                    item = by_key[line["task_id"]]
                    g = to_generation(line, item, cfg.protocol)
                    files[item["dataset"]].write(g.model_dump_json() + "\n")
                    files[item["dataset"]].flush()
                    n += 1
                    if n % 10 == 0 or n == len(todo):
                        el = time.monotonic() - t0
                        print(f"[{cfg.artifact}] {n}/{len(todo)}  {el / 60:.1f} min  eta "
                              f"{el / n * (len(todo) - n) / 60:.1f} min", file=log, flush=True)
        finally:
            for f in files.values():
                f.close()
            rc = proc.wait()
    info.update(returncode=rc, finished=now_iso(), gpu=poller.summary(), gpu_after=gpu.snapshot(), n_done=n)
    (run_dir / f"run-{stamp}.json").write_text(json.dumps(info, indent=1))
    if rc != 0 or n != len(todo):
        raise RuntimeError(f"worker failed (exit {rc}, {n}/{len(todo)} tasks); see {run_dir}/worker-{stamp}.log")
    return info


# ----------------------------------------------------------------------------------------------- scoring

def benchmark_ids() -> set[str]:
    return benchmarks.benchmark_ids()


def last_run_info(cfg: dto.RunConfig, root: Path = RESULTS) -> dict:
    runs = sorted((root / "raw" / cfg.artifact).glob("run-*.json"))
    return json.loads(runs[-1].read_text()) if runs else {}


def score_tasks(b, ds: str, version: str, recs: list[dict], chosen: dict[str, dto.Generation], run_dir: Path,
                ids: set[str]) -> dict:
    """Guard, sandbox, probe and taxonomy for one data version: the same path for a benchmark run and for one live
    task (harness/service.py). Returns {"rows": {scoring: [TaskResult]}, "decisions", "codes", "sanitized_code"}."""
    entry = {r["task_id"]: r["entry_point"] for r in recs}
    codes = {t: b.code(g.completion, entry[t]) for t, g in chosen.items()}
    decisions = b.guard(recs, codes, ids)
    solutions = {t: (c if decisions[t]["allow"] else None) for t, c in codes.items()}
    res = b.score(run_dir, ds, recs, solutions)
    failing = [t for t in chosen if res["sanitized"][t]["base"] == "fail" and decisions[t]["allow"]
               and not res["sanitized"][t].get("detail")]
    probes = b.probe(run_dir, ds, recs, {t: res["sanitized_code"].get(t, "") for t in failing})
    rows: dict[str, list[dto.TaskResult]] = {}
    for scoring in b.scorings:
        rows[scoring] = []
        for t, g in chosen.items():
            st = res[scoring][t]
            code = res["sanitized_code"].get(t, "") if scoring == "sanitized" else codes[t]
            found = probes.get(t) or st.get("detail") or None
            err = taxonomy.classify(code=code, completion=g.completion, entry_point=entry[t],
                                    finish_reason=g.finish_reason, guard_allow=decisions[t]["allow"],
                                    base_status=st["base"], plus_status=st["plus"],
                                    probe=found if scoring == "sanitized" or st.get("detail") else None)
            detail = "; ".join(decisions[t]["reasons"]) or (found or "")
            rows[scoring].append(dto.TaskResult(task_id=t, dataset=ds, data_version=version, scoring=scoring,
                                                base_passed=st["base"] == "pass", plus_passed=st["plus"] == "pass",
                                                error_type=err, detail=detail))
    return {"rows": rows, "decisions": decisions, "codes": codes, "sanitized_code": res["sanitized_code"]}


def score(cfg: dto.RunConfig, datasets: list[str], limit: int | None = None, task_ids: list[str] | None = None,
          root: Path = RESULTS) -> list[dto.ConfigMetrics]:
    ids, started, out = benchmark_ids(), now_iso(), []
    info = last_run_info(cfg, root)
    for ds in datasets:
        b = benchmarks.get(ds, cfg.protocol.name)
        gens = load_generations(cfg, b.gen_group(ds), root)
        for version, recs in selection(ds, limit, task_ids).items():
            chosen = {}
            for r in recs:
                key = (r["task_id"], postprocess.prompt_sha256(b.render(r)))
                if key not in gens:
                    raise KeyError(f"no generation for {ds} {version} {key[0]}; run generation first")
                chosen[r["task_id"]] = gens[key]
            d = eval_dir(cfg, ds, version, root)
            scored = score_tasks(b, ds, version, recs, chosen, d, ids)
            decisions = scored["decisions"]
            for scoring, rows in scored["rows"].items():
                (d / f"task_results-{scoring}.jsonl").write_text("".join(r.model_dump_json() + "\n" for r in rows))
                timed = [] if cfg.accuracy_only else list(chosen.values())
                out.append(dto.ConfigMetrics(
                    config=cfg, dataset=ds, data_version=version, scoring=scoring,
                    protocol=getattr(getattr(b, "protocol", None), "name", b.family), n_tasks=len(rows),
                    pass1_base=metrics.pass_at_1([r.base_passed for r in rows]),
                    pass1_plus=metrics.pass_at_1([r.plus_passed for r in rows]),
                    errors={k: sum(r.error_type == k for r in rows) for k in sorted({r.error_type for r in rows})},
                    n_blocked=sum(not decisions[t]["allow"] for t in chosen),
                    ttft_ms_mean=_mean([g.ttft_ms for g in timed]),
                    decode_tps_mean=_mean([g.decode_tps for g in timed]),
                    decode_tps_std=_std([g.decode_tps for g in timed]),
                    vram_peak_mib=info.get("gpu", {}).get("vram_peak_mib"),
                    load_s=info.get("loaded", {}).get("load_s"), started=started, finished=now_iso(),
                    env=environment(info)))
    path = metrics_file(cfg, root)
    path.parent.mkdir(parents=True, exist_ok=True)
    old = [m for m in json.loads(path.read_text())] if path.exists() else []
    keep = [m for m in old if (m["dataset"], m["data_version"], m["scoring"]) not in
            {(x.dataset, x.data_version, x.scoring) for x in out}]
    path.write_text(json.dumps(keep + [m.model_dump(mode="json") for m in out], indent=1))
    return out


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return round(metrics.mean_std(xs)[0], 2) if xs else None


def _std(xs):
    xs = [x for x in xs if x is not None]
    return round(metrics.mean_std(xs)[1], 2) if len(xs) > 1 else None


def environment(info: dict) -> dict:
    return {"python": platform.python_version(), "sandbox_image": sandbox.IMAGE, "sandbox_image_id": sandbox.IMAGE_ID,
            "gpu_before": info.get("gpu_before"), "gpu": info.get("gpu"), "worker": info.get("loaded"),
            "dataset_files": {f"{d}/{v}": tasks.FILES[(d, v)] for d, v in tasks.FILES}}


# ----------------------------------------------------------------------------------------------- CLI

def summary_line(m: dto.ConfigMetrics) -> str:
    tps = f"{m.decode_tps_mean:.1f}" if m.decode_tps_mean else "-"
    return (f"{m.config.artifact:42s} {m.dataset:9s} {m.data_version:9s} {m.scoring:9s} n={m.n_tasks:3d}  "
            f"base {m.pass1_base:5.1f}  plus {m.pass1_plus:5.1f}  tps {tps:>6s}  blocked {m.n_blocked}  {m.errors}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("config")
    r.add_argument("--only", nargs="+", help="artifact names (default: all in the config)")
    r.add_argument("--datasets", nargs="+", choices=benchmarks.all_datasets(),
                   help="default: every scoring set of each config's suite")
    r.add_argument("--limit", type=int, help="first N tasks per dataset (quick runs)")
    r.add_argument("--task-ids", nargs="+")
    r.add_argument("--no-score", action="store_true")
    r.add_argument("--score-only", action="store_true")
    r.add_argument("--results", default=str(RESULTS))
    ls = sub.add_parser("list")
    ls.add_argument("config")
    a = ap.parse_args(argv)
    cfgs = load_configs(Path(a.config), include_disabled=bool(getattr(a, "only", None)))
    if a.cmd == "list":
        for c in cfgs:
            print(f"{c.artifact:42s} {c.backend:8s} {c.level:14s} bpw {c.measured_bpw}  {c.model_path}")
        return 0
    if a.only:
        unknown = set(a.only) - {c.artifact for c in cfgs}
        if unknown:
            raise SystemExit(f"not in {a.config}: {sorted(unknown)}")
        cfgs = [c for c in cfgs if c.artifact in a.only]
    root = Path(a.results)
    missing = [c.model_path for c in cfgs if not Path(c.model_path).exists()]
    if missing:
        raise SystemExit(f"model missing: {missing}")
    failed = []
    for cfg in cfgs:
        sets = datasets_for(cfg, a.datasets)
        try:
            if not a.score_only:
                generate(cfg, plan(cfg, sets, a.limit, a.task_ids), root)
            if a.no_score:
                continue
            if not a.score_only and a.limit is None and a.task_ids is None and is_scored(cfg, sets, root):
                print(f"{cfg.artifact:42s} already scored, skipped", flush=True)
                continue
            for m in score(cfg, sets, a.limit, a.task_ids, root):
                print(summary_line(m), flush=True)
        except Exception:                      # one broken config must not stop an unattended run of many
            traceback.print_exc()
            print(f"{cfg.artifact:42s} FAILED, continuing with the next config", flush=True)
            failed.append(cfg.artifact)
    if failed:
        print(f"failed configs ({len(failed)}): {' '.join(failed)}", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
