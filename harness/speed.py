"""Speed benchmark (RQ2): same fixed workload and the same measurement for every backend.

  .venv/bin/python -m harness.speed configs/eval/qwc3b.yaml [--only NAME ...] [--reps 5] [--pass N] [--reverse]
                                                              [--allow-balanced]

Workload: the first 512 tokens of data/eval_text/code_heldout.txt as the prompt, EOS ignored, context 4096.
Per rep: one request with 1 new token and one with 128. Measured by the worker around each call (wall clock):
  TTFT       = t(1 token)                 prefill + first token
  decode TPS = 127 / (t(128) - t(1))      tokens after the first, per second
1 warmup pair, then `reps` pairs; mean and std over reps. Peak VRAM from NVML (above the idle baseline).
Backend-reported timings are kept next to these for reference. Speed is compared within one runtime only;
accuracy_only configs (CPU offload) are skipped.

Thermal drift: before each config the GPU cools to --cooldown-c (at most --cooldown-max-s), and the whole set runs
twice, the second pass in reverse order (--pass 2 --reverse), so no config always runs on a hot GPU. Results go to
results/speed/pass<N>/<artifact>.json; the report averages the passes and flags configs whose passes disagree.
Each result logs the power and platform profiles, the GPU power limit, the time the power limit held the clocks
down during the run, and the share of samples with each power or thermal clock event reason.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from harness import bench, dto, gpu, metrics, tasks
from quantize.common import ROOT, now_iso

PROMPT_TOKENS = 512
GEN_TOKENS = 128
SPEED_TEXT = ROOT / "data" / "eval_text" / "code_heldout.txt"
# GPU power limit every speed run must have. On this laptop under Linux it is 80 W in every platform profile (Extreme
# included): the extra power needs NVIDIA Dynamic Boost (nvidia-powerd), which is not running. A fixed limit keeps
# all configs comparable, so a run with any other limit is refused.
GPU_LIMIT_W = 80.0
COOLDOWN_C, COOLDOWN_MAX_S = 50.0, 180.0


def prompt_ids(n: int = PROMPT_TOKENS) -> list[int]:
    ids = tasks.encode(SPEED_TEXT.read_text())
    if len(ids) < n:
        raise ValueError(f"{SPEED_TEXT} has only {len(ids)} tokens")
    return ids[:n]


def job(cfg: dto.RunConfig, reps: int) -> dict:
    ids = prompt_ids()
    items = []
    for r in range(reps + 1):  # rep 0 = warmup
        items.append({"task_id": f"r{r}-n1", "prompt_ids": ids, "max_new_tokens": 1})
        items.append({"task_id": f"r{r}-n{GEN_TOKENS}", "prompt_ids": ids, "max_new_tokens": GEN_TOKENS})
    return {"model_path": cfg.model_path, "options": {"ctx": cfg.protocol.ctx, **cfg.options, "ignore_eos": True},
            "max_new_tokens": GEN_TOKENS, "stops": [], "eos_ids": [], "tasks": items}


def summarize(lines: list[dict], reps: int) -> dict:
    by = {l["task_id"]: l for l in lines}
    ttft, tps, rep_ttft, rep_tps = [], [], [], []
    for r in range(1, reps + 1):
        a, b = by[f"r{r}-n1"], by[f"r{r}-n{GEN_TOKENS}"]
        if int(b.get("n_tokens", 0)) != GEN_TOKENS:
            raise RuntimeError(f"rep {r} generated {b.get('n_tokens')} tokens, expected {GEN_TOKENS}")
        ttft.append(a["wall_ms"])
        tps.append((GEN_TOKENS - 1) / ((b["wall_ms"] - a["wall_ms"]) / 1000))
        rep_ttft.append(b.get("ttft_ms"))
        rep_tps.append(b.get("decode_tps"))
    return {"ttft_ms": [round(x, 2) for x in ttft], "decode_tps": [round(x, 2) for x in tps],
            "backend_ttft_ms": rep_ttft, "backend_decode_tps": rep_tps}


def run(cfg: dto.RunConfig, reps: int = 5, root: Path = bench.RESULTS, pass_id: int = 1,
        cooldown: tuple[float, float] = (COOLDOWN_C, COOLDOWN_MAX_S)) -> dto.SpeedResult:
    out_dir = root / "speed" / f"pass{pass_id}"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    job_path = out_dir / f"{cfg.artifact}-job-{stamp}.json"
    j = job(cfg, reps)
    j["options"]["server_log"] = str(out_dir / f"{cfg.artifact}-server-{stamp}.log")
    job_path.write_text(json.dumps(j))
    cmd = [str(bench.VENV_PY[cfg.backend]), "-m", bench.WORKER_MODULE[cfg.backend], str(job_path)]
    with gpu.gpu_lock(f"speed {cfg.artifact}"):
        cool = gpu.wait_cool(*cooldown)
        before, started = gpu.snapshot(), now_iso()
        lines, loaded, proc, poller = _measure(cmd, out_dir, cfg.artifact, stamp)
        after = gpu.snapshot()
    if proc.returncode != 0:
        raise RuntimeError(f"speed worker failed for {cfg.artifact} (exit {proc.returncode})")
    s = summarize([l for l in lines if l["event"] == "generation"], reps)
    g = poller.summary()
    capped = (after["power_cap_s"] - before["power_cap_s"]
              if after.get("power_cap_s") is not None and before.get("power_cap_s") is not None else None)
    res = dto.SpeedResult(config=cfg, prompt_tokens=PROMPT_TOKENS, gen_tokens=GEN_TOKENS, reps=reps,
                          ttft_ms=tuple(s["ttft_ms"]), decode_tps=tuple(s["decode_tps"]),
                          vram_baseline_mib=g["vram_baseline_mib"], vram_loaded_mib=g.get("vram_loaded_mib", 0),
                          vram_peak_mib=g.get("vram_peak_mib", 0),
                          gpu={"before": before, "after": after, "poll": g, "loaded": loaded, "pass": pass_id,
                               "cooldown": cool, "power_capped_s": None if capped is None else round(capped, 2),
                               "backend_ttft_ms": s["backend_ttft_ms"], "backend_decode_tps": s["backend_decode_tps"]},
                          started=started)
    (out_dir / f"{cfg.artifact}.json").write_text(res.model_dump_json(indent=1))
    return res


def _measure(cmd: list[str], out_dir: Path, artifact: str, stamp: str):
    """Run the worker under the NVML poller; returns its event lines, the 'loaded' event, the process, the poller."""
    lines, loaded = [], {}
    with gpu.Poller(interval=0.1) as poller:
        with open(out_dir / f"{artifact}-worker-{stamp}.log", "w") as err:
            proc = subprocess.Popen(cmd, cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT)},
                                    stdout=subprocess.PIPE, stderr=err, text=True)
            for raw in proc.stdout:
                line = json.loads(raw)
                lines.append(line)
                if line["event"] == "loaded":
                    poller.mark("loaded")   # VRAM after load = weights + KV cache + workspace
                    loaded = line
            proc.wait()
    return lines, loaded, proc, poller


def load_results(root: Path = bench.RESULTS) -> dict[str, list[dto.SpeedResult]]:
    """Speed results per artifact, one per pass (results/speed/pass*/), in pass order."""
    out: dict[str, list[dto.SpeedResult]] = {}
    for f in sorted((root / "speed").glob("pass*/*.json")):
        try:
            r = dto.SpeedResult.model_validate_json(f.read_text())
        except ValueError:
            continue                                               # job files share the folder
        out.setdefault(r.config.artifact, []).append(r)
    for runs in out.values():
        runs.sort(key=lambda r: r.gpu.get("pass", 0))
    return out


def line(r: dto.SpeedResult) -> str:
    t, tm = metrics.mean_std(list(r.ttft_ms)), metrics.mean_std(list(r.decode_tps))
    return (f"{r.config.artifact:42s} {r.config.backend:8s} TTFT {t[0]:7.1f} +- {t[1]:5.1f} ms   "
            f"decode {tm[0]:6.1f} +- {tm[1]:4.1f} tok/s   peak VRAM {r.vram_peak_mib:6.0f} MiB")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("config")
    ap.add_argument("--only", nargs="+")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--pass", dest="pass_id", type=int, default=1, help="pass number (results/speed/pass<N>/)")
    ap.add_argument("--reverse", action="store_true", help="run the configs in reverse order (second pass)")
    ap.add_argument("--cooldown-c", type=float, default=COOLDOWN_C)
    ap.add_argument("--cooldown-max-s", type=float, default=COOLDOWN_MAX_S)
    ap.add_argument("--redo", action="store_true", help="rerun configs that already have a result in this pass")
    ap.add_argument("--gpu-limit-w", type=float, default=GPU_LIMIT_W, help="required GPU power limit")
    ap.add_argument("--allow-balanced", action="store_true",
                    help="skip the power checks (CPU mode and GPU limit) for a test run")
    ap.add_argument("--results", default=str(bench.RESULTS))
    a = ap.parse_args(argv)
    profile, limit = gpu.power_profile(), gpu.snapshot()["power_limit_w"]
    print(f"power profile {profile}, platform {gpu.platform_profile()}, GPU power limit {limit:.0f} W", flush=True)
    if profile != "performance" and not a.allow_balanced:
        raise SystemExit(f"power profile {profile!r}: run `powermode bench` (or fixed) first "
                         "(or pass --allow-balanced for a test run)")
    if abs(limit - a.gpu_limit_w) > 0.5 and not a.allow_balanced:
        raise SystemExit(f"GPU power limit {limit:.0f} W, expected {a.gpu_limit_w:.0f} W: the runs would not be "
                         "comparable (has Dynamic Boost started?)")
    cfgs = [c for c in bench.load_configs(Path(a.config)) if not c.accuracy_only and (not a.only or c.artifact in a.only)]
    for cfg in reversed(cfgs) if a.reverse else cfgs:
        if not a.redo and (Path(a.results) / "speed" / f"pass{a.pass_id}" / f"{cfg.artifact}.json").exists():
            print(f"{cfg.artifact:42s} pass {a.pass_id} done, skipped", flush=True)
            continue
        r = run(cfg, a.reps, Path(a.results), a.pass_id, (a.cooldown_c, a.cooldown_max_s))
        print(f"{line(r)}   pass {a.pass_id}  start {r.gpu['cooldown']['end_c']} C  "
              f"power-capped {r.gpu['power_capped_s']} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
