"""Failure analysis beyond Pass@1: pass rate and failure labels by problem length and
difficulty, and the BigCodeBench test-case pass rate.

  .venv/bin/python -m harness.analysis [--results results] [--version primary] [--scoring sanitized] [--artifacts a,b]

Reads only stored files (task records, task_results, the BigCodeBench scorer's own result files): no GPU, nothing is
executed. Writes, under results/analysis/:
  breakdown-{version}-{scoring}.csv        one row per config, dataset, factor and bin (pass rate, failure labels,
                                           difference to the size's reference config on the same tasks)
  bcb_tests-{version}-{scoring}.csv        one row per config and BigCodeBench set (share of test cases passed)
  bcb_tests_tasks-{version}-{scoring}.csv  one row per answer (test cases passed of the task's total)
and figures/breakdown_{factor}-{version}-{scoring}.pdf.

Factors (bins are fixed per dataset, so every config is counted on the same tasks):
  prompt_tokens   length of the rendered prompt in tokens (quartiles)
  solution_lines  code lines of the reference solution, a size proxy for the problem (quartiles)
  libraries       BigCodeBench only: libraries the task declares (2, 3, 4 to 6)
  solve_rate      share of the OTHER configs that solve the task (leave-one-out, so a config does not rate its own
                  tasks); needs at least MIN_OTHERS other configs, otherwise skipped
"""
from __future__ import annotations

import argparse
import ast
import json
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

from harness import benchmarks, report, tasks
from harness.dto import ErrorType
from harness.guard.ast_filter import parse
from quantize.common import ROOT

RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
FACTORS = ("prompt_tokens", "solution_lines", "libraries", "solve_rate")
ERROR_TYPES = ErrorType.__args__
LIBRARY_EDGES = (3, 4)                 # bins: 2, 3, 4 to 6 (every BCB task declares 2 to 6 libraries)
SOLVE_EDGES = (0.25, 0.5, 0.75)        # bins: [0, 25%), [25, 50%), [50, 75%), [75, 100%]
MIN_OTHERS = 5
NEAR_MISS = 0.5                        # a failing BCB answer that passes at least half of its test cases


# ------------------------------------------------------------------------------------------------ task features

def code_lines(src: str) -> int:
    """Non-blank lines that are not only a comment."""
    return sum(1 for line in src.splitlines() if line.strip() and not line.strip().startswith("#"))


@lru_cache(maxsize=None)
def task_features(ds: str, version: str) -> dict[str, dict]:
    """Per task: prompt tokens (the prompt exactly as the benchmark renders it), reference solution lines, libraries."""
    b = benchmarks.get(ds)
    out = {}
    for r in b.selection(ds)[version]:
        f = {"prompt_tokens": len(tasks.encode(b.render(r))), "solution_lines": code_lines(r["canonical_solution"])}
        if "libs" in r:
            f["libraries"] = len(r["libs"])
        out[r["task_id"]] = f
    return out


def bin_of(value: float, edges) -> int:
    """Index of the bin; a value equal to an edge goes to the upper bin."""
    return int(np.searchsorted(np.asarray(edges, dtype=float), value, side="right"))


def quartile_edges(values) -> tuple[float, ...]:
    """Edges at the 25, 50 and 75% quantiles; repeated edges (many equal values) are merged."""
    return tuple(np.unique(np.quantile(np.asarray(list(values), dtype=float), [0.25, 0.5, 0.75])))


def range_labels(values: dict[str, float], bins: dict[str, int]) -> dict[int, str]:
    """'lo to hi' from the tasks that fall in each bin."""
    members = defaultdict(list)
    for t, b in bins.items():
        members[b].append(values[t])
    return {b: f"{min(v):g} to {max(v):g}" if min(v) != max(v) else f"{min(v):g}" for b, v in members.items()}


def factor_bins(ds: str, version: str) -> dict[str, tuple[dict[str, int], dict[int, str]]]:
    """The fixed factors of one dataset: {factor: ({task: bin}, {bin: label})}."""
    feats = task_features(ds, version)
    out = {}
    for name in ("prompt_tokens", "solution_lines", "libraries"):
        values = {t: f[name] for t, f in feats.items() if name in f}
        if not values:
            continue
        edges = LIBRARY_EDGES if name == "libraries" else quartile_edges(values.values())
        bins = {t: bin_of(v, edges) for t, v in values.items()}
        out[name] = (bins, range_labels(values, bins))
    return out


SOLVE_LABELS = {0: "0 to 25%", 1: "25 to 50%", 2: "50 to 75%", 3: "75 to 100%"}


def solve_rate_bins(passes: dict[str, dict[str, bool]], artifact: str) -> dict[str, int] | None:
    """Leave-one-out solve rate of each task: the other configs of this dataset that pass it."""
    others = [p for a, p in passes.items() if a != artifact]
    if len(others) < MIN_OTHERS:
        return None
    common = set(passes[artifact]).intersection(*others)
    return {t: bin_of(sum(p[t] for p in others) / len(others), SOLVE_EDGES) for t in common}


# ----------------------------------------------------------------------------------------------- stored results

def task_rows(root: Path, artifact: str, ds: str, version: str, scoring: str) -> dict[str, dict]:
    path = root / "eval" / artifact / f"{ds}-{version}" / f"task_results-{scoring}.jsonl"
    return {r["task_id"]: r for r in map(json.loads, path.read_text().splitlines()) if r}


def _bin_row(cfg: dict, ds: str, factor: str, b: int, label: str, ids: list[str], rows: dict[str, dict],
             ref: dict[str, dict] | None, ref_artifact: str | None) -> dict:
    passed = [rows[t]["plus_passed"] for t in ids]
    errors = Counter(rows[t]["error_type"] for t in ids)
    out = {"artifact": cfg["artifact"], "size": cfg["size"], "format": cfg["format"], "level": cfg["level"],
           "measured_bpw": cfg["measured_bpw"], "dataset": ds, "factor": factor, "bin": b, "bin_label": label,
           "n": len(ids), "n_passed": sum(passed), "pass1": 100 * sum(passed) / len(ids),
           "reference": ref_artifact, "delta_vs_ref": None, **{f"err_{e}": errors.get(e, 0) for e in ERROR_TYPES}}
    if ref is not None:
        shared = [t for t in ids if t in ref]
        if shared:
            out["delta_vs_ref"] = 100 * (sum(rows[t]["plus_passed"] for t in shared)
                                         - sum(ref[t]["plus_passed"] for t in shared)) / len(shared)
    return out


def breakdown(root: Path, rows: list[dict], version: str, scoring: str) -> list[dict]:
    """Pass rate and failure labels per bin of every factor, for every config with stored results."""
    out = []
    by_ds = defaultdict(list)
    for r in rows:
        by_ds[r["dataset"]].append(r)
    for ds, cfgs in by_ds.items():
        fixed = factor_bins(ds, version)
        results = {c["artifact"]: task_rows(root, c["artifact"], ds, version, scoring) for c in cfgs}
        passes = {a: {t: r["plus_passed"] for t, r in rs.items()} for a, rs in results.items()}
        refs = {}
        for size in {c["size"] for c in cfgs}:
            ref = report.reference([c for c in cfgs if c["size"] == size])
            refs[size] = ref["artifact"] if ref else None
        for c in cfgs:
            a, rs = c["artifact"], results[c["artifact"]]
            ref_a = refs[c["size"]]
            ref = results[ref_a] if ref_a else None
            factors = dict(fixed)
            loo = solve_rate_bins(passes, a)
            if loo is not None:
                factors["solve_rate"] = (loo, SOLVE_LABELS)
            for factor, (bins, labels) in factors.items():
                members = defaultdict(list)
                for t, b in bins.items():
                    if t in rs:
                        members[b].append(t)
                for b in sorted(members):
                    out.append(_bin_row(c, ds, factor, b, labels[b], members[b], rs, ref, ref_a))
    return out


# --------------------------------------------------------------------------------- BigCodeBench test-case rate

@lru_cache(maxsize=None)
def test_methods(test_src: str) -> frozenset[str]:
    """Test methods unittest runs for class TestCases (Qwen's evaluate.py: loadTestsFromTestCase(TestCases)),
    including methods inherited from base classes defined in the same file. Parsed, never run."""
    classes = {n.name: n for n in parse(test_src).body if isinstance(n, ast.ClassDef)}

    def methods(name: str, seen: frozenset = frozenset()) -> set[str]:
        node = classes.get(name)
        if node is None or name in seen:
            return set()
        own = {f.name for f in node.body if isinstance(f, (ast.FunctionDef, ast.AsyncFunctionDef))
               and f.name.startswith("test")}
        for base in node.bases:
            if isinstance(base, ast.Name):
                own |= methods(base.id, seen | {name})
        return own

    return frozenset(methods("TestCases"))


def failed_methods(details: dict, methods: frozenset[str]) -> tuple[set[str] | None, int]:
    """Test methods that failed, from the scorer's details. Keys are `test.id().split(".")[-1]`: a method name, or
    'method (subtest params)' for a failing subtest; a subtest whose params contain a dot leaves only a fragment
    after the split, which is counted as unmatched (its method shows up under another key or not at all).
    None means no test result at all: 'ALL' (import or module error, time limit) or no details (timeout)."""
    if not details or "ALL" in details:
        return None, 0
    failed, unmatched = set(), 0
    for key in details:
        name = key.split(" (")[0]
        if name in methods:
            failed.add(name)
        else:
            unmatched += 1
    return failed, unmatched


def bcb_test_rates(root: Path, rows: list[dict], version: str, scoring: str) -> tuple[list[dict], list[dict]]:
    """Share of test cases passed: per answer, and per config and set. A blocked answer, an answer that does not
    import, and a timeout count as 0 test cases passed (as they count as failures in Pass@1)."""
    from harness.sandbox import bigcodebench as sandbox

    per_config, per_task = [], []
    for c in rows:
        ds = c["dataset"]
        if not ds.startswith("bcb_") or version != "primary" or scoring != "sanitized":
            continue
        a = c["artifact"]
        run_dir = root / "eval" / a / f"{ds}-{version}"
        scorer = json.loads(sandbox.results_path(run_dir, ds).read_text())["eval"]
        results = task_rows(root, a, ds, version, scoring)
        recs = {r["task_id"]: r for r in benchmarks.get(ds).selection(ds)[version]}
        rates, near, failed_n, executed, unmatched_total = [], 0, 0, 0, 0
        for tid, res in results.items():
            methods = test_methods(recs[tid]["test"])
            st = scorer[tid][0]
            blocked = res["error_type"] == "blocked"
            if blocked:
                n_passed = 0
            elif st["status"] == "pass":
                n_passed = len(methods)
            else:
                failed, unmatched = failed_methods(st.get("details") or {}, methods)
                unmatched_total += unmatched
                n_passed = 0 if failed is None else len(methods) - len(failed)
            rate = n_passed / len(methods)
            rates.append(rate)
            executed += not blocked
            if not res["plus_passed"]:
                failed_n += 1
                near += (not blocked) and rate >= NEAR_MISS
            per_task.append({"artifact": a, "dataset": ds, "task_id": tid, "status": st["status"],
                             "error_type": res["error_type"], "n_tests": len(methods), "n_passed": n_passed})
        exec_rates = [r for r, t in zip(rates, results.values()) if t["error_type"] != "blocked"]
        per_config.append({"artifact": a, "size": c["size"], "format": c["format"], "level": c["level"],
                           "measured_bpw": c["measured_bpw"], "dataset": ds, "n_tasks": len(rates),
                           "pass1": c["pass1_plus"], "test_rate": 100 * float(np.mean(rates)),
                           "test_rate_executed": 100 * float(np.mean(exec_rates)) if exec_rates else None,
                           "n_executed": executed, "n_failed": failed_n, "near_miss": near,
                           "near_miss_share": 100 * near / failed_n if failed_n else None,
                           "unmatched_keys": unmatched_total})
    return per_config, per_task


# ---------------------------------------------------------------------------------------------------- figures

def plot(rows: list[dict], factor: str, path: Path, artifacts: set[str] | None = None) -> bool:
    """Pass@1 per bin, one panel per dataset, one line per config (black and white: line style and marker)."""
    rows = [r for r in rows if r["factor"] == factor and (artifacts is None or r["artifact"] in artifacts)]
    if not rows:
        return False
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    datasets = [d for d in ("humaneval", "mbpp", "bcb_full", "bcb_hard") if any(r["dataset"] == d for r in rows)]
    fig, axes = plt.subplots(1, len(datasets), figsize=(3.5 * len(datasets), 3.0), squeeze=False)
    styles = [("-", "o"), ("--", "s"), (":", "^"), ("-.", "D"), ("-", "v"), ("--", "x")]
    for ax, ds in zip(axes[0], datasets):
        sub = [r for r in rows if r["dataset"] == ds]
        labels = {r["bin"]: r["bin_label"] for r in sub}
        for i, a in enumerate(sorted({r["artifact"] for r in sub})):
            pts = sorted((r["bin"], r["pass1"]) for r in sub if r["artifact"] == a)
            ls, mk = styles[i % len(styles)]
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color="black", linestyle=ls, marker=mk,
                    linewidth=0.8, markersize=4, markerfacecolor="white", label=a.removeprefix("qwc"))
        ax.set_xticks(sorted(labels), [labels[b] for b in sorted(labels)], fontsize=6)
        ax.set_xlabel({"prompt_tokens": "Prompt length (tokens)", "solution_lines": "Reference solution (lines)",
                       "libraries": "Libraries per task", "solve_rate": "Solved by other configs"}[factor])
        ax.set_ylabel("Pass@1 (%)")
        ax.set_ylim(0, 100)
        ax.set_title({"humaneval": "HumanEval+", "mbpp": "MBPP+", "bcb_full": "BigCodeBench-Instruct (full)",
                      "bcb_hard": "BigCodeBench-Instruct (hard)"}[ds], fontsize=9)
        ax.grid(True, linewidth=0.3)
    axes[0][-1].legend(fontsize=6, frameon=False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, metadata={"CreationDate": None})   # no timestamp: an unchanged figure stays byte-identical
    plt.close(fig)
    return True


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", default=str(RESULTS))
    ap.add_argument("--figures", default=str(FIGURES))
    ap.add_argument("--version", default="primary", choices=["primary", "secondary"])
    ap.add_argument("--scoring", default="sanitized", choices=["sanitized", "raw"])
    ap.add_argument("--artifacts", help="comma separated configs for the figures (default: all)")
    a = ap.parse_args(argv)
    root, figs = Path(a.results), Path(a.figures)
    rows = [r for r in report.summary_rows(report.load_metrics(root), a.version, a.scoring)
            if r["prompt"] == report.prompts.DEFAULT]     # zero-shot main runs: the ablation variants would bias LOO
    if not rows:
        raise SystemExit(f"no metrics in {root / 'metrics'}")
    tag = f"{a.version}-{a.scoring}"
    bd = breakdown(root, rows, a.version, a.scoring)
    report.write_csv(root / "analysis" / f"breakdown-{tag}.csv", bd)
    keep = set(a.artifacts.split(",")) if a.artifacts else None
    for factor in FACTORS:
        plot(bd, factor, figs / f"breakdown_{factor}-{tag}.pdf", keep)
    cfg_rates, task_rates = bcb_test_rates(root, rows, a.version, a.scoring)
    if cfg_rates:
        report.write_csv(root / "analysis" / f"bcb_tests-{tag}.csv", cfg_rates)
        report.write_csv(root / "analysis" / f"bcb_tests_tasks-{tag}.csv", task_rates)
    for r in cfg_rates:
        print(f"{r['artifact']:42s} {r['dataset']:9s} pass@1 {r['pass1']:5.1f}  test cases passed "
              f"{r['test_rate']:5.1f}%  near misses {r['near_miss']} of {r['n_failed']} failures")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
