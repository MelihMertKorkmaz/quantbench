"""Tables and figures from the results/ folder.

  .venv/bin/python -m harness.report [--results results] [--version primary] [--scoring sanitized]

Writes results/summary.csv (one row per config, dataset), results/comparisons.csv (paired tests of every config
against the 16-bit reference of its size, Holm-corrected per size and dataset), and figures/pass1_vs_bpw.pdf
(vector, black and white friendly: markers per format, axis labels with units). When speed runs exist
(results/speed/pass*/), it writes results/speed_summary.csv (mean over passes, decode roofline, power state) and
figures/speed_vs_bpw.pdf.
Those use the zero-shot main runs only. When prompt-ablation runs exist (<artifact>@<protocol>), it also writes
results/prompt_comparisons.csv (McNemar per model between prompts, Holm per dataset), results/prompt_gaps.csv
(does a prompt shrink the gap between the highest and each lower level), results/prompt_cost.csv (tokens, time) and
figures/pass1_by_prompt.pdf. When GBNF-ablation runs exist (json_free, json_gbnf), it writes results/json_output.csv
(JSON compliance, Pass@1, length) and results/json_comparisons.csv. Every file name carries the data version and
scoring.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from harness import metrics, prompts, speed, stats
from quantize.common import ROOT

RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
# Paired-test reference per size: the first level present in this order (14B has no 16-bit run).
REFERENCE_ORDER = ("BF16", "Q8_0", "Q4_K_M")
RQ4_SIZES = ("14b", "7b")   # RQ4: every 14B config against 7B at 8 bits (similar memory), never 7B BF16
RQ4_REFERENCE_ORDER = ("Q8_0",)
# Prompt ablation: (A, B) pairs tested per model. B against zero-shot, and cot against its own control.
PROMPT_PAIRS = (("qwen_eval", "fewshot3"), ("qwen_eval", "free_zero"), ("qwen_eval", "cot"), ("free_zero", "cot"))
PROMPT_STYLE = {"qwen_eval": ("o", "-"), "fewshot3": ("s", "--"), "free_zero": ("^", ":"), "cot": ("D", "-.")}
PROMPT_LABEL = {"qwen_eval": "Zero-shot, code pre-fill", "fewshot3": "Three-shot, code pre-fill",
                "free_zero": "Zero-shot, free answer", "cot": "Zero-shot CoT, free answer"}


def load_metrics(root: Path) -> list[dict]:
    rows = []
    for f in sorted((root / "metrics").glob("*.json")):
        rows.extend(json.loads(f.read_text()))
    return rows


def task_passes(root: Path, artifact: str, ds: str, version: str, scoring: str) -> dict[str, bool]:
    path = root / "eval" / artifact / f"{ds}-{version}" / f"task_results-{scoring}.jsonl"
    return {r["task_id"]: r["plus_passed"] for r in map(json.loads, path.read_text().splitlines())}


def summary_rows(metrics: list[dict], version: str, scoring: str) -> list[dict]:
    out = []
    for m in metrics:
        if m["data_version"] != version or m["scoring"] != scoring:
            continue
        c = m["config"]
        out.append({"artifact": c["artifact"], "model": c["artifact"].split("@")[0],
                    "prompt": c["protocol"]["name"], "size": c["size"], "format": c["fmt"], "level": c["level"],
                    "backend": c["backend"], "measured_bpw": c["measured_bpw"], "dataset": m["dataset"],
                    "n_tasks": m["n_tasks"], "pass1_base": m["pass1_base"], "pass1_plus": m["pass1_plus"],
                    "n_blocked": m["n_blocked"], "decode_tps_mean": m["decode_tps_mean"],
                    "vram_peak_mib": m["vram_peak_mib"], **{f"err_{k}": v for k, v in m["errors"].items()}})
    return sorted(out, key=lambda r: (r["size"], r["dataset"], -(r["measured_bpw"] or 0)))


def reference(rows: list[dict], order: tuple[str, ...] = REFERENCE_ORDER) -> dict | None:
    """The reference config of one size: first level in `order`, the uncalibrated one if both exist."""
    for level in order:
        cands = sorted((r for r in rows if r["level"] == level), key=lambda r: not r["artifact"].endswith("nocal"))
        if cands:
            return cands[0]
    return None


def _paired(root, ref, other, ds, version, scoring) -> tuple[list[bool], list[bool]]:
    a = task_passes(root, ref["artifact"], ds, version, scoring)
    b = task_passes(root, other["artifact"], ds, version, scoring)
    ids = sorted(set(a) & set(b))
    return [a[t] for t in ids], [b[t] for t in ids]


def _family(root, ref, others, ds, version, scoring, family) -> list[dict]:
    fam = []
    for r in others:
        a, b = _paired(root, ref, r, ds, version, scoring)
        fam.append({"family": family, "size": r["size"], "dataset": ds, "reference": ref["artifact"],
                    "artifact": r["artifact"], "measured_bpw": r["measured_bpw"], "n_tasks": len(a),
                    **stats.compare(a, b)})
    for row, p in zip(fam, stats.holm([f["p_value"] for f in fam])):
        row["p_holm"] = p
    return fam


def comparisons(root: Path, rows: list[dict], version: str, scoring: str) -> list[dict]:
    """Paired tests on the plus tests, Holm-corrected per family:
    `ladder` = each config vs its size's reference (per size and dataset); `rq4` = each 14B config vs 7B Q8_0.
    Zero-shot runs only: prompt-ablation runs have their own family (prompt_comparisons)."""
    out, groups = [], defaultdict(list)
    for r in rows:
        if r.get("prompt", prompts.DEFAULT) != prompts.DEFAULT:
            continue
        groups[(r["size"], r["dataset"])].append(r)
    for (size, ds), rs in groups.items():
        ref = reference(rs)
        if ref is not None:
            out.extend(_family(root, ref, [r for r in rs if r is not ref], ds, version, scoring, "ladder"))
    big, small = RQ4_SIZES
    for ds in sorted({d for _, d in groups}):
        ref = reference(groups.get((small, ds), []), RQ4_REFERENCE_ORDER)
        if ref is not None and groups.get((big, ds)):
            out.extend(_family(root, ref, groups[(big, ds)], ds, version, scoring, "rq4"))
    return out


# ----------------------------------------------------------------------------------------------- prompt ablation

def prompt_rows(rows: list[dict], family: tuple[str, ...] = prompts.PROMPT_ABLATION) -> list[dict]:
    """Every run of a (model, dataset) that has runs with the family's prompts, its zero-shot main run included
    (family: the prompt ablation, or the JSON protocols of the GBNF ablation)."""
    keys = {(r["model"], r["dataset"]) for r in rows if r["prompt"] in family}
    return [r for r in rows if (r["model"], r["dataset"]) in keys and r["prompt"] in (prompts.DEFAULT, *family)]


def prompt_comparisons(root: Path, rows: list[dict], version: str, scoring: str) -> list[dict]:
    """Per model and dataset, McNemar + bootstrap for each PROMPT_PAIRS pair (B vs A), Holm over one dataset."""
    by = {(r["model"], r["prompt"], r["dataset"]): r for r in prompt_rows(rows)}
    out = []
    for ds in sorted({d for _, _, d in by}):
        fam = []
        for model in sorted({m for m, _, d in by if d == ds}):
            for pa, pb in PROMPT_PAIRS:
                a, b = by.get((model, pa, ds)), by.get((model, pb, ds))
                if a and b:
                    x, y = _paired(root, a, b, ds, version, scoring)
                    fam.append({"family": "prompt", "dataset": ds, "model": model, "level": a["level"],
                                "measured_bpw": a["measured_bpw"], "prompt_a": pa, "prompt_b": pb,
                                "n_tasks": len(x), **stats.compare(x, y)})
        for row, p in zip(fam, stats.holm([f["p_value"] for f in fam])):
            row["p_holm"] = p
        out.extend(fam)
    return out


def prompt_gaps(root: Path, rows: list[dict], version: str, scoring: str) -> list[dict]:
    """Does prompt B shrink the gap between the highest level and each lower level that prompt A leaves?
    recovery = gap_A - gap_B (points), with a paired bootstrap CI over the tasks all four runs share."""
    by = {(r["model"], r["prompt"], r["dataset"]): r for r in prompt_rows(rows)}
    out = []
    for ds in sorted({d for _, _, d in by}):
        for pa, pb in PROMPT_PAIRS:
            models = [m for m, p, d in by if d == ds and p == pa and (m, pb, ds) in by]
            models.sort(key=lambda m: -(by[(m, pa, ds)]["measured_bpw"] or 0))
            for low in models[1:]:
                runs = [by[(models[0], pa, ds)], by[(low, pa, ds)], by[(models[0], pb, ds)], by[(low, pb, ds)]]
                passes = [task_passes(root, r["artifact"], ds, version, scoring) for r in runs]
                ids = sorted(set.intersection(*(set(p) for p in passes)))
                res = stats.gap_change_ci(*([p[t] for t in ids] for p in passes))
                out.append({"dataset": ds, "model_high": models[0], "model_low": low, "level_low": runs[1]["level"],
                            "prompt_a": pa, "prompt_b": pb, "n_tasks": len(ids), **res})
    return out


def prompt_cost(root: Path, rows: list[dict], version: str) -> list[dict]:
    """Tokens and time per prompt from the stored generations of exactly this data version's prompts.
    time_per_solved_s = generation wall time over all tasks / tasks passed (plus tests)."""
    import statistics

    from harness import benchmarks, postprocess
    out = []
    for r in prompt_rows(rows):
        b = benchmarks.get(r["dataset"], r["prompt"])
        raw = root / "raw" / r["artifact"] / f"{b.gen_group(r['dataset'])}.jsonl"
        if not raw.exists():
            continue
        gens = {(g["task_id"], g["prompt_sha256"]): g for g in map(json.loads, raw.read_text().splitlines())}
        recs = b.selection(r["dataset"])[version]
        chosen = [gens[k] for k in ((x["task_id"], postprocess.prompt_sha256(b.render(x))) for x in recs) if k in gens]
        if not chosen:
            continue
        n_passed = round(r["pass1_plus"] * r["n_tasks"] / 100)
        wall_s = sum(g["wall_ms"] for g in chosen) / 1000
        ttft = [g["ttft_ms"] for g in chosen if g.get("ttft_ms") is not None]
        out.append({"artifact": r["artifact"], "model": r["model"], "prompt": r["prompt"], "level": r["level"],
                    "dataset": r["dataset"], "n": len(chosen),
                    "prompt_tokens_mean": statistics.mean(g["n_prompt_tokens"] for g in chosen),
                    "output_tokens_mean": statistics.mean(g["n_tokens"] for g in chosen),
                    "hit_limit_share": sum(g["finish_reason"] == "length" for g in chosen) / len(chosen),
                    "ttft_ms_mean": statistics.mean(ttft) if ttft else None, "wall_s_total": wall_s,
                    "time_per_solved_s": wall_s / n_passed if n_passed else None, "pass1_plus": r["pass1_plus"]})
    return out


# ----------------------------------------------------------------------------------------------- GBNF ablation

JSON_PAIRS = (("json_free", "json_gbnf"), ("qwen_eval", "json_free"), ("qwen_eval", "json_gbnf"),
              ("json_gbnf", "json_gbnf_ex"), ("qwen_eval", "json_gbnf_ex"),
              ("json_free_ex", "json_gbnf_ex"), ("json_free", "json_free_ex"), ("qwen_eval", "json_free_ex"))


def json_output(root: Path, rows: list[dict], version: str) -> list[dict]:
    """Per model and JSON prompt: how often the answer is the JSON object (postprocess.json_answer: strict = the
    whole output, lenient = strict, fenced or embedded), how often its code is escaped twice (postprocess.
    double_escaped), plus Pass@1, output length and truncation. The zero-shot
    main run of the same model is listed for its Pass@1."""
    import statistics

    from harness import benchmarks, postprocess
    out = []
    for r in prompt_rows(rows, prompts.JSON_PROTOCOLS):
        b = benchmarks.get(r["dataset"], r["prompt"])
        raw = root / "raw" / r["artifact"] / f"{b.gen_group(r['dataset'])}.jsonl"
        gens = {(g["task_id"], g["prompt_sha256"]): g for g in map(json.loads, raw.read_text().splitlines())}
        recs = b.selection(r["dataset"])[version]
        chosen = [gens[k] for k in ((x["task_id"], postprocess.prompt_sha256(b.render(x))) for x in recs) if k in gens]
        answers = [postprocess.json_answer(g["completion"]) for g in chosen]
        how = [h for _, h in answers]
        row = {"artifact": r["artifact"], "model": r["model"], "prompt": r["prompt"], "level": r["level"],
               "measured_bpw": r["measured_bpw"], "dataset": r["dataset"], "n": len(chosen),
               "pass1_plus": r["pass1_plus"],
               "output_tokens_mean": statistics.mean(g["n_tokens"] for g in chosen),
               "hit_limit_share": sum(g["finish_reason"] == "length" for g in chosen) / len(chosen)}
        if r["prompt"] in prompts.JSON_PROTOCOLS:
            row.update({f"json_{k}": how.count(k) / len(how) for k in ("strict", "fenced", "embedded", "none")},
                       json_lenient=1 - how.count("none") / len(how),
                       json_double_escaped=sum(o is not None and postprocess.double_escaped(o["code"])
                                               for o, _ in answers) / len(answers))
        out.append(row)
    return sorted(out, key=lambda x: (x["dataset"], -(x["measured_bpw"] or 0), x["prompt"]))


def json_comparisons(root: Path, rows: list[dict], version: str, scoring: str) -> list[dict]:
    """McNemar + bootstrap per model for each JSON_PAIRS pair (B vs A), Holm over one dataset."""
    by = {(r["model"], r["prompt"], r["dataset"]): r for r in prompt_rows(rows, prompts.JSON_PROTOCOLS)}
    out = []
    for ds in sorted({d for _, _, d in by}):
        fam = []
        for model in sorted({m for m, _, d in by if d == ds}):
            for pa, pb in JSON_PAIRS:
                a, b = by.get((model, pa, ds)), by.get((model, pb, ds))
                if a and b:
                    x, y = _paired(root, a, b, ds, version, scoring)
                    fam.append({"family": "json", "dataset": ds, "model": model, "level": a["level"],
                                "measured_bpw": a["measured_bpw"], "prompt_a": pa, "prompt_b": pb,
                                "n_tasks": len(x), **stats.compare(x, y)})
        for row, p in zip(fam, stats.holm([f["p_value"] for f in fam])):
            row["p_holm"] = p
        out.extend(fam)
    return out


def plot_prompts(rows: list[dict], path: Path) -> None:
    """Pass@1 (plus) against measured bpw, one line per prompt."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = prompt_rows(rows)
    datasets = sorted({r["dataset"] for r in rows})
    fig, axes = plt.subplots(1, len(datasets), figsize=(7.16, 2.6), squeeze=False)
    shown = [p for p in PROMPT_STYLE if any(r["prompt"] == p for r in rows)]
    for ax, ds in zip(axes[0], datasets):
        for p in shown:
            pts = sorted((r["measured_bpw"], r["pass1_plus"]) for r in rows if r["dataset"] == ds and r["prompt"] == p)
            marker, style = PROMPT_STYLE[p]
            ax.plot([x for x, _ in pts], [y for _, y in pts], marker=marker, linestyle=style, color="black",
                    linewidth=0.8, markersize=3.8, markeredgewidth=0.6,
                    markerfacecolor="white" if p != prompts.DEFAULT else "black")
        ax.set_xlabel("Measured bits per weight (bpw)")
        ax.set_ylabel("7B Pass@1 (%)" if ds == datasets[0] else "")
        ax.set_title(DATASET_TITLE.get(ds, ds))
        ax.grid(True, linewidth=0.3, color="0.85")
    handles = [plt.Line2D([], [], marker=PROMPT_STYLE[p][0], linestyle=PROMPT_STYLE[p][1], color="black",
                          linewidth=0.8, markersize=4, markerfacecolor="white" if p != prompts.DEFAULT else "black",
                          label=PROMPT_LABEL.get(p, p)) for p in shown]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=6.5, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, metadata={"CreationDate": None})   # no timestamp: an unchanged figure stays byte-identical
    plt.close(fig)


def model_bytes(path: str) -> int:
    """Size of the weights on disk: the GGUF file, or the .safetensors files of an EXL2 or AWQ folder."""
    p = Path(path)
    return p.stat().st_size if p.is_file() else sum(f.stat().st_size for f in p.glob("*.safetensors"))


def _tensor_bytes(path: str) -> dict[str, int]:
    """Bytes per tensor name, from the GGUF tensor table or the safetensors headers (no weights are loaded)."""
    p = Path(path)
    if p.is_file():
        import gguf
        return {t.name: int(t.n_bytes) for t in gguf.GGUFReader(str(p)).tensors}
    out = {}
    for f in p.glob("*.safetensors"):
        with open(f, "rb") as fh:
            header = json.loads(fh.read(int.from_bytes(fh.read(8), "little")))
        out.update({k: v["data_offsets"][1] - v["data_offsets"][0] for k, v in header.items() if k != "__metadata__"})
    return out


def embedding_bytes(path: str) -> int:
    """Bytes of the input embedding table when the model has a separate output head (7B, 14B). Decoding a token reads
    one row of it, not the table, so it is not part of the bytes read per token. 0 when the embeddings are tied
    (3B): the head then reads the whole matrix every token."""
    t = _tensor_bytes(path)
    if "token_embd.weight" in t:                                    # GGUF
        return t["token_embd.weight"] if "output.weight" in t else 0
    head = any(k.startswith("lm_head.") for k in t)
    return t.get("model.embed_tokens.weight", 0) if head else 0


def speed_rows(root: Path) -> list[dict]:
    """One row per artifact from the speed passes: means over passes (std over all reps), the decode roofline
    (bandwidth / weight bytes read per token) and the power state each pass ran in."""
    out = []
    for artifact, runs in speed.load_results(root).items():
        c = runs[0].config
        tps = [metrics.mean_std(list(r.decode_tps))[0] for r in runs]
        ttft = [metrics.mean_std(list(r.ttft_ms))[0] for r in runs]
        spread = lambda v: (max(v) - min(v)) / (sum(v) / len(v))
        size_b = model_bytes(c.model_path) if Path(c.model_path).exists() else None
        read_b = size_b - embedding_bytes(c.model_path) if size_b else None     # weights read per decoded token
        roof = metrics.decode_roofline_tps(read_b) if read_b else None
        mean_tps = sum(tps) / len(tps)
        polls = [r.gpu.get("poll", {}).get("slowdown_share", {}) for r in runs]
        out.append({"artifact": artifact, "backend": c.backend, "size": c.size, "format": c.fmt, "level": c.level,
                    "measured_bpw": c.measured_bpw, "n_passes": len(runs),
                    "decode_tps": round(mean_tps, 2),
                    "decode_tps_std": round(metrics.mean_std([x for r in runs for x in r.decode_tps])[1], 2),
                    "ttft_ms": round(sum(ttft) / len(ttft), 2),
                    "ttft_ms_std": round(metrics.mean_std([x for r in runs for x in r.ttft_ms])[1], 2),
                    "pass_spread_tps": round(spread(tps), 4), "pass_spread_ttft": round(spread(ttft), 4),
                    "passes_disagree": len(runs) > 1 and max(spread(tps), spread(ttft)) > PASS_DISAGREE,
                    "vram_loaded_gib": round(max(r.vram_loaded_mib for r in runs) / 1024, 3),
                    "vram_peak_gib": round(max(r.vram_peak_mib for r in runs) / 1024, 3),     # whole run, load too
                    "vram_gen_gib": round(max(r.gpu.get("poll", {}).get("vram_gen_peak_mib") or r.vram_peak_mib
                                             for r in runs) / 1024, 3),           # after load: steady state
                    "model_gb": round(size_b / 1e9, 3) if size_b else None,
                    "read_per_token_gb": round(read_b / 1e9, 3) if read_b else None,
                    "roofline_tps": round(roof, 1) if roof else None,
                    "roofline_share": round(mean_tps / roof, 3) if roof else None,
                    "power_limit_w": min(r.gpu.get("before", {}).get("power_limit_w") or 0 for r in runs),
                    "platform_profile": ",".join(sorted({str(r.gpu.get("before", {}).get("platform_profile"))
                                                         for r in runs})),
                    "power_capped_s": max((r.gpu.get("power_capped_s") or 0) for r in runs),
                    "sw_power_cap_share": max((p.get("sw_power_cap") or 0) for p in polls),
                    "thermal_share": max(max(p.get("sw_thermal") or 0, p.get("hw_thermal") or 0) for p in polls)})
    return out


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k.startswith("err_"), k))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


DATASET_ORDER = ("humaneval", "mbpp", "bcb_full", "bcb_hard", "decode_tps", "ttft_ms", "vram_gen_gib")
DATASET_TITLE = {"humaneval": "HumanEval+", "mbpp": "MBPP+", "bcb_full": "BigCodeBench-Instruct Full",
                 "bcb_hard": "BigCodeBench-Instruct Hard", "decode_tps": "Decode speed (tokens/s)",
                 "ttft_ms": "Time to first token (ms)", "vram_gen_gib": "Peak VRAM in generation (GiB)"}
SPEED_METRICS = ("decode_tps", "ttft_ms", "vram_gen_gib")    # columns of the speed figure
PASS_DISAGREE = 0.05        # flag a config whose passes differ by more than 5% in decode speed or TTFT
SIZE_ORDER = ("3b", "7b", "14b")
# Published 16-bit Instruct scores, Qwen2.5-Coder technical report: plus scores for EvalPlus.
PUBLISHED_16BIT = {"3b": {"humaneval": 80.5, "mbpp": 62.4, "bcb_full": 35.8, "bcb_hard": 14.2},
                   "7b": {"humaneval": 84.1, "mbpp": 71.7, "bcb_full": 41.0, "bcb_hard": 18.2},
                   "14b": {"humaneval": 87.2, "mbpp": 72.8, "bcb_full": 48.4, "bcb_hard": 22.2}}
# Plot series, black and white: (label, marker, face, line). Lines join the main ladder of each format (GGUF
# without imatrix, EXL2 and AWQ with code calibration); calibration and tensor variants are markers without lines.
SERIES = {
    "gguf":     ("GGUF k-quants",               "o", "black", "-"),
    "exl2":     ("EXL2, code calib.",           "s", "black", "--"),
    "awq":      ("AWQ w4g128, code calib.",     "^", "black", "none"),
    "gguf_im":  ("GGUF + code imatrix",         "o", "white", "none"),
    "wiki":     ("WikiText calib.",             "D", "0.6",   "none"),
    "g1q8":     ("GGUF, gate 1 at Q8_0",        "P", "black", "none"),
    "g1q8_im":  ("GGUF, gate 1 at Q8_0 + imatrix", "P", "white", "none"),
    "official": ("Qwen official GGUF",          "*", "black", "none"),
}


def series_key(r: dict) -> str:
    """Which plot series a config belongs to (see SERIES)."""
    a, fmt = r["artifact"], r["format"]
    if a.startswith("official-"):
        return "official"
    if a.endswith("wiki_v1"):
        return "wiki"
    if "g1q8" in a:
        return "g1q8_im" if "-im-" in a else "g1q8"
    if fmt == "gguf" and "-im-" in a:
        return "gguf_im"
    return fmt


def _ordered(values: set, order: tuple) -> list:
    """Known values in the given order, unknown ones after them, sorted."""
    return [v for v in order if v in values] + sorted(values - set(order))


def plot(rows: list[dict], y: str, ylabel: str, path: Path, references: bool = False, min_span: float = 10.0,
         logy: bool = False, titles: dict | None = None) -> None:
    """One row of panels per model size, one column per dataset, one x range for all. With references, the 16-bit
    runs become horizontal lines (ours solid gray, the published one dotted) so the x axis stays on the quantized
    range. Every y axis spans at least min_span units, so a fraction of a point never looks like a cliff (not with
    logy, a log y axis for values that span orders of magnitude). titles overrides the column titles."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker

    rows = [r for r in rows if r.get(y) is not None and r["measured_bpw"]]
    sizes = _ordered({r["size"] for r in rows}, SIZE_ORDER)
    datasets = _ordered({r["dataset"] for r in rows}, DATASET_ORDER)
    if not rows:
        return
    with plt.rc_context({"font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5,
                         "ytick.labelsize": 6.5}):
        fig, axes = plt.subplots(len(sizes), len(datasets), figsize=(7.16, 1.75 * len(sizes) + 0.6),
                                 squeeze=False, sharex=True)
        xs = [r["measured_bpw"] for r in rows if not (references and r["level"] == "BF16")]
        axes[0][0].set_xlim(min(xs) - 0.4, max(xs) + 0.4)
        used = set()
        for i, size in enumerate(sizes):
            for j, ds in enumerate(datasets):
                ax = axes[i][j]
                cell = [r for r in rows if r["size"] == size and r["dataset"] == ds]
                if references:
                    for r in [r for r in cell if r["level"] == "BF16"]:
                        ax.axhline(r[y], color="0.55", linewidth=0.9, zorder=1)
                        used.add("ours16")
                    if ds in PUBLISHED_16BIT.get(size, {}):
                        ax.axhline(PUBLISHED_16BIT[size][ds], color="black", linewidth=0.8, linestyle=":", zorder=1)
                        used.add("pub16")
                    cell = [r for r in cell if r["level"] != "BF16"]
                for key, (label, marker, face, line) in SERIES.items():
                    pts = sorted((r["measured_bpw"], r[y]) for r in cell if series_key(r) == key)
                    if not pts:
                        continue
                    used.add(key)
                    ax.plot([p[0] for p in pts], [p[1] for p in pts], marker=marker, markerfacecolor=face,
                            markeredgecolor="black", markeredgewidth=0.6, color="black", linestyle=line,
                            linewidth=0.8, markersize=5 if marker == "*" else 3.8, zorder=3)
                lo, hi = ax.get_ylim()
                if logy:
                    ax.set_yscale("log")
                    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
                elif hi - lo < min_span:
                    mid = (lo + hi) / 2
                    ax.set_ylim(mid - min_span / 2, mid + min_span / 2)
                ax.grid(True, linewidth=0.3, color="0.85")
                if i == 0:
                    ax.set_title({**DATASET_TITLE, **(titles or {})}.get(ds, ds))
                if i == len(sizes) - 1:
                    ax.set_xlabel("Measured bits per weight (bpw)")
                if j == 0:
                    ax.set_ylabel(f"{size.upper()}\n{ylabel}")
        handles = [plt.Line2D([], [], marker=SERIES[k][1], markerfacecolor=SERIES[k][2], markeredgecolor="black",
                              color="black", linestyle=SERIES[k][3], linewidth=0.8, markersize=4, label=SERIES[k][0])
                   for k in SERIES if k in used]
        if "ours16" in used:
            handles.append(plt.Line2D([], [], color="0.55", linewidth=0.9, label="BF16 (measured)"))
        if "pub16" in used:
            handles.append(plt.Line2D([], [], color="black", linestyle=":", linewidth=0.8,
                                      label="16-bit (published)"))
        fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=6.5, columnspacing=1.2)
        fig.tight_layout(rect=(0, 0.035 * (1 + (len(handles) - 1) // 5) + 0.02, 1, 1))
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, metadata={"CreationDate": None})
        plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", default=str(RESULTS))
    ap.add_argument("--figures", default=str(FIGURES))
    ap.add_argument("--version", default="primary", choices=["primary", "secondary"])
    ap.add_argument("--scoring", default="sanitized", choices=["sanitized", "raw"])
    a = ap.parse_args(argv)
    root, figs = Path(a.results), Path(a.figures)
    rows = summary_rows(load_metrics(root), a.version, a.scoring)
    if not rows:
        raise SystemExit(f"no metrics in {root / 'metrics'}")
    tag = f"{a.version}-{a.scoring}"
    write_csv(root / f"summary-{tag}.csv", rows)
    comp = comparisons(root, rows, a.version, a.scoring)
    if comp:
        write_csv(root / f"comparisons-{tag}.csv", comp)
    main_rows = [r for r in rows if r["prompt"] == prompts.DEFAULT]
    plot(main_rows, "pass1_plus", "Pass@1 (%)", figs / f"pass1_vs_bpw-{tag}.pdf", references=True)
    sp = speed_rows(root)
    if sp:
        write_csv(root / "speed_summary.csv", sp)
        plot([{**r, "dataset": m, "value": r[m]} for r in sp for m in SPEED_METRICS], "value", "",
             figs / "speed_vs_bpw.pdf", references=True, min_span=0.0)
    if prompt_rows(rows):
        write_csv(root / f"prompt_comparisons-{tag}.csv", prompt_comparisons(root, rows, a.version, a.scoring))
        write_csv(root / f"prompt_gaps-{tag}.csv", prompt_gaps(root, rows, a.version, a.scoring))
        write_csv(root / f"prompt_cost-{tag}.csv", prompt_cost(root, rows, a.version))
        plot_prompts(rows, figs / f"pass1_by_prompt-{tag}.pdf")
    if prompt_rows(rows, prompts.JSON_PROTOCOLS):
        write_csv(root / f"json_output-{tag}.csv", json_output(root, rows, a.version))
        write_csv(root / f"json_comparisons-{tag}.csv", json_comparisons(root, rows, a.version, a.scoring))
    for r in rows:
        print(f"{r['artifact']:42s} {r['dataset']:9s} bpw {r['measured_bpw']:6.2f}  plus {r['pass1_plus']:5.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
