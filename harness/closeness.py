"""Closeness to BF16 for every quantized model: perplexity and KL divergence.

  .venv/bin/python -m harness.closeness

All numbers come from the same procedure: llama-perplexity's BF16 reference logits (work/gguf/<size>/kld/), 512-token
chunks, 50 chunks, second half of each chunk scored, on held-out code and WikiText. GGUF quants were measured by
llama-perplexity itself (scripts/sanity/check_gguf.sh), AWQ by llama-perplexity on a BF16 GGUF of the dequantized AWQ
weights (scripts/sanity/kld_awq.sh), EXL2 by a reader of the same reference file (scripts/sanity/kld_exl2.py).
This module only parses those logs. It writes results/kld_summary.csv (one row per model and text, with measured bpw
and the EvalPlus Pass@1 of the same model) and figures/kld_vs_bpw.pdf, and prints the rank correlation between KLD
on code and Pass@1 per size.
"""
from __future__ import annotations

import csv
import re
from pathlib import Path

from harness import report
from quantize.common import ROOT

LOGS = ROOT / "logs"
TEXTS = {"code_heldout": "Held-out code", "wiki_test": "WikiText"}
# (log file, size, artifact prefix). Each log line names the model after the prefix.
SOURCES = (
    ("sanity_3b_gguf.log", "3b", "qwc3b-gguf-"),
    ("sanity_7b_gguf.log", "7b", "qwc7b-gguf-"),
    ("check_14b_gguf.log", "14b", "qwc14b-gguf-"),      # code_heldout only, no text field
    ("check_14b_rest.log", "14b", "qwc14b-gguf-"),      # "WIKI KLD" lines
    ("sanity_3b_official.log", "3b", "official-qwen2.5-coder-3b-instruct-"),
    ("kld/kld_awq_3b.log", "3b", "qwc3b-"),
    ("kld/kld_awq_7b.log", "7b", "qwc7b-"),
    ("kld/kld_awq_14b.log", "14b", "qwc14b-"),
    ("kld/kld_exl2.log", None, ""),                     # full artifact names; size from the name
)
LINE = re.compile(r"^(WIKI )?KLD (\S+)(?: (\S+))? \|(.*)$")
FIELDS = {"ppl_base": r"Mean PPL\(base\) ?: ([\d.]+)", "ppl_q": r"Mean PPL\(Q\) ?: ([\d.]+)",
          "kld": r"Mean KLD: ([\d.]+)", "kld_unc": r"Mean KLD: [\d.]+ ± ([\d.]+)", "same_top": r"Same top p: ([\d.]+)"}


def parse_line(line: str) -> dict | None:
    """One KLD log line -> {name, text, ppl_base, ppl_q, kld, kld_unc, same_top}; None for other lines."""
    m = LINE.match(line.strip())
    if not m:
        return None
    wiki, name, text, rest = m.groups()
    text = "wiki_test" if wiki else (text or "code_heldout")
    row = {"name": name, "text": text.replace("-c512", "")}
    for k, pat in FIELDS.items():
        f = re.search(pat, rest)
        row[k] = float(f.group(1)) if f else None
    return row


def load(logs: Path = LOGS) -> list[dict]:
    """Every KLD line of the source logs, as rows keyed by artifact name and text (later lines win)."""
    out: dict[tuple, dict] = {}
    for fname, size, prefix in SOURCES:
        path = logs / fname
        if not path.exists():
            continue
        for line in path.read_text().splitlines():
            r = parse_line(line)
            if r is None:
                continue
            name = r.pop("name")
            if size is None:        # the name is the full artifact; first EXL2 lines (short names) were rerun
                m = re.match(r"qwc(\d+b)-", name)
                if not m:
                    continue
                artifact, row_size = name, m.group(1)
            else:
                artifact, row_size = prefix + name.replace("official-", ""), size
            out[(artifact, r["text"])] = {"artifact": artifact, "size": row_size, **r}
    base = {(r["size"], r["text"]): r["ppl_base"] for r in out.values() if r["ppl_base"]}
    for r in out.values():      # some GGUF and official lines have no PPL(base): take it from the same size and text
        r["ppl_base"] = r["ppl_base"] or base.get((r["size"], r["text"]))
    return list(out.values())


def joined(rows: list[dict], results: Path = report.RESULTS) -> list[dict]:
    """Add format, level, measured bpw (speed summary) and EvalPlus plus Pass@1 (main summary) to each row."""
    with open(results / "speed_summary.csv") as f:
        speed = {r["artifact"]: r for r in csv.DictReader(f)}
    with open(results / "summary-primary-sanitized.csv") as f:
        pass1 = {(r["artifact"], r["dataset"]): float(r["pass1_plus"]) for r in csv.DictReader(f)
                 if r["prompt"] == "qwen_eval"}
    out = []
    for r in rows:
        s = speed[r["artifact"]]
        out.append({**r, "format": s["format"], "level": s["level"], "measured_bpw": float(s["measured_bpw"]),
                    "he_plus": pass1.get((r["artifact"], "humaneval")), "mbpp_plus": pass1.get((r["artifact"], "mbpp"))})
    return sorted(out, key=lambda r: (report.SIZE_ORDER.index(r["size"]), r["text"], -r["measured_bpw"], r["artifact"]))


def spearman(x: list[float], y: list[float]) -> float:
    """Spearman rank correlation (average ranks for ties)."""
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2
            i = j + 1
        return r
    rx, ry = ranks(x), ranks(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    return cov / (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5


def main() -> int:
    rows = joined(load())
    report.write_csv(report.RESULTS / "kld_summary.csv", rows)
    report.plot([{**r, "dataset": r["text"]} for r in rows], "kld", "Mean KLD to BF16 (nats)",
                report.FIGURES / "kld_vs_bpw.pdf", logy=True, titles=TEXTS)
    for size in report.SIZE_ORDER:
        code = [r for r in rows if r["size"] == size and r["text"] == "code_heldout"]
        for ds in ("he_plus", "mbpp_plus"):
            pts = [(r["kld"], r[ds]) for r in code if r[ds] is not None]
            if len(pts) > 2:
                rho = spearman([p[0] for p in pts], [p[1] for p in pts])
                print(f"{size:4s} KLD(code) vs {ds:9s} Pass@1: Spearman {rho:+.2f} over {len(pts)} models")
    for r in rows:
        print(f"{r['artifact']:42s} {r['text']:13s} bpw {r['measured_bpw']:6.3f}  PPL {r['ppl_q']:8.4f}  "
              f"KLD {r['kld']:8.5f}  top {r['same_top']:6.2f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
