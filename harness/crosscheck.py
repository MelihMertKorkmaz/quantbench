"""Cross-check of the GGUF speed numbers with llama.cpp's own llama-bench.

  .venv/bin/python -m harness.crosscheck

Reads results/llama_bench/<artifact>.jsonl (scripts/llama_bench.sh: pp512, and tg128 at depth 512) and
results/speed_summary.csv (harness.speed through llama-server), writes results/llama_bench_summary.csv and prints the
differences. Decode compares directly (both: tokens after a 512-token context). TTFT is not measured by llama-bench;
its estimate is the prefill time of 512 tokens plus one decode step. llama-bench repeats prefill back to back, while
harness.speed alternates one short prefill with a decode run, so the two load the power-capped GPU differently.
"""
from __future__ import annotations

import csv
import json

from harness import report
from harness.closeness import spearman


def bench_row(path) -> dict:
    """pp512 and tg128@d512 means (tokens/s) and their std from one llama-bench JSONL file."""
    out = {}
    for line in path.read_text().splitlines():
        r = json.loads(line)
        key = "pp" if r["n_prompt"] else "tg"
        out[f"lb_{key}_tps"], out[f"lb_{key}_std"] = round(r["avg_ts"], 2), round(r["stddev_ts"], 2)
    return out


def rows(results=report.RESULTS) -> list[dict]:
    with open(results / "speed_summary.csv") as f:
        speed = {r["artifact"]: r for r in csv.DictReader(f) if r["backend"] == "llamacpp"}
    out = []
    for path in sorted((results / "llama_bench").glob("*.jsonl")):
        a = path.stem
        s, b = speed[a], bench_row(path)
        ours_tps, ours_ttft = float(s["decode_tps"]), float(s["ttft_ms"])
        lb_ttft = 1000 * (512 / b["lb_pp_tps"] + 1 / b["lb_tg_tps"])
        out.append({"artifact": a, "size": s["size"], "level": s["level"], "measured_bpw": float(s["measured_bpw"]),
                    "decode_tps": ours_tps, **b, "decode_diff_pct": round(100 * (ours_tps / b["lb_tg_tps"] - 1), 2),
                    "ttft_ms": ours_ttft, "lb_ttft_ms": round(lb_ttft, 2),
                    "ttft_diff_pct": round(100 * (ours_ttft / lb_ttft - 1), 2)})
    return sorted(out, key=lambda r: (report.SIZE_ORDER.index(r["size"]), -r["measured_bpw"], r["artifact"]))


def main() -> int:
    rs = rows()
    report.write_csv(report.RESULTS / "llama_bench_summary.csv", rs)
    for r in rs:
        print(f"{r['artifact']:42s} decode ours {r['decode_tps']:7.1f} bench {r['lb_tg_tps']:7.1f} "
              f"({r['decode_diff_pct']:+5.1f}%)  TTFT ours {r['ttft_ms']:6.1f} bench {r['lb_ttft_ms']:6.1f} ms "
              f"({r['ttft_diff_pct']:+5.1f}%)")
    for size in report.SIZE_ORDER:
        sub = [r for r in rs if r["size"] == size]
        if len(sub) > 2:
            d = [r["decode_diff_pct"] for r in sub]
            print(f"{size}: decode diff {min(d):+.1f}% to {max(d):+.1f}%, rank agreement (Spearman) decode "
                  f"{spearman([r['decode_tps'] for r in sub], [r['lb_tg_tps'] for r in sub]):+.2f}, TTFT "
                  f"{spearman([r['ttft_ms'] for r in sub], [r['lb_ttft_ms'] for r in sub]):+.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
