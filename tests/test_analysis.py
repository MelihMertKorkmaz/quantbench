"""Failure analysis: bins, leave-one-out difficulty, BigCodeBench test-case counts (stored files only, no Docker)."""
import csv
import json

import pytest

from harness import analysis, bench, dto
from harness.benchmarks import bigcodebench as bcb
from harness.sandbox import bigcodebench as sandbox


def test_code_lines_skips_blank_and_comment_lines():
    assert analysis.code_lines("x = 1\n\n    # note\n    return x  # kept\n") == 2


def test_bins_put_edge_values_in_the_upper_bin():
    assert [analysis.bin_of(v, (3, 4)) for v in (2, 3, 4, 6)] == [0, 1, 2, 2]
    assert analysis.quartile_edges(range(1, 9)) == (2.75, 4.5, 6.25)
    assert analysis.quartile_edges([5] * 10) == (5.0,)                 # equal values: one edge, two bins at most


def test_range_labels():
    assert analysis.range_labels({"a": 1, "b": 4, "c": 9}, {"a": 0, "b": 0, "c": 1}) == {0: "1 to 4", 1: "9"}


TEST_SRC = '''
import unittest
class Base(unittest.TestCase):
    def test_shared(self): pass
    def helper(self): pass
class TestCases(Base):
    def setUp(self): pass
    def test_a(self): pass
    def test_b(self): pass
class Other(unittest.TestCase):
    def test_not_run(self): pass
'''


def test_test_methods_follow_testcases_and_its_bases_only():
    assert analysis.test_methods(TEST_SRC) == {"test_shared", "test_a", "test_b"}


def test_failed_methods_maps_subtests_and_counts_fragments():
    methods = frozenset({"test_a", "test_b", "test_c"})
    failed, unmatched = analysis.failed_methods(
        {"test_a": "tb", "test_b (x=1)": "tb", "test_b (x=2)": "tb", "5, y=2)": "tb"}, methods)
    assert failed == {"test_a", "test_b"} and unmatched == 1          # "x=1.5, y=2" split at the dot by the scorer
    assert analysis.failed_methods({"ALL": "name 'np' is not defined"}, methods) == (None, 0)
    assert analysis.failed_methods({}, methods) == (None, 0)          # timeout: no per-test result


def test_every_bcb_task_has_test_methods():
    assert all(analysis.test_methods(r["test"]) for r in bcb.load("bcb_full"))


def _write(root, artifact, ds, rows, level="Q4_K_M", bpw=4.9, size="3b"):
    cfg = dto.RunConfig(artifact=artifact, model_path="m", backend="llamacpp", size=size, fmt="gguf", level=level,
                        measured_bpw=bpw, protocol=bench.protocol("qwen_eval"))
    d = root / "eval" / artifact / f"{ds}-primary"
    d.mkdir(parents=True, exist_ok=True)
    res = [dto.TaskResult(task_id=t, dataset=ds, data_version="primary", scoring="sanitized", base_passed=p,
                          plus_passed=p, error_type=e) for t, p, e in rows]
    (d / "task_results-sanitized.jsonl").write_text("".join(r.model_dump_json() + "\n" for r in res))
    n = len(rows)
    m = dto.ConfigMetrics(config=cfg, dataset=ds, data_version="primary", scoring="sanitized", n_tasks=n,
                          pass1_base=100 * sum(p for _, p, _ in rows) / n,
                          pass1_plus=100 * sum(p for _, p, _ in rows) / n, errors={}, n_blocked=0,
                          started="t", finished="t")
    f = root / "metrics" / f"{artifact}.json"
    f.parent.mkdir(exist_ok=True)
    old = json.loads(f.read_text()) if f.exists() else []
    f.write_text(json.dumps(old + [m.model_dump(mode="json")]))
    return d


def test_breakdown_bins_reference_delta_and_leave_one_out(tmp_path):
    ids = [f"HumanEval/{i}" for i in range(164)]
    feats = analysis.task_features("humaneval", "primary")
    edge = analysis.quartile_edges(f["prompt_tokens"] for f in feats.values())[-1]
    long_ = {t for t in ids if feats[t]["prompt_tokens"] >= edge}         # the longest quarter
    _write(tmp_path, "ref", "humaneval", [(t, True, "passed") for t in ids], level="BF16", bpw=16.0)
    _write(tmp_path, "q2", "humaneval", [(t, t not in long_, "passed" if t not in long_ else "syntax") for t in ids],
           level="Q2_K", bpw=3.2)
    for i in range(4):                                                    # 6 configs: leave-one-out has 5 others
        _write(tmp_path, f"q{4 + i}", "humaneval",
               [(t, t != "HumanEval/0", "passed" if t != "HumanEval/0" else "wrong_output") for t in ids])
    assert analysis.main(["--results", str(tmp_path), "--figures", str(tmp_path / "fig")]) == 0
    rows = list(csv.DictReader(open(tmp_path / "analysis" / "breakdown-primary-sanitized.csv")))
    q2 = {r["bin"]: r for r in rows if r["artifact"] == "q2" and r["factor"] == "prompt_tokens"}
    assert sorted(q2) == ["0", "1", "2", "3"]
    assert float(q2["3"]["pass1"]) == 0 and int(q2["3"]["err_syntax"]) == int(q2["3"]["n"]) == len(long_)
    assert float(q2["3"]["delta_vs_ref"]) == -100 and float(q2["0"]["delta_vs_ref"]) == 0
    assert q2["3"]["reference"] == "ref"
    # leave-one-out: for "ref", HumanEval/0 is solved by 1 of 5 others (q2), so it lands in the 0 to 25% bin
    loo = {r["bin"]: r for r in rows if r["artifact"] == "ref" and r["factor"] == "solve_rate"}
    assert loo["0"]["n"] == "1" and loo["0"]["bin_label"] == "0 to 25%"
    assert not any(r["factor"] == "libraries" for r in rows)              # HumanEval tasks declare no libraries
    assert (tmp_path / "fig" / "breakdown_prompt_tokens-primary-sanitized.pdf").stat().st_size > 1000


def test_solve_rate_needs_enough_other_configs():
    passes = {a: {"t": True} for a in "abcde"}
    assert analysis.solve_rate_bins(passes, "a") is None                  # 4 others < MIN_OTHERS
    passes["f"] = {"t": False}
    assert analysis.solve_rate_bins(passes, "a") == {"t": 3}              # 4 of 5 = 80%


def test_bcb_test_rates(tmp_path):
    recs = {r["task_id"]: r for r in bcb.load("bcb_full")}
    t = ["BigCodeBench/0", "BigCodeBench/1", "BigCodeBench/2", "BigCodeBench/3"]
    n = {k: len(analysis.test_methods(recs[k]["test"])) for k in t}
    first = sorted(analysis.test_methods(recs[t[1]]["test"]))[0]
    d = _write(tmp_path, "m", "bcb_full", [(t[0], True, "passed"), (t[1], False, "wrong_output"),
                                           (t[2], False, "runtime"), (t[3], False, "blocked")])
    scorer = {"eval": {t[0]: [{"status": "pass", "details": {}}],
                       t[1]: [{"status": "fail", "details": {first: "AssertionError"}}],
                       t[2]: [{"status": "fail", "details": {"ALL": "name 'np' is not defined"}}],
                       t[3]: [{"status": "fail", "details": {"ALL": "blocked stub"}}]}}
    sandbox.results_path(d, "bcb_full").write_text(json.dumps(scorer))
    rows = analysis.report.summary_rows(analysis.report.load_metrics(tmp_path), "primary", "sanitized")
    per_config, per_task = analysis.bcb_test_rates(tmp_path, rows, "primary", "sanitized")
    passed = {r["task_id"]: r["n_passed"] for r in per_task}
    assert passed == {t[0]: n[t[0]], t[1]: n[t[1]] - 1, t[2]: 0, t[3]: 0}
    c = per_config[0]
    expect = 100 * (1 + (n[t[1]] - 1) / n[t[1]]) / 4
    assert c["test_rate"] == pytest.approx(expect) and c["n_executed"] == 3 and c["n_failed"] == 3
    assert c["near_miss"] == (1 if (n[t[1]] - 1) / n[t[1]] >= analysis.NEAR_MISS else 0)
    assert analysis.bcb_test_rates(tmp_path, rows, "secondary", "sanitized") == ([], [])
