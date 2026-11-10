import math

import numpy as np
import pytest
from statsmodels.stats.contingency_tables import mcnemar as sm_mcnemar
from statsmodels.stats.multitest import multipletests

from harness import metrics, stats


def test_pass_at_k_known_values():
    assert metrics.pass_at_k(1, 1, 1) == 1.0
    assert metrics.pass_at_k(1, 0, 1) == 0.0
    assert metrics.pass_at_k(10, 3, 1) == pytest.approx(0.3)
    # 1 - C(7,2)/C(10,2) = 1 - 21/45
    assert metrics.pass_at_k(10, 3, 2) == pytest.approx(1 - 21 / 45)
    assert metrics.pass_at_k(5, 4, 2) == 1.0          # n - c < k
    assert metrics.pass_at_k(200, 50, 10) == pytest.approx(1 - math.comb(150, 10) / math.comb(200, 10))


@pytest.mark.parametrize("n,c,k", [(5, 6, 1), (5, -1, 1), (5, 2, 0), (5, 2, 6)])
def test_pass_at_k_rejects_bad_input(n, c, k):
    with pytest.raises(ValueError):
        metrics.pass_at_k(n, c, k)


def test_pass_at_1_one_task_is_0_61_points_on_humaneval():
    assert metrics.pass_at_1([True] * 164) == 100.0
    assert metrics.pass_at_1([True] * 163 + [False]) == 99.39
    assert round(100 - metrics.pass_at_1([True] * 163 + [False]), 2) == 0.61
    with pytest.raises(ValueError):
        metrics.pass_at_1([])


def test_mean_std_roofline_kv_bpw():
    assert metrics.mean_std([2.0, 4.0]) == (3.0, pytest.approx(math.sqrt(2)))
    assert metrics.mean_std([5.0]) == (5.0, 0.0)
    with pytest.raises(ValueError):
        metrics.mean_std([])
    assert metrics.decode_roofline_tps(4.32e9) == pytest.approx(100.0)
    with pytest.raises(ValueError):
        metrics.decode_roofline_tps(0)
    # Qwen2.5-7B: 28 layers, 4 KV heads, head dim 128, 4096 ctx, FP16 -> 224 MiB
    assert metrics.kv_cache_bytes(28, 4, 128, 4096) == 234_881_024
    assert metrics.measured_bpw(1_000, 1_000) == 8.0
    assert metrics.tokens_per_solved_task(300, 3) == 100.0
    assert metrics.tokens_per_solved_task(300, 0) == math.inf


def _table(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return [[np.sum(a & b), np.sum(a & ~b)], [np.sum(~a & b), np.sum(~a & ~b)]]


def test_mcnemar_exact_matches_statsmodels():
    a = [True] * 20 + [True] * 7 + [False] * 2 + [False] * 5
    b = [True] * 20 + [False] * 7 + [True] * 2 + [False] * 5
    r = stats.mcnemar(a, b)
    ref = sm_mcnemar(_table(a, b), exact=True)
    assert (r["b"], r["c"], r["method"]) == (7, 2, "exact")
    assert r["p_value"] == pytest.approx(ref.pvalue)


def test_mcnemar_chi2_matches_statsmodels():
    rng = np.random.default_rng(1)
    a = list(rng.random(400) < 0.8)
    b = [x if rng.random() < 0.85 else not x for x in a]
    r = stats.mcnemar(a, b)
    ref = sm_mcnemar(_table(a, b), exact=False, correction=True)
    assert r["method"] == "chi2_cc" and r["b"] + r["c"] >= 25
    assert r["statistic"] == pytest.approx(ref.statistic)
    assert r["p_value"] == pytest.approx(ref.pvalue)


def test_mcnemar_edge_cases():
    same = [True, False, True]
    assert stats.mcnemar(same, same) == {"b": 0, "c": 0, "statistic": 0.0, "p_value": 1.0, "method": "none"}
    with pytest.raises(ValueError):
        stats.mcnemar([True], [True, False])
    with pytest.raises(ValueError):
        stats.mcnemar([], [])


def test_bootstrap_ci_contains_delta_and_is_reproducible():
    a = [True] * 150 + [False] * 14
    b = [True] * 140 + [False] * 24
    r1, r2 = stats.paired_bootstrap_ci(a, b, n_boot=2000), stats.paired_bootstrap_ci(a, b, n_boot=2000)
    assert r1 == r2
    assert r1["delta"] == pytest.approx(100 * (140 - 150) / 164)
    assert r1["ci_low"] <= r1["delta"] <= r1["ci_high"] < 0
    same = stats.paired_bootstrap_ci(a, a, n_boot=500)
    assert (same["delta"], same["ci_low"], same["ci_high"]) == (0.0, 0.0, 0.0)


def test_holm_matches_statsmodels():
    p = [0.01, 0.04, 0.03, 0.2, 0.001]
    assert stats.holm(p) == pytest.approx(list(multipletests(p, method="holm")[1]))
    assert stats.holm([]) == []
    assert stats.holm([0.6, 0.7]) == [1.0, 1.0]


def test_compare_merges_both():
    r = stats.compare([True, True, False], [True, False, False], n_boot=200)
    assert {"b", "c", "p_value", "delta", "ci_low", "ci_high"} <= set(r)
