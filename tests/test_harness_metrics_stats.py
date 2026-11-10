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


# Tests added after the first Mutmut run (docs/learn/harness_evaluation.md section 15): each one kills mutants
# that the tests above let survive.

def test_error_messages():
    with pytest.raises(ValueError, match=r"got n=5 c=6 k=1"):
        metrics.pass_at_k(5, 6, 1)
    with pytest.raises(ValueError, match="^no tasks$"):
        metrics.pass_at_1([])
    with pytest.raises(ValueError, match="^no values$"):
        metrics.mean_std([])
    with pytest.raises(ValueError, match="^bytes_per_token must be positive$"):
        metrics.decode_roofline_tps(-1)
    with pytest.raises(ValueError, match="differ in length: 1 vs 2"):
        stats.mcnemar([True], [True, False])
    with pytest.raises(ValueError, match="^no tasks$"):
        stats.paired_bootstrap_ci([], [])


def test_pass_at_1_rounds_to_two_decimals_and_roofline_boundary():
    assert metrics.pass_at_1([True, False, False]) == 33.33
    assert metrics.decode_roofline_tps(1) == metrics.GPU_BANDWIDTH


def test_paired_inputs_are_booleans():
    # 0/1 lists (as read from some result files) give the same answer as booleans
    a = [1] * 30 + [0] * 4
    b = [0] * 10 + [1] * 24
    assert stats.mcnemar(a, b) == stats.mcnemar([bool(x) for x in a], [bool(x) for x in b])
    assert stats.paired_bootstrap_ci(a, b, n_boot=300) == stats.paired_bootstrap_ci(
        [bool(x) for x in a], [bool(x) for x in b], n_boot=300)


def test_mcnemar_exact_below_25_discordant_tasks():
    def run(n01, n10):
        return stats.mcnemar([True] * n01 + [False] * n10, [False] * n01 + [True] * n10)
    assert run(14, 10)["method"] == "exact" and run(15, 10)["method"] == "chi2_cc"
    tie = run(5, 5)       # 2 * P[X <= 5] > 1 for X ~ Bin(10, 1/2): capped at 1
    assert (tie["p_value"], tie["statistic"]) == (1.0, 5.0)


def _boot_reference(per_task, n_boot, seed, alpha):
    """The bootstrap written out step by step: the same random task indices, the mean of the per-task values (points)
    in each resample, then the alpha/2 and 1 - alpha/2 percentiles."""
    v = 100 * np.asarray(per_task, dtype=float)
    idx = np.random.default_rng(seed).integers(0, len(v), size=(n_boot, len(v)))
    return tuple(np.percentile([v[i].mean() for i in idx], [100 * alpha / 2, 100 - 100 * alpha / 2]))


def test_bootstrap_ci_details():
    a = [True] * 150 + [False] * 14
    b = [True] * 140 + [False] * 24
    r = stats.paired_bootstrap_ci(a, b)
    assert (r["n_boot"], r["alpha"]) == (10000, 0.05)
    assert r == stats.paired_bootstrap_ci(a, b, n_boot=10000, seed=0, alpha=0.05)
    assert (r["ci_low"], r["ci_high"]) == pytest.approx(_boot_reference(np.subtract(b, a, dtype=int), 10000, 0, 0.05))
    r10 = stats.paired_bootstrap_ci(a, b, n_boot=2000, alpha=0.1)
    assert (r10["ci_low"], r10["ci_high"]) == pytest.approx(_boot_reference(np.subtract(b, a, dtype=int), 2000, 0, 0.1))
    assert r["ci_low"] < r10["ci_low"] < r["delta"] < r10["ci_high"] < r["ci_high"]
    # every task discordant in the same direction: every resample gives exactly -100 points
    flip = stats.paired_bootstrap_ci([True] * 8, [False] * 8, n_boot=100)
    assert (flip["delta"], flip["ci_low"], flip["ci_high"]) == (-100.0, -100.0, -100.0)
    # only task 0 differs: the resampling must be able to draw it
    first = stats.paired_bootstrap_ci([True] + [False] * 9, [False] * 10, n_boot=2000)
    assert first["ci_low"] < 0


def test_gap_change_ci():
    res = stats.gap_change_ci([True] * 10, [True] * 5 + [False] * 5, [True] * 10, [True] * 10)
    assert res["gap_a"] == 50 and res["gap_b"] == 0 and res["recovery"] == 50
    assert res["ci_low"] <= 50 <= res["ci_high"]
    assert stats.gap_change_ci([True], [False], [True], [False])["recovery"] == 0
    with pytest.raises(ValueError):
        stats.gap_change_ci([True], [True], [True], [])


def test_holm_single_value_and_compare_options():
    assert stats.holm([0.03]) == [0.03]
    r = stats.compare([True, True, False], [True, False, False], n_boot=200, alpha=0.1)
    assert (r["n_boot"], r["alpha"]) == (200, 0.1)


def test_few_resamples_pin_seed_and_percentiles():
    # With many resamples the percentiles fall on the same few values whatever the seed or the exact percentile;
    # with 7 resamples and varied tasks they do not, so the reference must match exactly.
    rng = np.random.default_rng(3)
    hi_a, lo_a, hi_b, lo_b = (list(rng.random(40) < q) for q in (0.9, 0.5, 0.85, 0.7))
    r = stats.paired_bootstrap_ci(lo_a, hi_a, n_boot=7)
    assert (r["ci_low"], r["ci_high"]) == pytest.approx(_boot_reference(np.subtract(hi_a, lo_a, dtype=int), 7, 0, 0.05))
    g = stats.gap_change_ci(hi_a, lo_a, hi_b, lo_b, n_boot=7, alpha=0.2)
    d = (np.subtract(hi_a, lo_a, dtype=int)) - np.subtract(hi_b, lo_b, dtype=int)
    assert (g["ci_low"], g["ci_high"]) == pytest.approx(_boot_reference(d, 7, 0, 0.2))
    assert g["gap_a"] == pytest.approx(100 * (np.mean(hi_a) - np.mean(lo_a)))
    assert g["gap_b"] == pytest.approx(100 * (np.mean(hi_b) - np.mean(lo_b))) and g["gap_b"] != 0
    assert g["recovery"] == pytest.approx(g["gap_a"] - g["gap_b"])
    assert g["ci_low"] < g["recovery"] < g["ci_high"]


def test_gap_change_ci_defaults_and_errors():
    g = stats.gap_change_ci([True, True, False], [False, True, False], [True, True, True], [True, False, True])
    assert (g["n_boot"], g["alpha"]) == (10000, 0.05)
    assert (g["ci_low"], g["ci_high"]) == pytest.approx(_boot_reference([1, -1, 0], 10000, 0, 0.05))
    with pytest.raises(ValueError, match="^paired lists differ in length$"):
        stats.gap_change_ci([True], [True], [True], [])
    with pytest.raises(ValueError, match="^no tasks$"):
        stats.gap_change_ci([], [], [], [])
