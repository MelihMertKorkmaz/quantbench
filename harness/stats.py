"""Paired statistics for two configs on the same tasks. a[i], b[i] = did task i pass under A, B.

McNemar test: only discordant tasks carry information.
    b = #(A pass, B fail),  c = #(A fail, B pass)
    exact (b + c < 25):  p = min(1, 2 * P[X <= min(b, c)]),  X ~ Binomial(b + c, 1/2)
    otherwise:           chi^2 = (|b - c| - 1)^2 / (b + c)  with 1 degree of freedom (continuity corrected)
Paired bootstrap: resample tasks with replacement, 95% CI of the difference in pass rate (points).
Holm: step-down correction when one family of comparisons is tested together (e.g. every level vs BF16).
Gap change (prompt ablation): bootstrap CI of how much a prompt shrinks the high-level minus low-level difference.
"""
from __future__ import annotations

import numpy as np
from scipy import stats as sps

EXACT_BELOW = 25


def _paired(a: list[bool], b: list[bool]) -> tuple[np.ndarray, np.ndarray]:
    if len(a) != len(b):
        raise ValueError(f"paired lists differ in length: {len(a)} vs {len(b)}")
    if not a:
        raise ValueError("no tasks")
    return np.asarray(a, dtype=bool), np.asarray(b, dtype=bool)


def mcnemar(a: list[bool], b: list[bool]) -> dict:
    """Two-sided McNemar test of A vs B. Returns b, c, statistic, p_value, method."""
    x, y = _paired(a, b)
    n01, n10 = int(np.sum(x & ~y)), int(np.sum(~x & y))   # (A pass, B fail), (A fail, B pass)
    n = n01 + n10
    if n == 0:
        return {"b": 0, "c": 0, "statistic": 0.0, "p_value": 1.0, "method": "none"}
    if n < EXACT_BELOW:
        p = min(1.0, 2.0 * sps.binom.cdf(min(n01, n10), n, 0.5))
        return {"b": n01, "c": n10, "statistic": float(min(n01, n10)), "p_value": float(p), "method": "exact"}
    chi2 = (abs(n01 - n10) - 1) ** 2 / n
    return {"b": n01, "c": n10, "statistic": float(chi2), "p_value": float(sps.chi2.sf(chi2, 1)),
            "method": "chi2_cc"}


def paired_bootstrap_ci(a: list[bool], b: list[bool], n_boot: int = 10000, seed: int = 0,
                        alpha: float = 0.05) -> dict:
    """Percentile CI of pass@1(B) - pass@1(A) in points, resampling task indices."""
    x, y = _paired(a, b)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    diffs = 100.0 * (y[idx].mean(axis=1) - x[idx].mean(axis=1))
    lo, hi = np.percentile(diffs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"delta": float(100.0 * (y.mean() - x.mean())), "ci_low": float(lo), "ci_high": float(hi),
            "n_boot": n_boot, "alpha": alpha}


def gap_change_ci(hi_a: list[bool], lo_a: list[bool], hi_b: list[bool], lo_b: list[bool], n_boot: int = 10000,
                  seed: int = 0, alpha: float = 0.05) -> dict:
    """Prompt ablation: does prompt B close the quantization gap that prompt A leaves?
    gap_X = pass@1(high level, X) - pass@1(low level, X); recovery = gap_A - gap_B in points (> 0: B recovers loss).
    Per task d = (hi_a - lo_a) - (hi_b - lo_b), so recovery = 100 * mean(d); percentile CI from resampling tasks."""
    if not len(hi_a) == len(lo_a) == len(hi_b) == len(lo_b):
        raise ValueError("paired lists differ in length")
    if not hi_a:
        raise ValueError("no tasks")
    x = [np.asarray(v, dtype=int) for v in (hi_a, lo_a, hi_b, lo_b)]
    d = (x[0] - x[1]) - (x[2] - x[3])
    rng = np.random.default_rng(seed)
    boots = 100.0 * d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"gap_a": float(100.0 * (x[0] - x[1]).mean()), "gap_b": float(100.0 * (x[2] - x[3]).mean()),
            "recovery": float(100.0 * d.mean()), "ci_low": float(lo), "ci_high": float(hi), "n_boot": n_boot,
            "alpha": alpha}


def holm(p_values: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values, same order as the input."""
    p = np.asarray(p_values, dtype=float)
    if p.size == 0:
        return []
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj.tolist()


def compare(a: list[bool], b: list[bool], **boot) -> dict:
    """McNemar + bootstrap CI in one record (what the summary tables use)."""
    return {**mcnemar(a, b), **paired_bootstrap_ci(a, b, **boot)}
