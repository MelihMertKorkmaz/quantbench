"""Metric definitions (report section 3.1). Plain functions on lists and numbers; formulas in LaTeX form.

Pass@k, unbiased estimator (Chen et al. 2021), n samples per task of which c pass:
    \\text{pass@}k = \\mathbb{E}_{\\text{tasks}}\\left[1 - \\binom{n-c}{k} / \\binom{n}{k}\\right]
With greedy decoding n = k = 1, so pass@1 is the share of tasks whose single answer passes all tests.
One HumanEval task is 1/164 = 0.61 points, one MBPP+ v0.1.0 task 1/399 = 0.25 points.
"""
from __future__ import annotations

import math

import numpy as np

from quantize.common import measured_bpw  # noqa: F401  (bpw = bytes * 8 / n_params; re-exported)

GPU_BANDWIDTH = 432e9  # RTX 4080 Laptop: 192-bit GDDR6 at 18 Gbps = 432 GB/s


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k for one task: 1 - C(n-c, k) / C(n, k), in the stable product form
    1 - \\prod_{i=n-c+1}^{n} (1 - k/i)."""
    if not 0 <= c <= n or k < 1 or k > n:
        raise ValueError(f"need 0 <= c <= n and 1 <= k <= n, got n={n} c={c} k={k}")
    if n - c < k:
        return 1.0
    return float(1.0 - np.prod(1.0 - k / np.arange(n - c + 1, n + 1)))


def pass_at_1(passed: list[bool]) -> float:
    """Greedy pass@1 in percent: 100 * (number passed) / (number of tasks)."""
    if not passed:
        raise ValueError("no tasks")
    return round(100.0 * sum(bool(p) for p in passed) / len(passed), 2)


def mean_std(values: list[float]) -> tuple[float, float]:
    """Mean and sample standard deviation (ddof = 1; 0 for a single value)."""
    if not values:
        raise ValueError("no values")
    x = np.asarray(values, dtype=float)
    return float(x.mean()), float(x.std(ddof=1)) if len(x) > 1 else 0.0


def decode_roofline_tps(bytes_per_token: float, bandwidth: float = GPU_BANDWIDTH) -> float:
    """Upper bound of decode speed when every weight is read once per token:
    \\text{TPS}_{\\max} = \\text{bandwidth} / \\text{bytes read per token} (about the model size in bytes)."""
    if bytes_per_token <= 0:
        raise ValueError("bytes_per_token must be positive")
    return bandwidth / bytes_per_token


def kv_cache_bytes(n_layers: int, n_kv_heads: int, head_dim: int, ctx: int, bytes_per_elem: int = 2) -> int:
    """KV cache size: 2 (K and V) * layers * KV heads * head dim * context * bytes per element."""
    return 2 * n_layers * n_kv_heads * head_dim * ctx * bytes_per_elem


def tokens_per_solved_task(total_tokens: int, n_passed: int) -> float:
    """Efficiency (SPACE): generated tokens per passing task; inf when nothing passes."""
    return math.inf if n_passed == 0 else total_tokens / n_passed
