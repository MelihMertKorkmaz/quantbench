"""Registry: scoring-set name -> benchmark family object."""
from __future__ import annotations

from functools import lru_cache

from harness.benchmarks.base import Benchmark


@lru_cache(maxsize=None)
def _families() -> tuple[Benchmark, ...]:
    from harness.benchmarks.bigcodebench import BigCodeBench
    from harness.benchmarks.evalplus import EvalPlus
    return (EvalPlus(), BigCodeBench())


def get(dataset: str, protocol: str | None = None) -> Benchmark:
    """The family serving `dataset`. protocol: a config's prompt protocol (RunConfig.protocol.name); None or the
    default gives the family's own protocol, another one an EvalPlus prompt variant (an error for BigCodeBench)."""
    from harness.prompts import DEFAULT
    for b in _families():
        if dataset in b.datasets:
            return b if protocol in (None, DEFAULT) else b.with_protocol(protocol)
    raise ValueError(f"unknown dataset {dataset!r}; known: {sorted(all_datasets())}")


def all_datasets() -> tuple[str, ...]:
    return tuple(d for b in _families() for d in b.datasets)


def benchmark_ids() -> set[str]:
    """Every task id of every family and version: the set the OPA policy accepts."""
    return set().union(*(b.all_task_ids() for b in _families()))
