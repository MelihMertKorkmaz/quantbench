"""Data transfer objects of the harness (Pydantic v2). Every result file carries the config and protocol it came from.

Flow: RunConfig -> (worker) Generation -> Sample (code, guard decision) -> TaskResult (scores, error type)
      -> ConfigMetrics. SpeedResult is the separate fixed-length speed benchmark.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Backend = Literal["llamacpp", "exl2", "vllm"]
Dataset = Literal["humaneval", "mbpp", "bcb_full", "bcb_hard", "bigcodebench",   # bigcodebench = generation group
                  "free"]                                                      # demo prompts, never scored
FinishReason = Literal["stop", "eos", "length"]
DataVersion = Literal["primary", "secondary"]
Scoring = Literal["sanitized", "raw"]       # sanitized = main number (Qwen's flow); raw = before evalplus.sanitize
ErrorType = Literal["passed", "empty", "blocked", "syntax", "truncation", "repetition", "timeout",
                    "runtime", "wrong_output", "plus_only"]


class Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Protocol(Frozen):
    """Everything that must be identical across configs."""
    name: str = "qwen_eval"
    ctx: int = 4096
    max_new_tokens: int = 2048
    temperature: float = 0.0          # greedy
    repetition_penalty: float = 1.0   # explicit: Qwen's generation_config.json says 1.1, which must not leak in
    seed: int = 0
    parallel_slots: int = 1           # no batching: it can change greedy outputs and timings
    stops: tuple[str, ...]
    eos_ids: tuple[int, ...]


class RunConfig(Frozen):
    artifact: str                     # name in models/manifest.jsonl (or official-<file> for external references);
                                      # prompt-ablation runs add @<protocol> (bench.run_name)
    model_path: str
    backend: Backend
    size: str
    fmt: str                          # gguf | exl2 | awq
    level: str                        # Q4_K_M, 4.0bpw, w4g128, BF16, ...
    measured_bpw: float | None = None
    options: dict = Field(default_factory=dict)   # backend specific, e.g. {"ngl": 99}
    accuracy_only: bool = False       # CPU offload (7B BF16): timings are not comparable
    suite: str = "standard"           # which scoring sets this config runs (harness.bench.SUITES)
    protocol: Protocol                # EvalPlus protocol; other families record theirs in ConfigMetrics.protocol


class Generation(Frozen):
    """One worker answer, already decoded and truncated by the orchestrator."""
    task_id: str
    dataset: Dataset
    prompt_sha256: str
    n_prompt_tokens: int
    n_tokens: int                     # generated tokens counted by the backend, before string truncation
    completion: str                   # text after the response prefix, cut at the first stop string
    finish_reason: FinishReason
    ttft_ms: float | None = None
    decode_tps: float | None = None
    wall_ms: float


class Sample(Frozen):
    generation: Generation
    code: str                         # Qwen post-processing: text before the first ``` , tabs to 4 spaces
    solution: str                     # evalplus.sanitize output, what gets executed (in the sandbox only)
    guard_allow: bool
    guard_reasons: tuple[str, ...] = ()


class TaskResult(Frozen):
    task_id: str
    dataset: Dataset
    data_version: DataVersion
    scoring: Scoring
    base_passed: bool
    plus_passed: bool
    error_type: ErrorType
    detail: str = ""                  # exception name, failing input index, ...


class ConfigMetrics(Frozen):
    config: RunConfig
    dataset: Dataset
    data_version: DataVersion
    scoring: Scoring
    protocol: str = "qwen_eval"
    n_tasks: int
    pass1_base: float                 # percent
    pass1_plus: float
    errors: dict[str, int]
    n_blocked: int
    ttft_ms_mean: float | None = None
    decode_tps_mean: float | None = None
    decode_tps_std: float | None = None
    vram_peak_mib: float | None = None
    load_s: float | None = None
    started: str
    finished: str
    env: dict = Field(default_factory=dict)


class SpeedResult(Frozen):
    config: RunConfig
    prompt_tokens: int
    gen_tokens: int
    reps: int
    ttft_ms: tuple[float, ...]
    decode_tps: tuple[float, ...]
    vram_baseline_mib: float
    vram_loaded_mib: float
    vram_peak_mib: float
    gpu: dict                         # clocks, temperature, power, power limit, power profile
    started: str
