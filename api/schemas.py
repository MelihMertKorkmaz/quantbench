"""Request and response DTOs of the demo API (Pydantic v2). Inputs are validated here, before any service call."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from harness import dto, service

BenchDataset = Literal["humaneval", "mbpp", "bcb_full", "bcb_hard"]


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ModelInfo(Model):
    artifact: str
    size: str
    format: str
    level: str
    backend: dto.Backend
    measured_bpw: float | None
    suite: str
    accuracy_only: bool
    available: bool
    has_results: bool


class LoadRequest(Model):
    artifact: str = Field(min_length=1, max_length=200)


class Status(Model):
    model_config = ConfigDict(extra="allow")
    artifact: str | None
    gpu_lock: dict | None
    vram_used_mib: float
    vram_total_mib: float


class GenerateRequest(Model):
    """mode "task": a benchmark task, rendered with that benchmark's own prompt. mode "free": any prompt, never run."""
    mode: Literal["task", "free"]
    dataset: BenchDataset | None = None
    task_id: str | None = Field(default=None, max_length=64)
    prompt: str | None = Field(default=None, max_length=service.PROMPT_MAX_CHARS)
    max_new_tokens: int = Field(default=service.FREE_MAX_NEW_TOKENS, ge=1, le=service.FREE_MAX_NEW_TOKENS)

    @model_validator(mode="after")
    def fields_of_the_mode(self):
        if self.mode == "task" and not (self.dataset and self.task_id):
            raise ValueError("mode task needs dataset and task_id")
        if self.mode == "free" and not (self.prompt and self.prompt.strip()):
            raise ValueError("mode free needs a prompt")
        return self


class Finding(Model):
    kind: str
    name: str
    line: int


class GenerateResponse(Model):
    artifact: str
    generation: dto.Generation
    vram_peak_mib: float | None
    gpu: dict | None = None                      # this request: power max/mean, energy (J), J/token, trace
    code: str
    matches_stored: bool | None = None           # task mode: equal to the benchmark run's answer
    findings: list[Finding] | None = None        # free mode: static findings (the code is never executed)
    would_block: bool | None = None
    executed: bool | None = None


class EvaluateRequest(Model):
    dataset: BenchDataset
    task_id: str = Field(min_length=1, max_length=64)
    completion: str = Field(max_length=65536)
    finish_reason: dto.FinishReason = "stop"


class EvaluateResponse(Model):
    dataset: BenchDataset
    task_id: str
    allow: bool
    reasons: list[str]
    findings: list[Finding]
    code: str
    executed_code: str
    base_passed: bool
    plus_passed: bool
    error_type: dto.ErrorType
    detail: str
    seconds: float
    run_dir: str
    cached: bool = False                         # same answer judged before (e.g. a double click): result reused


class TaskInfo(Model):
    task_id: str
    entry_point: str


class TaskDetail(Model):
    dataset: BenchDataset
    task_id: str
    entry_point: str
    prompt: str
    libs: list[str]


class StoredAnswer(Model):
    artifact: str
    size: str
    format: str
    level: str
    measured_bpw: float | None
    generation: dto.Generation | None
    code: str | None
    result: dto.TaskResult | None
