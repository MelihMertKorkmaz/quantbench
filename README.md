# quantbench: quantized code LLMs on a consumer laptop GPU

COM4541 term project #32 (Melih Mert Korkmaz, Ankara University). Qwen2.5-Coder 3B, 7B and 14B Instruct,
quantized to GGUF (llama.cpp), EXL2 (ExLlamaV2) and AWQ (llm-compressor), benchmarked on HumanEval+ and MBPP+
on an RTX 4080 Laptop (12 GB). Environment: `docs/environment.md`.

## Quick check (reproducibility)
```
.venv/bin/python run_test.py --quick
```
Loads Qwen2.5-Coder-3B Q4_K_M with llama.cpp, runs the first 20 HumanEval+ and 20 BigCodeBench-Hard tasks through the
full pipeline, and writes metrics, a summary CSV and figures to `results/quick/` (about 4 minutes). On a fresh machine
it first fetches Qwen's BigCodeBench scorer (`scripts/fetch_third_party.py`, pinned and SHA256-checked; not
redistributed because its repository declares no license) and pulls the BigCodeBench evaluation image.

## Demo (API + dashboard)
```
.venv/bin/python scripts/demo.py [--preload qwc7b-gguf-Q4_K_M-nocal]
```
Starts the async FastAPI service (127.0.0.1:8000) and the Streamlit dashboard (127.0.0.1:8501), offline and local
only: load any quantized model, generate for a benchmark task or a free prompt, run the tests in the sandbox, compare
levels side by side, browse results and failures. Details: `docs/learn/interface.md`.

## Layout
| Path | What |
|---|---|
| `quantize/` | quantization pipeline (GGUF, EXL2, AWQ), manifest with SHA256 and measured bpw |
| `harness/` | benchmark harness (below) |
| `api/`, `dashboard/`, `scripts/demo.py` | demo: FastAPI service, Streamlit dashboard, launcher |
| `configs/quant/`, `configs/eval/` | what to quantize, what to evaluate |
| `data/benchmarks/` | pinned EvalPlus and BigCodeBench datasets + `SHA256SUMS` |
| `third_party/` | fetched, not committed: Qwen's BigCodeBench scorer (`scripts/fetch_third_party.py`) |
| `docs/learn/` | method notes (source for the report) |
| `docs/refs/qwen_eval_protocol.md` | the evaluation protocol we copy, with sources |

## Benchmark harness
```
.venv/bin/python -m harness.bench run configs/eval/qwc7b.yaml [--only NAME ...] [--datasets humaneval mbpp]
scripts/run_full.sh [7b 3b 14b]                                # all sizes, unattended: no sleep, resumable, logged
.venv/bin/python -m harness.speed configs/eval/qwc7b.yaml      # needs: powerprofilesctl set performance
.venv/bin/python -m harness.report                             # tables + figures from results/
.venv/bin/python -m harness.analysis                           # failures by length and difficulty, BCB test cases
.venv/bin/python -m harness.bench run configs/eval/prompt_ablation.yaml   # few-shot / CoT ablation (7B GGUF)
```
Per model: generate (backend worker in its own venv) -> guard (AST filter + OPA policy) -> score
(EvalPlus in a Docker sandbox) -> failure taxonomy -> metrics. Generated code never runs on the host.

| Module | Role |
|---|---|
| `benchmarks/` | one interface per benchmark family: `evalplus.py` (HumanEval+, MBPP+), `bigcodebench.py` (Full, Hard) |
| `prompts.py`, `tasks.py` | Qwen's EvalPlus protocol and the ablation variants (few-shot, free answer, CoT); prompts tokenized once, same ids for every backend |
| `fewshot.py` | the three handwritten, decontaminated solved examples of the few-shot prompt |
| `runners/base.py`, `workers/` | `Runner` interface and the three backends (llama.cpp, ExLlamaV2, vLLM) |
| `postprocess.py` | decoding and the stop rule, same for every backend |
| `guard/ast_filter.py`, `guard/policy.rego`, `guard/opa.py` | static filter (detection) and OPA policy (decision) |
| `sandbox/` | Docker scoring: EvalPlus image (+ one bug fix) and probe; BigCodeBench with Qwen's scorer in the official image |
| `taxonomy.py`, `metrics.py`, `stats.py` | failure labels, metric formulas, McNemar / bootstrap / Holm |
| `gpu.py`, `speed.py` | NVML polling, fixed speed workload |
| `bench.py`, `report.py`, `dto.py` | orchestration, tables and figures, Pydantic DTOs |
| `analysis.py` | failure analysis from stored files: pass rate and labels by prompt length, solution size, libraries, leave-one-out difficulty; BigCodeBench share of test cases passed |
| `service.py` | application layer of the demo: one loaded model (interactive worker), live evaluation, stored results |

Results: `results/raw/<artifact>/` (every generation, JSONL), `results/eval/<artifact>/<dataset>-<version>/`
(sandbox inputs, EvalPlus outputs, per-task results), `results/metrics/<artifact>.json`, `results/speed/`.

## Tests
```
.venv/bin/python -m pytest --cov=harness --cov=api --cov=dashboard   # docker/gpu-marked tests need both
opa test harness/guard
```

## Venvs
| Venv | Used for |
|---|---|
| `.venv` | harness, quantize scripts, llama.cpp worker, tests (`requirements.txt`) |
| `.venv-exl2` | ExLlamaV2 conversion and the EXL2 worker (`requirements-exl2.txt`) |
| `.venv-awq` | llm-compressor AWQ quantization (`requirements-awq.txt`) |
| `.venv-vllm` | vLLM, the AWQ runtime (`requirements-vllm.txt`) |
