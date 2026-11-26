# quantbench: quantized code LLMs on a consumer laptop GPU

How much code correctness do code models lose when they are quantized to 8, 6, 5, 4, 3 and about 2 bits, and what
do they gain in speed and memory on a 12 GB laptop GPU? This repository quantizes Qwen2.5-Coder-Instruct 3B, 7B and
14B into three formats from the same official checkpoints, runs them on one RTX 4080 Laptop GPU, and scores the
generated code with executed tests.

Term project #32 of COM4541 AI-Assisted Software Engineering, Ankara University (Melih Mert Korkmaz, 2026).

## Status (27 November 2026)

**Done**
- **Quantization:** every planned file for the three sizes.
  - GGUF k-quants Q8_0 to Q2_K, with and without an importance matrix (code or WikiText calibration).
  - EXL2 at 8.0 to 2.5 bpw.
  - AWQ 4-bit (group size 128).
  - Every file is SHA256-hashed, with its measured bits per weight.
- **Accuracy:** 50 configurations scored on HumanEval+ (164 tasks) and MBPP+ (399), and 10 of them also on
  BigCodeBench-Instruct Full (1,140) and Hard (148).
- **Speed and memory:** time to first token, decode speed and peak VRAM for all 49 configurations that fit on the
  GPU. A llama-bench cross-check covers the GGUF files.
- **Closeness to BF16:** perplexity and KL divergence for all 48 quantized models.
- **Ablations on 7B GGUF:**
  - prompt variants (few-shot, chain-of-thought);
  - JSON output with and without a GBNF grammar;
  - calibration domain (code vs WikiText).
- **Software:** guard layer (AST filter + OPA policy), Docker sandbox, FastAPI service and Streamlit demo.
- **Tests:** 239 tests (93% line coverage of `harness/`). Mutation score 96.9% on the metric, statistics and
  AST filter code; all 19 surviving mutants are equivalent.

**Not done yet**
- LLM-as-a-Judge rating of code quality.
- Release of the quantized weights and raw generations.
- A clean-machine reproduction.
- The final report.

## Main results so far

Measured settings for every row:
- **Accuracy:** one greedy run per configuration (temperature 0), context 4,096, at most 2,048 new tokens, batch size
  1, Qwen's own EvalPlus prompt. Pass@1 in percent.
- **Speed:** 512-token prompt, 128 new tokens, batch 1, GPU power limit 80 W. Each value is the mean of 2 passes × 5
  repetitions.
- **Peak VRAM:** measured with NVML. It includes each runtime's KV cache for a 4,096 context, so it compares well
  within one runtime only.
- `*` marks a significant difference from the reference (paired McNemar test, Holm correction). The references are
  BF16 for 3B and 7B, and Q4_K_M for 14B.

| Model | Format (measured bpw) | Runtime | HumanEval+ | MBPP+ | BCB Full / Hard | Decode tok/s | TTFT ms | Peak VRAM GiB |
|---|---|---|---|---|---|---|---|---|
| 3B | BF16 (16.0) | llama.cpp | 79.3 | 63.2 | 35.5 / 10.8 | 59.4 | 87 | 6.22 |
| 3B | GGUF Q4_K_M (5.00) | llama.cpp | 80.5 | 60.6 | 34.6 / 10.1 | 146.1 | 73 | 2.25 |
| 3B | GGUF Q2_K (3.30) | llama.cpp | 0.0* | 0.0* | | 175.7 | 82 | 1.64 |
| 3B | GGUF Q2_K + code imatrix (3.30) | llama.cpp | 65.2* | 56.6* | | 174.4 | 83 | 1.64 |
| 7B | BF16 (16.0) | llama.cpp, CPU offload | 86.6 | 71.2 | | | | |
| 7B | GGUF Q8_0 (8.51) | llama.cpp | 86.0 | 71.7 | 41.3 / 16.2 | 49.4 | 142 | 7.59 |
| 7B | GGUF Q4_K_M (4.92) | llama.cpp | 86.0 | 71.4 | 41.0 / 18.2 | 76.0 | 150 | 4.66 |
| 7B | AWQ w4g128 (5.85) | vLLM | 84.8 | 71.2 | 39.7 / 18.2 | 78.6 | 173 | 6.37 |
| 7B | EXL2 4.0 bpw (5.03) | ExLlamaV2 | 82.3 | 72.2 | 40.9 / 18.9 | 74.1 | 178 | 6.22 |
| 7B | GGUF Q2_K (3.17) | llama.cpp | 78.7 | 63.2* | | 103.0 | 177 | 3.23 |
| 7B | EXL2 2.5 bpw (3.74) | ExLlamaV2 | 77.4* | 61.9* | | 96.6 | 165 | 5.02 |
| 14B | GGUF Q4_K_M + imatrix (4.87) | llama.cpp | 84.8 | 72.2 | 48.5 / 25.7 | 38.0 | 292 | 9.06 |
| 14B | GGUF Q3_K_M + imatrix (3.98) | llama.cpp | 82.9 | 70.9 | 48.4 / 25.0 | 42.4 | 308 | 7.62 |

All 50 configurations are in `results/summary-primary-sanitized.csv` (accuracy) and `results/speed_summary.csv`
(speed, memory). Figures are in `figures/`.

**Findings so far**
- On 7B, GGUF from Q8_0 down to Q3_K_M shows no significant HumanEval+ or MBPP+ change from BF16. Q4_K_M decodes 54%
  faster than Q8_0 in 61% of the memory.
- Below about 3.5 bits per weight, the format and the calibration decide the loss.
  - Plain 3B Q3_K_M and Q2_K stop working. The cause is one tensor (`blk.1.ffn_gate`). An importance matrix, or
    keeping that tensor at Q8_0, recovers most of the loss.
  - EXL2 at 2.5 bpw loses significantly at 3B and 7B.
- At equal memory (about 7.6 GiB), 14B Q3_K_M with imatrix scores 7.1 points higher than 7B Q8_0 on BigCodeBench Full
  (95% CI 4.8 to 9.5). The cost is 14% slower decoding and about twice the time to first token. HumanEval+ and MBPP+
  show no significant difference.
- Validation: the BF16 and Q8_0 scores are within about 2.5 points of the published Qwen2.5-Coder numbers, and the
  GGUF decode speeds agree with llama.cpp's own llama-bench within −2% to +6%.

**Limits:** one model family, Python tasks only, one laptop GPU at an 80 W power limit, greedy decoding with one
answer per task, and possible contamination of HumanEval and MBPP in the models' training data.

## Setup

Ubuntu 24.04, CUDA 12.8, an NVIDIA GPU with 12 GB, Docker with the NVIDIA Container Toolkit, and OPA 1.21.3. Full
record of the machine and tool versions: `docs/environment.md`.

| Venv | Used for | Requirements |
|---|---|---|
| `.venv` | harness, quantization scripts, llama.cpp worker, tests | `requirements.txt` |
| `.venv-exl2` | ExLlamaV2 conversion and the EXL2 worker | `requirements-exl2.txt` |
| `.venv-awq` | AWQ quantization with llm-compressor | `requirements-awq.txt` |
| `.venv-vllm` | vLLM, the runtime for AWQ | `requirements-vllm.txt` |

llama.cpp is built with CUDA under `tools/llama.cpp` (commit 970b51c). The quantized models are not in this
repository; `configs/quant/*.yaml` and `quantize/` rebuild them from the official Hugging Face checkpoints.

## Usage

Quick check (Qwen2.5-Coder-3B Q4_K_M, 20 HumanEval+ and 20 BigCodeBench-Hard tasks, about 4 minutes; writes metrics,
a summary CSV and figures to `results/quick/`):
```
.venv/bin/python run_test.py --quick
```

Full pipeline:
```
.venv/bin/python -m quantize.run_matrix configs/quant/qwc7b.yaml           # quantize one size
.venv/bin/python -m harness.bench run configs/eval/qwc7b.yaml              # generate, guard, score in the sandbox
.venv/bin/python -m harness.speed configs/eval/qwc7b.yaml                  # speed and memory
.venv/bin/python -m harness.report                                         # tables and figures from results/
.venv/bin/python -m harness.analysis                                       # failure analysis
.venv/bin/python -m harness.closeness                                      # PPL and KL divergence table
```

Demo (FastAPI on 127.0.0.1:8000, Streamlit dashboard on 127.0.0.1:8501, offline):
```
.venv/bin/python scripts/demo.py [--preload qwc7b-gguf-Q4_K_M-nocal]
```

Tests:
```
.venv/bin/python -m pytest --cov=harness --cov=api --cov=dashboard   # docker- and gpu-marked tests need both
opa test harness/guard
scripts/mutation.sh                                                   # mutation testing (Mutmut)
```

## How a benchmark run works

For each model: generate (backend worker in its own venv), then guard (AST filter and OPA policy), then score
(EvalPlus or BigCodeBench in a Docker sandbox without network), then label each failure, then write the metrics.
Generated code never runs on the host.

| Path | What |
|---|---|
| `quantize/` | quantization pipeline for GGUF, EXL2 and AWQ; manifest with SHA256 and measured bpw |
| `harness/benchmarks/` | HumanEval+ and MBPP+ (EvalPlus), BigCodeBench Full and Hard |
| `harness/prompts.py`, `harness/fewshot.py` | Qwen's EvalPlus prompt and the ablation variants |
| `harness/runners/`, `harness/workers/` | one `Runner` interface; llama.cpp, ExLlamaV2 and vLLM backends |
| `harness/guard/` | AST filter (detection) and OPA Rego policy (decision) |
| `harness/sandbox/` | Docker scoring images and scripts |
| `harness/taxonomy.py`, `metrics.py`, `stats.py` | failure labels, metric formulas, McNemar, bootstrap and Holm |
| `harness/speed.py`, `gpu.py` | fixed speed workload, NVML polling, GPU lock |
| `harness/report.py`, `analysis.py`, `closeness.py` | tables and figures |
| `api/`, `dashboard/`, `harness/service.py` | demo: FastAPI service, Streamlit dashboard, application layer |
| `configs/` | what to quantize and what to evaluate |
| `data/` | pinned benchmarks (`SHA256SUMS`), calibration corpora and held-out texts, each with a manifest |
| `results/`, `figures/`, `logs/` | metrics, summaries, figures and run logs |
| `docs/learn/` | method notes and detailed results of each experiment |

## Third-party data and code

- **Benchmarks** in `data/benchmarks/`: HumanEval+ and MBPP+ from EvalPlus, and BigCodeBench v0.1.0_hf. They are
  redistributed unchanged under their original licenses.
- **Calibration and held-out texts** in `data/calib/` and `data/eval_text/`. They are built from
  `bigcode/self-oss-instruct-sc2-exec-filter-50k` (ODC-By), `codeparrot/codeparrot-clean-valid` (permissively
  licensed files only) and `Salesforce/wikitext` (CC BY-SA 3.0). Sources and revisions are in each `manifest.json`.
- **Qwen's evaluation code** (the BigCodeBench scorer and the EvalPlus protocol files) is not redistributed, because
  its repository declares no license. `scripts/fetch_third_party.py` downloads pinned, SHA256-checked copies into
  `third_party/`, together with the NLTK data the BigCodeBench sandbox needs.
- **Sample credentials in the data:** some benchmark tasks and calibration snippets contain example passwords and API
  keys from their original sources. They are public test data, not secrets of this project.

## License

The code and documentation in this repository are released under the MIT License (`LICENSE`). The benchmark and
calibration data in `data/` keep their original licenses (see above).
