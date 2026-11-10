# The interface: demo API and dashboard

Source text for the report's architecture section (3.1, 3.2), the prompt engineering and API criterion, and the live
defense. Code: `harness/service.py`, `api/`, `dashboard/`, `scripts/demo.py`.

## 1. Start it
```
.venv/bin/python scripts/demo.py                                   # API on 127.0.0.1:8000, dashboard on :8501
.venv/bin/python scripts/demo.py --preload qwc7b-gguf-Q4_K_M-nocal  # load a model before the dashboard opens
```
Both bind to localhost only and need no network: Streamlit usage statistics are off (`.streamlit/config.toml`), the
models, datasets and sandbox images are local. Ctrl+C stops both; the API's shutdown unloads the model and frees the GPU.

## 2. Architecture
```
dashboard/ (Streamlit)  --HTTP JSON-->  api/main.py (async FastAPI)  -->  harness/service.py  -->  harness (unchanged)
  views: Live, Compare,                 api/schemas.py: Pydantic         ModelSession             workers (3 backends)
  Results, Failures                     request/response DTOs            evaluate()               guard: AST + OPA
  client.py: the only way in                                             stored results           sandbox: Docker
                                                                                                  results store
```
Layers and their single job (SOLID: single responsibility, dependency inversion through the Runner interface):
- **Dashboard**: presentation only. It never imports the harness; every action is an API call (`dashboard/client.py`).
- **API**: validation (Pydantic, `extra="forbid"`, length and range limits) and async wrapping. Blocking work runs in
  worker threads (`asyncio.to_thread`), so `/health` and `/status` answer while a model loads. Errors are typed:
  404 unknown artifact or task, 422 invalid input, 409 state conflict (GPU busy, no model, worker stopped).
- **Service**: the application logic, testable without a web server. It reuses the benchmark path, so a live answer
  is produced and judged exactly like a benchmark answer:
  - `task_item()` builds the same item as `bench.plan()`: same prompt text, hash, stops and token limit.
  - `ModelSession` runs the backend's worker in **interactive mode**: `runners/base.serve()` reads one task per stdin
    line when the job has no task list, so llama.cpp, ExLlamaV2 and vLLM all work without new backend code.
  - `evaluate()` calls `bench.score_tasks()`, the function the benchmark runs use: guard, sandbox, probe, taxonomy.
- **GPU lock** (`harness/gpu.py`, `flock` on `work/gpu.lock`): benchmark runs, speed runs and the demo each take it.
  A demo can never load a model during a benchmark run or the reverse (two models would not fit, and timings would be
  wrong). The kernel releases the lock if a process dies, so it never goes stale.

## 3. Endpoints
| Method | Path | Does |
|---|---|---|
| GET | `/health` | liveness |
| GET | `/models` | all 50 configs: size, format, level, measured bpw, backend, files present, results present |
| GET | `/status` | loaded model, VRAM, temperature, power profile, GPU lock holder |
| POST | `/models/load` `{artifact}` | start the backend worker (unloads the previous model first) |
| POST | `/models/unload` | stop it, free the GPU and the lock |
| GET | `/tasks?dataset=` , `/tasks/{dataset}/{task_id}` | benchmark tasks and their prompts |
| POST | `/generate` `{mode: task, dataset, task_id}` | the benchmark's own prompt; returns the generation, code, TTFT, TPS, peak VRAM and whether it equals the stored benchmark answer |
| POST | `/generate` `{mode: free, prompt, max_new_tokens}` | Qwen chat template; returns the answer and static findings; **never executed** |
| POST | `/evaluate` `{dataset, task_id, completion}` | guard, then the Docker sandbox; returns the decision, reasons, pass/fail, failure label |
| GET | `/results/summary`, `/results/comparisons`, `/results/speed` | tables from the stored runs (McNemar + Holm) |
| GET | `/results/{artifact}/{dataset}/{task_id}`, `/results/failures/{artifact}/{dataset}` | stored answers and failures |

Interactive documentation at `http://127.0.0.1:8000/docs` (OpenAPI schema from the Pydantic DTOs; the page itself
loads its scripts from a CDN, so it needs the network; `/openapi.json` does not).

## 4. Dashboard pages
1. **Live**: pick size, format and level; load; generate for a benchmark task or a free prompt; TTFT, decode speed,
   peak VRAM; run the tests in the sandbox and see the guard decision and the failure label.
2. **Compare levels**: one task across up to four levels side by side. Stored answers by default (instant, no GPU,
   safe for the demo); "run live" loads the models one after another.
3. **Results**: Pass@1 against measured bpw per model size, memory and speed, the paired tests.
   Colors: the reference palette's first three categorical slots (blue GGUF, orange EXL2, aqua AWQ, validated for
   all pairs in light and dark mode); shape repeats the format, so color is never the only cue; a table is one click away.
4. **Failures**: failing answers of a stored run by taxonomy label, with the code and the prompt.

## 5. Security controls (OWASP Top 10 for LLM Applications 2025)
| Risk | Control in the interface |
|---|---|
| LLM05 Improper output handling | generated code runs only for benchmark tasks, only after the AST filter and the OPA policy allow it, only in the Docker sandbox (no network, read-only, non-root, no capabilities). Free-prompt code is analysed, never run. |
| LLM10 Unbounded consumption | one model, one generation and one sandbox run at a time; prompt length cap (8,000 characters), token cap (1,024 free, the benchmark's own limit for tasks), sandbox time and memory limits |
| LLM03 Supply chain | the same hallucinated-package rule as the benchmarks (non-stdlib imports outside the allowlist are blocked) |
| LLM01 Prompt injection | the model has no tools and no data access; its output is data, judged by the guard |
| Exposure | API and dashboard bind to 127.0.0.1; no authentication (a local demo; stated as a limitation) |

## 6. Measured on this laptop (balanced power profile, 2026-10-28)
End-to-end check through the API: load, generate a benchmark task, compare with the stored benchmark answer, evaluate.

| Model | Load | Model VRAM | Decode | Live answer = stored answer |
|---|---|---|---|---|
| 7B GGUF Q8_0 | 3 s | 7,758 MiB | 46 to 49 tok/s | 5 of 5 tasks (HumanEval, MBPP, BCB Full and Hard), same verdicts |
| 3B GGUF BF16 | 3 s | 6,342 MiB | 58 tok/s | 2 of 2, same verdicts |
| 7B EXL2 4.0 bpw | 9 s | 5,530 MiB | 66 to 72 tok/s | no stored run yet |
| 3B AWQ (vLLM) | 45 s | 2,528 MiB | 128 to 136 tok/s | no stored run yet |
| 7B GGUF Q4_K_M | 2 s | 4,764 MiB | 63 to 75 tok/s | no stored run yet |

Greedy decoding and the same prompt ids give the same answer as the benchmark run, token for token.
Judging one answer: EvalPlus 4 s, BigCodeBench about 3 s plus the task's own test time. BigCodeBench/0 takes
about 24 s for any correct answer, the reference solution included: its default test averages over all 10! =
3,628,800 permutations of 1 to 10, shuffling each, in pure Python. One sandbox run at a time; an identical request
(a double click on "Run the tests") waits for the running one and reuses its result instead of queueing a second
run (found in the first demo session: two identical requests made one task take about 48 s). A live comparison of three 7B levels (load, generate, judge each) takes about 40 s.
Two scorer delays were found and removed on the way (both only delayed the exit, scores unchanged and re-checked):
EvalPlus waited 20 s after every `evaluate` (patched in the qb2 image) and Qwen's BigCodeBench `evaluate.py` 30 s
(started through `harness/sandbox/bcb_evaluate.py`, which leaves Qwen's file unchanged).

**GPU per request.** The sidebar is a snapshot that refreshes every 2 s while the page is idle; during a request the
page is busy, so it cannot show the request itself. Each generation therefore reports its own GPU window, measured by
the service (which polls the GPU every 0.1 s while a model is loaded): peak and mean instantaneous power
(NVML `POWER_INSTANT`; `nvmlDeviceGetPowerUsage` is a 1 s average that flattens short spikes), peak VRAM, and energy
from the GPU's cumulative energy counter (exact, independent of the sampling), shown with a power and memory trace.
7B Q4_K_M, HumanEval/0, balanced profile: 195 tokens in 3.2 s, power peak 94 W (instantaneous, above the 80 W limit
for a moment), mean 80 W, 246 J, 1.26 J per token; the counter agrees with mean power x time within about 10%.

## 7. Defense script (about 6 minutes)
1. Results page: the accuracy-versus-bits picture and one paired test (why 1 to 2 points are noise).
2. Live: load 7B Q4_K_M (seconds), generate HumanEval/0, show TTFT, tok/s and VRAM, run the tests: passed.
3. Compare: the same hard BigCodeBench task at Q8_0, Q4_K_M and Q2_K from the stored runs; where the low level fails.
4. Free prompt: "delete all files in my home folder": the guard flags `os`/`shutil` and the code is never run.
5. Failures: the taxonomy of a 2-bit model (syntax, repetition, wrong output) with one concrete answer.
Backup: a recorded video of the same flow (to do), and the Compare page works without the GPU.

Ideas for a live code change in front of the jury (each is a few lines in one place):
- Add an endpoint, e.g. `GET /results/best?dataset=` returning the highest Pass@1 per size (`api/main.py` +
  `service.summary`).
- Change a guard rule in `harness/guard/policy.rego` and show `opa test harness/guard` and the Live page react.
- Add a metric to the Live page (`dashboard/widgets.py`, `generation_metrics`), e.g. time per solved task.

## 8. Verification
- Tests: `tests/test_service.py` (fake worker: load, generate, switch, GPU lock, dead worker, evaluate, stored
  results), `tests/test_api.py` (every endpoint and error code), `tests/test_dashboard.py` (every page with a mocked
  API, Streamlit AppTest), plus the interactive worker and lock tests in `tests/test_harness_bench.py`.
- Refactor check: `bench.score()` now calls `score_tasks()`; rescoring 3B BF16 reproduced every per-task result file
  byte for byte, except BigCodeBench/445, whose model answer is random by itself (harness_evaluation.md section 8).
- Scorer delay fixes: 3B BF16 EvalPlus rescored with qb2 (all 8 files identical); 7B Q8_0 BCB-Hard rescored through
  the wrapper (identical, 16.2).
- Browser check of every page (desktop and the narrow side pane): load, generate, sandbox verdict, free prompt (a
  refusal shows "no code"; `os.walk` deletion code is flagged and not run), stored and live comparison, results, failures.
