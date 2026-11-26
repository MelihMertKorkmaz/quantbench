# The benchmark harness: how we measure, and what we found while building it

Source text for report sections 3.1 (metrics), 3.2 (failure analysis), 3.3 (literature comparison) and the
methodology parts of the course template (architecture, guardrails, tests). Code: `harness/`, overview in `README.md`.

## 1. Pipeline
```
configs/eval/*.yaml -> plan (tasks keyed by prompt hash)
  -> worker in the backend's venv (llama.cpp | ExLlamaV2 | vLLM), token ids in, token ids out, NVML polling
  -> results/raw/<artifact>/<dataset>.jsonl (every generation, resumable)
  -> code = text before the first ``` (Qwen's rule)
  -> guard: AST filter (detects) + OPA policy (decides)          blocked code never runs
  -> sandbox: EvalPlus in Docker, no network, read-only, non-root, sanitized and raw scoring
  -> probe (failing samples only, same sandbox): exception type on base inputs
  -> taxonomy -> metrics -> results/metrics/<artifact>.json -> harness.report (tables, figures)
```
One `Runner` interface, three backends. The orchestrator tokenizes the prompt once and sends the same ids to every
backend, and it decodes and cuts the output with one rule. So format differences cannot come from prompting.

## 2. The protocol is Qwen's own
We copy the setup behind the published Qwen2.5-Coder EvalPlus numbers (`docs/refs/qwen_eval_protocol.md`):
the ChatML prompt "Can you complete the following Python function?", response prefix "```python\n", greedy,
2048 new tokens, Qwen's stop strings, the code before the first fence, then `evalplus.sanitize` and `evaluate`.

**Which data version did Qwen use?** Not fully determined: their `requirements.txt` pins EvalPlus 0.2.1
(HumanEval+ v0.1.9, MBPP+ v0.1.0, 399 tasks), but `test.sh` runs a vendored EvalPlus (`899b2b3`) whose defaults are
v0.1.10 and MBPP+ v0.2.0 (378 tasks). We score both. HumanEval prompts are identical across the two versions; MBPP+
v0.2.0 rewrote 18 prompts (URLs removed), which get their own generation.

## 3. Validation gate, 2026-10-27
Full HumanEval+ and MBPP+, primary data version (v0.1.9 / v0.1.0), sanitized scoring, balanced power profile
(accuracy does not depend on it). Published: Qwen2.5-Coder report, Table 16.

| Model | HE | HE+ | MBPP | MBPP+ |
|---|---|---|---|---|
| 3B BF16, ours | 82.9 | 79.3 | 73.9 | 62.9 |
| 3B Instruct, published | 84.1 | 80.5 | 73.6 | 62.4 |
| 7B Q8_0, ours | 90.2 | 86.0 | 82.2 | 71.7 |
| 7B Instruct, published | 88.4 | 84.1 | 83.5 | 71.7 |

Every number is within 2 points (one HumanEval task = 0.61 points, one MBPP+ task = 0.25). The gate passes:
the prompt, template and decoding are right. MBPP+ on v0.2.0 gives 63.2 (3B) and 72.5 (7B); the exact 71.7 match
on v0.1.0 suggests Qwen's MBPP+ numbers are on v0.1.0. Raw scoring is within 0.3 points of sanitized.

## 4. Problems found and fixed (good material for "problems met")
| Problem | Effect | Fix |
|---|---|---|
| EvalPlus 0.4.0.dev2: the HumanEval/32 (`find_zero`) special oracle `continue`s before counting the input | every correct HumanEval/32 solution scored as failed: a constant -0.61 points on HumanEval | one-line patch in our sandbox image (`harness/sandbox/patch_evalplus.py`); the canonical solution now passes |
| EvalPlus caps each test at 4 GiB (0.2.1 and 0.4 alike) | Mbpp/255 plus input (1.66M tuples) fails even for the canonical solution | kept, as in Qwen's runs; the same for every config, so paired comparisons are unaffected |
| The tree-sitter sanitizer drops helper generators (no `return`) | Mbpp/630 canonical solution fails after sanitizing | kept (it is part of the protocol); raw scoring is reported next to sanitized |
| Model `generation_config.json`: `repetition_penalty: 1.1`; ExLlamaV2 `Settings()` default 1.025 | silently non-greedy, penalized decoding in vLLM and ExLlamaV2 | every worker sets greedy and penalty 1.0 explicitly; `generation_config="vllm"` |
| ExLlamaV2 unpaged generator reuses the cached prefix of the previous prompt | speed test TTFT 14 ms instead of 82 ms (512-token prompt) | page table reset before every request; vLLM prefix caching off; llama.cpp `cache_prompt: false` |
| vLLM reserves 85% of the GPU for KV cache by default | peak VRAM 9.7 GB for a 2 GB model | KV cache sized for one 4096-token sequence (`kv_cache_memory_bytes`): 3B AWQ peaks at 3.0 GB |
| llama-server defaults: context from the model (32k), automatic slots | different KV size and batching per model | `-c 4096 -np 1` always |
| vLLM and other libraries print to stdout | would corrupt the worker protocol | the worker keeps fd 1 for JSON lines only, everything else goes to stderr |

## 5. Guardrails and what they cost
- AST filter (detection) + OPA policy (decision), mapped to OWASP LLM05 (improper output handling) and LLM03
  (supply chain: hallucinated packages). One justified exception in the policy: `eval` for HumanEval/160, whose
  canonical solution is `return eval(exp)`.
- Gate: 0 of the 563 canonical solutions blocked. Containment test: with the guard bypassed, code in the container
  still cannot open a socket or write outside its work folder, and runs as a non-root user.
- Cost on 7B Q8_0: 3 of 563 samples blocked. One imports `scipy` (not in the sandbox, it would fail anyway); two
  (`exit()` in a branch, `eval` to build a product) might pass without the guard. At most 0.5 MBPP+ points:
  a measurable security vs accuracy trade-off, the same for every config.

## 6. Measurement rules
- Accuracy: greedy, one sample per task, Pass@1 base and plus, two data versions, sanitized (main) and raw.
- Failure labels (`harness/taxonomy.py`, first match wins): passed, blocked, empty, syntax, repetition, truncation,
  timeout, plus_only, runtime (probe found an exception), wrong_output.
- Speed (`harness/speed.py`), the same for every backend: a fixed 512-token prompt, EOS ignored; TTFT = wall time of a
  1-token request; decode TPS = 127 / (t(128) - t(1)); 1 warmup + 5 reps; performance power profile required.
- VRAM: NVML at device level, minus the idle baseline (the display runs on this GPU, about 0.3 to 0.7 GB).
- Power: instantaneous board power (NVML `POWER_INSTANT`, since 2026-10-28; before, the 1 s average), sampled with
  memory; energy from the GPU's cumulative counter where a window's total is needed (the demo reports J per token).

## 7. AWQ runs on this GPU after all (vLLM 0.31.0, Marlin kernel), single test rep, balanced profile
| Model | Peak VRAM above idle | TTFT (512 tokens) | Decode |
|---|---|---|---|
| 3B AWQ | 2,974 MiB | 75 ms | 145 tok/s |
| 7B AWQ | 7,560 MiB | 173 ms | 79 tok/s |
| 14B AWQ | 11,452 MiB | 324 ms | 42 tok/s |
14B AWQ fits with about 0.3 GB to spare. First load takes about 3 min (torch.compile and CUDA graphs).
Final speed numbers come from the performance-profile runs, not from this table.

## 8. BigCodeBench-Instruct (added 2026-10-28)
**Why a second benchmark.** HumanEval+ has a ceiling (7B already 86%; one standard error is 2.7 points, so a loss must be
about 6 points to show), likely training contamination (2021), and only short single-function answers. BigCodeBench
Full has 1,140 practical tasks over real libraries (pandas, numpy, matplotlib, os, requests, ...) at pass rates near
40%, so one standard error is about 1.5 points. Hard (148 tasks) is a subset with the same prompts.

**Scope (decided with the GPU budget, ~39 h in total):** EvalPlus on all 49 configs; BigCodeBench Full (+ Hard from the
same generations) on a core set of 10 that covers every RQ: 3B BF16 and Q4_K_M; 7B Q8_0 (reference), Q4_K_M,
Q3_K_M + code imatrix, Q2_K + code imatrix, EXL2 4.0, AWQ; 14B Q4_K_M and Q3_K_M with code imatrix.
CRUXEval and BCB-Hard on all configs were dropped (cost against statistical power); 7B BF16 is skipped for now
(CPU offload, ~5 h; 7B Q8_0 has KLD 0.00014 to BF16).

**Protocol** is Qwen's own (`docs/refs/qwen_eval_protocol.md`): chat template with Qwen's default system prompt,
greedy, 1280 new tokens, Qwen's stops, their `sanitize.py --calibrate` and `evaluate.py --no-gt`, run in the official
`bigcodebench-evaluate:v0.1.9` image (August 2024, the same library versions Qwen pins: pandas 2.0.3, numpy 1.21.2,
TensorFlow 2.11.1, scikit-learn 1.3.1). One model load serves both benchmarks: each job item carries its own stops
and token limit.

**Guard profile (OPA).** BigCodeBench tasks legitimately import `os`, `subprocess`, `requests` and write files.
The policy therefore receives the task's own libraries (declared `libs` plus the imports in its starter code; the
dataset omits `urllib` from BigCodeBench/178's libs although its starter code imports it) and allows, for this
benchmark only: imports of those libraries, file writes (the sandbox work dir is throw-away), dynamic `getattr`
(the subject of three tasks), and `os.system` / `platform.system` when the task declares `os`, `platform` or
`subprocess`. Still blocked: `exec`, `compile`, `__import__`, dunder access, undeclared risky modules.
Gate: 0 of 1,140 canonical solutions blocked.
The first gate-2 run showed that per-task libraries are too strict for model code: the guard blocked 84 of 1,140
7B Q8_0 samples (70 for 3B), almost all `import pandas` or `import matplotlib.pyplot` in tasks that declare only,
say, seaborn. So the policy now also allows non-stdlib imports of the **environment's packages**: every library some
task declares (139), minus the risky modules (`os`, `subprocess`, `socket`, `requests`, ...), which still need the
task's own declaration. Unknown (hallucinated) packages stay blocked. After the change 7 (7B) and 5 (3B) samples are
blocked: undeclared `os` or `tempfile`, `__code__` or dunder `hasattr`, and `input()` (BigCodeBench/1042); together
at most 0.6 points.

**Offline environment.** Without network, canonical solutions first passed 1,113 of 1,140 (97.6%): 16 tasks need
NLTK corpora that the image does not contain and the tasks download at run time. We pinned the five packages
(stopwords, punkt, words, vader_lexicon, averaged_perceptron_tagger; 17.4 MB from nltk/nltk_data, MD5 checked against
NLTK's index, then SHA256; `scripts/fetch_third_party.py`) and mount them read-only at `/usr/share/nltk_data`.
Now **1,130 of 1,140 pass (99.1%)**; this also fixed BigCodeBench/383 (TextBlob needs punkt). The 10 left fail for
every config: 7 need the internet (101 seaborn dataset, 176 DNS, 314 HTTPS, 590 urllib, 1005, 1006, 1012 downloads)
and 3 time out (187 geopandas, 205 and 363 multiprocessing). Hard: 5 of its 148 tasks are among them.
So the ceiling is 99.1% (Full) and 96.6% (Hard); paired comparisons are unaffected, and comparisons with published
numbers understate ours by at most that gap.
A second, smaller environment difference: our sandbox root is read-only and the user is not root, while Qwen's
container was writable. Five 7B Q8_0 answers fail because they create folders at the tests' absolute dummy paths
(`/fake`, `/target`, ...): about 0.4 points, the same mechanism for every config. We keep the stricter sandbox.

**Validation gate 2 (2026-10-28).** 3B BF16 and 7B Q8_0, Qwen's protocol, primary data (v0.1.0_hf), sanitized and
calibrated, environment-package guard, NLTK mounted. Published: Qwen2.5-Coder report, Table 16 (Instruct).

| Model | Full (1,140) | Hard (148) |
|---|---|---|
| 3B BF16, ours | 35.4 | 11.5 |
| 3B Instruct, published | 35.8 | 14.2 |
| 7B Q8_0, ours | 41.3 | 16.2 |
| 7B Instruct, published | 41.0 | 18.2 |

Full matches within 0.4 points (one task = 0.09 points). Hard is 2.7 and 2.0 points low, that is 4 and 3 tasks;
one standard error on Hard is about 3 points, and 5 Hard tasks cannot pass offline. Within the agreed 3-point bound,
so the gate passes. The first run, with per-task guard libraries and no NLTK data, gave 33.8 / 10.8 and 38.8 / 16.2:
the guard profile mattered more than anything else. Speed on this run (balanced profile): 3B BF16 59.6 tok/s,
7B Q8_0 49.6 tok/s. Generation took 80 and 95 minutes; scoring took 5 to 8 minutes for Full and 4 to 5 minutes for Hard (Hard is mostly the slow tasks).

**Scoring stability (EvalPlus).** With 16 scoring workers, Mbpp/392 (3B BF16 wrote a naive exponential recursion, plus
input n = 1,000,000) flipped between pass and fail across rescoring runs: EvalPlus time limits scale with the
reference runtime, so CPU contention turns slow solutions into timeouts. With 8 workers it passed in 4 of 4 runs at the
same total time. Scoring now uses 8 workers and never runs while a model generates.
Two more sources of noise found later (2026-10-28): EvalPlus waits 20 s after every `evaluate` call (a non-daemon
watchdog thread; patched in the qb2 image, scores unchanged, one task now takes 4 s instead of 44 s), and some model
answers are themselves random: 3B BF16 on BigCodeBench/445 ignores the `seed` argument and calls `np.random`
unseeded, so its test passed in one scoring and failed in the next with the same code. Such tasks flip for any
config; paired tests treat them as noise, and the report should name them rather than hide them.

## 9. Failure analysis beyond pass or fail, added 2026-10-28
Each answer is scored pass or fail, because Pass@1 is defined that way and the published numbers we compare against
are Pass@1. Everything below is computed afterwards from stored files by `harness/analysis.py`
(`python -m harness.analysis`): no GPU, nothing executed, a few seconds for all configs.

**What each answer carries.** Base and plus test results (EvalPlus), a failure label (`taxonomy.py`), the exception or
guard reason, prompt and generated tokens, finish reason, TTFT and decode speed; the scorers' own result files keep
the failing input (EvalPlus) or the traceback of every failing test method (BigCodeBench).

**Breakdown by factor.** For each config, dataset and bin: number of tasks, Pass@1, failure label counts, and the
difference to the size's reference config on the same tasks (`results/analysis/breakdown-*.csv`, figures
`figures/breakdown_*.pdf`). Bins are fixed per dataset, so every config is counted on the same tasks.
- `prompt_tokens`: length of the prompt exactly as rendered (checked: equals the token count every backend reported
  for every task), quartiles.
- `solution_lines`: code lines of the reference solution, a size proxy for the problem, quartiles.
- `libraries`: BigCodeBench only, libraries the task declares (2, 3, 4 to 6).
- `solve_rate`: difficulty measured on the models themselves: the share of the other configs that solve the task,
  leave-one-out so a config never rates its own tasks; needs at least 5 other configs, so it appears only after the
  full runs. Bins 0 to 25, 25 to 50, 50 to 75, 75 to 100%.

**BigCodeBench test-case rate.** A task has 3 to 15 test methods (mean 5.6); Qwen's scorer runs
`loadTestsFromTestCase(TestCases)` and records each failing method (subtests as `method (params)`). For answer i with
T_i methods of which P_i pass,
```
test_rate = 100 * (1/N) * sum_i P_i / T_i
```
A blocked answer, an answer whose file does not load, and a timeout count as P_i = 0 (they are failures in Pass@1 too),
so test_rate >= Pass@1. A near miss is a failing answer with P_i / T_i >= 0.5. The methods are counted by parsing the
test file (never run), including methods inherited from base classes in the same file. One scorer quirk: the key is
`test.id().split(".")[-1]`, so a subtest whose parameters contain a dot leaves only a fragment (BigCodeBench/488);
such keys are counted as `unmatched_keys` and ignored, because the method also fails under its full name.
EvalPlus has no such rate: it stops at the first failing input, so a partial rate would need a slower scoring mode.

**First numbers (gate runs, 2026-10-28).**

| Model | Set | Pass@1 | Test cases passed | Near misses |
|---|---|---|---|---|
| 3B BF16 | Full | 35.5 | 58.9% | 284 of 735 failures |
| 3B BF16 | Hard | 10.8 | 44.6% | 53 of 132 |
| 7B Q8_0 | Full | 41.3 | 64.3% | 286 of 669 |
| 7B Q8_0 | Hard | 16.2 | 54.3% | 63 of 124 |

About 40% of failing BigCodeBench answers pass at least half of their tests: Pass@1 hides that these are close.
The rate gives quantization a graded signal: a lower level can keep Pass@1 and still pass fewer test cases.
Pass@1 falls with every difficulty proxy. BigCodeBench Full, 3B BF16, prompt length quartiles: 50.0, 34.9, 31.9,
25.9%; reference solution quartiles: 57.0, 41.4, 31.3, 19.1%; 2, 3, 4 to 6 libraries: 40.1, 34.7, 25.5%. 7B Q8_0 is
higher in almost every bin. The research question for the full runs is whether quantization loss grows with
difficulty (`delta_vs_ref` per bin).

**A taxonomy fix found here.** When the test file itself does not run (a NameError while loading the answer, a memory
limit), Qwen's scorer stores only `str(e)` under the key `ALL`, often without the exception type
(`name 'np' is not defined`, or an empty string for MemoryError). Our parser found no type and the taxonomy fell back
to `wrong_output`. Such answers are now `runtime` with detail `ModuleError` (`harness/sandbox/bigcodebench.py`);
pass or fail is unchanged. It concerned 3 (7B) and 2 (3B) answers of the gate runs. Rescoring both (BigCodeBench
only, old files kept outside the repo) changed exactly these labels, plus three changes from the models' own
randomness: 3B BigCodeBench/445 passed again in Full (35.4 to 35.5; it still fails in Hard, scored separately, so the
stored Hard value is 10.8, not the 11.5 of the first gate run), 7B BigCodeBench/489 (an endless loop) now hits the
time limit before the memory limit (label timeout), and 7B BigCodeBench/193 (unseeded random column types) fails a
test with a different exception. Only labels moved; the gate conclusion stands.

## 10. Prompt ablation: does a prompt recover quantization loss? (built 2026-10-29, run 2026-10-30)
All benchmark numbers use zero-shot `qwen_eval`, so they compare with the published ones. The ablation asks a separate
question: can a better prompt win back what a low bit-width loses? Code: `harness/prompts.py`,
`harness/fewshot.py`, `postprocess.last_code_block`, `configs/eval/prompt_ablation.yaml`, report family `prompt`.

**Design.** 7B GGUF Q8_0, Q4_K_M and Q2_K (plain), one runtime, HumanEval+ and MBPP+ (581 prompts, both data versions,
scored exactly like the main runs). BigCodeBench is left out: chain of thought on 1,140 long prompts at three levels
would cost more GPU time than the main runs. Each variant changes one thing:

| Protocol | Change against the one before | Answer cut |
|---|---|---|
| `qwen_eval` | zero-shot, answer pre-filled with ```` ```python ````, Qwen's stops (main runs, reused) | before the first fence |
| `fewshot3` | + 3 solved examples as earlier chat turns, same pre-fill and stops [Brown 2020] | before the first fence |
| `free_zero` | `qwen_eval` without the pre-fill, only end-of-text stops | last python block |
| `cot` | `free_zero` + "Let's think step by step. First explain your approach, then write the complete function in one ```` ```python ```` code block." [Kojima 2022, Wei 2022] | last python block |

Why `free_zero` exists: the pre-fill makes the model write code from its first token, so it cannot reason first. CoT
has to remove the pre-fill and cut the answer differently. Without a control, a CoT effect could come from that change
alone. `free_zero` vs `qwen_eval` measures the pre-fill, `cot` vs `free_zero` the reasoning.

**Few-shot examples.** Handwritten (`column_title`, `moving_average`, `merge_intervals`), each in both benchmark
formats, so the model sees solved tasks that look exactly like its task (HumanEval: signature and docstring with `>>>`
examples, the answer repeats them and adds the body, as the model does in the zero-shot runs; MBPP: one sentence and one
assert). MBPP's usual few-shot source, its prompt split (tasks 1 to 10), cannot be used: MBPP+ contains tasks 2, 3, 4,
6, 7, 8 and 9. Decontamination (`tests/test_prompts.py`): no example name is a benchmark entry point, no 8-word sequence
of an example appears in any HumanEval+ or MBPP+ prompt of either version, every answer passes its asserts and doctests.
The nearest tasks were read by hand: HumanEval/127 also uses closed intervals (but asks whether the length of an
intersection is prime), Mbpp/108 merges three lists into one sorted list; neither is the same problem.

**Code extraction for free answers.** `last_code_block(text, entry_point)`: the last python (or untagged) fenced block
that defines the entry point; else the last python block; else Qwen's rule. An unclosed last block counts (an answer cut
by the token limit). Choosing the block that defines the function matters: free answers often end with a usage example
block (`print(f(...))`). EvalPlus' sanitizer then runs on that code in the sandbox, as for every answer.

**Context.** With the 2,048-token answer budget every prompt fits the 4,096 context. Longest prompts (HumanEval/129):
431 tokens zero-shot, 1,251 few-shot, 452 CoT. Few-shot makes the mean HumanEval prompt 5.7 times longer (994 vs 174
tokens), so its cost is prefill (TTFT), while CoT's cost is output tokens.

**What the report computes** (`python -m harness.report`, once runs named `<artifact>@<protocol>` exist):
- `prompt_comparisons-*.csv`: per model, McNemar and bootstrap CI for fewshot3, free_zero and cot vs zero-shot, and
  cot vs free_zero; Holm over all prompt comparisons of one dataset.
- `prompt_gaps-*.csv`: the main question. With gap_X = Pass@1(Q8_0, X) - Pass@1(L, X) for a lower level L,
  ```
  recovery(B over A) = gap_A - gap_B,  per task d = (hi_A - lo_A) - (hi_B - lo_B),  recovery = 100 * mean(d)
  ```
  with a paired bootstrap 95% CI over the tasks. Recovery > 0 with a CI above 0: prompt B wins back part of the loss.
- `prompt_cost-*.csv`: mean prompt and output tokens, share of answers that hit the token limit, TTFT, total generation
  time and time per solved task (SPACE efficiency).
- `figures/pass1_by_prompt-*.pdf`: Pass@1 against measured bpw, one line per prompt.
The ladder, RQ4 tables, main figures, the failure analysis (`harness.analysis`) and the dashboard use the zero-shot runs
only, so the variants cannot shift the leave-one-out difficulty or the plots.

**Run** (after the main runs; about 3 to 4 GPU hours estimated, CoT is most of it):
`.venv/bin/python -m harness.bench run configs/eval/prompt_ablation.yaml`. A dry run with `--limit 2` first.

**Safety of the change.** The zero-shot prompts are byte-identical to before (a digest of all 1,105 rendered EvalPlus
prompts is pinned in the tests), and every finished 7B main-run config still plans zero new generations and counts as
scored, so the main runs and their resume logic are untouched.

**Results** (run 2026-10-30, `logs/eval/prompt-ablation-20261030-185502.log`, 7B GGUF, balanced profile; Pass@1 plus,
difference to zero-shot with pre-fill, Holm over the 12 comparisons of one dataset):

| Level | Prompt | HE+ | diff | MBPP+ | diff |
|---|---|---|---|---|---|
| Q8_0 | zero-shot (pre-fill) | 86.0 | | 71.7 | |
| | three-shot | 81.7 | -4.3 | 68.7 | -3.0 |
| | free answer | 82.9 | -3.0 | 72.9 | +1.3 |
| | CoT | 81.1 | -4.9 | 69.2 | -2.5 |
| Q4_K_M | zero-shot (pre-fill) | 86.0 | | 71.4 | |
| | three-shot | 79.9 | -6.1 | 70.2 | -1.3 |
| | free answer | 81.7 | -4.3 | 71.4 | 0.0 |
| | CoT | 79.9 | -6.1 | 67.9 | -3.5 |
| Q2_K | zero-shot (pre-fill) | 78.7 | | 63.2 | |
| | three-shot | 75.0 | -3.7 | 61.4 | -1.8 |
| | free answer | 78.0 | -0.6 | 67.2 | +4.0 |
| | CoT | 73.2 | -5.5 | 64.9 | +1.8 |

- No difference is significant after Holm (smallest adjusted p 0.26, Q4_K_M three-shot on HE+; unadjusted 0.02).
- No prompt wins back a significant part of the Q2_K loss. Best point estimates on MBPP+: CoT recovers 4.3 points of
  the 8.5-point gap (95% CI -1.0 to 9.8), free answer 2.8 (-1.8 to 7.5). On HE+ every recovery CI spans 0.
- Three-shot does not hurt Q2_K more than Q8_0 (-3.7 vs -4.3 on HE+), so the longer prompt has no low-bit penalty
  here. The filler control is therefore not run (its trigger: three-shot at Q2_K significantly below zero-shot).
- Prompts move many tasks both ways with a small net effect (Q8_0 MBPP+ three-shot: 35 lost, 23 gained). At n = 1
  greedy, prompt choice moves Pass@1 by up to 6 points, close to the Q8_0 to Q2_K loss on HE+ (7.3).
- Why three-shot loses: on MBPP the answers get shorter (5.2 vs 7.7 non-empty lines at Q8_0, 47 vs 80 output tokens),
  copying the short handwritten examples. Lost tasks are terse rewrites that are wrong (HumanEval/6 one-liner) or miss
  an import (HumanEval/8 uses `reduce`). CoT and free-answer losses are wrong output or plus-only failures, not
  extraction failures (no empty or syntax labels among them).
- Cost: three-shot raises mean TTFT 5x (55 to 284 ms at Q8_0, HE+); CoT and free answer raise output tokens about
  2.6 to 4.4x and time per solved task 3 to 4x.
- Figure: `figures/pass1_by_prompt-primary-sanitized.pdf`; tables: `results/prompt_{comparisons,gaps,cost}-*.csv`.

## 11. Speed runs (RQ2), run 2026-10-31

**Conditions.** GPU power limit 80 W in every power profile on this laptop under Linux (Extreme included; Dynamic
Boost is not running), so every number is "RTX 4080 Laptop GPU at 80 W". CPU: `powermode fixed 4500 3500 4000`
(P-cores 4.5 GHz, E-cores 3.5 GHz, uncore 4.0 GHz, Extreme platform profile). An A/B test against `powermode bench`
on three configs changed TPS and TTFT by -0.9% to +1.3%, inside the noise (`results/speed_ab/`). `harness.speed`
refuses a run whose GPU limit is not 80 W, so the conditions cannot drift.

**Workload.** 512-token code prompt, 128 new tokens with EOS ignored, context 4,096; 1 warmup and 5 measured reps;
cool-down to 50 C before each config; two passes, the second in reverse order (`scripts/run_speed.sh`, 39 min,
`logs/speed/speed-20261031-153939.log`). All 49 configs ran in both passes; the passes agree within 2.7%.

**Roofline.** `TPS_max = 432 GB/s / bytes read per token`. Bytes read per token = the weight files minus the input
embedding table when the model has a separate output head (a token reads one row of it): 7B and 14B everywhere, and
3B EXL2 (it stores a quantized head next to the FP16 table). The FP16 embedding table also makes the measured bpw of
AWQ and EXL2 look higher than their bandwidth cost (7B AWQ: 5.57 GB on disk, 4.48 GB read per token).

**Results** (`results/speed_summary.csv`, `figures/speed_vs_bpw.pdf`):
- Decode is memory bound: 7B GGUF Q8_0 reaches 86% of the roofline (49.4 tok/s), 3B BF16 85%.
- Fewer bits is faster, but less than the bytes suggest. The share of the roofline falls with the bit-width
  (7B GGUF 86% at Q8_0, 77% at Q4_K_M, 68% at Q3_K_M and Q2_K; 3B 85% at BF16 to 52% at Q2_K): unpacking k-quants
  costs math per byte. 3B Q3_K_M is no faster than Q4_K_M (145 vs 146 tok/s).
- Prefill (TTFT) gets slower at low bits in GGUF: 7B Q8_0 142 ms, Q4_K_M 150 ms, Q2_K 177 ms; 14B Q4_K_M 292 ms,
  Q2_K 357 ms. Q6_K is a local bump (7B 164 ms). Prefill is compute bound and pays the dequantization.
- Formats at similar bandwidth: vLLM AWQ is the most efficient decoder (82% of the roofline at 7B and 14B; 7B
  78.6 tok/s, faster than GGUF Q4_K_M at 76.0). EXL2 reaches 55 to 75% but is fastest at the lowest bits (7B 2.5 bpw
  96.6 tok/s). GGUF has the shortest TTFT at every size.
- Calibration variants (imatrix, WikiText, g1q8) have the same speed as their plain level, as expected.
- RQ4 at equal memory: 14B Q3_K_M + code imatrix needs 7.62 GiB in generation, 7B Q8_0 7.59 GiB. The 14B is 14%
  slower in decode (42.4 vs 49.4 tok/s) and needs twice the TTFT (308 vs 142 ms), for +7.2 points on BCB Full.
- Peak VRAM in generation: 3B 1.6 to 4.2 GiB, 7B 3.2 to 8.4 GiB, 14B 6.2 to 10.6 GiB (14B AWQ, the only config
  above 10 GiB).

**Power.** The 80 W cap held the SM clocks down in 54 to 98% of the samples (memory clock stayed at its maximum);
thermal clock reasons appeared in up to 26% of samples at 44 to 55 C. Decode, which is bandwidth bound, is barely
affected (Extreme vs balanced: 147.4 vs 146.4 tok/s); prefill would probably be faster at a higher limit (not
measured, stated as a limitation).

## 12. Closeness to BF16 for every format (PPL and KLD), run 2026-11-10

**What.** Perplexity and mean KL divergence to BF16 for all 48 quantized models (3B 20, 7B 19, 14B 9) on two
held-out texts, `results/kld_summary.csv` (with measured bpw and EvalPlus plus Pass@1 per row) and
`figures/kld_vs_bpw.pdf` (log y axis). Built by `python -m harness.closeness` from the logs below.

**One procedure for all formats.** Every number uses llama-perplexity's BF16 reference logits
(`work/gguf/<size>/kld/`, 50 chunks of 512 tokens, the second half of each chunk scored, the same tokens):
- GGUF: llama-perplexity itself (`scripts/sanity/check_gguf.sh`, logs from quantization: `logs/sanity_*_gguf.log`,
  `logs/check_14b_*.log`, `logs/sanity_3b_official.log`).
- AWQ: llama.cpp cannot load AWQ, so `scripts/sanity/awq_dequant.py` turns the AWQ checkpoint into a plain BF16
  checkpoint of the same weights (int4 values times scales, AWQ-folded norms), which is converted to a BF16 GGUF and
  measured by llama-perplexity (`scripts/sanity/kld_awq.sh`, `logs/kld/kld_awq_*.log`). Check: on 3B the dequantized
  checkpoint gives logits identical to transformers' own AWQ loading (max difference 0.0). Caveat: this measures the
  AWQ weights, not vLLM's Marlin kernel arithmetic; kernel rounding is far below the quantization error.
- EXL2: `scripts/sanity/kld_exl2.py` reads the reference file (header `_logits_`, n_ctx, n_vocab, n_chunk, tokens,
  then per scored token a scale, a minimum log-prob and 16-bit log-probs) and computes PPL, KLD and same top token
  exactly like llama-perplexity (`logs/kld/kld_exl2.log`). Check: its BF16 perplexity from the file equals
  llama-perplexity's to six digits (3B code 2.249633), and a rerun reproduced every line.

**Findings (code text unless stated).**
- KLD tracks Pass@1. Spearman rank correlation between KLD on code and plus Pass@1, within each size:
  3B -0.92 (HumanEval+) / -0.97 (MBPP+) over 20 models, 7B -0.92 / -0.94 over 19, 14B -0.80 / -0.86 over 9.
  Cheap KLD on held-out code ranks the models almost like the benchmarks do.
- At 8 and 6 bits every format is practically BF16: KLD below 0.001, same top token 99%.
- At about 4 bits GGUF Q4_K_M and EXL2 4.0 bpw are close (7B 0.0054 vs 0.0057; 14B 0.0038 vs 0.0057). AWQ w4g128
  has about twice the KLD of Q4_K_M (7B 0.0107, 14B 0.0076, 3B 0.0187 vs 0.0113) although its measured bpw is
  higher. Its measured bpw counts the 16-bit embedding and head; the linear layers are uniform 4-bit, while Q4_K_M
  keeps some tensors at 6 bits. Pass@1 barely separates them (7B HE+ 84.8 vs 86.0, two problems; no paired test between them).
- Below 4 bits EXL2 is further from BF16 than GGUF at a similar bpw (7B EXL2 3.0 bpw 0.033 at 4.17 bpw vs Q3_K_M
  0.016 at 4.00 bpw).
- Calibration domain: the GGUF imatrix domain barely matters (7B Q2_K code vs wiki imatrix 0.044 vs 0.045), but
  EXL2 follows its calibration text: at 2.5 bpw code calibration gives 0.067 on code and 0.393 on WikiText, wiki
  calibration 0.155 and 0.221. The imatrix itself helps (7B Q2_K 0.073 plain, 0.044 with code imatrix).
- 3B plain Q3_K_M and Q2_K collapse (KLD 1.8 and 10.3), as found during quantization; g1q8 and imatrix fix it.

## 13. llama-bench cross-check of the GGUF speeds, run 2026-11-10

**What.** llama.cpp's own `llama-bench` (same build, 970b51c) on all 31 GGUF configs of the speed runs, with our
workload: prefill of 512 tokens (pp512) and 128 tokens generated after a 512-token context (tg128 at depth 512),
5 repetitions, all layers on the GPU, flash attention auto, cool-down to 50 C before each model
(`scripts/llama_bench.sh`, raw JSONL in `results/llama_bench/`, logs `logs/speed/llama-bench-20261110-*.log`).
`python -m harness.crosscheck` writes `results/llama_bench_summary.csv`. TTFT is not a llama-bench number; its
estimate is the pp512 time plus one tg step.

**Conditions.** GPU limit 80 W (checked with `nvidia-smi -q`), CPU clocks locked at P 4500 / E 3500 / uncore
4000 MHz, platform profile max-power, but the power-profiles daemon reported balanced (powermode status "custom")
instead of performance as on 31 October. The CPU A/B of 31 October found no CPU-mode effect at 80 W.

**Results.**
- Decode agrees: our TPS minus llama-bench's is -2.0% to +5.7% (3B), +2.9% to +5.1% (7B), -1.2% to +5.8% (14B);
  most configs are 2 to 4% faster in our harness. Rank agreement within size (Spearman): 3B 0.84, 7B 0.97, 14B 0.94.
  The 3B value is lower because its Q3_K_M and Q2_K variants differ by about 1% and swap places.
- TTFT ranks agree (Spearman 0.81 / 0.87 / 0.89), but our measured TTFT is 0 to 18% lower than the llama-bench
  estimate, most for the compute-heavy 3B BF16 (87 vs 106 ms). A likely reason, not tested: llama-bench runs five
  prefills back to back, which keeps the power-capped GPU at its limit, while harness.speed alternates one short
  prefill with a decode run.
- Conclusion: the speed numbers in section 11 are not an artifact of our harness or llama-server; the decode ladder
  and the low-bit TTFT growth (7B 142 ms at Q8_0 to 177 ms at Q2_K; llama-bench 158 to 188 ms) appear in both tools.

## 14. GBNF ablation: JSON output with and without a grammar, run 2026-11-10

**What.** Does grammar-constrained decoding make a quantized model's structured output reliable, and what does a JSON
answer cost? 7B GGUF Q8_0, Q4_K_M and Q2_K on HumanEval+ (164 tasks, primary data, sanitized scoring), llama.cpp,
greedy (`configs/eval/json_ablation.yaml`, log `logs/eval/json-ablation-20261110-183407.log`). Two new protocols in `harness/prompts.py` share one prompt:
the zero-shot task without the pre-fill, plus an instruction to answer with one JSON object
`{"code": ..., "explanation": ...}`.
- `json_free`: nothing enforces the format.
- `json_gbnf`: llama.cpp samples only tokens allowed by `harness/grammar/answer_json.gbnf` (exactly that object,
  keys in order, JSON string escapes, bounded whitespace). The grammar text travels with each task to the worker.

So json_gbnf vs json_free isolates the grammar, and both against the zero-shot main run (qwen_eval) show the cost of
asking for JSON at all. Scoring takes the code field of a valid object (`postprocess.json_code`); no valid object
means no code, so a format failure is a failed task. Compliance (`postprocess.json_answer`): strict = the whole
output is the object (what a program reading it needs), fenced = inside a ```json block, embedded = text around it,
none. `results/json_output-primary-sanitized.csv`, paired tests (McNemar, Holm over the dataset) in
`results/json_comparisons-primary-sanitized.csv`.

| 7B level | Prompt | HE+ Pass@1 | Strict | Fenced | None | Code escaped twice |
|---|---|---|---|---|---|---|
| Q8_0 | zero-shot (qwen_eval) | 86.0 | | | | |
| Q8_0 | json_free | 53.7 | 0% | 77% | 23% | 12% |
| Q8_0 | json_gbnf | 56.7 | 100% | 0% | 0% | 30% |
| Q4_K_M | zero-shot | 86.0 | | | | |
| Q4_K_M | json_free | 57.9 | 0% | 80% | 20% | 7% |
| Q4_K_M | json_gbnf | 58.5 | 100% | 0% | 0% | 26% |
| Q2_K | zero-shot | 78.7 | | | | |
| Q2_K | json_free | 53.0 | 42% | 36% | 22% | 4% |
| Q2_K | json_gbnf | 71.3 | 100% | 0% | 0% | 5% |

**Findings.**
- The grammar makes the format reliable at every level: 100% strict JSON. Without it no answer at Q8_0 or Q4_K_M is
  bare JSON (the model wraps it in a ```json block), and about a fifth are broken JSON: 99 of the 106 broken
  answers copy the docstring with raw `"""`, which ends the JSON string early.
- Asking for JSON costs a lot of Pass@1, with or without the grammar: Q8_0 -32.3 (json_free) and -29.3 (json_gbnf)
  points, Q4_K_M -28.0 and -27.4 (all p_holm < 0.001). Most of it is escaping, not coding: the model escapes its
  code twice (`\\n` inside the JSON string), so the decoded code is one line with literal backslash-n and fails to
  parse. Every such answer fails (Q8_0 json_gbnf 50 of 50). The other Q8_0 json_gbnf answers pass 93 of 114 (82%,
  zero-shot 86%). Nothing is repaired: a program reading the JSON would get the same broken code.
- The grammar alone (json_gbnf vs json_free) helps only where the free format fails most: Q2_K +18.3 points
  (CI 11.6 to 25.0, p_holm < 0.001); at Q8_0 +3.0 and Q4_K_M +0.6 (not significant). With the grammar Q2_K loses
  7.3 points to its zero-shot run (CI -13.4 to -1.2, p_holm 0.28; Holm over all 24 JSON comparisons, section 14.2).
- Q2_K under the grammar scores above Q8_0 under the grammar (71.3 vs 56.7) because it escapes twice far less often
  (8 vs 50 answers). The quantized model kept fewer of the higher model's formatting habits; this is a format effect,
  not better coding. It also answers bare JSON without a grammar more often (42% vs 0%).
- Caveats: one benchmark, one prompt wording, greedy decoding, llama.cpp only (GBNF is a llama.cpp feature; vLLM and
  ExLlamaV2 were not tested). A different instruction (for example "do not escape twice", or a code field after the
  explanation) could change the escaping rate; not tested.

### 14.1 Follow-up: a second instruction against double escaping (run 2026-11-10)

**What.** Is the JSON loss the format or the wording? One new protocol, `json_gbnf_ex`: the same grammar, but the
instruction shows a worked example instead of placeholders and adds two rules ("Include every import the code needs",
"Write each line break in the code as \\n (one backslash), never as \\\\n"). 7B Q8_0 only, HumanEval+
(log `logs/eval/json-ablation-ex-20261110-192837.log`).

**Tuning, stated openly.** The wording was changed once before the run. A first example without an import line fixed
the escaping in a 5-task dry run but made the model drop its own imports (3 of 5 failed with NameError), so the example
got an import and the import rule was added. The second dry run passed 4 of 5; no further changes, to avoid fitting
the wording to a few tasks. Both dry runs used the first HumanEval tasks, which are also in the full run.

| 7B Q8_0, HumanEval+ | Pass@1 base / plus | Strict JSON | Code escaped twice |
|---|---|---|---|
| zero-shot (qwen_eval) | 90.2 / 86.0 | | |
| json_gbnf (placeholders) | 58.5 / 56.7 | 100% | 50 of 164 |
| json_gbnf_ex (worked example) | 84.8 / 78.7 | 100% | 2 of 164 |

**Findings.**
- The wording, not the JSON format, caused most of the loss: json_gbnf_ex vs json_gbnf +22.0 points (CI 14.6 to
  29.3; 42 tasks gained, 6 lost; p_holm < 0.001). Double escaping fell from 50 answers to 2.
- Against zero-shot, json_gbnf_ex is 7.3 points lower (CI -12.8 to -1.8; 17 tasks lost, 5 gained), not significant
  after Holm (p_holm 0.19 over all 24 JSON comparisons of section 14.2; 0.07 when only 15 existed). Its base-to-plus gap (6.1 points) is close to the other free-answer prompts (free_zero 4.9,
  cot 7.3).
- New failure from the example: 2 answers return the example function itself (HumanEval/38 and /50, prompts with two
  functions). Examples can leak into answers.
- So for a local code assistant: a grammar guarantees the JSON shape, but the instruction still decides whether the
  code inside it is usable. Not tested: the new wording without the grammar, other levels, MBPP+.

### 14.2 Completing the grid: the second wording at every level (run 2026-11-10)

**What.** Sections 14 and 14.1 left an uneven design: the placeholder wording at three levels, the worked-example
wording at Q8_0 only, so the level comparison mixed two wordings. Five more configs complete a 2 x 2 grid per level
(wording x grammar): `json_free_ex` (the worked-example instruction, no grammar) at Q8_0, Q4_K_M, Q2_K, and
`json_gbnf_ex` at Q4_K_M and Q2_K. The wording was not changed again. 7B GGUF, HumanEval+, log
`logs/eval/json-ablation-grid-20261110-222322.log` (about 35 min). Holm now runs over 24 comparisons (8 pairs x 3 levels),
so the p_holm values of 14 and 14.1 above were updated.

HE+ Pass@1 (plus), strict JSON share in brackets:

| 7B level | zero-shot | json_free | json_gbnf | json_free_ex | json_gbnf_ex |
|---|---|---|---|---|---|
| Q8_0 | 86.0 | 53.7 (0%) | 56.7 (100%) | 78.7 (74%) | 78.7 (100%) |
| Q4_K_M | 86.0 | 57.9 (0%) | 58.5 (100%) | 77.4 (72%) | 79.3 (99%) |
| Q2_K | 78.7 | 53.0 (42%) | 71.3 (100%) | 70.1 (90%) | 72.6 (97%) |

Code escaped twice, worked-example wording: 1, 1, 0 answers without the grammar and 2, 1, 0 with it (placeholder
wording: up to 50). Without the grammar the new wording still wraps a quarter of the answers at Q8_0 and Q4_K_M in a
```json block (lenient parse 98%, strict 72 to 74%).

**Findings.**
- **Wording is the large effect, at every level.** Without the grammar the worked example gains +25.0, +19.5 and
  +17.1 points (Q8_0, Q4_K_M, Q2_K; all p_holm < 0.002). With the grammar it gains +22.0 and +20.7 at Q8_0 and
  Q4_K_M (p_holm < 0.001) but only +1.2 at Q2_K (not significant): Q2_K hardly escaped twice under the old wording,
  so there was little to fix.
- **With a good wording the grammar adds no accuracy.** json_gbnf_ex vs json_free_ex: 0.0, +1.8, +2.4 points, none
  significant. Its value is the format: 97 to 100% strict JSON instead of 72 to 90%. The large grammar gain at Q2_K
  in section 14 (+18.3) only existed under the weak wording.
- **The cost of answering in JSON is about the same at every level.** Against zero-shot the worked-example wording
  loses 6.1 to 8.5 points (json_gbnf_ex -7.3, -6.7, -6.1; json_free_ex -7.3, -8.5, -8.5). Each CI excludes zero, but
  none is significant after Holm over 24 comparisons (p_holm 0.14 to 0.45). So a JSON answer costs a few points,
  and the cost does not grow at lower bit-widths; the study is too small to pin the size down.
- **A grammar does not stop low-bit loops.** At Q2_K 5 answers (3%) run to the token limit with or without the
  grammar (repeated `assert` lines or repeated code inside the JSON string), and the mean answer grows from about
  130 to 230 tokens with the new wording. The grammar fixes the outer shape, not what the model writes inside a
  string. One Q4_K_M grammar answer also loops (backslashes).
- **Examples leak.** HumanEval/38 and /50 copy the example function at Q8_0 and Q4_K_M, HumanEval/32 at Q2_K, in both
  _ex protocols.

**Summary for the report.** Grammar-constrained decoding guarantees the JSON shape (and is the only way to get bare
JSON reliably), but accuracy depends on the instruction: a worked example removes the double escaping that cost up
to 30 points. With a good instruction, JSON output costs about 6 to 8 points at every level (not significant after
correction), and the grammar adds no accuracy. Limits: one model size, HumanEval+ only, one wording tuned once on
the first HumanEval tasks (section 14.1).

## 15. Mutation testing with Mutmut, run 2026-11-10

**What.** Coverage says a line ran; it does not say a test would notice if the line were wrong. Mutation testing makes
many small wrong versions of the code (mutants: `<` to `<=`, `0` to `1`, a string changed, an argument removed) and
runs the tests on each. A mutant is *killed* if some test fails, and *survives* if all pass. Mutation score =
killed / all mutants.

**Setup.** Mutmut 3.8.0, settings in `pyproject.toml` (`[tool.mutmut]`), one command: `scripts/mutation.sh` (CPU only,
about 8 s). Mutated: `harness/metrics.py`, `harness/stats.py` and `harness/guard/ast_filter.py`, the code behind every
reported number and the first security control. Each mutant is tested by `tests/test_harness_metrics_stats.py` and
`tests/test_harness_guard.py` only. Result per mutant: `results/mutation/mutmut_results.txt`.

| Module | Mutants | Killed, first run | Killed, final | Equivalent (survive) |
|---|---|---|---|---|
| metrics.py | 79 | 64 (81.0%) | 76 (96.2%) | 3 |
| stats.py | 294 | 175 (59.5%) | 286 (97.3%) | 8 |
| guard/ast_filter.py | 234 | 204 (87.2%) | 226 (96.6%) | 8 |
| total | 607 | 443 (73.0%) | 588 (96.9%) | 19 |

**What the first run found.** 164 mutants were not killed:
- 87 in `stats.gap_change_ci`: its test lived in `tests/test_prompts.py`, outside the selected files (moved).
- The AST filter's finding line numbers were never checked: a mutant reporting no line survived. Also untested:
  `hasattr`, `getattr` with a non-dunder blocked name (`'modules'`) or an unlisted dunder (`'__len__'`), the names
  `__loader__` and `__spec__`, `io.open(..., 'w')` (attribute call), a relative import followed by another import
  (`continue` to `break` stopped the scan), and two inputs that would crash a mutant (`getattr(o)`, `f()(1)`).
- McNemar: the exact test boundary (24 vs 25 discordant tasks) and the cap at p = 1 for a tie were untested.
- Bootstrap: default seed and resample count, the percentile choice, and the scale (100 points) were untested. With
  10,000 resamples on 0/1 data the percentiles fall on a few lattice values, so a slightly wrong percentile or seed
  gives the same CI; a test with 7 resamples and a step-by-step reference implementation pins them.
- `pass_at_1` rounding, the roofline input boundary, `holm` with one value, `compare` passing its options on, and the
  error messages.

**Equivalent mutants (19).** No test can kill them, because the program behaves the same for every valid input:
- `rng.integers(n, size)` vs `rng.integers(0, n, size)`: the same random numbers (2).
- `dtype=bool` / `dtype=float` removed in `np.asarray` (`_paired`, `holm`, `mean_std`): booleans, 0/1 lists and
  float lists behave the same either way (8).
- `pass_at_k`: `n - c < k` to `n + c < k`. When `n - c < k` the product contains the factor `1 - k/k = 0`, so the
  general formula also returns 1.0 (1).
- Default values of `getattr(..., "lineno", 0)`: every AST node and every `SyntaxError` in Python 3.12 has `lineno`
  (null bytes also raise `SyntaxError`) (6).
- `_top(None)`: a module name is `None` only for relative imports, which are handled before (1).
- `warnings.simplefilter("ignore", SyntaxWarning)` to ignore all warnings: `ast.parse` emits only SyntaxWarning (1).

So every non-equivalent mutant is killed (588 of 588). 18 new test cases; the full suite has 238 (CPU only), line
coverage of the three modules 100%, of `harness/` 93%.
