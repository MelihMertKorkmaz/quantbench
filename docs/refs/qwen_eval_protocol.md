# Qwen2.5-Coder evaluation protocol (EvalPlus, instruct models)

Source: `QwenLM/Qwen2.5-Coder` (now redirects to `QwenLM/Qwen3-Coder`), path `qwencoder-eval/instruct/eval_plus/`,
commit `33bc6aabd7791ad7b32f7e92104f11f2359ba890` (fetched 2026-10-27). The repository declares no license, so the files are not copied here:
`scripts/fetch_third_party.py` downloads them, pinned by SHA256, into `third_party/qwen_eval_ref/`.
These are the files behind the published HumanEval(+) / MBPP(+) numbers of the Qwen2.5-Coder technical report.

## What they do
| Item | Qwen | Ours (harness) |
|---|---|---|
| EvalPlus | `evalplus==0.2.1` (`requirements.txt`) | 0.2.1, in our sandbox image |
| Data | 0.2.1 defaults: HumanEval+ v0.1.9 (164), MBPP+ v0.1.0 (399) | same, pinned in `data/benchmarks/` + SHA256 |
| Decoding | `--greedy`, n=1, batch 1 (vLLM) | greedy, one request at a time |
| Prompt | ChatML below, task prompt `.strip()`, no contract, same for both datasets | same text, tokenized once, same ids for every backend |
| Response prefix | assistant turn starts with "```python\n" | same |
| Stops | `<\|endoftext\|>`, `<\|endofmask\|>`, `</s>`, `\nif __name__`, `\ndef main(`, `\nprint(`, `\n#`, `\n```` + model EOS ids | same list + EOS ids 151645, 151643 |
| Max new tokens | 2048, but `max_model_len=1536` caps prompt + output | 2048, context 4096 |
| Post-processing | `text.replace("\t", "    ")`, keep text before the first ```` ``` ```` | same |
| Solution | the completion alone (not prompt + completion), one `.py` per task | same, as JSONL `solution` |
| Scoring | `evalplus.sanitize`, then `evalplus.evaluate` on raw and sanitized | same, inside Docker |
| dtype | bfloat16, `enforce_eager=True` | per backend (BF16 GGUF for the 16-bit reference) |

### Which EvalPlus and which data? Not fully determined
- `requirements.txt` pins `evalplus==0.2.1`, whose defaults are HumanEval+ v0.1.9 and MBPP+ v0.1.0 (399 tasks).
- But `test.sh` runs `python -m evalplus.sanitize` inside the folder, and the folder vendors EvalPlus as a git submodule
  at `evalplus/evalplus@899b2b3` (2024-05-14). There, `sanitize` is the tree-sitter version with a CLI (0.2.1's
  `sanitize.py` has no CLI), and the data defaults are HumanEval+ **v0.1.10** and MBPP+ **v0.2.0** (378 tasks).
  The folder also vendors `tree-sitter-python`. Fetched as `third_party/qwen_eval_ref/evalplus_899b2b3_sanitize.py`.
- So the published numbers are on one of the two data versions, most likely sanitized with the tree-sitter sanitizer.
  We therefore score **both** versions and report both. The image `ganler/evalplus` (0.4.0.dev2) has the same
  tree-sitter sanitizer lineage and both data versions can be forced with `HUMANEVAL_OVERRIDE_PATH` / `MBPP_OVERRIDE_PATH`.
- Prompts: HumanEval+ v0.1.9 and v0.1.10 prompts are identical (4 tasks differ in tests only: 1, 28, 99, 160).
  MBPP+ v0.2.0 drops 21 tasks and rewrites 18 prompts (removes geeksforgeeks URLs, e.g. Mbpp/735, Mbpp/780).
  The harness reuses a generation when the prompt is identical and generates the 18 changed prompts separately.

### Other traps
- `generation_config.json` of the model sets `repetition_penalty: 1.1`, `temperature: 0.7`. Recent vLLM applies
  generation_config defaults automatically; Qwen's 2024 vLLM run did not. Every worker sets penalty 1.0 explicitly.

Difference that matters: only the 1536 context cap. It cuts runaway generations earlier; those fail either way,
so pass rates are not affected. Our truncation counts use our own 2048-token limit.

## Prompt (exact, from `ChatML.codegen`)
```
<|im_start|>system
You are an intelligent programming assistant to produce Python algorithmic solutions<|im_end|>
<|im_start|>user
Can you complete the following Python function?
```python
{prompt}
```
<|im_end|>
<|im_start|>assistant
```python
```
(`{prompt}` is the task prompt after `.strip()`; the text ends with a newline after "```python".)

---

# BigCodeBench-Instruct (added 2026-10-28)

Source: same commit, `qwencoder-eval/instruct/BigCodeBench/`. The repository declares no license, so the scorer is
not committed: `scripts/fetch_third_party.py` downloads it into `third_party/qwen_bigcodebench/` and checks SHA256.

| Item | Qwen (`test.sh`, `generate.py`, `model.py`) | Ours (`harness/benchmarks/bigcodebench.py`) |
|---|---|---|
| Data | vendored JSON, BigCodeBench `v0.1.0_hf`: full 1,140, hard 148 (subset, same prompts) | the same files, `data/benchmarks/bigcodebench_v0.1.0_hf_{full,hard}.json` + SHA256 |
| Split | `instruct` (also `complete` in their run; we use instruct only) | instruct |
| Prompt | chat template via `tokenizer.apply_chat_template` (adds Qwen's default system prompt); user: "Please provide a self-contained Python script that solves the following problem in a markdown code block:" + the instruct prompt in a ``` block; assistant prefix "Below is a Python script with a self-contained function that solves the problem and passes corresponding tests:" + "```python\n" | same, rendered with the local HF tokenizer (chat template identical for 3B/7B/14B) |
| Decoding | `--greedy`, n=1, batch 1, `max_new_tokens=1280` | greedy, 1280 |
| Stops | `<\|endoftext\|>`, `<\|endofmask\|>`, `</s>`, `\nif __name__`, `\ndef main(`, `\nprint(`, `\n```\n` | same |
| Solution | the completion, tabs to 4 spaces (no cut at a code fence) | same |
| Scoring | `sanitize.py --calibrate`, then `evaluate.py --no-gt` on `*-sanitized-calibrated.jsonl` (evaluate prepends `code_prompt` + `pass`, so the starter imports exist); 20 s per task without ground-truth timing | Qwen's own two scripts, run in `bigcodebench/bigcodebench-evaluate:v0.1.9` (digest `94d96145...`), offline sandbox |

Environment difference: Qwen's runs had network access; our sandbox has none. Five NLTK packages the tasks would
download are pinned and mounted read-only instead. Canonical solutions in our sandbox: 1,130 of 1,140 pass (99.1%);
the 10 that fail do so for every config (network: 7; timeouts: 3). Our root file system is also read-only (Qwen's
was writable), which fails a few answers that create folders at absolute test paths. Validation gate 2: Full 35.4 / 41.3
(3B / 7B; published 35.8 / 41.0), Hard 11.5 / 16.2 (14.2 / 18.2). See `docs/learn/harness_evaluation.md` section 8.
