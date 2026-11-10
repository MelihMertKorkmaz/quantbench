"""Prompt ablation: protocols, few-shot examples, code extraction, configs, report family (no Docker, no GPU)."""
import csv
import doctest
import hashlib
import json
import re

import pytest

from harness import bench, benchmarks, dto, fewshot, postprocess, prompts, report, stats, tasks

FAKE = "tests.fake_worker"
# Digest of every zero-shot prompt (both benchmarks, both data versions) as rendered before the ablation existed:
# the main runs' stored generations are keyed by these prompts, so they must never change.
QWEN_EVAL_DIGEST = "d6ee1ffc43a905236937ffb3ab22b964443fc66d0dbc56d6b0b0e61443e91568"


def _all_records(ds, b):
    return [r for recs in b.selection(ds).values() for r in recs]


def test_qwen_eval_prompts_are_unchanged():
    h = hashlib.sha256()
    for ds in ("humaneval", "mbpp"):
        b = benchmarks.get(ds)
        for v, recs in b.selection(ds).items():
            for r in recs:
                h.update(f"{ds}|{v}|{r['task_id']}|{postprocess.prompt_sha256(b.render(r))}\n".encode())
    assert h.hexdigest() == QWEN_EVAL_DIGEST
    assert benchmarks.get("humaneval", "qwen_eval") is benchmarks.get("humaneval")


@pytest.mark.parametrize("name", sorted(prompts.PROTOCOLS))
def test_every_prompt_fits_the_context_with_the_full_answer_budget(name):
    for ds in ("humaneval", "mbpp"):
        b = benchmarks.get(ds, name)
        longest = max(len(tasks.encode(b.render(r))) for r in _all_records(ds, b))
        assert longest + b.protocol.max_new_tokens <= b.protocol.ctx, (name, ds, longest)


def test_fewshot_shows_solved_examples_in_the_tasks_own_format():
    he, mb = tasks.select("humaneval", limit=1)[0], tasks.select("mbpp", limit=1)[0]
    for rec, ds, other in ((he, "humaneval", "mbpp"), (mb, "mbpp", "humaneval")):
        text = benchmarks.get(ds, "fewshot3").render(rec)
        zero = benchmarks.get(ds).render(rec)
        assert text.count("<|im_start|>user") == 4 and text.count("<|im_start|>assistant") == 4
        assert text.endswith(zero[zero.index("<|im_start|>user"):])         # the task turn is the zero-shot one
        for ex in fewshot.EXAMPLES:
            assert fewshot.pair(ex, ds)[0].strip() in text and fewshot.pair(ex, other)[0].strip() not in text
    assert benchmarks.get("humaneval", "fewshot3").stops == prompts.QWEN_STOPS


def test_free_answer_prompts_drop_the_prefill_and_cot_only_adds_the_instruction():
    rec = tasks.select("humaneval", limit=1)[0]
    free, cot = (benchmarks.get("humaneval", n) for n in ("free_zero", "cot"))
    a, b = free.render(rec), cot.render(rec)
    assert a.endswith("<|im_end|>\n<|im_start|>assistant\n") and b.endswith("<|im_start|>assistant\n")
    assert b.replace(prompts.COT_INSTRUCTION + "\n", "") == a
    assert benchmarks.get("humaneval").render(rec) == a + "```python\n"   # free_zero = zero-shot minus the pre-fill
    assert free.stops == cot.stops == prompts.EOS_STOPS


def test_last_code_block_picks_the_function_not_the_usage_example():
    text = ("Plan: sort, then scan.\n```python\ndef f(x):\n\treturn sorted(x)\n```\nUsage:\n```python\n"
            "print(f([2, 1]))\n```\n")
    assert postprocess.last_code_block(text, "f") == "def f(x):\n    return sorted(x)"
    assert postprocess.last_code_block(text) == "print(f([2, 1]))"
    assert postprocess.last_code_block("Steps.\n```py\ndef f():\n    return 1") == "def f():\n    return 1"  # unclosed
    assert postprocess.last_code_block("def f():\n    return 1\n```") == "def f():\n    return 1\n"     # no opening
    assert postprocess.last_code_block("```text\nnot code\n```\n```\ndef g(): pass\n```", "g") == "def g(): pass"
    cot = benchmarks.get("humaneval", "cot")
    assert cot.code(text, "f") == "def f(x):\n    return sorted(x)"
    assert benchmarks.get("humaneval").code(text, "f") == postprocess.qwen_code(text)


def test_fewshot_answers_are_correct():
    """Handwritten reference code (not model output), so it runs here and not in the sandbox."""
    for ex in fewshot.EXAMPLES:
        for ds in ("humaneval", "mbpp"):
            env = {}
            exec(fewshot.pair(ex, ds)[1], env)
            for t in ex["tests"]:
                exec(t, env)
        env = {}
        exec(fewshot.pair(ex, "humaneval")[1], env)
        runner = doctest.DocTestRunner(verbose=False)                   # the >>> examples in the docstring
        for test in doctest.DocTestFinder().find(env[ex["name"]], ex["name"], globs=env):
            runner.run(test)
        assert runner.tries > 0 and runner.failures == 0
        assert re.search(rf"^assert {ex['name']}\(", fewshot.pair(ex, "mbpp")[0], re.M)


def test_fewshot_examples_are_not_benchmark_tasks():
    recs = [r for ds in ("humaneval", "mbpp") for v in ("primary", "secondary") for r in tasks.load(ds, v)]
    words = lambda s: re.findall(r"[a-z0-9]+", s.lower())
    grams = lambda s: {tuple(w[i:i + 8]) for w in [words(s)] for i in range(len(w) - 7)}
    seen = set().union(*(grams(r["prompt"]) for r in recs))
    entry_points = {r["entry_point"] for r in recs}
    for ex in fewshot.EXAMPLES:
        assert ex["name"] not in entry_points
        assert not grams(ex["humaneval_prompt"]) & seen and not grams(ex["mbpp_prompt"]) & seen


def test_ablation_config_names_runs_by_prompt_and_keeps_the_model():
    cfgs = bench.load_configs(bench.ROOT / "configs" / "eval" / "prompt_ablation.yaml")
    base = {c.artifact: c for c in bench.load_configs(bench.ROOT / "configs" / "eval" / "qwc7b.yaml")}
    assert len(cfgs) == 9 and {c.protocol.name for c in cfgs} == {"fewshot3", "free_zero", "cot"}
    for c in cfgs:
        model, proto = c.artifact.split("@")
        assert proto == c.protocol.name and c.model_path == base[model].model_path and c.suite == "standard"
        assert c.measured_bpw == base[model].measured_bpw
    cot = next(c for c in cfgs if c.protocol.name == "cot")
    items = bench.plan(cot, ["humaneval"], 2, None)
    assert items[0]["stops"] == list(prompts.EOS_STOPS) and items[0]["text"].endswith("<|im_start|>assistant\n")
    assert bench.run_name("m", "qwen_eval") == "m" and bench.run_name("m", "cot") == "m@cot"
    with pytest.raises(ValueError):
        benchmarks.get("bcb_full", "cot")


def test_bench_runs_a_prompt_variant_into_its_own_files(tmp_path, monkeypatch):
    spec = tmp_path / "c.yaml"
    (tmp_path / "m.gguf").write_bytes(b"x")
    spec.write_text(f"models:\n  - artifact: fake\n    path: {tmp_path / 'm.gguf'}\n    fmt: gguf\n    level: Q4_K_M\n"
                    f"    size: 7b\n    n_params: 1\n    protocol: cot\n")
    monkeypatch.setitem(bench.WORKER_MODULE, "llamacpp", FAKE)
    assert bench.main(["run", str(spec), "--datasets", "humaneval", "--limit", "2", "--no-score",
                       "--results", str(tmp_path / "r")]) == 0
    gens = [json.loads(l) for l in (tmp_path / "r" / "raw" / "fake@cot" / "humaneval.jsonl").read_text().splitlines()]
    assert len(gens) == 2 and not (tmp_path / "r" / "raw" / "fake").exists()
    job = json.loads(next((tmp_path / "r" / "raw" / "fake@cot").glob("job-*.json")).read_text())
    assert job["tasks"][0]["stops"] == list(prompts.EOS_STOPS)


def test_gap_change_ci():
    res = stats.gap_change_ci([True] * 10, [True] * 5 + [False] * 5, [True] * 10, [True] * 10)
    assert res["gap_a"] == 50 and res["gap_b"] == 0 and res["recovery"] == 50
    assert res["ci_low"] <= 50 <= res["ci_high"]
    assert stats.gap_change_ci([True], [False], [True], [False])["recovery"] == 0
    with pytest.raises(ValueError):
        stats.gap_change_ci([True], [True], [True], [])


def _fake(root, model, prompt, level, bpw, passes):
    """Metrics, per-task results and raw generations of one run on the first len(passes) HumanEval tasks."""
    artifact = bench.run_name(model, prompt)
    cfg = dto.RunConfig(artifact=artifact, model_path="m", backend="llamacpp", size="7b", fmt="gguf", level=level,
                        measured_bpw=bpw, protocol=bench.protocol(prompt))
    b = benchmarks.get("humaneval", prompt)
    recs = b.selection("humaneval")["primary"][:len(passes)]
    d = root / "eval" / artifact / "humaneval-primary"
    d.mkdir(parents=True)
    rows = [dto.TaskResult(task_id=r["task_id"], dataset="humaneval", data_version="primary", scoring="sanitized",
                           base_passed=p, plus_passed=p, error_type="passed" if p else "wrong_output")
            for r, p in zip(recs, passes)]
    (d / "task_results-sanitized.jsonl").write_text("".join(r.model_dump_json() + "\n" for r in rows))
    raw = root / "raw" / artifact
    raw.mkdir(parents=True)
    gens = [dto.Generation(task_id=r["task_id"], dataset="humaneval", prompt_sha256=postprocess.prompt_sha256(
        b.render(r)), n_prompt_tokens=100 if prompt != "fewshot3" else 600, n_tokens=50 if prompt != "cot" else 300,
        completion="x", finish_reason="eos", ttft_ms=10.0, wall_ms=1000.0) for r in recs]
    (raw / "humaneval.jsonl").write_text("".join(g.model_dump_json() + "\n" for g in gens))
    m = dto.ConfigMetrics(config=cfg, dataset="humaneval", data_version="primary", scoring="sanitized",
                          n_tasks=len(passes), pass1_base=100 * sum(passes) / len(passes),
                          pass1_plus=100 * sum(passes) / len(passes), errors={}, n_blocked=0, started="t", finished="t")
    (root / "metrics").mkdir(exist_ok=True)
    (root / "metrics" / f"{artifact}.json").write_text(json.dumps([m.model_dump(mode="json")]))


def test_report_prompt_family(tmp_path):
    n = 40
    _fake(tmp_path, "q8", "qwen_eval", "Q8_0", 8.5, [True] * 36 + [False] * 4)
    _fake(tmp_path, "q2", "qwen_eval", "Q2_K", 3.2, [True] * 20 + [False] * 20)
    for p in ("fewshot3", "free_zero"):
        _fake(tmp_path, "q8", p, "Q8_0", 8.5, [True] * 36 + [False] * 4)
        _fake(tmp_path, "q2", p, "Q2_K", 3.2, [True] * 20 + [False] * 20)
    _fake(tmp_path, "q8", "cot", "Q8_0", 8.5, [True] * 36 + [False] * 4)
    _fake(tmp_path, "q2", "cot", "Q2_K", 3.2, [True] * 32 + [False] * 8)             # cot recovers 12 of 16 lost tasks
    assert report.main(["--results", str(tmp_path), "--figures", str(tmp_path / "fig")]) == 0
    read = lambda name: list(csv.DictReader(open(tmp_path / f"{name}-primary-sanitized.csv")))
    assert {r["family"] for r in read("comparisons")} == {"ladder"}
    assert {r["artifact"] for r in read("comparisons")} == {"q2"}                    # no @ runs in the ladder
    comp = read("prompt_comparisons")
    assert len(comp) == 2 * len(report.PROMPT_PAIRS) and all(r["n_tasks"] == str(n) for r in comp)
    cot = next(r for r in comp if r["model"] == "q2" and (r["prompt_a"], r["prompt_b"]) == ("qwen_eval", "cot"))
    assert float(cot["delta"]) == pytest.approx(30) and float(cot["p_holm"]) < 0.05
    gaps = {(r["prompt_a"], r["prompt_b"]): r for r in read("prompt_gaps")}
    assert float(gaps[("qwen_eval", "cot")]["recovery"]) == pytest.approx(30) and float(gaps[("qwen_eval", "fewshot3")]["recovery"]) == 0
    assert gaps[("qwen_eval", "cot")]["model_high"] == "q8" and gaps[("qwen_eval", "cot")]["model_low"] == "q2"
    cost = {(r["model"], r["prompt"]): r for r in read("prompt_cost")}
    assert float(cost[("q2", "cot")]["output_tokens_mean"]) == 300
    assert float(cost[("q2", "fewshot3")]["prompt_tokens_mean"]) == 600
    assert float(cost[("q2", "cot")]["time_per_solved_s"]) == pytest.approx(n / 32)
    assert (tmp_path / "fig" / "pass1_by_prompt-primary-sanitized.pdf").stat().st_size > 1000
    summary = read("summary")
    assert {r["prompt"] for r in summary} == {prompts.DEFAULT, *prompts.PROMPT_ABLATION} and len(summary) == 8
