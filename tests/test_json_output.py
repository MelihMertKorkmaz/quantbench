import json

from harness import bench, benchmarks, postprocess, prompts, report

GOOD = {"code": "def f(x):\n    return x + 1", "explanation": "Adds one."}


def test_json_answer_kinds():
    s = json.dumps(GOOD)
    assert postprocess.json_answer(s) == (GOOD, "strict")
    assert postprocess.json_answer("  \n" + s + "\n") == (GOOD, "strict")
    assert postprocess.json_answer(f"Here it is:\n```json\n{s}\n```\nDone.") == (GOOD, "fenced")
    assert postprocess.json_answer(f"Sure! {s} Hope it helps.") == (GOOD, "embedded")
    assert postprocess.json_answer("def f(x):\n    return x") == (None, "none")
    assert postprocess.json_answer(json.dumps({"code": "x"}))[1] == "none"                   # missing key
    assert postprocess.json_answer(json.dumps({**GOOD, "tests": "y"}))[1] == "none"          # extra key
    assert postprocess.json_answer(json.dumps({"code": 1, "explanation": "e"}))[1] == "none"  # wrong type
    assert postprocess.json_answer(s[:-5])[1] == "none"                                        # cut off


def test_json_code():
    assert postprocess.json_code(json.dumps(GOOD)) == GOOD["code"]
    assert postprocess.json_code("no json here") == ""
    fenced = {"code": "```python\ndef f(x):\n\treturn x\n```", "explanation": "e"}
    assert postprocess.json_code(json.dumps(fenced), "f") == "def f(x):\n    return x"


def test_json_protocols_differ_only_in_grammar():
    free, gbnf = prompts.get("json_free"), prompts.get("json_gbnf")
    task = 'def f(x):\n    """Add one."""\n'
    assert free.render(task) == gbnf.render(task)
    assert prompts.JSON_INSTRUCTION in free.render(task) and free.render(task).endswith("<|im_start|>assistant\n")
    assert free.grammar_text() is None
    g = gbnf.grammar_text()
    assert g.count("root") == 1 and '"\\"code\\""' in g and '"\\"explanation\\""' in g


def test_plan_carries_grammar_only_for_json_gbnf():
    man = bench.manifest()
    art = "qwc7b-gguf-Q4_K_M-nocal"
    for proto, has in (("json_gbnf", True), ("json_free", False), ("qwen_eval", False)):
        cfg = bench.load_configs(report.ROOT / "configs/eval/json_ablation.yaml", man)[0].model_copy(
            update={"protocol": bench.protocol(proto)})
        items = bench.plan(cfg, ["humaneval"], 2, None)
        assert len(items) == 2 and all(("grammar" in i) == has for i in items)
    assert benchmarks.get("humaneval", "json_gbnf").code(json.dumps(GOOD), "f") == GOOD["code"]


def test_prompt_rows_keep_families_apart():
    rows = [{"model": "m", "dataset": "humaneval", "prompt": p} for p in
            ("qwen_eval", "cot", "fewshot3", "json_free", "json_gbnf")]
    assert {r["prompt"] for r in report.prompt_rows(rows)} == {"qwen_eval", "cot", "fewshot3"}
    assert {r["prompt"] for r in report.prompt_rows(rows, prompts.JSON_PROTOCOLS)} == {
        "qwen_eval", "json_free", "json_gbnf"}


def test_double_escaped():
    once = json.dumps({"code": "def f():\n    return 1", "explanation": "e"})
    twice = json.dumps({"code": "def f():\\n    return 1", "explanation": "e"})
    assert not postprocess.double_escaped(postprocess.json_answer(once)[0]["code"])
    assert postprocess.double_escaped(postprocess.json_answer(twice)[0]["code"])
    assert not postprocess.double_escaped('s = "a\\\\nb"\nprint(s)')        # a real line break: not double escaped
