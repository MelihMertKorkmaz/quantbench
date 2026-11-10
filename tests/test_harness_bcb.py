import json

import pytest

from harness import bench, benchmarks, tasks
from harness.benchmarks import bigcodebench as bcb
from harness.sandbox import bigcodebench as sb

QWEN = bench.ROOT / "third_party" / "qwen_bigcodebench"


def test_data_pinned_and_hard_is_subset_with_same_prompts():
    full, hard = bcb.load("bcb_full"), bcb.load("bcb_hard")
    assert (len(full), len(hard)) == (1140, 148)
    by_id = {r["task_id"]: r for r in full}
    assert all(r["instruct_prompt"] == by_id[r["task_id"]]["instruct_prompt"] for r in hard)
    assert full[0]["task_id"] == "BigCodeBench/0" and isinstance(full[0]["libs"], list)


def test_prompt_matches_qwen_make_chat_prompt():
    # model.py, make_chat_prompt, rendered with Qwen2.5's chat template (default system prompt included)
    expected = ("<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n"
                "<|im_start|>user\nPlease provide a self-contained Python script that solves the following problem in a "
                "markdown code block:\n```\nWrite f.\n```\n<|im_end|>\n<|im_start|>assistant\nBelow is a Python script "
                "with a self-contained function that solves the problem and passes corresponding tests:\n```python\n")
    assert bcb.render_prompt("\nWrite f.\n\n") == expected


@pytest.mark.skipif(not (QWEN / "model.py").exists(), reason="run scripts/fetch_third_party.py")
def test_protocol_strings_are_in_qwen_source():
    src = (QWEN / "model.py").read_text()
    assert bcb.INSTRUCTION in src and bcb.RESPONSE in src and bcb.MAGIC in src
    assert "max_new_tokens: int = 1280" in src
    for stop in bcb.STOPS[:-1]:
        assert json.dumps(stop) in src.replace("'", '"')
    assert '"\\n```\\n"' in src


def test_registry_and_generation_group():
    b = benchmarks.get("bcb_hard")
    assert b is benchmarks.get("bcb_full") and b.gen_group("bcb_hard") == "bigcodebench"
    assert b.scorings == ("sanitized",) and b.max_new_tokens == 1280
    with pytest.raises(ValueError):
        benchmarks.get("apps")
    assert "BigCodeBench/0" in benchmarks.benchmark_ids() and "HumanEval/0" in benchmarks.benchmark_ids()


def test_selection_limit_and_ids():
    b = benchmarks.get("bcb_full")
    assert [r["task_id"] for r in b.selection("bcb_hard", limit=2)["primary"]] == ["BigCodeBench/13", "BigCodeBench/15"]
    assert [r["task_id"] for r in b.selection("bcb_full", task_ids=["BigCodeBench/5"])["primary"]] == ["BigCodeBench/5"]


def test_code_keeps_whole_completion():
    assert benchmarks.get("bcb_full").code("import os\n\tx = 1\n```\nrest") == "import os\n    x = 1\n```\nrest"


def test_task_libraries_include_starter_imports():
    rec = next(r for r in bcb.load("bcb_full") if r["task_id"] == "BigCodeBench/178")
    assert "urllib" not in rec["libs"] and "urllib" in bcb.task_libraries(rec)


def test_guard_profile_on_bcb_code():
    b = benchmarks.get("bcb_full")
    rec = next(r for r in bcb.load("bcb_full") if r["task_id"] == "BigCodeBench/1104")      # declares os, subprocess
    ok = "import os\nimport subprocess\ndef task_func(p):\n    os.system('true')\n    open(p, 'w').write('x')\n"
    bad = "import socket\ndef task_func(p):\n    exec('1')\n"
    d = b.guard([rec], {rec["task_id"]: ok}, benchmarks.benchmark_ids())
    assert d[rec["task_id"]]["allow"]
    d = b.guard([rec], {rec["task_id"]: bad}, benchmarks.benchmark_ids())
    assert not d[rec["task_id"]]["allow"] and len(d[rec["task_id"]]["reasons"]) == 2


def test_environment_packages_cover_undeclared_imports():
    b = benchmarks.get("bcb_full")
    pk = bcb.environment_packages()
    assert {"pandas", "matplotlib", "scipy", "mpl_toolkits"} <= set(pk) and not {"os", "requests", "socket"} & set(pk)
    rec = next(r for r in bcb.load("bcb_full") if r["task_id"] == "BigCodeBench/35")        # matplotlib, seaborn
    assert "pandas" not in rec["libs"]
    ok = "import pandas as pd\nimport matplotlib.pyplot as plt\ndef task_func(df):\n    return df\n"
    bad = "import fancyplot\nimport os\ndef task_func(df):\n    return df\n"
    assert b.guard([rec], {rec["task_id"]: ok}, benchmarks.benchmark_ids())[rec["task_id"]]["allow"]
    assert len(b.guard([rec], {rec["task_id"]: bad}, benchmarks.benchmark_ids())[rec["task_id"]]["reasons"]) == 2


def test_gate_no_canonical_solution_is_blocked():
    b, recs = benchmarks.get("bcb_full"), list(bcb.load("bcb_full"))
    d = b.guard(recs, {r["task_id"]: r["code_prompt"] + r["canonical_solution"] for r in recs},
                benchmarks.benchmark_ids())
    assert {t: x["reasons"] for t, x in d.items() if not x["allow"]} == {}


def test_exception_name_and_parse(tmp_path):
    assert sb.exception_name({"test_a": "Traceback ...\nKeyError: 'x'\n"}) == "KeyError"
    assert sb.exception_name({"test_a": "Traceback ...\nAssertionError: 1 != 2\n"}) == "AssertionError"
    assert sb.exception_name({"ALL": "pandas.errors.ParserError: bad"}) == "ParserError"
    assert sb.exception_name({}) == ""
    assert sb.exception_name({"ALL": "name 'np' is not defined"}) == "ModuleError"   # type not kept by the scorer
    assert sb.exception_name({"ALL": ""}) == "ModuleError"
    p = tmp_path / "r.json"
    p.write_text(json.dumps({"eval": {"BigCodeBench/0": [{"status": "fail", "solution": "s",
                                                          "details": {"t": "ValueError: v"}}],
                                      "BigCodeBench/1": [{"status": "pass", "solution": "s2", "details": {}}]}}))
    status, code = sb.parse_results(p)
    assert status["BigCodeBench/0"] == {"base": "fail", "plus": "fail", "detail": "ValueError"}
    assert status["BigCodeBench/1"]["detail"] == "" and code["BigCodeBench/1"] == "s2"


def test_write_inputs_and_docker_cmd(tmp_path):
    recs = list(bcb.load("bcb_hard"))[:2]
    with pytest.raises(ValueError):
        sb.write_inputs(tmp_path, "bcb_hard", recs, {"x": "y"})
    sb.write_inputs(tmp_path, "bcb_hard", recs, {recs[0]["task_id"]: "code", recs[1]["task_id"]: None})
    assert set(json.loads((tmp_path / "tasks.json").read_text())) == {r["task_id"] for r in recs}
    rows = [json.loads(l) for l in (tmp_path / "samples.jsonl").read_text().splitlines()]
    assert rows[1]["solution"] == sb.BLOCKED_STUB
    s = " ".join(sb.docker_cmd(tmp_path, "bcb_hard"))
    for flag in ("--network none", "--read-only", "--cap-drop ALL", "no-new-privileges", "/qb:ro",
                 "bigcodebench_hard.json:ro", "--subset hard", "--no-gt", "--calibrate", sb.IMAGE,
                 "nltk_data:/usr/share/nltk_data:ro", "bcb_evaluate.py:/opt/qb/bcb_evaluate.py:ro",
                 "python3 /opt/qb/bcb_evaluate.py"):
        assert flag in s


def test_suites_and_plan_items_carry_their_protocol(tmp_path):
    core = bench.load_configs(bench.ROOT / "configs" / "eval" / "quick.yaml")[0]
    cfg = core.model_copy(update={"suite": "standard"})
    assert core.suite == "core"
    assert bench.datasets_for(cfg, None) == ["humaneval", "mbpp"]
    assert bench.datasets_for(core, ["bcb_hard", "humaneval"]) == ["bcb_hard", "humaneval"]
    items = bench.plan(core, ["bcb_full", "bcb_hard"], 3, None)
    assert len(items) == 3 + 3 - len({"BigCodeBench/0", "BigCodeBench/1", "BigCodeBench/2"} &
                                     {r["task_id"] for r in bcb.load("bcb_hard")})
    assert all(i["dataset"] == "bigcodebench" and i["max_new_tokens"] == 1280 and "\n```\n" in i["stops"]
               for i in items)
    he = bench.plan(cfg, ["humaneval"], 1, None)[0]
    assert he["max_new_tokens"] == 2048 and "\n#" in he["stops"]
    assert tasks.encode(items[0]["text"])[0] == 151644


@pytest.mark.docker
@pytest.mark.skipif(not (QWEN / "evaluate.py").exists(), reason="run scripts/fetch_third_party.py")
def test_score_canonical_wrong_and_blocked(tmp_path):
    recs = [r for r in bcb.load("bcb_hard") if r["task_id"] in ("BigCodeBench/13", "BigCodeBench/15",
                                                                    "BigCodeBench/17")]
    sols = {r["task_id"]: r["code_prompt"] + r["canonical_solution"] for r in recs}
    sols["BigCodeBench/15"] = recs[1]["code_prompt"] + "    raise KeyError('x')\n"     # runtime error
    sols["BigCodeBench/17"] = None                                                     # blocked by the guard
    res = sb.score(tmp_path, "bcb_hard", recs, sols, parallel=2)
    st = res["sanitized"]
    assert st["BigCodeBench/13"]["base"] == "pass" or st["BigCodeBench/13"]["detail"]   # 13 needs FTP (offline)
    assert st["BigCodeBench/15"]["base"] == "fail" and st["BigCodeBench/15"]["detail"] == "KeyError"
    assert st["BigCodeBench/17"]["base"] == "fail"
    assert set(res["sanitized_code"]) == {r["task_id"] for r in recs}
