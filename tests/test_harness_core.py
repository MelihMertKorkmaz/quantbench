import pytest
from pydantic import ValidationError

from harness import dto, postprocess, prompts, tasks

QWEN = prompts.get("qwen_eval")


def test_qwen_prompt_matches_reference_text():
    # Exact text of ChatML.codegen in Qwen's model.py (fetched by scripts/fetch_third_party.py), prompt stripped.
    expected = ("<|im_start|>system\n"
                "You are an intelligent programming assistant to produce Python algorithmic solutions<|im_end|>\n"
                "<|im_start|>user\nCan you complete the following Python function?\n"
                "```python\ndef f(x):\n    pass\n```\n<|im_end|>\n<|im_start|>assistant\n```python\n")
    assert QWEN.render("\n\ndef f(x):\n    pass\n\n") == expected


def test_qwen_prompt_text_is_in_the_reference_file():
    path = tasks.ROOT / "third_party/qwen_eval_ref/model.py"
    if not path.exists():
        pytest.skip("run scripts/fetch_third_party.py first")
    ref = path.read_text()
    assert prompts.QWEN_SYSTEM in ref and "Can you complete the following Python function?" in ref
    for stop in prompts.QWEN_STOPS:
        assert repr(stop)[1:-1].replace("'", '"') in ref.replace("'", '"')


def test_unknown_protocol():
    with pytest.raises(ValueError):
        prompts.get("nope")


def test_special_tokens_encode_to_single_ids_and_round_trip():
    text = QWEN.render(tasks.select("humaneval", limit=1)[0]["prompt"])
    ids = tasks.encode(text)
    assert ids[0] == 151644 and ids.count(151644) == 3 and ids.count(151645) == 2
    assert tasks.decode(ids) == text


@pytest.mark.parametrize("ds,version,n", [("humaneval", "primary", 164), ("humaneval", "secondary", 164),
                                          ("mbpp", "primary", 399), ("mbpp", "secondary", 378)])
def test_pinned_datasets(ds, version, n):
    assert len(tasks.load(ds, version)) == n


def test_select_limit_and_ids():
    assert [t["task_id"] for t in tasks.select("humaneval", limit=2)] == ["HumanEval/0", "HumanEval/1"]
    assert [t["task_id"] for t in tasks.select("mbpp", task_ids=["Mbpp/2"])] == ["Mbpp/2"]
    with pytest.raises(ValueError):
        tasks.select("mbpp", task_ids=["Mbpp/0"])
    with pytest.raises(ValueError):
        tasks.dataset_path("apps")


def test_hash_check_detects_a_changed_file(tmp_path, monkeypatch):
    bad = tmp_path / "HumanEvalPlus-v0.1.9.jsonl"
    bad.write_text('{"task_id": "x"}\n')
    (tmp_path / "SHA256SUMS").write_text((tasks.BENCH_DIR / "SHA256SUMS").read_text())
    monkeypatch.setattr(tasks, "BENCH_DIR", tmp_path)
    tasks.load.cache_clear()
    try:
        with pytest.raises(RuntimeError):
            tasks.load("humaneval", "primary")
    finally:
        tasks.load.cache_clear()


def test_truncate_at_earliest_stop_and_idempotent():
    text = "def f():\n    return 1\nprint(f())\n# done"
    cut, hit = postprocess.truncate_at_stops(text, prompts.QWEN_STOPS)
    assert cut == "def f():\n    return 1" and hit
    assert postprocess.truncate_at_stops(cut, prompts.QWEN_STOPS) == (cut, False)
    # an indented comment is not a stop ("\n#" needs column 0)
    assert postprocess.truncate_at_stops("x\n    # c", prompts.QWEN_STOPS) == ("x\n    # c", False)


@pytest.mark.parametrize("cut,ids,expected", [(True, [1, 2], "stop"), (False, [1, 151645], "eos"),
                                              (False, [1] * 8, "length"), (False, [1, 2], "eos"), (False, [], "eos")])
def test_finish_reason(cut, ids, expected):
    assert postprocess.finish_reason(cut, ids, (151645, 151643), 8) == expected


def test_strip_eos_and_qwen_code():
    assert postprocess.strip_eos([5, 151645, 151643], (151645, 151643)) == [5]
    assert postprocess.qwen_code("def f():\n\treturn 1\n```\ntext") == "def f():\n    return 1\n"
    assert postprocess.qwen_code("x = 1") == "x = 1"
    assert len(postprocess.prompt_sha256("a")) == 64


def _protocol():
    return dto.Protocol(stops=prompts.QWEN_STOPS, eos_ids=tasks.EOS_IDS)


def test_dto_defaults_frozen_and_strict():
    p = _protocol()
    assert (p.temperature, p.repetition_penalty, p.ctx, p.max_new_tokens, p.parallel_slots) == (0.0, 1.0, 4096, 2048, 1)
    cfg = dto.RunConfig(artifact="qwc3b-gguf-Q4_K_M-nocal", model_path="m.gguf", backend="llamacpp", size="3b",
                        fmt="gguf", level="Q4_K_M", protocol=p)
    with pytest.raises(ValidationError):
        cfg.backend = "exl2"
    with pytest.raises(ValidationError):
        dto.RunConfig(**cfg.model_dump(), extra_field=1)
    with pytest.raises(ValidationError):
        dto.RunConfig(**{**cfg.model_dump(), "backend": "tensorrt"})
    assert dto.RunConfig.model_validate_json(cfg.model_dump_json()) == cfg
