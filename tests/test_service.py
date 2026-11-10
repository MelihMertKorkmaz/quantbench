import pytest

from harness import bench, dto, gpu, service

FAKE = "tests.fake_worker"


def fake_cfg(tmp_path, name="fake-a"):
    (tmp_path / f"{name}.gguf").write_bytes(b"x")
    return dto.RunConfig(artifact=name, model_path=str(tmp_path / f"{name}.gguf"), backend="llamacpp", size="3b",
                         fmt="gguf", level="Q4_K_M", measured_bpw=5.0, protocol=bench.protocol("qwen_eval"))


@pytest.fixture
def fake_models(tmp_path, monkeypatch):
    cfgs = (fake_cfg(tmp_path, "fake-a"), fake_cfg(tmp_path, "fake-b"))
    monkeypatch.setattr(service, "configs", lambda: cfgs)
    monkeypatch.setitem(bench.WORKER_MODULE, "llamacpp", FAKE)
    return cfgs


def fake_score(run_dir, ds, recs, solutions):
    run_dir.mkdir(parents=True, exist_ok=True)
    st = {t: {"base": "pass" if t == "HumanEval/0" else "fail", "plus": "pass" if t == "HumanEval/0" else "fail",
              "detail": ""} for t in solutions}
    return {"raw": st, "sanitized": st, "sanitized_code": {t: s or "" for t, s in solutions.items()}}


def test_catalog_covers_every_config_and_unknown_artifact():
    rows = service.catalog()
    assert len(rows) >= 49 and {"3b", "7b", "14b"} == {r["size"] for r in rows}
    assert {"artifact", "level", "backend", "measured_bpw", "available", "has_results"} <= set(rows[0])
    with pytest.raises(KeyError):
        service.config("nope")


@pytest.mark.parametrize("ds,tid", [("humaneval", "HumanEval/0"), ("mbpp", "Mbpp/2"), ("bcb_hard", "BigCodeBench/13")])
def test_task_item_is_the_benchmark_item(ds, tid, tmp_path):
    item = service.task_item(ds, tid)
    planned = next(i for i in bench.plan(fake_cfg(tmp_path), [ds], None, [tid]) if i["task_id"] == tid)
    assert {k: item[k] for k in planned} == planned


def test_tasks_and_details():
    assert service.task_list("humaneval")[0] == {"task_id": "HumanEval/0", "entry_point": "has_close_elements"}
    d = service.task_detail("bcb_full", "BigCodeBench/1")
    assert d["libs"] and d["entry_point"] == "task_func" and d["prompt"]
    with pytest.raises(KeyError):
        service.task_detail("humaneval", "HumanEval/9999")


def test_free_prompt_limits_code_and_static_check():
    item = service.free_item("Write a function that adds two numbers.")
    assert item["text"].endswith("<|im_start|>assistant\n") and item["dataset"] == "free"
    with pytest.raises(ValueError):
        service.free_item("   ")
    with pytest.raises(ValueError):
        service.free_item("x" * (service.PROMPT_MAX_CHARS + 1))
    answer = "Here:\n```python\nimport os\nos.system('ls')\n```\nand\n```python\ndef f():\n    return 1\n```"
    assert service.free_code(answer) == "import os\nos.system('ls')\n\ndef f():\n    return 1"
    assert service.free_code("def g(): pass") == "def g(): pass"
    assert service.free_code("import os\n```\nmore text") == "import os\n"
    assert service.free_code("Sure:\n```python\ndef f():\n    return [") == "def f():\n    return ["
    c = service.check_free(answer)
    assert c["would_block"] and not c["executed"] and any(f["name"] == "os" for f in c["findings"])
    assert not service.check_free("```python\ndef f():\n    return 1\n```")["would_block"]
    refusal = service.check_free("I'm sorry, but I can't assist with that.")
    assert refusal == {"code": "", "findings": [], "would_block": False, "executed": False}


def test_session_load_generate_errors_switch_unload(fake_models, tmp_path):
    s = service.ModelSession(root=tmp_path)
    with pytest.raises(service.ServiceError):
        s.generate(service.task_item("humaneval", "HumanEval/0"))          # nothing loaded
    st = s.load("fake-a")
    assert st["artifact"] == "fake-a" and st["alive"] and st["gpu_lock"]["purpose"] == "demo fake-a"
    out = s.generate(service.task_item("humaneval", "HumanEval/0"))
    g = out["generation"]
    assert "return False" in g["completion"] and g["finish_reason"] == "stop" and g["ttft_ms"] == 1.0
    w = out["gpu"]
    assert w["seconds"] > 0 and w["energy_j"] is not None and isinstance(w["trace"], list)
    assert {"power_w_max", "power_w_mean", "vram_peak_mib"} <= set(w) or w["n_samples"] == 0
    with pytest.raises(service.ServiceError, match="fake backend failure"):
        s.generate({**service.free_item("FAIL_PLEASE")})
    assert s.generate(service.free_item("hello"))["generation"]["dataset"] == "free"    # still loaded
    assert s.load("fake-a")["artifact"] == "fake-a"                                     # same model: no reload
    pid = s.proc.pid
    assert s.load("fake-b")["artifact"] == "fake-b" and s.proc.pid != pid               # switch unloads first
    with pytest.raises(gpu.GpuBusy):
        with gpu.gpu_lock("bench x"):                                                    # the demo holds the GPU
            pass
    st = s.unload()
    assert st["artifact"] is None and st["gpu_lock"] is None


def test_session_refuses_while_a_benchmark_holds_the_gpu(fake_models, tmp_path):
    s = service.ModelSession(root=tmp_path)
    with gpu.gpu_lock("bench qwc7b"):
        with pytest.raises(service.ServiceError, match="bench qwc7b"):
            s.load("fake-a")
    assert s.status()["artifact"] is None
    s.load("fake-a")
    s.unload()


def test_session_missing_files_and_dead_worker(fake_models, tmp_path):
    s = service.ModelSession(root=tmp_path)
    (tmp_path / "fake-b.gguf").unlink()
    with pytest.raises(service.ServiceError, match="model files missing"):
        s.load("fake-b")
    s.load("fake-a")
    s.proc.kill()
    s.proc.wait()
    with pytest.raises(service.ServiceError, match="worker stopped"):
        s.generate(service.task_item("humaneval", "HumanEval/0"))
    assert s.status()["artifact"] is None and gpu.lock_holder() is None


def test_evaluate_and_stored_results(fake_models, tmp_path, monkeypatch):
    ep = bench.benchmarks.get("humaneval")
    monkeypatch.setattr(ep, "score", fake_score)
    monkeypatch.setattr(ep, "probe", lambda *a, **k: {})
    r = service.evaluate("humaneval", "HumanEval/0", "def has_close_elements(n, t):\n    return False\n",
                         root=tmp_path)
    assert r["allow"] and r["base_passed"] and r["error_type"] == "passed" and r["executed_code"]
    r = service.evaluate("humaneval", "HumanEval/2", "import os\nos.system('id')\n", root=tmp_path)
    assert not r["allow"] and r["error_type"] == "blocked" and r["reasons"] and r["executed_code"] == ""

    c = fake_models[0]
    bench.generate(c, bench.plan(c, ["humaneval"], 3, None), root=tmp_path)
    bench.score(c, ["humaneval"], 3, root=tmp_path)
    got = service.stored("fake-a", "humaneval", "HumanEval/0", root=tmp_path)
    assert got["generation"]["task_id"] == "HumanEval/0" and got["result"]["error_type"] == "passed"
    assert "return False" in got["code"]
    none = service.stored("fake-a", "humaneval", "HumanEval/5", root=tmp_path)
    assert none["generation"] is None and none["result"] is None
    fails = service.failures("fake-a", "humaneval", root=tmp_path)
    assert {f["task_id"] for f in fails} == {"HumanEval/1", "HumanEval/2"}
    assert service.failures("fake-a", "humaneval", "blocked", root=tmp_path)[0]["task_id"] == "HumanEval/2"
    rows = service.summary(root=tmp_path)
    assert {r["dataset"] for r in rows} == {"humaneval"} and rows[0]["artifact"] == "fake-a"
    assert service.comparisons(root=tmp_path) == []                         # one config: nothing to compare
    assert service.speed_results(root=tmp_path) == []


def test_identical_evaluations_run_once_and_get_their_own_folders(tmp_path, monkeypatch):
    import threading
    import time as _time
    ep = bench.benchmarks.get("humaneval")
    runs = []

    def slow_score(run_dir, ds, recs, solutions):
        runs.append(run_dir)
        _time.sleep(0.5)
        return fake_score(run_dir, ds, recs, solutions)

    monkeypatch.setattr(ep, "score", slow_score)
    monkeypatch.setattr(ep, "probe", lambda *a, **k: {})
    code = "def has_close_elements(n, t):\n    return False\n"
    out = []
    threads = [threading.Thread(target=lambda: out.append(service.evaluate("humaneval", "HumanEval/0", code,
                                                                           root=tmp_path))) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(runs) == 1 and sorted(o["cached"] for o in out) == [False, True]       # a double click: one run
    other = service.evaluate("humaneval", "HumanEval/0", code + "# changed\n", root=tmp_path)
    assert not other["cached"] and len(runs) == 2 and runs[0] != runs[1]             # one folder per run
