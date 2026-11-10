import json
import os

import pytest

from harness import bench, dto, gpu, prompts, speed, taxonomy, tasks
from harness.runners import base

FAKE = "tests.fake_worker"


def proto():
    return bench.protocol("qwen_eval")


def cfg(tmp_path, **kw):
    return dto.RunConfig(artifact="fake-model", model_path=str(tmp_path / "m.gguf"), backend="llamacpp", size="3b",
                         fmt="gguf", level="Q4_K_M", protocol=proto(), **kw)


def test_load_configs_from_manifest_and_explicit_path(tmp_path):
    (tmp_path / "m.gguf").write_bytes(b"x" * 1000)
    man = {"qwc3b-gguf-Q4_K_M-nocal": {"path": "models/gguf/3b/x.gguf", "format": "gguf", "size": "3b",
                                       "level": "Q4_K_M", "measured_bpw": 5.0, "n_params": 3}}
    spec = tmp_path / "c.yaml"
    spec.write_text(f"""protocol: qwen_eval
size: 3b
models:
  - artifact: qwc3b-gguf-Q4_K_M-nocal
  - artifact: official-x
    path: {tmp_path / 'm.gguf'}
    fmt: gguf
    level: Q3_K_M-official
    n_params: 1000
    options: {{ngl: 10}}
""")
    a, b = bench.load_configs(spec, man)
    assert (a.backend, a.level, a.measured_bpw, a.size) == ("llamacpp", "Q4_K_M", 5.0, "3b")
    assert (b.measured_bpw, b.options, b.level) == (8.0, {"ngl": 10}, "Q3_K_M-official")
    spec.write_text("models:\n  - artifact: nope\n")
    with pytest.raises(KeyError):
        bench.load_configs(spec, man)


def test_real_configs_resolve():
    for name in ("qwc3b", "qwc7b", "qwc14b"):
        cfgs = bench.load_configs(bench.ROOT / "configs" / "eval" / f"{name}.yaml")
        assert cfgs and all(c.measured_bpw for c in cfgs)
    assert bench.manifest()["qwc7b-exl2-4.0bpw-code_v1"]["sdpa_mask_fix"] is True   # last record wins


def test_plan_reuses_identical_prompts(tmp_path):
    c = cfg(tmp_path)
    he = bench.plan(c, ["humaneval"], None, None)
    assert len(he) == 164                    # v0.1.9 and v0.1.10 prompts are identical
    mb = bench.plan(c, ["mbpp"], None, None)
    assert len(mb) == 399 + 18               # v0.2.0 rewrote 18 prompts
    sel = bench.selection("mbpp", limit=5)
    assert len(sel["primary"]) == 5 and {t["task_id"] for t in sel["secondary"]} <= {t["task_id"] for t in sel["primary"]}


@pytest.mark.parametrize("line,finish", [
    ({"token_ids": [1, 2], "stop_hint": "stop"}, "stop"),
    ({"token_ids": [1, 151645], "stop_hint": "eos"}, "eos"),
    ({"token_ids": [1] * 5, "stop_hint": "length", "n_tokens": 2048}, "length"),
    ({"token_ids": [1], "stop_hint": None}, "eos"),
])
def test_to_generation_finish_reason(line, finish):
    item = {"task_id": "HumanEval/0", "dataset": "humaneval", "prompt_sha256": "x"}
    g = bench.to_generation({"n_prompt_tokens": 3, "wall_ms": 1.0, **line}, item, proto())
    assert g.finish_reason == finish


def test_to_generation_cuts_at_stop_strings():
    ids = tasks.encode("def f():\n    return 1\n```\nmore")
    g = bench.to_generation({"token_ids": ids, "n_prompt_tokens": 1, "wall_ms": 1.0},
                            {"task_id": "HumanEval/0", "dataset": "humaneval", "prompt_sha256": "x"}, proto())
    assert g.completion == "def f():\n    return 1" and g.finish_reason == "stop"


def test_generate_with_fake_worker_and_resume(tmp_path, monkeypatch):
    monkeypatch.setitem(bench.WORKER_MODULE, "llamacpp", FAKE)
    c = cfg(tmp_path)
    items = bench.plan(c, ["humaneval"], 3, None)
    info = bench.generate(c, items, root=tmp_path)
    assert info["returncode"] == 0 and info["n_done"] == 3 and info["loaded"]["fake"] is True
    gens = bench.load_generations(c, "humaneval", tmp_path)
    assert len(gens) == 3
    g1 = next(g for g in gens.values() if g.task_id == "HumanEval/1")
    assert g1.finish_reason == "length" and taxonomy.is_repetition(g1.completion)
    assert bench.generate(c, items, root=tmp_path) is None          # resume: nothing left to do


def test_score_assembles_metrics_without_docker(tmp_path, monkeypatch):
    monkeypatch.setitem(bench.WORKER_MODULE, "llamacpp", FAKE)
    c = cfg(tmp_path)
    bench.generate(c, bench.plan(c, ["humaneval"], 3, None), root=tmp_path)

    def fake_score(run_dir, ds, recs, solutions):
        run_dir.mkdir(parents=True, exist_ok=True)
        st = {t: {"base": "pass" if t == "HumanEval/0" else "fail", "plus": "fail", "base_fail_tests": [],
                  "plus_fail_tests": []} for t in solutions}
        return {"raw": st, "sanitized": st, "sanitized_code": {t: s or "" for t, s in solutions.items()}}

    ep = bench.benchmarks.get("humaneval")
    monkeypatch.setattr(ep, "score", fake_score)
    monkeypatch.setattr(ep, "probe", lambda *a, **k: {})
    ms = bench.score(c, ["humaneval"], 3, root=tmp_path)
    assert len(ms) == 4                                  # 2 data versions x 2 scorings
    m = ms[0]
    assert (m.n_tasks, m.pass1_base, m.pass1_plus, m.n_blocked) == (3, 33.33, 0.0, 1)
    assert m.errors == {"blocked": 1, "plus_only": 1, "repetition": 1}
    assert m.decode_tps_mean == 100.0
    saved = json.loads(bench.metrics_file(c, tmp_path).read_text())
    assert saved[0]["config"]["artifact"] == "fake-model"
    assert "fake-model" in bench.summary_line(m)


def test_score_needs_generations(tmp_path):
    with pytest.raises(KeyError):
        bench.score(cfg(tmp_path), ["humaneval"], 1, root=tmp_path)


@pytest.mark.parametrize("kw,expected", [
    (dict(base_status="pass", plus_status="pass"), "passed"),
    (dict(guard_allow=False), "blocked"),
    (dict(code="   "), "empty"),
    (dict(code="def other():\n    pass"), "empty"),
    (dict(code="def f(:\n"), "syntax"),
    (dict(finish_reason="length", completion="x = 1\n" * 50), "repetition"),
    (dict(finish_reason="length", completion="def f():\n    return 1"), "truncation"),
    (dict(base_status="timeout"), "timeout"),
    (dict(base_status="pass", plus_status="timeout"), "timeout"),
    (dict(base_status="pass"), "plus_only"),
    (dict(probe="ZeroDivisionError"), "runtime"),
    (dict(probe="ok"), "wrong_output"),
    (dict(), "wrong_output"),
])
def test_taxonomy(kw, expected):
    args = dict(code="def f():\n    return 1", completion="def f():\n    return 1", entry_point="f",
                finish_reason="stop", guard_allow=True, base_status="fail", plus_status="fail", probe=None)
    args.update(kw)
    assert taxonomy.classify(**args) == expected


def test_repetition_heuristic():
    assert taxonomy.is_repetition(" program\n" * 30)
    assert taxonomy.is_repetition("x" * 2000)                       # compressible tail
    assert not taxonomy.is_repetition("def f(a):\n    return a + 1\n")
    assert taxonomy.defines("def f(:", "f") is True                  # falls back to text search
    assert taxonomy.parses("x = (") is False


def test_speed_summary_and_job(tmp_path):
    c = cfg(tmp_path)
    j = speed.job(c, reps=2)
    assert len(j["tasks"]) == 6 and j["options"]["ignore_eos"] and j["stops"] == []
    assert len(j["tasks"][0]["prompt_ids"]) == speed.PROMPT_TOKENS
    lines = []
    for r in range(3):
        lines.append({"task_id": f"r{r}-n1", "wall_ms": 50.0, "n_tokens": 1})
        lines.append({"task_id": f"r{r}-n128", "wall_ms": 50.0 + 1270.0, "n_tokens": 128, "ttft_ms": 49.0})
    s = speed.summarize(lines, reps=2)
    assert s["ttft_ms"] == [50.0, 50.0] and s["decode_tps"] == [100.0, 100.0]
    lines[-1]["n_tokens"] = 100
    with pytest.raises(RuntimeError):
        speed.summarize(lines, reps=2)


def test_gpu_snapshot_and_poller():
    snap = gpu.snapshot()
    assert snap["mem_total_mib"] > 0 and "power_limit_w" in snap
    assert "platform_profile" in snap and snap["power_cap_s"] is None or snap["power_cap_s"] >= 0
    assert "powermode" in snap["cpu"] and gpu._expand("0-3,8") == [0, 1, 2, 3, 8]
    cool = gpu.wait_cool(200.0, 0.0)                               # already below 200 C: no wait
    assert cool["waited_s"] < 1 and cool["end_c"] == cool["start_c"]
    with gpu.Poller(interval=0.05) as p:
        p.mark("loaded")
        import time
        time.sleep(0.2)
    s = p.summary()
    assert s["n_samples"] >= 2 and s["vram_peak_mib"] >= s["vram_loaded_mib"] - 1


def test_worker_protocol_keeps_stdout_clean(tmp_path, capfd):
    class Echo(base.Runner):
        name = "echo"

        def load(self, model_path, options):
            print("noise from a library")         # must not reach the protocol channel
            return {}

        def generate(self, prompt_ids, max_new_tokens, stops, eos_ids):
            return {"token_ids": prompt_ids[:max_new_tokens], "stops": stops}

        def unload(self):
            pass

    job = tmp_path / "job.json"
    job.write_text(json.dumps({"model_path": "x", "options": {"ignore_eos": True}, "max_new_tokens": 2,
                               "stops": ["\n#"], "eos_ids": [1], "tasks": [{"task_id": "t", "prompt_ids": [5, 6, 7],
                                                                            "max_new_tokens": 1}]}))
    import sys
    saved = sys.stdout
    try:
        base.serve(Echo(), str(job))
    finally:
        sys.stdout = saved
    out = capfd.readouterr()
    assert "noise from a library" in out.err
    events = [json.loads(l)["event"] for l in out.out.splitlines()]
    gen = [json.loads(l) for l in out.out.splitlines() if json.loads(l)["event"] == "generation"][0]
    assert events == ["loaded", "generation", "done"]
    assert gen["token_ids"] == [5] and gen["stops"] == []           # per-task max_new and ignore_eos applied


def test_prompt_protocols_are_registered():
    assert "qwen_eval" in prompts.PROTOCOLS


def test_gpu_lock_is_exclusive_and_reports_its_holder():
    assert gpu.lock_holder() is None
    with gpu.gpu_lock("bench x"):
        h = gpu.lock_holder()
        assert h["purpose"] == "bench x" and h["pid"] > 0
        with pytest.raises(gpu.GpuBusy) as e:
            with gpu.gpu_lock("demo"):
                pass
        assert e.value.holder["purpose"] == "bench x"
    assert gpu.lock_holder() is None
    with gpu.gpu_lock("again"):                                    # released on exit, reusable
        pass


def test_generate_refuses_while_the_gpu_is_locked(tmp_path, monkeypatch):
    monkeypatch.setitem(bench.WORKER_MODULE, "llamacpp", FAKE)
    c = cfg(tmp_path)
    with gpu.gpu_lock("demo qwc3b"):
        with pytest.raises(gpu.GpuBusy):
            bench.generate(c, bench.plan(c, ["humaneval"], 1, None), root=tmp_path)


def test_worker_interactive_mode_answers_line_by_line(tmp_path):
    import subprocess
    import sys
    job = tmp_path / "job.json"
    job.write_text(json.dumps({"model_path": "x", "options": {}, "max_new_tokens": 64, "stops": ["\n```"],
                               "eos_ids": list(tasks.EOS_IDS)}))
    p = subprocess.Popen([sys.executable, "-m", FAKE, str(job)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         text=True, cwd=bench.ROOT)
    assert json.loads(p.stdout.readline())["event"] == "loaded"
    p.stdin.write(json.dumps({"task_id": "a", "prompt_ids": tasks.encode("def has_close_elements(")}) + "\n")
    p.stdin.flush()
    g = json.loads(p.stdout.readline())
    assert g["event"] == "generation" and g["task_id"] == "a" and "return False" in tasks.decode(g["token_ids"])
    p.stdin.write(json.dumps({"task_id": "b", "prompt_ids": tasks.encode("FAIL_PLEASE")}) + "\n")
    p.stdin.flush()
    e = json.loads(p.stdout.readline())
    assert e["event"] == "error" and e["task_id"] == "b" and "fake backend failure" in e["message"]
    p.stdin.close()
    assert json.loads(p.stdout.readline())["event"] == "done" and p.wait(timeout=30) == 0


def test_is_scored_detects_finished_and_stale_configs(tmp_path, monkeypatch):
    monkeypatch.setitem(bench.WORKER_MODULE, "llamacpp", FAKE)
    full = bench.selection
    monkeypatch.setattr(bench, "selection", lambda ds, limit=None, task_ids=None: full(ds, limit or 3, task_ids))
    c = cfg(tmp_path)
    bench.generate(c, bench.plan(c, ["humaneval"], 3, None), root=tmp_path)
    assert not bench.is_scored(c, ["humaneval"], tmp_path)                 # no metrics yet

    def fake_score(run_dir, ds, recs, solutions):
        run_dir.mkdir(parents=True, exist_ok=True)
        st = {t: {"base": "fail", "plus": "fail"} for t in solutions}
        return {"raw": st, "sanitized": st, "sanitized_code": {t: s or "" for t, s in solutions.items()}}

    ep = bench.benchmarks.get("humaneval")
    monkeypatch.setattr(ep, "score", fake_score)
    monkeypatch.setattr(ep, "probe", lambda *a, **k: {})
    bench.score(c, ["humaneval"], root=tmp_path)
    assert bench.is_scored(c, ["humaneval"], tmp_path)
    assert not bench.is_scored(c, ["humaneval", "mbpp"], tmp_path)        # a set without generations
    raw = bench.raw_file(c, "humaneval", tmp_path)
    later = raw.stat().st_mtime + 10
    os.utime(raw, (later, later))                                          # new generations after the scoring
    assert not bench.is_scored(c, ["humaneval"], tmp_path)


def test_run_goes_on_after_a_failing_config(tmp_path, monkeypatch, capsys):
    spec = tmp_path / "c.yaml"
    (tmp_path / "m.gguf").write_bytes(b"x")
    spec.write_text("".join(f"  - artifact: {a}\n    path: {tmp_path / 'm.gguf'}\n    fmt: gguf\n    level: Q4_K_M\n"
                            f"    size: 3b\n    n_params: 1\n" for a in ("broken", "fine")).join(["models:\n", ""]))
    seen = []

    def fake_generate(c, items, root):
        seen.append(c.artifact)
        if c.artifact == "broken":
            raise RuntimeError("worker failed")

    monkeypatch.setattr(bench, "generate", fake_generate)
    assert bench.main(["run", str(spec), "--datasets", "humaneval", "--limit", "1", "--no-score",
                       "--results", str(tmp_path / "r")]) == 1
    assert seen == ["broken", "fine"]
    out = capsys.readouterr().out
    assert "broken" in out and "FAILED" in out and "failed configs (1): broken" in out
