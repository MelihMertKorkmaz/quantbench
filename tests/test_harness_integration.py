"""Tests that need Docker or the GPU (markers: docker, gpu). The 0.5B model keeps them short."""
import json

import pytest

from harness import bench, dto, gpu, report, speed, tasks
from harness.sandbox import probe as sandbox_probe
from harness.workers.llamacpp import LlamaCppRunner

SMALL = bench.ROOT / "models" / "gguf" / "0.5b" / "qwc0.5b-gguf-Q8_0-nocal.gguf"
FAKE = "tests.fake_worker"


def small_cfg():
    return dto.RunConfig(artifact="qwc0.5b-gguf-Q8_0-nocal", model_path=str(SMALL), backend="llamacpp",
                         size="0.5b", fmt="gguf", level="Q8_0", measured_bpw=8.6,
                         protocol=bench.protocol("qwen_eval"))


@pytest.mark.docker
def test_probe_separates_runtime_errors(tmp_path):
    recs = tasks.select("humaneval", limit=2)
    out = sandbox_probe.probe(tmp_path, "humaneval", recs, {
        "HumanEval/0": "def has_close_elements(numbers, threshold):\n    return 1 / 0\n",
        "HumanEval/1": "def separate_paren_groups(s):\n    return ['wrong']\n"})
    assert out == {"HumanEval/0": "ZeroDivisionError", "HumanEval/1": "ok"}
    assert sandbox_probe.probe(tmp_path, "humaneval", recs, {}) == {}


@pytest.mark.gpu
def test_llamacpp_runner_in_process(tmp_path):
    r = LlamaCppRunner()
    with gpu.gpu_lock("test llamacpp runner"):
        _runner_checks(r, tmp_path)
    with pytest.raises(RuntimeError):
        LlamaCppRunner().load(str(tmp_path / "missing.gguf"), {"load_timeout_s": 30})


def _runner_checks(r, tmp_path):
    info = r.load(str(SMALL), {"ctx": 2048, "server_log": str(tmp_path / "srv.log")})
    try:
        assert info["n_ctx"] == 2048
        ids = tasks.encode(bench.prompts.get("qwen_eval").render(tasks.select("humaneval", limit=1)[0]["prompt"]))
        out = r.generate(ids, 64, list(bench.prompts.QWEN_STOPS), list(tasks.EOS_IDS))
        assert out["token_ids"] and out["ttft_ms"] > 0 and out["decode_tps"] > 0
        r.ignore_eos = True
        out = r.generate(ids, 16, [], [])
        assert out["n_tokens"] == 16 and out["stop_hint"] == "length"
    finally:
        r.unload()


@pytest.mark.gpu
def test_speed_run_small_model(tmp_path):
    res = speed.run(small_cfg(), reps=1, root=tmp_path, cooldown=(200.0, 0.0))
    assert len(res.ttft_ms) == 1 and res.decode_tps[0] > 0 and res.vram_peak_mib > 0
    assert (tmp_path / "speed" / "pass1" / "qwc0.5b-gguf-Q8_0-nocal.json").exists()
    assert res.gpu["cooldown"]["waited_s"] < 5 and "slowdown_share" in res.gpu["poll"]
    assert "TTFT" in speed.line(res)


def test_speed_cli_refuses_balanced_profile(monkeypatch):
    monkeypatch.setattr(speed.gpu, "power_profile", lambda: "balanced")
    with pytest.raises(SystemExit):
        speed.main(["configs/eval/smoke.yaml"])
    # performance profile but a GPU limit other than the required 80 W (e.g. Dynamic Boost): refuse too
    monkeypatch.setattr(speed.gpu, "power_profile", lambda: "performance")
    monkeypatch.setattr(speed.gpu, "snapshot", lambda: {"power_limit_w": 175.0})
    with pytest.raises(SystemExit, match="expected 80 W"):
        speed.main(["configs/eval/smoke.yaml"])


def _fake_speed(root, artifact, level, bpw, tps, ttft, pass_id, model_path="m", size="3b", fmt="gguf"):
    cfg = dto.RunConfig(artifact=artifact, model_path=str(model_path), backend="llamacpp", size=size, fmt=fmt,
                        level=level, measured_bpw=bpw, protocol=bench.protocol("qwen_eval"))
    r = dto.SpeedResult(config=cfg, prompt_tokens=512, gen_tokens=128, reps=2, ttft_ms=(ttft, ttft),
                        decode_tps=(tps, tps), vram_baseline_mib=300, vram_loaded_mib=2000, vram_peak_mib=2100,
                        gpu={"pass": pass_id, "power_capped_s": 0.5,
                             "before": {"power_limit_w": 175.0, "platform_profile": "max-power"},
                             "poll": {"slowdown_share": {"sw_power_cap": 0.1, "sw_thermal": 0.0},
                                      "vram_gen_peak_mib": 2048}},
                        started="t")
    d = root / "speed" / f"pass{pass_id}"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{artifact}.json").write_text(r.model_dump_json())
    (d / f"{artifact}-job-x.json").write_text("{}")             # job files share the folder


def _safetensors(folder, tensors):
    """A minimal .safetensors file: {name: n_bytes}, zero-filled."""
    folder.mkdir()
    header, off = {}, 0
    for name, n in tensors.items():
        header[name] = {"dtype": "U8", "shape": [n], "data_offsets": [off, off + n]}
        off += n
    h = json.dumps(header).encode()
    (folder / "model.safetensors").write_bytes(len(h).to_bytes(8, "little") + h + b"\0" * off)
    (folder / "tokenizer.json").write_text("{}")                # not weights: not counted


def test_speed_rows_average_passes_and_flag_drift(tmp_path):
    weights = tmp_path / "w"                                    # untied head: the embedding table is not read per token
    _safetensors(weights, {"model.embed_tokens.weight": 1_000_000, "lm_head.weight": 1_000_000,
                           "model.layers.0.w": 3_000_000})
    tied = tmp_path / "t"
    _safetensors(tied, {"model.embed_tokens.weight": 1_000_000, "model.layers.0.w": 3_000_000})
    _fake_speed(tmp_path, "q4", "Q4_K_M", 4.9, 100.0, 50.0, 1, weights)
    _fake_speed(tmp_path, "q4", "Q4_K_M", 4.9, 104.0, 50.0, 2, weights)
    _fake_speed(tmp_path, "q2", "Q2_K", 3.2, 120.0, 40.0, 1)
    _fake_speed(tmp_path, "q2", "Q2_K", 3.2, 140.0, 40.0, 2)
    _fake_speed(tmp_path, "tied", "Q4_K_M", 4.9, 100.0, 50.0, 1, tied)
    _fake_speed(tmp_path, "bf16", "BF16", 16.0, 40.0, 90.0, 1)
    assert [r.gpu["pass"] for r in speed.load_results(tmp_path)["q4"]] == [1, 2]
    rows = {r["artifact"]: r for r in report.speed_rows(tmp_path)}
    assert rows["q4"]["decode_tps"] == 102.0 and rows["q4"]["n_passes"] == 2 and not rows["q4"]["passes_disagree"]
    size = report.model_bytes(str(weights))
    assert size > 5_000_000 and rows["q4"]["read_per_token_gb"] == round((size - 1_000_000) / 1e9, 3)
    assert rows["q4"]["roofline_tps"] == round(432e9 / (size - 1_000_000), 1)
    assert report.embedding_bytes(str(tied)) == 0 and rows["tied"]["read_per_token_gb"] == rows["tied"]["model_gb"]
    assert rows["q2"]["passes_disagree"] and rows["q2"]["roofline_tps"] is None      # 15% apart; no weights file
    assert rows["bf16"]["n_passes"] == 1 and not rows["bf16"]["passes_disagree"]
    assert rows["q4"]["power_limit_w"] == 175.0 and rows["q4"]["sw_power_cap_share"] == 0.1
    assert rows["q4"]["vram_peak_gib"] == round(2100 / 1024, 3) and rows["q4"]["vram_gen_gib"] == 2.0
    from harness import service
    svc = {r["artifact"]: r for r in service.speed_results(root=tmp_path)}
    assert svc["q4"]["decode_tps"] == 102.0 and svc["q4"]["n_passes"] == 2
    _fake_results(tmp_path, "q4", "Q4_K_M", 4.9, [True] * 4)
    assert report.main(["--results", str(tmp_path), "--figures", str(tmp_path / "fig")]) == 0
    assert (tmp_path / "speed_summary.csv").exists()
    assert (tmp_path / "fig" / "speed_vs_bpw.pdf").stat().st_size > 1000


def test_speed_cli_skips_finished_configs(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(speed.gpu, "power_profile", lambda: "performance")
    monkeypatch.setattr(speed.gpu, "snapshot", lambda: {"power_limit_w": 80.0})
    monkeypatch.setattr(speed, "run", lambda *a, **k: pytest.fail("finished config was rerun"))
    for c in bench.load_configs(bench.ROOT / "configs" / "eval" / "smoke.yaml"):
        d = tmp_path / "speed" / "pass2"
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{c.artifact}.json").write_text("{}")
    assert speed.main(["configs/eval/smoke.yaml", "--pass", "2", "--reverse", "--results", str(tmp_path)]) == 0
    assert "pass 2 done, skipped" in capsys.readouterr().out


def test_bench_cli_list_and_run_with_fake_worker(tmp_path, monkeypatch, capsys):
    spec = tmp_path / "c.yaml"
    (tmp_path / "m.gguf").write_bytes(b"x")
    spec.write_text(f"models:\n  - artifact: fake\n    path: {tmp_path / 'm.gguf'}\n    fmt: gguf\n"
                    f"    level: Q4_K_M\n    size: 3b\n    n_params: 1\n")
    assert bench.main(["list", str(spec)]) == 0
    assert "fake" in capsys.readouterr().out
    monkeypatch.setitem(bench.WORKER_MODULE, "llamacpp", FAKE)
    assert bench.main(["run", str(spec), "--datasets", "humaneval", "--limit", "2", "--no-score",
                       "--results", str(tmp_path / "r")]) == 0
    assert len((tmp_path / "r" / "raw" / "fake" / "humaneval.jsonl").read_text().splitlines()) == 2
    with pytest.raises(SystemExit):
        bench.main(["run", str(spec), "--only", "other"])


def _fake_results(root, artifact, level, bpw, passes, size="3b"):
    cfg = dto.RunConfig(artifact=artifact, model_path="m", backend="llamacpp", size=size, fmt="gguf", level=level,
                        measured_bpw=bpw, protocol=bench.protocol("qwen_eval"))
    d = root / "eval" / artifact / "humaneval-primary"
    d.mkdir(parents=True)
    rows = [dto.TaskResult(task_id=f"HumanEval/{i}", dataset="humaneval", data_version="primary",
                           scoring="sanitized", base_passed=p, plus_passed=p,
                           error_type="passed" if p else "wrong_output") for i, p in enumerate(passes)]
    (d / "task_results-sanitized.jsonl").write_text("".join(r.model_dump_json() + "\n" for r in rows))
    m = dto.ConfigMetrics(config=cfg, dataset="humaneval", data_version="primary", scoring="sanitized",
                          n_tasks=len(passes), pass1_base=100 * sum(passes) / len(passes),
                          pass1_plus=100 * sum(passes) / len(passes), errors={}, n_blocked=0, decode_tps_mean=50.0,
                          started="t", finished="t")
    (root / "metrics").mkdir(exist_ok=True)
    (root / "metrics" / f"{artifact}.json").write_text(json.dumps([m.model_dump(mode="json")]))


def test_report_tables_and_figures(tmp_path):
    _fake_results(tmp_path, "ref", "BF16", 16.0, [True] * 30 + [False] * 2)
    _fake_results(tmp_path, "q2", "Q2_K", 3.2, [True] * 20 + [False] * 12)
    _fake_results(tmp_path, "7b-q8", "Q8_0", 8.5, [True] * 31 + [False], size="7b")
    _fake_results(tmp_path, "14b-q4-nocal", "Q4_K_M", 4.9, [True] * 32, size="14b")
    _fake_results(tmp_path, "14b-q3", "Q3_K_M", 4.0, [True] * 28 + [False] * 4, size="14b")
    assert report.main(["--results", str(tmp_path), "--figures", str(tmp_path / "fig")]) == 0
    import csv
    comp = list(csv.DictReader(open(tmp_path / "comparisons-primary-sanitized.csv")))
    ladder = {(r["size"], r["artifact"]): r["reference"] for r in comp if r["family"] == "ladder"}
    assert ladder == {("3b", "q2"): "ref", ("14b", "14b-q3"): "14b-q4-nocal"}     # 7B alone: nothing to compare
    rq4 = {r["artifact"]: r["reference"] for r in comp if r["family"] == "rq4"}
    assert rq4 == {"14b-q4-nocal": "7b-q8", "14b-q3": "7b-q8"}
    assert (tmp_path / "fig" / "pass1_vs_bpw-primary-sanitized.pdf").stat().st_size > 1000
    with pytest.raises(SystemExit):
        report.main(["--results", str(tmp_path / "empty")])


def test_report_rq4_stays_on_7b_q8_when_7b_bf16_exists(tmp_path):
    _fake_results(tmp_path, "7b-bf16", "BF16", 16.0, [True] * 32, size="7b")
    _fake_results(tmp_path, "7b-q8", "Q8_0", 8.5, [True] * 31 + [False], size="7b")
    _fake_results(tmp_path, "14b-q4-nocal", "Q4_K_M", 4.9, [True] * 32, size="14b")
    assert report.main(["--results", str(tmp_path), "--figures", str(tmp_path / "fig")]) == 0
    import csv
    comp = list(csv.DictReader(open(tmp_path / "comparisons-primary-sanitized.csv")))
    assert {(r["family"], r["artifact"]): r["reference"] for r in comp} == {
        ("ladder", "7b-q8"): "7b-bf16", ("rq4", "14b-q4-nocal"): "7b-q8"}
