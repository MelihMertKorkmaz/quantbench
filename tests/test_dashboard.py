"""Dashboard smoke tests: every page runs against a mocked API (Streamlit AppTest), with no exception."""
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from dashboard import client

ROOT = Path(__file__).resolve().parents[1]

MODELS = [
    {"artifact": "qwc7b-gguf-Q8_0-nocal", "size": "7b", "format": "gguf", "level": "Q8_0", "backend": "llamacpp",
     "measured_bpw": 8.51, "suite": "core", "accuracy_only": False, "available": True, "has_results": True},
    {"artifact": "qwc7b-gguf-Q4_K_M-nocal", "size": "7b", "format": "gguf", "level": "Q4_K_M", "backend": "llamacpp",
     "measured_bpw": 4.92, "suite": "core", "accuracy_only": False, "available": True, "has_results": True},
]
STATUS = {"artifact": None, "gpu_lock": None, "vram_used_mib": 600, "vram_total_mib": 12282, "temp_c": 40,
          "power_w": 8, "power_profile": "balanced"}
GEN = {"task_id": "HumanEval/0", "dataset": "humaneval", "prompt_sha256": "x", "n_prompt_tokens": 150,
       "n_tokens": 40, "completion": "    return False\n", "finish_reason": "stop", "ttft_ms": 60.0,
       "decode_tps": 90.0, "wall_ms": 500.0}
GPU = {"n_samples": 12, "power_w_max": 79.6, "power_w_mean": 61.2, "sm_clock_mhz_max": 2400, "temp_c_max": 60,
       "vram_peak_mib": 5000, "seconds": 1.2, "energy_j": 73.4, "j_per_token": 1.835,
       "trace": [{"t_s": t / 10, "power_w": 20 + 5 * t, "vram_mib": 5000, "sm_clock_mhz": 2400} for t in range(-5, 15)]}
ROW = {"task_id": "HumanEval/0", "dataset": "humaneval", "data_version": "primary", "scoring": "sanitized",
       "base_passed": False, "plus_passed": False, "error_type": "wrong_output", "detail": "AssertionError"}
SUMMARY = [{"artifact": m["artifact"], "size": "7b", "format": "gguf", "level": m["level"], "backend": "llamacpp",
            "measured_bpw": m["measured_bpw"], "dataset": "humaneval", "n_tasks": 164, "pass1_base": 90.0,
            "pass1_plus": p, "n_blocked": 0, "decode_tps_mean": 50.0, "vram_peak_mib": 8000} for m, p in
           zip(MODELS, (86.0, 84.1))]


def fake_api(status=None, fail=False):
    status = status or STATUS

    def call(method, path, timeout, **kw):
        if fail:
            raise client.ApiError("The API at x is not reachable (ConnectError). Start it with scripts/demo.py.")
        if path == "/status":
            return status
        if path == "/models":
            return MODELS
        if path == "/tasks":
            return [{"task_id": "HumanEval/0", "entry_point": "has_close_elements"}] if kw["params"]["dataset"] \
                == "humaneval" else [{"task_id": "BigCodeBench/13", "entry_point": "task_func"}]
        if path.startswith("/tasks/"):
            return {"dataset": "humaneval", "task_id": "HumanEval/0", "entry_point": "has_close_elements",
                    "prompt": "def has_close_elements(n, t):\n", "libs": []}
        if path == "/generate":
            return {"artifact": status["artifact"], "generation": GEN, "vram_peak_mib": 5000.0, "gpu": GPU,
                    "code": "def has_close_elements(n, t):\n    return False\n", "matches_stored": True,
                    "findings": None, "would_block": None, "executed": None}
        if path == "/evaluate":
            return {"dataset": "humaneval", "task_id": "HumanEval/0", "allow": True, "reasons": [], "findings": [],
                    "code": "x", "executed_code": "x", "base_passed": True, "plus_passed": True,
                    "error_type": "passed", "detail": "", "seconds": 4.0, "run_dir": "/tmp/x"}
        if path == "/models/load":
            return {**status, "artifact": kw["json"]["artifact"]}
        if path == "/results/summary":
            return SUMMARY
        if path in ("/results/comparisons", "/results/speed"):
            return []
        if path.startswith("/results/failures/"):
            return [ROW]
        if path.startswith("/results/"):
            return {"artifact": path.split("/")[2], "size": "7b", "format": "gguf", "level": "Q8_0",
                    "measured_bpw": 8.51, "generation": GEN, "code": "    return False\n", "result": ROW}
        raise AssertionError(f"unexpected call {method} {path}")
    return call


@pytest.fixture
def api(monkeypatch):
    def use(**kw):
        monkeypatch.setattr(client, "_call", fake_api(**kw))
        st.cache_data.clear()
    return use


def run(path, status=STATUS):
    at = AppTest.from_file(str(ROOT / path), default_timeout=30)
    at.session_state["status"] = status
    return at.run()


def test_app_shell_and_sidebar(api):
    api()
    at = AppTest.from_file(str(ROOT / "dashboard/app.py"), default_timeout=30).run()
    assert not at.exception
    assert any("No model loaded" in i.value for i in at.sidebar.info)


def test_app_reports_an_unreachable_api(api):
    api(fail=True)
    at = AppTest.from_file(str(ROOT / "dashboard/app.py"), default_timeout=30).run()
    assert not at.exception and "not reachable" in at.sidebar.error[0].value


def test_live_offers_to_load_then_generates_and_evaluates(api):
    api()
    at = run("dashboard/views/live.py")
    assert not at.exception and at.button[0].label.startswith("Load 7B · GGUF Q4_K_M")     # Q4_K_M by default
    loaded = {**STATUS, "artifact": "qwc7b-gguf-Q4_K_M-nocal"}
    api(status=loaded)
    at = run("dashboard/views/live.py", loaded)
    at.button(key="gen-task").click().run()
    assert not at.exception
    assert [m.value for m in at.metric] == ["60 ms", "90 tok/s", "4.9 GiB", "80 W", "61 W", "73 J", "1.83 J"]
    assert len(at.get("vega_lite_chart")) == 2                              # power and memory traces
    assert "return False" in at.code[-1].value              # code[0] is the task prompt
    at.button(key="eval").click().run()
    assert any("passed" in s.value for s in at.success)


def test_compare_shows_stored_answers(api):
    api()
    at = run("dashboard/views/compare.py")
    assert not at.exception
    assert any("wrong output" in e.value for e in at.error)


def test_results_and_failures_pages(api):
    api()
    at = run("dashboard/views/results.py")
    assert not at.exception and len(at.get("vega_lite_chart")) == 3         # 3 measures x 1 size
    at = run("dashboard/views/failures.py")
    assert not at.exception and at.selectbox(key="fail-task").value == "HumanEval/0"


def test_compare_live_runs_every_model_and_keeps_the_answers(api):
    api()
    at = run("dashboard/views/compare.py")
    at.toggle[0].set_value(True).run()
    at.button[0].click().run()
    assert not at.exception
    assert sum("passed" in s.value for s in at.success) == 2                # both default models with stored runs


def test_pickers_survive_page_changes(api):
    """Leaving a page drops its widget state; the pickers start again from the loaded model or the last choice."""
    loaded = {**STATUS, "artifact": "qwc7b-gguf-Q8_0-nocal", "backend": "llamacpp"}
    api(status=loaded)
    at = AppTest.from_file(str(ROOT / "dashboard/app.py"), default_timeout=30).run()
    assert at.selectbox(key="live-level").value["artifact"] == "qwc7b-gguf-Q8_0-nocal"     # loaded, not Q4_K_M
    at.switch_page("views/results.py").run()
    at.switch_page("views/live.py").run()
    assert not at.exception and at.selectbox(key="live-level").value["artifact"] == "qwc7b-gguf-Q8_0-nocal"

    api()                                                                                  # nothing loaded
    at = AppTest.from_file(str(ROOT / "dashboard/app.py"), default_timeout=30).run()
    at.selectbox(key="live-level").select(MODELS[0]).run()                                 # choose Q8_0 by hand
    at.switch_page("views/compare.py").run()
    at.multiselect(key="cmp-models").unselect("qwc7b-gguf-Q8_0-nocal").run()
    at.switch_page("views/live.py").run()
    assert at.selectbox(key="live-level").value["artifact"] == "qwc7b-gguf-Q8_0-nocal"     # last choice kept
    at.switch_page("views/compare.py").run()
    assert at.multiselect(key="cmp-models").value == ["qwc7b-gguf-Q4_K_M-nocal"]
