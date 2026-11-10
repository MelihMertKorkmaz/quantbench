import pytest
from fastapi.testclient import TestClient

from api.main import app
from harness import bench, gpu, service
from tests.test_service import fake_cfg, fake_score

FAKE = "tests.fake_worker"


@pytest.fixture
def client(tmp_path, monkeypatch):
    cfgs = (fake_cfg(tmp_path, "fake-a"), fake_cfg(tmp_path, "fake-b"))
    monkeypatch.setattr(service, "configs", lambda: cfgs)
    monkeypatch.setattr(service, "RESULTS", tmp_path)
    monkeypatch.setitem(bench.WORKER_MODULE, "llamacpp", FAKE)
    ep = bench.benchmarks.get("humaneval")
    monkeypatch.setattr(ep, "score", fake_score)
    monkeypatch.setattr(ep, "probe", lambda *a, **k: {})
    with TestClient(app) as c:
        yield c
    assert gpu.lock_holder() is None                     # shutdown released the GPU


def test_health_models_status(client):
    assert client.get("/health").json() == {"ok": True}
    models = client.get("/models").json()
    assert [m["artifact"] for m in models] == ["fake-a", "fake-b"] and models[0]["available"]
    st = client.get("/status").json()
    assert st["artifact"] is None and st["vram_total_mib"] > 0


def test_load_generate_task_and_free_then_unload(client):
    assert client.post("/generate", json={"mode": "task", "dataset": "humaneval", "task_id": "HumanEval/0"}
                       ).status_code == 409                                       # no model yet
    r = client.post("/models/load", json={"artifact": "fake-a"})
    assert r.status_code == 200 and r.json()["artifact"] == "fake-a" and r.json()["gpu_lock"]["purpose"] == "demo fake-a"
    r = client.post("/generate", json={"mode": "task", "dataset": "humaneval", "task_id": "HumanEval/0"})
    body = r.json()
    assert r.status_code == 200 and "return False" in body["code"] and body["matches_stored"] is None
    assert body["generation"]["finish_reason"] == "stop" and body["findings"] is None
    r = client.post("/generate", json={"mode": "free", "prompt": "list files"})
    body = r.json()
    assert r.status_code == 200 and body["would_block"] and body["executed"] is False
    assert any(f["name"] == "os" for f in body["findings"])
    r = client.post("/generate", json={"mode": "free", "prompt": "FAIL_PLEASE"})
    assert r.status_code == 409 and "fake backend failure" in r.json()["detail"]
    assert client.post("/models/unload").json()["artifact"] is None


def test_validation_and_not_found(client):
    assert client.post("/models/load", json={"artifact": "nope"}).status_code == 404
    assert client.post("/models/load", json={"artifact": "fake-a", "x": 1}).status_code == 422     # extra field
    assert client.post("/generate", json={"mode": "task", "dataset": "humaneval"}).status_code == 422
    assert client.post("/generate", json={"mode": "free", "prompt": " "}).status_code == 422
    assert client.post("/generate", json={"mode": "free", "prompt": "x" * (service.PROMPT_MAX_CHARS + 1)}
                       ).status_code == 422
    assert client.post("/generate", json={"mode": "free", "prompt": "hi", "max_new_tokens": 99999}).status_code == 422
    assert client.post("/generate", json={"mode": "task", "dataset": "lcb", "task_id": "x"}).status_code == 422
    assert client.get("/tasks/humaneval/HumanEval/9999").status_code == 404
    assert client.post("/evaluate", json={"dataset": "humaneval", "task_id": "HumanEval/9999",
                                          "completion": "x"}).status_code == 404


def test_gpu_busy_is_a_conflict(client):
    with gpu.gpu_lock("bench qwc7b-gguf-Q8_0-nocal"):
        r = client.post("/models/load", json={"artifact": "fake-a"})
        assert r.status_code == 409 and "bench qwc7b" in r.json()["detail"]
        assert client.get("/status").json()["gpu_lock"]["purpose"].startswith("bench")


def test_tasks_and_evaluate(client):
    ts = client.get("/tasks", params={"dataset": "mbpp"}).json()
    assert len(ts) == 378 or len(ts) == 399
    d = client.get("/tasks/bcb_hard/BigCodeBench/13").json()
    assert d["entry_point"] == "task_func" and d["libs"]
    r = client.post("/evaluate", json={"dataset": "humaneval", "task_id": "HumanEval/0",
                                       "completion": "def has_close_elements(n, t):\n    return False\n"})
    assert r.status_code == 200 and r.json()["error_type"] == "passed" and r.json()["allow"]
    r = client.post("/evaluate", json={"dataset": "humaneval", "task_id": "HumanEval/2",
                                       "completion": "import socket\n"})
    assert r.json()["error_type"] == "blocked" and r.json()["reasons"]


def test_results_endpoints(client, tmp_path):
    c = service.configs()[0]
    bench.generate(c, bench.plan(c, ["humaneval"], 3, None), root=tmp_path)
    bench.score(c, ["humaneval"], 3, root=tmp_path)
    rows = client.get("/results/summary").json()
    assert rows and rows[0]["artifact"] == "fake-a"
    assert client.get("/results/comparisons").json() == []
    assert client.get("/results/speed").json() == []
    f = client.get("/results/failures/fake-a/humaneval").json()
    assert {x["task_id"] for x in f} == {"HumanEval/1", "HumanEval/2"}
    assert client.get("/results/failures/fake-a/humaneval", params={"error_type": "blocked"}).json()[0][
        "task_id"] == "HumanEval/2"
    s = client.get("/results/fake-a/humaneval/HumanEval/0").json()
    assert s["result"]["error_type"] == "passed" and "return False" in s["code"]
    assert client.get("/results/nope/humaneval/HumanEval/0").status_code == 404
    client.post("/models/load", json={"artifact": "fake-a"})
    r = client.post("/generate", json={"mode": "task", "dataset": "humaneval", "task_id": "HumanEval/0"}).json()
    assert r["matches_stored"] is True                                            # greedy: same answer as the run
