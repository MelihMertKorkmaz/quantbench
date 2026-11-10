import ast
import json
import subprocess

import pytest

from harness import tasks
from harness.sandbox import evalplus as ev

docker = pytest.mark.docker


def test_write_inputs_checks_ids_and_stubs_blocked(tmp_path):
    recs = tasks.select("humaneval", limit=2)
    with pytest.raises(ValueError):
        ev.write_inputs(tmp_path, recs, {"HumanEval/0": "x"})
    ev.write_inputs(tmp_path, recs, {"HumanEval/0": "def f(): pass", "HumanEval/1": None})
    rows = [json.loads(l) for l in (tmp_path / "raw.jsonl").read_text().splitlines()]
    assert rows[1] == {"task_id": "HumanEval/1", "solution": ev.BLOCKED_STUB}
    assert len((tmp_path / "dataset.jsonl").read_text().splitlines()) == 2


def test_docker_cmd_has_the_limits(tmp_path):
    cmd = ev.docker_cmd(tmp_path, "mbpp", parallel=4)
    s = " ".join(cmd)
    for flag in ("--network none", "--read-only", "--cap-drop ALL", "--security-opt no-new-privileges",
                 "--pids-limit", "--memory 12g", f"MBPP_OVERRIDE_PATH=/work/dataset.jsonl",
                 "HUMANEVAL_OVERRIDE_PATH=/data/HumanEvalPlus-v0.1.10.jsonl", "/data:ro", ev.IMAGE):
        assert flag in s
    assert "--user" in cmd and cmd[cmd.index("--user") + 1] != "0:0"


@docker
def test_score_canonical_wrong_and_blocked(tmp_path):
    recs = tasks.select("humaneval", limit=3)
    sols = {r["task_id"]: r["prompt"] + r["canonical_solution"] for r in recs}
    sols["HumanEval/1"] = recs[1]["prompt"] + "    return []\n"   # wrong answer
    sols["HumanEval/2"] = None                                        # blocked by the guard
    res = ev.score(tmp_path, "humaneval", recs, sols, parallel=2)
    assert res["sanitized"]["HumanEval/0"]["base"] == "pass"
    assert res["sanitized"]["HumanEval/1"]["base"] == "fail"
    assert res["raw"]["HumanEval/2"]["base"] == "fail"
    assert set(res["sanitized_code"]) == {"HumanEval/0", "HumanEval/1", "HumanEval/2"}


@docker
def test_container_blocks_network_and_writes_even_without_the_guard(tmp_path):
    # Code that the guard would block, run directly with the scoring container's limits.
    probe = r'''
import socket, os
out = {}
try:
    socket.create_connection(("1.1.1.1", 53), timeout=2); out["net"] = "open"
except OSError as e:
    out["net"] = type(e).__name__
for p in ("/etc/qb_probe", "/usr/local/qb_probe", "/data/qb_probe"):
    try:
        open(p, "w").write("x"); out[p] = "written"
    except OSError as e:
        out[p] = type(e).__name__
out["uid"] = os.getuid()
print(out)
'''
    cmd = ev.docker_cmd(tmp_path, "humaneval", parallel=1)
    cmd[-1] = f"python -c '{probe}'"
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=120).stdout
    res = ast.literal_eval(out.strip())
    assert res["net"] != "open"
    assert all(res[p] != "written" for p in ("/etc/qb_probe", "/usr/local/qb_probe", "/data/qb_probe"))
    assert res["uid"] != 0


@docker
def test_check_image_rejects_a_different_image(monkeypatch):
    ev.check_image()
    monkeypatch.setattr(ev, "IMAGE_ID", "sha256:" + "0" * 64)
    with pytest.raises(RuntimeError):
        ev.check_image()
