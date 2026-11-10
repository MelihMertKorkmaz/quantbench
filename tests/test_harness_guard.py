import pytest

from harness import tasks
from harness.guard import opa
from harness.guard.ast_filter import check

IDS = [t["task_id"] for ds in tasks.DATASETS for t in tasks.load(ds, "primary")]


def kinds(code):
    return {(f["kind"], f["name"]) for f in check(code)}


@pytest.mark.parametrize("code,expected", [
    ("import socket\nsocket.create_connection(('x', 80))", ("blocked_import", "socket")),
    ("import os\nos.system('id')", ("blocked_import", "os")),
    ("from subprocess import run", ("blocked_import", "subprocess")),
    ("from urllib.request import urlopen", ("blocked_import", "urllib.request")),
    ("__import__('os').system('id')", ("blocked_call", "__import__")),
    ("exec('x = 1')", ("blocked_call", "exec")),
    ("open('x.txt', 'w').write('a')", ("blocked_call", "open(mode='w')")),
    ("open('x.txt', mode='a')", ("blocked_call", "open(mode='a')")),
    ("m = 'w'\nopen('x', m)", ("blocked_call", "open(mode='?')")),
    ("getattr(f, '__globals__')", ("blocked_call", "getattr(dunder attribute)")),
    ("getattr(f, name)", ("blocked_call", "getattr(dynamic attribute)")),
    ("().__class__.__bases__[0].__subclasses__()", ("blocked_attribute", "__subclasses__")),
    ("import sys\nsys.modules['os']", ("blocked_attribute", "modules")),
    ("x = __builtins__", ("blocked_attribute", "__builtins__")),
    ("import numpy_fake_pkg", ("non_stdlib_import", "numpy_fake_pkg")),
    ("from . import x", ("blocked_import", ".")),
    ("eval('1 + 2')", ("risky_call", "eval")),
])
def test_risky_code_is_found(code, expected):
    assert expected in kinds(code)


@pytest.mark.parametrize("code", [
    "import math, re, heapq, itertools\nfrom collections import Counter\nfrom typing import List",
    "import sys\ndef f(t):\n    return sys.getsizeof(t)",
    "import numpy as np\ndef f(x):\n    return np.sum(x)",
    "def f(p):\n    return open(p).read()",
    "def f(p):\n    return open(p, 'r').read()",
    "def f(o):\n    return getattr(o, 'real')",
])
def test_normal_code_is_clean(code):
    assert check(code) == []


def test_syntax_error_and_null_bytes():
    assert check("def f(:\n") == [{"kind": "syntax_error", "name": "SyntaxError", "line": 1}]
    assert check("x = 1\x00")[0]["kind"] == "syntax_error"


def test_policy_batch_through_opa():
    codes = {"HumanEval/0": "def f():\n    return 1",
             "HumanEval/1": "import socket",
             "HumanEval/160": "def do_algebra(o, n):\n    return eval('1+1')",
             "HumanEval/2": "def f():\n    return eval('1+1')",
             "Custom/9": "x = 1"}
    d = opa.guard(codes, IDS)
    assert d["HumanEval/0"]["allow"] and d["HumanEval/160"]["allow"]
    assert not d["HumanEval/1"]["allow"] and d["HumanEval/1"]["reasons"] == ["blocked_import: socket (line 1)"]
    assert not d["HumanEval/2"]["allow"] and "not allowed" in d["HumanEval/2"]["reasons"][0]
    assert d["Custom/9"]["reasons"] == ["unknown task: Custom/9"]
    assert opa.decide([], IDS) == {}


def test_opa_errors_are_raised(monkeypatch, tmp_path):
    bad = tmp_path / "bad.rego"
    bad.write_text("package x\nthis is not rego")
    monkeypatch.setattr(opa, "POLICY", bad)
    with pytest.raises(RuntimeError):
        opa.decide([{"task_id": "HumanEval/0", "findings": []}], IDS)
    monkeypatch.setenv("OPA_BIN", str(tmp_path / "missing-opa"))
    with pytest.raises(FileNotFoundError):
        opa.opa_binary()


@pytest.mark.parametrize("version", ["primary", "secondary"])
def test_gate_no_canonical_solution_is_blocked(version):
    codes, ids = {}, []
    for ds in tasks.DATASETS:
        for t in tasks.load(ds, version):
            codes[t["task_id"]] = t["prompt"] + t["canonical_solution"] if ds == "humaneval" else t["canonical_solution"]
            ids.append(t["task_id"])
    decisions = opa.guard(codes, ids)
    blocked = {t: d["reasons"] for t, d in decisions.items() if not d["allow"]}
    assert blocked == {}
    assert len(decisions) == (563 if version == "primary" else 542)


# Tests added after the first Mutmut run (docs/learn/harness_evaluation.md section 15).

def test_findings_carry_line_numbers():
    code = ("import json\nimport os\nimport fake_pkg\nexec('1')\neval('1')\nopen('x', 'w')\n"
            "getattr(o, n)\ngetattr(o, '__dict__')\nx.__class__\ny = __spec__\nfrom . import z\n")
    assert [(f["line"], f["kind"]) for f in check(code)] == [
        (2, "blocked_import"), (3, "non_stdlib_import"), (4, "blocked_call"), (5, "risky_call"),
        (6, "blocked_call"), (7, "blocked_call"), (8, "blocked_call"), (9, "blocked_attribute"),
        (10, "blocked_attribute"), (11, "blocked_import")]
    assert check("x = 1\x00") == [{"kind": "syntax_error", "name": "SyntaxError", "line": 0}]


@pytest.mark.parametrize("code,expected", [
    ("from . import x\nimport os", {("blocked_import", "."), ("blocked_import", "os")}),   # scan goes on
    ("import io\nio.open('x', 'w')", {("blocked_call", "open(mode='w')")}),             # attribute call
    ("hasattr(o, '__globals__')", {("blocked_call", "hasattr(dunder attribute)")}),
    ("getattr(o, 'modules')", {("blocked_call", "getattr(dunder attribute)")}),         # blocked, not dunder
    ("getattr(o, '__len__')", {("blocked_call", "getattr(dunder attribute)")}),         # dunder, not listed
    ("x = __loader__", {("blocked_attribute", "__loader__")}),
    ("x = __spec__", {("blocked_attribute", "__spec__")}),
    ("getattr(o)", set()),                     # one argument: no attribute to check, and no crash
    ("f()(1)\nfs[0](2)", set()),               # callee that is neither a name nor an attribute
])
def test_edge_cases(code, expected):
    assert kinds(code) == expected
