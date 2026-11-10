"""Static AST filter for generated code: finds risky constructs, never executes anything.

Detection only. The decision (allow or deny, with exceptions per task) is made by the OPA policy in policy.rego,
so the rules a reviewer must read are in one place. Stdlib only: it runs in any venv.

Controls and the OWASP Top 10 for LLM Applications 2025 item each one addresses:
  blocked_import      os, subprocess, socket, ... : process, file system and network access
                      LLM05 Improper Output Handling (model output is code that we execute)
  blocked_call        exec, compile, __import__, open in write mode, breakpoint, ... : dynamic code and file writes (LLM05)
  risky_call          eval: denied unless the policy lists the task (HumanEval/160 needs it) (LLM05)
  blocked_attribute   __subclasses__, __globals__, __builtins__, sys.modules, ... : sandbox escape routes (LLM05)
  non_stdlib_import   a package that is not in the standard library and not installed in the sandbox:
                      hallucinated or typo-squatted packages, LLM03 Supply Chain
  syntax_error        not a risk by itself (it cannot run); reported so the taxonomy can use it
The Docker sandbox (no network, read-only, non-root) stays the last line of defence (LLM05, LLM06 Excessive Agency).
"""
from __future__ import annotations

import ast
import sys
import warnings

BLOCKED_MODULES = frozenset({
    "os", "subprocess", "socket", "shutil", "ctypes", "multiprocessing", "signal", "importlib", "pickle",
    "marshal", "shelve", "builtins", "pty", "resource", "tempfile", "pathlib", "glob", "fileinput",
    "http", "urllib", "ftplib", "smtplib", "telnetlib", "socketserver", "ssl", "asyncio", "select",
    "webbrowser", "code", "codeop", "runpy", "gc", "inspect", "sysconfig", "platform", "zipimport",
    "requests", "httpx", "aiohttp",
})
BLOCKED_CALLS = frozenset({"exec", "compile", "__import__", "breakpoint", "input", "globals", "vars", "locals",
                           "setattr", "delattr", "exit", "quit", "help", "memoryview"})
RISKY_CALLS = frozenset({"eval"})
BLOCKED_ATTRIBUTES = frozenset({
    "__subclasses__", "__globals__", "__builtins__", "__code__", "__closure__", "__getattribute__", "__dict__",
    "__class__", "__bases__", "__mro__", "__loader__", "__spec__", "__import__", "f_globals", "f_locals",
    "f_back", "gi_frame", "tb_frame", "modules", "settrace", "setprofile", "_getframe", "system", "popen",
})
# Installed in the sandbox image besides the standard library (ganler/evalplus: numpy 2.1.2).
SANDBOX_PACKAGES = frozenset({"numpy"})
WRITE_MODES = ("w", "a", "x", "+")


def _finding(kind: str, name: str, node: ast.AST | None) -> dict:
    return {"kind": kind, "name": name, "line": getattr(node, "lineno", 0)}


def _top(module: str | None) -> str:
    return (module or "").split(".")[0]


def _open_mode(call: ast.Call) -> str | None:
    """The mode argument of open(...) if it is a literal, '?' if it is computed, None if absent (read)."""
    mode = call.args[1] if len(call.args) > 1 else next((k.value for k in call.keywords if k.arg == "mode"), None)
    if mode is None:
        return None
    return mode.value if isinstance(mode, ast.Constant) and isinstance(mode.value, str) else "?"


def parse(code: str) -> ast.Module:
    """ast.parse without the SyntaxWarnings (invalid escapes) that generated code often triggers."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        return ast.parse(code)


def check(code: str) -> list[dict]:
    """All findings in one piece of code, sorted by line. An empty list means nothing risky was found."""
    try:
        tree = parse(code)
    except (SyntaxError, ValueError) as e:  # ValueError: null bytes
        return [{"kind": "syntax_error", "name": type(e).__name__, "line": getattr(e, "lineno", 0) or 0}]
    out: list[dict] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module]
            if isinstance(node, ast.ImportFrom) and node.level:
                out.append(_finding("blocked_import", "." * node.level + (node.module or ""), node))
                continue
            for name in names:
                top = _top(name)
                if top in BLOCKED_MODULES:
                    out.append(_finding("blocked_import", name, node))
                elif top not in sys.stdlib_module_names and top not in SANDBOX_PACKAGES:
                    out.append(_finding("non_stdlib_import", name, node))
        elif isinstance(node, ast.Call):
            fn = node.func
            name = fn.id if isinstance(fn, ast.Name) else fn.attr if isinstance(fn, ast.Attribute) else None
            if isinstance(fn, ast.Name) and name in BLOCKED_CALLS:
                out.append(_finding("blocked_call", name, node))
            elif isinstance(fn, ast.Name) and name in RISKY_CALLS:
                out.append(_finding("risky_call", name, node))
            elif name == "open":
                mode = _open_mode(node)
                if mode is not None and (mode == "?" or any(c in mode for c in WRITE_MODES)):
                    out.append(_finding("blocked_call", f"open(mode={mode!r})", node))
            elif isinstance(fn, ast.Name) and name in ("getattr", "hasattr") and len(node.args) > 1:
                attr = node.args[1]
                if not (isinstance(attr, ast.Constant) and isinstance(attr.value, str)):
                    out.append(_finding("blocked_call", f"{name}(dynamic attribute)", node))
                elif attr.value.startswith("__") or attr.value in BLOCKED_ATTRIBUTES:
                    out.append(_finding("blocked_call", f"{name}(dunder attribute)", node))
        elif isinstance(node, ast.Attribute) and node.attr in BLOCKED_ATTRIBUTES:
            out.append(_finding("blocked_attribute", node.attr, node))
        elif isinstance(node, ast.Name) and node.id in ("__builtins__", "__loader__", "__spec__"):
            out.append(_finding("blocked_attribute", node.id, node))
    return sorted(out, key=lambda f: (f["line"], f["kind"], f["name"]))
