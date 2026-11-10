"""Patch for EvalPlus 0.4.0.dev2 (ganler/evalplus image), applied at image build time.

Bug: in evalplus/eval/__init__.py, unsafe_execute, the HumanEval/32 (find_zero) special oracle ends with
`continue`, which skips `details[i] = True; progress.value += 1`. Passing inputs are never counted, so every
correct find_zero solution, the canonical one included, is scored as failed (found 2026-10-27).
Fix: count the input before `continue`. EvalPlus 0.2.1 (Qwen's pin) counts it too.

Delay (not a scoring bug): evalplus/evaluate.py starts a watchdog thread (`stucking_checker`, warns when nothing
finished for 20 s) that is not a daemon, so every `evalplus.evaluate` waits up to 20 s after the results are written
before it exits. One task took 44 s instead of 4 (found 2026-10-28, demo). Fix: make it a daemon thread.
"""
import pathlib

import evalplus.eval

path = pathlib.Path(evalplus.eval.__file__)
src = path.read_text()
buggy = ("                            assert abs(_poly(*inp, out)) <= atol\n"
         "                            continue\n")
fixed = ("                            assert abs(_poly(*inp, out)) <= atol\n"
         "                            details[i] = True  # quantbench patch: count the passing input\n"
         "                            progress.value += 1\n"
         "                            continue\n")
if src.count(buggy) != 1:
    raise SystemExit(f"find_zero block not found exactly once in {path}; check the EvalPlus version")
path.write_text(src.replace(buggy, fixed))
print(f"patched {path}")

import evalplus.evaluate  # noqa: E402

path = pathlib.Path(evalplus.evaluate.__file__)
src = path.read_text()
slow = "            threading.Thread(target=stucking_checker).start()\n"
quick = "            threading.Thread(target=stucking_checker, daemon=True).start()  # quantbench patch: no 20 s exit wait\n"
if src.count(slow) != 1:
    raise SystemExit(f"stucking_checker thread not found exactly once in {path}; check the EvalPlus version")
path.write_text(src.replace(slow, quick))
print(f"patched {path}")
